use anyhow::{Context, Result, ensure};

use crate::pe::{
    DD_IMPORT, IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_READ, Pe64, read_u32, write_u32,
};

pub fn patch_dll(input: &[u8], from: &str, to: &str) -> Result<(Vec<u8>, usize)> {
    for name in [from, to] {
        ensure!(
            name.len() <= 255
                && name.to_ascii_lowercase().ends_with(".dll")
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
            "expected a bare DLL filename, got {name:?}"
        );
    }
    ensure!(
        !from.eq_ignore_ascii_case(to),
        "source and target DLL names match"
    );
    let mut pe = Pe64::parse(input)?;
    ensure!(pe.characteristics & 0x2002 == 0x2002, "expected a PE64 DLL");
    for (index, reason) in [(4, "signed DLL"), (11, "bound imports")] {
        ensure!(
            pe.data_dirs
                .get(index)
                .is_none_or(|dir| dir.rva == 0 && dir.size == 0),
            "cannot rehost {reason}"
        );
    }
    ensure!(
        (512..=65536).contains(&pe.file_alignment)
            && pe.section_alignment >= 4096
            && pe.section_alignment >= pe.file_alignment,
        "unsupported DLL section alignment"
    );
    for section in &pe.sections {
        ensure!(
            section.size_of_raw_data == 0
                || (section.pointer_to_raw_data >= pe.size_of_headers
                    && section
                        .pointer_to_raw_data
                        .checked_add(section.size_of_raw_data)
                        .is_some_and(|end| end as usize <= input.len())),
            "invalid raw range for {}",
            section.name
        );
    }

    let dir = pe
        .data_dirs
        .get(DD_IMPORT)
        .context("missing import directory")?;
    let section = pe
        .section_containing_rva(dir.rva)
        .context("unmapped import directory")?;
    let delta = dir.rva - section.virtual_address;
    ensure!(
        delta
            .checked_add(dir.size)
            .is_some_and(|end| end <= section.size_of_raw_data),
        "import directory is not fully file-backed"
    );
    let start = pe
        .rva_to_offset(dir.rva)
        .context("unmapped import descriptor table")?;
    let table = input
        .get(start..start + dir.size as usize)
        .context("truncated import directory")?;
    let mut fields = Vec::new();
    let mut terminated = false;
    for (index, row) in table.as_chunks::<20>().0.iter().enumerate() {
        if row.iter().all(|&byte| byte == 0) {
            terminated = true;
            break;
        }
        let name = pe.read_cstr(input, read_u32(row, 12)?)?;
        if name.eq_ignore_ascii_case(from) {
            ensure!(
                read_u32(row, 4)? == 0,
                "cannot rehost bound descriptor for {name}"
            );
            fields.push(start + index * 20 + 12);
        }
    }
    ensure!(terminated, "unterminated static import descriptor table");
    ensure!(!fields.is_empty(), "no static import descriptor for {from}");

    let mut payload = to.as_bytes().to_vec();
    payload.push(0);
    let mut out = input.to_vec();
    let names = pe.append_section(
        &mut out,
        ".nvidll",
        &payload,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
    )?;
    let initialized = pe.opt_offset + 8;
    let size = read_u32(input, initialized)?
        .checked_add(names.size_of_raw_data)
        .context("SizeOfInitializedData overflow")?;
    write_u32(&mut out, initialized, size);
    for &field in &fields {
        write_u32(&mut out, field, names.virtual_address);
    }
    pe.recompute_checksum(&mut out);
    Ok((out, fields.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::{DD_BASERELOC, DD_EXPORT, compute_pe_checksum, write_u16, write_u64};

    fn fixture() -> Vec<u8> {
        let mut data = vec![0; 0xc00];
        let opt = 0x98;
        let section = opt + 0xf0;
        data[..2].copy_from_slice(b"MZ");
        write_u32(&mut data, 0x3c, 0x80);
        data[0x80..0x84].copy_from_slice(b"PE\0\0");
        write_u16(&mut data, 0x84, 0x8664);
        write_u16(&mut data, 0x86, 1);
        write_u16(&mut data, 0x94, 0xf0);
        write_u16(&mut data, 0x96, 0x2022);
        write_u16(&mut data, opt, 0x20b);
        for (off, value) in [
            (opt + 8, 0x800),
            (opt + 32, 0x1000),
            (opt + 36, 0x200),
            (opt + 56, 0x2000),
            (opt + 60, 0x400),
            (opt + 108, 16),
            (section + 8, 0x800),
            (section + 12, 0x1000),
            (section + 16, 0x800),
            (section + 20, 0x400),
            (section + 36, 0x4000_0040),
        ] {
            write_u32(&mut data, off, value);
        }
        data[section..section + 6].copy_from_slice(b".rdata");
        write_u64(&mut data, opt + 24, 0x180000000);
        let pe = Pe64::parse(&data).unwrap();
        pe.set_data_dir(&mut data, DD_IMPORT, 0x1000, 60).unwrap();
        pe.set_data_dir(&mut data, DD_EXPORT, 0x1200, 0x60).unwrap();
        pe.set_data_dir(&mut data, DD_BASERELOC, 0x1300, 12)
            .unwrap();
        for (index, (dll, symbol)) in [("XMEM.DLL", "XMemAlloc"), ("KERNEL32.dll", "VirtualFree")]
            .into_iter()
            .enumerate()
        {
            let off = 0x500 + index * 0x80;
            let rva = 0x1100 + index as u32 * 0x80;
            let desc = 0x400 + index * 20;
            write_u32(&mut data, desc, rva);
            write_u32(&mut data, desc + 12, rva + 32);
            write_u32(&mut data, desc + 16, rva + 16);
            write_u64(&mut data, off, u64::from(rva + 64));
            write_u64(&mut data, off + 16, u64::from(rva + 64));
            data[off + 32..off + 32 + dll.len()].copy_from_slice(dll.as_bytes());
            data[off + 66..off + 66 + symbol.len()].copy_from_slice(symbol.as_bytes());
        }
        for (off, value) in [
            (0x60c, 0x1240),
            (0x610, 1),
            (0x614, 1),
            (0x618, 1),
            (0x61c, 0x1228),
            (0x620, 0x122c),
            (0x624, 0x1230),
            (0x628, 0x1400),
            (0x62c, 0x124c),
            (0x700, 0x1000),
            (0x704, 12),
        ] {
            write_u32(&mut data, off, value);
        }
        data[0x640..0x64b].copy_from_slice(b"fixture.dll");
        data[0x64c..0x651].copy_from_slice(b"Value");
        write_u16(&mut data, 0x708, 0xa400);
        write_u64(&mut data, 0x800, 0x180001402);
        pe.recompute_checksum(&mut data);
        data
    }

    #[test]
    fn redirect_only_the_requested_static_dll_and_preserve_directories() {
        let input = fixture();
        let before = Pe64::parse(&input).unwrap();
        let (output, changed) = patch_dll(&input, "xmem.dll", "larp_hal.dll").unwrap();
        let after = Pe64::parse(&output).unwrap();
        assert_eq!(changed, 1);
        assert_eq!(after.data_dirs, before.data_dirs);
        assert_eq!(after.count_relocs(&output).unwrap(), (1, 1));
        let other_descriptor_and_sections = 0x410..input.len();
        assert_eq!(
            input[other_descriptor_and_sections.clone()],
            output[other_descriptor_and_sections]
        );
        assert_eq!(input[0x400..0x40c], output[0x400..0x40c]);
        assert_eq!(
            after.checksum,
            compute_pe_checksum(&output, after.checksum_offset())
        );
        let imports = after.parse_imports(&output).unwrap();
        let old_imports = before.parse_imports(&input).unwrap();
        assert_eq!(imports[0].dll_name, "larp_hal.dll");
        assert_eq!(imports[1].dll_name, "KERNEL32.dll");
        assert_eq!(imports[0].symbols, old_imports[0].symbols);
        assert_eq!(imports[1].symbols, old_imports[1].symbols);
        let section = after.section(".nvidll").unwrap();
        assert_eq!(section.characteristics, 0x4000_0040);
        assert_eq!(section.virtual_address, imports[0].name_rva);
        assert!(patch_dll(&output, "xmem.dll", "larp_hal.dll").is_err());
    }

    #[test]
    fn reject_signed_bound_or_truncated_inputs() {
        let mut data = fixture();
        let pe = Pe64::parse(&data).unwrap();
        pe.set_data_dir(&mut data, 4, 0xb00, 8).unwrap();
        assert!(patch_dll(&data, "xmem.dll", "larp_hal.dll").is_err());
        pe.set_data_dir(&mut data, 4, 0, 0).unwrap();
        write_u32(&mut data, 0x404, 1);
        assert!(patch_dll(&data, "xmem.dll", "larp_hal.dll").is_err());
        write_u32(&mut data, 0x404, 0);
        pe.set_data_dir(&mut data, DD_IMPORT, 0x1000, 40).unwrap();
        assert!(patch_dll(&data, "xmem.dll", "larp_hal.dll").is_err());
    }
}
