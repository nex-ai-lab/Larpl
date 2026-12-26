//! The slices of an item's instance lists lie apart, each before its own zero tail, so the title's own readers of a
//! list take the distance between slices from the item's draw record in place of the draw's count of instances.
use anyhow::{Context, Result};
use larp_loader::callhook::patch_bytes;

struct Site {
    rva: usize,
    title: &'static [u8],
    native: &'static [u8],
}

const SITES: [Site; 5] = [
    Site {
        rva: 0x4ebda22,
        title: &[
            0x49, 0xc1, 0xe1, 0x02, 0x49, 0x63, 0xca, 0x4d, 0x0f, 0xaf, 0xc1, 0x4c, 0x03, 0x44, 0xc8, 0x28, 0x8b, 0x05,
            0xf4, 0xb0, 0xf4, 0x01, 0x48,
        ],
        native: &[
            0x48, 0x8b, 0x48, 0x60, 0x49, 0xc1, 0xe1, 0x02, 0x44, 0x0f, 0xaf, 0x41, 0x20, 0x49, 0x63, 0xca, 0x4c, 0x03,
            0x44, 0xc8, 0x28, 0xeb, 0x10,
        ],
    },
    Site {
        rva: 0x4fff5f4,
        title: &[0x48, 0x8b, 0x0c, 0xca, 0x80, 0xb9, 0x08, 0, 0, 0, 0, 0x0f, 0x84, 0x36, 0x01, 0, 0],
        native: &[
            0x48, 0x8b, 0x4e, 0x10, 0x48, 0x8b, 0x49, 0x60, 0x0f, 0xaf, 0x41, 0x20, 0x0f, 0x1f, 0x44, 0, 0,
        ],
    },
    Site { rva: 0x4fff62a, title: &[0x4c, 0x0f, 0xaf, 0xc7], native: &[0x0f, 0x1f, 0x40, 0] },
    Site { rva: 0x4e39f58, title: &[0x48, 0x8b, 0x45, 0], native: &[0x48, 0x8b, 0x45, 0x60] },
    Site {
        rva: 0x4e39f60,
        title: &[0x44, 0x8b, 0x60, 0x08, 0x45, 0x0f, 0xaf, 0xe7],
        native: &[0x44, 0x8b, 0x60, 0x20, 0x41, 0xc1, 0xe4, 0x02],
    },
];

/// # Safety
/// `image` is the title's image, mapped and not yet entered.
pub(super) unsafe fn install(image: usize) -> Result<()> {
    for Site { rva, title, native } in SITES {
        unsafe { patch_bytes(image + rva, title, native) }.with_context(|| format!("list slices at {rva:#x}"))?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn patch_text(text: &mut [u8], text_rva: usize) -> Result<()> {
    for Site { rva, title, native } in SITES {
        let code = &mut text[rva - text_rva..][..title.len()];
        anyhow::ensure!(code == title, "the title's code at {rva:#x} differs");
        code.copy_from_slice(native);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};

    const COUNT: u32 = 37;

    fn code(parts: &[&[u8]]) -> usize {
        let bytes = parts.concat();
        let at = unsafe { VirtualAlloc(std::ptr::null(), bytes.len(), MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) };
        assert!(!at.is_null());
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast(), bytes.len()) };
        at as usize
    }

    fn native(rva: usize) -> &'static [u8] {
        SITES.iter().find(|site| site.rva == rva).unwrap().native
    }

    fn item(entries: u32) -> [u64; 0x90 / 8] {
        let record = Box::leak(Box::new([0xdddd_ddddu32; 23]));
        record[8] = entries;
        record[16] = COUNT;
        let model = Box::leak(Box::new([0xeeee_eeee_eeee_eeeeu64; 8]));
        model[1] = 0xeeee_eeee_0000_0000 | u64::from(COUNT);
        let mut item = [0x5555_5555_5555_5555u64; 0x90 / 8];
        item[0] = model.as_ptr() as u64;
        for list in 0..5 {
            item[5 + list] = 0x7_4000_0000 + 0x10_0000 * list as u64;
        }
        item[12] = record.as_ptr() as u64;
        item
    }

    #[test]
    fn every_site_changes_no_more_bytes_than_it_checks() {
        for Site { rva, title, native } in SITES {
            assert_eq!(title.len(), native.len(), "{rva:#x}");
            assert_ne!(title, native, "{rva:#x}");
        }
    }

    #[test]
    fn a_list_bind_starts_at_its_slice_by_the_records_pitch_and_keeps_its_length() {
        let bind = code(&[
            &[0x48, 0x89, 0xc8, 0x4d, 0x89, 0xca, 0x49, 0x89, 0xd1],
            native(0x4ebda22),
            &[0xcc; 16],
            &[0x4c, 0x89, 0xc0, 0x4c, 0x8b, 0x54, 0x24, 0x28, 0x4d, 0x89, 0x0a, 0xc3],
        ]);
        let bind: extern "system" fn(*const u64, u64, u64, u64, *mut u64) -> u64 = unsafe { std::mem::transmute(bind) };
        for entries in [COUNT * 4, COUNT * 4 + 16] {
            let item = item(entries);
            for (lod, slice) in (0..5).flat_map(|lod| (0..4).map(move |slice| (lod, slice))) {
                let mut bytes = 0;
                let start = bind(item.as_ptr(), COUNT.into(), slice, lod, &mut bytes);
                assert_eq!((start, bytes), (item[5 + lod as usize] + slice * u64::from(entries), u64::from(COUNT) * 4));
            }
        }
    }

    #[test]
    fn the_fifth_lists_bind_starts_at_its_slice_by_the_records_pitch() {
        let bind = code(&[
            &[0x56, 0x48, 0x89, 0xce, 0x89, 0xd0],
            native(0x4fff5f4),
            &[0x41, 0x89, 0xc0],
            native(0x4fff62a),
            &[0x4c, 0x89, 0xc0, 0x5e, 0xc3],
        ]);
        let bind: extern "system" fn(*const u64, u32) -> u64 = unsafe { std::mem::transmute(bind) };
        for entries in [COUNT * 4, COUNT * 4 + 16] {
            let item = item(entries);
            let pass = [0, 0, item.as_ptr() as u64];
            for slice in 0..4 {
                assert_eq!(bind(pass.as_ptr(), slice), u64::from(slice * entries));
            }
        }
    }

    #[test]
    fn the_list_barriers_cover_every_slice_and_its_tail() {
        let barrier = code(&[
            &[0x55, 0x41, 0x54, 0x48, 0x89, 0xcd],
            native(0x4e39f58),
            native(0x4e39f60),
            &[0x44, 0x89, 0xe0, 0x41, 0x5c, 0x5d, 0xc3],
        ]);
        let barrier: extern "system" fn(*const u64) -> u32 = unsafe { std::mem::transmute(barrier) };
        assert_eq!(barrier(item(COUNT).as_ptr()), COUNT * 4);
        assert_eq!(barrier(item(COUNT * 4).as_ptr()), COUNT * 4 * 4);
        assert_eq!(barrier(item(COUNT * 4 + 16).as_ptr()), (COUNT * 4 + 16) * 4);
    }
}
