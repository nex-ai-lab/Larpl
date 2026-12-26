use std::sync::atomic::{AtomicU32, Ordering};

use larp_hle::sunreach;
use larp_loader::DetourError;

const AT: [usize; 2] = [0x97_feb0, 0x97_eb10];
const WAS: usize = 0x615_be20;
const LEN: usize = 8;

type Code = [u8; LEN];

fn multiply_by(at: usize, constant: usize) -> Option<Code> {
    let far = i32::try_from(constant as i64 - (at + LEN) as i64).ok()?;
    let [a, b, c, d] = far.to_le_bytes();
    Some([0xc5, 0xfa, 0x59, 0x05, a, b, c, d])
}

fn matches(base: usize, size: usize, at: usize, bytes: &[u8]) -> bool {
    if at.checked_add(bytes.len()).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: inside the mapped image (checked against its size).
    unsafe { std::slice::from_raw_parts((base + at) as *const u8, bytes.len()) == bytes }
}

pub fn install(base: usize, size: usize) {
    // SAFETY: `hook` hands over whole instructions it compared first; no title code runs yet.
    let patch = |at: usize, old: &Code, new: &Code| unsafe { larp_loader::patch(at, old, new) };
    match hook(base, size, patch) {
        Ok(float) => {
            sunreach::placed(float);
            tracing::info!("title patch: sun shadow sharpness follows LARP_SUN_SHADOW_SHARPNESS and the settings");
        }
        Err(why) => tracing::info!("title patch: sun shadow sharpness left out: {why}"),
    }
}

fn hook(
    base: usize,
    size: usize,
    patch: impl Fn(usize, &Code, &Code) -> Result<(), DetourError>,
) -> Result<&'static AtomicU32, String> {
    let (Some(first_was), Some(second_was)) = (multiply_by(AT[0], WAS), multiply_by(AT[1], WAS)) else {
        return Err("the title's constant is out of reach".into());
    };
    if !matches(base, size, AT[0], &first_was)
        || !matches(base, size, AT[1], &second_was)
        || !matches(base, size, WAS, &sunreach::TITLE.to_le_bytes())
    {
        return Err("the title's bytes are not the ones expected (another build?)".into());
    }
    let cell = larp_loader::near_data(base + AT[0], 4096).map_err(|e| e.to_string())?;
    let (Some(first), Some(second)) = (multiply_by(base + AT[0], cell), multiply_by(base + AT[1], cell)) else {
        return Err("our constant is out of reach".into());
    };
    // SAFETY: page-aligned, writable and never freed (`near_data`).
    let float: &'static AtomicU32 = unsafe { AtomicU32::from_ptr(cell as *mut u32) };
    float.store(sunreach::TITLE, Ordering::Release);
    patch(base + AT[0], &first_was, &first).map_err(|e| format!("title+{:#x} not patched: {e}", AT[0]))?;
    if let Err(e) = patch(base + AT[1], &second_was, &second) {
        let restored = match patch(base + AT[0], &first, &first_was) {
            Ok(()) => "restored".to_owned(),
            Err(e) => format!("not restored: {e}"),
        };
        return Err(format!("title+{:#x} not patched: {e}; title+{:#x} {restored}", AT[1], AT[0]));
    }
    Ok(float)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> Vec<u8> {
        let mut image = vec![0u8; WAS + 4];
        for at in AT {
            image[at..at + LEN].copy_from_slice(&multiply_by(at, WAS).unwrap());
        }
        image[WAS..].copy_from_slice(&sunreach::TITLE.to_le_bytes());
        image
    }

    fn write(at: usize, old: &Code, new: &Code) -> Result<(), DetourError> {
        // SAFETY: inside the test's own image.
        let code = unsafe { &mut *(at as *mut Code) };
        if code != old {
            return Err(DetourError::OtherCode(at));
        }
        *code = *new;
        Ok(())
    }

    fn constant_read_by(image: &[u8], at: usize) -> usize {
        let far = i32::from_le_bytes(image[at + 4..at + LEN].try_into().unwrap());
        (image.as_ptr() as usize + at + LEN).wrapping_add_signed(far as isize)
    }

    #[test]
    fn the_multiply_reads_the_constant_it_is_given() {
        assert_eq!(multiply_by(AT[0], WAS), Some([0xc5, 0xfa, 0x59, 0x05, 0x68, 0xbf, 0x7d, 0x05]));
        assert_eq!(multiply_by(AT[1], WAS), Some([0xc5, 0xfa, 0x59, 0x05, 0x08, 0xd3, 0x7d, 0x05]));
        assert_eq!(multiply_by(0x1000, 0x1000), Some([0xc5, 0xfa, 0x59, 0x05, 0xf8, 0xff, 0xff, 0xff]));
        assert_eq!(multiply_by(0x1000, 0x2_0000_0000), None);
        assert_eq!(multiply_by(0x2_0000_0000, 0x1000), None);
    }

    #[test]
    fn bytes_outside_the_image_never_match() {
        let image = [1u8, 2, 3, 4];
        let base = image.as_ptr() as usize;
        assert!(matches(base, 4, 0, &[1, 2, 3, 4]));
        assert!(matches(base, 4, 2, &[3, 4]));
        assert!(!matches(base, 4, 2, &[3, 5]));
        assert!(!matches(base, 4, 3, &[4, 0]));
        assert!(!matches(base, 4, usize::MAX, &[1, 2]));
    }

    #[test]
    fn both_multiplies_read_our_constant() {
        let mut image = image();
        let float = hook(image.as_mut_ptr() as usize, image.len(), write).unwrap();
        assert_eq!(float.load(Ordering::Acquire), sunreach::TITLE);
        for at in AT {
            assert_eq!(constant_read_by(&image, at), float.as_ptr() as usize, "{at:#x}");
        }
    }

    #[test]
    fn a_failed_second_patch_puts_the_first_back() {
        let mut image = image();
        let before = image.clone();
        let base = image.as_mut_ptr() as usize;
        let why = hook(base, image.len(), |at, old, new| {
            if at == base + AT[1] { Err(DetourError::Protect(at)) } else { write(at, old, new) }
        })
        .unwrap_err();
        assert!(why.contains("restored") && !why.contains("not restored"), "{why}");
        assert!(image == before);
    }

    #[test]
    fn another_build_is_left_alone() {
        let untouched = |image: &[u8], size: usize| {
            let why = hook(image.as_ptr() as usize, size, |_, _, _| panic!("patched")).unwrap_err();
            assert!(why.contains("another build"), "{why}");
        };
        let whole = image();
        untouched(&whole, WAS);
        untouched(&whole, AT[0]);
        for at in [AT[0], AT[1], WAS] {
            let mut other = whole.clone();
            other[at] ^= 1;
            untouched(&other, other.len());
        }
    }
}
