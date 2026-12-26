//! Build identity and reset decisions for the script modifier transitions.

pub const SET: usize = 0x3c23680;
pub const CLEAR: usize = 0x3c35f40;
pub const LOOKUP: usize = 0x682040;
pub const EXPOSURE_REQUEST: usize = 0x5b7d8f0;

pub const MODIFIER_TABLE: usize = 0xab468c0;
pub const MODIFIER_INDEX: usize = 0xab4bb04;
pub const MODIFIER_SECONDARY: usize = 0xab4bb0c;
pub const MODIFIER_TRANSITION: usize = 0xab4bb18;

pub const PHONE: u32 = 0x89fc4a95;
pub const UNSET: i32 = -1;
pub const RESET_FRAMES: u32 = 3;

const SET_ENTRY: &[u8] = &[
    0x48, 0x83, 0xec, 0x28, 0x89, 0xca, 0x48, 0x8d, 0x0d, 0x33, 0x32, 0xf2, 0x06, 0xe8, 0xae, 0xe9,
    0xa5, 0xfc, 0x89, 0x05, 0x6c, 0x84, 0xf2, 0x06, 0xc7, 0x05, 0x6a, 0x84, 0xf2, 0x06, 0xff, 0xff,
    0xff, 0xff, 0xb9, 0x03, 0x00, 0x00, 0x00, 0x48, 0x83, 0xc4, 0x28, 0xe9, 0x40, 0xa2, 0xf5, 0x01,
];
const CLEAR_ENTRY: &[u8] = &[
    0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x80, 0x3f, 0xb9, 0x03, 0x00, 0x00, 0x00, 0x48,
    0x89, 0x05, 0xae, 0x5b, 0xf1, 0x06, 0xc7, 0x05, 0xac, 0x5b, 0xf1, 0x06, 0xff, 0xff, 0xff, 0xff,
    0xc6, 0x05, 0xb1, 0x5b, 0xf1, 0x06, 0x00, 0xe9, 0x84, 0x79, 0xf4, 0x01,
];

pub const SET_HEAD: [u8; 6] = [0x48, 0x83, 0xec, 0x28, 0x89, 0xca];
pub const CLEAR_HEAD: [u8; 10] = [0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x80, 0x3f];
const SIGNATURES: [(usize, &[u8]); 4] = [
    (SET, SET_ENTRY),
    (CLEAR, CLEAR_ENTRY),
    (
        LOOKUP,
        &[
            0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0xe8, 0xd3, 0x2c, 0xe1, 0xff,
        ],
    ),
    (
        EXPOSURE_REQUEST,
        &[0x89, 0x0d, 0x0a, 0xbf, 0xad, 0x01, 0xc3],
    ),
];

pub fn signature_mismatch(mut matches: impl FnMut(usize, &[u8]) -> bool) -> Option<usize> {
    SIGNATURES
        .into_iter()
        .find_map(|(rva, bytes)| (!matches(rva, bytes)).then_some(rva))
}

pub fn request_on_set(hash: u32, selected: i32) -> Option<u32> {
    (hash != PHONE || selected == UNSET).then_some(RESET_FRAMES)
}

pub fn request_on_clear(selected: i32, phone_index: impl FnOnce() -> i32) -> Option<u32> {
    (selected == UNSET || selected != phone_index()).then_some(RESET_FRAMES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_changed_instructions_anywhere_in_the_checked_sites() {
        let mut image = SIGNATURES.map(|(rva, bytes)| (rva, bytes.to_vec()));
        let check = |image: &[(usize, Vec<u8>)]| {
            signature_mismatch(|rva, expected| {
                image
                    .iter()
                    .any(|(address, bytes)| *address == rva && bytes == expected)
            })
        };
        assert_eq!(check(&image), None);
        for i in 0..image.len() {
            let byte = image[i].1.len() - 1;
            image[i].1[byte] ^= 1;
            assert_eq!(check(&image), Some(image[i].0));
            image[i].1[byte] ^= 1;
        }
    }

    #[test]
    fn opening_and_closing_the_phone_leave_in_progress_adaptation_alone() {
        let phone_index = 42;
        for counter in 0..=RESET_FRAMES {
            let after_open = request_on_set(PHONE, phone_index).unwrap_or(counter);
            let after_close = request_on_clear(phone_index, || phone_index).unwrap_or(after_open);
            assert_eq!(after_open, counter);
            assert_eq!(after_close, counter);
        }
    }

    #[test]
    fn unrelated_and_unresolved_modifiers_keep_the_original_request() {
        assert_eq!(request_on_set(1, 42), Some(RESET_FRAMES));
        assert_eq!(request_on_set(PHONE, UNSET), Some(RESET_FRAMES));
        assert_eq!(request_on_clear(2, || 42), Some(RESET_FRAMES));
        assert_eq!(request_on_clear(2, || UNSET), Some(RESET_FRAMES));
        assert_eq!(
            request_on_clear(UNSET, || panic!("there is no active modifier")),
            Some(RESET_FRAMES)
        );
    }
}
