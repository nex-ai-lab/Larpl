use crate::dxbc::{Container, FourCC};
use crate::native::{NativeProgram, native_programs};
use std::cell::Cell;
use std::sync::OnceLock;

#[path = "gi_probe_activation.rs"]
mod activation;
// Only the two placement programs depend on the activation module.
pub(super) fn uses_activation(hash: u64) -> bool {
    hash == activation::PATCH.hash || hash == activation::PLACEMENT_HASH
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    stable_probes: bool,
    clean_gather: bool,
}

impl Settings {
    fn from_vars(var: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name: &str| {
            var(name).is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
        };
        Self { stable_probes: on("LARP_GI_STABLE_PROBES"), clean_gather: on("LARP_GI_FG_CLEAN") }
    }
}

thread_local! {
    static OVERRIDE: Cell<Option<Settings>> = const { Cell::new(None) };
}

fn settings() -> Settings {
    static ENV: OnceLock<Settings> = OnceLock::new();
    OVERRIDE.get().unwrap_or_else(|| *ENV.get_or_init(|| Settings::from_vars(|n| std::env::var(n).ok())))
}

#[cfg(test)]
fn with_settings<R>(s: Settings, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&OVERRIDE, Some(s), f)
}

struct Edit {
    from: usize,
    to: usize,
    words: &'static [u32],
}

struct Patch {
    hash: u64,
    len: usize,
    fnv: u64,
    on: fn(Settings) -> bool,
    edits: &'static [Edit],
    tail: &'static [u32],
}

fn matching(container_hash: u64, code: &[u8]) -> Option<&'static Patch> {
    PATCHES.iter().find(|p| {
        p.hash == container_hash && p.len == code.len() && (p.on)(settings()) && super::code_key(code) == p.fnv
    })
}

pub(crate) fn applies(container: &Container, container_hash: u64) -> bool {
    PATCHES.iter().any(|p| p.hash == container_hash)
        && container.part(FourCC::DXIL).is_some_and(|part| {
            native_programs(part.data)
                .is_ok_and(|programs| programs.iter().any(|p| matching(container_hash, &p.code).is_some()))
        })
}

pub fn apply(container: &Container, native: &mut NativeProgram) {
    if PATCHES.iter().any(|p| p.len == native.code.len()) {
        patch(super::hash(container), &mut native.code);
    }
}

fn patch(container_hash: u64, code: &mut Vec<u8>) {
    let Some(p) = matching(container_hash, code) else { return };
    for edit in p.edits {
        let words = edit.words.iter().copied().chain(std::iter::repeat(super::S_NOP));
        for (at, word) in (edit.from..edit.to).step_by(4).zip(words) {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
        if p.hash == activation::PLACEMENT_HASH {
        activation::place_sky(code);
    }
        code.extend(p.tail.iter().flat_map(|w| w.to_le_bytes()));
}

const PATCHES: [Patch; 4] = [
    Patch {
        hash: 0xb538_852f_58c9_9307,
        len: 0x77600,
        fnv: 0xcd23_0f7c_c5d9_725e,
        on: |s| s.stable_probes,
        edits: &[
            Edit {
                from: 0x598,
                to: 0x990,
                words: &[
                    0xbea8047e, 0xbf074b4a, 0xbf8500fb, 0x7c261a80, 0xbf8800f9, 0xf40c082e, 0xfa000080, 0xf420002c,
                    0xfa000008, 0xf0001108, 0x00060a00, 0xbf8cc07f, 0xf0001108, 0x00080b00, 0xbf8c3f70, 0x101814ff,
                    0x3f900000, 0x7c28190b, 0xbf8800eb, 0x3a1c0101, 0x361c1c81, 0x7d841c80, 0x021e150b, 0x02200d08,
                    0x02220f09, 0x10241eff, 0x3e000000, 0x08261f0d, 0xd414017e, 0x00022513, 0xbf8800df, 0xd5690014,
                    0x00009700, 0xd5690015, 0x00009701, 0x7e2c0c4b, 0x7e140d14, 0x7e160d15, 0x08181504, 0x081c1705,
                    0x1e182d0c, 0x1e1c2d0e, 0x7e2c5516, 0x4c142902, 0x4c162b03, 0x7e140d0a, 0x7e160d0b, 0x061414f0,
                    0x061616f0, 0x10142d0a, 0x10162d0b, 0x061414ff, 0x3f413fa9, 0x061616ff, 0x3f11e10d, 0x7e14410a,
                    0x7e16410b, 0x1004190a, 0x10061d0b, 0x7e040f02, 0x7e060f03, 0x4a040514, 0x4a060715, 0xf0001108,
                    0x00041302, 0xbf8c3f70, 0x082e2718, 0x7e2e5517, 0x102e2e00, 0x7c1a2680, 0x022e2ef3, 0x08261f17,
                    0xd414017e, 0x00022513, 0xbf8800b3, 0x061414ff, 0x3f413fa9, 0x061616ff, 0x3f11e10d, 0x7e14410a,
                    0x7e16410b, 0x1004190a, 0x10061d0b, 0x7e040f02, 0x7e060f03, 0x4a040514, 0x4a060715, 0xf0001108,
                    0x00041302, 0xbf8c3f70, 0x082e2718, 0x7e2e5517, 0x102e2e00, 0x7c1a2680, 0x022e2ef3, 0x08261f17,
                    0xd414017e, 0x00022513, 0xbf88009b, 0x061414ff, 0x3f413fa9, 0x061616ff, 0x3f11e10d, 0x7e14410a,
                    0x7e16410b, 0x1004190a, 0x10061d0b, 0x7e040f02, 0x7e060f03, 0x4a040514, 0x4a060715, 0xf0001108,
                    0x00041302, 0xbf8c3f70, 0x082e2718, 0x7e2e5517, 0x102e2e00, 0x7c1a2680, 0x022e2ef3, 0x08261f17,
                    0xd414017e, 0x00022513, 0xbf880083, 0x7e040310, 0x7e060311, 0xbf820080,
                ],
            },
        ],
        tail: &[],
    },
    // Compare abs(plane distance) / pixel depth against the projected height of
    // one probe cell (2 * tanHalfFovY * spacingPx / heightPx), clamped to
    // [1%, 6.25%] of view depth. Use the same gate for ordinary and fallback
    // candidates in all three lists. A fallback still needs a positive normal
    // dot and supplies full light when accepted.
    // Weights at or below 1e-30 use the compatible fallback. Keep reciprocals
    // finite even when the shader preserves denormals.
    Patch {
        hash: 0x2dc3_64df_5d32_78b8,
        len: 0x2a40,
        fnv: 0x638b_dce2_5f48_23f6,
        on: |s| s.clean_gather,
        edits: &[
            Edit { from: 0x828, to: 0x82c, words: &[0xbf820940] },
            Edit { from: 0x9cc, to: 0x9d4, words: &[0xd508014f, 0x00026d32] },
            Edit { from: 0x9d8, to: 0x9dc, words: &[0x0e529f4f] },
            Edit { from: 0x9e0, to: 0x9f8, words: &[0x0e5252ff, 0xc8f42400, 0x0e5e5b2d, 0x085c52f2, 0x7e5c552e] },
            Edit { from: 0xa24, to: 0xa28, words: &[0xbf8208a3] },
            Edit {
                from: 0xa38,
                to: 0xb68,
                words: &[
                    0x063c3d28, 0x7c083728, 0x02943728, 0x02962b2a, 0x0236511b, 0x022a5515, 0x7c08334a, 0x0298334a,
                    0x029a294b, 0x02329519, 0x02289714, 0x7c08314c, 0x0294314c, 0x0296274d, 0x02309918, 0x02269b13,
                    0x7c082f4a, 0x022e9517, 0x02249712,
                ],
            },
            Edit { from: 0xd84, to: 0xd8c, words: &[0xd508014f, 0x00026f33] },
            Edit { from: 0xd90, to: 0xd94, words: &[0x0e549f4f] },
            Edit { from: 0xd98, to: 0xdb0, words: &[0x0e5454ff, 0xc8f42400, 0x0e605d2e, 0x085e54f2, 0x7e5e552f] },
            Edit { from: 0xddc, to: 0xde0, words: &[0xbf8207bf] },
            Edit {
                from: 0xdf0,
                to: 0xf20,
                words: &[
                    0x063c3d29, 0x7c083729, 0x02943729, 0x02962b2b, 0x0236531b, 0x022a5715, 0x7c08334a, 0x0298334a,
                    0x029a294b, 0x02329519, 0x02289714, 0x7c08314c, 0x0294314c, 0x0296274d, 0x02309918, 0x02269b13,
                    0x7c082f4a, 0x022e9517, 0x02249712,
                ],
            },
            Edit { from: 0x10f8, to: 0x1100, words: &[0xd508014f, 0x0002652e] },
            Edit { from: 0x1108, to: 0x110c, words: &[0x0e4a9f4f] },
            Edit { from: 0x1110, to: 0x1128, words: &[0x0e4a4aff, 0xc8f42400, 0x0e565329, 0x08544af2, 0x7e54552a] },
            Edit { from: 0x1154, to: 0x1158, words: &[0xbf8206eb] },
            Edit {
                from: 0x1168,
                to: 0x1298,
                words: &[
                    0x063c3d24, 0x7c083724, 0x02943724, 0x02962b26, 0x0236491b, 0x022a4d15, 0x7c08334a, 0x0298334a,
                    0x029a294b, 0x02329519, 0x02289714, 0x7c08314c, 0x0294314c, 0x0296274d, 0x02309918, 0x02269b13,
                    0x7c082f4a, 0x022e9517, 0x02249712,
                ],
            },
            Edit { from: 0x12d0, to: 0x12d4, words: &[0xbf8205db] },
            Edit { from: 0x1ab4, to: 0x1ab8, words: &[0xbf8204b2] },
            Edit { from: 0x1c44, to: 0x1c5c, words: &[0x0e26274e, 0x0e2a254e, 0x0e28294e] },
            Edit { from: 0x2068, to: 0x2070, words: &[0xbf8202a1] },
            Edit { from: 0x24a4, to: 0x24b0, words: &[0xbf8201af] },
            Edit { from: 0x24cc, to: 0x24d0, words: &[0xbf8201be] },
            Edit { from: 0x27f0, to: 0x27f8, words: &[0xbf820113] },
        ],
        tail: &[
            0x4a2c0081, 0x7c024280, 0xd5010049, 0x01a9e480, 0x02383880, 0x109c92ff, 0x3ea2f983, 0xbf8200c4,
            0x7e8202ff, 0x3f7c0000, 0xd5078042, 0x00028119, 0xd5078043, 0x00028118, 0xd5078044, 0x00028117,
            0xd5038042, 0x0001ff42, 0xbc800000, 0xd5038043, 0x0001ff43, 0xbc800000, 0xd5038044, 0x0001ff44,
            0xbc800000, 0x06808541, 0x06808740, 0x06808940, 0x7e805540, 0x10828141, 0x10848142, 0x10868143,
            0x10888144, 0xd4010064, 0x00023680, 0xd5010041, 0x01928349, 0xd5010045, 0x01922b1c, 0x7e8c0314,
            0x7e8e0313, 0x7e900312, 0x7e3a0315, 0xbf82f9f9, 0x7eb0030c, 0x7eb2030d, 0x7eb4030e, 0x7eb6030f,
            0x7eb80303, 0x7eba030b, 0x7ea00341, 0x7ea20342, 0x7ea40343, 0x7ea60344, 0x7ea80345, 0x7eaa0346,
            0x7eac0347, 0x7eae0348, 0x7e940280, 0x7e960280, 0x7e980280, 0xbee4037e, 0xbee50380, 0x7e180358,
            0x7e1a0359, 0x7e1c035a, 0x7e1e035b, 0x7e06035c, 0x7e16035d, 0x7e380354, 0xe0302008, 0x800e101c,
            0xbf82fd43, 0x0e06a103, 0x0e9a0712, 0x06949b4a, 0x0e9a0710, 0x06969b4b, 0x0e9a070d, 0x06989b4c,
            0x7ea00351, 0x7ea20352, 0x7ea40353, 0x7ea80355, 0x7eaa0356, 0x7eac0357, 0x81658165, 0xbf068465,
            0xbf850002, 0x7c22a080, 0xbf89ffe4, 0xbefe0364, 0x7e380345, 0x7e16034a, 0x7e18034b, 0x7e1a034c,
            0x7e1c0280, 0xbf82fe3a, 0x7eb00304, 0x7eb20305, 0x7eb40306, 0x7eb60307, 0x7eb80308, 0x7eba0309,
            0x7ebc030a, 0x7ea00341, 0x7ea20342, 0x7ea40343, 0x7ea60344, 0x7ea80345, 0x7eaa0346, 0x7eac0347,
            0x7eae0348, 0x7e940280, 0x7e960280, 0x7e980280, 0xbee4037e, 0xbee50380, 0x7e080358, 0x7e0a0359,
            0x7e0c035a, 0x7e0e035b, 0x7e10035c, 0x7e12035d, 0x7e14035e, 0x7e380354, 0x2c063885, 0xbf82fe24,
            0x0e9aa103, 0x06949b4a, 0x0e9aa104, 0x06969b4b, 0x0e9aa105, 0x06989b4c, 0x7ea00351, 0x7ea20352,
            0x7ea40353, 0x7ea80355, 0x7eaa0356, 0x7eac0357, 0x81658165, 0xbf068465, 0xbf850002, 0x7c22a080,
            0xbf89ffe5, 0xbefe0364, 0x7e380345, 0xf40c0026, 0xfa0001a0, 0x7e06034a, 0x7e08034b, 0x7e0a034c,
            0x7e0c0280, 0xbf8cc07f, 0xf0201f08, 0x00000300, 0xbf82fed1,
            // List 1: gate ordinary weight and fallback rank, then drop tiny ordinary weights.
            0x7c0c9f5e, 0x02505080, 0x02565680, 0x7c025a80, 0x02565680, 0x7c0250ff, 0x0da24260, 0x02505080,
            0x7c08432b, 0xbf82f753,
            // List 2: gate ordinary weight and fallback rank, then drop tiny ordinary weights.
            0x7c0c9f5e, 0x02525280, 0x02585880, 0x7c025c80, 0x02585880, 0x7c0252ff, 0x0da24260, 0x02525280,
            0x7c08432c, 0xbf82f837,
            // List 3: gate ordinary weight and fallback rank, then drop tiny ordinary weights.
            0x7c0c9f5e, 0x02484880, 0x024e4e80, 0x7c025280, 0x024e4e80, 0x7c0248ff, 0x0da24260, 0x02484880,
            0x7c084327, 0xbf82f90b,
            // The length of the scaled world-space camera up vector gives tanHalfFovY.
            // Scale it by twice the cell spacing / viewport height, then clamp.
            0xd508005e, 0x00002613, 0xd54b005e, 0x05782c16, 0xd54b005e, 0x05786231, 0x7ebc675e, 0x7e9e0c4a,
            0x109e9e43, 0x10bc9f5e, 0x06bcbd5e, 0x20bcbcff, 0x3c23d70a, 0x1ebcbcff, 0x3d800000, 0x8101c148,
            0xbf82f6af,
            // Guard the leading weight before taking its reciprocal.
            0x208036ff, 0x0da24260, 0x7e805540, 0xbf82ff38,
            // Guard the accumulated diffuse weight before taking its reciprocal.
            0x202e54ff, 0x0da24260, 0x7e2e5517, 0xbf82fb4a,
        ],
    },
    Patch {
        hash: 0x940c_2635_dc13_12f4,
        len: 0x3780,
        fnv: 0x7afd_b391_ad4c_18ce,
        on: |s| s.clean_gather,
        edits: &[
            Edit { from: 0x1258, to: 0x125c, words: &[0xbf820a06] },
            Edit { from: 0x13fc, to: 0x1404, words: &[0xd508014f, 0x00027737] },
            Edit { from: 0x1408, to: 0x140c, words: &[0x0e5c9f4f] },
            Edit { from: 0x1410, to: 0x1428, words: &[0x0e5c5cff, 0xc8f42400, 0x0e686532, 0x08665cf2, 0x7e665533] },
            Edit { from: 0x1454, to: 0x1458, words: &[0xbf820969] },
            Edit {
                from: 0x1468,
                to: 0x1598,
                words: &[
                    0x0646472d, 0x7c08412d, 0x0294412d, 0x02963d2f, 0x02405b20, 0x023c5f1e, 0x7c083f4a, 0x02983f4a,
                    0x029a374b, 0x023e951f, 0x0236971b, 0x7c08394c, 0x0294394c, 0x0296314d, 0x0238991c, 0x02309b18,
                    0x7c08334a, 0x02329519, 0x022e9717,
                ],
            },
            Edit { from: 0x17b4, to: 0x17bc, words: &[0xd508014f, 0x00027938] },
            Edit { from: 0x17c0, to: 0x17c4, words: &[0x0e5e9f4f] },
            Edit { from: 0x17c8, to: 0x17e0, words: &[0x0e5e5eff, 0xc8f42400, 0x0e6a6733, 0x08685ef2, 0x7e685534] },
            Edit { from: 0x180c, to: 0x1810, words: &[0xbf820885] },
            Edit {
                from: 0x1820,
                to: 0x1950,
                words: &[
                    0x0646472e, 0x7c08412e, 0x0294412e, 0x02963d30, 0x02405d20, 0x023c611e, 0x7c083f4a, 0x02983f4a,
                    0x029a374b, 0x023e951f, 0x0236971b, 0x7c08394c, 0x0294394c, 0x0296314d, 0x0238991c, 0x02309b18,
                    0x7c08334a, 0x02329519, 0x022e9717,
                ],
            },
            Edit { from: 0x1b2c, to: 0x1b34, words: &[0xd508014f, 0x00026f33] },
            Edit { from: 0x1b38, to: 0x1b3c, words: &[0x0e549f4f] },
            Edit { from: 0x1b40, to: 0x1b58, words: &[0x0e5454ff, 0xc8f42400, 0x0e605d2e, 0x085e54f2, 0x7e5e552f] },
            Edit { from: 0x1b84, to: 0x1b88, words: &[0xbf8207b1] },
            Edit {
                from: 0x1b98,
                to: 0x1cc8,
                words: &[
                    0x06464729, 0x7c084129, 0x02944129, 0x02963d2b, 0x02405320, 0x023c571e, 0x7c083f4a, 0x02983f4a,
                    0x029a374b, 0x023e951f, 0x0236971b, 0x7c08394c, 0x0294394c, 0x0296314d, 0x0238991c, 0x02309b18,
                    0x7c08334a, 0x02329519, 0x022e9717,
                ],
            },
            Edit { from: 0x1d00, to: 0x1d04, words: &[0xbf82069f] },
            Edit { from: 0x26a4, to: 0x26bc, words: &[0x0e2a2b4e, 0x0e4e4f4e, 0x0e50514e] },
            Edit { from: 0x28bc, to: 0x28c0, words: &[0xbf820482] },
            Edit { from: 0x28fc, to: 0x2900, words: &[0xbf8203cc] },
            Edit { from: 0x2e70, to: 0x2e74, words: &[0xbf820272] },
            Edit { from: 0x31ac, to: 0x31b8, words: &[0xbf8201bf] },
            Edit { from: 0x31d4, to: 0x31d8, words: &[0xbf8201ce] },
            Edit { from: 0x34f8, to: 0x3500, words: &[0xbf820123] },
        ],
        tail: &[
            0x4a340081, 0x7c024c80, 0xd5010049, 0x01a9e480, 0x02424280, 0x109c92ff, 0x3ea2f983, 0xbf8200c6,
            0x7e8202ff, 0x3f7c0000, 0xd5078042, 0x0002811f, 0xd5078043, 0x0002811c, 0xd5078044, 0x00028119,
            0xd5038042, 0x0001ff42, 0xbc800000, 0xd5038043, 0x0001ff43, 0xbc800000, 0xd5038044, 0x0001ff44,
            0xbc800000, 0x06808541, 0x06808740, 0x06808940, 0x7e805540, 0x10828141, 0x10848142, 0x10868143,
            0x10888144, 0xd4010064, 0x00024080, 0xd5010041, 0x01928349, 0xd5010045, 0x01923d21, 0x7e8c031b,
            0x7e8e0318, 0x7e900317, 0x7e44031e, 0xbf82f935, 0x7e364b18, 0x0e363749, 0xbf82fc31, 0x7eb00303,
            0x7eb20304, 0x7eb4030c, 0x7eb6030f, 0x7eb80310, 0x7eba0317, 0x7ea00341, 0x7ea20342, 0x7ea40343,
            0x7ea60344, 0x7ea80345, 0x7eaa0346, 0x7eac0347, 0x7eae0348, 0x7e940280, 0x7e960280, 0x7e980280,
            0xbee4037e, 0xbee50380, 0x7e060358, 0x7e080359, 0x7e18035a, 0x7e1e035b, 0x7e20035c, 0x7e2e035d,
            0x7e420354, 0x2c1c4285, 0xbf82fd72, 0x0e06a103, 0x0e9a070c, 0x06949b4a, 0x0e9a070d, 0x06969b4b,
            0x0e9a0704, 0x06989b4c, 0x7ea00351, 0x7ea20352, 0x7ea40353, 0x7ea80355, 0x7eaa0356, 0x7eac0357,
            0x81658165, 0xbf068465, 0xbf850002, 0x7c22a080, 0xbf89ffe5, 0xbefe0364, 0x7e420345, 0x7e18034a,
            0x7e1a034b, 0x7e1c034c, 0x7e1e0280, 0xbf82fe2a, 0x7eb00305, 0x7eb20306, 0x7eb40307, 0x7eb60308,
            0x7eb80309, 0x7eba030a, 0x7ebc030b, 0x7ea00341, 0x7ea20342, 0x7ea40343, 0x7ea60344, 0x7ea80345,
            0x7eaa0346, 0x7eac0347, 0x7eae0348, 0x7e940280, 0x7e960280, 0x7e980280, 0xbee4037e, 0xbee50380,
            0x7e0a0358, 0x7e0c0359, 0x7e0e035a, 0x7e10035b, 0x7e12035c, 0x7e14035d, 0x7e16035e, 0x7e420354,
            0x2c064285, 0xbf82fe14, 0x0e9aa103, 0x06949b4a, 0x0e9aa104, 0x06969b4b, 0x0e9aa105, 0x06989b4c,
            0x7ea00351, 0x7ea20352, 0x7ea40353, 0x7ea80355, 0x7eaa0356, 0x7eac0357, 0x81658165, 0xbf068465,
            0xbf850002, 0x7c22a080, 0xbf89ffe5, 0xbefe0364, 0x7e420345, 0xf40c002e, 0xfa0001a0, 0x7e06034a,
            0x7e08034b, 0x7e0a034c, 0x7e0c0280, 0xbf8cc07f, 0xf0201f08, 0x00000300, 0xbf82fec1,
            // List 1: gate ordinary weight and fallback rank, then drop tiny ordinary weights.
            0x7c0c9f5e, 0x025a5a80, 0x02606080, 0x7c026480, 0x02606080, 0x7c025aff, 0x0da24260, 0x025a5a80,
            0x7c084d30, 0xbf82f68d,
            // List 2: gate ordinary weight and fallback rank, then drop tiny ordinary weights.
            0x7c0c9f5e, 0x025c5c80, 0x02626280, 0x7c026680, 0x02626280, 0x7c025cff, 0x0da24260, 0x025c5c80,
            0x7c084d31, 0xbf82f771,
            // List 3: gate ordinary weight and fallback rank, then drop tiny ordinary weights.
            0x7c0c9f5e, 0x02525280, 0x02585880, 0x7c025c80, 0x02585880, 0x7c0252ff, 0x0da24260, 0x02525280,
            0x7c084d2c, 0xbf82f845,
            // The length of the scaled world-space camera up vector gives tanHalfFovY.
            // Scale it by twice the cell spacing / viewport height, then clamp.
            0xd508005e, 0x00002613, 0xd54b005e, 0x05782c16, 0xd54b005e, 0x05787239, 0x7ebc675e, 0x7e9e0c4a,
            0x109e9e43, 0x10bc9f5e, 0x06bcbd5e, 0x20bcbcff, 0x3c23d70a, 0x1ebcbcff, 0x3d800000, 0x8101c148,
            0xbf82f5e9,
            // Guard the leading weight before taking its reciprocal.
            0x208040ff, 0x0da24260, 0x7e805540, 0xbf82ff36,
            // Guard the accumulated diffuse weight before taking its reciprocal.
            0x203652ff, 0x0da24260, 0x7e36551b, 0xbf82fb7a,
        ],
    },
        activation::PATCH,
    ];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    const S_ENDPGM: u32 = 0xbf81_0000;
    const STOCK: Settings = Settings { stable_probes: false, clean_gather: false };
    const ALIASES: [u64; PATCHES.len()] =
        [0x6fd0_2cb3_4581_c50c, 0x5769_c4ec_4521_7a0d, 0x7708_f14b_6071_ff59, 0xb160_b0a2_eb45_505f];
    const NEIGHBOURS: [u64; 2] = [0x34fb_51b8_a031_2e82, 0x6bb4_93a3_9685_ddcc];

    fn text(words: &[u32], wave64: bool) -> Vec<String> {
        let code: Vec<u8> = words.iter().chain([&S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let mut lines: Vec<String> = crate::gfx10::decode(&code).unwrap().iter().map(|i| i.text(wave64)).collect();
        assert_eq!(lines.pop().unwrap(), "s_endpgm");
        lines
    }

    fn edit(hash: u64, from: usize) -> &'static Edit {
        let patch = PATCHES.iter().find(|p| p.hash == hash).unwrap();
        patch.edits.iter().find(|e| e.from == from).unwrap()
    }

    fn every_fix() -> Settings {
        Settings::from_vars(|_| Some("1".to_owned()))
    }

    fn only(name: &'static str) -> Settings {
        Settings::from_vars(move |key| (key == name).then(|| "1".to_owned()))
    }

    #[test]
    fn each_switch_is_off_unless_its_own_variable_turns_it_on() {
        let on = Settings { stable_probes: true, clean_gather: true };
        assert_eq!(Settings::from_vars(|_| None), STOCK);
        assert_eq!(only("LARP_GI_STABLE_PROBES"), Settings { stable_probes: true, ..STOCK });
        assert_eq!(only("LARP_GI_FG_CLEAN"), Settings { clean_gather: true, ..STOCK });
        for value in ["1", "on", "TRUE", " yes "] {
            assert_eq!(Settings::from_vars(|_| Some(value.to_owned())), on, "{value:?}");
        }
        for value in ["0", "off", "false", ""] {
            assert_eq!(Settings::from_vars(|_| Some(value.to_owned())), STOCK, "{value:?}");
        }
    }

    #[test]
    fn a_mixed_cell_takes_its_nearest_surface_when_even_and_its_farthest_when_odd() {
        let words = edit(0xb538_852f_58c9_9307, 0x598).words;
        assert_eq!(
            text(&words[15..18], true),
            ["v_mul_f32 v12, lit(0x3f900000), v10", "v_cmpx_gt_f32 exec, v11, v12"]
        );
        assert_eq!(f32::from_bits(0x3f90_0000), 1.125);
        assert_eq!(
            text(&words[19..30], true),
            [
                "v_xor_b32 v14, v1, v0",
                "v_and_b32 v14, 1, v14",
                "v_cmp_eq_u32 vcc, 0, v14",
                "v_cndmask_b32 v15, v11, v10, vcc",
                "v_cndmask_b32 v16, v8, v6, vcc",
                "v_cndmask_b32 v17, v9, v7, vcc",
                "v_mul_f32 v18, lit(0x3e000000), v15",
                "v_sub_f32 v19, v13, v15",
                "v_cmpx_gt_f32 exec, abs(v19), v18",
            ]
        );
        assert_eq!(f32::from_bits(0x3e00_0000), 0.125);
    }

    fn branch_target(at: usize, word: u32) -> usize {
        assert_eq!(word >> 16, 0xbf82);
        (at + 4).checked_add_signed(4 * (word as i16 as isize)).unwrap()
    }

    #[test]
    fn both_gathers_gate_ordinary_and_fallback_probes_symmetrically() {
        for (hash, setup, up_z, candidates) in [
            (0x2dc3_64df_5d32_78b8, 0x828, "v_fma_f32 v94, s49, s49, v94", [
                (0x9cc, 50, 54, 0xa24, 40, 43, 45, 33),
                (0xd84, 51, 55, 0xddc, 41, 44, 46, 33),
                (0x10f8, 46, 50, 0x1154, 36, 39, 41, 33),
            ]),
            (0x940c_2635_dc13_12f4, 0x1258, "v_fma_f32 v94, s57, s57, v94", [
                (0x13fc, 55, 59, 0x1454, 45, 48, 50, 38),
                (0x17b4, 56, 60, 0x180c, 46, 49, 51, 38),
                (0x1b2c, 51, 55, 0x1b84, 41, 44, 46, 38),
            ]),
        ] {
            let p = PATCHES.iter().find(|p| p.hash == hash).unwrap();
            let setup_start = (branch_target(setup, edit(hash, setup).words[0]) - p.len) / 4;
            assert_eq!(
                text(&p.tail[setup_start..setup_start + 16], false),
                [
                    "v_mul_f32 v94, s19, s19",
                    "v_fma_f32 v94, s22, s22, v94",
                    up_z,
                    "v_sqrt_f32 v94, v94",
                    "v_cvt_f32_u32 v79, s74",
                    "v_mul_f32 v79, s67, v79",
                    "v_mul_f32 v94, v94, v79",
                    "v_add_f32 v94, v94, v94",
                    "v_max_f32 v94, lit(0x3c23d70a), v94",
                    "v_min_f32 v94, lit(0x3d800000), v94",
                    "s_add_i32 s1, s72, -1",
                ],
            );
            let setup_return = setup_start + 16;
            assert_eq!(branch_target(p.len + 4 * setup_return, p.tail[setup_return]), setup + 4);
            for (from, plane, inv_depth, branch, weight, rank, normal, best) in candidates {
                assert_eq!(
                    text(edit(hash, from).words, false),
                    [format!("v_mul_f32 v79, abs(v{plane}), v{inv_depth}")],
                );
                let start = (branch_target(branch, edit(hash, branch).words[0]) - p.len) / 4;
                assert_eq!(
                    text(&p.tail[start..start + 9], false),
                    [
                        "v_cmp_ge_f32 vcc_lo, v94, v79".to_string(),
                        format!("v_cndmask_b32 v{weight}, 0, v{weight}, vcc_lo"),
                        format!("v_cndmask_b32 v{rank}, 0, v{rank}, vcc_lo"),
                        format!("v_cmp_lt_f32 vcc_lo, 0, v{normal}"),
                        format!("v_cndmask_b32 v{rank}, 0, v{rank}, vcc_lo"),
                        format!("v_cmp_lt_f32 vcc_lo, lit(0x0da24260), v{weight}"),
                        format!("v_cndmask_b32 v{weight}, 0, v{weight}, vcc_lo"),
                        format!("v_cmp_gt_f32 vcc_lo, v{rank}, v{best}"),
                    ],
                );
                assert_eq!(branch_target(p.len + 4 * (start + 9), p.tail[start + 9]), branch + 4);
            }
        }
    }

    #[test]
    fn both_gathers_bound_the_weight_reciprocals() {
        for (hash, diffuse, diffuse_weight, output, leading_weight) in [
            (0x2dc3_64df_5d32_78b8, 0x1ab4, 42, 23, 27),
            (0x940c_2635_dc13_12f4, 0x28bc, 41, 27, 32),
        ] {
            let p = PATCHES.iter().find(|p| p.hash == hash).unwrap();
            let leading = p.len + 7 * 4;
            for (from, jump, weight, dest) in [
                (leading, p.tail[7], leading_weight, 64),
                (diffuse, edit(hash, diffuse).words[0], diffuse_weight, output),
            ] {
                let start = (branch_target(from, jump) - p.len) / 4;
                assert_eq!(
                    text(&p.tail[start..start + 3], false),
                    [
                        format!("v_max_f32 v{dest}, lit(0x0da24260), v{weight}"),
                        format!("v_rcp_f32 v{dest}, v{dest}"),
                    ],
                );
                assert_eq!(branch_target(p.len + 4 * (start + 3), p.tail[start + 3]), from + 4);
            }
        }
    }

    #[test]
    fn probe_activation_keeps_layer_placement_stable_and_builds_a_prefix_sum() {
        const HASH: u64 = 0x39f0_e9ae_b156_a61c;
        let cdf = edit(HASH, 0x9d4);
        let edit = edit(HASH, 0xfd4);
        assert_eq!(cdf.to, 0x9d8);
        assert_eq!(text(cdf.words, false), ["v_add_f32 v11, v13, v8"]);
        assert_eq!(edit.to, 0xfd8);
        assert_eq!(edit.words, [0xbec3_0380]);
        for wave64 in [false, true] {
            assert_eq!(text(&[0x9343_0807], wave64), ["s_mul_i32 s67, s7, s8"]);
            assert_eq!(text(edit.words, wave64), ["s_mov_b32 s67, 0"]);
        }
        let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(PathBuf::from) else { return };
        let mut expected = shader(&corpus, HASH, STOCK).code;
        assert_eq!(expected[edit.from..edit.to], 0x9343_0807u32.to_le_bytes());
        expected[edit.from..edit.to].copy_from_slice(&edit.words[0].to_le_bytes());
        assert_eq!(expected[cdf.from..cdf.to], 0x0616_170du32.to_le_bytes());
        expected[cdf.from..cdf.to].copy_from_slice(&cdf.words[0].to_le_bytes());
        assert_eq!(shader(&corpus, HASH, only("LARP_GI_STABLE_PROBES")).code, expected);
    }

    #[test]
    fn emitted_activation_stores_the_prefix_in_its_cdf() {
        let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(PathBuf::from) else { return };
        let Some(dxc_dir) = std::env::var_os("LARP_TEST_DXC_DIR").map(PathBuf::from) else { return };
        let active = shader(&corpus, activation::PATCH.hash, only("LARP_GI_STABLE_PROBES"));
        let path = std::env::temp_dir().join(format!("gi_cdf_{}.dxil", std::process::id()));
        std::fs::write(&path, &active.dxil).unwrap();
        let dump = std::process::Command::new(dxc_dir.join(if cfg!(windows) { "dxc.exe" } else { "dxc" }))
            .arg("-dumpbin").arg(&path).output().unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(dump.status.success(), "{}", String::from_utf8_lossy(&dump.stderr));
        let ir = String::from_utf8(dump.stdout).unwrap();
        let defs: std::collections::BTreeMap<_, _> =
            ir.lines().filter_map(|line| line.trim().split_once(" = ")).collect();
        fn value_after<'a>(def: &'a str, prefix: &str) -> Option<&'a str> {
            def.strip_prefix(prefix)?.split_whitespace().next()
        }
        let stored = ir.lines().filter_map(|line| {
            let (value, address) = line.trim().strip_prefix("store i32 ")?.split_once(", i32 addrspace(3)* ")?;
            let addr = address.split(',').next()?;
            let add = value_after(defs.get(value)?, "bitcast float ")?;
            let (lhs, rhs) = defs.get(add)?.strip_prefix("fadd fast float ")?.split_once(", ")?;
            for (sample, previous) in [(lhs, rhs), (rhs, lhs)] {
                let sample = value_after(defs.get(sample)?, "bitcast i32 ")?;
                let phi = value_after(defs.get(previous)?, "bitcast i32 ")?;
                let phi = defs.get(phi)?.strip_prefix("phi i32 ")?;
                let mut incoming = phi.split("[ ").skip(1).filter_map(|v| v.split_once(','));
                let (first, _) = incoming.next()?;
                let (back, _) = incoming.next()?;
                let first_addr = defs.get(first)?.strip_prefix("load i32, i32 addrspace(3)* ")?.split(',').next()?;
                if back == value
                    && defs.get(first_addr)?.ends_with("@lds, i32 0, i32 2")
                    && defs.get(sample)?.starts_with("select i1 ")
                    && defs.get(addr)?.contains("@lds")
                {
                    return Some(());
                }
            }
            None
        }).count();
        assert_eq!(stored, 1, "the LDS CDF store must feed a sum seeded by w0");

        let cdf = |weights: &[f32]| {
            weights.iter().scan(0.0, |sum, &weight| {
                *sum += weight;
                Some(*sum)
            }).collect::<Vec<f32>>()
        };
        assert_eq!(cdf(&[4.0, 1.0, 2.0, 8.0]), [4.0, 5.0, 7.0, 15.0]);
        let equal = cdf(&[1.0, 1.0]);
        let first = (0..4096).filter(|&draw| 2.0 * (draw as f32 / 4096.0) < equal[0]).count();
        assert_eq!(first, 2048);
    }

    #[test]
    fn edits_are_sorted_and_stay_inside_the_program() {
        for p in &PATCHES {
            let mut end = 0;
            for e in p.edits {
                assert!(e.from >= end && e.from < e.to && e.to <= p.len, "{:016x} {:#x}", p.hash, e.from);
                assert_eq!((e.from % 4, e.to % 4), (0, 0));
                assert!(e.words.len() <= (e.to - e.from) / 4, "{:016x} {:#x}", p.hash, e.from);
                end = e.to;
            }
        }
    }

    #[test]
    fn a_program_of_the_same_length_keeps_its_code() {
        for p in &PATCHES {
            let mut code = vec![0; p.len];
            with_settings(every_fix(), || patch(p.hash, &mut code));
            assert_eq!(code, vec![0; p.len]);
        }
    }

    struct Shader {
        hash: u64,
        code: Vec<u8>,
        dxil: Vec<u8>,
        rules: [u8; 32],
        views: String,
    }

    fn title_bytes(corpus: &Path, hash: u64) -> Vec<u8> {
        let bytes = std::fs::read(corpus.join(format!("{hash:016x}.dxbc"))).unwrap();
        assert_eq!(super::super::hash(&Container::parse(&bytes).unwrap()), hash);
        bytes
    }

    fn shader(corpus: &Path, hash: u64, settings: Settings) -> Shader {
        shader_of(&title_bytes(corpus, hash), settings)
    }

    fn shader_of(bytes: &[u8], settings: Settings) -> Shader {
        let container = Container::parse(bytes).unwrap();
        with_settings(settings, || {
            let host = crate::emit::translate(bytes).unwrap();
            let native = crate::emit::translated_program(&container).unwrap();
            Shader {
                hash: super::super::hash(&container),
                code: crate::spill::patched_code(&native),
                rules: crate::emit::rules_for(bytes),
                views: format!("{:?} {:?} {:?}", host.static_views, host.promo_cbvs, host.flat_tables),
                dxil: host.dxil,
            }
        })
    }

    #[test]
    fn a_switch_changes_the_code_and_the_key_of_its_own_programs_alone() {
        let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(PathBuf::from) else { return };
        let on = every_fix();
        for hash in PATCHES.iter().map(|p| p.hash).chain(NEIGHBOURS) {
            let stock = shader(&corpus, hash, STOCK);
            for settings in [on, only("LARP_GI_FG_CLEAN"), only("LARP_GI_STABLE_PROBES")] {
                let now = shader(&corpus, hash, settings);
                let patched = PATCHES.iter().any(|p| p.hash == hash && (p.on)(settings));
                assert_eq!(now.code != stock.code, patched, "{hash:016x} {settings:?}");
                assert_eq!(now.dxil != stock.dxil, patched, "{hash:016x} {settings:?}");
                assert_eq!(now.rules != stock.rules, patched, "{hash:016x} {settings:?}");
                assert_eq!(now.views, stock.views, "{hash:016x} {settings:?}");
                if patched {
                    validate(&now);
                }
            }
        }
    }

    #[test]
    fn a_program_that_differs_in_one_bit_is_left_alone() {
        let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(PathBuf::from) else { return };
        for p in &PATCHES {
            let stock = shader(&corpus, p.hash, STOCK).code;
            with_settings(every_fix(), || {
                let mut code = stock.clone();
                patch(p.hash, &mut code);
                assert_eq!(code.len(), p.len + 4 * p.tail.len());
                assert_ne!(code[..p.len], stock[..]);
                let mut other = stock.clone();
                other[p.len - 1] ^= 1;
                let before = other.clone();
                patch(p.hash, &mut other);
                assert_eq!(other, before);
            });
        }
    }

    fn with_parts_swapped(bytes: &[u8], swapped: [FourCC; 2]) -> Vec<u8> {
        const PART_TABLE: usize = 0x20;
        let container = Container::parse(bytes).unwrap();
        let [a, b] = swapped.map(|name| {
            PART_TABLE + 4 * container.parts.iter().position(|part| part.fourcc == name).unwrap()
        });
        let mut out = bytes.to_vec();
        out[a..a + 4].copy_from_slice(&bytes[b..b + 4]);
        out[b..b + 4].copy_from_slice(&bytes[a..a + 4]);
        out
    }

    #[test]
    fn the_same_program_in_another_container_keeps_its_code_and_key_whatever_the_switches() {
        let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(PathBuf::from) else {
            eprintln!("NOTICE: skipping the reordered container checks (set LARP_CORPUS_DXBC_DIR to enforce)");
            return;
        };
        let on = every_fix();
        let stored = |container: &Container| {
            native_programs(container.part(FourCC::DXIL).unwrap().data).unwrap().remove(0).code
        };
        for (p, alias_hash) in PATCHES.iter().zip(ALIASES) {
            let title = title_bytes(&corpus, p.hash);
            let alias = with_parts_swapped(&title, [FourCC(*b"SFI0"), FourCC::ISG1]);
            let (title_container, alias_container) =
                (Container::parse(&title).unwrap(), Container::parse(&alias).unwrap());
            assert_eq!(super::super::hash(&alias_container), alias_hash);
            let code = stored(&alias_container);
            assert_eq!(code, stored(&title_container));
            assert_eq!((code.len(), super::super::code_key(&code)), (p.len, p.fnv));

            let title_stock = shader_of(&title, STOCK);
            let alias_stock = shader_of(&alias, STOCK);
            assert_eq!(alias_stock.code, title_stock.code);
            for settings in [STOCK, on, only("LARP_GI_FG_CLEAN"), only("LARP_GI_STABLE_PROBES")] {
                let named = format!("{:016x} {settings:?}", p.hash);
                let patched = (p.on)(settings);
                with_settings(settings, || {
                    assert_eq!(applies(&title_container, p.hash), patched, "{named}");
                    assert!(!applies(&alias_container, alias_hash), "{named}");
                });
                let title_now = shader_of(&title, settings);
                assert_eq!(title_now.code != title_stock.code, patched, "{named}");
                assert_eq!(title_now.rules != title_stock.rules, patched, "{named}");
                assert_eq!(title_now.dxil != title_stock.dxil, patched, "{named}");
                let alias_now = shader_of(&alias, settings);
                assert!(alias_now.code == alias_stock.code, "{named}");
                assert_eq!(alias_now.rules, alias_stock.rules, "{named}");
                assert!(alias_now.dxil == alias_stock.dxil, "{named}");
                assert_eq!(alias_now.views, alias_stock.views, "{named}");
            }
        }
    }

    fn validate(shader: &Shader) {
        let Some(dxv) = std::env::var_os("LARP_DXV") else { return };
        let path = std::env::temp_dir().join(format!("gi_probes_{}_{:016x}.dxil", std::process::id(), shader.hash));
        std::fs::write(&path, &shader.dxil).unwrap();
        let out = std::process::Command::new(dxv).arg(&path).output().unwrap();
        std::fs::remove_file(&path).unwrap();
        let said = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
        assert!(out.status.success() && said.contains("Validation succeeded"), "{:016x}: {said}", shader.hash);
    }
}
