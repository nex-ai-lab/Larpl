use super::{Edit, Patch};

pub(super) const PLACEMENT_HASH: u64 = 0xb538_852f_58c9_9307;

pub(super) const PATCH: Patch = Patch {
    hash: 0x39f0_e9ae_b156_a61c,
    len: 0x517c0,
    fnv: 0x8631_d364_a1b0_2e46,
    on: |s| s.stable_probes,
    edits: &[
        // Store w0 + ... + wi. v8 already includes w0, unlike the old v11 accumulator.
        Edit { from: 0x9d4, to: 0x9d8, words: &[0x0616_110d] },
        // Keep frame variation out of layer 1..3 placement.
        Edit { from: 0xfd4, to: 0xfd8, words: &[0xbec3_0380] },
    ],
    tail: &[],
};


// b538's 32px reduction discards sky. Before the existing depth-spread branch,
// inspect raw reversed-Z in four-pixel batches. A zero pins that lane to the
// nearest finite extremum (v6:v7) and takes the lane out of the retry path.
// No-sky lanes resume the existing test at 0x5dc. The scan lives in its NOP pad
// and clamps the final row/column to the active viewport. Keep the stock 8px
// depth-map path, which uses a 16px parent tile.
const SKY_EDITS: &[Edit] = &[
    Edit { from: 0x5d4, to: 0x5dc, words: &[0xbf82_006e] },
    Edit {
        from: 0x790,
        to: 0x990,
        words: &[
        0xbf06884b, 0xbf85002f, 0x7c221680, 0xbf88007c, 0xd5690010, 0x00009700, 0xd5690011, 0x00009701,
        0x7e240f04, 0x7e260f05, 0xbe810380, 0x93024b4b, 0x8086814b, 0xbe87134b, 0x87030601, 0x4a282003,
        0x26282514, 0x90030701, 0x4a2a2203, 0x262a2715, 0x4a2c2881, 0x7e2e0315, 0x4a342882, 0x7e360315,
        0x4a382883, 0x7e3a0315, 0x262c2516, 0x2634251a, 0x2638251c, 0xf0001108, 0x00040e14, 0xf0001108,
        0x00040f16, 0xf0001108, 0x00041e1a, 0xf0001108, 0x00041f1c, 0xbf8c3f70, 0x1e1c1f0e, 0x1e3c3f1e,
        0x1e1c3d0e, 0x7c0a1c80, 0x02040506, 0x02060707, 0x87fe6a7e, 0xbf880052, 0x80018401, 0xbf0a0201,
        0xbf85ffdd, 0x101814ff, 0x3f900000, 0xbf82ff5f,
        ],
    },
];

pub(super) fn place_sky(code: &mut [u8]) {
    for edit in SKY_EDITS {
        let words = edit.words.iter().copied().chain(std::iter::repeat(super::super::S_NOP));
        for (at, word) in (edit.from..edit.to).step_by(4).zip(words) {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}
