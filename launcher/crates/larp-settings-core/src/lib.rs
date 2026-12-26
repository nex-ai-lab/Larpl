//! Shared setting metadata, startup decisions and portable configuration for Larp.

#![forbid(unsafe_code)]

pub mod lock;
pub mod pipeline;
pub mod presets;
pub mod registry;
pub mod toml;

pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

pub fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
