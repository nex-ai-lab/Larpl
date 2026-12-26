use super::reservoir::{StorageError, Switch, feature};
use windows::Win32::Graphics::Direct3D12::*;

pub const ENTRIES: u32 = 1 << 22;
pub const BUFFER_SIZES: [u64; 3] = [ENTRIES as u64 * 8, ENTRIES as u64 * 16, ENTRIES as u64 * 16];
pub const CACHE_BYTES: u64 = BUFFER_SIZES[0] + BUFFER_SIZES[1] + BUFFER_SIZES[2];
pub const STAGE_CLEAR: u32 = 0;
pub const STAGE_CLAIM: u32 = 1;
pub const STAGE_ACCUMULATE: u32 = 2;
pub const STAGE_RESOLVE: u32 = 3;
pub const STAGE_QUERY: u32 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct CacheEntry {
    pub key: u64,
    pub accumulated: [u32; 4],
    pub resolved: [f32; 4],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct CacheVertex {
    pub position: [f32; 3],
    pub distance_to_eye: f32,
    pub normal: [f32; 3],
    pub roughness: f32,
    pub radiance: [f32; 3],
    pub footprint: f32,
    pub maximum_cell_width: f32,
    pub flags: u32,
    pub padding: [u32; 2],
}

const _: () = {
    assert!(size_of::<CacheEntry>() == 40);
    assert!(std::mem::offset_of!(CacheEntry, accumulated) == 8);
    assert!(std::mem::offset_of!(CacheEntry, resolved) == 24);
    assert!(size_of::<CacheVertex>() == 64);
    assert!(CACHE_BYTES == 160 * 1024 * 1024);
};

static CACHE: Switch = Switch::new("LARP_PT_RADIANCE_CACHE");

pub fn set_pt_radiance_cache_enabled(enabled: bool) {
    CACHE.set(enabled);
    super::reuse::release_unasked();
}

pub fn pt_radiance_cache_enabled() -> bool {
    switch_state() & 1 != 0
}

pub(super) fn switch_state() -> u64 {
    CACHE.get()
}

pub(super) fn check_int64(device: &ID3D12Device) -> Result<(), StorageError> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    feature(device, D3D12_FEATURE_D3D12_OPTIONS1, &mut options)?;
    if !options.Int64ShaderOps.as_bool() {
        return Err(StorageError::Int64ShaderOps);
    }
    Ok(())
}

pub fn dispatch_grid(items: u32) -> Option<[u32; 3]> {
    let groups = items.div_ceil(64);
    match groups {
        0 => None,
        1..=1024 => Some([groups, 1, 1]),
        _ => Some([1024, groups.div_ceil(1024), 1]),
    }
}
