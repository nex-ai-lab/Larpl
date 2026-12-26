//! Optional Agility features, queried once per host device.
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

// The pinned Windows bindings predate these retail feature IDs.
const UAV_OF_DEPTH_STENCIL: D3D12_FEATURE = D3D12_FEATURE(81);
pub(crate) const USE_TIGHT_ALIGNMENT: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAGS(0x400);
const TIGHT_ALIGNMENT: D3D12_FEATURE = D3D12_FEATURE(54);

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Capabilities {
    pub uav_of_depth_stencil: bool,
    pub d32s8_interleaved: bool,
    pub r16_store: bool,
    pub r32_store: bool,
    pub tight_alignment_tier: u32,
    pub max_mesh_1d: u32,
}

impl Capabilities {
    /// The typed depth and shader views used by the two single-plane producers.
    /// Interleaved stencil needs a different shader contract and is never selected here.
    pub fn depth_casts(self, format: u32, samples: u32) -> Option<[u32; 3]> {
        if !self.uav_of_depth_stencil || samples != 1 {
            return None;
        }
        match format {
            53 | 55 if self.r16_store => Some([55, 56, 57]),
            39 | 40 if self.r32_store => Some([40, 41, 42]),
            _ => None,
        }
    }

    /// Only for committed resources with default alignment, no cross-adapter
    /// sharing and no reserved/tiled layout. Leave placed heap contracts alone.
    pub fn committed_flags(self, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_FLAGS {
        if self.tight_alignment_tier >= 1 && !flags.contains(D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER) {
            flags | USE_TIGHT_ALIGNMENT
        } else {
            flags
        }
    }

    pub fn query(device: &ID3D12Device) -> Self {
        // The payloads are two BOOLs and one tier enum respectively.
        let mut depth = [0u32; 2];
        let mut tier = 0u32;
        // SAFETY: Both buffers match the size and alignment of the SDK payloads.
        let (depth_ok, tight_ok) = unsafe {
            (
                device.CheckFeatureSupport(UAV_OF_DEPTH_STENCIL, depth.as_mut_ptr().cast(), size_of_val(&depth) as u32),
                device.CheckFeatureSupport(TIGHT_ALIGNMENT, (&raw mut tier).cast(), size_of_val(&tier) as u32),
            )
        };
        Self {
            uav_of_depth_stencil: depth_ok.is_ok() && depth[0] != 0,
            d32s8_interleaved: depth_ok.is_ok() && depth[1] != 0,
            r16_store: typed_store(device, DXGI_FORMAT_R16_UNORM) && typed_store(device, DXGI_FORMAT_R16_UINT),
            r32_store: typed_store(device, DXGI_FORMAT_R32_FLOAT) && typed_store(device, DXGI_FORMAT_R32_UINT),
            max_mesh_1d: crate::byteviews::options22(device).map_or(65_535, |o| o[3].max(65_535)),
            tight_alignment_tier: if tight_ok.is_ok() { tier } else { 0 },
        }
    }
}

fn typed_store(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: plain input/output query with its exact payload size.
    unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32)
    }
    .is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tight_alignment_requires_tier_one_and_local_resources() {
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(Capabilities::default().committed_flags(uav), uav);
        let caps = Capabilities { tight_alignment_tier: 1, ..Default::default() };
        assert_eq!(caps.committed_flags(uav), uav | USE_TIGHT_ALIGNMENT);
        let shared = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
        assert_eq!(caps.committed_flags(shared), shared);
    }

    #[test]
    fn native_depth_uav_requires_one_plane_one_sample_and_typed_store() {
        let caps = Capabilities {
            uav_of_depth_stencil: true,
            r16_store: true,
            r32_store: true,
            ..Default::default()
        };
        for (fmt, casts) in [(39, [40, 41, 42]), (40, [40, 41, 42]), (53, [55, 56, 57]), (55, [55, 56, 57])] {
            assert_eq!(caps.depth_casts(fmt, 1), Some(casts));
            assert_eq!(Capabilities { uav_of_depth_stencil: false, ..caps }.depth_casts(fmt, 1), None);
            assert_eq!(caps.depth_casts(fmt, 4), None);
            let missing = Capabilities { r16_store: fmt < 53, r32_store: fmt >= 53, ..caps };
            assert_eq!(missing.depth_casts(fmt, 1), None);
        }
        for fmt in [19, 20, 44, 45, 118, 41, 56] {
            assert_eq!(caps.depth_casts(fmt, 1), None);
            assert_eq!(Capabilities { d32s8_interleaved: true, ..caps }.depth_casts(fmt, 1), None);
        }
    }
}
