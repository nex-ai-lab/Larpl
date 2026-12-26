use bytemuck::{Pod, Zeroable};
use larp_ui::primitives::MAX_GLASS;
use larp_ui::shade::UiParams;

pub const UI_CONSTANT_DWORDS: usize = 16;
pub const GLASS_CONSTANT_DWORDS: usize = 8 + 4 * MAX_GLASS;
pub const RESOLVE_CONSTANT_DWORDS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct UiConstants {
    pub viewport: [f32; 2],
    pub glass_texel: [f32; 2],
    pub lum_max: f32,
    pub text_gamma: f32,
    pub blur_offset: f32,
    pub output_scale: f32,
    pub sheen_band: f32,
    pub rim_band: f32,
    pub rim_gain: f32,
    pub rim_min: f32,
    pub rim_max: f32,
    pub instance_base: u32,
    pub quad_count: u32,
    pub clip_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiShape {
    pub width: u32,
    pub height: u32,
    pub glass: (u32, u32),
    pub blur_offset: f32,
    pub output_scale: f32,
    pub quad_count: u32,
    pub clip_count: u32,
}

impl UiConstants {
    pub fn new(shape: UiShape, params: UiParams) -> Self {
        Self {
            viewport: [shape.width as f32, shape.height as f32],
            glass_texel: [1.0 / shape.glass.0 as f32, 1.0 / shape.glass.1 as f32],
            lum_max: params.lum_max,
            text_gamma: params.text_gamma,
            blur_offset: shape.blur_offset,
            output_scale: shape.output_scale,
            sheen_band: params.sheen_band,
            rim_band: params.rim_band,
            rim_gain: params.rim_gain,
            rim_min: params.rim_min,
            rim_max: params.rim_max,
            instance_base: 0,
            quad_count: shape.quad_count,
            clip_count: shape.clip_count,
        }
    }

    pub fn dwords(&self) -> &[u32] {
        bytemuck::cast_slice(bytemuck::bytes_of(self))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GlassConstants {
    pub src_texel: [f32; 2],
    pub dst_texel: [f32; 2],
    pub offset: f32,
    pub src_scale: f32,
    pub roi_count: u32,
    pub pad: u32,
    pub rois: [[i32; 4]; MAX_GLASS],
}

impl GlassConstants {
    pub fn dwords(&self) -> &[u32] {
        bytemuck::cast_slice(bytemuck::bytes_of(self))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ResolveConstants {
    pub mode: u32,
    pub paper_white_nits: f32,
    pub origin: [u32; 2],
    pub size: [u32; 2],
    pub pad: [u32; 2],
}

impl ResolveConstants {
    pub fn fits(&self, extents: [[u64; 2]; 3]) -> bool {
        (0..2).all(|i| {
            self.size[i] > 0
                && u64::from(self.size[i]) <= extents[0][i]
                && self.origin[i]
                    .checked_add(self.size[i])
                    .is_some_and(|v| u64::from(v) <= extents[1][i].min(extents[2][i]))
        })
    }
    pub fn dwords(&self) -> &[u32] {
        bytemuck::cast_slice(bytemuck::bytes_of(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_extent() {
        let mut c: ResolveConstants = bytemuck::Zeroable::zeroed();
        c.size = [3, 5];
        c.origin = [4, 6];
        let ext = [[3, 5], [7, 11], [7, 11]];
        assert!(c.fits(ext));
        for n in 0..3 {
            let mut e = ext;
            e[n][0] -= 1;
            assert!(!c.fits(e))
        }
        c.origin[1] = u32::MAX;
        assert!(!c.fits(ext));
    }
    #[test]
    fn constants_match_the_root_signature_sizes() {
        assert_eq!(std::mem::size_of::<UiConstants>(), UI_CONSTANT_DWORDS * 4);
        assert_eq!(
            std::mem::size_of::<GlassConstants>(),
            GLASS_CONSTANT_DWORDS * 4
        );
        assert_eq!(
            std::mem::size_of::<ResolveConstants>(),
            RESOLVE_CONSTANT_DWORDS * 4
        );
        assert_eq!(std::mem::offset_of!(GlassConstants, rois), 32);
        const {
            assert!(UI_CONSTANT_DWORDS + 2 + 2 < 64);
            assert!(GLASS_CONSTANT_DWORDS + 1 < 64);
        }
    }

    #[test]
    fn rim_band_and_counts_reach_the_shader() {
        let c = UiConstants::new(
            UiShape {
                width: 3840,
                height: 2160,
                glass: (1920, 1080),
                blur_offset: 2.0,
                output_scale: 1.0,
                quad_count: 900,
                clip_count: 3,
            },
            UiParams::default(),
        );
        let p = UiParams::default();
        assert_eq!((c.rim_min, c.rim_max), (p.rim_min, p.rim_max));
        assert!(c.rim_min >= 0.04 && c.rim_max <= 0.10);
        assert_eq!((c.quad_count, c.clip_count, c.instance_base), (900, 3, 0));
    }
}
