use crate::primitives::{Kind, QuadInstance};
use crate::theme::{Rgba, vd};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiParams {
    pub lum_max: f32,
    pub text_gamma: f32,
    pub sheen_band: f32,
    pub rim_band: f32,
    pub rim_gain: f32,
    pub rim_min: f32,
    pub rim_max: f32,
}

impl Default for UiParams {
    fn default() -> Self {
        Self {
            lum_max: vd::GLASS_WORST_CASE.relative_luminance() as f32,
            text_gamma: 1.2,
            sheen_band: 0.18,
            rim_band: 0.35,
            rim_gain: 0.25,
            rim_min: vd::SHEEN_MIN,
            rim_max: vd::SHEEN_MAX,
        }
    }
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.max(0.0).powf(1.0 / 2.4) - 0.055
    }
}

pub fn srgb_decode_lut() -> [f32; 256] {
    std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0))
}

pub fn encode_unorm(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

pub fn unpack_rgba(c: u32) -> [f32; 4] {
    let u = Rgba::unpack(c);
    [
        u.r as f32 / 255.0,
        u.g as f32 / 255.0,
        u.b as f32 / 255.0,
        u.a as f32 / 255.0,
    ]
}

pub fn premultiplied_linear(c: [f32; 4]) -> [f32; 4] {
    [
        srgb_to_linear(c[0]) * c[3],
        srgb_to_linear(c[1]) * c[3],
        srgb_to_linear(c[2]) * c[3],
        c[3],
    ]
}

pub fn relative_luminance(c: [f32; 3]) -> f32 {
    c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722
}

pub fn clamp_luminance(c: [f32; 3], lum_max: f32) -> [f32; 3] {
    let l = relative_luminance(c);
    if l > lum_max {
        c.map(|v| v * (lum_max / l))
    } else {
        c
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
        lerp(a[3], b[3], t),
    ]
}

fn saturate(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

fn sign(v: f32) -> f32 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub fn glass_composite(background: [f32; 3], tint: [f32; 4], dim: f32) -> [f32; 3] {
    let t = [
        srgb_to_linear(tint[0]),
        srgb_to_linear(tint[1]),
        srgb_to_linear(tint[2]),
    ];
    lerp3(background.map(|v| v * dim), t, tint[3])
}

fn corner_radii(q: &QuadInstance) -> [f32; 4] {
    q.radii.map(|r| r as f32 * 0.25)
}

pub fn sd_round_rect(p: [f32; 2], r: [f32; 4], rad: [f32; 4]) -> f32 {
    let c = [(r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5];
    let he = [(r[2] - r[0]) * 0.5, (r[3] - r[1]) * 0.5];
    let d = [p[0] - c[0], p[1] - c[1]];
    let rr = if d[0] > 0.0 {
        if d[1] > 0.0 { rad[2] } else { rad[1] }
    } else if d[1] > 0.0 {
        rad[3]
    } else {
        rad[0]
    };
    let rr = rr.min(he[0].min(he[1]));
    let q = [d[0].abs() - he[0] + rr, d[1].abs() - he[1] + rr];
    let outside = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2)).sqrt();
    outside + q[0].max(q[1]).min(0.0) - rr
}

pub fn sd_octagon(p: [f32; 2], r: f32) -> f32 {
    let k = [-0.923_879_5_f32, 0.382_683_43_f32, 0.414_213_57_f32];
    let mut p = [p[0].abs(), p[1].abs()];
    let d1 = 2.0 * (k[0] * p[0] + k[1] * p[1]).min(0.0);
    p = [p[0] - d1 * k[0], p[1] - d1 * k[1]];
    let d2 = 2.0 * (-k[0] * p[0] + k[1] * p[1]).min(0.0);
    p = [p[0] - d2 * -k[0], p[1] - d2 * k[1]];
    p = [p[0] - p[0].clamp(-k[2] * r, k[2] * r), p[1] - r];
    (p[0] * p[0] + p[1] * p[1]).sqrt() * sign(p[1])
}

fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(a: [f32; 2], s: f32) -> [f32; 2] {
    [a[0] * s, a[1] * s]
}

pub fn sd_triangle(p: [f32; 2], p0: [f32; 2], p1: [f32; 2], p2: [f32; 2]) -> f32 {
    let (e0, e1, e2) = (sub(p1, p0), sub(p2, p1), sub(p0, p2));
    let (v0, v1, v2) = (sub(p, p0), sub(p, p1), sub(p, p2));
    let pq0 = sub(v0, scale(e0, (dot(v0, e0) / dot(e0, e0)).clamp(0.0, 1.0)));
    let pq1 = sub(v1, scale(e1, (dot(v1, e1) / dot(e1, e1)).clamp(0.0, 1.0)));
    let pq2 = sub(v2, scale(e2, (dot(v2, e2) / dot(e2, e2)).clamp(0.0, 1.0)));
    let s = sign(e0[0] * e2[1] - e0[1] * e2[0]);
    let d0 = [dot(pq0, pq0), s * (v0[0] * e0[1] - v0[1] * e0[0])];
    let d1 = [dot(pq1, pq1), s * (v1[0] * e1[1] - v1[1] * e1[0])];
    let d2 = [dot(pq2, pq2), s * (v2[0] * e2[1] - v2[1] * e2[0])];
    let d = [d0[0].min(d1[0]).min(d2[0]), d0[1].min(d1[1]).min(d2[1])];
    -d[0].sqrt() * sign(d[1])
}

pub fn sd_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2], half_width: f32) -> f32 {
    let pa = sub(p, a);
    let ba = sub(b, a);
    let h = saturate(dot(pa, ba) / dot(ba, ba).max(1e-6));
    let v = sub(pa, scale(ba, h));
    dot(v, v).sqrt() - half_width
}

fn shape_sdf(q: &QuadInstance, p: [f32; 2]) -> f32 {
    let r = q.rect;
    let c = [(r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5];
    let he = [(r[2] - r[0]) * 0.5, (r[3] - r[1]) * 0.5];
    match q.shape {
        1 => sd_octagon(sub(p, c), he[0].min(he[1])),
        2 => sd_triangle(p, [r[0], r[1]], [r[2], c[1]], [r[0], r[3]]),
        3 => sd_triangle(p, [r[2], r[1]], [r[2], r[3]], [r[0], c[1]]),
        4 => sd_triangle(p, [r[0], r[3]], [c[0], r[1]], [r[2], r[3]]),
        5 => sd_triangle(p, [r[0], r[1]], [c[0], r[3]], [r[2], r[1]]),
        _ => sd_round_rect(p, r, corner_radii(q)),
    }
}

pub fn primary_distance(q: &QuadInstance, p: [f32; 2]) -> f32 {
    match q.kind() {
        Kind::Glyph => 0.0,
        Kind::SparklineSeg => sd_segment(
            p,
            [q.rect[0], q.rect[1]],
            [q.rect[2], q.rect[3]],
            q.stroke * 0.5,
        ),
        _ => shape_sdf(q, p),
    }
}

pub fn gradient_srgba(q: &QuadInstance, p: [f32; 2]) -> [f32; 4] {
    let angle = q.param.to_radians();
    let dir = [angle.sin(), -angle.cos()];
    let size = [q.rect[2] - q.rect[0], q.rect[3] - q.rect[1]];
    let len = (size[0] * dir[0]).abs() + (size[1] * dir[1]).abs();
    let c = [(q.rect[0] + q.rect[2]) * 0.5, (q.rect[1] + q.rect[3]) * 0.5];
    let t = saturate(dot(sub(p, c), dir) / len.max(1e-3) + 0.5);
    let [c0, c1, c2] = q.color.map(unpack_rgba);
    if t < 0.5 {
        lerp4(c0, c1, t * 2.0)
    } else {
        lerp4(c1, c2, t * 2.0 - 1.0)
    }
}

pub fn round_f16(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let abs = bits & 0x7fff_ffff;
    if x.is_nan() {
        return x;
    }
    if abs >= 0x477f_f000 {
        return f32::from_bits(sign | 0x7f80_0000);
    }
    if abs < 0x3880_0000 {
        let q = (f32::from_bits(abs) * 16_777_216.0).round_ties_even() / 16_777_216.0;
        return f32::from_bits(sign | q.to_bits());
    }
    let lsb = (abs >> 13) & 1;
    f32::from_bits(sign | ((abs + 0x0fff + lsb) & !0x1fff))
}

#[derive(Clone, Debug)]
pub struct Plane {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<[f32; 3]>,
}

impl Plane {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            texels: vec![[0.0; 3]; (width * height) as usize],
        }
    }

    pub fn from_srgb8(width: u32, height: u32, rgba: &[u8]) -> Self {
        let lut = srgb_decode_lut();
        let texels = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| [lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize]])
            .collect();
        Self {
            width,
            height,
            texels,
        }
    }

    fn texel(&self, x: i32, y: i32) -> [f32; 3] {
        let x = x.clamp(0, self.width as i32 - 1) as u32;
        let y = y.clamp(0, self.height as i32 - 1) as u32;
        self.texels[(y * self.width + x) as usize]
    }

    pub fn sample(&self, uv: [f32; 2]) -> [f32; 3] {
        let x = uv[0] * self.width as f32 - 0.5;
        let y = uv[1] * self.height as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (ix, iy) = (x0 as i32, y0 as i32);
        let a = self.texel(ix, iy);
        let b = self.texel(ix + 1, iy);
        let c = self.texel(ix, iy + 1);
        let d = self.texel(ix + 1, iy + 1);
        std::array::from_fn(|i| lerp(lerp(a[i], b[i], fx), lerp(c[i], d[i], fx), fy))
    }
}

fn add3(a: [f32; 3], b: [f32; 3], w: f32) -> [f32; 3] {
    [a[0] + b[0] * w, a[1] + b[1] * w, a[2] + b[2] * w]
}

pub fn kawase_down(src: &Plane, uv: [f32; 2], offset: f32) -> [f32; 3] {
    let h = [
        0.5 * offset / src.width as f32,
        0.5 * offset / src.height as f32,
    ];
    let mut s = src.sample(uv).map(|v| v * 4.0);
    s = add3(s, src.sample([uv[0] - h[0], uv[1] - h[1]]), 1.0);
    s = add3(s, src.sample([uv[0] + h[0], uv[1] + h[1]]), 1.0);
    s = add3(s, src.sample([uv[0] + h[0], uv[1] - h[1]]), 1.0);
    s = add3(s, src.sample([uv[0] - h[0], uv[1] + h[1]]), 1.0);
    s.map(|v| v * 0.125)
}

pub fn kawase_up(src: &Plane, uv: [f32; 2], offset: f32) -> [f32; 3] {
    let h = [
        0.5 * offset / src.width as f32,
        0.5 * offset / src.height as f32,
    ];
    let taps: [([f32; 2], f32); 8] = [
        ([-2.0 * h[0], 0.0], 1.0),
        ([-h[0], h[1]], 2.0),
        ([0.0, 2.0 * h[1]], 1.0),
        ([h[0], h[1]], 2.0),
        ([2.0 * h[0], 0.0], 1.0),
        ([h[0], -h[1]], 2.0),
        ([0.0, -2.0 * h[1]], 1.0),
        ([-h[0], -h[1]], 2.0),
    ];
    let mut s = [0.0; 3];
    for (o, w) in taps {
        s = add3(s, src.sample([uv[0] + o[0], uv[1] + o[1]]), w);
    }
    s.map(|v| v / 12.0)
}

pub fn rim_alpha(edge_alpha: f32, sheen: f32, top: f32, params: &UiParams) -> f32 {
    (edge_alpha + sheen * top * params.rim_gain).clamp(params.rim_min, params.rim_max)
}

pub struct ShadeInputs<'a> {
    pub params: UiParams,
    pub viewport: [f32; 2],
    pub blur_offset: f32,
    pub clips: &'a [[f32; 4]],
    pub atlas: &'a [u8],
    pub atlas_size: u32,
    pub glass_blur: Option<&'a Plane>,
}

pub fn shade(q: &QuadInstance, inputs: &ShadeInputs, p: [f32; 2], d: f32, w: f32) -> [f32; 4] {
    let w = w.max(1e-3);
    let cov = saturate(0.5 - d / w);
    let cr = inputs.clips[q.clip as usize];
    let inside = p[0] >= cr[0] && p[1] >= cr[1] && p[0] < cr[2] && p[1] < cr[3];
    let opacity = if inside {
        q.opacity as f32 / 255.0
    } else {
        0.0
    };
    if opacity == 0.0 {
        return [0.0; 4];
    }
    let c0 = unpack_rgba(q.color[0]);
    let c1 = unpack_rgba(q.color[1]);
    let o = match q.kind() {
        Kind::Solid | Kind::SparklineSeg => premultiplied_linear(c0).map(|v| v * cov),
        Kind::Gradient => premultiplied_linear(gradient_srgba(q, p)).map(|v| v * cov),
        Kind::Border => {
            let ring = saturate(cov - saturate(0.5 - (d + q.stroke) / w));
            let ring_c = premultiplied_linear(c0).map(|v| v * ring);
            let g = if q.param > 0.0 && d > 0.0 {
                saturate(1.0 - d / q.param)
            } else {
                0.0
            };
            let glow_c = premultiplied_linear(c1).map(|v| v * (g * g));
            std::array::from_fn(|i| ring_c[i] + glow_c[i] * (1.0 - ring_c[3]))
        }
        Kind::Glass => {
            let height = (q.rect[3] - q.rect[1]).max(1.0);
            let yl = (p[1] - q.rect[1]) / height;
            let sheen = q.sheen as f32 / 255.0;
            let wash = saturate(1.0 - yl / inputs.params.sheen_band);
            let bg = match inputs.glass_blur {
                Some(c) => {
                    let uv = [p[0] / inputs.viewport[0], p[1] / inputs.viewport[1]];
                    kawase_up(c, uv, inputs.blur_offset)
                }
                None => [0.0; 3],
            };
            let mut col = glass_composite(bg, c0, q.param);
            col = lerp3(col, [1.0; 3], sheen * 0.5 * wash * wash);
            col = clamp_luminance(col, inputs.params.lum_max);
            let rim = saturate(cov - saturate(0.5 - (d + q.stroke) / w));
            let top = saturate(1.0 - yl / inputs.params.rim_band);
            let rim_a = rim_alpha(c1[3], sheen, top, &inputs.params);
            let edge = [
                srgb_to_linear(c1[0]),
                srgb_to_linear(c1[1]),
                srgb_to_linear(c1[2]),
            ];
            col = lerp3(col, edge, rim * rim_a);
            [col[0] * cov, col[1] * cov, col[2] * cov, cov]
        }
        Kind::Glyph => {
            let tx = (q.uv[0] as f32 + (p[0] - q.rect[0]).floor()) as i64;
            let ty = (q.uv[1] as f32 + (p[1] - q.rect[1]).floor()) as i64;
            let n = inputs.atlas_size as i64;
            let a = if (0..n).contains(&tx) && (0..n).contains(&ty) {
                inputs.atlas[(ty * n + tx) as usize] as f32 / 255.0
            } else {
                0.0
            };
            let a = a.powf(inputs.params.text_gamma) * c0[3];
            [
                srgb_to_linear(c0[0]) * a,
                srgb_to_linear(c0[1]) * a,
                srgb_to_linear(c0[2]) * a,
                a,
            ]
        }
    };
    o.map(|v| v * opacity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::pack_radius;
    use bytemuck::Zeroable;

    #[test]
    fn srgb_round_trip_is_identity_for_every_byte() {
        let lut = srgb_decode_lut();
        for v in 0..=255u8 {
            assert_eq!(encode_unorm(linear_to_srgb(lut[v as usize])), v);
        }
    }

    #[test]
    fn f16_rounding_matches_ieee_half() {
        assert_eq!(round_f16(1.0), 1.0);
        assert_eq!(round_f16(1.0 + 1.0 / 2048.0), 1.0);
        assert_eq!(round_f16(1.0 + 3.0 / 2048.0), 1.0 + 2.0 / 1024.0);
        assert_eq!(round_f16(1.0 + 1.5 / 1024.0), 1.0 + 2.0 / 1024.0);
        assert_eq!(round_f16(0.1), 0.099_975_586);
        assert_eq!(round_f16(1e-6), 1.013_279e-6);
        assert_eq!(round_f16(70_000.0), f32::INFINITY);
    }

    #[test]
    fn round_rect_sdf_is_signed_distance() {
        let r = [0.0, 0.0, 100.0, 40.0];
        let rad = [10.0; 4];
        assert!((sd_round_rect([50.0, 20.0], r, rad) + 20.0).abs() < 1e-4);
        assert!((sd_round_rect([105.0, 20.0], r, rad) - 5.0).abs() < 1e-4);
        let corner = sd_round_rect([0.0, 0.0], r, rad);
        assert!((corner - (2.0f32.sqrt() * 10.0 - 10.0)).abs() < 1e-4);
    }

    #[test]
    fn segment_and_triangle_sdfs_have_zero_on_the_edge() {
        assert!(sd_segment([5.0, 1.0], [0.0, 0.0], [10.0, 0.0], 1.0).abs() < 1e-6);
        let t = sd_triangle([0.0, 5.0], [0.0, 0.0], [10.0, 5.0], [0.0, 10.0]);
        assert!(t.abs() < 1e-5, "{t}");
        assert!(sd_triangle([2.0, 5.0], [0.0, 0.0], [10.0, 5.0], [0.0, 10.0]) < 0.0);
        assert!(sd_octagon([0.0, 10.0], 10.0).abs() < 1e-5);
    }

    #[test]
    fn gradient_runs_along_the_css_angle() {
        let mut q = QuadInstance::zeroed();
        q.rect = [0.0, 0.0, 100.0, 100.0];
        q.param = 90.0;
        q.color = [
            Rgba::hex(0x000000).pack(),
            Rgba::hex(0x808080).pack(),
            Rgba::hex(0xFFFFFF).pack(),
        ];
        assert!(gradient_srgba(&q, [0.0, 50.0])[0] < 1e-6);
        assert!((gradient_srgba(&q, [100.0, 50.0])[0] - 1.0).abs() < 1e-6);
        assert!((gradient_srgba(&q, [50.0, 50.0])[0] - 128.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn glass_clamp_holds_text_contrast_on_a_white_backdrop() {
        let p = UiParams::default();
        let col = clamp_luminance(
            glass_composite(
                [1.0; 3],
                unpack_rgba(vd::GLASS_TINT_SHEET.pack()),
                vd::GLASS_DIM,
            ),
            p.lum_max,
        );
        assert!(relative_luminance(col) <= p.lum_max + 1e-6);
        let tertiary = vd::TEXT_TERTIARY.relative_luminance() as f32;
        assert!((tertiary + 0.05) / (relative_luminance(col) + 0.05) >= 4.5);
    }

    #[test]
    fn clip_and_opacity_zero_the_output() {
        let mut q = QuadInstance::zeroed();
        q.rect = [0.0, 0.0, 10.0, 10.0];
        q.radii = [pack_radius(0.0); 4];
        q.color[0] = Rgba::hex(0xFFFFFF).pack();
        q.opacity = 255;
        let clips = [[0.0, 0.0, 5.0, 5.0]];
        let inputs = ShadeInputs {
            params: UiParams::default(),
            viewport: [10.0, 10.0],
            blur_offset: 1.0,
            clips: &clips,
            atlas: &[],
            atlas_size: 0,
            glass_blur: None,
        };
        assert_eq!(shade(&q, &inputs, [2.5, 2.5], -2.0, 1.0), [1.0; 4]);
        assert_eq!(shade(&q, &inputs, [7.5, 2.5], -2.0, 1.0), [0.0; 4]);
    }

    #[test]
    fn top_rim_highlight_stays_between_four_and_ten_percent_white() {
        let params = UiParams::default();
        let edge = vd::GLASS_EDGE.a as f32 / 255.0;
        for sheen in [0.0f32, 0.06, 0.08, 0.5, 1.0] {
            for top in [0.0f32, 0.5, 1.0] {
                let a = rim_alpha(edge, sheen, top, &params);
                assert!((0.04..=0.10).contains(&a), "sheen {sheen} top {top} -> {a}");
            }
        }
        assert!(rim_alpha(edge, 0.08, 1.0, &params) > rim_alpha(edge, 0.08, 0.0, &params));
    }
}
