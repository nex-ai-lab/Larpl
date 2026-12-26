use crate::blur::{BlurPlan, level_sizes};
use crate::primitives::{FramePacket, SLOT_BITS};
use crate::shade::{
    Plane, ShadeInputs, UiParams, encode_unorm, kawase_down, kawase_up, linear_to_srgb,
    primary_distance, round_f16, shade, srgb_decode_lut,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSizeError {
    pub width: u32,
    pub height: u32,
    pub bytes: usize,
}

impl Image {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgba: vec![0; (width as usize) * (height as usize) * 4],
        }
    }

    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, ImageSizeError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4));
        if expected != Some(rgba.len()) || width == 0 || height == 0 {
            return Err(ImageSizeError {
                width,
                height,
                bytes: rgba.len(),
            });
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    pub fn is_consistent(&self) -> bool {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(4))
            == Some(self.rgba.len())
    }
}

pub const POISON: [f32; 3] = [64.0, 0.0, 64.0];

fn run_level(src: &Plane, dst: &mut Plane, rois: &[[i32; 4]], offset: f32, up: bool) {
    let (dw, dh) = (dst.width as f32, dst.height as f32);
    for r in rois {
        for y in r[1]..r[3] {
            for x in r[0]..r[2] {
                let uv = [(x as f32 + 0.5) / dw, (y as f32 + 0.5) / dh];
                let s = if up {
                    kawase_up(src, uv, offset)
                } else {
                    kawase_down(src, uv, offset)
                };
                dst.texels[(y as u32 * dst.width + x as u32) as usize] = s.map(round_f16);
            }
        }
    }
}

fn filled(width: u32, height: u32, fill: [f32; 3]) -> Plane {
    let mut p = Plane::new(width, height);
    p.texels.fill(fill);
    p
}

pub fn glass_blur(frame: &Image, plan: &BlurPlan, poison: Option<[f32; 3]>) -> Option<Plane> {
    if plan.is_empty() {
        return None;
    }
    let sizes = level_sizes(frame.width, frame.height);
    let fill = poison.unwrap_or([0.0; 3]);
    let full = Plane::from_srgb8(frame.width, frame.height, &frame.rgba);
    let src = match poison {
        None => full,
        Some(p) => {
            let mut scratch = filled(frame.width, frame.height, p);
            for r in plan.frame_rects() {
                for y in r[1]..r[3] {
                    let row = (y as u32 * frame.width) as usize;
                    scratch.texels[row + r[0] as usize..row + r[2] as usize]
                        .copy_from_slice(&full.texels[row + r[0] as usize..row + r[2] as usize]);
                }
            }
            scratch
        }
    };
    let mut a = filled(sizes[0].width, sizes[0].height, fill);
    let mut b = filled(sizes[1].width, sizes[1].height, fill);
    let mut c = filled(sizes[2].width, sizes[2].height, fill);
    run_level(&src, &mut a, plan.rois(0), plan.offset, false);
    run_level(&a, &mut b, plan.rois(1), plan.offset, false);
    run_level(&b, &mut c, plan.rois(2), plan.offset, true);
    Some(c)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderOptions {
    pub params: UiParams,
    pub gate: u32,
    pub poison: Option<[f32; 3]>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            params: UiParams::default(),
            gate: crate::primitives::SLOT_ALL,
            poison: None,
        }
    }
}

pub fn render(
    packet: &FramePacket,
    backdrop: &Image,
    atlas: &[u8],
    atlas_size: u32,
    params: UiParams,
) -> Image {
    render_with(
        packet,
        backdrop,
        atlas,
        atlas_size,
        RenderOptions {
            params,
            ..RenderOptions::default()
        },
    )
}

pub fn render_with(
    packet: &FramePacket,
    backdrop: &Image,
    atlas: &[u8],
    atlas_size: u32,
    opts: RenderOptions,
) -> Image {
    assert_eq!(
        (backdrop.width, backdrop.height),
        (packet.width(), packet.height())
    );
    let mut frame = backdrop.clone();
    let mask = packet.slot_mask() & opts.gate;
    if mask == 0 {
        return frame;
    }
    let plan = BlurPlan::new(packet.glass(), mask, packet.width(), packet.height());
    let blurred = glass_blur(&frame, &plan, opts.poison);
    let inputs = ShadeInputs {
        params: opts.params,
        viewport: [packet.width() as f32, packet.height() as f32],
        blur_offset: plan.offset,
        clips: packet.clips(),
        atlas,
        atlas_size,
        glass_blur: blurred.as_ref(),
    };
    let lut = srgb_decode_lut();
    let (w, h) = (packet.width() as i32, packet.height() as i32);
    let quads = packet.quads();
    let visible = packet
        .ranges()
        .iter()
        .zip(SLOT_BITS)
        .filter(|(_, bit)| mask & bit != 0)
        .flat_map(|(r, _)| &quads[r.start as usize..(r.start + r.len) as usize]);
    for q in visible {
        let b = q.raster_bounds();
        let (x0, y0, x1, y1) = (b[0].max(0), b[1].max(0), b[2].min(w), b[3].min(h));
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        let mut by = y0 & !1;
        while by < y1 {
            let mut bx = x0 & !1;
            while bx < x1 {
                let centre = |i: i32, j: i32| [(bx + i) as f32 + 0.5, (by + j) as f32 + 0.5];
                let d = [
                    [
                        primary_distance(q, centre(0, 0)),
                        primary_distance(q, centre(1, 0)),
                    ],
                    [
                        primary_distance(q, centre(0, 1)),
                        primary_distance(q, centre(1, 1)),
                    ],
                ];
                for j in 0..2 {
                    let y = by + j;
                    if y < y0 || y >= y1 {
                        continue;
                    }
                    let ddx = d[j as usize][1] - d[j as usize][0];
                    for i in 0..2 {
                        let x = bx + i;
                        if x < x0 || x >= x1 {
                            continue;
                        }
                        let ddy = d[1][i as usize] - d[0][i as usize];
                        let o = shade(
                            q,
                            &inputs,
                            centre(i, j),
                            d[j as usize][i as usize],
                            ddx.abs() + ddy.abs(),
                        );
                        if o == [0.0; 4] {
                            continue;
                        }
                        let idx = ((y * w + x) * 4) as usize;
                        let px = &mut frame.rgba[idx..idx + 4];
                        let inv = 1.0 - o[3];
                        for c in 0..3 {
                            px[c] = encode_unorm(linear_to_srgb(o[c] + lut[px[c] as usize] * inv));
                        }
                        px[3] = encode_unorm(o[3] + px[3] as f32 / 255.0 * inv);
                    }
                }
                bx += 2;
            }
            by += 2;
        }
    }
    frame
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParityReport {
    pub pixels: u64,
    pub max_diff: u8,
    pub p99_diff: u8,
    pub over4: u64,
    pub over4_fraction: f64,
    pub pass: bool,
}

pub fn parity(a: &Image, b: &Image) -> ParityReport {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let mut hist = [0u64; 256];
    for (pa, pb) in a
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba.as_chunks::<4>().0)
    {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        hist[d as usize] += 1;
    }
    let pixels = (a.width as u64) * (a.height as u64);
    let over4: u64 = hist[5..].iter().sum();
    let target = (pixels as f64 * 0.99).ceil() as u64;
    let mut acc = 0;
    let mut p99 = 0u8;
    for (v, n) in hist.iter().enumerate() {
        acc += n;
        if acc >= target {
            p99 = v as u8;
            break;
        }
    }
    let max_diff = hist.iter().rposition(|&n| n > 0).unwrap_or(0) as u8;
    let over4_fraction = over4 as f64 / pixels as f64;
    ParityReport {
        pixels,
        max_diff,
        p99_diff: p99,
        over4,
        over4_fraction,
        pass: p99 <= 2 && over4_fraction <= 0.001,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{Kind, OutputSpec, QuadInstance, SLOT_ALL, SLOT_MIDDLE, pack_radius};
    use crate::theme::{Rgba, vd};
    use bytemuck::Zeroable;

    fn packet(w: u32, h: u32) -> FramePacket {
        let mut p = FramePacket::with_capacity();
        p.reset(OutputSpec::new(w, h, 1), 1);
        p.begin_slot(SLOT_MIDDLE).unwrap();
        p
    }

    fn solid(rect: [f32; 4], color: Rgba, radius: f32) -> QuadInstance {
        let mut q = QuadInstance::zeroed();
        q.rect = rect;
        q.radii = [pack_radius(radius); 4];
        q.color[0] = color.pack();
        q.opacity = 255;
        q
    }

    #[test]
    fn opaque_rect_fills_exactly_its_pixels() {
        let mut p = packet(16, 16);
        p.push_quad(solid([4.0, 4.0, 12.0, 8.0], Rgba::hex(0xFF0000), 0.0))
            .unwrap();
        p.finish();
        let out = render(&p, &Image::new(16, 16), &[], 0, UiParams::default());
        let at = |x: u32, y: u32| &out.rgba[((y * 16 + x) * 4) as usize..][..4];
        assert_eq!(at(4, 4), [255, 0, 0, 255]);
        assert_eq!(at(11, 7), [255, 0, 0, 255]);
        assert_eq!(at(3, 4), [0, 0, 0, 0]);
        assert_eq!(at(12, 4), [0, 0, 0, 0]);
        assert_eq!(at(4, 8), [0, 0, 0, 0]);
    }

    #[test]
    fn rounded_corner_is_antialiased() {
        let mut p = packet(32, 32);
        p.push_quad(solid([0.0, 0.0, 32.0, 32.0], Rgba::hex(0xFFFFFF), 12.0))
            .unwrap();
        p.finish();
        let out = render(&p, &Image::new(32, 32), &[], 0, UiParams::default());
        let a = |x: u32, y: u32| out.rgba[((y * 32 + x) * 4 + 3) as usize];
        assert_eq!(a(0, 0), 0);
        assert_eq!(a(16, 16), 255);
        let edge = a(3, 3);
        assert!(edge > 0 && edge < 255, "{edge}");
    }

    #[test]
    fn glass_only_changes_pixels_under_glass_quads() {
        let mut p = packet(64, 64);
        let mut bg = Image::new(64, 64);
        for (i, px) in bg.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = if (i % 64 / 4 + i / 64 / 4) % 2 == 0 {
                250
            } else {
                10
            };
            px.copy_from_slice(&[v, v, v, 255]);
        }
        let mut g = solid([32.0, 0.0, 64.0, 64.0], vd::GLASS_TINT_SHEET, 0.0);
        g.kind = Kind::Glass as u8;
        g.param = vd::GLASS_DIM;
        g.color[1] = vd::GLASS_EDGE.pack();
        p.push_quad(g).unwrap();
        p.push_glass([32, 0, 64, 64]).unwrap();
        p.finish();
        let out = render(&p, &bg, &[], 0, UiParams::default());
        for y in 0..64 {
            assert_eq!(
                &out.rgba[y * 256..y * 256 + 31 * 4],
                &bg.rgba[y * 256..y * 256 + 31 * 4]
            );
        }
        let row = &out.rgba[40 * 256 + 40 * 4..40 * 256 + 56 * 4];
        let max = row.as_chunks::<4>().0.iter().map(|p| p[0]).max().unwrap();
        let min = row.as_chunks::<4>().0.iter().map(|p| p[0]).min().unwrap();
        assert!(
            max - min <= 3,
            "checkerboard must be blurred and clamped under glass: {min}..{max}"
        );
        assert!(max <= 0x30);
    }

    #[test]
    fn parity_measures_p99_and_tail() {
        let a = Image::new(100, 100);
        let mut b = a.clone();
        for i in 0..20 {
            b.rgba[i * 4] = 9;
        }
        let r = parity(&a, &b);
        assert_eq!((r.max_diff, r.p99_diff, r.over4), (9, 0, 20));
        assert!(!r.pass);
        b.rgba.iter_mut().take(80).for_each(|v| *v = 0);
        b.rgba[0] = 9;
        assert!(parity(&a, &b).pass);
    }

    fn glass_quad(rect: [f32; 4]) -> QuadInstance {
        let mut g = solid(rect, vd::GLASS_TINT_SHEET, 8.0);
        g.kind = Kind::Glass as u8;
        g.param = vd::GLASS_DIM;
        g.color[1] = vd::GLASS_EDGE.pack();
        g.sheen = 20;
        g
    }

    fn noisy(w: u32, h: u32) -> Image {
        let mut bg = Image::new(w, h);
        let mut seed = 0x9e37_79b9u32;
        for px in bg.rgba.as_chunks_mut::<4>().0 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            px.copy_from_slice(&[seed as u8, (seed >> 8) as u8, (seed >> 16) as u8, 255]);
        }
        bg
    }

    #[test]
    fn poisoned_blur_scratch_never_reaches_the_output_for_adjacent_panels() {
        for (w, h) in [(333u32, 187u32), (640, 360), (1281, 721), (1919, 1081)] {
            let (kx, ky) = (w as f32 / 333.0, h as f32 / 187.0);
            let mut p = packet(w, h);
            let panels = [
                [20.0, 30.0, 120.0, 170.0],
                [124.0, 30.0, 300.0, 170.0],
                [301.0, 2.0, 330.0, 30.0],
            ];
            for r in panels {
                let r = [
                    (r[0] * kx).round(),
                    (r[1] * ky).round(),
                    (r[2] * kx).round().min(w as f32),
                    (r[3] * ky).round().min(h as f32),
                ];
                p.push_quad(glass_quad(r)).unwrap();
                p.push_glass(r.map(|v| v as i32)).unwrap();
            }
            p.finish();
            let bg = noisy(w, h);
            let clean = render(&p, &bg, &[], 0, UiParams::default());
            let poisoned = render_with(
                &p,
                &bg,
                &[],
                0,
                RenderOptions {
                    poison: Some(POISON),
                    ..RenderOptions::default()
                },
            );
            assert!(clean == poisoned, "poison leaked at {w}x{h}");
        }
    }

    #[test]
    fn poisoned_blur_scratch_never_reaches_any_scene_output() {
        use crate::views::{Scene, SceneState, build};
        for (w, h) in [(1281u32, 721u32), (1280, 1080), (1920, 1080)] {
            for scene in [
                Scene::LauncherHome,
                Scene::LauncherGraphics,
                Scene::IngameQuicksheetHud,
            ] {
                let mut text = crate::text::TextSystem::new();
                let mut p = FramePacket::with_capacity();
                build(
                    scene,
                    &mut p,
                    &mut text,
                    OutputSpec::new(w, h, 1),
                    1,
                    &SceneState::default(),
                )
                .unwrap();
                let p = p.without_glyphs();
                let bg = noisy(w, h);
                let clean = render(&p, &bg, &[], 0, UiParams::default());
                let poisoned = render_with(
                    &p,
                    &bg,
                    &[],
                    0,
                    RenderOptions {
                        poison: Some(POISON),
                        ..RenderOptions::default()
                    },
                );
                assert!(clean == poisoned, "poison leaked in {scene:?} at {w}x{h}");
            }
        }
    }

    #[test]
    fn poison_detector_fires_when_rois_are_too_small() {
        let (w, h) = (640u32, 360u32);
        let mut p = packet(w, h);
        p.push_quad(glass_quad([100.0, 100.0, 300.0, 300.0]))
            .unwrap();
        p.push_glass([100, 100, 300, 300]).unwrap();
        p.finish();
        let mut plan = BlurPlan::new(p.glass(), SLOT_ALL, w, h);
        let bg = noisy(w, h);
        let honest = glass_blur(&bg, &plan, Some(POISON)).unwrap();
        plan.shrink_for_test(3);
        let starved = glass_blur(&bg, &plan, Some(POISON)).unwrap();
        let offset = plan.offset;
        let probe = |c: &Plane| {
            (100..300)
                .flat_map(|y| (100..300).map(move |x| (x, y)))
                .filter(|&(x, y)| {
                    let uv = [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32];
                    kawase_up(c, uv, offset)[0] > 4.0
                })
                .count()
        };
        assert_eq!(probe(&honest), 0);
        assert!(probe(&starved) > 0);
    }

    #[test]
    fn masked_slots_are_not_drawn() {
        let mut p = FramePacket::with_capacity();
        p.reset(OutputSpec::new(16, 16, 1), 1);
        p.begin_slot(crate::primitives::SLOT_CORNER).unwrap();
        p.push_quad(solid([0.0, 0.0, 8.0, 8.0], Rgba::hex(0x00FF00), 0.0))
            .unwrap();
        p.begin_slot(SLOT_MIDDLE).unwrap();
        p.push_quad(solid([8.0, 8.0, 16.0, 16.0], Rgba::hex(0xFF0000), 0.0))
            .unwrap();
        p.finish();
        let bg = Image::new(16, 16);
        let corner = render_with(
            &p,
            &bg,
            &[],
            0,
            RenderOptions {
                gate: crate::primitives::SLOT_CORNER,
                ..RenderOptions::default()
            },
        );
        assert_eq!(&corner.rgba[0..4], [0, 255, 0, 255]);
        assert_eq!(&corner.rgba[(12 * 16 + 12) * 4..][..4], [0, 0, 0, 0]);
        let off = render_with(
            &p,
            &bg,
            &[],
            0,
            RenderOptions {
                gate: 0,
                ..RenderOptions::default()
            },
        );
        assert_eq!(off, bg);
    }

    #[test]
    fn image_from_rgba_checks_its_length() {
        assert!(Image::from_rgba(4, 4, vec![0; 64]).is_ok());
        assert!(Image::from_rgba(4, 4, vec![0; 63]).is_err());
        assert!(Image::from_rgba(4, 4, vec![]).is_err());
        assert!(Image::from_rgba(0, 4, vec![]).is_err());
    }
}
