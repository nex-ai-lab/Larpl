use crate::primitives::{FramePacket, Kind, SLOT_BITS};
use crate::raster::Image;
use crate::shade::srgb_decode_lut;

pub const WCAG_AA_TEXT: f64 = 4.5;
pub const FULL_COVERAGE: u8 = 250;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphContrast {
    pub quad: usize,
    pub rect: [i32; 4],
    pub ratio: f64,
    pub fg: [u8; 3],
    pub bg: [u8; 3],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContrastReport {
    pub glyphs: usize,
    pub measured: usize,
    pub skipped: usize,
    pub min_ratio: f64,
    pub failures: Vec<GlyphContrast>,
}

impl ContrastReport {
    pub fn pass(&self) -> bool {
        self.failures.is_empty() && self.measured > 0
    }
}

fn luminance(lut: &[f32; 256], px: &[u8]) -> f64 {
    0.2126 * lut[px[0] as usize] as f64
        + 0.7152 * lut[px[1] as usize] as f64
        + 0.0722 * lut[px[2] as usize] as f64
}

fn ratio(a: f64, b: f64) -> f64 {
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

pub fn audit(
    packet: &FramePacket,
    gate: u32,
    with_text: &Image,
    without_text: &Image,
    atlas: &[u8],
    atlas_size: u32,
    threshold: f64,
) -> ContrastReport {
    assert_eq!(
        (with_text.width, with_text.height),
        (without_text.width, without_text.height)
    );
    let lut = srgb_decode_lut();
    let (w, h) = (with_text.width as i32, with_text.height as i32);
    let mask = packet.slot_mask() & gate;
    let mut report = ContrastReport {
        min_ratio: f64::INFINITY,
        ..ContrastReport::default()
    };
    let n = atlas_size as i64;
    for (range, bit) in packet.ranges().iter().zip(SLOT_BITS) {
        if mask & bit == 0 {
            continue;
        }
        for qi in range.start as usize..(range.start + range.len) as usize {
            let q = &packet.quads()[qi];
            if q.kind() != Kind::Glyph {
                continue;
            }
            report.glyphs += 1;
            let c = packet.clips()[q.clip as usize];
            let x0 = (q.rect[0] as i32).max(0).max(c[0].ceil() as i32);
            let y0 = (q.rect[1] as i32).max(0).max(c[1].ceil() as i32);
            let x1 = (q.rect[2] as i32).min(w).min(c[2].floor() as i32);
            let y1 = (q.rect[3] as i32).min(h).min(c[3].floor() as i32);
            let mut fg_sum = 0.0;
            let mut fg_n = 0u32;
            let mut fg_px = [0u8; 3];
            let mut bgs: Vec<(f64, [u8; 3])> = Vec::new();
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = ((y * w + x) * 4) as usize;
                    let b = &without_text.rgba[i..i + 4];
                    bgs.push((luminance(&lut, b), [b[0], b[1], b[2]]));
                    let tx = q.uv[0] as i64 + (x - q.rect[0] as i32) as i64;
                    let ty = q.uv[1] as i64 + (y - q.rect[1] as i32) as i64;
                    if !(0..n).contains(&tx) || !(0..n).contains(&ty) || q.uv[2] <= q.uv[0] {
                        continue;
                    }
                    if atlas[(ty * n + tx) as usize] >= FULL_COVERAGE {
                        let f = &with_text.rgba[i..i + 4];
                        fg_sum += luminance(&lut, f);
                        fg_n += 1;
                        fg_px = [f[0], f[1], f[2]];
                    }
                }
            }
            if fg_n == 0 || bgs.is_empty() {
                report.skipped += 1;
                continue;
            }
            let fg = fg_sum / fg_n as f64;
            let (bl, bp) = bgs
                .iter()
                .copied()
                .min_by(|a, b| ratio(fg, a.0).total_cmp(&ratio(fg, b.0)))
                .unwrap_or((0.0, [0; 3]));
            let r = ratio(fg, bl);
            report.measured += 1;
            report.min_ratio = report.min_ratio.min(r);
            if r < threshold {
                report.failures.push(GlyphContrast {
                    quad: qi,
                    rect: [x0, y0, x1, y1],
                    ratio: r,
                    fg: fg_px,
                    bg: bp,
                });
            }
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backdrop;
    use crate::primitives::{OutputSpec, SLOT_ALL};
    use crate::raster::render;
    use crate::shade::UiParams;
    use crate::text::{ATLAS_SIZE, TextSystem};
    use crate::views::{Scene, SceneState, build};

    fn audit_scene(scene: Scene, w: u32, h: u32, bg: &Image) -> ContrastReport {
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        build(
            scene,
            &mut packet,
            &mut text,
            OutputSpec::new(w, h, 1),
            1,
            &SceneState::default(),
        )
        .unwrap();
        let atlas = text.atlas().pixels();
        let with = render(&packet, bg, atlas, ATLAS_SIZE, UiParams::default());
        let without = render(
            &packet.without_glyphs(),
            bg,
            atlas,
            ATLAS_SIZE,
            UiParams::default(),
        );
        audit(
            &packet,
            SLOT_ALL,
            &with,
            &without,
            atlas,
            ATLAS_SIZE,
            WCAG_AA_TEXT,
        )
    }

    fn describe(r: &ContrastReport) -> String {
        r.failures
            .iter()
            .take(12)
            .map(|f| {
                format!(
                    "q{} {:?} {:.2} fg {:02x?} bg {:02x?}",
                    f.quad, f.rect, f.ratio, f.fg, f.bg
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn all_four_scenes_meet_aa_on_their_procedural_backdrops() {
        std::thread::scope(|scope| {
            for scene in Scene::ALL {
                scope.spawn(move || {
                    for (w, h) in [(1920u32, 1080u32), (3840, 2160)] {
                        let bg = backdrop::for_scene(scene.is_launcher(), w, h, None);
                        let r = audit_scene(scene, w, h, &bg);
                        assert!(
                            r.pass(),
                            "{scene:?} {w}x{h} min {:.2} measured {} skipped {}\n{}",
                            r.min_ratio,
                            r.measured,
                            r.skipped,
                            describe(&r)
                        );
                    }
                });
            }
        });
    }

    #[test]
    fn in_game_scenes_meet_aa_over_a_white_frame() {
        let (w, h) = (1920u32, 1080u32);
        let white = Image::from_rgba(w, h, vec![255; (w * h * 4) as usize]).unwrap();
        for scene in [Scene::IngameQuicksheetHud, Scene::IngameCompactHud] {
            let r = audit_scene(scene, w, h, &white);
            assert!(
                r.pass(),
                "{scene:?} over white min {:.2}\n{}",
                r.min_ratio,
                describe(&r)
            );
        }
    }

    #[test]
    fn the_audit_catches_low_contrast_text() {
        let (w, h) = (640u32, 360u32);
        let grey =
            Image::from_rgba(w, h, [0x80u8, 0x80, 0x80, 0xFF].repeat((w * h) as usize)).unwrap();
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        packet.reset(OutputSpec::new(w, h, 1), 1);
        packet.begin_slot(crate::primitives::SLOT_MIDDLE).unwrap();
        let mut glyphs = Vec::new();
        text.layout(
            "Contrast",
            crate::text::Weight::Semibold,
            40.0,
            false,
            40.0,
            100.0,
            |g| glyphs.push(g),
        );
        for g in glyphs {
            let mut q = bytemuck::Zeroable::zeroed();
            let quad: &mut crate::primitives::QuadInstance = &mut q;
            quad.kind = Kind::Glyph as u8;
            quad.rect = [
                g.x as f32,
                g.y as f32,
                g.x as f32 + (g.uv[2] - g.uv[0]) as f32,
                g.y as f32 + (g.uv[3] - g.uv[1]) as f32,
            ];
            quad.uv = g.uv;
            quad.color[0] = crate::theme::Rgba::hex(0xA0A0A0).pack();
            quad.opacity = 255;
            packet.push_quad(q).unwrap();
        }
        packet.finish();
        let atlas = text.atlas().pixels();
        let with = render(&packet, &grey, atlas, ATLAS_SIZE, UiParams::default());
        let r = audit(
            &packet,
            SLOT_ALL,
            &with,
            &grey,
            atlas,
            ATLAS_SIZE,
            WCAG_AA_TEXT,
        );
        assert!(r.measured > 0);
        assert!(!r.pass());
        assert!(r.min_ratio < 2.0, "{}", r.min_ratio);
    }
}
