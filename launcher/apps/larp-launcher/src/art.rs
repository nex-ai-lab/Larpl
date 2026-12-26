use super::*;
use image::{ImageFormat, ImageReader, Rgba, RgbaImage, imageops::FilterType};
use std::io::Cursor;
pub const SLOTS: [(&str, &str, u32, u32); 5] = [
    ("portrait", "p", 600, 900),
    ("wide", "", 920, 430),
    ("hero", "_hero", 3840, 1240),
    ("logo", "_logo", 1280, 720),
    ("icon", "_icon", 256, 256),
];
fn mix(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    std::array::from_fn(|i| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * t.clamp(0., 1.)) as u8)
}
// Geometric italic lettering in a 4.55 by 1 em box.
fn mark(mut x: f32, y: f32) -> bool {
    x -= 0.2 * (1. - y);
    if !(0.0..1.).contains(&y) || !(0.0..4.35).contains(&x) {
        return false;
    }
    let col = (x / 1.12) as u32;
    let u = x - 1.12 * col as f32;
    if u > 1. {
        return false;
    }
    match col {
        0 => u < 0.24 || y > 0.79,
        1 => {
            let d = (u - 0.5).abs();
            let edge = 0.14 + 0.36 * y;
            d < edge && (d > edge - 0.24 || (0.58..0.77).contains(&y))
        }
        2 | 3 => {
            let curve = (((u - 0.64).max(0.) / 0.34).powi(2) + ((y - 0.33) / 0.33).powi(2)).sqrt();
            u < 0.24
                || (curve < 1. && curve > 0.4)
                || (col == 2 && y > 0.48 && (u - 0.52 - 0.67 * (y - 0.48)).abs() < 0.14)
        }
        _ => false,
    }
}
fn dusk(name: &str, w: u32, h: u32) -> RgbaImage {
    let aspect = w as f32 / h as f32;
    let logo = name == "logo";
    let icon = name == "icon";
    let hero = name == "hero";
    let size = if logo {
        0.335
    } else {
        (aspect * 0.17).min(0.22)
    };
    let mark_y = if logo { 0.5 } else { 0.78 };
    RgbaImage::from_fn(w, h, |i, j| {
        let x = (i as f32 + 0.5) / w as f32;
        let y = (j as f32 + 0.5) / h as f32;
        let dx = (x - if hero { 0.68 } else { 0.5 }) * aspect;
        let sun = 0.24f32.min(aspect * 0.32);
        let dist = dx.hypot(y - 0.44) / sun;
        let mut rgb = if y < 0.57 {
            let sky = mix([23, 12, 64], [239, 46, 128], (y / 0.48).powf(1.4));
            let sky = mix(sky, [255, 140, 86], (y - 0.4) * 6.);
            let sky = mix(
                sky,
                [255, 109, 82],
                0.55 * (1. - (dist - 1.).abs()).max(0.).powi(2),
            );
            let stripe = ((y - 0.43) * 52.).fract();
            if dist < 1. && (y < 0.43 || stripe > 0.07 + 2.2 * (y - 0.43)) {
                mix([255, 245, 164], [255, 91, 72], (y - 0.25) * 3.)
            } else {
                sky
            }
        } else {
            let depth = (y - 0.57) / 0.43;
            let band = (depth.sqrt() * 42.).fract();
            let offset = ((depth.sqrt() * 42.).floor() * 59.).sin();
            let trail = (dx + 0.08 * offset * depth).abs() / sun;
            let sea = mix([13, 43, 81], [7, 7, 32], depth * 1.6);
            if band < 0.16 && trail < 0.6 + offset * 0.31 {
                mix([255, 96, 99], [174, 47, 157], depth * 2.)
            } else if band < 0.06 && ((dx + offset) * 12.).cos() > 0.3 {
                mix([22, 224, 228], sea, depth * 1.5)
            } else {
                sea
            }
        };
        let building = (dx * 58.).floor();
        let skyline = 0.57
            - ((building * 73.12).sin().abs().powi(5) * 0.12 + 0.018)
                * (dx.abs() / sun - 0.66).clamp(0., 1.);
        if y >= skyline && y < 0.57 {
            rgb = if (dx * 58.).fract().abs() < 0.3 && (y * 100.).fract() < 0.3 {
                [50, 125, 169]
            } else {
                [22, 15, 57]
            }
        }
        if (y - 0.57).abs() < 0.002 {
            rgb = [92, 243, 252]
        }
        if !hero && !icon && (y - mark_y).abs() < size * 0.58 {
            let mut count = 0;
            for a in [-0.25, 0.25] {
                for b in [-0.25, 0.25] {
                    if mark(
                        ((x - 0.5) * aspect + a / h as f32) / size + 2.27,
                        (y - mark_y + b / h as f32) / size + 0.5,
                    ) {
                        count += 1
                    }
                }
            }
            if count > 0 {
                let t = (y - mark_y) / size + 0.5;
                let ink = mix([255, 252, 246], [71, 247, 248], t * t);
                if logo {
                    return Rgba([ink[0], ink[1], ink[2], (count * 255 / 4) as u8]);
                }
                rgb = mix(rgb, ink, count as f32 / 4.)
            }
        }
        if logo {
            Rgba([0, 0, 0, 0])
        } else {
            Rgba([rgb[0], rgb[1], rgb[2], 255])
        }
    })
}
/// User-provided loose images only. No title archive parsing or downloads.
pub fn render(roots: &[PathBuf], name: &str, w: u32, h: u32) -> Result<Vec<u8>> {
    let mut img = None;
    'search: for root in roots {
        for ext in ["png", "jpg", "jpeg"] {
            let path = root.join(format!("{name}.{ext}"));
            clean(&path)?;
            if !path.try_exists()? {
                continue;
            }
            let mut reader =
                ImageReader::new(Cursor::new(read(&path, 32 << 20)?)).with_guessed_format()?;
            let mut limits = image::Limits::default();
            limits.max_image_width = Some(16384);
            limits.max_image_height = Some(16384);
            limits.max_alloc = Some(256 << 20);
            reader.limits(limits);
            let source = reader.decode()?;
            let (sw, sh) = (source.width(), source.height());
            ensure!(sw > 0 && sh > 0);
            let cropped = if name == "logo" || name == "icon" {
                let image = source.resize(w, h, FilterType::Lanczos3).to_rgba8();
                let mut canvas = RgbaImage::new(w, h);
                image::imageops::overlay(
                    &mut canvas,
                    &image,
                    ((w - image.width()) / 2).into(),
                    ((h - image.height()) / 2).into(),
                );
                canvas
            } else {
                let cw = sw.min(sh * w / h).max(1);
                let ch = sh.min(sw * h / w).max(1);
                source
                    .crop_imm((sw - cw) / 2, (sh - ch) / 2, cw, ch)
                    .resize_exact(w, h, FilterType::Lanczos3)
                    .into_rgba8()
            };
            img = Some(cropped);
            break 'search;
        }
    }
    let mut out = Cursor::new(Vec::new());
    img.unwrap_or_else(|| dusk(name, w, h))
        .write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}
#[test]
fn local_first() {
    let t = tempfile::tempdir().unwrap();
    let c = Rgba([2, 4, 6, 255]);
    RgbaImage::from_pixel(80, 30, c)
        .save(t.path().join("wide.png"))
        .unwrap();
    let b = render(&[t.path().into()], "wide", 100, 60).unwrap();
    let i = image::load_from_memory(&b).unwrap().to_rgba8();
    assert_eq!(*i.get_pixel(50, 30), c);
    assert_eq!(i.dimensions(), (100, 60));
    assert_eq!(dusk("logo", 128, 72).get_pixel(0, 0)[3], 0)
}

/// Ordered artwork search directories:
/// 1. `<root>/artwork`
/// 2. `<game_dir>/artwork` and `<game_dir>/Artwork`
/// 3. `%LOCALAPPDATA%/LarpLauncher/art` (or caller-provided state art dir)
pub fn search_dirs(root: &Path, game_dir: Option<&Path>, state_art: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = vec![root.join("artwork")];
    if let Some(g) = game_dir {
        for sub in ["artwork", "Artwork"] {
            let p = g.join(sub);
            if !dirs.contains(&p) {
                dirs.push(p);
            }
        }
    }
    if let Some(st) = state_art {
        let p = st.to_path_buf();
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    } else if let Ok(base) = state_dir() {
        let p = base.join("art");
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    dirs
}

/// Load a custom artwork image (`<stem>.png`, `<stem>.jpg`, `<stem>.jpeg`) from the first
/// matching directory in `dirs`.
pub fn load_custom_image(dirs: &[PathBuf], stem: &str) -> Option<image::DynamicImage> {
    for dir in dirs {
        for ext in ["png", "jpg", "jpeg"] {
            let path = dir.join(format!("{stem}.{ext}"));
            if clean(&path).is_err() || !path.is_file() {
                continue;
            }
            let Ok(data) = read(&path, 32 << 20) else {
                continue;
            };
            let Ok(mut reader) = ImageReader::new(Cursor::new(data)).with_guessed_format() else {
                continue;
            };
            let mut lim = image::Limits::default();
            lim.max_image_width = Some(5120);
            lim.max_image_height = Some(4096);
            lim.max_alloc = Some(96 << 20);
            reader.limits(lim);
            if let Ok(img) = reader.decode() {
                return Some(img);
            }
        }
    }
    None
}
