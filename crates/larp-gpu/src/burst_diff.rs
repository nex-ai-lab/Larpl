//! 32x36 block temporal luminance & chroma flash/diff detector for the 8-frame `Ctrl+F12` burst.
//!
//! Ported from `passrec.rs` (`FLASH_COLUMNS=32`, `FLASH_ROWS=36`, `JUMP=0.06`, `AGREE=0.02`,
//! `FLASH_BLOCKS=1`) and extended with chroma delta tracking + compact heatmap PNG rendering.

use std::fmt::Write;

pub(crate) const FLASH_COLUMNS: usize = 32;
pub(crate) const FLASH_ROWS: usize = 36;
pub(crate) const BLOCK_COUNT: usize = FLASH_COLUMNS * FLASH_ROWS;
pub(crate) const JUMP: f32 = 0.06;
pub(crate) const AGREE: f32 = 0.02;
pub(crate) const FLASH_BLOCKS: u32 = 1;

#[derive(Clone, Debug)]
pub(crate) struct FrameMeta {
    pub(crate) index: u32,
    pub(crate) frame_number: u64,
    pub(crate) qpc: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) from_width: u32,
    pub(crate) from_height: u32,
    pub(crate) fg_backend: String,
    pub(crate) fg_running: bool,
    pub(crate) fg_generated_each: u32,
    pub(crate) fg_inputs_valid: bool,
}

#[derive(Clone, Debug)]
struct BlockGrid {
    luma: [f32; BLOCK_COUNT],
    cb: [f32; BLOCK_COUNT],
    cr: [f32; BLOCK_COUNT],
}

impl BlockGrid {
    fn from_rgb(w: u32, h: u32, rgb: &[u8]) -> Self {
        let mut luma = [0.0f32; BLOCK_COUNT];
        let mut cb = [0.0f32; BLOCK_COUNT];
        let mut cr = [0.0f32; BLOCK_COUNT];
        let (w, h) = (w as usize, h as usize);
        if w == 0 || h == 0 || rgb.len() < w * h * 3 {
            return Self { luma, cb, cr };
        }
        let mut sum_y = [0.0f64; BLOCK_COUNT];
        let mut sum_cb = [0.0f64; BLOCK_COUNT];
        let mut sum_cr = [0.0f64; BLOCK_COUNT];
        let mut counts = [0u32; BLOCK_COUNT];
        // Stride sampling for high-res frames keeps 8-frame CPU analysis under ~4 ms.
        let step_x = (w / (FLASH_COLUMNS * 8)).max(1);
        let step_y = (h / (FLASH_ROWS * 8)).max(1);
        for y in (0..h).step_by(step_y) {
            let by = (y * FLASH_ROWS / h).min(FLASH_ROWS - 1);
            let row_off = y * w * 3;
            for x in (0..w).step_by(step_x) {
                let bx = (x * FLASH_COLUMNS / w).min(FLASH_COLUMNS - 1);
                let idx = by * FLASH_COLUMNS + bx;
                let p = row_off + x * 3;
                let r = f64::from(rgb[p]) / 255.0;
                let g = f64::from(rgb[p + 1]) / 255.0;
                let b = f64::from(rgb[p + 2]) / 255.0;
                // BT.709 luminance + scaled chroma components in roughly [-0.5, 0.5].
                let yy = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let u = (b - yy) * 0.5389;
                let v = (r - yy) * 0.6350;
                sum_y[idx] += yy;
                sum_cb[idx] += u;
                sum_cr[idx] += v;
                counts[idx] += 1;
            }
        }
        for i in 0..BLOCK_COUNT {
            if counts[i] > 0 {
                let inv = 1.0 / f64::from(counts[i]);
                luma[i] = (sum_y[i] * inv) as f32;
                cb[i] = (sum_cb[i] * inv) as f32;
                cr[i] = (sum_cr[i] * inv) as f32;
            }
        }
        Self { luma, cb, cr }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FrameDiffStats {
    pub(crate) meta: FrameMeta,
    pub(crate) max_pair_jump: f32,
    pub(crate) max_pair_chroma_jump: f32,
    pub(crate) flash_blocks: u32,
    pub(crate) max_flash_jump: f32,
    pub(crate) max_chroma_flash_jump: f32,
    pub(crate) flagged: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct BurstDiffReport {
    pub(crate) fg_backend: String,
    pub(crate) fg_running: bool,
    pub(crate) fg_generated_each: u32,
    pub(crate) fg_inputs_valid_all: bool,
    pub(crate) max_block_jump: f32,
    pub(crate) max_flash_jump: f32,
    pub(crate) flagged_frames: Vec<usize>,
    pub(crate) hero_frame: usize,
    pub(crate) frames: Vec<FrameDiffStats>,
    /// Per-block peak jump across the burst (used for `frames/diff_mask.png`).
    pub(crate) block_heat: [f32; BLOCK_COUNT],
    /// Per-block whether a 1-frame flash tripped on that block.
    pub(crate) block_flashed: [bool; BLOCK_COUNT],
}

pub(crate) fn analyze_burst(frames: &[(&FrameMeta, &[u8])]) -> BurstDiffReport {
    let grids: Vec<BlockGrid> = frames
        .iter()
        .map(|(m, rgb)| BlockGrid::from_rgb(m.width, m.height, rgb))
        .collect();

    let mut stats: Vec<FrameDiffStats> = frames
        .iter()
        .map(|(m, _)| FrameDiffStats {
            meta: (*m).clone(),
            max_pair_jump: 0.0,
            max_pair_chroma_jump: 0.0,
            flash_blocks: 0,
            max_flash_jump: 0.0,
            max_chroma_flash_jump: 0.0,
            flagged: false,
        })
        .collect();

    let mut block_heat = [0.0f32; BLOCK_COUNT];
    let mut block_flashed = [false; BLOCK_COUNT];
    let mut max_block_jump = 0.0f32;
    let mut max_flash_jump = 0.0f32;

    // Pairwise consecutive diffs (k-1 -> k).
    for k in 1..grids.len() {
        let mut pair_y = 0.0f32;
        let mut pair_c = 0.0f32;
        for b in 0..BLOCK_COUNT {
            let dy = (grids[k].luma[b] - grids[k - 1].luma[b]).abs();
            let dc = (grids[k].cb[b] - grids[k - 1].cb[b])
                .abs()
                .max((grids[k].cr[b] - grids[k - 1].cr[b]).abs());
            let d = dy.max(dc);
            if dy > pair_y {
                pair_y = dy;
            }
            if dc > pair_c {
                pair_c = dc;
            }
            if d > block_heat[b] {
                block_heat[b] = d;
            }
            if d > max_block_jump {
                max_block_jump = d;
            }
        }
        stats[k].max_pair_jump = pair_y;
        stats[k].max_pair_chroma_jump = pair_c;
    }

    // 3-frame flash detector (exact passrec.rs semantics: neighbors agree within AGREE,
    // middle frame jumps >= JUMP from both neighbors on luminance OR chroma).
    let mut flagged_frames = Vec::new();
    for k in 1..grids.len().saturating_sub(1) {
        let prev = &grids[k - 1];
        let curr = &grids[k];
        let next = &grids[k + 1];
        let mut flash_blocks = 0u32;
        let mut frame_max_y = 0.0f32;
        let mut frame_max_c = 0.0f32;
        for b in 0..BLOCK_COUNT {
            let luma_flash = if (prev.luma[b] - next.luma[b]).abs() <= AGREE {
                let d0 = (curr.luma[b] - prev.luma[b]).abs();
                let d1 = (curr.luma[b] - next.luma[b]).abs();
                let jump = d0.min(d1);
                if jump >= JUMP { jump } else { 0.0 }
            } else {
                0.0
            };
            let cb_flash = if (prev.cb[b] - next.cb[b]).abs() <= AGREE {
                let jump = (curr.cb[b] - prev.cb[b]).abs().min((curr.cb[b] - next.cb[b]).abs());
                if jump >= JUMP { jump } else { 0.0 }
            } else {
                0.0
            };
            let cr_flash = if (prev.cr[b] - next.cr[b]).abs() <= AGREE {
                let jump = (curr.cr[b] - prev.cr[b]).abs().min((curr.cr[b] - next.cr[b]).abs());
                if jump >= JUMP { jump } else { 0.0 }
            } else {
                0.0
            };
            let chroma_flash = cb_flash.max(cr_flash);
            let combined = luma_flash.max(chroma_flash);
            if combined >= JUMP {
                flash_blocks += 1;
                block_flashed[b] = true;
                if combined > block_heat[b] {
                    block_heat[b] = combined;
                }
                if luma_flash > frame_max_y {
                    frame_max_y = luma_flash;
                }
                if chroma_flash > frame_max_c {
                    frame_max_c = chroma_flash;
                }
                if combined > max_flash_jump {
                    max_flash_jump = combined;
                }
            }
        }
        stats[k].flash_blocks = flash_blocks;
        stats[k].max_flash_jump = frame_max_y;
        stats[k].max_chroma_flash_jump = frame_max_c;
        if flash_blocks >= FLASH_BLOCKS {
            stats[k].flagged = true;
            flagged_frames.push(k);
        }
    }

    let hero_frame = if let Some(&first_flagged) = flagged_frames.first() {
        first_flagged
    } else {
        stats
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.max_pair_jump
                    .max(a.max_pair_chroma_jump)
                    .total_cmp(&b.max_pair_jump.max(b.max_pair_chroma_jump))
            })
            .filter(|(_, s)| s.max_pair_jump.max(s.max_pair_chroma_jump) >= JUMP)
            .map_or(0, |(idx, _)| idx)
    };

    let fg_backend = frames
        .first()
        .map(|(m, _)| m.fg_backend.clone())
        .unwrap_or_else(|| "none".to_owned());
    let fg_running = frames.iter().any(|(m, _)| m.fg_running);
    let fg_generated_each = frames
        .iter()
        .map(|(m, _)| m.fg_generated_each)
        .max()
        .unwrap_or(0);
    let fg_inputs_valid_all = !frames.is_empty() && frames.iter().all(|(m, _)| m.fg_inputs_valid);

    BurstDiffReport {
        fg_backend,
        fg_running,
        fg_generated_each,
        fg_inputs_valid_all,
        max_block_jump,
        max_flash_jump,
        flagged_frames,
        hero_frame,
        frames: stats,
        block_heat,
        block_flashed,
    }
}

impl BurstDiffReport {
    pub(crate) fn has_flicker(&self) -> bool {
        !self.flagged_frames.is_empty()
    }

    pub(crate) fn to_json(&self) -> String {
        let mut s = String::with_capacity(2048);
        let _ = writeln!(s, "{{");
        let _ = writeln!(s, "  \"frame_count\": {},", self.frames.len());
        let _ = writeln!(s, "  \"grid\": [{FLASH_COLUMNS}, {FLASH_ROWS}],");
        let _ = writeln!(s, "  \"jump_threshold\": {JUMP:.4},");
        let _ = writeln!(s, "  \"agree_threshold\": {AGREE:.4},");
        let _ = writeln!(s, "  \"fg_backend\": \"{}\",", json_escape(&self.fg_backend));
        let _ = writeln!(s, "  \"fg_running\": {},", self.fg_running);
        let _ = writeln!(s, "  \"fg_generated_each\": {},", self.fg_generated_each);
        let _ = writeln!(s, "  \"fg_inputs_valid_all\": {},", self.fg_inputs_valid_all);
        let _ = writeln!(s, "  \"max_block_jump\": {:.5},", self.max_block_jump);
        let _ = writeln!(s, "  \"max_flash_jump\": {:.5},", self.max_flash_jump);
        let _ = write!(s, "  \"flagged_frames\": [");
        for (i, f) in self.flagged_frames.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "{f}");
        }
        let _ = writeln!(s, "],");
        let _ = writeln!(s, "  \"hero_frame\": {},", self.hero_frame);
        let _ = writeln!(
            s,
            "  \"fg_interpolation_only_hint\": {},",
            self.fg_running && self.max_block_jump < AGREE
        );
        let _ = writeln!(s, "  \"frames\": [");
        for (i, f) in self.frames.iter().enumerate() {
            let comma = if i + 1 < self.frames.len() { "," } else { "" };
            let _ = writeln!(
                s,
                "    {{\"index\": {}, \"frame_number\": {}, \"qpc\": {}, \"width\": {}, \"height\": {}, \"from_width\": {}, \"from_height\": {}, \"fg_backend\": \"{}\", \"fg_running\": {}, \"fg_generated_each\": {}, \"fg_inputs_valid\": {}, \"max_pair_jump\": {:.5}, \"max_pair_chroma_jump\": {:.5}, \"flash_blocks\": {}, \"max_flash_jump\": {:.5}, \"max_chroma_flash_jump\": {:.5}, \"flagged\": {}}}{comma}",
                f.meta.index,
                f.meta.frame_number,
                f.meta.qpc,
                f.meta.width,
                f.meta.height,
                f.meta.from_width,
                f.meta.from_height,
                json_escape(&f.meta.fg_backend),
                f.meta.fg_running,
                f.meta.fg_generated_each,
                f.meta.fg_inputs_valid,
                f.max_pair_jump,
                f.max_pair_chroma_jump,
                f.flash_blocks,
                f.max_flash_jump,
                f.max_chroma_flash_jump,
                f.flagged,
            );
        }
        let _ = writeln!(s, "  ]");
        let _ = writeln!(s, "}}");
        s
    }

    /// Renders a compact 256x288 Paeth-filtered PNG heatmap of the 32x36 block diffs.
    pub(crate) fn diff_mask_png(&self) -> Vec<u8> {
        const SCALE: usize = 8;
        let w = FLASH_COLUMNS * SCALE;
        let h = FLASH_ROWS * SCALE;
        let mut rgb = vec![0u8; w * h * 3];
        for by in 0..FLASH_ROWS {
            for bx in 0..FLASH_COLUMNS {
                let idx = by * FLASH_COLUMNS + bx;
                let heat = (self.block_heat[idx] / 0.25).clamp(0.0, 1.0);
                let flashed = self.block_flashed[idx];
                let color = heat_color(heat);
                for dy in 0..SCALE {
                    for dx in 0..SCALE {
                        let px = bx * SCALE + dx;
                        let py = by * SCALE + dy;
                        let off = (py * w + px) * 3;
                        let border = flashed && (dx == 0 || dy == 0 || dx == SCALE - 1 || dy == SCALE - 1);
                        let c = if border { [255, 255, 255] } else { color };
                        rgb[off..off + 3].copy_from_slice(&c);
                    }
                }
            }
        }
        crate::capture::png_bytes(w as u32, h as u32, &rgb)
    }
}

fn heat_color(t: f32) -> [u8; 3] {
    // Dark navy -> cyan/green -> yellow -> bright red.
    if t < 0.25 {
        let u = t / 0.25;
        [8, (16.0 + u * 120.0) as u8, (32.0 + u * 160.0) as u8]
    } else if t < 0.6 {
        let u = (t - 0.25) / 0.35;
        [(u * 255.0) as u8, (136.0 + u * 119.0) as u8, (192.0 * (1.0 - u)) as u8]
    } else {
        let u = (t - 0.6) / 0.4;
        [255, (255.0 * (1.0 - u)) as u8, 0]
    }
}

pub(crate) fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(index: u32, fg_running: bool) -> FrameMeta {
        FrameMeta {
            index,
            frame_number: 100 + u64::from(index),
            qpc: 1000 + u64::from(index) * 16,
            width: 64,
            height: 72,
            from_width: 1920,
            from_height: 1080,
            fg_backend: if fg_running { "skodar".into() } else { "none".into() },
            fg_running,
            fg_generated_each: u32::from(fg_running),
            fg_inputs_valid: fg_running,
        }
    }

    fn solid_frame(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            out.extend_from_slice(&rgb);
        }
        out
    }

    #[test]
    fn static_burst_stays_quiet_and_sets_fg_hint() {
        let metas: Vec<FrameMeta> = (0..8).map(|i| meta(i, true)).collect();
        let px = solid_frame(64, 72, [80, 90, 100]);
        let input: Vec<(&FrameMeta, &[u8])> = metas.iter().map(|m| (m, px.as_slice())).collect();
        let report = analyze_burst(&input);
        assert!(!report.has_flicker());
        assert!(report.flagged_frames.is_empty());
        assert!(report.max_block_jump < 1e-4);
        assert_eq!(report.hero_frame, 0);
        let json = report.to_json();
        assert!(json.contains("\"fg_running\": true"));
        assert!(json.contains("\"fg_interpolation_only_hint\": true"));
        let mask = report.diff_mask_png();
        assert_eq!(&mask[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn synthetic_one_frame_luma_and_chroma_flicker_is_caught() {
        let metas: Vec<FrameMeta> = (0..8).map(|i| meta(i, true)).collect();
        let base = solid_frame(64, 72, [60, 60, 60]);
        // Frame 3 flashes a bright block in the top-left 16x16 region.
        let mut flash3 = base.clone();
        for y in 0..16 {
            for x in 0..16 {
                let off = (y * 64 + x) * 3;
                flash3[off..off + 3].copy_from_slice(&[240, 240, 240]);
            }
        }
        // Frame 5 flashes green chroma in bottom-right.
        let mut flash5 = base.clone();
        for y in 56..72 {
            for x in 48..64 {
                let off = (y * 64 + x) * 3;
                flash5[off..off + 3].copy_from_slice(&[10, 220, 10]);
            }
        }
        let bufs: Vec<&[u8]> = (0..8)
            .map(|i| match i {
                3 => flash3.as_slice(),
                5 => flash5.as_slice(),
                _ => base.as_slice(),
            })
            .collect();
        let input: Vec<(&FrameMeta, &[u8])> = metas.iter().zip(bufs).collect();
        let report = analyze_burst(&input);
        assert!(report.has_flicker());
        assert_eq!(report.flagged_frames, vec![3, 5]);
        assert_eq!(report.hero_frame, 3);
        assert!(report.frames[3].flash_blocks >= 1);
        assert!(report.frames[3].max_flash_jump > 0.5);
        assert!(report.frames[5].flash_blocks >= 1);
        assert!(!report.frames[2].flagged);
        assert!(!report.frames[4].flagged);
        let json = report.to_json();
        assert!(json.contains("\"flagged_frames\": [3, 5]"));
    }
}
