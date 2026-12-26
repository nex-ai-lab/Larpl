use crate::primitives::{GlassRegion, MAX_GLASS};

pub const LEVELS: usize = 3;
pub const ROI_MARGIN_TEXELS: i32 = 2;
pub const MIN_GLASS_OUTPUT: u32 = 64;
pub const DESIGN_WIDTH: f32 = 1920.0;
pub const DESIGN_HEIGHT: f32 = 1080.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelSize {
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlurPlan {
    pub offset: f32,
    counts: [usize; LEVELS],
    rois: [[[i32; 4]; MAX_GLASS]; LEVELS],
    frame_count: usize,
    frame: [[i32; 4]; MAX_GLASS],
}

impl Default for BlurPlan {
    fn default() -> Self {
        Self {
            offset: 0.0,
            counts: [0; LEVELS],
            rois: [[[0; 4]; MAX_GLASS]; LEVELS],
            frame_count: 0,
            frame: [[0; 4]; MAX_GLASS],
        }
    }
}

pub fn level_sizes(width: u32, height: u32) -> [LevelSize; LEVELS] {
    let half = LevelSize {
        width: width.div_ceil(2),
        height: height.div_ceil(2),
    };
    let quarter = LevelSize {
        width: width.div_ceil(4),
        height: height.div_ceil(4),
    };
    [half, quarter, half]
}

pub fn ui_scale(width: u32, height: u32) -> f32 {
    (width as f32 / DESIGN_WIDTH).min(height as f32 / DESIGN_HEIGHT)
}

pub fn final_reach(offset: f32) -> f32 {
    offset
}

pub fn up_reach(offset: f32) -> f32 {
    offset
}

pub fn down_reach(offset: f32) -> f32 {
    0.5 * offset
}

fn need_axis(lo: i32, hi: i32, dst: u32, src: u32, reach: f32) -> (i32, i32) {
    let k = src as f64 / dst as f64;
    let reach = reach as f64;
    let min = (lo as f64 + 0.5) * k - reach;
    let max = (hi as f64 - 0.5) * k + reach;
    let a = (min - 0.5).floor() as i32 - ROI_MARGIN_TEXELS;
    let b = (max - 0.5).floor() as i32 + 2 + ROI_MARGIN_TEXELS;
    (a.max(0), b.min(src as i32))
}

pub fn source_footprint(
    dst_rect: [i32; 4],
    dst: LevelSize,
    src: LevelSize,
    reach: f32,
) -> [i32; 4] {
    let (x0, x1) = need_axis(dst_rect[0], dst_rect[2], dst.width, src.width, reach);
    let (y0, y1) = need_axis(dst_rect[1], dst_rect[3], dst.height, src.height, reach);
    [x0, y0, x1, y1]
}

fn overlaps(a: &[i32; 4], b: &[i32; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

fn merge(rects: &mut [[i32; 4]; MAX_GLASS], mut n: usize) -> usize {
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n {
                if overlaps(&rects[i], &rects[j]) {
                    let b = rects[j];
                    let a = &mut rects[i];
                    *a = [
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[2].max(b[2]),
                        a[3].max(b[3]),
                    ];
                    rects[j] = rects[n - 1];
                    n -= 1;
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }
    n
}

impl BlurPlan {
    pub fn new(regions: &[GlassRegion], slot_mask: u32, width: u32, height: u32) -> Self {
        let mut plan = Self::default();
        plan.rebuild(regions, slot_mask, width, height);
        plan
    }

    pub fn rebuild(&mut self, regions: &[GlassRegion], slot_mask: u32, width: u32, height: u32) {
        *self = Self::default();
        if width < MIN_GLASS_OUTPUT || height < MIN_GLASS_OUTPUT {
            return;
        }
        let full = LevelSize { width, height };
        let sizes = level_sizes(width, height);
        self.offset = ui_scale(width, height);
        let mut n = 0;
        for g in regions
            .iter()
            .filter(|g| g.slot & slot_mask != 0)
            .take(MAX_GLASS)
        {
            let r = g.rect;
            if r[2] <= r[0] || r[3] <= r[1] {
                continue;
            }
            self.rois[2][n] = source_footprint(r, full, sizes[2], final_reach(self.offset));
            n += 1;
        }
        self.counts[2] = merge(&mut self.rois[2], n);
        for (dst_level, src_level, reach) in [
            (2usize, 1usize, up_reach(self.offset)),
            (1, 0, down_reach(self.offset)),
        ] {
            let count = self.counts[dst_level];
            for i in 0..count {
                self.rois[src_level][i] = source_footprint(
                    self.rois[dst_level][i],
                    sizes[dst_level],
                    sizes[src_level],
                    reach,
                );
            }
            self.counts[src_level] = merge(&mut self.rois[src_level], count);
        }
        for i in 0..self.counts[0] {
            self.frame[i] =
                source_footprint(self.rois[0][i], sizes[0], full, down_reach(self.offset));
        }
        self.frame_count = merge(&mut self.frame, self.counts[0]);
    }

    pub fn is_empty(&self) -> bool {
        self.counts[0] == 0
    }

    pub fn rois(&self, level: usize) -> &[[i32; 4]] {
        &self.rois[level][..self.counts[level]]
    }

    pub fn frame_rects(&self) -> &[[i32; 4]] {
        &self.frame[..self.frame_count]
    }

    pub fn max_extent(&self, level: usize) -> (u32, u32) {
        self.rois(level).iter().fold((0, 0), |(w, h), r| {
            (w.max((r[2] - r[0]) as u32), h.max((r[3] - r[1]) as u32))
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn shrink_for_test(&mut self, texels: i32) {
        for l in 0..LEVELS {
            for r in &mut self.rois[l][..self.counts[l]] {
                *r = [
                    r[0] + texels,
                    r[1] + texels,
                    (r[2] - texels).max(r[0] + texels),
                    (r[3] - texels).max(r[1] + texels),
                ];
            }
        }
    }

    pub fn blurred_pixels(&self) -> u64 {
        (0..LEVELS)
            .flat_map(|l| self.rois(l))
            .map(|r| ((r[2] - r[0]) as u64) * ((r[3] - r[1]) as u64))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{SLOT_ALL, SLOT_CORNER, SLOT_MIDDLE};

    fn g(rect: [i32; 4]) -> GlassRegion {
        GlassRegion {
            rect,
            slot: SLOT_MIDDLE,
        }
    }

    fn contains(rois: &[[i32; 4]], x: i32, y: i32) -> bool {
        rois.iter()
            .any(|r| x >= r[0] && x < r[2] && y >= r[1] && y < r[3])
    }

    fn taps_down(h: f32) -> [[f32; 2]; 5] {
        [[0.0, 0.0], [-h, -h], [h, h], [h, -h], [-h, h]]
    }

    fn taps_up(h: f32) -> [[f32; 2]; 8] {
        [
            [-2.0 * h, 0.0],
            [-h, h],
            [0.0, 2.0 * h],
            [h, h],
            [2.0 * h, 0.0],
            [h, -h],
            [0.0, -2.0 * h],
            [-h, -h],
        ]
    }

    fn assert_taps_written(
        dst_rois: &[[i32; 4]],
        dst: LevelSize,
        src_rois: &[[i32; 4]],
        src: LevelSize,
        offset: f32,
        up: bool,
    ) {
        let h = 0.5 * offset;
        let taps: Vec<[f32; 2]> = if up {
            taps_up(h).to_vec()
        } else {
            taps_down(h).to_vec()
        };
        for r in dst_rois {
            for y in r[1]..r[3] {
                for x in r[0]..r[2] {
                    let u = (x as f32 + 0.5) / dst.width as f32;
                    let v = (y as f32 + 0.5) / dst.height as f32;
                    for t in &taps {
                        let sx = (u + t[0] / src.width as f32) * src.width as f32 - 0.5;
                        let sy = (v + t[1] / src.height as f32) * src.height as f32 - 0.5;
                        for (ix, iy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let tx = (sx.floor() as i32 + ix).clamp(0, src.width as i32 - 1);
                            let ty = (sy.floor() as i32 + iy).clamp(0, src.height as i32 - 1);
                            assert!(
                                contains(src_rois, tx, ty),
                                "tap ({tx},{ty}) from dst ({x},{y}) unwritten, offset {offset}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn assert_disjoint(rois: &[[i32; 4]]) {
        for i in 0..rois.len() {
            for j in i + 1..rois.len() {
                assert!(
                    !overlaps(&rois[i], &rois[j]),
                    "{:?} overlaps {:?}",
                    rois[i],
                    rois[j]
                );
            }
        }
    }

    fn check(regions: &[GlassRegion], w: u32, h: u32) -> BlurPlan {
        let plan = BlurPlan::new(regions, SLOT_ALL, w, h);
        let full = LevelSize {
            width: w,
            height: h,
        };
        let sizes = level_sizes(w, h);
        let finals: Vec<[i32; 4]> = regions.iter().map(|g| g.rect).collect();
        assert_taps_written(&finals, full, plan.rois(2), sizes[2], plan.offset, true);
        assert_taps_written(
            plan.rois(2),
            sizes[2],
            plan.rois(1),
            sizes[1],
            plan.offset,
            true,
        );
        assert_taps_written(
            plan.rois(1),
            sizes[1],
            plan.rois(0),
            sizes[0],
            plan.offset,
            false,
        );
        assert_taps_written(
            plan.rois(0),
            sizes[0],
            plan.frame_rects(),
            full,
            plan.offset,
            false,
        );
        for l in 0..LEVELS {
            assert_disjoint(plan.rois(l));
        }
        assert_disjoint(plan.frame_rects());
        plan
    }

    #[test]
    fn every_tap_lands_on_a_written_texel_across_sizes() {
        for (w, h) in [
            (1280u32, 720u32),
            (1281, 721),
            (1920, 1080),
            (1279, 1083),
            (3840, 2160),
        ] {
            let s = ui_scale(w, h);
            let sc = |r: [i32; 4]| r.map(|v| (v as f32 * s) as i32);
            check(
                &[g(sc([56, 116, 356, 984])), g(sc([376, 116, 1276, 984]))],
                w,
                h,
            );
            check(&[g([0, 0, w as i32, h as i32])], w, h);
            check(
                &[
                    g([w as i32 - 3, h as i32 - 5, w as i32, h as i32]),
                    g([1, 1, 2, 2]),
                ],
                w,
                h,
            );
        }
    }

    #[test]
    fn adjacent_panels_get_disjoint_rois_and_touching_panels_merge() {
        let plan = check(
            &[g([112, 232, 712, 1968]), g([752, 232, 2552, 1968])],
            3840,
            2160,
        );
        assert!(plan.rois(0).len() <= 2);
        let touching = check(
            &[g([112, 232, 712, 1968]), g([716, 232, 2552, 1968])],
            3840,
            2160,
        );
        for l in 0..LEVELS {
            assert_eq!(
                touching.rois(l).len(),
                1,
                "level {l} {:?}",
                touching.rois(l)
            );
        }
    }

    #[test]
    fn distant_panels_stay_separate_and_the_sheet_never_blurs_the_whole_frame() {
        let plan = check(
            &[g([2496, 0, 3840, 2160]), g([64, 64, 1100, 700])],
            3840,
            2160,
        );
        assert_eq!(plan.rois(0).len(), 2);
        let full = 1920u64 * 1080 * 2 + 960 * 540;
        assert!(
            plan.blurred_pixels() < full / 2,
            "{} of {full}",
            plan.blurred_pixels()
        );
    }

    #[test]
    fn nine_overlapping_inputs_still_fit_and_stay_disjoint() {
        let regions: Vec<GlassRegion> = (0..8)
            .map(|i| g([100 + i * 30, 100, 200 + i * 30, 400]))
            .collect();
        let plan = check(&regions, 1920, 1080);
        assert_eq!(plan.rois(0).len(), 1);
    }

    #[test]
    fn hidden_slots_and_tiny_outputs_plan_nothing() {
        assert!(BlurPlan::new(&[], SLOT_ALL, 1920, 1080).is_empty());
        assert!(BlurPlan::new(&[g([0, 0, 100, 100])], SLOT_CORNER, 1920, 1080).is_empty());
        assert!(BlurPlan::new(&[g([0, 0, 32, 32])], SLOT_ALL, 63, 1080).is_empty());
        assert!(!BlurPlan::new(&[g([0, 0, 32, 32])], SLOT_ALL, 64, 64).is_empty());
    }
}
