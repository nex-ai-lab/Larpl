use crate::shade::{linear_to_srgb, srgb_to_linear};

pub const SCRGB_REFERENCE_NITS: f32 = 80.0;
pub const PQ_PEAK_NITS: f32 = 10_000.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OutputMode {
    SdrUnorm,
    LinearSdr,
    Scrgb { paper_white_nits: f32 },
    Pq { paper_white_nits: f32 },
}

impl OutputMode {
    pub fn id(self) -> u32 {
        match self {
            OutputMode::SdrUnorm => 0,
            OutputMode::Pq { .. } => 1,
            OutputMode::Scrgb { .. } => 2,
            OutputMode::LinearSdr => 3,
        }
    }

    pub fn paper_white_nits(self) -> f32 {
        match self {
            OutputMode::Scrgb { paper_white_nits } | OutputMode::Pq { paper_white_nits } => {
                paper_white_nits
            }
            _ => SCRGB_REFERENCE_NITS,
        }
    }

    pub fn ui_scale(self) -> f32 {
        match self {
            OutputMode::Scrgb { paper_white_nits } => paper_white_nits / SCRGB_REFERENCE_NITS,
            _ => 1.0,
        }
    }

    pub fn draws_directly(self) -> bool {
        !matches!(self, OutputMode::Pq { .. })
    }
}

const M1: f32 = 0.159_301_76;
const M2: f32 = 78.843_75;
const C1: f32 = 0.835_937_5;
const C2: f32 = 18.851_563;
const C3: f32 = 18.6875;

pub fn pq_encode(y: f32) -> f32 {
    let p = y.clamp(0.0, 1.0).powf(M1);
    ((C1 + C2 * p) / (1.0 + C3 * p)).powf(M2)
}

pub fn pq_decode(e: f32) -> f32 {
    let p = e.clamp(0.0, 1.0).powf(1.0 / M2);
    ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
}

pub fn bt709_to_bt2020(c: [f32; 3]) -> [f32; 3] {
    [
        0.627_404 * c[0] + 0.329_282 * c[1] + 0.043_313_6 * c[2],
        0.069_097 * c[0] + 0.919_54 * c[1] + 0.011_361_2 * c[2],
        0.016_391_6 * c[0] + 0.088_013_2 * c[1] + 0.895_595 * c[2],
    ]
}

pub fn bt2020_to_bt709(c: [f32; 3]) -> [f32; 3] {
    [
        1.660_491 * c[0] - 0.587_641_1 * c[1] - 0.072_849_9 * c[2],
        -0.124_550_5 * c[0] + 1.132_9 * c[1] - 0.008_349_4 * c[2],
        -0.018_150_8 * c[0] - 0.100_578_9 * c[1] + 1.118_729_7 * c[2],
    ]
}

pub fn decode_scene(mode: OutputMode, encoded: [f32; 3]) -> [f32; 3] {
    match mode {
        OutputMode::SdrUnorm => encoded.map(|v| srgb_to_linear(v.clamp(0.0, 1.0))),
        OutputMode::LinearSdr => encoded,
        OutputMode::Scrgb { paper_white_nits } => {
            encoded.map(|v| v * SCRGB_REFERENCE_NITS / paper_white_nits)
        }
        OutputMode::Pq { paper_white_nits } => {
            let s = PQ_PEAK_NITS / paper_white_nits;
            bt2020_to_bt709(encoded.map(|v| pq_decode(v) * s))
        }
    }
}

pub fn encode_output(mode: OutputMode, paper: [f32; 3]) -> [f32; 3] {
    match mode {
        OutputMode::SdrUnorm => paper.map(|v| linear_to_srgb(v.clamp(0.0, 1.0))),
        OutputMode::LinearSdr => paper,
        OutputMode::Scrgb { paper_white_nits } => {
            paper.map(|v| v * paper_white_nits / SCRGB_REFERENCE_NITS)
        }
        OutputMode::Pq { paper_white_nits } => {
            let s = paper_white_nits / PQ_PEAK_NITS;
            bt709_to_bt2020(paper).map(|v| pq_encode(v * s))
        }
    }
}

pub fn resolve_pixel(mode: OutputMode, ui_premultiplied: [f32; 4], scene: [f32; 3]) -> [f32; 3] {
    let s = decode_scene(mode, scene);
    let inv = 1.0 - ui_premultiplied[3];
    encode_output(
        mode,
        [
            ui_premultiplied[0] + s[0] * inv,
            ui_premultiplied[1] + s[1] * inv,
            ui_premultiplied[2] + s[2] * inv,
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    const MODES: [OutputMode; 6] = [
        OutputMode::SdrUnorm,
        OutputMode::LinearSdr,
        OutputMode::Scrgb {
            paper_white_nits: 200.0,
        },
        OutputMode::Pq {
            paper_white_nits: 80.0,
        },
        OutputMode::Pq {
            paper_white_nits: 150.0,
        },
        OutputMode::Pq {
            paper_white_nits: 400.0,
        },
    ];

    #[test]
    fn pq_matches_st2084_reference_points() {
        assert!((pq_encode(100.0 / 10_000.0) - 0.508_08).abs() < 2e-4);
        assert!((pq_encode(1.0) - 1.0).abs() < 1e-6);
        assert!((pq_encode(1000.0 / 10_000.0) - 0.751_83).abs() < 2e-4);
        for nits in [0.1f32, 1.0, 80.0, 150.0, 400.0, 1000.0, 4000.0] {
            let y = nits / 10_000.0;
            assert!((pq_decode(pq_encode(y)) - y).abs() / y < 1e-3, "{nits}");
        }
    }

    #[test]
    fn colour_matrices_invert_each_other() {
        for c in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.5, 0.9], [1.0; 3]] {
            assert!(close(bt2020_to_bt709(bt709_to_bt2020(c)), c, 1e-4));
        }
        assert!(close(bt709_to_bt2020([1.0; 3]), [1.0; 3], 1e-4));
    }

    #[test]
    fn a_transparent_ui_leaves_every_scene_unchanged_including_highlights() {
        for mode in MODES {
            let scenes: &[[f32; 3]] = match mode {
                OutputMode::SdrUnorm => &[[0.0; 3], [0.25, 0.5, 0.75], [1.0; 3]],
                OutputMode::Pq { .. } => &[[0.3, 0.45, 0.6], [0.75, 0.75, 0.75], [0.9, 0.2, 0.5]],
                _ => &[[0.0; 3], [0.4, 0.6, 0.2], [4.0, 6.5, 12.5]],
            };
            for &s in scenes {
                let out = resolve_pixel(mode, [0.0; 4], s);
                let tol = if matches!(mode, OutputMode::Pq { .. }) {
                    2e-4
                } else {
                    1e-5 * s.iter().fold(1.0f32, |m, v| m.max(*v))
                };
                assert!(close(out, s, tol), "{mode:?} {s:?} -> {out:?}");
            }
        }
    }

    #[test]
    fn opaque_white_ui_lands_on_paper_white_in_every_mode() {
        let white = [1.0, 1.0, 1.0, 1.0];
        assert!(close(
            resolve_pixel(OutputMode::SdrUnorm, white, [0.0; 3]),
            [1.0; 3],
            1e-6
        ));
        assert!(close(
            resolve_pixel(OutputMode::LinearSdr, white, [3.0; 3]),
            [1.0; 3],
            1e-6
        ));
        assert!(close(
            resolve_pixel(
                OutputMode::Scrgb {
                    paper_white_nits: 200.0
                },
                white,
                [9.0; 3]
            ),
            [2.5; 3],
            1e-5
        ));
        for nits in [80.0f32, 150.0, 400.0] {
            let out = resolve_pixel(
                OutputMode::Pq {
                    paper_white_nits: nits,
                },
                white,
                [0.9; 3],
            );
            let shown = out.map(|v| pq_decode(v) * PQ_PEAK_NITS);
            assert!(close(shown, [nits; 3], nits * 2e-3), "{nits}: {shown:?}");
        }
    }

    #[test]
    fn half_ui_over_a_highlight_composites_in_paper_relative_linear() {
        let mode = OutputMode::Pq {
            paper_white_nits: 200.0,
        };
        let highlight = pq_encode(1000.0 / 10_000.0);
        let out = resolve_pixel(mode, [0.25, 0.25, 0.25, 0.5], [highlight; 3]);
        let nits = out.map(|v| pq_decode(v) * PQ_PEAK_NITS);
        let want = (0.25 + 0.5 * 5.0) * 200.0;
        assert!(close(nits, [want; 3], want * 2e-3), "{nits:?}");
        let scrgb = OutputMode::Scrgb {
            paper_white_nits: 160.0,
        };
        let out = resolve_pixel(scrgb, [0.25, 0.25, 0.25, 0.5], [12.5; 3]);
        assert!(close(out, [(0.25 + 0.5 * 6.25) * 2.0; 3], 1e-4));
    }

    #[test]
    fn scale_and_direct_draw_follow_the_engine_contract() {
        assert_eq!(OutputMode::LinearSdr.ui_scale(), 1.0);
        assert_eq!(
            OutputMode::Scrgb {
                paper_white_nits: 240.0
            }
            .ui_scale(),
            3.0
        );
        assert!(
            !OutputMode::Pq {
                paper_white_nits: 200.0
            }
            .draws_directly()
        );
        assert!(OutputMode::SdrUnorm.draws_directly());
    }
}
