use crate::dlssfg::{FG_IDENTITY, View, single};
use crate::slfg::abi;

const R2_X: f32 = 0.754_877_6;
const R2_Y: f32 = 0.569_840_25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) render: [u32; 2],
    pub(crate) output: [u32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) reconstruction: bool,
}

#[derive(Clone, Copy)]
struct Seen {
    view: View,
    recorded: bool,
    shape: Shape,
}

#[derive(Default)]
pub(crate) struct CameraHistory(Option<Seen>);

pub(crate) struct FrameCamera {
    pub(crate) view: View,
    pub(crate) clip_to_prev: abi::Float4x4,
    pub(crate) prev_to_clip: abi::Float4x4,
    pub(crate) reset: bool,
}

impl CameraHistory {
    pub(crate) fn discontinue(&mut self) {
        self.0 = None;
    }

    pub(crate) fn step(&self, view: View, recorded: bool, shape: Shape, cut: bool) -> FrameCamera {
        let earlier = self.0.filter(|seen| !cut && seen.shape == shape);
        let [clip_to_prev, prev_to_clip] = match earlier.filter(|seen| recorded && seen.recorded) {
            Some(seen) => [single(&view.clip_to_clip_of(&seen.view)), single(&seen.view.clip_to_clip_of(&view))],
            None => [FG_IDENTITY; 2],
        };
        FrameCamera { view, clip_to_prev, prev_to_clip, reset: earlier.is_none() }
    }

    pub(crate) fn evaluated(&mut self, view: View, recorded: bool, shape: Shape) {
        self.0 = Some(Seen { view, recorded, shape });
    }
}

pub(crate) fn view_at(planes: [f32; 2], fov: f32, render: [u32; 2], depth_inverted: bool) -> Option<(View, bool)> {
    match crate::dlssfg::title_view(planes, fov, depth_inverted) {
        Some(view) => Some((view, true)),
        None => View::projection_only(planes, fov, render, depth_inverted).map(|view| (view, false)),
    }
}

pub(crate) fn mvec_scale(pixels: [f32; 2], render: [u32; 2]) -> [f32; 2] {
    [0, 1].map(|i| {
        let scale = if pixels[i].is_finite() && pixels[i] != 0.0 { pixels[i] } else { 1.0 };
        scale / render[i].max(1) as f32
    })
}

pub(crate) fn r2(index: u32) -> [f32; 2] {
    [R2_X, R2_Y].map(|step| {
        let at = (index as f32).mul_add(step, 0.5);
        at - at.floor() - 0.5
    })
}

pub(crate) fn halton_jitter(index: u32, count: u32) -> [f32; 2] {
    let i = (index % count.max(1)) as i32 + 1;
    [super::control::halton(i, 2) - 0.5, super::control::halton(i, 3) - 0.5]
}

#[derive(Clone, Copy)]
pub(crate) struct Motion {
    pub(crate) jitter: [f32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) vectors_jittered: bool,
}

pub(crate) fn constants(camera: &FrameCamera, motion: Motion, render: [u32; 2], depth_inverted: bool) -> abi::Constants {
    let [right, up, forward, at] = camera.view.axes();
    abi::Constants {
        base: abi::BaseStructure::new(abi::CONSTANTS, 2),
        camera_view_to_clip: single(&camera.view.to_clip),
        clip_to_camera_view: single(&camera.view.from_clip),
        clip_to_lens_clip: FG_IDENTITY,
        clip_to_prev_clip: camera.clip_to_prev,
        prev_clip_to_clip: camera.prev_to_clip,
        jitter_offset: motion.jitter,
        mvec_scale: mvec_scale(motion.vectors_scale, render),
        camera_pinhole_offset: [0.0, 0.0],
        camera_pos: at,
        camera_up: up,
        camera_right: right,
        camera_fwd: forward,
        camera_near: camera.view.near,
        camera_far: camera.view.far,
        camera_fov: camera.view.fov,
        camera_aspect_ratio: camera.view.aspect,
        motion_vectors_invalid_value: abi::INVALID_FLOAT,
        depth_inverted: abi::boolean(depth_inverted),
        camera_motion_included: abi::TRUE,
        motion_vectors_3d: abi::FALSE,
        reset: abi::boolean(camera.reset),
        orthographic_projection: abi::FALSE,
        motion_vectors_dilated: abi::FALSE,
        motion_vectors_jittered: abi::boolean(motion.vectors_jittered),
        min_relative_linear_depth_object_separation: 40.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dlssfg::{M4, mul, perspective_lh};

    const EYE: [f64; 3] = [-1523.25, 2210.5, 31.75];

    fn world_to_view(axes: [[f64; 3]; 3], offset: [f64; 3]) -> M4 {
        let along = |axis: [f64; 3]| (0..3).map(|i| offset[i] * axis[i]).sum::<f64>();
        let [right, up, forward] = axes;
        [
            [right[0], up[0], forward[0], 0.0],
            [right[1], up[1], forward[1], 0.0],
            [right[2], up[2], forward[2], 0.0],
            [along(right), along(up), along(forward), 1.0],
        ]
    }

    fn view_to_world(axes: [[f64; 3]; 3], offset: [f64; 3]) -> M4 {
        let [right, up, forward] = axes;
        let eye = offset.map(|v| -v);
        [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [forward[0], forward[1], forward[2], 0.0],
            [eye[0], eye[1], eye[2], 1.0],
        ]
    }

    fn turned(yaw: f64, pitch: f64) -> [[f64; 3]; 3] {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let forward = [cp * cy, cp * sy, sp];
        let right = [sy, -cy, 0.0];
        let up = [-sp * cy, -sp * sy, cp];
        [right, up, forward]
    }

    fn at(point: [f64; 4], m: &M4) -> [f64; 4] {
        std::array::from_fn(|c| (0..4).map(|r| point[r] * m[r][c]).sum())
    }

    fn assert_identity(m: &M4) {
        for (r, row) in m.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                assert!((v - f64::from(u8::from(r == c))).abs() < 1e-6, "[{r}][{c}] = {v}");
            }
        }
    }

    fn shape() -> Shape {
        Shape { render: [1920, 1080], output: [3840, 2160], depth_inverted: true, reconstruction: false }
    }

    fn view(eye: [f64; 3], yaw: f64) -> View {
        let axes = turned(yaw, 0.2);
        let offset = eye.map(|v| -v);
        let (to_clip, from_clip, far) = perspective_lh(0.1, 5000.0, 0.9, 16.0 / 9.0, true).unwrap();
        View {
            to_world: view_to_world(axes, offset),
            from_world: world_to_view(axes, offset),
            to_clip,
            from_clip,
            near: 0.1,
            far,
            fov: 0.9,
            aspect: 16.0 / 9.0,
        }
    }

    #[test]
    fn the_eye_is_the_negated_offset_and_lands_on_the_view_origin() {
        let axes = turned(0.7, -0.3);
        let offset = EYE.map(|v| -v);
        let v = world_to_view(axes, offset);
        let origin = at([EYE[0], EYE[1], EYE[2], 1.0], &v);
        for (got, want) in origin.iter().zip([0.0, 0.0, 0.0, 1.0]) {
            assert!((got - want).abs() < 1e-9, "{origin:?}");
        }
        assert_identity(&mul(&v, &view_to_world(axes, offset)));
        let ahead: [f64; 3] = std::array::from_fn(|i| EYE[i] + 10.0 * axes[2][i]);
        let seen = at([ahead[0], ahead[1], ahead[2], 1.0], &v);
        assert!((seen[2] - 10.0).abs() < 1e-9 && seen[0].abs() < 1e-9 && seen[1].abs() < 1e-9);
    }

    #[test]
    fn projections_invert_and_map_true_near_and_far_without_a_swap() {
        for (far, inverted, at_near, at_far) in
            [(5000.0, true, 1.0, 0.0), (5000.0, false, 0.0, 1.0), (f64::INFINITY, true, 1.0, 0.0), (f64::INFINITY, false, 0.0, 1.0)]
        {
            let (p, inverse, limit) = perspective_lh(0.1, far, 0.9, 1.5, inverted).unwrap();
            assert_identity(&mul(&p, &inverse));
            let depth = |z: f64| {
                let clip = at([0.0, 0.0, z, 1.0], &p);
                clip[2] / clip[3]
            };
            assert!((depth(0.1) - at_near).abs() < 1e-9);
            assert!((depth(f64::from(limit)) - at_far).abs() < 1e-6);
            assert_eq!(p[2][3], 1.0);
            if far.is_infinite() {
                assert_eq!((p[2][2], p[3][2]), if inverted { (0.0, 0.1) } else { (1.0, -0.1) });
            }
        }
        let c = constants(
            &CameraHistory::default().step(view(EYE, 0.0), true, shape(), false),
            Motion { jitter: [0.0; 2], vectors_scale: [1.0; 2], vectors_jittered: false },
            [1920, 1080],
            true,
        );
        assert_eq!((c.camera_near, c.camera_far, c.depth_inverted), (0.1, 5000.0, abi::TRUE));
    }

    #[test]
    fn jitter_keeps_its_sign_and_motion_scales_to_the_render_size() {
        let camera = CameraHistory::default().step(view(EYE, 0.0), true, shape(), false);
        let motion = Motion { jitter: [-0.25, 0.375], vectors_scale: [1.0, 1.0], vectors_jittered: false };
        let c = constants(&camera, motion, [1920, 1080], true);
        assert_eq!(c.jitter_offset, [-0.25, 0.375]);
        assert_eq!(c.mvec_scale, [1.0 / 1920.0, 1.0 / 1080.0]);
        assert_eq!(mvec_scale([-1.0, 2.0], [100, 50]), [-0.01, 0.04]);
        assert_eq!(mvec_scale([0.0, f32::NAN], [100, 50]), [0.01, 0.02]);
        let flags = [
            c.depth_inverted,
            c.camera_motion_included,
            c.motion_vectors_3d,
            c.reset,
            c.orthographic_projection,
            c.motion_vectors_dilated,
            c.motion_vectors_jittered,
        ];
        assert!(flags.iter().all(|&f| f != abi::INVALID));
    }

    #[test]
    fn sequences_have_enough_phases_and_stay_inside_the_pixel() {
        let phases = |render, display, rr| super::super::control::jitter_phase_count_for(render, display, true, rr);
        assert_eq!([phases(3840, 3840, false), phases(2560, 3840, false), phases(1920, 3840, false)], [16, 18, 32]);
        assert_eq!([phases(3840, 3840, true), phases(1920, 3840, true), phases(1280, 3840, true)], [32, 32, 72]);
        let set: std::collections::HashSet<[u32; 2]> = (0..32).map(|i| halton_jitter(i, 32).map(f32::to_bits)).collect();
        assert_eq!(set.len(), 32);
        assert_eq!(halton_jitter(32, 32), halton_jitter(0, 32));
        assert_eq!(halton_jitter(0, 32)[0], 0.0);
        for i in 0..4096 {
            for v in halton_jitter(i, 72).into_iter().chain(r2(i)) {
                assert!((-0.5..0.5).contains(&v), "{i}: {v}");
            }
        }
        assert_eq!(r2(0), [0.0, 0.0]);
        assert!((r2(1)[0] + 0.245_122_4).abs() < 1e-6 && (r2(1)[1] + 0.430_159_75).abs() < 1e-6);
    }

    #[test]
    fn history_restarts_on_the_first_frame_a_cut_a_new_size_and_after_a_skip() {
        let mut history = CameraHistory::default();
        let (one, two) = (view(EYE, 0.0), view([EYE[0] + 0.5, EYE[1], EYE[2]], 0.01));
        let first = history.step(one, true, shape(), false);
        assert!(first.reset);
        assert_eq!([first.clip_to_prev, first.prev_to_clip], [FG_IDENTITY; 2]);
        history.evaluated(one, true, shape());
        let steady = history.step(two, true, shape(), false);
        assert!(!steady.reset);
        assert_ne!(steady.clip_to_prev, FG_IDENTITY);
        assert_eq!(steady.clip_to_prev, single(&two.clip_to_clip_of(&one)));
        assert!(history.step(two, true, shape(), true).reset);
        assert!(history.step(two, true, Shape { render: [1280, 720], ..shape() }, false).reset);
        assert!(history.step(two, true, Shape { reconstruction: true, ..shape() }, false).reset);
        let unrecorded = history.step(two, false, shape(), false);
        assert!(!unrecorded.reset);
        assert_eq!(unrecorded.clip_to_prev, FG_IDENTITY);
        history.discontinue();
        assert!(history.step(two, true, shape(), false).reset);
    }

    #[test]
    fn reprojection_carries_a_world_point_to_its_place_in_the_last_frame() {
        let (one, two) = (view(EYE, 0.0), view([EYE[0] + 0.5, EYE[1] - 0.25, EYE[2]], 0.02));
        let mut history = CameraHistory::default();
        history.evaluated(one, true, shape());
        let m = two.clip_to_clip_of(&one);
        let axes = turned(0.02, 0.2);
        let point: [f64; 3] = std::array::from_fn(|i| EYE[i] + 25.0 * axes[2][i] + 3.0 * axes[0][i]);
        let project = |v: &View| {
            let clip = at([point[0], point[1], point[2], 1.0], &mul(&v.from_world, &v.to_clip));
            clip.map(|c| c / clip[3])
        };
        let moved = at(project(&two), &m);
        for (got, want) in moved.map(|c| c / moved[3]).iter().zip(project(&one)) {
            assert!((got - want).abs() < 1e-6);
        }
    }
}
