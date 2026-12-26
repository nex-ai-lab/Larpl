use larp_ui::blur::{BlurPlan, LEVELS, level_sizes};
use larp_ui::primitives::{MAX_GLASS, SLOT_BITS};
use larp_ui::shade::UiParams;

use crate::constants::{GlassConstants, UiConstants, UiShape};
use crate::frame::Frame;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Res {
    Target,
    Scratch,
    A,
    B,
    C,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum St {
    Present,
    CopySource,
    CopyDest,
    RenderTarget,
    ComputeRead,
    PixelRead,
    Unordered,
}

pub type Transition = (Res, St, St);

pub const SCRATCH_REST: St = St::ComputeRead;
pub const GLASS_REST: St = St::Unordered;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameSource {
    TargetSrv,
    ScratchCopy,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetPass {
    pub width: u32,
    pub height: u32,
    pub initial: St,
    pub final_state: St,
    pub source: FrameSource,
    pub output_scale: f32,
}

pub trait Exec {
    fn transition(&mut self, t: &[Transition]);
    fn copy_to_scratch(&mut self, rect: [i32; 4]);
    fn blur(&mut self, level: usize, constants: &GlassConstants, groups: [u32; 3]);
    fn draw(&mut self, constants: &UiConstants, instances: u32);
}

pub const GROUP: u32 = 8;

fn barrier<E: Exec>(exec: &mut E, t: &[Transition]) {
    let mut live = [(Res::Target, St::Present, St::Present); 4];
    let mut n = 0;
    for &(r, from, to) in t {
        if from != to && n < live.len() {
            live[n] = (r, from, to);
            n += 1;
        }
    }
    if n > 0 {
        exec.transition(&live[..n]);
    }
}

pub fn glass_constants(
    plan: &BlurPlan,
    width: u32,
    height: u32,
    level: usize,
    src_scale: f32,
) -> (GlassConstants, [u32; 3]) {
    let sizes = level_sizes(width, height);
    let src = if level == 0 {
        (width, height)
    } else {
        (sizes[level - 1].width, sizes[level - 1].height)
    };
    let dst = sizes[level];
    let rois = plan.rois(level);
    let mut packed = [[0i32; 4]; MAX_GLASS];
    packed[..rois.len()].copy_from_slice(rois);
    let (w, h) = plan.max_extent(level);
    let constants = GlassConstants {
        src_texel: [1.0 / src.0 as f32, 1.0 / src.1 as f32],
        dst_texel: [1.0 / dst.width as f32, 1.0 / dst.height as f32],
        offset: plan.offset,
        src_scale: if level == 0 { src_scale } else { 1.0 },
        roi_count: rois.len() as u32,
        pad: 0,
        rois: packed,
    };
    (
        constants,
        [w.div_ceil(GROUP), h.div_ceil(GROUP), rois.len() as u32],
    )
}

pub fn plan_for(frame: &Frame, width: u32, height: u32, plan: &mut BlurPlan) {
    plan.rebuild(frame.shown.glass(), frame.mask, width, height);
}

pub fn record<E: Exec>(
    frame: &Frame,
    plan: &BlurPlan,
    target: TargetPass,
    params: UiParams,
    exec: &mut E,
) -> u32 {
    let (w, h) = (target.width, target.height);
    let c_size = level_sizes(w, h)[2];
    let mut ui = UiConstants::new(
        UiShape {
            width: w,
            height: h,
            glass: (c_size.width, c_size.height),
            blur_offset: plan.offset,
            output_scale: target.output_scale,
            quad_count: frame.shown.quads,
            clip_count: frame.shown.clips,
        },
        params,
    );
    let glass = !plan.is_empty();
    if glass {
        let read_state = match target.source {
            FrameSource::ScratchCopy => {
                barrier(
                    exec,
                    &[
                        (Res::Target, target.initial, St::CopySource),
                        (Res::Scratch, SCRATCH_REST, St::CopyDest),
                    ],
                );
                for r in plan.frame_rects() {
                    exec.copy_to_scratch(*r);
                }
                barrier(exec, &[(Res::Scratch, St::CopyDest, SCRATCH_REST)]);
                St::CopySource
            }
            FrameSource::TargetSrv => {
                barrier(exec, &[(Res::Target, target.initial, St::ComputeRead)]);
                St::ComputeRead
            }
        };
        let src_scale = 1.0 / target.output_scale;
        for level in 0..LEVELS {
            let (constants, groups) = glass_constants(plan, w, h, level, src_scale);
            exec.blur(level, &constants, groups);
            if level < 2 {
                let produced = [Res::A, Res::B][level];
                barrier(exec, &[(produced, St::Unordered, St::ComputeRead)]);
            }
        }
        barrier(
            exec,
            &[
                (Res::C, St::Unordered, St::PixelRead),
                (Res::Target, read_state, St::RenderTarget),
            ],
        );
    } else {
        barrier(exec, &[(Res::Target, target.initial, St::RenderTarget)]);
    }
    let mut draws = 0;
    for (range, bit) in frame.shown.ranges.iter().zip(SLOT_BITS) {
        if frame.mask & bit == 0 || range.len == 0 {
            continue;
        }
        ui.instance_base = range.start;
        exec.draw(&ui, range.len);
        draws += 1;
    }
    let mut tail = [(Res::Target, St::RenderTarget, target.final_state); 4];
    let n = if glass {
        tail[1] = (Res::A, St::ComputeRead, GLASS_REST);
        tail[2] = (Res::B, St::ComputeRead, GLASS_REST);
        tail[3] = (Res::C, St::PixelRead, GLASS_REST);
        4
    } else {
        1
    };
    barrier(exec, &tail[..n]);
    draws
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameCore;
    use crate::ring::TOTAL_BYTES;
    use larp_ui::primitives::{
        FramePacket, OutputSpec, SLOT_ALL, SLOT_CORNER, SLOT_MIDDLE, SLOT_TOP,
    };
    use larp_ui::text::TextSystem;
    use larp_ui::views::{Scene, SceneState, build};
    use std::collections::HashMap;

    #[derive(Default)]
    struct Count {
        transitions: Vec<Transition>,
        copies: Vec<[i32; 4]>,
        blurs: Vec<(usize, [u32; 3], GlassConstants)>,
        draws: Vec<(u32, u32)>,
    }

    impl Exec for Count {
        fn transition(&mut self, t: &[Transition]) {
            self.transitions.extend_from_slice(t);
        }
        fn copy_to_scratch(&mut self, rect: [i32; 4]) {
            self.copies.push(rect);
        }
        fn blur(&mut self, level: usize, c: &GlassConstants, groups: [u32; 3]) {
            self.blurs.push((level, groups, *c));
        }
        fn draw(&mut self, c: &UiConstants, instances: u32) {
            self.draws.push((c.instance_base, instances));
        }
    }

    const W: u32 = 3840;
    const H: u32 = 2160;

    fn packet(scene: Scene) -> FramePacket {
        let mut text = TextSystem::new();
        let mut p = FramePacket::with_capacity();
        build(
            scene,
            &mut p,
            &mut text,
            OutputSpec::new(W, H, 1),
            1,
            &SceneState::default(),
        )
        .unwrap();
        p
    }

    fn frame_of(p: &FramePacket, gate: u32) -> Frame {
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(OutputSpec::new(W, H, 1));
        core.uploaded(p.atlas_generation(), p.atlas_revision())
            .unwrap();
        core.begin(p, gate, 0, &mut ring).unwrap().unwrap()
    }

    fn run(p: &FramePacket, gate: u32, target: TargetPass) -> Count {
        let f = frame_of(p, gate);
        let mut plan = BlurPlan::default();
        plan_for(&f, W, H, &mut plan);
        let mut c = Count::default();
        record(&f, &plan, target, UiParams::default(), &mut c);
        c
    }

    fn launcher_target() -> TargetPass {
        TargetPass {
            width: W,
            height: H,
            initial: St::Present,
            final_state: St::Present,
            source: FrameSource::ScratchCopy,
            output_scale: 1.0,
        }
    }

    fn engine_target() -> TargetPass {
        TargetPass {
            initial: St::CopyDest,
            final_state: St::CopyDest,
            ..launcher_target()
        }
    }

    fn replay_states(c: &Count, target: TargetPass) -> HashMap<Res, St> {
        let mut state = HashMap::from([
            (Res::Target, target.initial),
            (Res::Scratch, SCRATCH_REST),
            (Res::A, GLASS_REST),
            (Res::B, GLASS_REST),
            (Res::C, GLASS_REST),
        ]);
        for (r, from, to) in &c.transitions {
            assert_ne!(from, to);
            assert_eq!(state[r], *from, "{r:?}");
            state.insert(*r, *to);
        }
        state
    }

    #[test]
    fn compact_hud_is_one_draw_per_visible_slot_without_blur() {
        let p = packet(Scene::IngameCompactHud);
        let c = run(&p, SLOT_ALL, engine_target());
        assert!(c.blurs.is_empty() && c.copies.is_empty());
        assert_eq!(c.draws.len(), 2);
        assert_eq!(
            c.transitions,
            [
                (Res::Target, St::CopyDest, St::RenderTarget),
                (Res::Target, St::RenderTarget, St::CopyDest)
            ]
        );
    }

    #[test]
    fn launcher_path_copies_roi_into_scratch_and_returns_to_present() {
        let p = packet(Scene::LauncherHome);
        let t = launcher_target();
        let c = run(&p, SLOT_ALL, t);
        assert!(!c.copies.is_empty());
        assert_eq!(c.blurs.iter().map(|b| b.0).collect::<Vec<_>>(), [0, 1, 2]);
        let first = c.transitions[0];
        assert_eq!(first, (Res::Target, St::Present, St::CopySource));
        let state = replay_states(&c, t);
        assert_eq!(state[&Res::Target], St::Present);
        assert_eq!(state[&Res::Scratch], SCRATCH_REST);
        assert!(
            [Res::A, Res::B, Res::C]
                .iter()
                .all(|r| state[r] == GLASS_REST)
        );
    }

    #[test]
    fn engine_path_goes_copy_dest_to_render_target_and_back() {
        let p = packet(Scene::IngameQuicksheetHud);
        let t = engine_target();
        let c = run(&p, SLOT_ALL, t);
        let state = replay_states(&c, t);
        assert_eq!(state[&Res::Target], St::CopyDest);
        assert!(
            c.transitions
                .iter()
                .any(|x| x.0 == Res::Target && x.2 == St::RenderTarget)
        );
    }

    #[test]
    fn a_target_with_an_srv_skips_the_copy() {
        let p = packet(Scene::IngameQuicksheetHud);
        let t = TargetPass {
            initial: St::RenderTarget,
            final_state: St::RenderTarget,
            source: FrameSource::TargetSrv,
            ..launcher_target()
        };
        let c = run(&p, SLOT_ALL, t);
        assert!(c.copies.is_empty());
        assert_eq!(c.blurs.len(), 3);
        assert_eq!(replay_states(&c, t)[&Res::Target], St::RenderTarget);
    }

    #[test]
    fn rois_travel_in_root_constants_per_level() {
        let p = packet(Scene::IngameQuicksheetHud);
        let f = frame_of(&p, SLOT_ALL);
        let mut plan = BlurPlan::default();
        plan_for(&f, W, H, &mut plan);
        let c = run(&p, SLOT_ALL, engine_target());
        for (level, groups, k) in &c.blurs {
            let rois = plan.rois(*level);
            assert_eq!(k.roi_count as usize, rois.len());
            assert_eq!(&k.rois[..rois.len()], rois);
            assert_eq!(groups[2] as usize, rois.len());
            assert!(k.rois[rois.len()..].iter().all(|r| *r == [0; 4]));
        }
        assert_eq!(c.blurs[0].2.src_scale, 1.0);
    }

    #[test]
    fn hdr_scale_normalises_the_blur_source() {
        let p = packet(Scene::IngameQuicksheetHud);
        let t = TargetPass {
            output_scale: 2.5,
            ..engine_target()
        };
        let c = run(&p, SLOT_ALL, t);
        assert_eq!(c.blurs[0].2.src_scale, 0.4);
        assert_eq!(c.blurs[1].2.src_scale, 1.0);
    }

    #[test]
    fn combined_then_corner_then_off_never_draws_a_hidden_slot() {
        let p = packet(Scene::IngameQuicksheetHud);
        let ranges = *p.ranges();
        let middle = ranges[0];
        let corner = ranges[1];
        assert!(middle.len > 0 && corner.len > 0);
        let all = run(&p, SLOT_MIDDLE | SLOT_CORNER, engine_target());
        assert_eq!(
            all.draws,
            [(middle.start, middle.len), (corner.start, corner.len)]
        );
        assert!(!all.blurs.is_empty());
        let only_corner = run(&p, SLOT_CORNER, engine_target());
        assert_eq!(only_corner.draws, [(corner.start, corner.len)]);
        assert!(only_corner.blurs.is_empty());
        let mut ring = vec![0u8; TOTAL_BYTES];
        let mut core = FrameCore::new(OutputSpec::new(W, H, 1));
        assert_eq!(core.begin(&p, 0, 0, &mut ring), Ok(None));
        let top_only = run(&p, SLOT_TOP, engine_target());
        assert!(top_only.draws.is_empty() && top_only.blurs.is_empty());
    }

    #[test]
    fn draws_stay_inside_the_packet() {
        for scene in Scene::ALL {
            let p = packet(scene);
            let c = run(&p, SLOT_ALL, engine_target());
            let n = p.quads().len() as u32;
            assert_eq!(c.draws.iter().map(|d| d.1).sum::<u32>(), n);
            assert!(c.draws.iter().all(|(b, k)| b + k <= n));
        }
    }
}
