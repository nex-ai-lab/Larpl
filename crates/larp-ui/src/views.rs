use bytemuck::Zeroable;

use crate::blur::{DESIGN_HEIGHT, DESIGN_WIDTH, ui_scale};
use crate::hits::Part;
use crate::motion::Spring;
use crate::primitives::{
    FramePacket, Kind, OutputSpec, PacketError, QuadInstance, Rect, SLOT_CORNER, SLOT_MIDDLE,
    SLOT_TOP, Shape, pack_radius,
};
use crate::text::{TextSystem, Weight};
use crate::theme::{Rgba, SPRING_FOCUS, SPRING_TOGGLE, TypeToken, ty, vd};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scene {
    LauncherHome,
    LauncherGraphics,
    IngameQuicksheetHud,
    IngameCompactHud,
}

impl Scene {
    pub const ALL: [Scene; 4] = [
        Scene::LauncherHome,
        Scene::LauncherGraphics,
        Scene::IngameQuicksheetHud,
        Scene::IngameCompactHud,
    ];

    pub fn file_name(self) -> &'static str {
        match self {
            Scene::LauncherHome => "launcher_home.png",
            Scene::LauncherGraphics => "launcher_graphics.png",
            Scene::IngameQuicksheetHud => "ingame_quicksheet_hud.png",
            Scene::IngameCompactHud => "ingame_compact_hud.png",
        }
    }

    pub fn is_launcher(self) -> bool {
        matches!(self, Scene::LauncherHome | Scene::LauncherGraphics)
    }
}

pub const HUD_ALPHA: u8 = 250;
pub const MAX_CLIP_DEPTH: usize = 8;
pub const SHEET_MIN_W: f32 = 560.0;
pub const SHEET_MAX_W: f32 = 760.0;
pub const SHEET_FRACTION: f32 = 0.35;
pub const MENU_KEY: &str = "≡";
pub const PRODUCT_NAME: &str = "LARP";

pub const PRESETS: [(&str, &str); 5] = [
    ("Low-End PC", "1080p · 30+ fps"),
    ("Series S (XSS)", "1440p · 30 fps"),
    ("Series X (XSX)", "4K · 30 fps"),
    ("PS5 Pro", "4K · 60 fps"),
    ("Cinematic", "4K · RT max"),
];
pub const RECOMMENDED_PRESET: usize = 3;
pub const RECOMMENDED_LABEL: &str = "PS5 Pro · Recommended";

pub const FG_ROW_TEXT: &str = "144 Hz VRR → 69 base / ~138 shown";
pub const CONFLICT_TEXT: &str = "Conflicts with Streamline · ";
pub const HUD_LINE_FPS: &str = "69 base · ~138 shown · Skodar 2×";
pub const HUD_LINE_LOW: &str = "1% low 61.4";
pub const HUD_LINE_TIMES: &str = "CPU 11.8 ms · GPU 12.1 ms";
pub const COMPACT_RATE: &str = "~138 shown · 69 base";
pub const HINT_PILL: &str = "F10 / Start+Select for Settings";
pub const RESTART_SETTING: &str = "Ray Tracing Quality";
pub const RESTART_REASON: &str = "Ray Tracing Quality applies on next launch";
pub const WHY_TEXT: &str = "Your display runs at 144 Hz with VRR. 69 base fps doubles to ~138 shown, which stays inside the VRR window with headroom.";

pub mod node {
    pub const PLAY: u32 = 1;
    pub const PRESET_BASE: u32 = 10;
    pub const NAV_BASE: u32 = 20;
    pub const RAIL_BASE: u32 = 30;
    pub const MODE_SWITCH: u32 = 40;
    pub const ROW_BASE: u32 = 50;
    pub const FIX: u32 = 70;
    pub const WHY: u32 = 71;
    pub const TAB_BASE: u32 = 80;
    pub const SLIDER_BASE: u32 = 90;
    pub const QUICK_ROW_BASE: u32 = 100;
    pub const QUICK_FG: u32 = 110;
    pub const COMPARE: u32 = 111;
    pub const RESTART: u32 = 99;
}

pub struct Painter<'a> {
    packet: &'a mut FramePacket,
    text: &'a mut TextSystem,
    pub s: f32,
    origin: [f32; 2],
    full: [f32; 2],
    clip_stack: [u32; MAX_CLIP_DEPTH + 1],
    depth: usize,
    opacity: u8,
    error: Option<PacketError>,
}

fn q(kind: Kind, rect: [f32; 4], color: Rgba) -> QuadInstance {
    let mut q = QuadInstance::zeroed();
    q.kind = kind as u8;
    q.rect = rect;
    q.color[0] = color.pack();
    q.opacity = 255;
    q
}

impl<'a> Painter<'a> {
    pub fn new(packet: &'a mut FramePacket, text: &'a mut TextSystem) -> Self {
        let (w, h) = (packet.width(), packet.height());
        let s = ui_scale(w, h).max(1e-3);
        Self {
            packet,
            text,
            s,
            origin: [0.0; 2],
            full: [w as f32 / s, h as f32 / s],
            clip_stack: [0; MAX_CLIP_DEPTH + 1],
            depth: 0,
            opacity: 255,
            error: None,
        }
    }

    pub fn set_opacity(&mut self, opacity: f32) {
        self.opacity = (opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    pub fn opacity(&self) -> f32 {
        self.opacity as f32 / 255.0
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn error(&self) -> Option<PacketError> {
        self.error
    }

    fn fail(&mut self, e: PacketError) {
        self.error.get_or_insert(e);
    }

    pub fn full_w(&self) -> f32 {
        self.full[0]
    }

    pub fn full_h(&self) -> f32 {
        self.full[1]
    }

    pub fn set_screen_origin(&mut self) {
        self.origin = [0.0; 2];
    }

    pub fn set_safe_origin(&mut self) {
        self.origin = [
            ((self.full[0] - DESIGN_WIDTH) * 0.5).max(0.0),
            ((self.full[1] - DESIGN_HEIGHT) * 0.5).max(0.0),
        ];
    }

    pub fn begin_slot(&mut self, bit: u32) {
        if let Err(e) = self.packet.begin_slot(bit) {
            self.fail(e);
        }
    }

    fn clip(&self) -> u32 {
        self.clip_stack[self.depth]
    }

    pub fn clip_rect(&self) -> Rect {
        let c = self.packet.clips()[self.clip() as usize];
        Rect::new(c[0], c[1], c[2] - c[0], c[3] - c[1])
    }

    fn tx(&self, x: f32) -> f32 {
        (x + self.origin[0]) * self.s
    }

    fn ty(&self, y: f32) -> f32 {
        (y + self.origin[1]) * self.s
    }

    pub fn px(&self, r: Rect) -> Rect {
        Rect::new(self.tx(r.x), self.ty(r.y), r.w * self.s, r.h * self.s).snapped()
    }

    fn edges(&self, r: Rect) -> [f32; 4] {
        let p = self.px(r);
        [p.x, p.y, p.right(), p.bottom()]
    }

    fn push(&mut self, mut quad: QuadInstance) {
        quad.clip = self.clip();
        quad.opacity = self.opacity;
        if let Err(e) = self.packet.push_quad(quad) {
            self.fail(e);
        }
    }

    pub fn push_clip(&mut self, r: Rect) {
        if self.depth >= MAX_CLIP_DEPTH {
            self.fail(PacketError::ClipDepth);
            return;
        }
        let e = self.edges(r);
        let parent = self.packet.clips()[self.clip() as usize];
        let c = [
            e[0].max(parent[0]),
            e[1].max(parent[1]),
            e[2].min(parent[2]),
            e[3].min(parent[3]),
        ];
        match self.packet.push_clip(c) {
            Ok(index) => {
                self.depth += 1;
                self.clip_stack[self.depth] = index;
            }
            Err(e) => self.fail(e),
        }
    }

    pub fn pop_clip(&mut self) {
        if self.depth == 0 {
            self.fail(PacketError::ClipUnderflow);
            return;
        }
        self.depth -= 1;
    }

    pub fn rect(&mut self, r: Rect, color: Rgba, radius: f32) {
        self.rect_corners(r, color, [radius; 4]);
    }

    pub fn rect_corners(&mut self, r: Rect, color: Rgba, radii: [f32; 4]) {
        let mut quad = q(Kind::Solid, self.edges(r), color);
        quad.radii = radii.map(|v| pack_radius(v * self.s));
        self.push(quad);
    }

    pub fn shape(&mut self, r: Rect, shape: Shape, color: Rgba) {
        let mut quad = q(
            Kind::Solid,
            [
                self.tx(r.x),
                self.ty(r.y),
                self.tx(r.right()),
                self.ty(r.bottom()),
            ],
            color,
        );
        quad.shape = shape as u8;
        self.push(quad);
    }

    pub fn gradient(&mut self, r: Rect, stops: [Rgba; 3], angle_deg: f32, radius: f32) {
        let mut quad = q(Kind::Gradient, self.edges(r), stops[0]);
        quad.color = stops.map(Rgba::pack);
        quad.param = angle_deg;
        quad.radii = [pack_radius(radius * self.s); 4];
        self.push(quad);
    }

    pub fn border(
        &mut self,
        r: Rect,
        color: Rgba,
        stroke: f32,
        radius: f32,
        glow: Option<(Rgba, f32)>,
    ) {
        let mut quad = q(Kind::Border, self.edges(r), color);
        quad.stroke = (stroke * self.s).max(1.0);
        quad.radii = [pack_radius(radius * self.s); 4];
        if let Some((c, px)) = glow {
            quad.color[1] = c.pack();
            quad.param = px * self.s;
        }
        self.push(quad);
    }

    pub fn glass(&mut self, r: Rect, tint: Rgba, radii: [f32; 4], sheen: f32) {
        let e = self.edges(r);
        let mut quad = q(Kind::Glass, e, tint);
        quad.color[1] = vd::GLASS_EDGE.pack();
        quad.param = vd::GLASS_DIM;
        quad.stroke = (1.0 * self.s).max(1.0);
        quad.sheen = (sheen.clamp(0.0, 1.0) * 255.0).round() as u8;
        quad.radii = radii.map(|v| pack_radius(v * self.s));
        self.push(quad);
        let w = i32::try_from(self.packet.width()).unwrap_or(i32::MAX);
        let h = i32::try_from(self.packet.height()).unwrap_or(i32::MAX);
        let rect = [
            (e[0] as i32).clamp(0, w),
            (e[1] as i32).clamp(0, h),
            (e[2].ceil() as i32).clamp(0, w),
            (e[3].ceil() as i32).clamp(0, h),
        ];
        if rect[2] > rect[0] && rect[3] > rect[1] {
            if let Err(e) = self.packet.push_glass(rect) {
                self.fail(e);
            }
        }
    }

    pub fn segment(&mut self, a: [f32; 2], b: [f32; 2], width: f32, color: Rgba) {
        let mut quad = q(
            Kind::SparklineSeg,
            [self.tx(a[0]), self.ty(a[1]), self.tx(b[0]), self.ty(b[1])],
            color,
        );
        quad.stroke = width * self.s;
        self.push(quad);
    }

    pub fn text_px(&self, token: TypeToken) -> f32 {
        (token.size * self.s).round().max(1.0)
    }

    pub fn measure(&mut self, s: &str, token: TypeToken, tabular: bool) -> f32 {
        let px = self.text_px(token);
        self.text.measure(s, weight(token), px, tabular) / self.s
    }

    pub fn text(
        &mut self,
        s: &str,
        x: f32,
        baseline: f32,
        token: TypeToken,
        color: Rgba,
        tabular: bool,
    ) -> f32 {
        let px = self.text_px(token);
        let clip = self.clip();
        let (ox, oy) = (self.tx(x).round(), self.ty(baseline).round());
        let opacity = self.opacity;
        let packet = &mut *self.packet;
        let mut error = None;
        let width = self
            .text
            .layout(s, weight(token), px, tabular, ox, oy, |g| {
                let w = (g.uv[2] - g.uv[0]) as f32;
                let h = (g.uv[3] - g.uv[1]) as f32;
                let mut quad = q(
                    Kind::Glyph,
                    [g.x as f32, g.y as f32, g.x as f32 + w, g.y as f32 + h],
                    color,
                );
                quad.uv = g.uv;
                quad.clip = clip;
                quad.opacity = opacity;
                if let Err(e) = packet.push_quad(quad) {
                    error.get_or_insert(e);
                }
            });
        if let Some(e) = error {
            self.fail(e);
        }
        width / self.s
    }

    pub fn text_right(
        &mut self,
        s: &str,
        right: f32,
        baseline: f32,
        token: TypeToken,
        color: Rgba,
        tabular: bool,
    ) -> f32 {
        let w = self.measure(s, token, tabular);
        self.text(s, right - w, baseline, token, color, tabular);
        right - w
    }

    pub fn text_center(&mut self, s: &str, cx: f32, baseline: f32, token: TypeToken, color: Rgba) {
        let w = self.measure(s, token, false);
        self.text(s, cx - w * 0.5, baseline, token, color, false);
    }

    fn wrap_lines(
        &mut self,
        s: &str,
        max_w: f32,
        token: TypeToken,
        mut line: impl FnMut(&mut Self, &str, usize),
    ) -> usize {
        let mut start = 0usize;
        let mut end = 0usize;
        let mut n = 0usize;
        for (i, word) in s.split(' ').enumerate() {
            let word_start = s[end..].find(word).map_or(end, |o| end + o);
            let word_end = word_start + word.len();
            if i > 0 && self.measure(&s[start..word_end], token, false) > max_w {
                line(self, &s[start..end], n);
                n += 1;
                start = word_start;
            }
            end = word_end;
        }
        if end > start {
            line(self, &s[start..end], n);
            n += 1;
        }
        n
    }

    pub fn wrap(
        &mut self,
        s: &str,
        x: f32,
        baseline: f32,
        max_w: f32,
        token: TypeToken,
        color: Rgba,
    ) -> f32 {
        let n = self.wrap_lines(s, max_w, token, |p, l, i| {
            p.text(l, x, baseline + i as f32 * token.line, token, color, false);
        });
        baseline + n.saturating_sub(1) as f32 * token.line
    }

    pub fn wrapped_height(&mut self, s: &str, max_w: f32, token: TypeToken) -> f32 {
        let n = self.wrap_lines(s, max_w, token, |_, _, _| {});
        n as f32 * token.line
    }

    pub fn check(&mut self, x: f32, y: f32, size: f32, color: Rgba) {
        let w = (size * 0.14).max(1.6);
        self.segment(
            [x, y + size * 0.55],
            [x + size * 0.38, y + size * 0.9],
            w,
            color,
        );
        self.segment(
            [x + size * 0.38, y + size * 0.9],
            [x + size, y + size * 0.12],
            w,
            color,
        );
    }

    pub fn restart_icon(&mut self, cx: f32, cy: f32, r: f32, color: Rgba) {
        let steps = 14;
        let (a0, a1) = (-0.35f32, 4.6f32);
        let point = |a: f32| [cx + r * a.cos(), cy + r * a.sin()];
        for i in 0..steps {
            let t0 = a0 + (a1 - a0) * i as f32 / steps as f32;
            let t1 = a0 + (a1 - a0) * (i + 1) as f32 / steps as f32;
            self.segment(point(t0), point(t1), 2.0, color);
        }
        let tip = point(a0);
        self.shape(
            Rect::new(tip[0] - 5.0, tip[1] - 8.0, 10.0, 8.0),
            Shape::TriangleUp,
            color,
        );
    }

    pub fn keycap(&mut self, label: &str, x: f32, cy: f32, color: Rgba) -> f32 {
        let tw = self.measure(label, ty::OVERLINE, false);
        let w = (tw + 14.0).max(26.0);
        let r = Rect::new(x, cy - 13.0, w, 26.0);
        self.rect(r, vd::SURFACE_HOVER.with_alpha(220), 7.0);
        self.border(r, vd::BORDER_CONTROL, 1.0, 7.0, None);
        if label == MENU_KEY {
            for dy in [-5.0, 0.0, 5.0] {
                self.rect(
                    Rect::new(x + w * 0.5 - 6.0, cy + dy - 1.0, 12.0, 2.0),
                    color,
                    1.0,
                );
            }
        } else {
            self.text_center(label, x + w * 0.5, cy + 5.0, ty::OVERLINE, color);
        }
        w
    }

    pub fn hit(&mut self, node: u32, part: Part, r: Rect) {
        let clip = self.clip_rect();
        let p = self.px(r);
        if let Err(e) = self.packet.hits_mut().push(node, part, p, clip) {
            self.fail(e);
        }
    }

    pub fn hit_row(&mut self, node: u32, r: Rect, split_x: f32) {
        let clip = self.clip_rect();
        let p = self.px(r);
        let split = self.tx(split_x).round();
        if let Err(e) = self.packet.hits_mut().push_row(node, p, split, clip) {
            self.fail(e);
        }
    }

    pub fn hit_stepper(&mut self, node: u32, r: Rect, split_x: f32) {
        let clip = self.clip_rect();
        let p = self.px(r);
        let split = self.tx(split_x).round();
        if let Err(e) = self.packet.hits_mut().push_stepper(node, p, split, clip) {
            self.fail(e);
        }
    }

    pub fn hit_slider(&mut self, node: u32, track: Rect, knob_x: f32) {
        let clip = self.clip_rect();
        let p = self.px(track);
        let (s, kx) = (self.s, self.tx(knob_x));
        if let Err(e) = self.packet.hits_mut().push_slider(node, p, kx, clip, s) {
            self.fail(e);
        }
    }
}

fn weight(token: TypeToken) -> Weight {
    if token.semibold {
        Weight::Semibold
    } else {
        Weight::Regular
    }
}

pub struct SceneState {
    pub t: f64,
}

impl Default for SceneState {
    fn default() -> Self {
        Self { t: 1.2 }
    }
}

fn spring_pos(token: crate::theme::SpringToken, from: f64, to: f64, t: f64) -> f32 {
    let mut s = Spring::at_rest(from, token, 0.0);
    s.retarget(to, 0.0);
    s.eval(t).x as f32
}

pub fn build(
    scene: Scene,
    packet: &mut FramePacket,
    text: &mut TextSystem,
    spec: OutputSpec,
    revision: u64,
    state: &SceneState,
) -> Result<(), PacketError> {
    packet.reset(spec, revision);
    text.set_scale(ui_scale(spec.width, spec.height));
    let mut p = Painter::new(packet, text);
    match scene {
        Scene::LauncherHome => {
            p.begin_slot(SLOT_MIDDLE);
            launcher_home(&mut p, state);
        }
        Scene::LauncherGraphics => {
            p.begin_slot(SLOT_MIDDLE);
            launcher_graphics(&mut p, state);
        }
        Scene::IngameQuicksheetHud => {
            p.begin_slot(SLOT_CORNER);
            full_hud(&mut p);
            p.begin_slot(SLOT_MIDDLE);
            quicksheet(&mut p, state);
        }
        Scene::IngameCompactHud => {
            p.begin_slot(SLOT_CORNER);
            compact_hud(&mut p);
            p.begin_slot(SLOT_TOP);
            hint_pill(&mut p);
        }
    }
    if p.depth != 0 {
        p.fail(PacketError::ClipDepth);
    }
    let error = p.error();
    packet.finish();
    packet.set_atlas_generation(text.atlas().generation());
    match error {
        Some(e) => Err(e),
        None => packet.validate(spec).map(|_| ()),
    }
}

fn wordmark(p: &mut Painter, x: f32, baseline: f32) {
    let w = p.text(
        PRODUCT_NAME,
        x,
        baseline,
        ty::TITLE_M,
        vd::TEXT_PRIMARY,
        false,
    );
    p.gradient(
        Rect::new(x, baseline + 8.0, w, 3.0),
        vd::SUNSET_STOPS,
        90.0,
        1.5,
    );
}

fn play_button(p: &mut Painter, r: Rect) {
    p.border(
        r,
        vd::PLAY_GLOW.with_alpha(0),
        1.0,
        vd::RADIUS_PILL,
        Some((vd::PLAY_GLOW, 18.0)),
    );
    p.gradient(r, vd::SUNSET_STOPS, vd::SUNSET_ANGLE_DEG, vd::RADIUS_PILL);
    p.shape(
        Rect::new(r.x + 34.0, r.y + r.h * 0.5 - 11.0, 18.0, 22.0),
        Shape::TriangleRight,
        vd::ON_ACCENT,
    );
    p.text(
        "PLAY",
        r.x + 66.0,
        r.y + r.h * 0.5 + 8.0,
        ty::TITLE_M,
        vd::ON_ACCENT,
        false,
    );
    p.hit(node::PLAY, Part::Button, r);
}

fn preset_chip(p: &mut Painter, r: Rect, i: usize, selected: bool) {
    let (name, caption) = PRESETS[i];
    if selected {
        p.rect(r, vd::FOCUS_FILL, vd::RADIUS_M);
        p.border(
            r,
            vd::FOCUS_RING,
            2.0,
            vd::RADIUS_M,
            Some((vd::FOCUS_GLOW, 14.0)),
        );
    } else {
        p.rect(r, vd::SURFACE_OVERLAY.with_alpha(150), vd::RADIUS_M);
        p.border(r, vd::BORDER_STRONG, 1.0, vd::RADIUS_M, None);
    }
    let caption_color = if selected {
        vd::TEXT_PRIMARY
    } else {
        vd::TEXT_SECONDARY
    };
    p.text(
        name,
        r.x + 18.0,
        r.y + 34.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        false,
    );
    p.text(
        caption,
        r.x + 18.0,
        r.y + 58.0,
        ty::CAPTION,
        caption_color,
        false,
    );
    if i == RECOMMENDED_PRESET {
        let label = "Recommended";
        let w = p.measure(label, ty::OVERLINE, false) + 20.0;
        let fits = p.measure(name, ty::LABEL, false) + 18.0 + 12.0 + w + 12.0 <= r.w;
        let badge = if fits {
            Rect::new(r.right() - w - 12.0, r.y + 14.0, w, 24.0)
        } else {
            Rect::new(r.right() - w - 10.0, r.y - 12.0, w, 24.0)
        };
        p.gradient(
            badge,
            vd::SUNSET_STOPS,
            vd::SUNSET_ANGLE_DEG,
            vd::RADIUS_PILL,
        );
        p.text(
            label,
            badge.x + 10.0,
            badge.y + 17.0,
            ty::OVERLINE,
            vd::ON_ACCENT,
            false,
        );
    }
    p.hit(node::PRESET_BASE + i as u32, Part::Chip, r);
}

fn preset_strip(p: &mut Painter, x: f32, y: f32, total_w: f32, selected: usize) {
    let gap = 14.0;
    let w = (total_w - gap * 4.0) / 5.0;
    for i in 0..5 {
        preset_chip(
            p,
            Rect::new(x + i as f32 * (w + gap), y, w, 76.0),
            i,
            i == selected,
        );
    }
}

fn launcher_scrim(p: &mut Painter) {
    p.set_screen_origin();
    let (w, h) = (p.full_w(), p.full_h());
    let copy_edge = ((w - DESIGN_WIDTH) * 0.5).max(0.0) + 720.0;
    p.gradient(
        Rect::new(0.0, 0.0, copy_edge * 2.0, h),
        [
            vd::SURFACE_VOID.with_alpha(250),
            vd::SURFACE_VOID.with_alpha(245),
            vd::SURFACE_VOID.with_alpha(0),
        ],
        90.0,
        0.0,
    );
    p.gradient(
        Rect::new(0.0, h - 480.0, w, 480.0),
        [
            vd::SURFACE_VOID.with_alpha(0),
            vd::SURFACE_VOID.with_alpha(240),
            vd::SURFACE_VOID.with_alpha(252),
        ],
        180.0,
        0.0,
    );
    p.gradient(
        Rect::new(0.0, 0.0, w, 176.0),
        [
            vd::SURFACE_VOID.with_alpha(250),
            vd::SURFACE_VOID.with_alpha(245),
            vd::SURFACE_VOID.with_alpha(0),
        ],
        180.0,
        0.0,
    );
    p.set_safe_origin();
}

fn top_nav(p: &mut Painter, active: usize, state: &SceneState) {
    wordmark(p, 72.0, 64.0);
    let items = ["Play", "Graphics", "Mods", "Library"];
    let mut x = 440.0;
    let mut slots = [(0.0f32, 0.0f32); 4];
    for (i, label) in items.iter().enumerate() {
        let w = p.measure(label, ty::LABEL, false) + 36.0;
        slots[i] = (x, w);
        x += w + 8.0;
    }
    let from = slots[0];
    let to = slots[active];
    let px = spring_pos(SPRING_FOCUS, from.0 as f64, to.0 as f64, state.t);
    let pw = spring_pos(SPRING_FOCUS, from.1 as f64, to.1 as f64, state.t);
    p.rect(
        Rect::new(px, 36.0, pw, 42.0),
        vd::SURFACE_HOVER.with_alpha(200),
        vd::RADIUS_PILL,
    );
    p.border(
        Rect::new(px, 36.0, pw, 42.0),
        vd::BORDER_STRONG,
        1.0,
        vd::RADIUS_PILL,
        None,
    );
    for (i, label) in items.iter().enumerate() {
        let (sx, sw) = slots[i];
        let color = if i == active {
            vd::TEXT_PRIMARY
        } else {
            vd::TEXT_SECONDARY
        };
        p.text(label, sx + 18.0, 63.0, ty::LABEL, color, false);
        p.hit(
            node::NAV_BASE + i as u32,
            Part::Tab,
            Rect::new(sx, 36.0, sw, 42.0),
        );
    }
    let avatar = Rect::new(DESIGN_WIDTH - 72.0 - 44.0, 35.0, 44.0, 44.0);
    p.gradient(
        avatar,
        [vd::ACCENT_CYAN, vd::STATUS_INFO, vd::STATUS_EXPERIMENTAL],
        135.0,
        vd::RADIUS_PILL,
    );
    p.text_center(
        "P1",
        avatar.x + 22.0,
        avatar.y + 28.0,
        ty::LABEL,
        vd::ON_ACCENT,
    );
}

fn hint_bar(p: &mut Painter, hints: &[(&str, &str)]) {
    let mut x = DESIGN_WIDTH - 72.0;
    for (key, label) in hints.iter().rev() {
        let lw = p.measure(label, ty::CAPTION, false);
        x -= lw;
        p.text(label, x, 1036.0, ty::CAPTION, vd::TEXT_SECONDARY, false);
        let kw = p.measure(key, ty::OVERLINE, false) + 14.0;
        x -= kw.max(26.0) + 10.0;
        p.keycap(key, x, 1031.0, vd::TEXT_PRIMARY);
        x -= 28.0;
    }
}

fn launcher_home(p: &mut Painter, state: &SceneState) {
    launcher_scrim(p);
    top_nav(p, 0, state);
    p.text(
        "XBOX SERIES · D3D12",
        72.0,
        300.0,
        ty::OVERLINE,
        vd::ACCENT_SUNSET,
        false,
    );
    p.text(
        PRODUCT_NAME,
        70.0,
        366.0,
        ty::DISPLAY,
        vd::TEXT_PRIMARY,
        false,
    );
    p.wrap(
        "Experimental drop-in launcher. Your preset, frame generation and display settings are checked before every launch.",
        72.0,
        412.0,
        620.0,
        ty::BODY,
        vd::TEXT_SECONDARY,
    );
    play_button(p, Rect::new(72.0, 490.0, 250.0, 68.0));
    let ready = Rect::new(344.0, 502.0, 260.0, 44.0);
    p.rect(ready, vd::SURFACE_RAISED.with_alpha(200), vd::RADIUS_PILL);
    p.border(ready, vd::BORDER_STRONG, 1.0, vd::RADIUS_PILL, None);
    p.rect(
        Rect::new(ready.x + 18.0, ready.y + 17.0, 10.0, 10.0),
        vd::STATUS_SUCCESS,
        vd::RADIUS_PILL,
    );
    p.text(
        "Ready · shaders warm",
        ready.x + 40.0,
        ready.y + 28.0,
        ty::CAPTION,
        vd::TEXT_PRIMARY,
        false,
    );

    let panel = Rect::new(56.0, 724.0, DESIGN_WIDTH - 112.0, 250.0);
    p.glass(panel, vd::GLASS_TINT_SHEET, [vd::RADIUS_L; 4], 0.08);
    p.text(
        "GRAPHICS PRESET",
        panel.x + 28.0,
        panel.y + 42.0,
        ty::OVERLINE,
        vd::TEXT_TERTIARY,
        false,
    );
    p.text_right(
        RECOMMENDED_LABEL,
        panel.right() - 28.0,
        panel.y + 42.0,
        ty::CAPTION,
        vd::TEXT_SECONDARY,
        false,
    );
    preset_strip(
        p,
        panel.x + 28.0,
        panel.y + 64.0,
        panel.w - 56.0,
        RECOMMENDED_PRESET,
    );
    let stats = [
        ("Display", "3840 × 2160 · 144 Hz VRR"),
        ("Frame generation", "Skodar FG 2×"),
        ("Upscaler", "DLSS K · Quality"),
    ];
    let col_w = (panel.w - 56.0) / 3.0;
    for (i, (k, v)) in stats.iter().enumerate() {
        let x = panel.x + 28.0 + i as f32 * col_w;
        p.check(x, panel.y + 176.0, 14.0, vd::STATUS_SUCCESS);
        p.text(
            k,
            x + 26.0,
            panel.y + 190.0,
            ty::CAPTION,
            vd::TEXT_TERTIARY,
            false,
        );
        p.text(
            v,
            x + 26.0,
            panel.y + 216.0,
            ty::LABEL,
            vd::TEXT_PRIMARY,
            false,
        );
    }
    hint_bar(
        p,
        &[("A", "Play"), ("Y", "Graphics"), (MENU_KEY, "Settings")],
    );
}

fn toggle(p: &mut Painter, x: f32, cy: f32, on: bool, state: &SceneState, node_id: u32) {
    let track = Rect::new(x, cy - 14.0, 52.0, 28.0);
    let knob_x = spring_pos(
        SPRING_TOGGLE,
        if on { 0.0 } else { 24.0 } as f64,
        if on { 24.0 } else { 0.0 },
        state.t,
    );
    if on {
        p.gradient(
            track,
            vd::SUNSET_STOPS,
            vd::SUNSET_ANGLE_DEG,
            vd::RADIUS_PILL,
        );
    } else {
        p.rect(track, vd::SURFACE_HOVER, vd::RADIUS_PILL);
        p.border(track, vd::BORDER_CONTROL, 1.0, vd::RADIUS_PILL, None);
    }
    let knob = if on {
        vd::TEXT_PRIMARY
    } else {
        vd::TEXT_SECONDARY
    };
    p.rect(
        Rect::new(x + 4.0 + knob_x, cy - 10.0, 20.0, 20.0),
        knob,
        vd::RADIUS_PILL,
    );
    p.hit(
        node_id,
        Part::Toggle,
        Rect::new(x - 6.0, cy - 20.0, 64.0, 40.0),
    );
}

fn stepper(p: &mut Painter, right: f32, cy: f32, value: &str, text: Rgba) {
    p.shape(
        Rect::new(right - 10.0, cy - 7.0, 10.0, 14.0),
        Shape::TriangleRight,
        text,
    );
    let x = p.text_right(
        value,
        right - 22.0,
        cy + 6.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        false,
    );
    p.shape(
        Rect::new(x - 22.0, cy - 7.0, 10.0, 14.0),
        Shape::TriangleLeft,
        text,
    );
}

fn slider(
    p: &mut Painter,
    x: f32,
    cy: f32,
    w: f32,
    value: f32,
    default: f32,
    sunset: bool,
    node_id: u32,
) {
    let track = Rect::new(x, cy - 3.0, w, 6.0);
    p.rect(track, vd::SURFACE_HOVER, vd::RADIUS_PILL);
    let fill = Rect::new(x, cy - 3.0, w * value, 6.0);
    if sunset {
        p.gradient(fill, vd::SUNSET_STOPS, 90.0, vd::RADIUS_PILL);
    } else {
        p.rect(fill, vd::ACCENT_CYAN, vd::RADIUS_PILL);
    }
    let tick_x = x + w * default;
    p.rect(
        Rect::new(tick_x - 1.0, cy - 11.0, 2.0, 22.0),
        vd::TEXT_TERTIARY,
        1.0,
    );
    let kx = x + w * value;
    p.border(
        Rect::new(kx - 11.0, cy - 11.0, 22.0, 22.0),
        vd::TEXT_PRIMARY.with_alpha(0),
        1.0,
        vd::RADIUS_PILL,
        Some((Rgba::hex(0x000000).with_alpha(120), 6.0)),
    );
    p.rect(
        Rect::new(kx - 11.0, cy - 11.0, 22.0, 22.0),
        vd::TEXT_PRIMARY,
        vd::RADIUS_PILL,
    );
    p.hit_slider(node_id, track, kx);
}

fn conflict_badge(p: &mut Painter, x: f32, cy: f32) -> f32 {
    p.shape(
        Rect::new(x, cy - 10.0, 20.0, 20.0),
        Shape::Octagon,
        vd::STATUS_DANGER,
    );
    p.rect(
        Rect::new(x + 9.0, cy - 6.0, 2.0, 8.0),
        vd::TEXT_PRIMARY,
        1.0,
    );
    p.rect(
        Rect::new(x + 9.0, cy + 4.0, 2.0, 2.0),
        vd::TEXT_PRIMARY,
        1.0,
    );
    let w = p.text(
        CONFLICT_TEXT,
        x + 30.0,
        cy + 5.0,
        ty::CAPTION,
        vd::STATUS_DANGER_TEXT,
        false,
    );
    let fx = x + 30.0 + w;
    let fw = p.text("Fix", fx, cy + 5.0, ty::CAPTION, vd::ACCENT_CYAN, false);
    p.rect(Rect::new(fx, cy + 9.0, fw, 1.5), vd::ACCENT_CYAN, 0.0);
    p.hit(
        node::FIX,
        Part::Button,
        Rect::new(fx - 6.0, cy - 14.0, fw + 12.0, 28.0),
    );
    fx + fw
}

pub fn graphics_detail_rect() -> Rect {
    Rect::new(1296.0, 116.0, DESIGN_WIDTH - 1296.0 - 56.0, 868.0)
}

fn launcher_graphics(p: &mut Painter, state: &SceneState) {
    p.set_screen_origin();
    let (fw, fh) = (p.full_w(), p.full_h());
    p.rect(
        Rect::new(0.0, 0.0, fw, fh),
        vd::SURFACE_VOID.with_alpha(120),
        0.0,
    );
    launcher_scrim(p);
    top_nav(p, 1, state);

    let rail = Rect::new(56.0, 116.0, 300.0, 868.0);
    p.glass(rail, vd::GLASS_TINT_FULL, [vd::RADIUS_L; 4], 0.06);
    p.text(
        "GRAPHICS",
        rail.x + 24.0,
        rail.y + 44.0,
        ty::OVERLINE,
        vd::TEXT_TERTIARY,
        false,
    );
    let rail_items = [
        "Presets",
        "Display",
        "Quality",
        "Frame Generation",
        "Ray Tracing",
        "Advanced",
    ];
    for (i, label) in rail_items.iter().enumerate() {
        let r = Rect::new(
            rail.x + 12.0,
            rail.y + 64.0 + i as f32 * 56.0,
            rail.w - 24.0,
            48.0,
        );
        if i == 3 {
            p.rect(r, vd::SURFACE_HOVER.with_alpha(230), vd::RADIUS_S);
            p.gradient(
                Rect::new(r.x, r.y + 10.0, 4.0, r.h - 20.0),
                vd::SUNSET_STOPS,
                180.0,
                2.0,
            );
        }
        let color = if i == 3 {
            vd::TEXT_PRIMARY
        } else {
            vd::TEXT_SECONDARY
        };
        p.text(label, r.x + 20.0, r.y + 31.0, ty::LABEL, color, false);
        p.hit(node::RAIL_BASE + i as u32, Part::Row, r);
    }

    let main = Rect::new(376.0, 116.0, 900.0, 868.0);
    p.glass(main, vd::GLASS_TINT_SHEET, [vd::RADIUS_L; 4], 0.08);
    p.text(
        "Frame Generation",
        main.x + 32.0,
        main.y + 52.0,
        ty::TITLE_L,
        vd::TEXT_PRIMARY,
        false,
    );
    p.text(
        "Tuned for your display and preset.",
        main.x + 32.0,
        main.y + 82.0,
        ty::CAPTION,
        vd::TEXT_SECONDARY,
        false,
    );

    let sw = Rect::new(main.right() - 32.0 - 236.0, main.y + 26.0, 236.0, 44.0);
    p.rect(sw, vd::SURFACE_BASE.with_alpha(220), vd::RADIUS_PILL);
    p.border(sw, vd::BORDER_STRONG, 1.0, vd::RADIUS_PILL, None);
    let knob_x = spring_pos(
        SPRING_TOGGLE,
        (sw.x + 118.0) as f64,
        (sw.x + 4.0) as f64,
        state.t,
    );
    p.rect(
        Rect::new(knob_x, sw.y + 4.0, 114.0, 36.0),
        vd::SURFACE_HOVER,
        vd::RADIUS_PILL,
    );
    p.border(
        Rect::new(knob_x, sw.y + 4.0, 114.0, 36.0),
        vd::BORDER_CONTROL,
        1.0,
        vd::RADIUS_PILL,
        None,
    );
    p.text_center(
        "Simple",
        sw.x + 61.0,
        sw.y + 28.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
    );
    p.text_center(
        "Advanced",
        sw.x + 175.0,
        sw.y + 28.0,
        ty::LABEL,
        vd::TEXT_SECONDARY,
    );
    p.hit(node::MODE_SWITCH, Part::Toggle, sw);

    p.text(
        "PRESET",
        main.x + 32.0,
        main.y + 128.0,
        ty::OVERLINE,
        vd::TEXT_TERTIARY,
        false,
    );
    preset_strip(
        p,
        main.x + 32.0,
        main.y + 142.0,
        main.w - 64.0,
        RECOMMENDED_PRESET,
    );

    let rows_top = main.y + 250.0;
    let row_h = 78.0;
    let focused = 1usize;
    let focus_y = spring_pos(
        SPRING_FOCUS,
        (rows_top) as f64,
        (rows_top + focused as f32 * row_h) as f64,
        state.t,
    );
    let fr = Rect::new(main.x + 16.0, focus_y, main.w - 32.0, row_h - 6.0);
    p.rect(fr, vd::FOCUS_FILL, vd::RADIUS_M);
    p.border(
        fr,
        vd::FOCUS_RING,
        2.0,
        vd::RADIUS_M,
        Some((vd::FOCUS_GLOW, 12.0)),
    );

    let lx = main.x + 40.0;
    let rx = main.right() - 40.0;
    let split = main.x + main.w * 0.5;
    p.push_clip(main);
    for i in 0..6u32 {
        let r = Rect::new(
            main.x + 16.0,
            rows_top + i as f32 * row_h,
            main.w - 32.0,
            row_h - 6.0,
        );
        let cy = r.y + r.h * 0.5;
        let id = node::ROW_BASE + i;
        let sub = if i as usize == focused {
            vd::TEXT_PRIMARY
        } else {
            vd::TEXT_SECONDARY
        };
        if i > 0 {
            p.rect(
                Rect::new(lx, r.y - 3.0, main.w - 80.0, 1.0),
                vd::BORDER_HAIRLINE,
                0.0,
            );
        }
        match i {
            0 => {
                p.hit_stepper(id, r, split);
                p.text("Upscaler", lx, cy + 6.0, ty::LABEL, vd::TEXT_PRIMARY, false);
                stepper(p, rx, cy, "DLSS K · Quality", sub);
            }
            1 => {
                p.hit_row(id, r, split);
                p.text(
                    "Frame Generation",
                    lx,
                    cy - 4.0,
                    ty::LABEL,
                    vd::TEXT_PRIMARY,
                    false,
                );
                let w = p.text(FG_ROW_TEXT, lx, cy + 20.0, ty::CAPTION, sub, true);
                p.check(lx + w + 8.0, cy + 7.0, 14.0, vd::STATUS_SUCCESS);
                let pill_label = "Skodar FG 2×";
                let pw = p.measure(pill_label, ty::LABEL, false) + 28.0;
                let pill = Rect::new(rx - 52.0 - 16.0 - pw, cy - 17.0, pw, 34.0);
                p.border(pill, vd::ACCENT_CORAL, 1.5, vd::RADIUS_PILL, None);
                p.text(
                    pill_label,
                    pill.x + 14.0,
                    cy + 6.0,
                    ty::LABEL,
                    vd::TEXT_PRIMARY,
                    false,
                );
                toggle(p, rx - 52.0, cy, true, state, id);
            }
            2 => {
                p.hit_row(id, r, split);
                p.text(
                    "Third-party frame limiter",
                    lx,
                    cy - 4.0,
                    ty::LABEL,
                    vd::TEXT_PRIMARY,
                    false,
                );
                conflict_badge(p, lx, cy + 16.0);
                toggle(p, rx - 52.0, cy, true, state, id);
            }
            3 => {
                p.hit_row(id, r, split);
                p.text(
                    "Sunset grade",
                    lx,
                    cy + 6.0,
                    ty::LABEL,
                    vd::TEXT_PRIMARY,
                    false,
                );
                p.text_right("65", rx, cy + 6.0, ty::LABEL, vd::TEXT_PRIMARY, true);
                slider(
                    p,
                    split,
                    cy,
                    rx - 56.0 - split,
                    0.65,
                    0.5,
                    true,
                    node::SLIDER_BASE,
                );
            }
            4 => {
                p.hit_row(id, r, split);
                p.text(
                    "Motion blur",
                    lx,
                    cy + 6.0,
                    ty::LABEL,
                    vd::TEXT_PRIMARY,
                    false,
                );
                toggle(p, rx - 52.0, cy, false, state, id);
            }
            _ => {
                p.hit_stepper(id, r, split);
                p.text(
                    "Ray-traced reflections",
                    lx,
                    cy + 6.0,
                    ty::LABEL,
                    vd::TEXT_PRIMARY,
                    false,
                );
                stepper(p, rx, cy, "High", sub);
            }
        }
    }
    p.pop_clip();

    let detail = graphics_detail_rect();
    if detail.w >= 320.0 {
        graphics_detail(p, detail);
    }
    hint_bar(p, &[("A", "Toggle"), ("X", "Why?"), ("B", "Back")]);
}

fn graphics_detail(p: &mut Painter, detail: Rect) {
    p.glass(detail, vd::GLASS_TINT_SHEET, [vd::RADIUS_L; 4], 0.08);
    let dx = detail.x + 28.0;
    let dw = detail.w - 56.0;
    p.text(
        "SELECTED",
        dx,
        detail.y + 44.0,
        ty::OVERLINE,
        vd::TEXT_TERTIARY,
        false,
    );
    p.text(
        "Skodar FG 2×",
        dx,
        detail.y + 82.0,
        ty::TITLE_M,
        vd::TEXT_PRIMARY,
        false,
    );
    let y = p.wrap(
        "Generates one extra frame between each rendered frame. Input latency stays close to the base frame rate.",
        dx,
        detail.y + 118.0,
        dw,
        ty::BODY,
        vd::TEXT_SECONDARY,
    );
    let body_h = p.wrapped_height(WHY_TEXT, dw - 40.0, ty::CAPTION);
    let why = Rect::new(dx, y + 24.0, dw, 52.0 + body_h + 12.0);
    p.rect(why, vd::SURFACE_BASE.with_alpha(170), vd::RADIUS_M);
    p.border(why, vd::BORDER_HAIRLINE, 1.0, vd::RADIUS_M, None);
    p.text(
        "Why?",
        why.x + 20.0,
        why.y + 36.0,
        ty::LABEL,
        vd::ACCENT_CYAN,
        false,
    );
    p.hit(node::WHY, Part::Button, Rect::new(why.x, why.y, 90.0, 52.0));
    p.wrap(
        WHY_TEXT,
        why.x + 20.0,
        why.y + 64.0,
        why.w - 40.0,
        ty::CAPTION,
        vd::TEXT_SECONDARY,
    );
    let perf_y = why.bottom() + 44.0;
    p.text(
        "PERFORMANCE COST",
        dx,
        perf_y,
        ty::OVERLINE,
        vd::TEXT_TERTIARY,
        false,
    );
    let bar = Rect::new(dx, perf_y + 20.0, dw, 14.0);
    p.rect(bar, vd::SURFACE_HOVER, vd::RADIUS_PILL);
    p.gradient(
        Rect::new(bar.x, bar.y, bar.w * 0.18, bar.h),
        vd::SUNSET_STOPS,
        90.0,
        vd::RADIUS_PILL,
    );
    p.text(
        "+0.9 ms GPU",
        dx,
        perf_y + 64.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        true,
    );
    p.text_right(
        "+310 MB VRAM",
        dx + dw,
        perf_y + 64.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        true,
    );
    p.text(
        "Low impact on PS5 Pro preset",
        dx,
        perf_y + 92.0,
        ty::CAPTION,
        vd::TEXT_TERTIARY,
        false,
    );
}

fn hint_pill(p: &mut Painter) {
    p.set_screen_origin();
    let w = p.measure(HINT_PILL, ty::CAPTION, false) + 40.0;
    let r = Rect::new((p.full_w() - w) * 0.5, 28.0, w, 36.0);
    p.rect(r, vd::SURFACE_VOID.with_alpha(HUD_ALPHA), vd::RADIUS_PILL);
    p.border(r, vd::BORDER_STRONG, 1.0, vd::RADIUS_PILL, None);
    p.text(
        HINT_PILL,
        r.x + 20.0,
        r.y + 24.0,
        ty::CAPTION,
        vd::TEXT_PRIMARY,
        false,
    );
}

pub fn frame_time_samples() -> [f32; 120] {
    let mut seed = 0x2545_f491u32;
    std::array::from_fn(|i| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let noise = (seed % 1000) as f32 / 1000.0 - 0.5;
        let spike = match i {
            37 => 9.6,
            38 => 4.1,
            91 => 6.8,
            _ => 0.0,
        };
        14.5 + noise * 1.6 + (i as f32 * 0.21).sin() * 0.5 + spike
    })
}

fn pill_tag(p: &mut Painter, x: f32, y: f32, label: &str, fg: Rgba, bg: Rgba) -> f32 {
    pill_tag_with_icon(p, x, y, label, fg, bg, 0.0)
}

fn pill_tag_with_icon(
    p: &mut Painter,
    x: f32,
    y: f32,
    label: &str,
    fg: Rgba,
    bg: Rgba,
    icon_w: f32,
) -> f32 {
    let w = p.measure(label, ty::OVERLINE, false) + 22.0 + icon_w;
    let r = Rect::new(x, y, w, 26.0);
    p.rect(r, bg, vd::RADIUS_PILL);
    p.text(label, x + 11.0, y + 18.0, ty::OVERLINE, fg, false);
    w
}

fn full_hud(p: &mut Painter) {
    p.set_screen_origin();
    let panel = Rect::new(32.0, 84.0, 452.0, 360.0);
    p.rect(panel, vd::SURFACE_VOID.with_alpha(HUD_ALPHA), vd::RADIUS_M);
    p.border(panel, vd::BORDER_STRONG, 1.0, vd::RADIUS_M, None);
    let x = panel.x + 22.0;
    p.text(
        "F9 · FULLGRAPH",
        x,
        panel.y + 30.0,
        ty::OVERLINE,
        vd::TEXT_SECONDARY,
        false,
    );
    p.text(
        HUD_LINE_FPS,
        x,
        panel.y + 62.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        true,
    );
    p.text(
        HUD_LINE_LOW,
        x,
        panel.y + 88.0,
        ty::CAPTION,
        vd::TEXT_SECONDARY,
        true,
    );
    p.text(
        HUD_LINE_TIMES,
        x,
        panel.y + 112.0,
        ty::CAPTION,
        vd::TEXT_SECONDARY,
        true,
    );

    let graph = Rect::new(x, panel.y + 130.0, panel.w - 44.0, 120.0);
    p.rect(graph, vd::SURFACE_BASE.with_alpha(200), vd::RADIUS_XS);
    let max_ms = 40.0;
    let to_y = |ms: f32| graph.bottom() - 6.0 - (ms / max_ms) * (graph.h - 12.0);
    for (ms, label) in [(16.67f32, "16.7"), (33.33, "33.3")] {
        let gy = to_y(ms);
        p.rect(
            Rect::new(graph.x + 44.0, gy - 0.5, graph.w - 52.0, 1.0),
            vd::BORDER_CONTROL.with_alpha(150),
            0.0,
        );
        p.text(
            label,
            graph.x + 6.0,
            gy + 4.0,
            ty::OVERLINE,
            vd::TEXT_SECONDARY,
            true,
        );
    }
    let samples = frame_time_samples();
    let step = (graph.w - 52.0) / 119.0;
    for i in 0..119 {
        let a = [graph.x + 44.0 + i as f32 * step, to_y(samples[i])];
        let b = [graph.x + 44.0 + (i + 1) as f32 * step, to_y(samples[i + 1])];
        let c = if samples[i].max(samples[i + 1]) > 16.67 {
            vd::STATUS_WARNING
        } else {
            vd::ACCENT_CYAN
        };
        p.segment(a, b, 2.0, c);
    }

    let vy = graph.bottom() + 30.0;
    p.text("VRAM", x, vy, ty::CAPTION, vd::TEXT_SECONDARY, false);
    p.text_right(
        "9.8 / 32 GB",
        panel.right() - 22.0,
        vy,
        ty::CAPTION,
        vd::TEXT_PRIMARY,
        true,
    );
    let bar = Rect::new(x, vy + 10.0, panel.w - 44.0, 8.0);
    p.rect(bar, vd::SURFACE_HOVER, vd::RADIUS_PILL);
    p.rect(
        Rect::new(bar.x, bar.y, bar.w * 9.8 / 32.0, bar.h),
        vd::STATUS_INFO,
        vd::RADIUS_PILL,
    );

    let ty_ = vy + 34.0;
    let mut px = x;
    px += pill_tag(p, px, ty_, "DLSS K", vd::ON_ACCENT, vd::ACCENT_CYAN) + 8.0;
    px += pill_tag(p, px, ty_, "RT ON", vd::ON_ACCENT, vd::STATUS_EXPERIMENTAL) + 8.0;
    let w = pill_tag_with_icon(p, px, ty_, "VRR", vd::ON_ACCENT, vd::STATUS_SUCCESS, 20.0);
    p.check(px + w - 26.0, ty_ + 7.0, 12.0, vd::ON_ACCENT);
}

fn compact_hud(p: &mut Painter) {
    p.set_screen_origin();
    let r = Rect::new(32.0, 32.0, 290.0, 64.0);
    p.rect(r, vd::SURFACE_VOID.with_alpha(HUD_ALPHA), vd::RADIUS_PILL);
    p.border(r, vd::BORDER_STRONG, 1.0, vd::RADIUS_PILL, None);
    p.rect(
        Rect::new(r.x + 22.0, r.y + 27.0, 10.0, 10.0),
        vd::STATUS_SUCCESS,
        vd::RADIUS_PILL,
    );
    p.text(
        COMPACT_RATE,
        r.x + 44.0,
        r.y + 29.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        true,
    );
    p.text(
        "Skodar 2× · 1% low 61.4",
        r.x + 44.0,
        r.y + 50.0,
        ty::CAPTION,
        vd::TEXT_SECONDARY,
        true,
    );
}

pub fn sheet_width(full_w: f32) -> f32 {
    (full_w * SHEET_FRACTION)
        .clamp(SHEET_MIN_W, SHEET_MAX_W)
        .min(full_w)
}

fn quicksheet(p: &mut Painter, state: &SceneState) {
    p.set_screen_origin();
    let (fw, fh) = (p.full_w(), p.full_h());
    let sw = sheet_width(fw);
    let sheet = Rect::new(fw - sw, 0.0, sw, fh);
    p.glass(
        sheet,
        vd::GLASS_TINT_SHEET,
        [vd::RADIUS_L * 1.4, 0.0, 0.0, vd::RADIUS_L * 1.4],
        0.08,
    );
    let x = sheet.x + 40.0;
    let right = sheet.right() - 40.0;
    let inner = right - x;
    p.text(
        "Quick Settings",
        x,
        76.0,
        ty::TITLE_L,
        vd::TEXT_PRIMARY,
        false,
    );
    p.text(
        PRODUCT_NAME,
        x,
        104.0,
        ty::CAPTION,
        vd::TEXT_TERTIARY,
        false,
    );

    let tabs = ["Visual", "Display", "Perf"];
    let tab_w = inner / 3.0;
    let seg = Rect::new(x, 128.0, inner, 46.0);
    p.rect(seg, vd::SURFACE_BASE.with_alpha(200), vd::RADIUS_PILL);
    let tx = spring_pos(SPRING_FOCUS, (x + tab_w) as f64, x as f64, state.t);
    p.rect(
        Rect::new(tx + 4.0, 132.0, tab_w - 8.0, 38.0),
        vd::SURFACE_HOVER,
        vd::RADIUS_PILL,
    );
    p.gradient(
        Rect::new(tx + tab_w * 0.5 - 18.0, 165.0, 36.0, 3.0),
        vd::SUNSET_STOPS,
        90.0,
        1.5,
    );
    for (i, t) in tabs.iter().enumerate() {
        let c = if i == 0 {
            vd::TEXT_PRIMARY
        } else {
            vd::TEXT_SECONDARY
        };
        p.text_center(t, x + tab_w * (i as f32 + 0.5), 158.0, ty::LABEL, c);
        p.hit(
            node::TAB_BASE + i as u32,
            Part::Tab,
            Rect::new(x + tab_w * i as f32, 128.0, tab_w, 46.0),
        );
    }

    let sliders = [
        ("HDR Brightness", "400 nits", 0.4, 0.4),
        ("Sharpening", "0.35", 0.35, 0.25),
        ("Exposure", "+0.2 EV", 0.55, 0.5),
    ];
    let row_step = 88.0;
    for (i, (label, value, v, d)) in sliders.iter().enumerate() {
        let y = 226.0 + i as f32 * row_step;
        let row = Rect::new(x - 16.0, y - 30.0, inner + 32.0, 80.0);
        let focused = i == 0;
        if focused {
            p.rect(row, vd::FOCUS_FILL, vd::RADIUS_M);
            p.border(
                row,
                vd::FOCUS_RING,
                2.0,
                vd::RADIUS_M,
                Some((vd::FOCUS_GLOW, 12.0)),
            );
        }
        let value_color = if focused {
            vd::TEXT_PRIMARY
        } else {
            vd::TEXT_SECONDARY
        };
        let vw = p.measure(value, ty::LABEL, true);
        p.hit_row(
            node::QUICK_ROW_BASE + i as u32,
            Rect::new(row.x, row.y, row.w, 40.0),
            right - vw - 8.0,
        );
        p.text(label, x, y, ty::LABEL, vd::TEXT_PRIMARY, false);
        p.text_right(value, right, y, ty::LABEL, value_color, true);
        slider(
            p,
            x,
            y + 28.0,
            inner,
            *v,
            *d,
            focused,
            node::SLIDER_BASE + i as u32 + 1,
        );
    }

    let fg_y = 226.0 + 3.0 * row_step + 12.0;
    p.rect(
        Rect::new(x, fg_y - 24.0, inner, 1.0),
        vd::BORDER_HAIRLINE,
        0.0,
    );
    p.text(
        "Frame Generation",
        x,
        fg_y + 16.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        false,
    );
    let label = "Skodar FG 2×";
    let pw = p.measure(label, ty::LABEL, false) + 30.0;
    p.hit_row(
        node::QUICK_FG,
        Rect::new(x, fg_y - 12.0, inner, 70.0),
        right - pw,
    );
    let pill = Rect::new(right - pw, fg_y - 8.0, pw, 36.0);
    p.gradient(
        pill,
        vd::SUNSET_STOPS,
        vd::SUNSET_ANGLE_DEG,
        vd::RADIUS_PILL,
    );
    p.text(
        label,
        pill.x + 15.0,
        fg_y + 16.0,
        ty::LABEL,
        vd::ON_ACCENT,
        false,
    );
    p.text(
        FG_ROW_TEXT,
        x,
        fg_y + 46.0,
        ty::CAPTION,
        vd::TEXT_SECONDARY,
        true,
    );

    let bar = Rect::new(sheet.x + 24.0, fh - 24.0 - 92.0, sheet.w - 48.0, 92.0);
    let cmp_y = bar.y - 36.0;
    p.rect(
        Rect::new(x, cmp_y - 28.0, inner, 1.0),
        vd::BORDER_HAIRLINE,
        0.0,
    );
    let kw = p.keycap("X", x, cmp_y, vd::TEXT_PRIMARY);
    p.text(
        "Hold",
        x + kw + 10.0,
        cmp_y + 6.0,
        ty::CAPTION,
        vd::TEXT_SECONDARY,
        false,
    );
    let hw = p.measure("Hold", ty::CAPTION, false);
    let cw = p.text(
        "Compare with original",
        x + kw + 16.0 + hw,
        cmp_y + 6.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        false,
    );
    p.hit(
        node::COMPARE,
        Part::Button,
        Rect::new(x, cmp_y - 18.0, kw + 16.0 + hw + cw, 36.0),
    );

    p.rect(bar, vd::STATUS_WARNING.with_alpha(30), vd::RADIUS_M);
    p.border(
        bar,
        vd::STATUS_WARNING.with_alpha(150),
        1.0,
        vd::RADIUS_M,
        None,
    );
    p.restart_icon(bar.x + 36.0, bar.y + 46.0, 11.0, vd::STATUS_WARNING);
    p.text(
        "Restart pending",
        bar.x + 64.0,
        bar.y + 40.0,
        ty::LABEL,
        vd::TEXT_PRIMARY,
        false,
    );
    p.text(
        RESTART_REASON,
        bar.x + 64.0,
        bar.y + 66.0,
        ty::CAPTION,
        vd::TEXT_PRIMARY,
        false,
    );
    let bw = p.measure("Restart", ty::LABEL, false) + 36.0;
    let btn = Rect::new(bar.right() - 20.0 - bw, bar.y + 26.0, bw, 40.0);
    p.rect(btn, vd::STATUS_WARNING, vd::RADIUS_PILL);
    p.text(
        "Restart",
        btn.x + 18.0,
        btn.y + 27.0,
        ty::LABEL,
        vd::ON_ACCENT,
        false,
    );
    p.hit(node::RESTART, Part::Button, btn);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{SLOT_ALL, Stamp};

    const RESOLUTIONS: [(u32, u32); 5] = [
        (1280, 720),
        (1280, 1080),
        (1920, 1080),
        (3440, 1440),
        (3840, 2160),
    ];

    fn built(scene: Scene, w: u32, h: u32) -> FramePacket {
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
        packet
    }

    fn centre(r: Rect) -> (f32, f32) {
        (r.x + r.w * 0.5, r.y + r.h * 0.5)
    }

    #[test]
    fn every_view_string_has_glyphs_in_both_weights() {
        let t = TextSystem::new();
        let mut all = vec![
            PRODUCT_NAME,
            RECOMMENDED_LABEL,
            FG_ROW_TEXT,
            CONFLICT_TEXT,
            HUD_LINE_FPS,
            HUD_LINE_LOW,
            HUD_LINE_TIMES,
            HINT_PILL,
            COMPACT_RATE,
            RESTART_REASON,
            WHY_TEXT,
        ];
        all.extend(PRESETS.iter().flat_map(|(a, b)| [*a, *b]));
        all.extend([
            "DLSS K · Quality",
            "3840 × 2160 · 144 Hz VRR",
            "Skodar FG 2×",
            "+310 MB VRAM",
            "9.8 / 32 GB",
        ]);
        for s in all {
            assert!(
                t.missing_glyphs(s).is_empty(),
                "{s:?} misses {:?}",
                t.missing_glyphs(s)
            );
        }
    }

    #[test]
    fn exactly_five_presets_with_ps5_pro_recommended() {
        let names: Vec<&str> = PRESETS.iter().map(|p| p.0).collect();
        assert_eq!(
            names,
            [
                "Low-End PC",
                "Series S (XSS)",
                "Series X (XSX)",
                "PS5 Pro",
                "Cinematic"
            ]
        );
        assert_eq!(PRESETS[RECOMMENDED_PRESET].0, "PS5 Pro");
    }

    #[test]
    fn fixtures_mark_estimates_and_name_a_start_only_setting() {
        assert!(COMPACT_RATE.starts_with('~'));
        assert!(FG_ROW_TEXT.contains("~138"));
        assert!(HUD_LINE_FPS.contains("~138"));
        assert!(RESTART_REASON.starts_with(RESTART_SETTING));
        assert!(!RESTART_REASON.contains("HDR"));
    }

    #[test]
    fn scenes_fit_their_budgets_and_scale_with_resolution() {
        for scene in Scene::ALL {
            let a = built(scene, 1920, 1080);
            let b = built(scene, 3840, 2160);
            assert_eq!(a.quads().len(), b.quads().len(), "{scene:?}");
            assert!(a.quads().len() < 2048, "{scene:?} {}", a.quads().len());
            assert!(a.glass().len() <= crate::primitives::MAX_GLASS);
            assert!(a.slot_mask() != 0);
        }
    }

    #[test]
    fn every_layout_stays_on_screen_with_non_negative_geometry() {
        for scene in Scene::ALL {
            for (w, h) in RESOLUTIONS {
                let p = built(scene, w, h);
                for q in p.quads() {
                    if q.kind() != Kind::SparklineSeg {
                        assert!(
                            q.rect[2] >= q.rect[0] && q.rect[3] >= q.rect[1],
                            "{scene:?} {w}x{h} {:?}",
                            q.rect
                        );
                    }
                }
                for hit in p.hits().iter() {
                    let r = hit.rect;
                    assert!(r.w >= 0.0 && r.h >= 0.0, "{scene:?} {w}x{h} {hit:?}");
                    assert!(
                        r.x >= -1.0
                            && r.y >= -1.0
                            && r.right() <= w as f32 + 1.0
                            && r.bottom() <= h as f32 + 1.0,
                        "{scene:?} {w}x{h} {hit:?}"
                    );
                }
                for g in p.glass() {
                    assert!(g.rect[2] > g.rect[0] && g.rect[3] > g.rect[1]);
                }
            }
        }
    }

    #[test]
    fn launcher_uses_a_centred_safe_area_on_ultrawide() {
        let p = built(Scene::LauncherGraphics, 3440, 1440);
        let s: f32 = 1440.0 / 1080.0;
        let ox = (3440.0 / s - 1920.0) * 0.5;
        let play = p.hits().iter().find(|h| h.node == node::NAV_BASE).unwrap();
        assert!(
            (play.rect.x - ((440.0 + ox) * s).round()).abs() <= 1.0,
            "{:?}",
            play.rect
        );
        let detail = graphics_detail_rect();
        assert!(detail.w > 0.0);
        let p720 = built(Scene::LauncherGraphics, 1280, 1080);
        let glass_right = p720.glass().iter().map(|g| g.rect[2]).max().unwrap();
        assert!(glass_right <= 1280);
        assert_eq!(p720.glass().len(), 3);
    }

    #[test]
    fn quicksheet_glass_is_clamped_and_anchored_right() {
        let p = built(Scene::IngameQuicksheetHud, 3840, 2160);
        assert_eq!(p.glass().len(), 1);
        assert_eq!(p.glass()[0].rect, [2496, 0, 3840, 2160]);
        let uw = built(Scene::IngameQuicksheetHud, 3440, 1440);
        let s: f32 = 1440.0 / 1080.0;
        assert_eq!(uw.glass()[0].rect[2], 3440);
        assert_eq!(
            uw.glass()[0].rect[0],
            (3440.0 - (SHEET_MAX_W * s)).round() as i32
        );
        assert_eq!(sheet_width(1000.0), SHEET_MIN_W);
        let compact = built(Scene::IngameCompactHud, 3840, 2160);
        assert!(compact.glass().is_empty());
    }

    #[test]
    fn boot_hint_is_hidden_while_the_quick_sheet_is_open() {
        let mut text = TextSystem::new();
        let qs = built(Scene::IngameQuicksheetHud, 1920, 1080);
        assert_eq!(qs.slot_mask(), SLOT_CORNER | SLOT_MIDDLE);
        let compact = built(Scene::IngameCompactHud, 1920, 1080);
        assert_eq!(compact.slot_mask(), SLOT_CORNER | SLOT_TOP);
        let hint_w = text.measure(HINT_PILL, Weight::Regular, 15.0, false);
        assert!(hint_w > 0.0);
    }

    fn hit_at(p: &FramePacket, x: f32, y: f32) -> Option<crate::hits::Hit> {
        p.hits().test(x, y, p.stamp(), SLOT_ALL)
    }

    #[test]
    fn hit_map_is_recorded_in_the_draw_pass_and_bound_to_its_stamp() {
        let p = built(Scene::LauncherGraphics, 1920, 1080);
        let fix = p
            .hits()
            .iter()
            .find(|h| h.node == node::FIX)
            .expect("fix link hit");
        let (cx, cy) = centre(fix.rect);
        assert_eq!(hit_at(&p, cx, cy).map(|h| h.node), Some(node::FIX));
        let slider = p
            .hits()
            .iter()
            .find(|h| h.part == Part::SliderTrack)
            .unwrap();
        assert_eq!(
            hit_at(&p, slider.rect.x + 1.0, slider.rect.y + 1.0).map(|h| h.part),
            Some(Part::SliderTrack)
        );
        let next = Stamp {
            revision: p.stamp().revision + 1,
            ..p.stamp()
        };
        assert!(p.hits().test(cx, cy, next, SLOT_ALL).is_none());
        let other_epoch = Stamp {
            epoch: p.stamp().epoch + 1,
            ..p.stamp()
        };
        assert!(p.hits().test(cx, cy, other_epoch, SLOT_ALL).is_none());
    }

    #[test]
    fn every_launcher_toggle_emits_a_toggle_hit() {
        for (w, h) in RESOLUTIONS {
            let p = built(Scene::LauncherGraphics, w, h);
            for row in [1u32, 2, 4] {
                assert!(
                    p.hits()
                        .iter()
                        .any(|h| h.node == node::ROW_BASE + row && h.part == Part::Toggle),
                    "row {row} at {w}x{h}"
                );
                let t = p
                    .hits()
                    .iter()
                    .find(|h| h.node == node::ROW_BASE + row && h.part == Part::Toggle)
                    .unwrap();
                let (cx, cy) = centre(t.rect);
                assert_eq!(hit_at(&p, cx, cy).map(|h| h.part), Some(Part::Toggle));
            }
        }
    }

    #[test]
    fn stepper_rows_split_into_disjoint_value_halves() {
        let p = built(Scene::LauncherGraphics, 1920, 1080);
        for row in [0u32, 5] {
            let id = node::ROW_BASE + row;
            let l = p
                .hits()
                .iter()
                .find(|h| h.node == id && h.part == Part::StepLeft)
                .unwrap()
                .rect;
            let r = p
                .hits()
                .iter()
                .find(|h| h.node == id && h.part == Part::StepRight)
                .unwrap()
                .rect;
            assert_eq!(l.right(), r.x);
            assert_eq!(
                hit_at(&p, l.right() - 0.5, l.y + 1.0).map(|h| h.part),
                Some(Part::StepLeft)
            );
            assert_eq!(
                hit_at(&p, r.x, r.y + 1.0).map(|h| h.part),
                Some(Part::StepRight)
            );
            assert!(
                !p.hits()
                    .iter()
                    .any(|h| h.node == id && h.part == Part::Value)
            );
        }
    }

    #[test]
    fn quick_sheet_rows_hit_on_label_value_knob_and_padded_track() {
        for (w, h) in RESOLUTIONS {
            let p = built(Scene::IngameQuicksheetHud, w, h);
            for i in 0..3u32 {
                let label = p
                    .hits()
                    .iter()
                    .find(|h| h.node == node::QUICK_ROW_BASE + i && h.part == Part::Label)
                    .unwrap();
                let (cx, cy) = centre(label.rect);
                assert_eq!(
                    hit_at(&p, cx, cy).map(|h| (h.node, h.part)),
                    Some((node::QUICK_ROW_BASE + i, Part::Label)),
                    "{w}x{h}"
                );
                let value = p
                    .hits()
                    .iter()
                    .find(|h| h.node == node::QUICK_ROW_BASE + i && h.part == Part::Value)
                    .unwrap();
                let (vx, vy) = centre(value.rect);
                assert_eq!(hit_at(&p, vx, vy).map(|h| h.part), Some(Part::Value));
                let knob = p
                    .hits()
                    .iter()
                    .find(|h| h.node == node::SLIDER_BASE + 1 + i && h.part == Part::SliderKnob)
                    .unwrap();
                let (kx, ky) = centre(knob.rect);
                assert_eq!(
                    hit_at(&p, kx, knob.rect.y + 0.5).map(|h| h.node),
                    Some(node::SLIDER_BASE + 1 + i)
                );
                assert_eq!(hit_at(&p, kx, ky).map(|h| h.part), Some(Part::SliderKnob));
                let track = p
                    .hits()
                    .iter()
                    .find(|h| h.node == node::SLIDER_BASE + 1 + i && h.part == Part::SliderTrack)
                    .unwrap();
                assert_eq!(
                    hit_at(&p, track.rect.x + 0.5, track.rect.y + 0.5).map(|h| h.part),
                    Some(Part::SliderTrack)
                );
            }
        }
    }

    #[test]
    fn hidden_slot_hits_never_answer() {
        let p = built(Scene::IngameQuicksheetHud, 1920, 1080);
        let restart = p.hits().iter().find(|h| h.node == node::RESTART).unwrap();
        let (cx, cy) = centre(restart.rect);
        assert!(p.hits().test(cx, cy, p.stamp(), SLOT_MIDDLE).is_some());
        assert!(p.hits().test(cx, cy, p.stamp(), SLOT_CORNER).is_none());
    }

    #[test]
    fn clip_stack_is_bounded_and_never_panics() {
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        packet.reset(OutputSpec::new(640, 360, 1), 1);
        let mut p = Painter::new(&mut packet, &mut text);
        p.begin_slot(SLOT_MIDDLE);
        for _ in 0..MAX_CLIP_DEPTH {
            p.push_clip(Rect::new(0.0, 0.0, 100.0, 100.0));
        }
        assert_eq!(p.error(), None);
        p.push_clip(Rect::new(0.0, 0.0, 100.0, 100.0));
        assert_eq!(p.error(), Some(PacketError::ClipDepth));
        let mut packet = FramePacket::with_capacity();
        packet.reset(OutputSpec::new(640, 360, 1), 1);
        let mut p = Painter::new(&mut packet, &mut text);
        p.pop_clip();
        assert_eq!(p.error(), Some(PacketError::ClipUnderflow));
    }

    #[test]
    fn glass_on_an_unvalidated_huge_output_never_panics() {
        let mut text = TextSystem::new();
        for (w, h) in [(u32::MAX, u32::MAX), (1 << 31, 360), (640, 1 << 31)] {
            let mut packet = FramePacket::with_capacity();
            packet.reset(OutputSpec::new(w, h, 1), 1);
            let mut p = Painter::new(&mut packet, &mut text);
            p.begin_slot(SLOT_MIDDLE);
            p.glass(
                Rect::new(-40.0, -40.0, 400.0, 200.0),
                vd::GLASS_TINT_FULL,
                [8.0; 4],
                1.0,
            );
            assert!(
                matches!(p.error(), None | Some(PacketError::GlassOutside { .. })),
                "{w}x{h}"
            );
            assert!(
                packet
                    .glass()
                    .iter()
                    .all(|g| g.rect[0] >= 0 && g.rect[1] >= 0)
            );
        }
    }

    #[test]
    fn clip_table_exhaustion_through_the_painter_is_an_error() {
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        packet.reset(OutputSpec::new(640, 360, 1), 1);
        let mut p = Painter::new(&mut packet, &mut text);
        p.begin_slot(SLOT_MIDDLE);
        for _ in 0..crate::primitives::MAX_CLIPS {
            p.push_clip(Rect::new(0.0, 0.0, 10.0, 10.0));
            p.pop_clip();
        }
        assert_eq!(p.error(), Some(PacketError::ClipsFull));
    }

    #[test]
    fn quad_exhaustion_through_the_painter_is_an_error_not_a_panic() {
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        packet.reset(OutputSpec::new(640, 360, 1), 1);
        let mut p = Painter::new(&mut packet, &mut text);
        p.begin_slot(SLOT_MIDDLE);
        for _ in 0..crate::primitives::MAX_QUADS + 3 {
            p.rect(Rect::new(0.0, 0.0, 1.0, 1.0), vd::TEXT_PRIMARY, 0.0);
        }
        assert_eq!(p.error(), Some(PacketError::QuadsFull));
        assert_eq!(packet.quads().len(), crate::primitives::MAX_QUADS);
    }

    #[test]
    fn atlas_exhaustion_through_the_painter_draws_replacements() {
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        packet.reset(OutputSpec::new(3840, 2160, 1), 1);
        let mut p = Painter::new(&mut packet, &mut text);
        p.begin_slot(SLOT_MIDDLE);
        let glyphs: String = ('!'..='~').collect();
        let mut size = 30.0;
        for _ in 0..40 {
            p.text(
                &glyphs,
                0.0,
                200.0,
                TypeToken {
                    size,
                    line: size,
                    semibold: true,
                },
                vd::TEXT_PRIMARY,
                false,
            );
            size += 9.0;
        }
        assert_eq!(p.error(), None);
        assert!(text.overflowed());
        let rep = text.atlas().replacement_uv();
        assert!(packet.quads().iter().any(|q| q.uv == rep));
    }

    #[test]
    fn multi_dpi_rebuilds_start_a_new_atlas_generation() {
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        build(
            Scene::LauncherHome,
            &mut packet,
            &mut text,
            OutputSpec::new(1920, 1080, 1),
            1,
            &SceneState::default(),
        )
        .unwrap();
        let g0 = packet.atlas_generation();
        build(
            Scene::LauncherHome,
            &mut packet,
            &mut text,
            OutputSpec::new(2400, 1350, 2),
            2,
            &SceneState::default(),
        )
        .unwrap();
        assert_eq!(packet.atlas_generation(), g0 + 1);
        build(
            Scene::LauncherHome,
            &mut packet,
            &mut text,
            OutputSpec::new(2400, 1350, 2),
            3,
            &SceneState::default(),
        )
        .unwrap();
        assert_eq!(packet.atlas_generation(), g0 + 1);
    }
}
