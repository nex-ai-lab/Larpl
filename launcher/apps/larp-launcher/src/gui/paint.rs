use super::{
    design::*,
    feedback::{ContentView, content_view},
    *,
};
use image::{
    DynamicImage,
    imageops::{self, FilterType},
};
use larp_launcher::preflight::{HealthCheck, HealthSeverity};

pub(super) fn preset_summary(preset: &larp_settings_core::presets::Preset) -> String {
    let value = |id| {
        let def = larp_settings_core::registry::setting(id);
        preset.settings.get(def.section, def.key)
    };
    use larp_settings_core::registry::SettingId::*;
    let token = |id| {
        value(id)
            .and_then(|value| value.as_str())
            .unwrap_or(larp_settings_core::registry::setting(id).default)
    };
    let quality = ROWS[rows::index("upscaler_mode")].label(token(UpscalerMode));
    let rr = token(Upscaler) == "dlss"
        && value(RayReconstruction).and_then(|value| value.as_bool()) == Some(true);
    let rr = if rr { " RR" } else { "" };
    let multiplier = token(FgMultiplier);
    if token(FgBackend) == "off" || multiplier == "off" {
        format!("{quality}{rr} · FG off")
    } else {
        let multiplier = ROWS[rows::index("fg_multiplier")].label(multiplier);
        format!("{quality}{rr} · {multiplier} FG")
    }
}

pub(crate) const LIST_TOP: f32 = 176.;
pub(crate) const LIST_BOTTOM: f32 = 746.;
pub(super) const LIST_X: f32 = 48.;
pub(super) const LIST_W: f32 = 764.;
const ROW_H: f32 = 60.;
const ROW_STRIDE: f32 = 66.;
const HEAD_H: f32 = 44.;
const GUARD_H: f32 = 107.;
const SM86_H: f32 = 106.;
const SM86_HELP: &str =
    "Requires NVIDIA R580+ & Streamline DLLs. Mutually exclusive with MFG Unlocker.";
const OPTION_H: f32 = 34.;
const HEALTH_ROW_H: f32 = 42.;
pub(super) const SIDE_X: f32 = 844.;
pub(super) const SIDE_W: f32 = 388.;
const TAB_LEFT: f32 = 270.;
const TAB_RIGHT: f32 = 1232.;
const TAB_GAP: f32 = 8.;
const UPDATE_ROW: f32 = 48.;
pub(super) const TAG_FILL: f32 = 0.06;

#[derive(Clone, Copy)]
pub(super) enum ButtonStyle {
    Plain,
    Hero,
    Primary,
    Tab { current: bool },
    Selected,
    Danger { armed: bool },
    ShaderMode,
}

pub(super) fn label(p: &mut Painter, s: &str, x: f32, y: f32, token: TypeToken, c: Rgba) {
    p.text(s, x, y, token, c, false);
}
fn fitting_prefix(p: &mut Painter, s: &str, w: f32, token: TypeToken) -> usize {
    let boundaries: Vec<usize> = s.char_indices().map(|(i, _)| i).chain(std::iter::once(s.len())).collect();
    let (mut lo, mut hi) = (0usize, boundaries.len() - 1);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if p.measure(&s[..boundaries[mid]], token, false) <= w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    boundaries[lo]
}
fn ellipsize(p: &mut Painter, s: &str, w: f32, token: TypeToken) -> String {
    let budget = (w - p.measure("…", token, false)).max(0.);
    let end = fitting_prefix(p, s, budget, token);
    format!("{}…", &s[..end])
}
pub(super) fn fit(p: &mut Painter, s: &str, w: f32, token: TypeToken) -> String {
    if p.measure(s, token, false) <= w {
        return s.to_owned();
    }
    ellipsize(p, s, w, token)
}

pub(super) fn wrap_clamped(
    p: &mut Painter,
    s: &str,
    max_w: f32,
    token: TypeToken,
    max_lines: usize,
) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    for word in s.split_whitespace() {
        let candidate = if cur.is_empty() {
            word.to_owned()
        } else {
            format!("{cur} {word}")
        };
        if p.measure(&candidate, token, false) <= max_w {
            cur = candidate;
            continue;
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
        cur = word.to_owned();
        while lines.len() <= max_lines && p.measure(&cur, token, false) > max_w {
            let first = cur.chars().next().map_or(0, char::len_utf8);
            let rest = cur.split_off(fitting_prefix(p, &cur, max_w, token).max(first));
            lines.push(std::mem::replace(&mut cur, rest));
        }
        if lines.len() > max_lines {
            break;
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    if lines.len() > max_lines {
        lines.truncate(max_lines);
        if let Some(last) = lines.last_mut() {
            *last = ellipsize(p, last, max_w, token);
        }
    }
    lines
}
pub(super) fn boxy(p: &mut Painter, r: Rect, c: Rgba) {
    p.rect(r, c, RADIUS_LG);
    p.border(r, LINE, 1., RADIUS_LG, None);
}
pub(super) fn tag(p: &mut Painter, r: Rect, text: &str, color: Rgba) {
    p.rect(r, color.alpha(TAG_FILL), RADIUS_MD);
    p.border(r, color.alpha(0.3), 1., RADIUS_MD, None);
    let text = fit(p, text, r.w - 12., font::CAPTION);
    let baseline = r.y + r.h * 0.5 + 5.;
    p.text_center(&text, r.x + r.w * 0.5, baseline, font::CAPTION, color);
}
fn health_detail(p: &mut Painter, panel: Rect, row_top: f32, check: &HealthCheck) {
    let w = panel.w - 24.;
    let inner_w = w - 32.;
    let title_token = font::LABEL;
    let detail_token = font::CAPTION_REG;
    let title_h = p.wrapped_height(&check.title, inner_w, title_token);
    let detail_h = p.wrapped_height(&check.detail, inner_w, detail_token);
    let h = 28. + title_h + detail_h;
    let r = Rect::new(panel.x + 12., (row_top - h - 4.).max(12.), w, h);
    p.rect(r, RAISED, RADIUS_MD);
    p.border(r, CYAN.alpha(0.6), 1., RADIUS_MD, None);
    let title_base = r.y + 22.;
    p.wrap(&check.title, r.x + 16., title_base, inner_w, title_token, WHITE);
    p.wrap(
        &check.detail,
        r.x + 16.,
        title_base + title_h + 4.,
        inner_w,
        detail_token,
        WHITE,
    );
}
fn load_artwork(
    root: &Path,
    game: Option<&Path>,
    state_art: &Path,
    stem: &str,
) -> Option<DynamicImage> {
    let dirs = core::art::search_dirs(root, game.and_then(|g| g.parent()), Some(state_art));
    core::art::load_custom_image(&dirs, stem)
}
fn shade(img: &mut image::RgbaImage, s: f32, x: f32, y: f32, left: f32, floor: f32) {
    for (u, v, p) in img.enumerate_pixels_mut() {
        let a = ((u as f32 / s - x - left) / 530.).clamp(0., 1.);
        let b = ((v as f32 / s - y - 310.) / 237.).clamp(0., 1.);
        let f = (floor + (1. - floor) * a) * (1. - b * b * (3. - 2. * b));
        for (c, k) in p.0[..3].iter_mut().zip([16., 14., 32.]) {
            *c = (k + (*c as f32 - k) * f) as u8
        }
        p.0[3] = 255;
    }
}
pub(crate) fn tab_rects(p: &mut Painter, x: f32, y: f32) -> [Rect; TABS.len()] {
    let text = TABS.map(|title| p.measure(title, font::LABEL, false).ceil());
    let count = TABS.len() as f32;
    let gaps = TAB_GAP * (count - 1.);
    let room = TAB_RIGHT - TAB_LEFT - gaps - text.iter().sum::<f32>();
    let padding = (room / count).clamp(18., 30.);
    let total = text.iter().sum::<f32>() + padding * count + gaps;
    let mut left = x + TAB_RIGHT - total;
    text.map(|w| {
        let r = Rect::new(left, y + 20., w + padding, BTN_MD);
        left = r.right() + TAB_GAP;
        r
    })
}
pub(super) fn readable_mib(mib: usize) -> String {
    format!("{:.0} GB", mib as f64 / 1024.)
}
impl AppState {
    fn background(&mut self, w: u32, h: u32, s: f32, x: f32, y: f32) {
        let home = self.page == Page::Home;
        let cheap = self.live_resize;
        if (self.backdrop.width, self.backdrop.height) == (w, h) && (self.resampled || cheap) {
            if self.home_bg != home
                && let Some(other) = &mut self.alternate
            {
                std::mem::swap(&mut self.backdrop, other);
                self.home_bg = home;
            }
            return;
        }
        self.resampled = !cheap;
        let filter = if cheap {
            FilterType::Nearest
        } else {
            FilterType::Triangle
        };
        self.alternate = None;
        self.home_bg = home;
        let root = self.root.clone();
        let game = self.game.clone();
        let art_dir = self.art.clone();
        let (logo, hero) = self.sources.get_or_insert_with(|| {
            (
                load_artwork(&root, game.as_deref(), &art_dir, "logo"),
                load_artwork(&root, game.as_deref(), &art_dir, "launcher_hero"),
            )
        });
        let (logo, hero) = (logo.as_ref(), hero.as_ref());
        self.custom_art = hero.is_some();
        self.logo_art = logo.is_some();
        let mut img = if let Some(hero) = hero {
            let mut out = image::RgbaImage::from_pixel(w, h, image::Rgba([16, 14, 32, 255]));
            let height = (w as f32 * 9. / 16.).round() as u32;
            let resized = hero.resize_exact(w, height.max(1), filter);
            imageops::overlay(&mut out, &resized, 0, 0);
            out
        } else {
            let dusk = larp_ui::backdrop::dusk(w, h);
            image::RgbaImage::from_raw(w, h, dusk.rgba).unwrap()
        };
        let mut plain = img.clone();
        shade(&mut img, s, x, y, 70., 0.22);
        if let Some(logo) = logo {
            shade(&mut plain, s, x, y, 440., 0.09);
            let mark = logo.resize_exact((356. * s) as u32, (200. * s) as u32, filter);
            imageops::overlay(
                &mut img,
                &mark,
                ((x + 40.) * s) as i64,
                ((y + 104.) * s) as i64,
            );
            if !home {
                std::mem::swap(&mut img, &mut plain)
            }
            self.alternate = Some(Image {
                width: w,
                height: h,
                rgba: plain.into_raw(),
            });
        }
        self.backdrop = Image {
            width: w,
            height: h,
            rgba: img.into_raw(),
        };
        self.bg_revision += 1;
    }
    pub(super) fn reduced(&self) -> bool {
        self.cfg.ui.reduce_motion || self.os_reduce || self.smoke
    }
    pub(super) fn spring(&mut self, id: u32, start: f32, target: f32, token: SpringToken) -> f32 {
        let now = self.now();
        let reduced = self.reduced();
        let sp = self
            .springs
            .entry(id)
            .or_insert_with(|| Spring::at_rest(start as f64, token, now));
        if reduced {
            *sp = Spring::at_rest(target as f64, token, now)
        }
        if sp.target != target as f64 {
            sp.retarget(target as f64, now)
        }
        self.animate |= !sp.is_settled(now);
        sp.sample(now, None) as f32
    }
    pub(super) fn mark(&mut self, p: &mut Painter, id: u32, r: Rect) {
        if !self.highlighted(id) {
            return;
        }
        if self.mode == InputMode::Pointer {
            p.border(r, WHITE.alpha(0.48), 1.5, button_radius(r.h), None);
            return;
        }
        let a = [r.x, r.y, r.w, r.h];
        let [x, y, w, h] = std::array::from_fn(|i| {
            self.spring(
                920 + i as u32,
                a[i],
                a[i],
                SpringToken {
                    k: 5200.,
                    ..SPRING_FOCUS
                },
            )
        });
        let ring = Rect::new(x, y, w, h).inset(-3., -3.);
        if self.available(id) {
            p.border(ring, CYAN, 2., RADIUS_LG, Some((CYAN.alpha(0.22), 6.)));
        } else {
            p.border(ring, DISABLED_TEXT, 1.5, RADIUS_LG, None);
        }
    }
    pub(super) fn button(&mut self, p: &mut Painter, id: u32, r: Rect, s: &str, active: bool) {
        use ButtonStyle::*;
        let style = match id {
            PLAY
            | NATIVE_SETUP_PLAY
            | native_setup_view::NATIVE_SETUP_BAKE
            | NEXT
            | NATIVE_SETUP_START
            | NATIVE_SETUP_RESUME
            | NATIVE_SETUP_RETRY
            | NATIVE_SETUP_CHOOSE_SOURCE
            | NATIVE_SETUP_CHOOSE_INSTALL
            | NATIVE_SETUP_MOVE_INSTALL => Hero,
            native_setup_view::NATIVE_SETUP_SHADER_MODE => ShaderMode,
            MOD_VISE_ROLLBACK => Danger { armed: false },
            ADVANCED_TOGGLE | MOD_FILTER_BASE..=98 if active => Selected,
            _ if active => Primary,
            _ => Plain,
        };
        self.styled_button(p, id, r, s, style);
    }

    pub(super) fn styled_button(
        &mut self,
        p: &mut Painter,
        id: u32,
        hit: Rect,
        s: &str,
        style: ButtonStyle,
    ) {
        use ButtonStyle::*;
        let available = self.available(id);
        let hot = self.highlighted(id);
        let pressed = available && hot && self.down == Some((id, Part::Button));
        let mut r = hit;
        if pressed && !self.reduced() {
            r.y += 1.;
        }
        let radius = button_radius(r.h);
        let play = matches!(id, PLAY | NATIVE_SETUP_PLAY);
        let (token, icon) = if play {
            (font::TITLE, 27.)
        } else if matches!(style, Hero) {
            (font::BODY, 0.)
        } else {
            (font::LABEL, 0.)
        };
        let surface = if hot { HOVER } else { PANEL };
        let locked = id == ADVANCED_TOGGLE && self.settings_locked_by_setup();
        let (fill, edge, ink) = match style {
            _ if !available || (locked && !hot) => {
                (Some(DISABLED_FILL), Some(DISABLED_LINE), DISABLED_TEXT)
            }
            Hero => {
                p.gradient(r, GRAD, 12., radius);
                (None, None, DARK)
            }
            Primary => (Some(CYAN), None, DARK),
            Tab { current: true } => (Some(SELECTED), None, CYAN),
            Tab { current: false } => (hot.then_some(HOVER), None, SUB),
            Selected => (Some(SELECTED), Some(CYAN.alpha(0.55)), CYAN),
            Danger { armed } if armed || hot => (Some(ALERT), Some(PINK), PINK),
            Danger { .. } => (Some(PANEL), Some(PINK.alpha(0.45)), PINK),
            ShaderMode => (
                Some(if hot { HOVER } else { RAISED }),
                Some(CYAN.alpha(0.4)),
                WHITE,
            ),
            Plain => (Some(surface), Some(LINE), WHITE),
        };
        if let Some(fill) = fill {
            p.rect(r, fill, radius);
        }
        if pressed {
            p.rect(r, DARK.alpha(0.13), radius);
        }
        if let Some(edge) = edge {
            p.border(r, edge, 1., radius, None);
        }
        let text = fit(p, s, r.w - 16. - icon, token);
        let baseline = r.y + r.h * 0.5 + token.size * 0.35;
        if play {
            let left = r.x + (r.w - icon - p.measure(&text, token, false)) * 0.5;
            p.shape(
                Rect::new(left, r.y + r.h * 0.5 - 10., 17., 20.),
                Shape::TriangleRight,
                ink,
            );
            p.text(&text, left + icon, baseline, token, ink, false);
        } else {
            p.text_center(&text, r.x + r.w * 0.5, baseline, token, ink);
        }
        if id != 0 {
            p.hit(id, Part::Button, hit);
            if self.mode != InputMode::Pointer || !matches!(style, Tab { .. } | Danger { .. }) {
                self.mark(p, id, r);
            }
        }
    }
    pub(super) fn toggle(&mut self, p: &mut Painter, id: u32, x: f32, y: f32, on: bool) {
        let t = if on { 24. } else { 0. };
        let dx = self.spring(1000 + id, t, t, SPRING_TOGGLE);
        let track = Rect::new(x, y, 54., BTN_SM);
        let knob = Rect::new(x + 4. + dx, y + 4., 22., 22.);
        if !self.available(id) {
            p.rect(track, DISABLED_FILL, ROUND);
            p.border(track, DISABLED_LINE, 1., ROUND, None);
            p.rect(knob, DISABLED_TEXT, ROUND);
            return;
        }
        let enabled = if self.page == Page::Mods {
            MOD_ON
        } else {
            CYAN
        };
        p.rect(track, if on { enabled } else { LINE }, ROUND);
        p.rect(knob, if on { BASE } else { WHITE }, ROUND)
    }
    fn back(&mut self, p: &mut Painter, x: f32, y: f32, title: &str) {
        self.button(
            p,
            BACK,
            Rect::new(x + 48., y + 101., 110., BTN_MD),
            "‹ Back",
            false,
        );
        label(p, title, x + 180., y + 131., font::TITLE, WHITE);
    }
    fn cards(&mut self, p: &mut Painter, x: f32, y: f32, w: f32, enabled: bool) {
        let selected = self.selected();
        let modified_base = self.modified_base_index();
        let recommended = self.recommended();
        let n = BUILTIN_PRESETS.len() as f32;
        let gap = 10.;
        let card_w = (w - gap * (n - 1.)) / n;
        let stride = card_w + gap;
        for (i, preset) in BUILTIN_PRESETS.iter().enumerate() {
            let name = preset_library::display_name(&preset.name);
            let subtitle = preset_summary(preset);
            let r = Rect::new(x + i as f32 * stride, y, card_w, 110.);
            let on = selected == Some(i);
            let modified = selected.is_none() && modified_base == Some(i);
            let rec = recommended == i;
            p.rect(
                r,
                if !enabled {
                    DISABLED_FILL
                } else if on {
                    SELECTED
                } else if modified {
                    INFO
                } else {
                    PANEL
                },
                RADIUS_LG,
            );
            p.border(
                r,
                if !enabled && !on {
                    DISABLED_LINE
                } else if !enabled {
                    CYAN.alpha(0.35)
                } else if on {
                    CYAN
                } else if modified {
                    CYAN.alpha(0.6)
                } else if rec {
                    AMBER.alpha(0.45)
                } else {
                    LINE
                },
                if on || modified { 2. } else { 1. },
                RADIUS_LG,
                None,
            );
            let shown = |color| if enabled { color } else { DISABLED_TEXT };
            if modified {
                label(p, "MODIFIED", r.x + 15., y + 26., font::CAPTION, shown(CYAN));
            } else if rec {
                label(p, "RECOMMENDED", r.x + 15., y + 26., font::CAPTION, shown(AMBER));
            }
            if on {
                p.rect(Rect::new(r.right() - 28., y + 15., 11., 11.), shown(CYAN), ROUND);
            }
            let title = fit(p, name, r.w - 30., font::BODY);
            label(p, &title, r.x + 15., y + 50., font::BODY, shown(WHITE));
            let subtitle = fit(p, &subtitle, r.w - 26., font::CAPTION_REG);
            label(
                p,
                &subtitle,
                r.x + 15.,
                y + 78.,
                font::CAPTION_REG,
                shown(MUTED),
            );
            if enabled {
                p.hit(PRESET + i as u32, Part::Button, r);
                self.mark(p, PRESET + i as u32, r);
            }
        }
    }
    pub fn paint(&mut self, spec: OutputSpec) -> Result<()> {
        let (w, h) = (spec.width, spec.height);
        let s = (w as f32 / 1280.).min(h as f32 / 800.);
        let (x, y) = ((w as f32 / s - 1280.) / 2., (h as f32 / s - 800.) / 2.);
        self.background(w, h, s, x, y);
        self.seq += 1;
        self.animate = false;
        let mut packet = std::mem::take(&mut self.packet);
        let mut text = self.text.take().unwrap();
        text.set_scale(s);
        packet.reset(spec, self.seq);
        let mut p = Painter::new(&mut packet, &mut text);
        p.s = s;
        p.begin_slot(SLOT_MIDDLE);
        if self.page != Page::Home {
            p.rect(
                Rect::new(0., 0., w as f32 / s, h as f32 / s),
                BASE.with_alpha(if matches!(self.page, Page::Setup(_) | Page::NativeSetup) {
                    155
                } else {
                    251
                }),
                0.,
            );
        }
        let slide = self.spring(900, 19., 0., SPRING_PAGE);
        let notices = if self.smart_offer {
            Vec::new()
        } else {
            self.notices()
        };
        let (frame_x, frame_y) = (x, y);
        let ContentView {
            x,
            y,
            scale,
            list_inset,
        } = content_view(self.page, notices.len(), x, y);
        if !matches!(self.page, Page::Setup(_) | Page::NativeSetup) && !self.smart_offer {
            self.header(&mut p, frame_x, frame_y);
        }
        let list_bottom = if self.toast_visible() {
            feedback::TOAST_TOP - TOAST_GAP
        } else {
            LIST_BOTTOM
        } - list_inset;
        p.s = s * scale;
        if self.smart_offer {
            // Only the two choices should register hits while the offer is open.
            p.rect(
                Rect::new(0., 0., w as f32 / s, h as f32 / s),
                BASE.with_alpha(190),
                0.,
            );
            self.smart_prewarm_dialog(&mut p, x, y);
        } else if let Page::Setup(n) = self.page {
            self.setup(&mut p, x + slide, y, n)
        } else if self.page == Page::NativeSetup {
            self.paint_native_setup(&mut p, x + slide, y)
        } else {
            match self.page {
                Page::Home => self.home(&mut p, x + slide, y),
                Page::Graphics
                | Page::Display
                | Page::Controls
                | Page::Overlay
                | Page::Experimental
                | Page::PreLaunch => self.list(&mut p, x + slide, y, list_bottom),
                Page::Mods => self.paint_mods(&mut p, x + slide, y, list_bottom),
                Page::Tools => self.tools(&mut p, x + slide, y),
                Page::Achievements => self.paint_achievements(&mut p, x + slide, y),
                Page::Shader => self.shader(&mut p, x + slide, y),
                Page::Saves => self.saves(&mut p, x + slide, y),
                Page::Snapshots => self.history(&mut p, x + slide, y),
                Page::Launching => self.launching_view(&mut p, x, y),
                Page::Crash => self.crash_view(&mut p, x + slide, y),
                Page::Setup(_) | Page::NativeSetup => {}
            }
        }
        p.s = s;
        self.paint_notices(&mut p, &notices, frame_x, frame_y);
        self.paint_toast(&mut p, frame_x, frame_y);
        let err = p.error();
        packet.finish();
        packet.require_atlas(text.atlas());
        self.packet = packet;
        self.text = Some(text);
        ensure!(err.is_none(), "Paint failed {err:?}");
        self.packet
            .validate(spec)
            .map_err(|e| anyhow::anyhow!("Packet {e:?}"))?;
        Ok(())
    }
    fn header(&mut self, p: &mut Painter, x: f32, y: f32) {
        p.rect(
            Rect::new(0., y, x * 2. + 1280., HEADER_H),
            BASE.with_alpha(249),
            0.,
        );
        let badge = Rect::new(x + 48., y + 25., 46., 30.);
        p.gradient(badge, GRAD, 45., RADIUS_SM);
        p.text_center("LMB", badge.x + badge.w * 0.5, y + 47., font::CAPTION, DARK);
        label(p, "LAUNCHER", badge.right() + 11., y + 48., font::HEADING, WHITE);
        if matches!(self.page, Page::Launching | Page::Crash) {
            return;
        }
        let current = self.page.tab();
        for (i, (t, r)) in TABS.iter().zip(tab_rects(p, x, y)).enumerate() {
            self.styled_button(
                p,
                NAV + i as u32,
                r,
                t,
                ButtonStyle::Tab {
                    current: current == Some(i),
                },
            );
        }
    }
    pub(super) fn banner_strip(&mut self, p: &mut Painter, r: Rect, b: &Banner) {
        p.rect(
            r,
            if b.alert() {
                ALERT
            } else {
                INFO
            },
            RADIUS_SM,
        );
        p.border(
            r,
            if b.alert() {
                PINK.alpha(0.5)
            } else {
                CYAN.alpha(0.4)
            },
            1.,
            RADIUS_SM,
            None,
        );
        if b.is_release_update() {
            let heading = fit(p, &b.text, r.w - 28., font::LABEL);
            label(p, &heading, r.x + 14., r.y + 24., font::LABEL, WHITE);
            let mut left = r.x + 14.;
            for (id, text) in &b.buttons {
                let bw = (p.measure(text, font::LABEL, false) + 28.).min(260.);
                let primary = *id == UPDATE_APPLY;
                self.button(p, *id, Rect::new(left, r.y + 34., bw, BTN_SM), text, primary);
                left += bw + 8.;
            }
            return;
        }
        let mut right = r.right() - 4.;
        for (id, text) in b.buttons.iter().rev() {
            let bw = (p.measure(text, font::LABEL, false) + 28.).min(330.);
            right -= bw;
            let top = r.y + (r.h - BTN_SM) * 0.5;
            self.button(p, *id, Rect::new(right, top, bw, BTN_SM), text, false);
            right -= 6.;
        }
        let room = right - r.x - 24.;
        if r.h > 38. {
            p.wrap(&b.text, r.x + 14., r.y + 25., room, font::CAPTION, WHITE);
            return;
        }
        let t = fit(p, &b.text, room, font::LABEL);
        label(
            p,
            &t,
            r.x + 14.,
            r.y + r.h * 0.5 + 6.,
            font::LABEL,
            if b.alert() { PINK } else { WHITE },
        );
    }
    pub(crate) fn subtitle(&self) -> String {
        self.preset_label()
    }
    fn smart_prewarm_dialog(&mut self, p: &mut Painter, x: f32, y: f32) {
        let panel = Rect::new(x + 230., y + 196., 820., 408.);
        boxy(p, panel, PANEL);
        let left = panel.x + 40.;
        let width = panel.w - 80.;
        label(p, "RECOMMENDED", left, panel.y + 29., font::CAPTION, AMBER);
        label(p, "Smart shader prewarm", left, panel.y + 61., font::TITLE, WHITE);
        let benefit = p.wrap(
            "Cache the shaders you use for much faster warm-up and a smaller cache than Full.",
            left,
            panel.y + 110.,
            width,
            font::BODY,
            WHITE,
        );
        let tradeoff = p.wrap(
            "Rare variants can still compile during play and cause brief hitches in new areas.",
            left,
            benefit + 32.,
            width,
            font::BODY,
            WHITE,
        );
        label(
            p,
            "You can switch anytime in Tools → Shader cache.",
            left,
            tradeoff + 32.,
            font::BODY,
            SUB,
        );
        let top = panel.bottom() - 96.;
        self.button(
            p,
            USE_SMART,
            Rect::new(left, top, 360., BTN_LG),
            "Use Smart & Play",
            true,
        );
        self.button(
            p,
            KEEP_FULL,
            Rect::new(left + 380., top, 360., BTN_LG),
            "Keep Full & Play",
            false,
        );
    }
    fn home(&mut self, p: &mut Painter, x: f32, y: f32) {
        if !self.logo_art {
            label(p, "Larp More Better", x + 48., y + 210., font::DISPLAY, WHITE);
            label(p, "Launcher", x + 48., y + 274., font::DISPLAY, PINK);
        }
        self.button(
            p,
            PLAY,
            Rect::new(x + 48., y + 326., 316., BTN_LG),
            "PLAY",
            false,
        );
        if self.cfg.achievements.enabled {
            self.paint_home_trophy_pill(p, Rect::new(x + 380., y + 326., 244., BTN_LG));
        }
        if self.native_install() && !self.native_setup.ready_to_play {
            let state = &self.native_setup;
            let text = if state.scanning {
                state.current_item.clone()
            } else {
                state.texture_progress_text()
            };
            let text = fit(p, &text, 560., font::CAPTION);
            label(p, &text, x + 48., y + 398., font::CAPTION, AMBER);
            let space = fit(p, &state.free_space_text(), 560., font::CAPTION_REG);
            label(p, &space, x + 48., y + 421., font::CAPTION_REG, SUB);
        } else if let Some(game) = &self.game {
            let name = game
                .parent()
                .and_then(|d| d.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let t = fit(p, &format!("Game folder · {name}"), 560., font::BODY_REG);
            label(p, &t, x + 48., y + 418., font::BODY_REG, SUB);
        }
        let mods_pill_text = if self.cfg.mods.clean_launch {
            "Clean Session ON · Mods bypassed".to_string()
        } else if self.mod_inv.mods_active(false) {
            let n = self.mod_inv.active_count();
            if self.mod_inv.vise_active() {
                format!("Mods: VISE + {n} active · Clean Session OFF")
            } else {
                format!("Mods: {n} active · Clean Session OFF")
            }
        } else {
            "Mods: none active".to_string()
        };
        let mods_pw = (p.measure(&mods_pill_text, font::LABEL, false) + 32.).clamp(230., 460.);
        self.button(
            p,
            HOME_MODS_PILL,
            Rect::new(x + 48., y + 442., mods_pw, BTN_MD),
            &mods_pill_text,
            self.cfg.mods.clean_launch,
        );
        self.paint_home_banners(p, x, y);
        let health = Rect::new(x + 640., y + 238., 592., 272.);
        let health_hover = self.health_panel(p, health);
        let heading = fit(
            p,
            &format!("Quality preset · {}", self.subtitle()),
            560.,
            font::HEADING,
        );
        label(p, &heading, x + 48., y + 531., font::HEADING, WHITE);
        let enabled = self.writable();
        self.cards(p, x + 48., y + 551., 1184., enabled);
        let mut left = x + 48.;
        let game = if self.game.is_some() {
            "Change Game"
        } else {
            "Choose Game"
        };
        let mut chips = vec![(GAME, game.to_string())];
        if !self.installed {
            chips.push((STEAM, "Add to Steam".into()));
        }
        if self.native_backend.is_some() {
            chips.push((OPEN_NATIVE_SETUP, "Native Setup".into()));
        }
        if let Some(clean) = self.cleanup.label(true) {
            chips.push((CLEAN, clean));
        }
        for (id, text) in chips {
            let bw = (p.measure(&text, font::LABEL, false) + 36.).min(520.);
            let r = Rect::new(left, y + 684., bw, BTN_MD);
            self.confirmable(p, id, r, &text, false);
            left += bw + 12.;
        }
        if let Some((top, check)) = health_hover {
            health_detail(p, health, top, &check);
        }
    }
    fn health_panel(&mut self, p: &mut Painter, r: Rect) -> Option<(f32, HealthCheck)> {
        boxy(p, r, PANEL);
        label(p, "System health", r.x + 20., r.y + 34., font::HEADING, WHITE);
        let Some(report) = &self.health else {
            let t = if self.smoke {
                "Health checks run when the launcher opens"
            } else {
                "Checking your PC…"
            };
            label(p, t, r.x + 20., r.y + 74., font::LABEL, SUB);
            return None;
        };
        let mut checks: Vec<_> = report.checks.clone();
        checks.sort_by_key(|c| match c.severity {
            HealthSeverity::Critical => 0,
            HealthSeverity::Warning => 1,
            HealthSeverity::Tip => 2,
            HealthSeverity::Ok => 3,
        });
        let total_issues = report.issue_count();
        let mut issues = 0;
        let mut hovered = None;
        let mut top = r.y + 56.;
        for (i, c) in checks.iter().take(5).enumerate() {
            let buttons: &[(u32, &str, f32)] = match (c.id.as_str(), c.severity) {
                (_, HealthSeverity::Ok) => &[],
                ("nvidia.shader_heap", _) => &[(HEAP, "Fix", 132.)],
                ("windows.developer_mode", _) => &[(DEVELOPER, "Open Settings", 132.)],
                ("windows.power_plan", _) => &[(POWER_SETTINGS, "Open Settings", 132.)],
                ("system.pagefile", HealthSeverity::Warning) => &[
                    (PAGEFILE, "Fix (Admin)", 124.),
                    (PAGEFILE_SETTINGS, "Manual", 76.),
                ],
                _ => &[],
            };
            let buttons_w = buttons.iter().map(|(_, _, w)| w + 8.).sum::<f32>();
            let room = (r.w - 58. - buttons_w).max(120.);
            let detail_token = font::CAPTION_REG;
            let critical_or_warn = matches!(
                c.severity,
                HealthSeverity::Critical | HealthSeverity::Warning
            );
            // Keep the full diagnostic in the hover panel, including the restart instructions.
            let detail = if c.id == "system.pagefile" && c.severity == HealthSeverity::Warning {
                "Raise the pagefile, then restart Windows."
            } else {
                &c.detail
            };
            let wrap_lines = if critical_or_warn && p.measure(detail, detail_token, false) > room {
                let lines = wrap_clamped(p, detail, room, detail_token, 2);
                (lines.len() > 1).then_some(lines)
            } else {
                None
            };
            let row_h = wrap_lines
                .as_ref()
                .map(|lines| HEALTH_ROW_H + (lines.len() as f32 - 1.) * detail_token.line)
                .filter(|h| top + h <= r.bottom() - 4.)
                .unwrap_or(HEALTH_ROW_H);
            if top + row_h > r.bottom() + 2. {
                break;
            }
            issues += usize::from(critical_or_warn);
            let dot = match c.severity {
                HealthSeverity::Critical => PINK,
                HealthSeverity::Warning => AMBER,
                HealthSeverity::Tip => SUB,
                HealthSeverity::Ok => GREEN,
            };
            p.rect(Rect::new(r.x + 20., top + 9., 10., 10.), dot, ROUND);
            let t = fit(p, &c.title, room, font::LABEL);
            label(p, &t, r.x + 40., top + 19., font::LABEL, WHITE);
            if row_h > HEALTH_ROW_H && let Some(ref lines) = wrap_lines {
                for (ln, text) in lines.iter().enumerate() {
                    p.text(
                        text,
                        r.x + 40.,
                        top + 37. + ln as f32 * detail_token.line,
                        detail_token,
                        MUTED,
                        false,
                    );
                }
            } else {
                let d = fit(p, detail, room, detail_token);
                p.text(&d, r.x + 40., top + 37., detail_token, MUTED, false);
            }
            let row = HEALTH_ROW + i as u32;
            p.hit(row, Part::Label, Rect::new(r.x + 12., top, room + 36., row_h));
            if self.highlighted(row) || buttons.iter().any(|&(id, _, _)| self.highlighted(id)) {
                hovered = Some((top, c.clone()));
            }
            let mut right = r.right() - 18.;
            for &(id, text, w) in buttons.iter().rev() {
                self.button(
                    p,
                    id,
                    Rect::new(right - w, top + (row_h - BTN_SM) * 0.5, w, BTN_SM),
                    text,
                    false,
                );
                right -= w + 8.;
            }
            top += row_h;
        }
        let (pill, color) = match issues {
            0 => ("All good".to_string(), CYAN),
            1 => ("1 issue".to_string(), AMBER),
            n => (format!("{n} issues"), AMBER),
        };
        let pw = p.measure(&pill, font::CAPTION, false) + 24.;
        let pr = Rect::new(r.right() - pw - 18., r.y + 14., pw, 28.);
        tag(p, pr, &pill, color);
        if issues < total_issues {
            let more = format!("+{} more", total_issues - issues);
            p.text_right(&more, pr.x - 12., r.y + 34., font::CAPTION_REG, SUB, false);
        }
        hovered
    }
    fn consent(&mut self, p: &mut Painter, r: Rect) {
        let on = self.close_steam;
        self.toggle_row(p, CONSENT, r, "Close Steam for me", on, false);
    }
    pub(super) fn toggle_row(
        &mut self,
        p: &mut Painter,
        id: u32,
        r: Rect,
        text: &str,
        on: bool,
        warn: bool,
    ) {
        let (fill, line, ink) = match (self.available(id), warn) {
            (false, _) => (DISABLED_FILL, DISABLED_LINE, DISABLED_TEXT),
            (true, true) => (ALERT, LINE, AMBER),
            (true, false) if self.highlighted(id) => (HOVER, LINE, WHITE),
            (true, false) => (RAISED, LINE, WHITE),
        };
        p.rect(r, fill, RADIUS_MD);
        p.border(r, line, 1., RADIUS_MD, None);
        let baseline = r.y + r.h * 0.5 + 6.;
        label(p, text, r.x + 16., baseline, font::LABEL, ink);
        self.toggle(p, id, r.right() - 70., r.y + (r.h - 30.) * 0.5, on);
        p.hit(id, Part::Toggle, r);
        self.mark(p, id, r);
    }
    fn hardware(&self) -> [(&'static str, String); 3] {
        let hw = &self.hw;
        [
            (
                "GRAPHICS",
                hw.gpu.clone().unwrap_or("System adapter".into()),
            ),
            (
                "VIDEO MEMORY",
                hw.dedicated_mib
                    .map(|n| format!("{:.1} GB", n as f64 / 1024.))
                    .unwrap_or("Unknown".into()),
            ),
            (
                "DISPLAY",
                hw.resolution
                    .clone()
                    .zip(hw.refresh)
                    .map(|(r, h)| format!("{} · {h} Hz", r.replace('x', "×")))
                    .unwrap_or("No active display".into()),
            ),
        ]
    }
    fn setup(&mut self, p: &mut Painter, x: f32, y: f32, n: u8) {
        let left = x + 96.;
        label(p, "LARP MORE BETTER · SETUP", left, y + 113., font::BODY, PINK);
        for i in 0..3 {
            p.rect(
                Rect::new(left + i as f32 * 83., y + 145., 73., 5.),
                if i < n { CYAN } else { LINE },
                ROUND,
            );
        }
        let back = if n == 1 && !self.cfg.meta.setup_done {
            "Quit"
        } else {
            "‹ Back"
        };
        self.button(p, BACK, Rect::new(left, y + 690., 150., BTN_LG), back, false);
        match n {
            1 => {
                label(p, "Choose your game", left, y + 210., font::DISPLAY, WHITE);
                for (i, (k, v)) in self.hardware().iter().enumerate() {
                    let hx = left + i as f32 * 362.;
                    label(p, k, hx, y + 252., font::CAPTION, SUB);
                    let t = fit(p, v, 340., font::LABEL);
                    label(p, &t, hx, y + 276., font::LABEL, WHITE);
                }
                let current = self
                    .game
                    .as_ref()
                    .and_then(|g| g.parent())
                    .map(Path::to_path_buf);
                let titles = self.titles.clone();
                for (i, dir) in titles.iter().take(3).enumerate() {
                    let r = Rect::new(left, y + 300. + i as f32 * 78., 1088., 66.);
                    let on = current.as_deref() == Some(dir.as_path());
                    p.rect(r, if on { SELECTED } else { PANEL }, RADIUS_LG);
                    p.border(
                        r,
                        if on { CYAN } else { LINE },
                        if on { 2. } else { 1. },
                        RADIUS_LG,
                        None,
                    );
                    let name = dir
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    label(p, &name, r.x + 20., r.y + 28., font::HEADING, WHITE);
                    let path = fit(p, &dir.display().to_string(), 1040., font::CAPTION);
                    p.text(&path, r.x + 20., r.y + 52., font::CAPTION, SUB, false);
                    let id = TITLE + i as u32;
                    p.hit(id, Part::Button, r);
                    self.mark(p, id, r);
                }
                let below = y + 300. + titles.len().min(3) as f32 * 78.;
                if titles.is_empty() {
                    label(
                        p,
                        "No game found automatically. Browse to the folder that holds the game.",
                        left,
                        below + 24.,
                        font::LABEL,
                        SUB,
                    );
                }
                let by = if titles.is_empty() {
                    below + 44.
                } else {
                    below
                };
                self.button(
                    p,
                    BROWSE,
                    Rect::new(left, by, 240., BTN_MD),
                    "Browse Folder…",
                    false,
                );
                if let Some(dir) = current.filter(|c| !titles.contains(c)) {
                    let t = fit(p, &format!("Selected · {}", dir.display()), 820., font::LABEL);
                    label(p, &t, left + 260., by + 26., font::LABEL, CYAN);
                }
                if self.native_backend.is_some() {
                    self.button(
                        p,
                        OPEN_NATIVE_SETUP,
                        Rect::new(left + 172., y + 690., 184., BTN_LG),
                        "Native Setup",
                        false,
                    );
                }
                self.button(
                    p,
                    NEXT,
                    Rect::new(left + 904., y + 690., 184., BTN_LG),
                    "Next",
                    false,
                );
            }
            2 => {
                label(p, "Pick a quality preset", left, y + 210., font::DISPLAY, WHITE);
                label(p, &self.recommendation_label(), left, y + 256., font::BODY, AMBER);
                label(
                    p,
                    "You can change this any time on Home.",
                    left,
                    y + 290.,
                    font::LABEL,
                    SUB,
                );
                self.cards(p, left, y + 330., 1088., true);
                self.button(
                    p,
                    NEXT,
                    Rect::new(left + 904., y + 690., 184., BTN_LG),
                    "Next",
                    false,
                );
            }
            _ => {
                label(p, "Ready to play", left, y + 210., font::DISPLAY, WHITE);
                let sub = format!("Quality preset · {}", self.subtitle());
                let sub = fit(p, &sub, 1000., font::BODY);
                label(p, &sub, left, y + 256., font::BODY, SUB);
                if !self.steam.is_empty() && !self.installed {
                    let on = self.first_steam;
                    let r = Rect::new(left, y + 300., 560., 46.);
                    self.toggle_row(p, STEAM, r, "Add to Steam", on, false);
                    if self.first_steam {
                        self.consent(p, Rect::new(left, y + 358., 560., 46.));
                    }
                }
                self.button(
                    p,
                    DONE,
                    Rect::new(left + 628., y + 690., 252., BTN_LG),
                    "Customize Settings",
                    false,
                );
                self.button(
                    p,
                    PLAY,
                    Rect::new(left + 896., y + 690., 192., BTN_LG),
                    "PLAY",
                    false,
                );
            }
        }
    }
    fn item_height(item: Item) -> f32 {
        match item {
            Item::Head(_) => HEAD_H,
            Item::Row(_) | Item::MfgUnlocker => ROW_STRIDE,
            Item::Sm86Fg => SM86_H,
            Item::Guard(_) => GUARD_H,
            Item::Preset(_) | Item::Choice(..) => OPTION_H,
        }
    }
    fn list(&mut self, p: &mut Painter, x: f32, y: f32, bottom: f32) {
        let title = self.page.section().unwrap().title();
        label(p, title, x + LIST_X, y + 140., font::TITLE, WHITE);
        let bar = Rect::new(x + 420., y + 105., 392., BTN_MD);
        let count = ROWS.iter().filter(|row| !row.common()).count();
        let toggle = if self.show_advanced {
            "Hide Advanced"
        } else {
            "Show Advanced"
        };
        self.button(
            p,
            ADVANCED_TOGGLE,
            Rect::new(x + SIDE_X, bar.y, SIDE_W, bar.h),
            &format!("{toggle} ({count})"),
            self.show_advanced,
        );
        let has_query = !self.settings_search.trim().is_empty();
        let locked = self.settings_locked_by_setup() && !self.search_focused;
        p.rect(bar, if locked { DISABLED_FILL } else { BASE }, RADIUS_SM);
        p.border(
            bar,
            if locked {
                DISABLED_LINE
            } else if self.search_focused {
                CYAN
            } else if has_query {
                CYAN.alpha(0.6)
            } else {
                LINE
            },
            if self.search_focused { 1.5 } else { 1. },
            RADIUS_SM,
            None,
        );
        let input_rect = if has_query {
            Rect::new(bar.x, bar.y, bar.w - 40., bar.h)
        } else {
            bar
        };
        let shown = if self.search_focused {
            format!("{}|", self.settings_search)
        } else if has_query {
            self.settings_search.clone()
        } else {
            "Search settings… (/)".into()
        };
        let display_q = fit(p, &shown, input_rect.w - 24., font::LABEL);
        label(
            p,
            &display_q,
            input_rect.x + 12.,
            input_rect.y + 26.,
            font::LABEL,
            if locked {
                DISABLED_TEXT
            } else if has_query || self.search_focused {
                WHITE
            } else {
                SUB
            },
        );
        p.hit(SETTINGS_SEARCH, Part::Value, input_rect);
        self.mark(p, SETTINGS_SEARCH, input_rect);
        if has_query {
            let clr = Rect::new(bar.right() - 35., bar.y + 5., BTN_SM, BTN_SM);
            p.rect(
                clr,
                if self.highlighted(SETTINGS_SEARCH_CLEAR) {
                    LINE
                } else {
                    PANEL
                },
                RADIUS_SM,
            );
            p.text_center("×", clr.x + clr.w * 0.5, clr.y + 20., font::LABEL, WHITE);
            p.hit(SETTINGS_SEARCH_CLEAR, Part::Button, clr);
            self.mark(p, SETTINGS_SEARCH_CLEAR, clr);
        }
        let items = self.items();
        let total: f32 = items.iter().map(|i| Self::item_height(*i)).sum();
        let view = bottom - LIST_TOP;
        self.scroll_max = (total - view).max(0.);
        if std::mem::take(&mut self.reveal) {
            let mut top = 0.;
            for item in &items {
                let hh = Self::item_height(*item);
                let id = match item {
                    Item::Row(i) => ROW + *i as u32,
                    Item::Head(Section::Raw) => RAW_TOGGLE,
                    Item::Preset(i) => TEMPLATE + *i as u32,
                    Item::Choice(_, j) => CHOICE + *j as u32,
                    Item::Guard(i) => GUARD + *i as u32 * 4,
                    Item::MfgUnlocker if matches!(self.focus, MFG_REMOVE | MFG_DOWNLOAD) => {
                        self.focus
                    }
                    Item::MfgUnlocker => MFG_INSTALL,
                    Item::Sm86Fg if (SM86_DOWNLOAD..=SM86_HUD).contains(&self.focus) => self.focus,
                    Item::Sm86Fg => SM86_DOWNLOAD,
                    Item::Head(_) => 0,
                };
                if id == self.focus {
                    if top < self.scroll {
                        self.scroll = top;
                    } else if top + hh > self.scroll + view {
                        self.scroll = top + hh - view;
                    }
                    break;
                }
                top += hh;
            }
        }
        self.scroll = self.scroll.clamp(0., self.scroll_max);
        let target = self.scroll;
        let sc = self.spring(902, target, target, SPRING_GENTLE);
        let clip = Rect::new(x + LIST_X - 8., y + LIST_TOP, LIST_W + 16., view);
        p.push_clip(clip);
        let mut top = y + LIST_TOP - sc;
        if items.is_empty() && !has_query {
            label(
                p,
                "Select Show Advanced to see experimental settings.",
                x + LIST_X + 12.,
                y + LIST_TOP + 34.,
                font::BODY,
                SUB,
            );
        }
        if items.is_empty() && has_query {
            let msg = fit(
                p,
                &format!("No settings match \"{}\"", self.settings_search.trim()),
                LIST_W - 24.,
                font::BODY,
            );
            label(p, &msg, x + LIST_X + 12., y + LIST_TOP + 34., font::BODY, WHITE);
            label(
                p,
                "Press Esc or click × to clear search.",
                x + LIST_X + 12.,
                y + LIST_TOP + 62.,
                font::LABEL,
                SUB,
            );
        }
        for item in items {
            let hh = Self::item_height(item);
            if top + hh >= y + LIST_TOP && top <= y + bottom {
                match item {
                    Item::Head(section) => self.section_head(p, x, top, section),
                    Item::Row(i) => self.row(p, x, top, i),
                    Item::Preset(i) => {
                        let name = preset_library::display_name(&self.presets[i].name).to_owned();
                        self.list_option(
                            p,
                            x,
                            top,
                            TEMPLATE + i as u32,
                            &name,
                            self.selected() == Some(i),
                        );
                    }
                    Item::Choice(i, j) => {
                        let (value, label) = &self.choices(i)[j];
                        self.list_option(
                            p,
                            x,
                            top,
                            CHOICE + j as u32,
                            label,
                            ROWS[i].value(&self.settings) == *value,
                        );
                    }
                    Item::Guard(i) => self.setting_guard(p, x, top, i),
                    Item::MfgUnlocker => self.mfg_controls(p, x + LIST_X, top),
                    Item::Sm86Fg => self.sm86_controls(p, x + LIST_X, top),
                }
            }
            top += hh;
        }
        self.finish_list(p, clip, sc);
        self.side(p, x, y, bottom);
    }

    /// Fade only clipped rows, then draw the thumb outside the list clip.
    pub(super) fn finish_list(&self, p: &mut Painter, clip: Rect, sc: f32) {
        if sc < self.scroll_max - 1. {
            let fade = Rect::new(clip.x, clip.bottom() - SCROLL_FADE_H, clip.w, SCROLL_FADE_H);
            p.gradient(
                fade,
                [BASE.alpha(0.), BASE.alpha(0.35), BASE.alpha(0.85)],
                180.,
                0.,
            );
        }
        p.pop_clip();
        if self.scroll_max > 0. {
            let bar = (clip.h * clip.h / (clip.h + self.scroll_max)).max(SCROLL_THUMB_MIN);
            let at = (clip.h - bar) * (sc / self.scroll_max).clamp(0., 1.);
            let thumb = Rect::new(clip.right() + 2., clip.y + at, SCROLL_WIDTH, bar);
            let hot = self
                .pointer
                .is_some_and(|(x, y)| thumb.contains(x / p.s, y / p.s));
            p.rect(thumb, SUB.alpha(if hot { 0.65 } else { 0.38 }), ROUND);
        }
    }
    fn section_head(&mut self, p: &mut Painter, x: f32, top: f32, section: Section) {
        if section == Section::Raw && self.settings_search.trim().is_empty() {
            self.button(
                p,
                RAW_TOGGLE,
                Rect::new(x + LIST_X, top + 2., LIST_W, BTN_MD),
                section.title(),
                self.raw_tweaks,
            );
        } else if !self.settings_search.trim().is_empty() {
            label(
                p,
                section.title(),
                x + LIST_X + 4.,
                top + 30.,
                font::BODY,
                WHITE,
            );
        }
    }
    fn list_option(
        &mut self,
        p: &mut Painter,
        x: f32,
        top: f32,
        id: u32,
        name: &str,
        selected: bool,
    ) {
        let rect = Rect::new(x + LIST_X + 25., top + 2., LIST_W - 25., BTN_SM);
        let name = fit(p, name, rect.w - 28., font::LABEL);
        self.button(p, id, rect, &name, selected);
    }
    fn setting_guard(&mut self, p: &mut Painter, x: f32, top: f32, i: usize) {
        let guard = self.guardrails[i].clone();
        let r = Rect::new(x + LIST_X, top, LIST_W, GUARD_H - 6.);
        let color = if guard.severity == frontier::GuardrailSeverity::Conflict {
            PINK
        } else {
            AMBER
        };
        p.rect(r, PANEL, RADIUS_SM);
        p.border(r, color.alpha(0.5), 1., RADIUS_SM, None);
        label(p, &guard.title, r.x + 14., r.y + 22., font::LABEL, color);
        p.wrap(&guard.detail, r.x + 14., r.y + 43., r.w - 28., font::CAPTION, SUB);
        if self.writable() {
            for (j, fix) in guard.fixes.iter().enumerate() {
                let rect = Rect::new(r.x + 14. + j as f32 * 310., r.bottom() - BTN_SM - 6., 300., BTN_SM);
                let title = fit(p, &fix.label, rect.w - 18., font::LABEL);
                self.confirmable(p, GUARD + i as u32 * 4 + j as u32, rect, &title, false);
            }
        }
    }
    fn row(&mut self, p: &mut Painter, x: f32, top: f32, i: usize) {
        let row = ROWS[i];
        let id = ROW + i as u32;
        let r = Rect::new(x + LIST_X, top, LIST_W, ROW_H);
        let enabled = self.enabled(i);
        let ink = |color: Rgba| if enabled { color } else { DISABLED_TEXT };
        if enabled {
            let alpha = if self.highlighted(id) { 255 } else { 220 };
            p.rect(r, PANEL.with_alpha(alpha), RADIUS_MD);
        } else {
            p.rect(r, DISABLED_FILL, RADIUS_MD);
            p.border(r, DISABLED_LINE, 1., RADIUS_MD, None);
        }
        let t = fit(p, row.title, 380., font::BODY);
        let badge = self.row_badge(i);
        label(
            p,
            &t,
            r.x + 18.,
            r.y + if badge.is_some() { 25. } else { 36. },
            font::BODY,
            ink(WHITE),
        );
        if let Some(badge) = badge {
            label(p, badge, r.x + 18., r.y + 46., font::CAPTION, ink(AMBER));
        }
        let hit = |p: &mut Painter, part, rect| {
            if enabled {
                p.hit(id, part, rect);
            }
        };
        let field = |p: &mut Painter, rect: Rect, focused: bool| {
            let (fill, line) = match (enabled, focused) {
                (false, _) => (DISABLED_FILL, DISABLED_LINE),
                (true, true) => (BASE, CYAN),
                (true, false) => (BASE, LINE),
            };
            p.rect(rect, fill, RADIUS_SM);
            p.border(rect, line, 1., RADIUS_SM, None);
        };
        if !enabled {
            p.hit(id, Part::Label, r);
        }
        let typing = self
            .typing
            .as_ref()
            .filter(|(t, _)| *t == i)
            .map(|(_, s)| s.clone());
        match row.kind {
            Kind::Toggle => {
                let on = row.value(&self.settings) == "on";
                hit(p, Part::Toggle, r);
                self.toggle(p, id, r.right() - 74., r.y + 15., on);
            }
            Kind::Slider { min, max, .. } => {
                let raw = row.value(&self.settings);
                let v = raw.parse::<i64>().unwrap_or(min);
                let track = Rect::new(r.right() - 362., r.y + 27., 200., 6.);
                let f = ((v - min) as f32 / (max - min).max(1) as f32).clamp(0., 1.);
                let knob_x = track.x + track.w * f;
                let track_hit = Rect::new(track.x, r.y + 12., track.w, 36.);
                let knob_hit = Rect::new(knob_x - 12., r.y + 12., 24., 36.);
                hit(p, Part::Row, r);
                p.rect(
                    track,
                    if enabled { SLIDER_TRACK } else { DISABLED_LINE },
                    ROUND,
                );
                p.rect(
                    Rect::new(track.x, track.y, track.w * f, 6.),
                    ink(CYAN),
                    ROUND,
                );
                if enabled && self.highlighted(id) {
                    p.rect(
                        Rect::new(
                            knob_x - SLIDER_RING * 0.5,
                            track.y + track.h * 0.5 - SLIDER_RING * 0.5,
                            SLIDER_RING,
                            SLIDER_RING,
                        ),
                        CYAN.alpha(0.22),
                        ROUND,
                    );
                }
                p.rect(Rect::new(knob_x - 9., r.y + 21., 18., 18.), ink(WHITE), ROUND);
                hit(p, Part::SliderTrack, track_hit);
                hit(p, Part::SliderKnob, knob_hit);
                let uncapped = row.key == "frame_rate" && v == 0;
                let value = if uncapped {
                    "Auto / Uncapped".into()
                } else {
                    row.label(&raw)
                };
                p.text_right(
                    &value,
                    r.right() - 20.,
                    r.y + 36.,
                    if uncapped {
                        font::LABEL_REG
                    } else {
                        font::LABEL
                    },
                    ink(if uncapped { MUTED } else { WHITE }),
                    !uncapped,
                );
            }
            Kind::Text => {
                let shown = match &typing {
                    Some(s) => format!("{s}|"),
                    None => {
                        let v = row.value(&self.settings);
                        if v.is_empty() { "None".into() } else { v }
                    }
                };
                let rect = Rect::new(r.right() - 340., r.y + 10., 320., BTN_MD);
                field(p, rect, typing.is_some());
                let mut width = rect.w - 24.;
                if matches!(row.key, "stream_budget" | "card_budget") {
                    let hint = if shown.trim_end_matches('|') == "0" {
                        "0 = Auto (MB)"
                    } else {
                        "MB"
                    };
                    width -= p.measure(hint, font::CAPTION_REG, false) + 12.;
                    p.text_right(
                        hint,
                        rect.right() - 12.,
                        rect.y + 25.,
                        font::CAPTION_REG,
                        ink(MUTED),
                        false,
                    );
                }
                let v = fit(p, &shown, width, font::LABEL);
                label(p, &v, rect.x + 12., rect.y + 26., font::LABEL, ink(WHITE));
                hit(p, Part::Row, r);
                hit(p, Part::Value, rect);
            }
            _ if self.dropdown(i) || matches!(row.kind, Kind::Preset) => {
                let rect = Rect::new(r.right() - 300., r.y + 10., 280., BTN_MD);
                let value = self.value_label(i);
                let shown = fit(p, &value, 222., font::LABEL);
                field(p, rect, false);
                label(p, &shown, rect.x + 13., rect.y + 26., font::LABEL, ink(WHITE));
                p.shape(
                    Rect::new(rect.right() - 26., rect.y + 17., 12., 8.),
                    Shape::TriangleDown,
                    ink(SUB),
                );
                hit(p, Part::Value, rect);
            }
            _ => {
                let shown = match &typing {
                    Some(s) => format!("{s}| fps · Enter"),
                    None => self.value_label(i),
                };
                hit(p, Part::Row, r);
                let left = Rect::new(r.right() - 330., r.y + 10., BTN_MD, BTN_MD);
                let right = Rect::new(r.right() - 56., r.y + 10., BTN_MD, BTN_MD);
                p.shape(left.inset(13., 12.), Shape::TriangleLeft, ink(SUB));
                p.shape(right.inset(13., 12.), Shape::TriangleRight, ink(SUB));
                let v = fit(p, &shown, 220., font::LABEL);
                p.text_center(
                    &v,
                    r.right() - 173.,
                    r.y + 36.,
                    font::LABEL,
                    ink(if typing.is_some() { CYAN } else { WHITE }),
                );
                hit(p, Part::StepLeft, left);
                hit(p, Part::StepRight, right);
            }
        }
        self.mark(p, id, r);
    }
    fn side_text_height(&self, p: &mut Painter, row: Option<&rows::Row>) -> f32 {
        let Some(row) = row else {
            return 140.;
        };
        let help = p.wrapped_height(row.help, SIDE_W - 40., font::LABEL_REG);
        let features = frontier::pipeline_features(&self.pipeline)
            .into_iter()
            .filter(|(id, ..)| Self::guard_for_row(row.key).contains(id))
            .count() as f32;
        (74. + help + features * 26.).max(140.)
    }
    fn side(&mut self, p: &mut Painter, x: f32, y: f32, list_bottom: f32) {
        let focus = if self.mode == InputMode::Pointer {
            self.hover.unwrap_or(self.focus)
        } else {
            self.focus
        };
        let row = (ROW..TITLE)
            .contains(&focus)
            .then(|| (focus - ROW) as usize)
            .and_then(|i| ROWS.get(i));
        let locked = self.settings_locked_by_setup();
        let ink = |color| if locked { DISABLED_TEXT } else { color };
        let about = row.map_or("", |row| row.about);
        let about_h = if about.is_empty() {
            0.
        } else {
            p.wrapped_height(about, SIDE_W - 40., font::LABEL_REG) + 10.
        };
        let base_h = if matches!(self.page, Page::Experimental | Page::PreLaunch) {
            self.side_text_height(p, row)
        } else {
            240.
        };
        let update_h =
            166. + if self.update.is_some() {
                UPDATE_ROW
            } else {
                0.
            } + if self.update.is_some() || self.rollback.is_some() {
                UPDATE_ROW
            } else {
                0.
            };
        let reserved = match self.page {
            Page::PreLaunch => update_h + 12.,
            Page::Experimental => 180.,
            _ => 0.,
        };
        let offset = if locked { font::LABEL.line } else { 0. };
        let height = (base_h + about_h + offset).min(list_bottom - LIST_TOP - reserved);
        let r = Rect::new(x + SIDE_X, y + LIST_TOP, SIDE_W, height);
        boxy(
            p,
            r,
            if locked {
                DISABLED_FILL
            } else {
                PANEL.with_alpha(235)
            },
        );
        if locked {
            label(
                p,
                "Locked during setup",
                r.x + 20.,
                r.y + 26.,
                font::CAPTION,
                SUB,
            );
        }
        let text_y = r.y + offset;
        let footer = if self.page == Page::Graphics { 64. } else { 8. };
        p.push_clip(Rect::new(r.x, text_y, r.w, r.h - offset - footer));
        if let Some(row) = row {
            let t = fit(p, row.title, SIDE_W - 40., font::HEADING);
            label(p, &t, r.x + 20., text_y + 36., font::HEADING, ink(WHITE));
            if !about.is_empty() {
                p.wrap(
                    about,
                    r.x + 20.,
                    text_y + 68.,
                    SIDE_W - 40.,
                    font::LABEL_REG,
                    ink(SUB),
                );
            }
            p.wrap(
                row.help,
                r.x + 20.,
                text_y + 68. + about_h,
                SIDE_W - 40.,
                font::LABEL_REG,
                ink(MUTED),
            );
            let help_h = p.wrapped_height(row.help, SIDE_W - 40., font::LABEL_REG);
            let mut top = text_y + 74. + about_h + help_h;
            for (id, name, truth) in frontier::pipeline_features(&self.pipeline) {
                if Self::guard_for_row(row.key).contains(&id) {
                    let effective = row
                        .choices()
                        .into_iter()
                        .find(|(token, _)| *token == truth.effective)
                        .map_or_else(|| truth.effective.clone(), |(_, label)| label);
                    let status = format!("{name} · {effective}");
                    let value = fit(p, &status, SIDE_W - 40., font::LABEL);
                    label(p, &value, r.x + 20., top, font::LABEL, ink(CYAN));
                    top += 26.;
                }
            }
        }
        p.pop_clip();
        if self.page == Page::Graphics {
            self.button(
                p,
                PRESET_IMPORT,
                Rect::new(r.x + 20., r.bottom() - 56., 169., BTN_MD),
                "Import Preset…",
                false,
            );
            self.button(
                p,
                PRESET_EXPORT,
                Rect::new(r.x + 199., r.bottom() - 56., 169., BTN_MD),
                "Export Preset",
                false,
            );
            if let Some(notice) = &self.preset_notice {
                p.wrap(
                    notice,
                    r.x + 20.,
                    r.bottom() + 24.,
                    SIDE_W - 40.,
                    font::LABEL,
                    AMBER,
                );
            }
        }
        if self.page == Page::Experimental {
            let bottom = y + list_bottom;
            self.paint_large_pages_card(p, x + SIDE_X, r.bottom() + 12., SIDE_W, bottom);
        }
        if self.page == Page::PreLaunch {
            self.paint_updates_card(p, Rect::new(x + SIDE_X, r.bottom() + 12., SIDE_W, update_h));
        }
    }
    fn paint_large_pages_card(&mut self, p: &mut Painter, x: f32, y: f32, w: f32, bottom: f32) {
        if self.large_pages == large_pages::LargePageStatus::Available {
            let r = Rect::new(x, y, w, 62.);
            boxy(p, r, PANEL.with_alpha(235));
            label(
                p,
                "2 MB Large Pages: Active",
                r.x + 20.,
                r.y + 37.,
                font::LABEL,
                GREEN,
            );
            return;
        }
        if matches!(
            self.large_pages_note,
            Some(LargePageNotice::EnabledNeedsSignOut)
        ) {
            let r = Rect::new(x, y, w, 114.);
            boxy(p, r, PANEL.with_alpha(235));
            label(p, "2 MB Large Pages", r.x + 20., r.y + 32., font::BODY, WHITE);
            p.wrap(
                "Enabled. Sign out or reboot Windows once to activate.",
                r.x + 20.,
                r.y + 56.,
                r.w - 40.,
                font::LABEL,
                GREEN,
            );
            return;
        }
        if matches!(
            self.large_pages_note,
            Some(LargePageNotice::GrantedRebootAndRunAsAdmin)
        ) {
            let r = Rect::new(x, y, w, 168.);
            boxy(p, r, PANEL.with_alpha(235));
            label(p, "2 MB Large Pages", r.x + 20., r.y + 32., font::BODY, WHITE);
            p.wrap(
                "Granted. Sign out or reboot once, then launch as Administrator (or use a standard Windows user account for automatic 2 MB pages without UAC).",
                r.x + 20.,
                r.y + 56.,
                r.w - 40.,
                font::CAPTION,
                GREEN,
            );
            return;
        }
        let is_filtered = self.large_pages == large_pages::LargePageStatus::FilteredAdminToken;
        if !is_filtered && self.large_pages != large_pages::LargePageStatus::NeedsPrivilege {
            return;
        }
        let status_extra = match &self.large_pages_note {
            Some(LargePageNotice::Canceled) | Some(LargePageNotice::Error(_)) => 30.,
            _ => 0.,
        };
        let note = if is_filtered {
            "Optional CPU boost (~1–2% FPS, steadier 0.1% lows) from 2 MB memory pages. Windows 11 strips “Lock pages in memory” from admin accounts unless the app runs as Administrator: grant once (one UAC prompt), reboot, then launch as Administrator. A standard user account works too."
        } else {
            "Optional CPU boost (~1–2% FPS, steadier 0.1% lows): the game keeps its memory in 2 MB pages instead of 4 KB ones. One Windows admin prompt (UAC) grants “Lock pages in memory”; sign out or reboot once to activate."
        };
        let token = font::CAPTION;
        let room = ((bottom - y - 104. - status_extra) / token.line).max(1.) as usize;
        let note = wrap_clamped(p, note, w - 40., token, room);
        let note_h = (note.len() - 1) as f32 * token.line;
        let r = Rect::new(x, y, w, 120. + note_h + status_extra);
        boxy(p, r, PANEL.with_alpha(235));
        label(
            p,
            if is_filtered {
                "2 MB Large Pages · Filtered Admin"
            } else {
                "2 MB Large Pages"
            },
            r.x + 20.,
            r.y + 32.,
            font::BODY,
            if is_filtered { AMBER } else { WHITE },
        );
        self.button(
            p,
            LARGE_PAGES,
            Rect::new(r.x + 20., r.y + 46., r.w - 40., BTN_MD),
            if is_filtered {
                "Grant 2 MB Large Pages (Admin)"
            } else {
                "Enable 2 MB Large Pages (Admin)"
            },
            false,
        );
        for (line, text) in note.iter().enumerate() {
            let baseline = r.y + 104. + line as f32 * token.line;
            p.text(text, r.x + 20., baseline, token, SUB, false);
        }
        match &self.large_pages_note {
            Some(LargePageNotice::Canceled) => {
                let s = fit(p, "Canceled. No system changes made.", r.w - 40., font::CAPTION);
                label(p, &s, r.x + 20., r.bottom() - 16., font::CAPTION, AMBER);
            }
            Some(LargePageNotice::Error(err)) => {
                let s = fit(p, err, r.w - 40., font::CAPTION);
                label(p, &s, r.x + 20., r.bottom() - 16., font::CAPTION, PINK);
            }
            _ => {}
        }
    }
    fn tile(&mut self, p: &mut Painter, id: u32, r: Rect, title: &str, sub: &str) {
        let available = self.available(id);
        let (fill, line, ink, detail) = if !available {
            (DISABLED_FILL, DISABLED_LINE, DISABLED_TEXT, DISABLED_TEXT)
        } else if self.highlighted(id) {
            (RAISED, LINE, WHITE, SUB)
        } else {
            (PANEL.with_alpha(235), LINE, WHITE, MUTED)
        };
        p.rect(r, fill, RADIUS_LG);
        p.border(r, line, 1., RADIUS_LG, None);
        let t = fit(p, title, r.w - 40., font::BODY);
        label(p, &t, r.x + 20., r.y + 28., font::BODY, ink);
        let s = fit(p, sub, r.w - 40., font::CAPTION_REG);
        label(p, &s, r.x + 20., r.y + 52., font::CAPTION_REG, detail);
        p.hit(id, Part::Button, r);
        self.mark(p, id, r);
    }
    fn heap_line(&self) -> String {
        match &self.heap {
            Some(r) => match r.state {
                nv_heap::State::Offer => format!(
                    "Raise to {} MB · {}",
                    r.target,
                    r.last_read.map_or_else(
                        || "now 512 MB (default)".to_string(),
                        |v| format!("now {v} MB")
                    )
                ),
                nv_heap::State::Adequate | nv_heap::State::Verified => {
                    format!("OK · {} MB", r.last_read.unwrap_or(r.target))
                }
                nv_heap::State::Unknown => {
                    if r.target > 0 {
                        format!("Raise to {} MB", r.target)
                    } else {
                        "Click to configure".into()
                    }
                }
                nv_heap::State::Failed => format!("Failed · Click to retry ({} MB)", r.target),
                state => format!("{state:?} · Retry"),
            },
            None => self.heap_status.clone(),
        }
    }
    fn paint_updates_card(&mut self, p: &mut Painter, r: Rect) {
        boxy(p, r, PANEL.with_alpha(235));
        label(p, "Launcher Updates", r.x + 20., r.y + 34., font::HEADING, WHITE);
        let ver_line = format!(
            "Installed {} · Channel: {}",
            updater::format_display_version(&self.version),
            updater::UpdateChannel::parse(&self.cfg.updates.channel).label()
        );
        let ver_fit = fit(p, &ver_line, r.w - 40., font::LABEL_REG);
        label(p, &ver_fit, r.x + 20., r.y + 62., font::LABEL_REG, MUTED);
        let status_line = self.update_status_line();
        let status_fit = fit(p, &status_line, r.w - 40., font::LABEL);
        let status_col = if self.update.is_some() { CYAN } else { WHITE };
        label(p, &status_fit, r.x + 20., r.y + 90., font::LABEL, status_col);
        let check_label = if self.update_job.is_some() {
            "Checking…"
        } else {
            "Check for Updates"
        };
        let left = r.x + 20.;
        let wide = r.w - 40.;
        let mut top = r.y + 106.;
        self.button(
            p,
            UPDATE_CHECK,
            Rect::new(left, top, wide, BTN_MD),
            check_label,
            false,
        );
        top += UPDATE_ROW;
        if let Some(u) = self.update.clone() {
            let (id, txt) = if u.has_download() {
                (UPDATE_APPLY, "Update & Restart")
            } else {
                (UPDATE_OPEN, "Release Notes")
            };
            self.button(p, id, Rect::new(left, top, wide, BTN_MD), txt, true);
            top += UPDATE_ROW;
        }
        let both = self.update.is_some() && self.rollback.is_some();
        let width = if both { (wide - 8.) * 0.5 } else { wide };
        if self.update.is_some() {
            let skip = Rect::new(left, top, width, BTN_MD);
            self.button(p, UPDATE_SKIP, skip, "Skip This Version", false);
        }
        if let Some(rb) = self.rollback.clone() {
            let rb_label = if rb.from_version.is_empty() {
                "Roll Back Update".to_string()
            } else {
                format!(
                    "Roll Back to {}",
                    updater::format_display_version(&rb.from_version)
                )
            };
            self.confirm_button(
                p,
                UPDATE_ROLLBACK,
                &Destructive::RollBackUpdate,
                Rect::new(left + wide - width, top, width, BTN_MD),
                &rb_label,
            );
        }
    }
    fn mfg_controls(&mut self, p: &mut Painter, x: f32, y: f32) {
        let installed: Vec<_> = mfg_unlocker::installed_mfg_unlockers(&self.root).collect();
        let has_dll = !installed.is_empty();
        if has_dll {
            let paths: Vec<_> = installed
                .iter()
                .map(|name| format!("bin\\mfg\\{name}"))
                .collect();
            let status = fit(p, &format!("Installed: {}", paths.join(", ")), 405., font::LABEL);
            label(p, &status, x + 4., y + 32., font::LABEL, SUB);
            self.confirm_button(
                p,
                MFG_REMOVE,
                &Destructive::RemoveMfgUnlocker,
                Rect::new(x + 634., y + 6., 130., BTN_MD),
                "Remove",
            );
        } else {
            self.button(
                p,
                MFG_DOWNLOAD,
                Rect::new(x, y + 6., 282., BTN_MD),
                mfg_unlocker::DOWNLOAD_LABEL,
                true,
            );
        }
        self.button(
            p,
            MFG_INSTALL,
            Rect::new(x + if has_dll { 420. } else { 294. }, y + 6., 202., BTN_MD),
            "Locate DLL / ZIP…",
            false,
        );
    }

    fn sm86_controls(&mut self, p: &mut Painter, x: f32, y: f32) {
        let installed = sm86_fg::is_installed(&self.root);
        let title = if installed {
            "SM86 frame generation · Installed in bin\\sm86"
        } else {
            "SM86 frame generation"
        };
        label(p, title, x + 4., y + 20., font::LABEL, WHITE);
        let top = y + 32.;
        if installed {
            let value = |key| {
                let row = ROWS[rows::index(key)];
                row.label(&row.value(&self.settings))
            };
            let (state, engine, hud) = (value("sm86_fg"), value("sm86_fg_engine"), value("sm86_fg_hud"));
            let on = state == "On";
            for (index, (id, text)) in [
                (SM86_TOGGLE, format!("SM86: {state}")),
                (SM86_ENGINE, format!("Engine: {engine}")),
                (SM86_HUD, format!("Debug HUD: {hud}")),
            ]
            .into_iter()
            .enumerate()
            {
                let r = Rect::new(x + index as f32 * 168., top, 156., BTN_MD);
                self.button(p, id, r, &text, id == SM86_TOGGLE && on);
            }
            self.confirm_button(
                p,
                SM86_REMOVE,
                &Destructive::RemoveSm86Fg,
                Rect::new(x + 654., top, 110., BTN_MD),
                "Remove",
            );
        } else {
            self.button(
                p,
                SM86_DOWNLOAD,
                Rect::new(x, top, 282., BTN_MD),
                sm86_fg::DOWNLOAD_LABEL,
                true,
            );
        }
        let zip = if installed {
            Rect::new(x + 504., top, 138., BTN_MD)
        } else {
            Rect::new(x + 294., top, 202., BTN_MD)
        };
        self.button(p, SM86_INSTALL, zip, "Install ZIP…", false);
        label(p, SM86_HELP, x + 4., top + BTN_MD + 22., font::LABEL_REG, SUB);
    }

    fn tools(&mut self, p: &mut Painter, x: f32, y: f32) {
        label(p, "Tools", x + 48., y + 140., font::TITLE, WHITE);
        let cache_size = if self.cache_bytes > 0 {
            legacy_cache::readable(self.cache_bytes)
        } else {
            "Empty".into()
        };
        let source = self.cache_dir_source();
        let folder = if self.is_portable_cache() {
            "Portable cache folder"
        } else if matches!(
            source,
            frontier::CacheDirSource::Managed(_) | frontier::CacheDirSource::Cleared(_)
        ) {
            "Default cache folder"
        } else {
            source
                .display_path()
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("Custom cache folder")
        };
        let cache = format!("{cache_size} · {folder}");
        let steam = if self.installed {
            "Already in Steam · Add again"
        } else if self.steam.is_empty() {
            "Sign into Steam once first"
        } else {
            "Shortcut with artwork"
        };
        let config = match self.cfg.overrides.len() {
            0 => "Every setting, plus developer overrides".to_string(),
            1 => "1 developer override active".to_string(),
            n => format!("{n} developer overrides active"),
        };
        let report = if self.include_save {
            "Zip of logs · includes latest save"
        } else {
            "Zip of logs for a bug report"
        };
        let done = &self.achievements.summary;
        let achievements = format!(
            "{} / {} unlocked · {} G",
            done.base_unlocked, done.base_total, done.gamerscore
        );
        let game = [
            (SHADERS, "Shader cache", cache),
            (
                SAVES,
                "Save manager",
                "Import, back up and restore saves".into(),
            ),
            (HISTORY, "Snapshots", "Restore earlier settings".into()),
            (TOOLS_ACHIEVEMENTS, "Achievements", achievements),
            (STEAM, "Add to Steam", steam.into()),
            (
                DESKTOP,
                "Desktop shortcut",
                "Opens this launcher from your desktop".into(),
            ),
        ];
        let diagnostics = [
            (HEAP, "NVIDIA shader heap", self.heap_line()),
            (LMB_FILE, "Open lmb.toml", config),
            (LOGS, "Open logs folder", "Launcher and game logs".into()),
            (REPORT, "Bug report", report.into()),
            (
                BUG_REPORTS,
                "Ctrl+F12 captures",
                "Reports you captured in game".into(),
            ),
        ];
        let mut top = y + 170.;
        for (heading, tiles) in [
            ("Game & Data", game.as_slice()),
            ("Diagnostics", diagnostics.as_slice()),
        ] {
            label(p, heading, x + 48., top, font::LABEL, SUB);
            top += 12.;
            for row in tiles.chunks(3) {
                let stride = 1200. / row.len() as f32;
                for (col, (id, title, sub)) in row.iter().enumerate() {
                    let left = x + 48. + col as f32 * stride;
                    self.tile(
                        p,
                        *id,
                        Rect::new(left, top, stride - 16., TOOL_TILE_H),
                        title,
                        sub,
                    );
                }
                top += TOOL_TILE_H + 8.;
            }
            top += 20.;
        }
        label(p, "Options", x + 48., top, font::LABEL, SUB);
        top += 12.;
        let hosted = !self.native_install();
        let stride = if hosted { 400. } else { 600. };
        let option = |col: f32| Rect::new(x + 48. + col * stride, top, stride - 16., TOOL_ROW_H);
        self.toggle_row(
            p,
            INCLUDE_SAVE,
            option(0.),
            "Include latest save",
            self.include_save,
            false,
        );
        self.consent(p, option(1.));
        if hosted {
            let bypass = self.cfg.launcher.allow_custom_binary;
            let text = if bypass {
                "Custom larp.exe · Bypass on"
            } else {
                "Allow custom larp.exe"
            };
            self.toggle_row(p, ALLOW_CUSTOM_EXE, option(2.), text, bypass, bypass);
        }
        top += TOOL_ROW_H + 8.;
        let account = self.steam.len() > 1;
        if account {
            let name = format!("Steam account {} of {}", self.account + 1, self.steam.len());
            self.button(
                p,
                ACCOUNT,
                Rect::new(x + 48., top, 384., BTN_MD),
                &name,
                false,
            );
        }
        let large = Rect::new(x + if account { 448. } else { 48. }, top, 384., BTN_MD);
        self.large_pages_tool(p, large);
        top += BTN_MD + 8.;
        if self.mfg_controls_visible() {
            self.mfg_controls(p, x + 48., top - 6.);
            top += BTN_MD + 8.;
        }
        if let Some(path) = self.last_report.clone() {
            let t = fit(
                p,
                &format!("Last report · {}", path.display()),
                1000.,
                font::LABEL_REG,
            );
            label(p, &t, x + 48., top + 26., font::LABEL_REG, MUTED);
            self.button(
                p,
                REPORT_REVEAL,
                Rect::new(x + 1072., top, 160., BTN_MD),
                "Show File",
                false,
            );
        }
    }
    fn large_pages_tool(&mut self, p: &mut Painter, r: Rect) {
        use large_pages::LargePageStatus;
        let status = match (&self.large_pages, &self.large_pages_note) {
            (LargePageStatus::Available, _) => Some("2 MB Large Pages: Active"),
            (_, Some(LargePageNotice::EnabledNeedsSignOut)) => {
                Some("2 MB Large Pages · Reboot to activate")
            }
            (_, Some(LargePageNotice::GrantedRebootAndRunAsAdmin)) => {
                Some("2 MB Large Pages · Reboot & run as Admin")
            }
            _ => None,
        };
        if let Some(status) = status {
            boxy(p, r, PANEL.with_alpha(235));
            label(p, status, r.x + 16., r.y + 28., font::LABEL, GREEN);
            return;
        }
        let text = match self.large_pages {
            LargePageStatus::FilteredAdminToken => "Grant 2 MB Large Pages (Admin)",
            LargePageStatus::NeedsPrivilege => "Enable 2 MB Large Pages (Admin)",
            _ => return,
        };
        self.button(p, LARGE_PAGES, r, text, false);
    }
    fn shader(&mut self, p: &mut Painter, x: f32, y: f32) {
        self.back(p, x, y, "Shader cache");
        let dir = self.cache_dir();
        let r = Rect::new(x + 48., y + 170., 1184., 92.);
        boxy(p, r, PANEL.with_alpha(235));
        let portable = self.is_portable_cache();
        let source = self.cache_dir_source();
        let size_str = if self.cache_bytes > 0 {
            legacy_cache::readable(self.cache_bytes)
        } else {
            "Empty (0 B)".into()
        };
        let heading = format!(
            "{} · {size_str}",
            match source {
                frontier::CacheDirSource::Override(_) => "Override folder (lmb.toml)",
                frontier::CacheDirSource::Inherited(_) => "Environment folder (LARP_CACHE_DIR)",
                frontier::CacheDirSource::Metadata(_) if portable => {
                    "Portable folder (beside launcher)"
                }
                frontier::CacheDirSource::Metadata(_) => "Custom folder",
                frontier::CacheDirSource::Cleared(_) | frontier::CacheDirSource::Managed(_) => {
                    if portable {
                        "Portable folder (beside launcher)"
                    } else {
                        "Default folder"
                    }
                }
            }
        );
        label(p, &heading, r.x + 20., r.y + 32., font::LABEL, SUB);
        let t = fit(p, &dir.display().to_string(), r.w - 40., font::BODY_REG);
        label(p, &t, r.x + 20., r.y + 66., font::BODY_REG, MUTED);
        let actions = [
            (CACHE_PICK, "Choose Folder…", false),
            (
                CACHE_PORTABLE,
                if portable {
                    "Portable Folder ✓"
                } else {
                    "Use Portable Folder"
                },
                portable,
            ),
            (CACHE_RESET, "Reset to Default", false),
            (CACHE_OPEN, "Open Folder", false),
        ];
        for (i, (id, text, active)) in actions.iter().enumerate() {
            self.button(
                p,
                *id,
                Rect::new(x + 48. + i as f32 * 300., y + 286., 284., BTN_MD),
                text,
                *active,
            );
        }
        self.confirmable(
            p,
            CACHE_CLEAR,
            Rect::new(x + 1008., y + 358., 224., BTN_MD),
            "Clear Cache",
            false,
        );
        p.wrap(
            "Choose an empty folder to move your cache. Portable keeps it beside the launcher. Clearing it forces shaders to recompile.",
            x + 48.,
            y + 384.,
            920.,
            font::LABEL_REG,
            MUTED,
        );
        if let Some(clean) = self.cleanup.label(false) {
            self.confirm_button(
                p,
                CLEAN,
                &Destructive::DeleteLegacyCache,
                Rect::new(x + 48., y + 620., 560., BTN_MD),
                &clean,
            );
        } else if let Some(old) = self.old_cache() {
            let name = old
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            self.confirm_button(
                p,
                OLD_CACHE,
                &Destructive::DeleteOldCache,
                Rect::new(x + 48., y + 620., 560., BTN_MD),
                &format!("Delete Old Shader Cache · {name}"),
            );
        }
        for (n, key) in SHADER_ROWS.iter().enumerate() {
            let i = rows::index(key);
            let top = y + 440. + n as f32 * 82.;
            self.row(p, x, top, i);
            p.wrap(
                ROWS[i].about,
                x + SIDE_X,
                top + 16.,
                SIDE_W,
                font::LABEL_REG,
                MUTED,
            );
        }
    }
    fn saves(&mut self, p: &mut Painter, x: f32, y: f32) {
        self.back(p, x, y, "Save manager");
        label(
            p,
            "Found save folders",
            x + 48.,
            y + 190.,
            font::BODY,
            WHITE,
        );
        let sources = self.save_sources.clone();
        if sources.is_empty() {
            label(
                p,
                "No other saves found. Use Import From Folder…",
                x + 48.,
                y + 230.,
                font::LABEL,
                SUB,
            );
        }
        for (i, src) in sources.iter().take(4).enumerate() {
            let r = Rect::new(x + 48., y + 204. + i as f32 * 56., 1184., 50.);
            boxy(p, r, PANEL.with_alpha(235));
            let line = format!(
                "{} · {} saves · {}",
                src.label,
                src.slot_count,
                legacy_cache::readable(src.total_bytes)
            );
            let t = fit(p, &line, 980., font::LABEL);
            label(p, &t, r.x + 18., r.y + 32., font::LABEL, WHITE);
            self.button(
                p,
                SAVE_SOURCE + i as u32,
                Rect::new(r.right() - 150., r.y + 5., 140., BTN_MD),
                "Import",
                false,
            );
        }
        let mid = y + 204. + sources.len().clamp(1, 4) as f32 * 56. + 12.;
        self.button(
            p,
            SAVE_BACKUP,
            Rect::new(x + 48., mid, 236., BTN_MD),
            "Back Up Now",
            false,
        );
        self.button(
            p,
            SAVE_PICK,
            Rect::new(x + 296., mid, 260., BTN_MD),
            "Import From Folder…",
            false,
        );
        label(p, "Backups", x + 48., mid + 74., font::BODY, WHITE);
        let backups = self.backups.clone();
        if backups.is_empty() {
            label(p, "No backups yet", x + 48., mid + 108., font::LABEL, SUB);
        }
        for (i, dir) in backups.iter().take(4).enumerate() {
            let r = Rect::new(x + 48., mid + 84. + i as f32 * 54., 1184., 48.);
            boxy(p, r, PANEL.with_alpha(235));
            let name = dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let t = fit(p, &name, 980., font::LABEL);
            label(p, &t, r.x + 18., r.y + 30., font::LABEL, WHITE);
            self.confirm_button(
                p,
                BACKUP + i as u32,
                &Destructive::RestoreSaves(dir.clone()),
                Rect::new(r.right() - 150., r.y + 4., 140., BTN_MD),
                "Restore",
            );
        }
    }
    fn history(&mut self, p: &mut Painter, x: f32, y: f32) {
        self.back(p, x, y, "Snapshots");
        let rows: Vec<_> = self
            .snapshots
            .iter()
            .skip(self.offset)
            .take(PAGE_SIZE)
            .cloned()
            .collect();
        if rows.is_empty() {
            label(p, "No saved settings yet", x + 48., y + 200., font::BODY, SUB);
        }
        for (i, snap) in rows.iter().enumerate() {
            let r = Rect::new(x + 48., y + 168. + i as f32 * 70., 1184., 60.);
            boxy(p, r, PANEL.with_alpha(235));
            let pin = if snap.pinned { "★ " } else { "" };
            label(
                p,
                &format!("{pin}{}", snap.display_time),
                r.x + 18.,
                r.y + 26.,
                font::LABEL,
                CYAN,
            );
            let summary = if snap.summary.is_empty() {
                "Settings saved"
            } else {
                snap.summary.as_str()
            };
            let t = fit(p, summary, 980., font::LABEL);
            label(p, &t, r.x + 18., r.y + 48., font::LABEL, WHITE);
            self.button(
                p,
                RESTORE + i as u32,
                Rect::new(r.right() - 150., r.y + 10., 140., BTN_MD),
                "Restore",
                false,
            );
        }
        if self.offset > 0 {
            self.button(
                p,
                PREV,
                Rect::new(x + 48., y + 668., 160., BTN_MD),
                "Newer",
                false,
            );
        }
        if self.offset + PAGE_SIZE < self.snapshots.len() {
            self.button(
                p,
                MORE,
                Rect::new(x + 1072., y + 668., 160., BTN_MD),
                "Older",
                false,
            );
        }
    }
    fn launching_view(&mut self, p: &mut Painter, x: f32, y: f32) {
        let r = Rect::new(x + 290., y + 210., 700., 340.);
        boxy(p, r, PANEL.with_alpha(240));
        label(p, "Starting the game", r.x + 40., r.y + 64., font::TITLE, WHITE);
        let (phase, fraction, message) = match &self.launch {
            Some(l) => (
                self.carry_status()
                    .filter(|_| l.progress.is_none())
                    .unwrap_or_else(|| l.phase()),
                l.fraction(),
                l.progress
                    .as_ref()
                    .map(|p| p.message.clone())
                    .unwrap_or_default(),
            ),
            None => ("Finishing".into(), Some(1.), String::new()),
        };
        label(p, &phase, r.x + 40., r.y + 118., font::HEADING, CYAN);
        let bar = Rect::new(r.x + 40., r.y + 150., r.w - 80., 12.);
        p.rect(bar, LINE, ROUND);
        match fraction {
            Some(f) => p.rect(Rect::new(bar.x, bar.y, (bar.w * f).max(12.), 12.), CYAN, ROUND),
            None => {
                let t = if self.reduced() {
                    0.35
                } else {
                    self.animate = true;
                    (self.now() * 0.6).fract() as f32
                };
                let w = bar.w * 0.25;
                p.rect(Rect::new(bar.x + (bar.w - w) * t, bar.y, w, 12.), CYAN, ROUND);
            }
        }
        if let Some(f) = fraction {
            p.text_right(
                &format!("{:.0}%", f * 100.),
                bar.right(),
                r.y + 196.,
                font::LABEL,
                SUB,
                true,
            );
        }
        let m = fit(p, &message, r.w - 160., font::LABEL);
        label(p, &m, r.x + 40., r.y + 196., font::LABEL, SUB);
        p.wrap(
            "The launcher minimizes when the game window opens and comes back when you quit.",
            r.x + 40.,
            r.y + 240.,
            r.w - 80.,
            font::CAPTION,
            SUB,
        );
        self.button(
            p,
            CANCEL,
            Rect::new(r.right() - 200., r.bottom() - 70., 160., BTN_MD),
            "Cancel",
            false,
        );
    }
    fn crash_view(&mut self, p: &mut Painter, x: f32, y: f32) {
        let Some(diag) = self.crash.clone() else {
            return;
        };
        label(
            p,
            "The game closed unexpectedly",
            x + 48.,
            y + 134.,
            font::BODY,
            PINK,
        );
        let t = fit(p, &diag.title, 1184., font::TITLE);
        label(p, &t, x + 48., y + 180., font::TITLE, WHITE);
        label(
            p,
            &format!("Exit code {}", diag.code_hex),
            x + 48.,
            y + 214.,
            font::LABEL,
            SUB,
        );
        let bottom = p.wrap(&diag.summary, x + 48., y + 254., 1184., font::LABEL, WHITE);
        let mut top = bottom + 30.;
        if !diag.faulting_pipelines.is_empty() {
            label(p, "Shaders in flight", x + 48., top, font::LABEL, AMBER);
            let mut shown = diag
                .faulting_pipelines
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>()
                .join("  ");
            if diag.faulting_pipelines.len() > 4 {
                shown.push_str(&format!("  +{} more", diag.faulting_pipelines.len() - 4));
            }
            p.text(&shown, x + 48., top + 26., font::LABEL, WHITE, true);
            top += 56.;
        }
        let fixes = self.crash_fixes();
        for (i, fix) in fixes.iter().enumerate() {
            let (col, row) = ((i % 3) as f32, (i / 3) as f32);
            let r = Rect::new(x + 48. + col * 400., top + row * 50., 384., BTN_MD);
            self.confirmable(p, CRASH + i as u32, r, fix.label(), fix.recommended(&diag));
        }
    }
}
