//! `Page::Achievements` renderer, procedural SDF trophy emblem, Home Trophy pill,
//! and filter/navigation helpers matching `paint.rs` and `mods_view.rs` conventions.

use super::{
    design::*,
    paint::{LIST_W, LIST_X, SIDE_W, SIDE_X, boxy, fit, label, tag},
    *,
};
use larp_launcher::achievements::{PLATINUM_ID, TrophyTier};

pub(crate) const ACH_LIST_TOP: f32 = 254.;
pub(crate) const ACH_LIST_BOTTOM: f32 = 728.;
pub(crate) const ACH_ROW_H: f32 = 74.;
pub(crate) const ACH_ROW_STRIDE: f32 = 80.;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AchievementFilter {
    #[default]
    All,
    Unlocked,
    Locked,
}

impl AchievementFilter {
    pub const ALL: [AchievementFilter; 3] = [
        AchievementFilter::All,
        AchievementFilter::Unlocked,
        AchievementFilter::Locked,
    ];

    pub fn matches(self, unlocked: bool) -> bool {
        match self {
            AchievementFilter::All => true,
            AchievementFilter::Unlocked => unlocked,
            AchievementFilter::Locked => !unlocked,
        }
    }
}

pub(crate) fn tier_color(tier: TrophyTier) -> Rgba {
    match tier {
        TrophyTier::Bronze => BRONZE,
        TrophyTier::Silver => SILVER,
        TrophyTier::Gold => GOLD,
        TrophyTier::Mythic => CYAN,
    }
}

pub(crate) fn toasts_label(raw: &str) -> &'static str {
    match raw {
        "on" => "On",
        "off" => "Off",
        _ => "Auto",
    }
}

pub(crate) fn position_label(raw: &str) -> &'static str {
    match raw {
        "bottom_center" => "Bottom Center",
        "top_right" => "Top Right",
        "bottom_right" => "Bottom Right",
        _ => "Top Center",
    }
}

/// Procedural SDF trophy emblem (zero external/copyrighted bitmap artwork).
pub(crate) fn draw_trophy_icon(
    p: &mut Painter,
    x: f32,
    y: f32,
    size: f32,
    tier: TrophyTier,
    unlocked: bool,
    masked: bool,
) {
    let badge = Rect::new(x, y, size, size);
    let accent = if masked { SUB } else { tier_color(tier) };
    let bg_alpha = if unlocked && !masked { 0.22 } else { 0.10 };
    let border_alpha = if unlocked && !masked { 0.85 } else { 0.34 };
    p.rect(badge, accent.alpha(bg_alpha), (size * 0.24).max(6.));
    p.border(
        badge,
        accent.alpha(border_alpha),
        if unlocked && !masked { 1.5 } else { 1. },
        (size * 0.24).max(6.),
        None,
    );

    if masked {
        p.text_center(
            "?",
            x + size * 0.5,
            y + size * 0.5 + 6.,
            font::BODY,
            SUB.alpha(0.75),
        );
        return;
    }

    let fg = if unlocked { accent } else { SUB.alpha(0.55) };
    let s = size / 44.;

    // Left & right cup handles
    p.border(
        Rect::new(x + 8. * s, y + 12. * s, 7. * s, 10. * s),
        fg,
        (1.8 * s).max(1.2),
        3.5 * s,
        None,
    );
    p.border(
        Rect::new(x + 29. * s, y + 12. * s, 7. * s, 10. * s),
        fg,
        (1.8 * s).max(1.2),
        3.5 * s,
        None,
    );

    // Cup bowl (tapered bottom corners)
    p.rect_corners(
        Rect::new(x + 13. * s, y + 10. * s, 18. * s, 15. * s),
        fg,
        [2.5 * s, 2.5 * s, 8. * s, 8. * s],
    );

    // Inner specular highlight on unlocked cups
    if unlocked {
        p.rect(
            Rect::new(x + 16. * s, y + 13. * s, 3.5 * s, 8. * s),
            WHITE.alpha(0.32),
            1.5 * s,
        );
    }

    // Stem + pedestal base
    p.rect(
        Rect::new(x + 20. * s, y + 24. * s, 4. * s, 7. * s),
        fg,
        1. * s,
    );
    p.rect_corners(
        Rect::new(x + 14. * s, y + 30. * s, 16. * s, 4.5 * s),
        fg,
        [2. * s, 2. * s, 1. * s, 1. * s],
    );

    // Mythic crown octagon accent
    if tier == TrophyTier::Mythic {
        p.shape(
            Rect::new(x + 19. * s, y + 4.5 * s, 6. * s, 5. * s),
            Shape::Octagon,
            if unlocked { GOLD } else { SUB.alpha(0.5) },
        );
    }
}

fn intersect_rect(a: Rect, b: Rect) -> Option<Rect> {
    let x1 = a.x.max(b.x);
    let y1 = a.y.max(b.y);
    let x2 = a.right().min(b.right());
    let y2 = a.bottom().min(b.bottom());
    (x2 > x1 && y2 > y1).then_some(Rect::new(x1, y1, x2 - x1, y2 - y1))
}

impl AppState {
    pub(crate) fn filtered_achievement_indices(&self) -> Vec<usize> {
        self.achievements
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| self.ach_filter.matches(item.unlocked()))
            .map(|(i, _)| i)
            .collect()
    }

    /// Clickable achievement progress pill rendered on `Page::Home` beside `PLAY`.
    pub(crate) fn paint_home_trophy_pill(&mut self, p: &mut Painter, r: Rect) {
        let s = &self.achievements.summary;
        let has_progress = s.base_unlocked > 0;
        let tier = if s.platinum_unlocked {
            TrophyTier::Mythic
        } else {
            TrophyTier::Gold
        };
        let hot = self.highlighted(HOME_ACHIEVEMENTS_PILL);
        p.rect(r, PANEL.with_alpha(if hot { 250 } else { 232 }), RADIUS_LG);
        p.border(
            r,
            if s.platinum_unlocked {
                CYAN.alpha(0.45)
            } else if has_progress {
                AMBER.alpha(0.35)
            } else {
                LINE.alpha(0.5)
            },
            if hot { 1.5 } else { 1. },
            RADIUS_LG,
            None,
        );

        draw_trophy_icon(p, r.x + 12., r.y + 9., 34., tier, has_progress, false);

        let top_line = fit(
            p,
            &format!("Achievements {} / {}", s.base_unlocked, s.base_total),
            r.w - 68.,
            font::LABEL,
        );
        label(p, &top_line, r.x + 56., r.y + 21., font::LABEL, WHITE);

        let gs_line = fit(
            p,
            &format!("{} / {} G", s.gamerscore, s.max_gamerscore),
            r.w - 118.,
            font::CAPTION,
        );
        label(p, &gs_line, r.x + 56., r.y + 39., font::CAPTION, AMBER);

        let pct_txt = format!("{}%", s.percent());
        p.text_right(
            &pct_txt,
            r.right() - 12.,
            r.y + 39.,
            font::CAPTION,
            if has_progress { CYAN } else { SUB },
            true,
        );

        let bar = Rect::new(r.x + 56., r.y + 46., r.w - 68., 4.);
        p.rect(bar, BASE.with_alpha(210), ROUND);
        let frac = (s.base_unlocked as f32 / s.base_total.max(1) as f32).clamp(0., 1.);
        if frac > 0. {
            p.rect(
                Rect::new(bar.x, bar.y, (bar.w * frac).max(4.), bar.h),
                if s.platinum_unlocked { CYAN } else { AMBER },
                ROUND,
            );
        }

        p.hit(HOME_ACHIEVEMENTS_PILL, Part::Button, r);
        self.mark(p, HOME_ACHIEVEMENTS_PILL, r);
    }

    pub(crate) fn paint_achievements(&mut self, p: &mut Painter, x: f32, y: f32) {
        self.paint_ach_header(p, x, y);
        self.paint_ach_filters(p, x, y);
        self.paint_ach_list(p, x, y);
        self.paint_ach_sidebar(p, x, y);
        self.paint_ach_footer(p, x, y);
    }

    fn paint_ach_header(&mut self, p: &mut Painter, x: f32, y: f32) {
        let hr = Rect::new(x + LIST_X, y + 92., LIST_W, 104.);
        boxy(p, hr, PANEL.with_alpha(238));

        let s = self.achievements.summary.clone();
        let custom_cat = self.achievements.custom_catalog_loaded;
        let tier = if s.platinum_unlocked {
            TrophyTier::Mythic
        } else {
            TrophyTier::Gold
        };
        draw_trophy_icon(
            p,
            hr.x + 16.,
            hr.y + 14.,
            44.,
            tier,
            s.base_unlocked > 0,
            false,
        );

        let title = if custom_cat {
            "Achievements · Custom Catalog"
        } else {
            "Achievements"
        };
        let title_fit = fit(p, title, 480., font::HEADING);
        label(p, &title_fit, hr.x + 72., hr.y + 32., font::HEADING, WHITE);

        let summary_line = format!(
            "{} / {} Unlocked · {} / {} G",
            s.base_unlocked, s.base_total, s.gamerscore, s.max_gamerscore
        );
        let sum_fit = fit(p, &summary_line, 490., font::LABEL);
        label(p, &sum_fit, hr.x + 72., hr.y + 56., font::LABEL, AMBER);

        self.button(
            p,
            BACK,
            Rect::new(hr.right() - 174., hr.y + 13., 158., BTN_MD),
            "‹ Back to Home",
            false,
        );

        // Overall progress bar
        let bar = Rect::new(hr.x + 16., hr.y + 74., hr.w - 96., 12.);
        p.rect(bar, BASE.with_alpha(220), ROUND);
        p.border(bar, LINE, 1., ROUND, None);
        let frac = (s.base_unlocked as f32 / s.base_total.max(1) as f32).clamp(0., 1.);
        if frac > 0. {
            let fill = Rect::new(
                bar.x + 1.,
                bar.y + 1.,
                ((bar.w - 2.) * frac).max(8.),
                bar.h - 2.,
            );
            if s.platinum_unlocked {
                p.rect(fill, CYAN, ROUND);
            } else {
                p.gradient(fill, GRAD, 0., ROUND);
            }
        }
        p.text_right(
            &format!("{}%", s.percent()),
            hr.right() - 16.,
            hr.y + 86.,
            font::LABEL,
            CYAN,
            true,
        );
    }

    fn paint_ach_filters(&mut self, p: &mut Painter, x: f32, y: f32) {
        let top = y + 205.;
        let total = self.achievements.items.len();
        let unlocked = self.achievements.summary.total_unlocked;
        let locked = total.saturating_sub(unlocked);
        let labels = [
            format!("All ({total})"),
            format!("Unlocked ({unlocked})"),
            format!("Locked ({locked})"),
        ];
        let mut fx = x + LIST_X;
        for (i, (&filter, text)) in AchievementFilter::ALL.iter().zip(labels.iter()).enumerate() {
            let w = (p.measure(text, font::LABEL, false) + 32.).clamp(112., 190.);
            self.button(
                p,
                ACH_FILTER_BASE + i as u32,
                Rect::new(fx, top, w, BTN_MD),
                text,
                self.ach_filter == filter,
            );
            fx += w + 10.;
        }
        let tid = format!("Title {}", self.achievements.title_id);
        let tid_fit = fit(p, &tid, (x + LIST_X + LIST_W - fx - 8.).max(80.), font::LABEL);
        p.text_right(
            &tid_fit,
            x + LIST_X + LIST_W,
            top + 26.,
            font::LABEL,
            SUB,
            false,
        );
    }

    fn paint_ach_list(&mut self, p: &mut Painter, x: f32, y: f32) {
        let visible = self.filtered_achievement_indices();
        let view = ACH_LIST_BOTTOM - ACH_LIST_TOP;
        let total = visible.len() as f32 * ACH_ROW_STRIDE;
        self.scroll_max = (total - view).max(0.);

        if std::mem::take(&mut self.reveal)
            && (ACH_ITEM_BASE..ACH_ITEM_BASE + 256).contains(&self.focus)
        {
            let target_idx = (self.focus - ACH_ITEM_BASE) as usize;
            if let Some(vis_pos) = visible.iter().position(|&idx| idx == target_idx) {
                let row_top = vis_pos as f32 * ACH_ROW_STRIDE;
                if row_top < self.scroll {
                    self.scroll = row_top;
                } else if row_top + ACH_ROW_STRIDE > self.scroll + view {
                    self.scroll = row_top + ACH_ROW_STRIDE - view;
                }
            }
        }
        self.scroll = self.scroll.clamp(0., self.scroll_max);
        let target = self.scroll;
        let sc = self.spring(902, target, target, SPRING_GENTLE);

        let clip = Rect::new(x + LIST_X - 8., y + ACH_LIST_TOP, LIST_W + 16., view);
        let hit_clip = Rect::new(x + LIST_X, y + ACH_LIST_TOP, LIST_W, view);
        p.push_clip(clip);

        if visible.is_empty() {
            let empty_r = Rect::new(x + LIST_X, y + ACH_LIST_TOP + 6., LIST_W, 92.);
            boxy(p, empty_r, PANEL.with_alpha(200));
            let msg = match self.ach_filter {
                AchievementFilter::Unlocked => {
                    "No achievements unlocked yet. Play offline or click Import Progress on the right."
                }
                AchievementFilter::Locked => "Every achievement is unlocked!",
                AchievementFilter::All => "No achievements in catalog.",
            };
            p.wrap(
                msg,
                empty_r.x + 20.,
                empty_r.y + 38.,
                empty_r.w - 40.,
                font::LABEL,
                SUB,
            );
        } else {
            let mut top = y + ACH_LIST_TOP - sc;
            for &idx in visible.iter().take(256) {
                if top + ACH_ROW_H >= y + ACH_LIST_TOP && top <= y + ACH_LIST_BOTTOM {
                    self.paint_ach_row(p, x, top, idx, hit_clip);
                }
                top += ACH_ROW_STRIDE;
            }
        }

        self.finish_list(p, clip, sc);
    }

    fn paint_ach_row(&mut self, p: &mut Painter, x: f32, top: f32, idx: usize, hit_clip: Rect) {
        let Some(item) = self.achievements.items.get(idx).cloned() else {
            return;
        };
        let id = ACH_ITEM_BASE + idx as u32;
        let r = Rect::new(x + LIST_X, top, LIST_W, ACH_ROW_H);
        let selected = self.ach_selected == idx;
        let hot = self.highlighted(id);
        let unlocked = item.unlocked();
        let masked = self.cfg.achievements.hide_secrets && item.def.hidden && !unlocked;
        let tc = tier_color(item.def.tier);

        p.rect(
            r,
            PANEL.with_alpha(if selected || hot { 248 } else { 222 }),
            RADIUS_MD,
        );
        p.border(
            r,
            if selected {
                CYAN
            } else if unlocked {
                tc.alpha(0.55)
            } else {
                LINE
            },
            if selected { 1.5 } else { 1. },
            RADIUS_MD,
            None,
        );

        draw_trophy_icon(
            p,
            r.x + 14.,
            r.y + 15.,
            44.,
            item.def.tier,
            unlocked,
            masked,
        );

        // Right-side gamerscore + tier pill (measure first so title never collides)
        let pill_txt = if item.def.id == PLATINUM_ID {
            "Mythic · 0G".to_string()
        } else {
            format!("{} · {}G", item.def.tier.label(), item.def.gamerscore)
        };
        let pill_w = (p.measure(&pill_txt, font::CAPTION, false) + 22.).clamp(96., 176.);
        let pill_r = Rect::new(r.right() - pill_w - 14., r.y + 9., pill_w, 26.);
        tag(p, pill_r, &pill_txt, if masked { SUB } else { tc });

        let title_str = if masked {
            "Secret Achievement"
        } else {
            item.def.title.as_str()
        };
        let title_max_w = (pill_r.x - (r.x + 70.) - 12.).max(160.);
        let title_fit = fit(p, title_str, title_max_w, font::BODY);
        label(
            p,
            &title_fit,
            r.x + 70.,
            r.y + 27.,
            font::BODY,
            if unlocked { WHITE } else { SUB },
        );

        let status = item.status_text(self.achievements.summary.base_unlocked);
        let status_w = (p.measure(&status, font::LABEL, true) + 12.).min(210.);
        let status_col = if unlocked {
            CYAN
        } else if item.percent > 0 {
            AMBER
        } else {
            SUB
        };
        p.text_right(
            &status,
            r.right() - 14.,
            r.y + 62.,
            font::LABEL,
            status_col,
            true,
        );

        let desc_str = if masked {
            "Hidden until unlocked."
        } else {
            item.def.description.as_str()
        };
        let desc_max_w = (r.w - 70. - status_w - 26.).max(180.);
        let desc_fit = fit(p, desc_str, desc_max_w, font::CAPTION);
        label(p, &desc_fit, r.x + 70., r.y + 48., font::CAPTION, SUB);

        // Per-achievement progress bar
        let bar_w = (desc_max_w - 6.).max(120.);
        let bar = Rect::new(r.x + 70., r.y + 58., bar_w, 6.);
        p.rect(bar, BASE.with_alpha(200), ROUND);
        if item.percent > 0 {
            let fill_w = (bar.w * (item.percent as f32 / 100.)).max(6.);
            p.rect(
                Rect::new(bar.x, bar.y, fill_w.min(bar.w), bar.h),
                if unlocked { tc } else { CYAN },
                ROUND,
            );
        }

        // Clamp hit rect strictly inside the list clip viewport so partially visible edge rows
        // never fail clip-center hit tests.
        if let Some(hit_r) = intersect_rect(r, hit_clip)
            && hit_r.h >= 12.
        {
            p.hit(id, Part::Row, hit_r);
            self.mark(p, id, hit_r);
        }
    }

    fn paint_ach_sidebar(&mut self, p: &mut Painter, x: f32, y: f32) {
        // Card 1: Overlay & External Achievement Mod Status (`y + 92 .. y + 186`, h = 94)
        let st = Rect::new(x + SIDE_X, y + 92., SIDE_W, 94.);
        boxy(p, st, PANEL.with_alpha(238));
        label(p, "TOAST ENGINE STATUS", st.x + 16., st.y + 24., font::CAPTION, PINK);

        let ext = larp_launcher::achievements::detect_external_achievement_mod(&self.mod_inv);
        let (status_msg, status_col) = if let Some(ext) = ext {
            if self.cfg.mods.clean_launch {
                (
                    format!("External mod ({}) bypassed · Clean Session ON", ext.name),
                    SUB,
                )
            } else if self.cfg.achievements.toasts == "auto" {
                (
                    format!(
                        "External mod active ({}) · LMB toasts paused (Auto)",
                        ext.name
                    ),
                    AMBER,
                )
            } else if self.cfg.achievements.toasts == "on" {
                (
                    format!("External mod active ({}) · LMB toasts forced On", ext.name),
                    PINK,
                )
            } else {
                (
                    format!("External mod active ({}) · LMB toasts Off", ext.name),
                    SUB,
                )
            }
        } else if !self.cfg.achievements.enabled {
            (
                "Built-in achievements are disabled in lmb.toml.".to_string(),
                SUB,
            )
        } else {
            (
                "No external achievement DLL active · LMB ready.".to_string(),
                CYAN,
            )
        };
        p.wrap(
            &status_msg,
            st.x + 16.,
            st.y + 49.,
            SIDE_W - 32.,
            font::LABEL,
            status_col,
        );

        // Card 2: `[achievements]` Live Settings Panel (`y + 196 .. y + 566`, h = 370)
        let sc = Rect::new(x + SIDE_X, y + 196., SIDE_W, 370.);
        boxy(p, sc, PANEL.with_alpha(238));
        label(
            p,
            "ACHIEVEMENT SETTINGS",
            sc.x + 16.,
            sc.y + 24.,
            font::CAPTION,
            PINK,
        );

        let rx = sc.x + 16.;
        let rw = SIDE_W - 32.;
        let mut ry = sc.y + 34.;
        let row_h = 40.;
        let stride = 47.;

        let ach = self.cfg.achievements.clone();
        self.toggle_row(
            p,
            ACH_SET_ENABLED,
            Rect::new(rx, ry, rw, row_h),
            "Enabled",
            ach.enabled,
            false,
        );
        ry += stride;
        self.paint_ach_stepper_row(
            p,
            ACH_SET_TOASTS,
            Rect::new(rx, ry, rw, row_h),
            "Toasts",
            toasts_label(&ach.toasts),
        );
        ry += stride;
        self.toggle_row(
            p,
            ACH_SET_SOUND,
            Rect::new(rx, ry, rw, row_h),
            "Sound",
            ach.sound,
            false,
        );
        ry += stride;
        let vol_txt = format!("{}%", ach.volume);
        self.paint_ach_stepper_row(
            p,
            ACH_SET_VOLUME,
            Rect::new(rx, ry, rw, row_h),
            "Volume",
            &vol_txt,
        );
        ry += stride;
        self.paint_ach_stepper_row(
            p,
            ACH_SET_POSITION,
            Rect::new(rx, ry, rw, row_h),
            "Position",
            position_label(&ach.position),
        );
        ry += stride;
        self.toggle_row(
            p,
            ACH_SET_HIDE_SECRETS,
            Rect::new(rx, ry, rw, row_h),
            "Hide Secrets",
            ach.hide_secrets,
            false,
        );
        ry += stride;
        self.toggle_row(
            p,
            ACH_SET_PROGRESS_TOASTS,
            Rect::new(rx, ry, rw, row_h),
            "Progress Toasts",
            ach.progress_toasts,
            false,
        );

        // Card 3: Import & Safe Reset Actions (`y + 576 .. y + 728`, h = 152)
        let ac = Rect::new(x + SIDE_X, y + 576., SIDE_W, 152.);
        boxy(p, ac, PANEL.with_alpha(238));
        label(p, "PROGRESS DATA", ac.x + 16., ac.y + 24., font::CAPTION, PINK);
        let cap = fit(
            p,
            "Scans LarpCity, ViceTrack, SumoNoir & Enhanced.",
            SIDE_W - 32.,
            font::CAPTION,
        );
        label(p, &cap, ac.x + 16., ac.y + 46., font::CAPTION, SUB);

        self.button(
            p,
            ACH_IMPORT,
            Rect::new(ac.x + 16., ac.y + 56., SIDE_W - 32., BTN_MD),
            "Import Progress",
            self.achievements.summary.base_unlocked == 0,
        );

        self.confirm_button(
            p,
            ACH_RESET,
            &Destructive::ResetAchievements,
            Rect::new(ac.x + 16., ac.y + 102., SIDE_W - 32., BTN_MD),
            "Reset Progress (with Backup)",
        );
    }

    fn paint_ach_stepper_row(
        &mut self,
        p: &mut Painter,
        id: u32,
        r: Rect,
        title: &str,
        value: &str,
    ) {
        let available = self.available(id);
        let hot = self.highlighted(id);
        let (fill, line, well, ink, arrow) = if available {
            let fill = if hot { HOVER } else { RAISED };
            (fill, LINE, PANEL, WHITE, SUB)
        } else {
            (DISABLED_FILL, DISABLED_LINE, DISABLED_FILL, DISABLED_TEXT, DISABLED_TEXT)
        };
        p.rect(r, fill, RADIUS_MD);
        p.border(r, line, 1., RADIUS_MD, None);

        let right = Rect::new(r.right() - 36., r.y + 3., 32., 34.);
        let val_r = Rect::new(r.right() - 180., r.y + 3., 142., 34.);
        let left = Rect::new(r.right() - 214., r.y + 3., 32., 34.);

        let t = fit(p, title, (left.x - r.x - 16.).max(80.), font::LABEL);
        label(p, &t, r.x + 16., r.y + 26., font::LABEL, ink);

        p.rect(left, well, RADIUS_SM);
        p.shape(left.inset(11., 10.), Shape::TriangleLeft, arrow);

        p.rect(val_r, well, RADIUS_SM);
        let v_fit = fit(p, value, val_r.w - 12., font::LABEL);
        p.text_center(
            &v_fit,
            val_r.x + val_r.w * 0.5,
            val_r.y + 23.,
            font::LABEL,
            ink,
        );

        p.rect(right, well, RADIUS_SM);
        p.shape(right.inset(11., 10.), Shape::TriangleRight, arrow);

        p.hit(id, Part::StepLeft, left);
        p.hit(id, Part::Value, val_r);
        p.hit(id, Part::StepRight, right);
        self.mark(p, id, r);
    }

    fn paint_ach_footer(&mut self, p: &mut Painter, x: f32, y: f32) {
        let hint = match self.mode {
            InputMode::Gamepad => {
                "A Toggle  ·  Left/Right Adjust  ·  Y Import  ·  LB/RB Tabs  ·  B Home"
            }
            InputMode::Keyboard => {
                "Enter/Space Toggle  ·  Left/Right Adjust  ·  Up/Down Scroll  ·  Esc Home"
            }
            InputMode::Pointer => {
                "Offline progress stored in data\\<title_id>\\achievements.json · settings saved to lmb.toml"
            }
        };
        let t = fit(p, hint, 1184., font::CAPTION);
        if !self.toast_visible() {
            label(p, &t, x + LIST_X, y + 778., font::CAPTION, SUB);
        }
    }
}
