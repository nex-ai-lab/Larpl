//! `Page::Mods` renderer and filter/navigation helpers, matching `paint.rs` tokens and layout.

use super::{
    paint::{
        ALERT, AMBER, BASE, CYAN, LINE, LIST_W, LIST_X, PANEL, PINK, SIDE_W, SIDE_X, SUB, WHITE,
        boxy, fit, label, ty,
    },
    *,
};
use larp_launcher::mods::{ConflictSeverity, ModKind, ViseStatus};

pub(crate) const MODS_LIST_TOP: f32 = 340.;
pub(crate) const MODS_LIST_BOTTOM: f32 = 746.;
pub(crate) const MODS_ROW_H: f32 = 64.;
pub(crate) const MODS_ROW_STRIDE: f32 = 70.;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ModFilter {
    #[default]
    All,
    Scripts,
    Plugins,
    Stream,
    Visuals,
    Dlls,
}

impl ModFilter {
    pub const ALL: [ModFilter; 6] = [
        ModFilter::All,
        ModFilter::Scripts,
        ModFilter::Plugins,
        ModFilter::Stream,
        ModFilter::Visuals,
        ModFilter::Dlls,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ModFilter::All => "All",
            ModFilter::Scripts => "Scripts",
            ModFilter::Plugins => "Plugins",
            ModFilter::Stream => "Stream",
            ModFilter::Visuals => "Visuals",
            ModFilter::Dlls => "DLLs",
        }
    }

    pub fn matches(self, kind: ModKind) -> bool {
        match self {
            ModFilter::All => true,
            ModFilter::Scripts => kind == ModKind::LuauScript,
            ModFilter::Plugins => matches!(kind, ModKind::AsiPlugin | ModKind::Trainer),
            ModFilter::Stream => kind == ModKind::StreamAsset,
            ModFilter::Visuals => kind == ModKind::VisualAddon,
            ModFilter::Dlls => matches!(kind, ModKind::NativeDll | ModKind::ProxyDll),
        }
    }
}

fn kind_color(kind: ModKind) -> Rgba {
    match kind {
        ModKind::Trainer | ModKind::LuauScript => CYAN,
        ModKind::AsiPlugin => PINK,
        ModKind::StreamAsset | ModKind::VisualAddon => AMBER,
        ModKind::NativeDll | ModKind::ProxyDll => SUB,
    }
}

impl AppState {
    pub(crate) fn filtered_mod_indices(&self) -> Vec<usize> {
        self.mod_inv
            .mods
            .iter()
            .enumerate()
            .filter(|(_, m)| self.mod_filter.matches(m.kind))
            .map(|(i, _)| i)
            .collect()
    }

    pub(crate) fn mod_delete_armed_for(&self, id: &str) -> bool {
        self.mod_delete_arm
            .as_ref()
            .is_some_and(|(armed_id, until)| armed_id == id && Instant::now() < *until)
    }

    pub(crate) fn paint_mods(&mut self, p: &mut Painter, x: f32, y: f32) {
        self.paint_vise_card(p, x, y);
        self.paint_mods_action_bar(p, x, y);
        self.paint_mods_filters(p, x, y);
        self.paint_mods_list(p, x, y);
        self.paint_mods_sidebar(p, x, y);
        self.paint_mods_footer(p, x, y);
    }

    fn paint_vise_card(&mut self, p: &mut Painter, x: f32, y: f32) {
        let r = Rect::new(x + LIST_X, y + 92., LIST_W, 148.);
        boxy(p, r, PANEL.with_alpha(238));

        label(
            p,
            "VISE Mod Loader & Trainer",
            r.x + 18.,
            r.y + 32.,
            20.,
            WHITE,
        );

        let (badge_text, badge_color) = match &self.mod_inv.vise {
            ViseStatus::NotInstalled => ("Not Installed".to_string(), AMBER),
            ViseStatus::Active { version } => (format!("Active v{version}"), CYAN),
            ViseStatus::Paused { version } => (format!("Paused v{version}"), SUB),
            ViseStatus::ForeignProxy => ("Foreign Proxy".to_string(), PINK),
        };
        let bw = (p.measure(&badge_text, ty(16.5), false) + 24.).min(220.);
        let br = Rect::new(r.right() - bw - 16., r.y + 12., bw, 28.);
        p.rect(br, badge_color.alpha(0.22), 14.);
        p.text_center(
            &badge_text,
            br.x + bw * 0.5,
            br.y + 20.,
            ty(16.5),
            badge_color,
        );

        let has_needs_vise = self
            .mod_inv
            .conflicts
            .iter()
            .any(|c| c.kind == larp_launcher::mods::ConflictKind::NeedsVise);
        let latest_newer = self.vise_latest.as_ref().and_then(|rel| {
            let cur = self.mod_inv.vise.version()?;
            (rel.version != cur).then(|| rel.version.clone())
        });

        let (sub_text, sub_color) = match &self.mod_inv.vise {
            ViseStatus::NotInstalled if has_needs_vise => (
                "Installed scripts or plugins need VISE — click Install VISE below.".to_string(),
                AMBER,
            ),
            ViseStatus::NotInstalled => (
                "Loads .luau scripts, .asi plugins (ViceHook / SHVI), and VFS stream overrides."
                    .to_string(),
                SUB,
            ),
            ViseStatus::Active { .. } => {
                if let Some(new_ver) = &latest_newer {
                    (
                        format!(
                            "Update available: v{new_ver} · Press F4 or Insert in-game for trainer"
                        ),
                        CYAN,
                    )
                } else {
                    (
                        "Loads bin\\scripts, bin\\plugins, and bin\\mods\\stream · F4 for trainer"
                            .to_string(),
                        SUB,
                    )
                }
            }
            ViseStatus::Paused { .. } => (
                "VISE paused (xinput1_4.dll.off) — scripts and plugins will not load.".to_string(),
                AMBER,
            ),
            ViseStatus::ForeignProxy => (
                "Another bin\\xinput1_4.dll is present — Install VISE backs it up safely."
                    .to_string(),
                PINK,
            ),
        };
        let sub_fit = fit(p, &sub_text, r.w - 36., 16.5);
        label(p, &sub_fit, r.x + 18., r.y + 58., 16.5, sub_color);

        // Row of primary VISE buttons (`y + 68..102`)
        let btn_y = r.y + 68.;
        let mut bx = r.x + 18.;
        match &self.mod_inv.vise {
            ViseStatus::NotInstalled | ViseStatus::ForeignProxy => {
                self.button(
                    p,
                    MOD_VISE_INSTALL,
                    Rect::new(bx, btn_y, 178., 34.),
                    "Install VISE",
                    true,
                );
                bx += 188.;
                self.button(
                    p,
                    MOD_VISE_ZIP,
                    Rect::new(bx, btn_y, 152., 34.),
                    "Import ZIP…",
                    false,
                );
            }
            ViseStatus::Active { .. } | ViseStatus::Paused { .. } => {
                let (upd_lbl, upd_hot) = match &latest_newer {
                    Some(v) => (format!("Update v{v}"), true),
                    None => ("Update / Check".to_string(), false),
                };
                self.button(
                    p,
                    MOD_VISE_INSTALL,
                    Rect::new(bx, btn_y, 172., 34.),
                    &upd_lbl,
                    upd_hot,
                );
                bx += 182.;
                if let Some(prev) = self.mod_inv.vise_rollback_version.clone() {
                    let rb_lbl = format!("Rollback v{prev}");
                    let rb_w = (p.measure(&rb_lbl, ty(16.5), false) + 28.).clamp(138., 190.);
                    self.button(
                        p,
                        MOD_VISE_ROLLBACK,
                        Rect::new(bx, btn_y, rb_w, 34.),
                        &rb_lbl,
                        false,
                    );
                    bx += rb_w + 10.;
                }
                self.button(
                    p,
                    MOD_VISE_ZIP,
                    Rect::new(bx, btn_y, 146., 34.),
                    "Import ZIP…",
                    false,
                );

                // Row 4: Master VISE switch + VISE Trainer Menu (F4) switch (`y + 108..140`)
                let sw_y = r.y + 108.;
                let master_r = Rect::new(r.x + 18., sw_y, 228., 32.);
                p.rect(master_r, BASE.with_alpha(190), 10.);
                p.border(master_r, LINE, 1., 10., None);
                label(
                    p,
                    "VISE Loader",
                    master_r.x + 12.,
                    master_r.y + 22.,
                    16.5,
                    WHITE,
                );
                let master_on = self.mod_inv.vise_active();
                self.toggle(
                    p,
                    MOD_VISE_MASTER,
                    master_r.right() - 62.,
                    master_r.y + 1.,
                    master_on,
                );
                p.hit(MOD_VISE_MASTER, Part::Toggle, master_r);
                self.mark(p, MOD_VISE_MASTER, master_r);

                if let Some(menu_on) = self.mod_inv.vise_menu_enabled {
                    let menu_r = Rect::new(master_r.right() + 12., sw_y, 270., 32.);
                    p.rect(menu_r, BASE.with_alpha(190), 10.);
                    p.border(menu_r, LINE, 1., 10., None);
                    label(
                        p,
                        "Trainer Menu (F4)",
                        menu_r.x + 12.,
                        menu_r.y + 22.,
                        16.5,
                        WHITE,
                    );
                    self.toggle(
                        p,
                        MOD_VISE_MENU,
                        menu_r.right() - 62.,
                        menu_r.y + 1.,
                        menu_on,
                    );
                    p.hit(MOD_VISE_MENU, Part::Toggle, menu_r);
                    self.mark(p, MOD_VISE_MENU, menu_r);
                }
            }
        }
    }

    fn paint_mods_action_bar(&mut self, p: &mut Painter, x: f32, y: f32) {
        let top = y + 250.;
        self.button(
            p,
            MOD_ADD,
            Rect::new(x + LIST_X, top, 152., 38.),
            "+ Add Mod…",
            true,
        );
        self.button(
            p,
            MOD_OPEN_ROOT,
            Rect::new(x + LIST_X + 162., top, 198., 38.),
            "Open Mods Folder",
            false,
        );
        let hint = fit(
            p,
            "Drop ZIP, scripts, plugins, or DLLs anywhere",
            390.,
            16.5,
        );
        label(p, &hint, x + LIST_X + 374., top + 25., 16.5, SUB);
    }

    fn paint_mods_filters(&mut self, p: &mut Painter, x: f32, y: f32) {
        let top = y + 298.;
        let widths = [78., 106., 106., 106., 106., 86.];
        let mut fx = x + LIST_X;
        for (i, (&filter, &w)) in ModFilter::ALL.iter().zip(widths.iter()).enumerate() {
            let active = self.mod_filter == filter;
            self.button(
                p,
                MOD_FILTER_BASE + i as u32,
                Rect::new(fx, top, w, 34.),
                filter.label(),
                active,
            );
            fx += w + 10.;
        }
    }

    fn paint_mods_list(&mut self, p: &mut Painter, x: f32, y: f32) {
        let visible = self.filtered_mod_indices();
        let view = MODS_LIST_BOTTOM - MODS_LIST_TOP;
        let total = visible.len() as f32 * MODS_ROW_STRIDE;
        self.scroll_max = (total - view).max(0.);

        if std::mem::take(&mut self.reveal)
            && (MOD_ITEM_BASE..MOD_CONFLICT_FIX).contains(&self.focus)
        {
            let target_idx = ((self.focus - MOD_ITEM_BASE) / 4) as usize;
            if let Some(vis_pos) = visible.iter().position(|&idx| idx == target_idx) {
                let row_top = vis_pos as f32 * MODS_ROW_STRIDE;
                if row_top < self.scroll {
                    self.scroll = row_top;
                } else if row_top + MODS_ROW_STRIDE > self.scroll + view {
                    self.scroll = row_top + MODS_ROW_STRIDE - view;
                }
            }
        }
        self.scroll = self.scroll.clamp(0., self.scroll_max);
        let target = self.scroll;
        let sc = self.spring(902, target, target, SPRING_GENTLE);

        let clip = Rect::new(x + LIST_X - 8., y + MODS_LIST_TOP, LIST_W + 16., view);
        p.push_clip(clip);

        if visible.is_empty() {
            let empty_r = Rect::new(x + LIST_X, y + MODS_LIST_TOP + 6., LIST_W, 92.);
            boxy(p, empty_r, PANEL.with_alpha(200));
            let msg = if self.mod_inv.mods.is_empty() {
                "No mods installed yet. Click + Add Mod… or drop files anywhere on this window."
            } else {
                "No mods match this filter."
            };
            p.wrap(
                msg,
                empty_r.x + 20.,
                empty_r.y + 38.,
                empty_r.w - 40.,
                ty(16.5),
                SUB,
            );
        } else {
            let mut top = y + MODS_LIST_TOP - sc;
            for &mod_idx in visible.iter().take(200) {
                if top + MODS_ROW_H >= y + MODS_LIST_TOP && top <= y + MODS_LIST_BOTTOM {
                    self.paint_mod_row(p, x, top, mod_idx);
                }
                top += MODS_ROW_STRIDE;
            }
        }

        p.pop_clip();

        if self.scroll_max > 0. {
            let bar = (view * view / (view + self.scroll_max)).max(24.);
            let at = (view - bar) * (sc / self.scroll_max).clamp(0., 1.);
            p.rect(
                Rect::new(x + LIST_X + LIST_W + 10., y + MODS_LIST_TOP + at, 4., bar),
                LINE,
                2.,
            );
        }
    }

    fn paint_mod_row(&mut self, p: &mut Painter, x: f32, top: f32, mod_idx: usize) {
        let Some(entry) = self.mod_inv.mods.get(mod_idx).cloned() else {
            return;
        };
        let base_id = MOD_ITEM_BASE + mod_idx as u32 * 4;
        let toggle_id = base_id + 1;
        let reveal_id = base_id + 2;
        let del_id = base_id + 3;

        let r = Rect::new(x + LIST_X, top, LIST_W, MODS_ROW_H);
        let selected = self.mod_selected == mod_idx;
        let row_hot = self.highlighted(base_id)
            || self.highlighted(toggle_id)
            || self.highlighted(reveal_id)
            || self.highlighted(del_id);

        p.rect(
            r,
            PANEL.with_alpha(if selected || row_hot { 250 } else { 222 }),
            12.,
        );
        p.border(
            r,
            if selected { CYAN } else { LINE },
            if selected { 1.5 } else { 1. },
            12.,
            None,
        );

        let alpha = if entry.enabled { 1.0 } else { 0.52 };
        let name_fit = fit(p, &entry.name, 304., 17.);
        label(p, &name_fit, r.x + 16., r.y + 27., 17., WHITE.alpha(alpha));

        // Colored kind pill
        let pill_c = kind_color(entry.kind);
        let pill_txt = entry.kind.pill();
        let pill_w = (p.measure(pill_txt, ty(16.5), false) + 20.).min(144.);
        let pill_r = Rect::new(r.x + 330., r.y + 8., pill_w, 26.);
        p.rect(pill_r, pill_c.alpha(0.18), 12.);
        p.text_center(
            pill_txt,
            pill_r.x + pill_w * 0.5,
            pill_r.y + 19.,
            ty(16.5),
            pill_c.alpha(alpha.max(0.7)),
        );

        let badge = if entry.dual_copy {
            " · Dual Copy"
        } else if entry.shadowed_by.is_some() {
            " · Shadowed"
        } else {
            ""
        };
        let sub_line = format!("{}{} · {}", entry.display_dir, badge, entry.description);
        let sub_fit = fit(p, &sub_line, 474., 16.5);
        label(p, &sub_fit, r.x + 16., r.y + 52., 16.5, SUB.alpha(alpha));

        // Strictly disjoint row-select hit on the left 500px
        let select_hit = Rect::new(r.x, r.y, 502., r.h);
        p.hit(base_id, Part::Row, select_hit);
        self.mark(p, base_id, select_hit);

        // Right-side controls (disjoint from select_hit and from each other)
        self.button(
            p,
            reveal_id,
            Rect::new(r.right() - 252., r.y + 15., 86., 34.),
            "Reveal",
            false,
        );

        if !entry.protected {
            let armed = self.mod_delete_armed_for(&entry.id);
            self.button(
                p,
                del_id,
                Rect::new(r.right() - 160., r.y + 15., 76., 34.),
                if armed { "Sure?" } else { "Del" },
                armed,
            );
        }

        let tog_hit = Rect::new(r.right() - 78., r.y + 12., 68., 40.);
        self.toggle(p, toggle_id, r.right() - 70., r.y + 17., entry.enabled);
        p.hit(toggle_id, Part::Toggle, tog_hit);
        self.mark(p, toggle_id, tog_hit);
    }

    fn paint_mods_sidebar(&mut self, p: &mut Painter, x: f32, y: f32) {
        // Card 1: Clean Session (No Mods) + Summary (`y + 92 .. y + 240`, h=148)
        let top_card = Rect::new(x + SIDE_X, y + 92., SIDE_W, 148.);
        boxy(p, top_card, PANEL.with_alpha(238));
        label(
            p,
            "MOD SAFETY",
            top_card.x + 18.,
            top_card.y + 26.,
            16.5,
            PINK,
        );

        let clean_r = Rect::new(top_card.x + 14., top_card.y + 36., SIDE_W - 28., 44.);
        p.rect(
            clean_r,
            if self.cfg.mods.clean_launch {
                AMBER.alpha(0.18)
            } else {
                BASE.with_alpha(190)
            },
            10.,
        );
        p.border(
            clean_r,
            if self.cfg.mods.clean_launch {
                AMBER
            } else {
                LINE
            },
            1.,
            10.,
            None,
        );
        label(
            p,
            "Clean Session (No Mods)",
            clean_r.x + 12.,
            clean_r.y + 28.,
            16.5,
            WHITE,
        );
        let clean_on = self.cfg.mods.clean_launch;
        self.toggle(
            p,
            MOD_CLEAN_LAUNCH,
            clean_r.right() - 62.,
            clean_r.y + 7.,
            clean_on,
        );
        p.hit(MOD_CLEAN_LAUNCH, Part::Toggle, clean_r);
        self.mark(p, MOD_CLEAN_LAUNCH, clean_r);

        let active_n = self.mod_inv.active_count();
        let conf_n = self.mod_inv.conflicts.len();
        let caption = if clean_on {
            "Bypassing VISE, mods\\, and bin\\ proxies on launch."
        } else {
            "Turn on to launch completely clean for troubleshooting."
        };
        let cap_fit = fit(p, caption, SIDE_W - 36., 16.5);
        label(p, &cap_fit, top_card.x + 18., top_card.y + 106., 16.5, SUB);

        let stat_line = format!("Active: {active_n}   ·   Conflicts: {conf_n}");
        label(
            p,
            &stat_line,
            top_card.x + 18.,
            top_card.y + 132.,
            16.5,
            if conf_n == 0 { CYAN } else { AMBER },
        );

        // Card 2: Conflicts (1-click auto-fix) + Selected Mod Inspector (`y + 250 .. y + 636`)
        let mut cursor_y = y + 250.;
        let max_mid_y = y + 636.;

        let conflicts = self.mod_inv.conflicts.clone();
        for (c_idx, conflict) in conflicts.iter().take(2).enumerate() {
            let color = match conflict.severity {
                ConflictSeverity::Error => PINK,
                ConflictSeverity::Warning => AMBER,
                ConflictSeverity::Info => CYAN,
            };
            let has_fix = conflict.fix.is_some() && conflict.fix_label.is_some();
            let card_h = if has_fix { 126. } else { 88. };
            if cursor_y + card_h > max_mid_y {
                break;
            }
            let cr = Rect::new(x + SIDE_X, cursor_y, SIDE_W, card_h);
            p.rect(
                cr,
                if conflict.severity == ConflictSeverity::Error {
                    ALERT.with_alpha(230)
                } else {
                    PANEL.with_alpha(238)
                },
                12.,
            );
            p.border(cr, color.alpha(0.6), 1., 12., None);
            let t_fit = fit(p, &conflict.title, SIDE_W - 32., 16.5);
            label(p, &t_fit, cr.x + 16., cr.y + 27., 16.5, color);
            let d_fit = fit(p, &conflict.detail, SIDE_W - 32., 16.5);
            label(p, &d_fit, cr.x + 16., cr.y + 54., 16.5, SUB);
            if has_fix && let Some(fix_label) = &conflict.fix_label {
                self.button(
                    p,
                    MOD_CONFLICT_FIX + c_idx as u32,
                    Rect::new(cr.x + 16., cr.y + 78., SIDE_W - 32., 34.),
                    fix_label,
                    false,
                );
            }
            cursor_y += card_h + 10.;
        }

        // Inspector card fills the rest of the middle rail down to `max_mid_y`
        let rem_h = max_mid_y - cursor_y;
        if rem_h >= 120. {
            let ir = Rect::new(x + SIDE_X, cursor_y, SIDE_W, rem_h);
            boxy(p, ir, PANEL.with_alpha(238));
            if let Some(sel) = self.mod_inv.mods.get(self.mod_selected).cloned() {
                let name_fit = fit(p, &sel.name, SIDE_W - 36., 18.);
                label(p, &name_fit, ir.x + 18., ir.y + 32., 18., WHITE);
                let meta = format!(
                    "{} · {} · {}",
                    sel.kind.pill(),
                    if sel.enabled { "Enabled" } else { "Disabled" },
                    legacy_cache::readable(sel.size_bytes)
                );
                let meta_fit = fit(p, &meta, SIDE_W - 36., 16.5);
                label(
                    p,
                    &meta_fit,
                    ir.x + 18.,
                    ir.y + 58.,
                    16.5,
                    if sel.enabled { CYAN } else { SUB },
                );
                let loc = format!("Folder: {}  ({})", sel.display_dir, sel.loader);
                let loc_fit = fit(p, &loc, SIDE_W - 36., 16.5);
                label(p, &loc_fit, ir.x + 18., ir.y + 84., 16.5, SUB);
                if rem_h >= 168. {
                    p.wrap(
                        &sel.description,
                        ir.x + 18.,
                        ir.y + 114.,
                        SIDE_W - 36.,
                        ty(16.5),
                        WHITE,
                    );
                }
                if rem_h >= 240.
                    && let Some(sha) = &sel.sha256_prefix
                {
                    label(
                        p,
                        &format!("SHA-256: {sha}…"),
                        ir.x + 18.,
                        ir.bottom() - 20.,
                        16.5,
                        SUB,
                    );
                }
            } else {
                label(p, "Mod Inspector", ir.x + 18., ir.y + 32., 18., WHITE);
                p.wrap(
                    "Select a mod to inspect its folder, size, loader, and tips. Drop any ZIP, script, plugin, or DLL to install automatically.",
                    ir.x + 18.,
                    ir.y + 64.,
                    SIDE_W - 36.,
                    ty(16.5),
                    SUB,
                );
            }
        }

        // Card 3: Quick Folder Links (`y + 646 .. y + 746`, h=100)
        let qf = Rect::new(x + SIDE_X, y + 646., SIDE_W, 100.);
        boxy(p, qf, PANEL.with_alpha(230));
        label(p, "OPEN FOLDER", qf.x + 16., qf.y + 22., 16.5, SUB);
        let dirs = [
            (MOD_DIR_SCRIPTS, "bin\\scripts"),
            (MOD_DIR_PLUGINS, "bin\\plugins"),
            (MOD_DIR_STREAM, "bin\\mods\\stream"),
            (MOD_DIR_ROOT, "mods"),
        ];
        for (i, (id, txt)) in dirs.iter().enumerate() {
            let (col, row) = ((i % 2) as f32, (i / 2) as f32);
            let br = Rect::new(qf.x + 14. + col * 184., qf.y + 28. + row * 34., 176., 30.);
            self.button(p, *id, br, txt, false);
        }
    }

    fn paint_mods_footer(&mut self, p: &mut Painter, x: f32, y: f32) {
        let hint = match self.mode {
            InputMode::Gamepad => "A Toggle  ·  X Remove  ·  Y Add Mod  ·  LB/RB Tabs  ·  B Home",
            InputMode::Keyboard => "Enter/Space Toggle  ·  Arrows Navigate  ·  Esc Home",
            InputMode::Pointer => {
                "Drag & drop .zip, .luau, .asi, .dll, .addon64, or stream files anywhere"
            }
        };
        let t = fit(p, hint, 1184., 16.5);
        label(p, &t, x + LIST_X, y + 778., 16.5, SUB);
    }
}
