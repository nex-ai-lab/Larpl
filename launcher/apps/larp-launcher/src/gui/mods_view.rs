//! `Page::Mods` renderer and filter/navigation helpers, matching `paint.rs` tokens and layout.

use super::{
    design::*,
    paint::{LIST_W, LIST_X, SIDE_W, SIDE_X, boxy, fit, label, tag, wrap_clamped},
    *,
};
use larp_launcher::mods::{ConflictSeverity, ModConflict, ModInventory, ModKind, ViseStatus};

pub(crate) const MODS_LIST_TOP: f32 = 340.;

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
        ModKind::Trainer | ModKind::LuauScript => MOD_TAG,
        ModKind::AsiPlugin => SUB,
        ModKind::StreamAsset | ModKind::VisualAddon => AMBER,
        ModKind::NativeDll | ModKind::ProxyDll => SUB,
    }
}

fn conflict_key(conflict: &ModConflict) -> String {
    format!("{}\n{:?}", conflict.id, conflict.fix)
}

impl AppState {
    pub(super) fn mod_hit(&self, mod_id: &str) -> Option<u32> {
        Some(MOD_ITEM_BASE + self.mod_slots.slot(mod_id)? * 4)
    }

    pub(super) fn mod_index(&self, hit: u32) -> Option<usize> {
        if !(MOD_ITEM_BASE..MOD_ITEM_END).contains(&hit) {
            return None;
        }
        let id = self.mod_slots.key((hit - MOD_ITEM_BASE) / 4)?;
        self.mod_inv.mods.iter().position(|entry| entry.id == id)
    }

    pub(super) fn conflict_for(&self, hit: u32) -> Option<&ModConflict> {
        let key = self.conflict_slots.key(hit.checked_sub(MOD_CONFLICT_FIX)?)?;
        self.mod_inv
            .conflicts
            .iter()
            .find(|conflict| conflict_key(conflict) == key)
    }

    pub(super) fn replace_mod_inventory(&mut self, inventory: ModInventory) {
        let selected = self
            .mod_inv
            .mods
            .get(self.mod_selected)
            .map(|entry| entry.id.clone());
        let focused = self.mod_index(self.focus);
        self.mod_inv = inventory;
        for entry in &self.mod_inv.mods {
            self.mod_slots.claim(&entry.id);
        }
        let last = self.mod_inv.mods.len().saturating_sub(1);
        self.mod_selected = selected
            .and_then(|id| self.mod_inv.mods.iter().position(|entry| entry.id == id))
            .unwrap_or(self.mod_selected.min(last));
        if let Some(index) = focused
            && self.mod_index(self.focus).is_none()
            && let Some(neighbor) = self.mod_inv.mods.get(index.min(last))
            && let Some(hit) = self.mod_hit(&neighbor.id)
        {
            self.focus = hit + (self.focus - MOD_ITEM_BASE) % 4;
        }
        self.drop_stale_mod_confirm();
    }

    fn drop_stale_mod_confirm(&mut self) {
        let Some(pending) = &self.confirm else {
            return;
        };
        let present = match pending.action() {
            Destructive::DeleteMod { id, path, .. } => self
                .mod_inv
                .mods
                .iter()
                .any(|entry| entry.id == *id && entry.path == *path),
            Destructive::DeleteDuplicateMod(path) => self
                .mod_inv
                .conflicts
                .iter()
                .filter_map(|conflict| conflict.fix.as_ref()?.deletes(&self.root))
                .any(|target| target == *path),
            _ => true,
        };
        if !present {
            self.disarm_other(None);
        }
    }

    pub(crate) fn filtered_mod_indices(&self) -> Vec<usize> {
        self.mod_inv
            .mods
            .iter()
            .enumerate()
            .filter(|(_, m)| self.mod_filter.matches(m.kind))
            .map(|(i, _)| i)
            .collect()
    }

    pub(crate) fn paint_mods(&mut self, p: &mut Painter, x: f32, y: f32, bottom: f32) {
        self.paint_vise_card(p, x, y);
        self.paint_mods_action_bar(p, x, y);
        self.paint_mods_filters(p, x, y);
        self.paint_mods_list(p, x, y, bottom);
        self.paint_mods_sidebar(p, x, y, bottom);
        self.paint_mods_footer(p, x, y + bottom - paint::LIST_BOTTOM);
    }

    fn paint_vise_card(&mut self, p: &mut Painter, x: f32, y: f32) {
        let r = Rect::new(x + LIST_X, y + 92., LIST_W, 148.);
        boxy(p, r, PANEL.with_alpha(238));

        label(
            p,
            "VISE Mod Loader & Trainer",
            r.x + 16.,
            r.y + 32.,
            font::HEADING,
            WHITE,
        );

        let (badge_text, badge_color) = match &self.mod_inv.vise {
            ViseStatus::NotInstalled => ("Not Installed".to_string(), AMBER),
            ViseStatus::Active { version } => (format!("Active v{version}"), CYAN),
            ViseStatus::Paused { version } => (format!("Paused v{version}"), SUB),
            ViseStatus::ForeignProxy => ("Foreign Proxy".to_string(), PINK),
        };
        let bw = (p.measure(&badge_text, font::CAPTION, false) + 24.).min(220.);
        let br = Rect::new(r.right() - bw - 16., r.y + 12., bw, 28.);
        tag(p, br, &badge_text, badge_color);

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
                "Installed scripts or plugins need VISE. Select Install VISE to use them.".to_string(),
                AMBER,
            ),
            ViseStatus::NotInstalled => (
                "Loads scripts, plugins and stream overrides.".to_string(),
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
                "VISE is paused (xinput1_4.dll.off). Scripts and plugins will not load.".to_string(),
                AMBER,
            ),
            ViseStatus::ForeignProxy => (
                "Another bin\\xinput1_4.dll is present. Install VISE backs it up safely."
                    .to_string(),
                PINK,
            ),
        };
        let sub_color = if sub_color == SUB { MUTED } else { sub_color };
        let sub_fit = fit(p, &sub_text, r.w - 32., font::CAPTION_REG);
        label(
            p,
            &sub_fit,
            r.x + 16.,
            r.y + 56.,
            font::CAPTION_REG,
            sub_color,
        );

        let installing = matches!(
            self.mod_inv.vise,
            ViseStatus::NotInstalled | ViseStatus::ForeignProxy
        );
        let btn_y = r.y + if installing { 80. } else { 68. };
        let mut bx = r.x + 16.;
        match &self.mod_inv.vise {
            ViseStatus::NotInstalled | ViseStatus::ForeignProxy => {
                self.button(
                    p,
                    MOD_VISE_INSTALL,
                    Rect::new(bx, btn_y, 178., BTN_MD),
                    "Install VISE",
                    true,
                );
                bx += 188.;
                self.button(
                    p,
                    MOD_VISE_ZIP,
                    Rect::new(bx, btn_y, 152., BTN_MD),
                    "Import ZIP…",
                    false,
                );
            }
            ViseStatus::Active { .. } | ViseStatus::Paused { .. } => {
                let upd_lbl = match &latest_newer {
                    Some(v) => format!("Update v{v}"),
                    None => "Check for Update".to_string(),
                };
                self.button(
                    p,
                    MOD_VISE_INSTALL,
                    Rect::new(bx, btn_y, 172., BTN_SM),
                    &upd_lbl,
                    false,
                );
                bx += 182.;
                if let Some(prev) = self.mod_inv.vise_rollback_version.clone() {
                    let rb_lbl = format!("Rollback v{prev}");
                    let rb_w = (p.measure(&rb_lbl, font::LABEL, false) + 28.).clamp(138., 190.);
                    self.button(
                        p,
                        MOD_VISE_ROLLBACK,
                        Rect::new(bx, btn_y, rb_w, BTN_SM),
                        &rb_lbl,
                        false,
                    );
                    bx += rb_w + 10.;
                }
                self.button(
                    p,
                    MOD_VISE_ZIP,
                    Rect::new(bx, btn_y, 146., BTN_SM),
                    "Import ZIP…",
                    false,
                );

                // Row 4: Master VISE switch + VISE Trainer Menu (F4) switch (`y + 108..140`)
                let sw_y = r.y + 104.;
                let master_r = Rect::new(r.x + 16., sw_y, 228., 36.);
                let master_on = self.mod_inv.vise_active();
                self.toggle_row(p, MOD_VISE_MASTER, master_r, "VISE Loader", master_on, false);

                if let Some(menu_on) = self.mod_inv.vise_menu_enabled {
                    let menu_r = Rect::new(master_r.right() + 12., sw_y, 270., 36.);
                    self.toggle_row(p, MOD_VISE_MENU, menu_r, "Trainer Menu (F4)", menu_on, false);
                }
            }
        }
    }

    fn paint_mods_action_bar(&mut self, p: &mut Painter, x: f32, y: f32) {
        let top = y + 249.;
        let vise_offered = matches!(
            self.mod_inv.vise,
            ViseStatus::NotInstalled | ViseStatus::ForeignProxy
        );
        self.button(
            p,
            MOD_ADD,
            Rect::new(x + LIST_X, top, 152., BTN_MD),
            "+ Add Mod…",
            !vise_offered,
        );
        self.button(
            p,
            MOD_OPEN_ROOT,
            Rect::new(x + LIST_X + 162., top, 198., BTN_MD),
            "Open Mods Folder",
            false,
        );
        let hint = fit(
            p,
            "Drop .zip, .luau, .asi, .dll or .addon64 files anywhere",
            390.,
            font::CAPTION_REG,
        );
        label(
            p,
            &hint,
            x + LIST_X + 374.,
            top + 25.,
            font::CAPTION_REG,
            MUTED,
        );
    }

    fn paint_mods_filters(&mut self, p: &mut Painter, x: f32, y: f32) {
        let top = y + 300.;
        let widths = [78., 106., 106., 106., 106., 86.];
        let mut fx = x + LIST_X;
        for (i, (&filter, &w)) in ModFilter::ALL.iter().zip(widths.iter()).enumerate() {
            let active = self.mod_filter == filter;
            self.button(
                p,
                MOD_FILTER_BASE + i as u32,
                Rect::new(fx, top, w, BTN_SM),
                filter.label(),
                active,
            );
            fx += w + 10.;
        }
    }

    fn paint_mods_list(&mut self, p: &mut Painter, x: f32, y: f32, bottom: f32) {
        let visible = self.filtered_mod_indices();
        let view = bottom - MODS_LIST_TOP;
        let total = visible.len() as f32 * MODS_ROW_STRIDE;
        self.scroll_max = (total - view).max(0.);

        if std::mem::take(&mut self.reveal)
            && (MOD_ITEM_BASE..MOD_ITEM_END).contains(&self.focus)
        {
            let target_idx = self.mod_index(self.focus);
            if let Some(vis_pos) = visible.iter().position(|&idx| Some(idx) == target_idx) {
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
                "No mods installed yet. Select + Add Mod… to get started."
            } else {
                "No mods match this filter."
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
            let mut top = y + MODS_LIST_TOP - sc;
            for &mod_idx in &visible {
                if top + MODS_ROW_H >= y + MODS_LIST_TOP && top <= y + bottom {
                    self.paint_mod_row(p, x, top, mod_idx);
                }
                top += MODS_ROW_STRIDE;
            }
        }

        self.finish_list(p, clip, sc);
    }

    fn paint_mod_row(&mut self, p: &mut Painter, x: f32, top: f32, mod_idx: usize) {
        let Some(entry) = self.mod_inv.mods.get(mod_idx).cloned() else {
            return;
        };
        let Some(base_id) = self.mod_hit(&entry.id) else {
            return;
        };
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
            RADIUS_MD,
        );
        p.border(
            r,
            if selected { CYAN } else { LINE },
            if selected { 1.5 } else { 1. },
            RADIUS_MD,
            None,
        );

        let title_ink = if entry.enabled { WHITE } else { SUB };
        let name_fit = fit(p, &entry.name, 304., font::BODY);
        label(p, &name_fit, r.x + 16., r.y + 25., font::BODY, title_ink);

        // Colored kind pill
        let pill_c = kind_color(entry.kind);
        let pill_txt = entry.kind.pill();
        let pill_w = (p.measure(pill_txt, font::CAPTION, false) + 20.).min(144.);
        let pill_r = Rect::new(r.x + 330., r.y + 6., pill_w, 26.);
        p.rect(pill_r, RAISED, RADIUS_MD);
        tag(p, pill_r, pill_txt, pill_c);

        let badge = if entry.dual_copy {
            " · Dual Copy"
        } else if entry.shadowed_by.is_some() {
            " · Shadowed"
        } else {
            ""
        };
        let sub_line = format!("{}{} · {}", entry.display_dir, badge, entry.description);
        let sub_fit = fit(p, &sub_line, 474., font::CAPTION_REG);
        label(p, &sub_fit, r.x + 16., r.y + 47., font::CAPTION_REG, MUTED);

        // Strictly disjoint row-select hit on the left 500px
        let select_hit = Rect::new(r.x, r.y, 502., r.h);
        p.hit(base_id, Part::Row, select_hit);
        self.mark(p, base_id, select_hit);

        // Right-side controls (disjoint from select_hit and from each other)
        self.button(
            p,
            reveal_id,
            Rect::new(r.right() - 260., r.y + 15., 80., BTN_SM),
            "Reveal",
            false,
        );

        if !entry.protected {
            self.confirm_button(
                p,
                del_id,
                &Self::mod_deletion(&entry),
                Rect::new(r.right() - 174., r.y + 15., 90., BTN_SM),
                "Delete",
            );
        }

        let tog_hit = Rect::new(r.right() - 78., r.y + 10., 68., BTN_MD);
        self.toggle(p, toggle_id, r.right() - 70., r.y + 15., entry.enabled);
        p.hit(toggle_id, Part::Toggle, tog_hit);
        self.mark(p, toggle_id, tog_hit);
    }

    fn paint_mods_sidebar(&mut self, p: &mut Painter, x: f32, y: f32, bottom: f32) {
        // Card 1: Clean Session (No Mods) + Summary (`y + 92 .. y + 240`, h=148)
        let top_card = Rect::new(x + SIDE_X, y + 92., SIDE_W, 148.);
        boxy(p, top_card, PANEL.with_alpha(238));
        label(
            p,
            "Mod safety",
            top_card.x + 16.,
            top_card.y + 26.,
            font::LABEL,
            WHITE,
        );

        let clean_r = Rect::new(top_card.x + 16., top_card.y + 36., SIDE_W - 32., 44.);
        let clean_on = self.cfg.mods.clean_launch;
        self.toggle_row(
            p,
            MOD_CLEAN_LAUNCH,
            clean_r,
            "Clean Session (No Mods)",
            clean_on,
            clean_on,
        );

        let active_n = self.mod_inv.active_count();
        let conf_n = self.mod_inv.conflicts.len();
        let caption = if clean_on {
            "Skips VISE, mods\\ and bin\\ proxies on launch."
        } else {
            "Turn on to launch without mods for testing."
        };
        let cap_fit = fit(p, caption, SIDE_W - 32., font::CAPTION_REG);
        label(
            p,
            &cap_fit,
            top_card.x + 16.,
            top_card.y + 104.,
            font::CAPTION_REG,
            MUTED,
        );

        let stat_line = format!("Active: {active_n}   ·   Conflicts: {conf_n}");
        label(
            p,
            &stat_line,
            top_card.x + 16.,
            top_card.y + 132.,
            font::LABEL,
            if conf_n == 0 { CYAN } else { AMBER },
        );

        // Card 2: Conflicts (1-click auto-fix) + Selected Mod Inspector
        let mut cursor_y = y + 250.;
        let max_mid_y = y + bottom - 110.;

        let conflicts = self.mod_inv.conflicts.clone();
        for conflict in conflicts.iter().take(2) {
            let color = match conflict.severity {
                ConflictSeverity::Error => PINK,
                ConflictSeverity::Warning => AMBER,
                ConflictSeverity::Info => MOD_TAG,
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
                RADIUS_MD,
            );
            p.border(cr, color.alpha(0.6), 1., RADIUS_MD, None);
            let t_fit = fit(p, &conflict.title, SIDE_W - 32., font::LABEL);
            label(p, &t_fit, cr.x + 16., cr.y + 27., font::LABEL, color);
            let token = font::CAPTION_REG;
            let rows = if has_fix { 1 } else { 2 };
            let detail = wrap_clamped(p, &conflict.detail, SIDE_W - 32., token, rows);
            for (n, line) in detail.iter().enumerate() {
                let baseline = cr.y + 50. + n as f32 * token.line;
                label(p, line, cr.x + 16., baseline, token, MUTED);
            }
            if has_fix && let Some(fix_label) = &conflict.fix_label {
                let fix_id = MOD_CONFLICT_FIX + self.conflict_slots.claim(&conflict_key(conflict));
                self.confirmable(
                    p,
                    fix_id,
                    Rect::new(cr.x + 16., cr.y + 80., SIDE_W - 32., BTN_SM),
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
                let name_fit = fit(p, &sel.name, SIDE_W - 32., font::BODY);
                label(p, &name_fit, ir.x + 16., ir.y + 32., font::BODY, WHITE);
                let meta = format!(
                    "{} · {} · {}",
                    sel.kind.pill(),
                    if sel.enabled { "Enabled" } else { "Disabled" },
                    legacy_cache::readable(sel.size_bytes)
                );
                let meta_fit = fit(p, &meta, SIDE_W - 32., font::LABEL);
                label(
                    p,
                    &meta_fit,
                    ir.x + 16.,
                    ir.y + 58.,
                    font::LABEL,
                    if sel.enabled { MOD_TAG } else { MUTED },
                );
                let loc = format!("Folder: {}  ({})", sel.display_dir, sel.loader);
                let loc_fit = fit(p, &loc, SIDE_W - 32., font::LABEL_REG);
                label(p, &loc_fit, ir.x + 16., ir.y + 84., font::LABEL_REG, MUTED);
                if rem_h >= 168. {
                    p.wrap(
                        &sel.description,
                        ir.x + 16.,
                        ir.y + 114.,
                        SIDE_W - 32.,
                        font::LABEL_REG,
                        SUB,
                    );
                }
                if rem_h >= 240.
                    && let Some(sha) = &sel.sha256_prefix
                {
                    label(
                        p,
                        &format!("SHA-256: {sha}…"),
                        ir.x + 16.,
                        ir.bottom() - 20.,
                        font::LABEL_REG,
                        MUTED,
                    );
                }
            } else {
                label(p, "Mod Inspector", ir.x + 16., ir.y + 32., font::BODY, WHITE);
                p.wrap(
                    "Select a mod to inspect its folder, size, loader, and tips.",
                    ir.x + 16.,
                    ir.y + 64.,
                    SIDE_W - 32.,
                    font::LABEL,
                    SUB,
                );
            }
        }

        // Card 3: Quick Folder Links
        let qf = Rect::new(x + SIDE_X, max_mid_y + 10., SIDE_W, 100.);
        boxy(p, qf, PANEL.with_alpha(230));
        label(
            p,
            "Open folder",
            qf.x + 16.,
            qf.y + 20.,
            font::CAPTION_REG,
            MUTED,
        );
        let dirs = [
            (MOD_DIR_SCRIPTS, "bin\\scripts"),
            (MOD_DIR_PLUGINS, "bin\\plugins"),
            (MOD_DIR_STREAM, "bin\\mods\\stream"),
            (MOD_DIR_ROOT, "mods"),
        ];
        for (i, (id, txt)) in dirs.iter().enumerate() {
            let (col, row) = ((i % 2) as f32, (i / 2) as f32);
            let br = Rect::new(qf.x + 16. + col * 182., qf.y + 28. + row * 34., 174., BTN_SM);
            self.button(p, *id, br, txt, false);
        }
    }

    fn paint_mods_footer(&mut self, p: &mut Painter, x: f32, y: f32) {
        let hint = match self.mode {
            InputMode::Gamepad => "A Toggle  ·  X Remove  ·  Y Add Mod  ·  LB/RB Tabs  ·  B Home",
            InputMode::Keyboard => "Enter/Space Toggle  ·  Arrows Navigate  ·  Esc Home",
            InputMode::Pointer => return,
        };
        let t = fit(p, hint, 1184., font::CAPTION_REG);
        if !self.toast_visible() {
            label(p, &t, x + LIST_X, y + 778., font::CAPTION_REG, MUTED);
        }
    }
}
