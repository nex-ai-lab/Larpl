use super::{
    design::*,
    paint::{boxy, fit, label},
    *,
};

pub(super) const HEADER_BOTTOM: f32 = HEADER_H;
pub(super) const CONTENT_BOTTOM: f32 = 750.;
pub(super) const TOAST_TOP: f32 = 754.;
const TOAST_H: f32 = 42.;
const TOAST_MAX_W: f32 = 1184.;
const NOTICE_H: f32 = 38.;
const NOTICE_GAP: f32 = 4.;
const BANNER_ROWS: usize = 3;
const BANNER_STRIDE: f32 = 38.;
const CONFIRM_WINDOW: Duration = Duration::from_secs(8);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BannerRank {
    Blocker,
    Update,
    Warning,
    Tip,
}

#[derive(Clone)]
pub(crate) struct Banner {
    pub(super) text: String,
    pub(super) buttons: Vec<(u32, &'static str)>,
    pub(super) rank: BannerRank,
}

impl Banner {
    pub(super) fn new(
        rank: BannerRank,
        text: impl Into<String>,
        buttons: &[(u32, &'static str)],
    ) -> Self {
        Self {
            text: text.into(),
            buttons: buttons.to_vec(),
            rank,
        }
    }

    pub(super) fn alert(&self) -> bool {
        matches!(self.rank, BannerRank::Blocker | BannerRank::Warning)
    }

    pub(super) fn is_release_update(&self) -> bool {
        self.rank == BannerRank::Update
    }

    fn rows(&self) -> usize {
        let tall =
            self.is_release_update() || self.buttons.iter().any(|(id, _)| *id == UPDATE_DISMISS);
        if tall { 2 } else { 1 }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ConfigError {
    pub(super) reason: String,
    pub(super) can_restore: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Destructive {
    ClearCache,
    DeleteOldCache,
    DeleteLegacyCache,
    RestoreSaves(PathBuf),
    DeleteMod {
        id: String,
        path: PathBuf,
        name: String,
    },
    DeleteDuplicateMod(PathBuf),
    ResetAchievements,
    RemoveMfgUnlocker,
    RemoveSm86Fg,
    RollBackUpdate,
}

impl Destructive {
    fn effect(&self) -> String {
        match self {
            Self::ClearCache => "clear the shader cache".into(),
            Self::DeleteOldCache | Self::DeleteLegacyCache => "delete the old shader cache".into(),
            Self::RestoreSaves(_) => "replace your saves with this backup".into(),
            Self::DeleteMod { name, .. } => format!("delete {name}"),
            Self::DeleteDuplicateMod(path) => format!(
                "delete the duplicate {}",
                path.file_name().unwrap_or_default().to_string_lossy()
            ),
            Self::ResetAchievements => "reset achievements (a backup is kept)".into(),
            Self::RemoveMfgUnlocker => "remove the MFG Unlocker".into(),
            Self::RemoveSm86Fg => "remove SM86 frame generation".into(),
            Self::RollBackUpdate => "roll back the last update and its settings".into(),
        }
    }

    pub(super) fn deleted_mod_path(&self) -> Option<PathBuf> {
        match self {
            Self::DeleteMod { path, .. } | Self::DeleteDuplicateMod(path) => Some(path.clone()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct PendingConfirm {
    action: Destructive,
    pub(super) armed: Instant,
}

impl PendingConfirm {
    pub(super) fn new(action: Destructive) -> Self {
        Self {
            action,
            armed: Instant::now(),
        }
    }

    pub(super) fn action(&self) -> &Destructive {
        &self.action
    }

    fn expired(&self) -> bool {
        self.armed.elapsed() > CONFIRM_WINDOW
    }
}

pub(super) fn confirm_dwell() -> Duration {
    #[cfg(windows)]
    let millis =
        unsafe { windows::Win32::UI::Input::KeyboardAndMouse::GetDoubleClickTime() }.max(600);
    #[cfg(not(windows))]
    let millis = 600u32;
    Duration::from_millis(millis.into())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ContentView {
    pub(super) x: f32,
    pub(super) y: f32,
    pub(super) scale: f32,
    pub(super) list_inset: f32,
}

fn notice_top(page: Page) -> f32 {
    match page {
        Page::Setup(_) => 12.,
        Page::NativeSetup => 8.,
        _ => HEADER_BOTTOM + 4.,
    }
}

fn content_top(page: Page) -> f32 {
    match page {
        Page::Setup(_) => 92.,
        Page::NativeSetup => 8.,
        _ => HEADER_BOTTOM + 8.,
    }
}

pub(super) fn content_view(page: Page, notices: usize, x: f32, y: f32) -> ContentView {
    let top = content_top(page);
    let bar_bottom = notice_top(page) + notices as f32 * (NOTICE_H + NOTICE_GAP) + 4.;
    if notices == 0 || bar_bottom <= top {
        return ContentView {
            x,
            y,
            scale: 1.,
            list_inset: 0.,
        };
    }
    if page.list() || page == Page::Mods {
        let list_inset = bar_bottom - top;
        return ContentView {
            x,
            y: y + list_inset,
            scale: 1.,
            list_inset,
        };
    }
    let scale = (CONTENT_BOTTOM - bar_bottom) / (CONTENT_BOTTOM - top);
    ContentView {
        x: (x + 640.) / scale - 640.,
        y: (y + bar_bottom) / scale - top,
        scale,
        list_inset: 0.,
    }
}

impl AppState {
    pub(super) fn armed(&self, action: &Destructive) -> bool {
        self.confirm
            .as_ref()
            .is_some_and(|pending| pending.action == *action && !pending.expired())
    }

    pub(super) fn mod_deletion(entry: &mods::ModEntry) -> Destructive {
        Destructive::DeleteMod {
            id: entry.id.clone(),
            path: entry.path.clone(),
            name: entry.name.clone(),
        }
    }

    pub(super) fn destructive_action(&self, id: u32) -> Option<Destructive> {
        Some(match id {
            CACHE_CLEAR => Destructive::ClearCache,
            OLD_CACHE => Destructive::DeleteOldCache,
            CLEAN => Destructive::DeleteLegacyCache,
            ACH_RESET => Destructive::ResetAchievements,
            MFG_REMOVE => Destructive::RemoveMfgUnlocker,
            SM86_REMOVE => Destructive::RemoveSm86Fg,
            UPDATE_ROLLBACK => Destructive::RollBackUpdate,
            BACKUP..900 => {
                Destructive::RestoreSaves(self.backups.get((id - BACKUP) as usize)?.clone())
            }
            MOD_ITEM_BASE..MOD_ITEM_END if (id - MOD_ITEM_BASE) % 4 == 3 => {
                Self::mod_deletion(&self.mod_inv.mods[self.mod_index(id)?])
            }
            MOD_CONFLICT_FIX..MOD_CONFLICT_END => {
                let fix = self.conflict_for(id)?.fix.as_ref()?;
                Destructive::DeleteDuplicateMod(fix.deletes(&self.root)?)
            }
            GUARD..CRASH => {
                let (guard, fix) = ((id - GUARD) / 4, (id - GUARD) % 4);
                match &self
                    .guardrails
                    .get(guard as usize)?
                    .fixes
                    .get(fix as usize)?
                    .action
                {
                    frontier::GuardrailFixAction::ModConflictFix(fix) => {
                        Destructive::DeleteDuplicateMod(fix.deletes(&self.root)?)
                    }
                    _ => return None,
                }
            }
            CRASH..SAVE_SOURCE => match self.crash_fixes().get((id - CRASH) as usize)? {
                Fix::ClearCache => Destructive::ClearCache,
                _ => return None,
            },
            _ => return None,
        })
    }

    pub(super) fn ensure_allowed(&self, action: &Destructive) -> Result<()> {
        match action {
            Destructive::DeleteLegacyCache => return self.ensure_legacy_cleanup_allowed(),
            Destructive::RemoveSm86Fg => return self.ensure_sm86_allowed(),
            Destructive::RemoveMfgUnlocker => {
                ensure!(!self.busy(), "Wait for the current operation");
                ensure!(
                    self.mfg_controls_visible(),
                    "MFG Unlocker setup is unavailable"
                );
                return self.require_settings_writer();
            }
            Destructive::RollBackUpdate => {
                self.ensure_update_allowed()?;
                ensure!(
                    updater::available_rollback(&self.root).is_some(),
                    "No previous update backup available"
                );
                return Ok(());
            }
            _ => {}
        }
        ensure!(self.writable(), "Read only");
        match action {
            Destructive::ClearCache => self.carry_settled()?,
            Destructive::DeleteOldCache => {
                self.carry_settled()?;
                self.old_cache().context("No old shader cache found")?;
            }
            Destructive::ResetAchievements => return launch::ensure_idle(&self.root),
            Destructive::DeleteMod { .. } | Destructive::DeleteDuplicateMod(_) => return Ok(()),
            _ => {}
        }
        ensure!(self.task.is_none(), "Wait for the current operation");
        Ok(())
    }

    pub(super) fn confirmed(&mut self, action: Destructive) -> bool {
        let (verb, cancel) = match self.mode {
            InputMode::Pointer => ("Click", "Esc"),
            InputMode::Keyboard => ("Press", "Esc"),
            InputMode::Gamepad => ("Press", "B"),
        };
        if self.armed(&action) {
            let early = self
                .confirm
                .as_ref()
                .is_some_and(|pending| pending.armed.elapsed() < confirm_dwell());
            if !early {
                self.confirm = None;
                self.until = 0.;
                return true;
            }
            self.toast(
                format!(
                    "Wait a moment, then {} again to confirm",
                    verb.to_lowercase()
                ),
                None,
            );
            return false;
        }
        self.toast(
            format!("{verb} again to {} · {cancel} cancels", action.effect()),
            None,
        );
        self.until = self.now() + CONFIRM_WINDOW.as_secs_f64();
        self.confirm = Some(PendingConfirm::new(action));
        false
    }

    pub(super) fn cancel_confirm(&mut self) -> bool {
        let canceled = self.confirm.take().is_some();
        if canceled {
            self.toast("Canceled · nothing was changed".into(), None);
        }
        canceled
    }

    pub(super) fn disarm_other(&mut self, next: Option<&Destructive>) {
        let other = self
            .confirm
            .as_ref()
            .is_some_and(|pending| Some(&pending.action) != next);
        if other {
            self.confirm = None;
            self.until = 0.;
        }
    }

    pub(super) fn expire_confirm(&mut self) {
        if self.confirm.as_ref().is_some_and(PendingConfirm::expired) {
            self.confirm = None;
        }
    }

    pub(super) fn confirm_button(
        &mut self,
        p: &mut Painter,
        id: u32,
        action: &Destructive,
        r: Rect,
        text: &str,
    ) {
        let armed = self.armed(action);
        let text = if armed {
            ["Click again to confirm", "Confirm?"]
                .into_iter()
                .find(|text| p.measure(text, font::LABEL, false) <= r.w - 16.)
                .unwrap_or("Sure?")
        } else {
            text
        };
        self.styled_button(p, id, r, text, paint::ButtonStyle::Danger { armed });
    }

    pub(super) fn confirmable(
        &mut self,
        p: &mut Painter,
        id: u32,
        r: Rect,
        text: &str,
        active: bool,
    ) {
        match self.destructive_action(id) {
            Some(action) => self.confirm_button(p, id, &action, r, text),
            _ => self.button(p, id, r, text, active),
        }
    }

    pub(super) fn ensure_config_readable(&self) -> Result<()> {
        ensure!(
            self.config_error.is_none(),
            "Fix lmb.toml or restore the last good copy first"
        );
        Ok(())
    }

    pub(super) fn set_config_error(&mut self, error: &anyhow::Error) {
        let reason = format!("{error:#}");
        self.log(&format!("lmb.toml could not be read: {reason}"));
        self.config_error = Some(ConfigError {
            reason,
            can_restore: self.settings_unlocked() && store::has_last_good(&self.root),
        });
    }

    pub(super) fn restore_last_good(&mut self) -> Result<()> {
        ensure!(self.settings_unlocked(), "Read only");
        store::restore_last_good(&self.root)?;
        if self.reload_cfg() {
            self.toast(
                "Restored the last good lmb.toml · the broken copy is in settings-backup".into(),
                None,
            );
        }
        Ok(())
    }

    pub(super) fn settings_locked_by_setup(&self) -> bool {
        self.native_backend.is_some() && !self.live()
    }

    pub(crate) fn notices(&self) -> Vec<Banner> {
        let mut out = Vec::new();
        if let Some(error) = &self.config_error {
            let mut buttons = vec![(LMB_FILE, "Open File")];
            if error.can_restore {
                buttons.push((CONFIG_RESTORE, "Restore Last Good"));
            }
            out.push(Banner::new(
                BannerRank::Blocker,
                format!("Could not read lmb.toml · {}", error.reason),
                &buttons,
            ));
        }
        if let Some(error) = &self.save_error {
            out.push(Banner::new(
                BannerRank::Blocker,
                error,
                &[(SAVE_ERROR_DISMISS, "Dismiss")],
            ));
        }
        if self.external {
            out.push(Banner::new(
                BannerRank::Warning,
                "lmb.toml changed outside the launcher",
                &[(EXT_RELOAD, "Reload"), (EXT_KEEP, "Keep Mine")],
            ));
        }
        if self.settings_locked_by_setup()
            && !matches!(
                self.page,
                Page::Home | Page::NativeSetup | Page::Setup(_) | Page::Launching | Page::Crash
            )
        {
            let text = if self.native_setup.scanning || self.native_setup.running {
                "Settings are locked while Native Setup checks your install"
            } else {
                "Settings are locked until Native Setup verifies your install"
            };
            out.push(Banner::new(
                BannerRank::Warning,
                text,
                &[(OPEN_NATIVE_SETUP, "Open Native Setup")],
            ));
        }
        if self.game_running || self.launch.is_some() {
            out.push(Banner::new(
                BannerRank::Tip,
                "Game is running · Edit settings in F10 (changes reload automatically when you exit)",
                &[],
            ));
        }
        out
    }

    pub(super) fn paint_notices(&mut self, p: &mut Painter, notices: &[Banner], x: f32, y: f32) {
        let top = y + notice_top(self.page);
        for (row, notice) in notices.iter().enumerate() {
            let offset = row as f32 * (NOTICE_H + NOTICE_GAP);
            self.banner_strip(p, Rect::new(x + 48., top + offset, 1184., NOTICE_H), notice);
        }
    }

    pub(super) fn banner_pages(&self) -> Vec<Vec<Banner>> {
        let mut pages: Vec<Vec<Banner>> = Vec::new();
        let mut used = BANNER_ROWS;
        for banner in self.banners() {
            if used + banner.rows() > BANNER_ROWS {
                pages.push(Vec::new());
                used = 0;
            }
            used += banner.rows();
            if let Some(page) = pages.last_mut() {
                page.push(banner);
            }
        }
        pages
    }

    pub(super) fn paint_home_banners(&mut self, p: &mut Painter, x: f32, y: f32) {
        let pages = self.banner_pages();
        if self.banner_page >= pages.len() {
            self.banner_page = 0;
        }
        let Some(shown) = pages.get(self.banner_page) else {
            return;
        };
        let mut top = y + HEADER_BOTTOM + 8.;
        for banner in shown {
            let height = banner.rows() as f32 * BANNER_STRIDE;
            self.banner_strip(p, Rect::new(x + 640., top, 592., height - 4.), banner);
            top += height;
        }
        let hidden = pages.iter().map(Vec::len).sum::<usize>() - shown.len();
        if hidden > 0 {
            let r = Rect::new(x + 1112., y + 203., 120., BTN_SM);
            self.button(p, BANNER_MORE, r, &format!("+{hidden} more"), false);
        }
    }

    pub(super) fn toast_visible(&self) -> bool {
        !self.smart_offer && (self.now() < self.until || self.task.is_some())
    }

    pub(super) fn dismiss_toast(&mut self) {
        if self.task.is_none() {
            self.until = 0.;
        }
    }

    pub(super) fn cancel_update(&mut self) -> bool {
        self.task
            .as_ref()
            .and_then(|task| task.cancel.as_ref())
            .is_some_and(updater::CancelToken::cancel)
    }

    pub(super) fn paint_toast(&mut self, p: &mut Painter, x: f32, y: f32) {
        if self.now() >= self.until {
            self.until = 0.;
        }
        if !self.toast_visible() {
            return;
        }
        let mut progress = None;
        let mut action = None;
        let message = match &self.task {
            Some(task) => {
                let cancelable = task
                    .cancel
                    .as_ref()
                    .is_some_and(updater::CancelToken::can_cancel);
                if cancelable && !task.canceling() {
                    action = Some((UPDATE_CANCEL, "Cancel"));
                }
                let summary = task.update_progress.as_ref().map(|update| {
                    let snapshot = update.lock().map(|g| g.clone()).unwrap_or_default();
                    progress = Some(snapshot.fraction());
                    snapshot.summary()
                });
                match (summary, task.progress.load(Ordering::Relaxed)) {
                    _ if task.canceling() => {
                        progress = None;
                        "Canceling…".into()
                    }
                    (Some(summary), _) if !summary.is_empty() => summary,
                    (None, done) if done > 0 => format!("{} · {done}", task.label),
                    _ => format!("{}…", task.label),
                }
            }
            None => {
                if self.undo.is_some() {
                    action = Some((UNDO, "Undo"));
                }
                self.message.clone()
            }
        };
        let action_w = if action.is_some() { 108. } else { 0. };
        let wanted = p.measure(&message, font::LABEL, false) + 35. + action_w;
        let w = wanted.clamp(if progress.is_some() { 620. } else { 360. }, TOAST_MAX_W);
        let off = self.spring(901, 45., 0., SPRING_TOAST);
        let r = Rect::new(x + 640. - w * 0.5, y + TOAST_TOP + off.max(0.), w, TOAST_H);
        boxy(p, r, INFO);
        p.hit(TOAST, Part::Button, r);
        let text = fit(p, &message, w - 34. - action_w, font::LABEL);
        let baseline = r.y + if progress.is_some() { 23. } else { 27. };
        label(p, &text, r.x + 17., baseline, font::LABEL, WHITE);
        if let Some(fraction) = progress {
            let bar = Rect::new(r.x + 17., r.bottom() - 10., w - 34. - action_w, 5.);
            self.paint_progress(p, bar, fraction);
        }
        if let Some((id, text)) = action {
            let button = Rect::new(r.right() - 104., r.y + 6., 98., BTN_SM);
            self.button(p, id, button, text, id == UNDO);
        }
    }

    fn paint_progress(&mut self, p: &mut Painter, bar: Rect, fraction: Option<f32>) {
        p.rect(bar, LINE, ROUND);
        let fill = match fraction {
            Some(done) => Rect::new(bar.x, bar.y, (bar.w * done).max(8.), bar.h),
            None => {
                let phase = if self.reduced() {
                    0.35
                } else {
                    self.animate = true;
                    (self.now() * 0.6).fract() as f32
                };
                let w = bar.w * 0.25;
                Rect::new(bar.x + (bar.w - w) * phase, bar.y, w, bar.h)
            }
        };
        p.rect(fill, CYAN, ROUND);
    }
}
