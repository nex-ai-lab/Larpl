use larp_ui::blur::ui_scale;
use larp_ui::hits::{HitMap, MAX_HITS, Part};
use larp_ui::primitives::{FramePacket, MAX_OUTPUT_DIM, OutputSpec, PacketError, Stamp};
use larp_ui::text::TextSystem;
use larp_ui::theme::{SPRING_FOCUS, SPRING_SHEET, SPRING_SNAP, SPRING_TOAST};
use larp_ui::views::Painter;

use crate::achievements::{
    ACHIEVEMENT_TOAST_FADE_S, ACHIEVEMENT_TOAST_HOLD_S, ACHIEVEMENT_TOAST_QUEUE_CAP,
    AchievementFilter, AchievementNotice, AchievementSettingsView, AchievementsSnapshot,
    MAX_ACHIEVEMENTS,
};
use crate::anim::Anim;
use crate::bundle;
use crate::host::{DisplayInfo, GamePauseState, HostError, OverlayHost, SAVED_PRESET_SLOTS, ToastKind};
use crate::line::Line;
use crate::input::{Action, BACKSPACE, Device, Dir, InputController, InputEvent, InputKind, Replays, RouteCtx, Routed};
use crate::paint::{self, ROW_H, View};
use crate::prewarm::{Prewarm, PrewarmReport};
use crate::restart::{PendingSet, RestartTracker};
use crate::settings::{
    Control, IdSet, Rows, SETTING_COUNT, SettingId, Settings, Tab, When, row_disabled_reason, value,
};
use crate::telemetry::{FrameSample, PerfStatus, SPARK_FRAMES, Telemetry};
use crate::truth::{Feature, PipelineBase, Truth};

pub const HINT_SECONDS: f64 = 4.0;
pub const UNDO_SECONDS: f64 = 5.0;
pub const UNDONE_SECONDS: f64 = 2.5;
pub const FLASH_DECAY_S: f64 = 0.35;
pub const FLASH_CUTOFF_S: f64 = 1.2;
pub const FAILED_SECONDS: f64 = 4.0;
pub const DELTA_SETTLE_S: f64 = 1.0;
const HIT_HISTORY: usize = 3;
const UNDO_MAX: usize = Feature::ALL.len();

pub mod node {
    pub const SCRIM: u32 = 1;
    pub const SHEET: u32 = 2;
    pub const MODE_SIMPLE: u32 = 3;
    pub const MODE_ADVANCED: u32 = 4;
    pub const TAB_BASE: u32 = 10;
    pub const ROW_BASE: u32 = 300;
    pub const FIX: u32 = 200;
    pub const LATER: u32 = 201;
    pub const UNDO: u32 = 202;
    pub const EXPORT: u32 = 203;
    pub const BUG_BUNDLE: u32 = 204;
    pub const EXIT_GAME: u32 = 205;
    pub const ACH_FILTER_ALL: u32 = 220;
    pub const ACH_FILTER_UNLOCKED: u32 = 221;
    pub const ACH_FILTER_LOCKED: u32 = 222;
    pub const ACH_CTRL_TOASTS: u32 = 224;
    pub const ACH_CTRL_SOUND: u32 = 225;
    pub const ACH_CTRL_VOLUME: u32 = 226;
    pub const ACH_CTRL_POSITION: u32 = 227;
    pub const ACH_CTRL_SECRETS: u32 = 228;
    pub const ACH_CTRL_TEST_TOAST: u32 = 229;
    pub const ACH_ROW_BASE: u32 = 1000;
}

const ACH_CTRL_COUNT: usize = 6;

const _: () = assert!(node::ACH_CTRL_TEST_TOAST < node::ROW_BASE);
const _: () = assert!(node::ROW_BASE + SETTING_COUNT as u32 <= node::ACH_ROW_BASE);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SheetState {
    Closed,
    Open,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HudMode {
    Off,
    Compact,
    Expanded,
}

impl HudMode {
    pub fn from_value(v: u16) -> Self {
        match v {
            value::HUD_COMPACT => HudMode::Compact,
            value::HUD_EXPANDED => HudMode::Expanded,
            _ => HudMode::Off,
        }
    }

    pub fn value(self) -> u16 {
        match self {
            HudMode::Off => value::HUD_OFF,
            HudMode::Compact => value::HUD_COMPACT,
            HudMode::Expanded => value::HUD_EXPANDED,
        }
    }

    pub fn next(self) -> Self {
        match self {
            HudMode::Off => HudMode::Compact,
            HudMode::Compact => HudMode::Expanded,
            HudMode::Expanded => HudMode::Off,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastState {
    Hidden,
    Visible,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Simple,
    Advanced,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Toast {
    pub kind: ToastKind,
    until: f64,
    anim: Anim,
}

impl Toast {
    fn new(t: f64) -> Self {
        Self {
            kind: ToastKind::BootHint,
            until: f64::NEG_INFINITY,
            anim: Anim::unit(0.0, SPRING_TOAST, t),
        }
    }

    fn show(&mut self, kind: ToastKind, t: f64, seconds: f64) {
        self.kind = kind;
        self.until = t + seconds;
        self.anim.set(1.0, t, false);
    }

    fn dismiss(&mut self, t: f64) {
        self.until = self.until.min(t);
        self.anim.set(0.0, t, false);
    }

    fn tick(&mut self, t: f64) {
        if t >= self.until && self.anim.target() != 0.0 {
            self.anim.set(0.0, self.until, false);
        }
    }

    pub fn shown(&self, t: f64) -> bool {
        t < self.until
    }

    pub fn level(&self, t: f64) -> f32 {
        self.anim.value(t).clamp(0.0, 1.0)
    }

    fn active(&self, t: f64) -> bool {
        self.shown(t) || !self.anim.resting_at(0.0, t)
    }
}

#[derive(Clone, Copy, Debug)]
struct AchToastQueue {
    items: [Option<AchievementNotice>; ACHIEVEMENT_TOAST_QUEUE_CAP],
    head: usize,
    len: usize,
}

impl Default for AchToastQueue {
    fn default() -> Self {
        Self {
            items: [None; ACHIEVEMENT_TOAST_QUEUE_CAP],
            head: 0,
            len: 0,
        }
    }
}

impl AchToastQueue {
    fn push(&mut self, notice: AchievementNotice) {
        if self.len == ACHIEVEMENT_TOAST_QUEUE_CAP {
            self.head = (self.head + 1) % ACHIEVEMENT_TOAST_QUEUE_CAP;
            self.len -= 1;
        }
        let tail = (self.head + self.len) % ACHIEVEMENT_TOAST_QUEUE_CAP;
        self.items[tail] = Some(notice);
        self.len += 1;
    }

    fn pop(&mut self) -> Option<AchievementNotice> {
        if self.len == 0 {
            return None;
        }
        let item = self.items[self.head].take();
        self.head = (self.head + 1) % ACHIEVEMENT_TOAST_QUEUE_CAP;
        self.len -= 1;
        item
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy, Debug)]
struct AchToastState {
    current: Option<AchievementNotice>,
    until: f64,
    fade_until: f64,
    anim: Anim,
    queue: AchToastQueue,
}

impl AchToastState {
    fn new(t: f64) -> Self {
        Self {
            current: None,
            until: f64::NEG_INFINITY,
            fade_until: f64::NEG_INFINITY,
            anim: Anim::unit(0.0, SPRING_TOAST, t),
            queue: AchToastQueue::default(),
        }
    }

    fn push(&mut self, notice: AchievementNotice) {
        self.queue.push(notice);
    }

    fn tick(&mut self, t: f64, reduce_motion: bool, host: &mut dyn OverlayHost) {
        if self.current.is_some() {
            if t >= self.until && self.anim.target() != 0.0 {
                self.anim.set(0.0, self.until, reduce_motion);
            }
            if (reduce_motion && t >= self.until)
                || (t >= self.fade_until && self.anim.resting_at(0.0, t))
            {
                self.current = None;
            }
        }
        if self.current.is_none()
            && let Some(next) = self.queue.pop()
        {
            self.current = Some(next);
            self.until = t + ACHIEVEMENT_TOAST_HOLD_S;
            self.fade_until = self.until + ACHIEVEMENT_TOAST_FADE_S;
            self.anim.set(1.0, t, reduce_motion);
            host.trigger_toast(ToastKind::Achievement(next));
        }
    }

    fn level(&self, t: f64) -> f32 {
        if self.current.is_some() {
            self.anim.value(t).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    fn active(&self, t: f64) -> bool {
        self.current.is_some() || !self.queue.is_empty() || !self.anim.resting_at(0.0, t)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UndoRecord {
    changes: [(u8, u16, u16); UNDO_MAX],
    len: usize,
}

impl UndoRecord {
    fn push(&mut self, id: SettingId, old: u16, new: u16) {
        if self.len < UNDO_MAX {
            self.changes[self.len] = (id as u8, old, new);
            self.len += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, i: usize) -> Option<(SettingId, u16, u16)> {
        (i < self.len).then(|| {
            let (id, old, new) = self.changes[i];
            (SettingId::ALL[id as usize], old, new)
        })
    }
}

fn check_spec(spec: OutputSpec) -> Result<(), PacketError> {
    if spec.width == 0 || spec.height == 0 {
        return Err(PacketError::ZeroOutput);
    }
    if spec.width > MAX_OUTPUT_DIM || spec.height > MAX_OUTPUT_DIM {
        return Err(PacketError::OutputTooLarge {
            width: spec.width,
            height: spec.height,
        });
    }
    Ok(())
}

#[derive(Clone)]
pub struct OverlayShell {
    settings: Settings,
    effective: [When; SETTING_COUNT],
    restart: RestartTracker,
    input: InputController,
    telemetry: Telemetry,
    status: PerfStatus,
    display: DisplayInfo,
    pause: GamePauseState,
    now: f64,
    sheet_open: bool,
    exit_confirm: bool,
    sheet: Anim,
    hud_hidden: bool,
    hud_vis: Anim,
    hud_morph: Anim,
    view_mode: ViewMode,
    mode: Anim,
    tab: Tab,
    tab_pos: Anim,
    focus: usize,
    focus_y: Anim,
    hint: Toast,
    notice: Toast,
    hint_shown: bool,
    storage_warning_pending: bool,
    undo: Option<UndoRecord>,
    fixed: UndoRecord,
    pipeline: Option<PipelineBase>,
    truth: std::cell::Cell<Option<(Settings, Truth)>>,
    query: Line<32>,
    typing: bool,
    found: Option<Rows>,
    flash: [f64; SETTING_COUNT],
    hits: [HitMap; HIT_HISTORY],
    hit_layout: [u64; HIT_HISTORY],
    next_hits: usize,
    latest_hits: usize,
    layout: u64,
    last_spec: Option<OutputSpec>,
    presented: Option<Presented>,
    hover: Option<usize>,
    focus_visible: bool,
    fps_base: Option<(f32, f64)>,
    locked: IdSet,
    lock_reasons: [Option<crate::host::LockReason>; crate::settings::SETTING_COUNT],
    saved_presets: [Option<Line<32>>; SAVED_PRESET_SLOTS],
    custom_labels: [Option<Line<32>>; SETTING_COUNT],
    clamped: IdSet,
    held: [Option<&'static str>; SETTING_COUNT],
    running_bvh: Option<&'static str>,
    bundle_since: Option<f64>,
    prewarm: Prewarm,
    prewarm_only: bool,
    ach_toast: AchToastState,
    achievements: AchievementsSnapshot,
    ach_filter: AchievementFilter,
    ach_scroll_px: f32,
    ach_scroll_manual: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Presented {
    stamp: Stamp,
    drawn_mask: u32,
}

impl OverlayShell {
    pub fn new(boot: Settings, display: DisplayInfo, t: f64) -> Self {
        let hud = HudMode::from_value(boot.get(SettingId::PerfHud));
        let on = |b: bool| if b { 1.0 } else { 0.0 };
        Self {
            settings: boot,
            effective: SettingId::ALL.map(|id| id.spec().when),
            restart: RestartTracker::new(boot),
            input: InputController::new(),
            telemetry: Telemetry::new(),
            status: PerfStatus::default(),
            display,
            pause: GamePauseState::Playing,
            now: t,
            sheet_open: false,
            exit_confirm: false,
            sheet: Anim::unit(0.0, SPRING_SHEET, t),
            hud_hidden: false,
            hud_vis: Anim::unit(on(hud != HudMode::Off), SPRING_SHEET, t),
            hud_morph: Anim::unit(on(hud == HudMode::Expanded), SPRING_SHEET, t),
            view_mode: ViewMode::Simple,
            mode: Anim::unit(0.0, SPRING_SNAP, t),
            tab: Tab::Graphics,
            tab_pos: Anim::unit(0.0, SPRING_FOCUS, t),
            focus: 0,
            focus_y: Anim::px(0.0, SPRING_FOCUS, t),
            hint: Toast::new(t),
            notice: Toast::new(t),
            hint_shown: false,
            storage_warning_pending: false,
            undo: None,
            fixed: UndoRecord::default(),
            pipeline: None,
            truth: std::cell::Cell::new(None),
            query: Line::new(),
            typing: false,
            found: None,
            flash: [f64::NEG_INFINITY; SETTING_COUNT],
            hits: std::array::from_fn(|_| HitMap::with_capacity(MAX_HITS)),
            hit_layout: [0; HIT_HISTORY],
            next_hits: 0,
            latest_hits: 0,
            layout: 1,
            last_spec: None,
            presented: None,
            hover: None,
            focus_visible: true,
            fps_base: None,
            locked: IdSet::default(),
            lock_reasons: [None; crate::settings::SETTING_COUNT],
            saved_presets: [None; SAVED_PRESET_SLOTS],
            custom_labels: [None; SETTING_COUNT],
            clamped: IdSet::default(),
            held: [None; SETTING_COUNT],
            running_bvh: None,
            bundle_since: None,
            prewarm: Prewarm::new(t),
            prewarm_only: false,
            ach_toast: AchToastState::new(t),
            achievements: AchievementsSnapshot::default(),
            ach_filter: AchievementFilter::All,
            ach_scroll_px: 0.0,
            ach_scroll_manual: false,
        }
    }

    pub fn queue_storage_warning(&mut self) {
        self.storage_warning_pending = true;
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn running_settings(&self, host: &dyn OverlayHost) -> Settings {
        self.restart.running(host.snapshot().unwrap_or(self.settings), |id| self.effective(id))
    }

    /// Takes each row's restart timing from the host instead of the catalog.
    pub fn adopt_timing(&mut self, host: &dyn OverlayHost) {
        self.effective = SettingId::ALL.map(|id| host.timing(id));
        if let Some(snap) = host.achievements_snapshot() {
            self.achievements = snap;
        }
    }

    /// Opens the sheet directly onto the Achievements tab when enabled.
    pub fn open_achievements_tab(&mut self, t: f64, host: &dyn OverlayHost) {
        let t = t.max(self.now);
        self.focus_visible = true;
        self.sync_host(t, host);
        if !self.achievements_enabled() {
            return;
        }
        self.open_sheet(t);
        if self.sheet_open {
            self.set_tab(Tab::Achievements, t);
            self.tab_pos.set(Tab::Achievements.index() as f32, t, true);
        }
    }

    pub fn achievements_enabled(&self) -> bool {
        self.achievements.settings.enabled
    }

    pub fn achievement_filter(&self) -> AchievementFilter {
        self.ach_filter
    }

    pub fn achievement_toast(&self) -> Option<AchievementNotice> {
        self.ach_toast.current
    }

    pub fn push_achievement_toast(&mut self, notice: AchievementNotice, t: f64) {
        let t = t.max(self.now);
        self.now = t;
        self.ach_toast.push(notice);
    }

    /// Closes the sheet without touching any setting.
    pub fn close(&mut self, t: f64) {
        self.close_sheet(t.max(self.now));
    }

    /// Hands every held key, button and pointer press back to the game.
    pub fn release_input(&mut self) -> Replays {
        self.hover = None;
        self.input.release_all()
    }

    pub fn effective(&self, id: SettingId) -> When {
        self.effective[id.index()]
    }

    pub fn sheet_state(&self) -> SheetState {
        if self.sheet_open {
            SheetState::Open
        } else {
            SheetState::Closed
        }
    }

    pub fn hud_mode(&self) -> HudMode {
        HudMode::from_value(self.live(SettingId::PerfHud))
    }

    fn live(&self, id: SettingId) -> u16 {
        self.restart.applied().get(id)
    }

    pub fn toast_state(&self) -> ToastState {
        if self.hint.active(self.now)
            || self.notice.active(self.now)
            || self.ach_toast.active(self.now)
        {
            ToastState::Visible
        } else {
            ToastState::Hidden
        }
    }

    pub fn view_mode(&self) -> ViewMode {
        self.view_mode
    }

    pub fn tab(&self) -> Tab {
        self.tab
    }

    pub fn pause_state(&self) -> GamePauseState {
        self.pause
    }

    pub fn device(&self) -> Device {
        match self.live(SettingId::Prompts) {
            value::PROMPTS_XBOX => Device::Xbox,
            value::PROMPTS_PLAYSTATION => Device::PlayStation,
            value::PROMPTS_KEYBOARD => Device::Keyboard,
            _ => self.input.device(),
        }
    }

    pub fn now(&self) -> f64 {
        self.now
    }

    pub fn rows(&self) -> Rows {
        match self.found {
            Some(rows) => rows,
            None => Rows::for_view(self.tab, self.view_mode == ViewMode::Advanced, self.settings.is_on(SettingId::RawTweaks)),
        }
    }

    pub fn focused(&self) -> Option<SettingId> {
        self.rows().as_slice().get(self.focus).copied()
    }

    pub fn truth(&self) -> Truth {
        let Some(base) = &self.pipeline else {
            return Truth::default();
        };
        if let Some((at, truth)) = self.truth.get()
            && at == self.settings
        {
            return truth;
        }
        let truth = Truth::resolve(&self.settings, base, &self.locked);
        self.truth.set(Some((self.settings, truth)));
        truth
    }

    pub fn pending_restart(&self) -> PendingSet {
        self.restart.pending(&self.settings)
    }

    pub fn restart_banner_visible(&self) -> bool {
        self.restart
            .banner_visible(self.pending_restart(), &self.settings)
    }

    pub fn undo_available(&self) -> bool {
        self.sheet_open
            && self.undo.is_some()
            && self.notice.kind == ToastKind::AutoFixed
            && self.notice.shown(self.now)
    }

    pub fn hint_visible(&self) -> bool {
        self.hint.shown(self.now)
    }

    pub fn hit_map(&self) -> &HitMap {
        &self.hits[self.latest_hits]
    }

    pub fn perf_status(&self) -> &PerfStatus {
        &self.status
    }

    pub fn telemetry(&self) -> &Telemetry {
        &self.telemetry
    }

    pub fn clear_telemetry(&mut self) {
        self.telemetry.clear();
    }

    pub fn push_frame_sample(&mut self, sample: FrameSample) {
        self.telemetry.push_frame_sample(sample);
    }

    pub fn set_perf_status(&mut self, status: PerfStatus) {
        self.status = status;
    }

    pub fn display_info(&self) -> DisplayInfo {
        self.display
    }

    pub fn set_display_info(&mut self, display: DisplayInfo) {
        if display != self.display {
            self.display = display;
            self.relayout();
        }
    }

    pub fn presented(&mut self, stamp: Stamp, drawn_mask: u32) {
        self.presented = Some(Presented { stamp, drawn_mask });
    }

    pub fn input(&self) -> &InputController {
        &self.input
    }

    pub fn resized(&mut self) {
        self.input.reset_held();
        self.relayout();
    }

    fn relayout(&mut self) {
        self.layout += 1;
        self.hover = None;
    }

    fn reduce_motion(&self) -> bool {
        self.live(SettingId::ReduceMotion) == value::ON
    }

    fn ctx(&self) -> RouteCtx {
        RouteCtx {
            sheet_open: self.sheet_open,
            pause: self.pause,
            searching: self.typing,
        }
    }

    pub fn accepts_pointer(&self, kind: InputKind) -> bool {
        self.sheet_open || matches!(kind, InputKind::PointerButton { down: false, .. })
    }

    pub fn handle(&mut self, ev: InputEvent, host: &mut dyn OverlayHost) -> Routed {
        let t = ev.t.max(self.now);
        let ctx = self.ctx();
        let (routed, actions) = self.input.route(ev, ctx);
        if ev.kind == InputKind::FocusLost {
            self.close_sheet(t);
        }
        for a in actions.as_slice() {
            self.apply(*a, t, host);
        }
        routed
    }

    pub fn tick(&mut self, t: f64, host: &mut dyn OverlayHost) -> Replays {
        let t = t.max(self.now);
        self.now = t;
        let (actions, replays) = self.input.tick(t, self.ctx());
        for a in actions.as_slice() {
            self.apply(*a, t, host);
        }
        if self.boot_hint_pending() {
            self.hint_shown = true;
            self.hint.show(ToastKind::BootHint, t, HINT_SECONDS);
            host.trigger_toast(ToastKind::BootHint);
        }
        for id in [SettingId::PathTracing, SettingId::StandaloneRtao] {
            self.held[id.index()] = host.held_reason(id);
        }
        self.poll_bundle(t, host);
        if let Some(notice) = host.poll_screenshot_toast() {
            self.notify(ToastKind::Screenshot(notice), bundle::TOAST_S, t, host);
        }
        if self.storage_warning_ready() {
            self.storage_warning_pending = false;
            self.notify(ToastKind::StorageWarning, 10.0, t, host);
        }
        self.poll_achievements(t, host);
        self.hint.tick(t);
        self.notice.tick(t);
        if !self.notice.shown(t) {
            self.undo = None;
        }
        replays
    }

    fn poll_achievements(&mut self, t: f64, host: &mut dyn OverlayHost) {
        let mut got_new = false;
        while let Some(notice) = host.poll_achievement_toast() {
            self.ach_toast.push(notice);
            got_new = true;
        }
        if got_new
            && self.sheet_open
            && self.tab == Tab::Achievements
            && let Some(snap) = host.achievements_snapshot()
        {
            self.achievements = snap;
        }
        self.ach_toast.tick(t, self.reduce_motion(), host);
    }

    pub fn set_pause_state(&mut self, pause: GamePauseState, t: f64) {
        let t = t.max(self.now);
        if pause == self.pause {
            return;
        }
        self.pause = pause;
        self.input.reset_held();
        self.relayout();
        if pause != GamePauseState::Playing {
            if self.sheet_open {
                self.close_sheet(t);
            }
            self.hint.dismiss(t);
        }
    }

    /// Enter from the full settings menu without synthesizing a key press.
    pub fn open_from_menu(&mut self, t: f64, host: &dyn OverlayHost) {
        self.focus_visible = true;
        self.sync_host(t, host);
        self.open_sheet(t);
    }

    fn open_sheet(&mut self, t: f64) {
        if self.sheet_open || !self.pause.allows_sheet() {
            return;
        }
        self.sheet_open = true;
        self.input.reset_held();
        self.relayout();
        self.sheet.set(1.0, t, false);
        self.hint.dismiss(t);
        self.clamp_focus(t, true);
        if self.focus == self.bundle_slot() || self.focus == self.exit_game_slot() {
            self.set_focus(0, t, true);
        }
    }

    fn sync_host(&mut self, t: f64, host: &dyn OverlayHost) {
        self.effective[SettingId::FrameGen.index()] = host.timing(SettingId::FrameGen);
        self.lock_reasons = SettingId::ALL.map(|id| host.lock_reason(id));
        self.locked = SettingId::ALL
            .into_iter()
            .filter(|&id| self.lock_reasons[id.index()].is_some())
            .collect();
        self.clamped = SettingId::ALL
            .into_iter()
            .filter(|&id| host.clamped(id))
            .collect();
        self.held = SettingId::ALL.map(|id| host.held_reason(id));
        self.running_bvh = host.running_bvh_tier();
        self.pipeline = host.pipeline_base();
        self.truth.set(None);
        self.saved_presets = host.saved_preset_names();
        self.custom_labels = SettingId::ALL.map(|id| host.custom_label(id));
        if let Some(snap) = host.achievements_snapshot() {
            self.achievements = snap;
            if !self.achievements_enabled() && self.tab == Tab::Achievements {
                self.tab = Tab::OverlayHud;
                self.tab_pos.set(Tab::OverlayHud.index() as f32, t, true);
            }
        }
        let Some(held) = host.snapshot() else {
            return;
        };
        for id in SettingId::ALL {
            if self.effective(id) != When::Start && held.known(id) != self.settings.known(id) {
                self.restart.adopt(id, &held);
            }
        }
        self.settings = held;
        self.sync_hud(t);
    }

    fn is_locked(&self, id: SettingId) -> bool {
        self.locked.contains(id)
    }

    fn close_sheet(&mut self, t: f64) {
        if !self.sheet_open {
            return;
        }
        self.end_search(t);
        self.sheet_open = false;
        self.exit_confirm = false;
        self.fps_base = None;
        self.input.cancel_peek();
        self.input.reset_held();
        self.relayout();
        self.sheet.set(0.0, t, false);
    }

    fn ach_filtered_count(&self) -> usize {
        self.achievements.filtered_count(self.ach_filter)
    }

    fn ach_ctrl_base(&self) -> usize {
        1 + self.ach_filtered_count()
    }

    fn footer_slot_base(&self) -> usize {
        if self.tab == Tab::Achievements {
            self.ach_ctrl_base() + ACH_CTRL_COUNT
        } else {
            self.rows().len() + self.restart_banner_visible() as usize
        }
    }

    fn focus_slots(&self) -> usize {
        self.footer_slot_base() + 3
    }

    fn set_focus(&mut self, i: usize, t: f64, instant: bool) {
        self.exit_confirm &= i == self.exit_game_slot();
        self.focus = i;
        let instant = instant || self.reduce_motion();
        self.focus_y.set(i as f32 * ROW_H, t, instant);
        if self.tab == Tab::Achievements && i >= 1 && i <= self.ach_filtered_count() {
            self.ach_scroll_manual = false;
            let row_idx = i - 1;
            let row_top = row_idx as f32 * paint::ACH_ROW_H;
            let row_bottom = row_top + paint::ACH_ROW_H - 6.0;
            let est_view_h = 384.0;
            if row_top < self.ach_scroll_px {
                self.ach_scroll_px = row_top;
            } else if row_bottom > self.ach_scroll_px + est_view_h {
                self.ach_scroll_px = row_bottom - est_view_h;
            }
        }
    }

    fn clamp_focus(&mut self, t: f64, instant: bool) {
        let max = self.focus_slots().saturating_sub(1);
        self.set_focus(self.focus.min(max), t, instant);
    }

    fn tab_allowed(&self, tab: Tab) -> bool {
        Tab::shown(self.achievements_enabled()).contains(&tab)
    }

    fn step_tab(&mut self, delta: i32, t: f64) {
        let mut next = self.tab.step(delta);
        for _ in 0..Tab::ALL.len() {
            if self.tab_allowed(next) {
                break;
            }
            next = next.step(delta);
        }
        self.set_tab(next, t);
    }

    fn search(&self) -> Option<Rows> {
        (!self.query.as_str().is_empty()).then(|| Rows::search(self.query.as_str(), self.settings.is_on(SettingId::RawTweaks)))
    }

    fn type_query(&mut self, c: u8, t: f64) {
        if c == BACKSPACE {
            self.query.pop();
        } else {
            let _ = core::fmt::Write::write_char(&mut self.query, char::from(c));
        }
        self.found = self.search();
        self.relayout();
        self.set_focus(0, t, true);
    }

    fn end_search(&mut self, t: f64) {
        self.typing = false;
        if self.found.is_some() {
            self.query.clear();
            self.found = None;
            self.relayout();
            self.set_focus(0, t, true);
        }
    }

    fn set_tab(&mut self, tab: Tab, t: f64) {
        if tab == self.tab || !self.tab_allowed(tab) {
            return;
        }
        self.end_search(t);
        self.tab = tab;
        self.input.reset_held();
        self.relayout();
        self.tab_pos
            .set(tab.index() as f32, t, self.reduce_motion());
        self.ach_scroll_px = 0.0;
        self.ach_scroll_manual = false;
        self.set_focus(0, t, true);
    }

    fn set_view_mode(&mut self, mode: ViewMode, t: f64) {
        if mode == self.view_mode {
            return;
        }
        let keep = self.focused();
        self.view_mode = mode;
        self.input.reset_held();
        self.relayout();
        let target = if mode == ViewMode::Advanced { 1.0 } else { 0.0 };
        self.mode.set(target, t, self.reduce_motion());
        let i = keep
            .and_then(|id| self.rows().as_slice().iter().position(|&r| r == id))
            .unwrap_or(0);
        self.set_focus(i, t, true);
    }

    pub fn set_hud_mode(&mut self, mode: u16, t: f64) {
        self.settings.set(SettingId::PerfHud, mode);
        self.restart.mark_applied(SettingId::PerfHud, mode);
        self.sync_hud(t);
    }

    pub fn set_perf_overlay_style(&mut self, style: u16) {
        self.settings.set(SettingId::PerfOverlayStyle, style);
        self.restart
            .mark_applied(SettingId::PerfOverlayStyle, style);
    }

    fn sync_hud(&mut self, t: f64) {
        let mode = self.hud_mode();
        let visible = self.hud_vis.value(t) > 0.0 || self.hud_vis.target() > 0.0;
        let instant = self.reduce_motion();
        self.hud_vis
            .set(if mode == HudMode::Off { 0.0 } else { 1.0 }, t, instant);
        if mode != HudMode::Off {
            let morph = if mode == HudMode::Expanded { 1.0 } else { 0.0 };
            self.hud_morph.set(morph, t, instant || !visible);
        }
    }

    fn notify(&mut self, kind: ToastKind, seconds: f64, t: f64, host: &mut dyn OverlayHost) {
        self.notice.show(kind, t, seconds);
        host.trigger_toast(kind);
    }

    fn write(
        &mut self,
        id: SettingId,
        v: u16,
        show_feedback: bool,
        t: f64,
        host: &mut dyn OverlayHost,
    ) -> Result<bool, HostError> {
        let mut next = self.settings;
        if !next.set(id, v) {
            return Ok(false);
        }
        let v = next.get(id);
        let when = match host.apply_live_setting(id, v, self.effective[id.index()]) {
            Ok(when) => when,
            Err(e) => {
                self.undo = None;
                self.notify(ToastKind::ApplyFailed(id), FAILED_SECONDS, t, host);
                return Err(e);
            }
        };
        self.settings = next;
        self.effective[id.index()] = when;
        let live = when != When::Start;
        if live {
            self.restart.mark_applied(id, v);
            let stats = self.telemetry.stats();
            if stats.samples > 0 {
                self.fps_base = Some((stats.fps, t));
            }
        }
        if host.persist_setting(id, v).is_err() {
            self.undo = None;
            self.notify(ToastKind::SaveFailed(id), FAILED_SECONDS, t, host);
        } else if show_feedback && self.sheet_open {
            let (notice, seconds) = if id == SettingId::FgCamera && v == value::FG_CAMERA_PROJECTION {
                (ToastKind::FgCameraWarning, 4.5)
            } else {
                (ToastKind::SettingSaved(id, when), 2.5)
            };
            self.notify(notice, seconds, t, host);
        }
        if id == SettingId::OverlayStyle && v == value::OVERLAY_STYLE_CLASSIC {
            self.close_sheet(t);
        }
        match id {
            SettingId::PathTracing if v != value::PT_OFF => self.adopt_from_host(
                &[SettingId::Upscaler, SettingId::RayReconstruction, SettingId::RtQuality, SettingId::RtGiUltra],
                host,
            ),
            SettingId::Upscaler | SettingId::RayReconstruction | SettingId::RtGiUltra => {
                self.adopt_from_host(&[SettingId::PathTracing], host);
            }
            _ => {}
        }
        self.refresh_linked(id, live, host);
        self.refresh_preset(id, host);
        if id == SettingId::RawTweaks && self.found.is_some() {
            self.found = self.search();
        }
        if id == SettingId::FrameGen {
            self.effective[id.index()] = host.timing(id);
        }
        if live {
            match id {
                SettingId::PerfHud => self.sync_hud(t),
                SettingId::BootHint if v == value::OFF => self.hint.dismiss(t),
                SettingId::Achievements => {
                    self.achievements.settings.enabled = v == value::ON;
                    if let Some(snap) = host.achievements_snapshot() {
                        self.achievements = snap;
                        self.achievements.settings.enabled = v == value::ON;
                    }
                    if !self.achievements_enabled() && self.tab == Tab::Achievements {
                        self.set_tab(Tab::OverlayHud, t);
                    }
                }
                _ => {}
            }
        }
        if self.sheet_open {
            self.clamp_focus(t, false);
        }
        Ok(true)
    }

    fn adopt_from_host(&mut self, coupled: &[SettingId], host: &dyn OverlayHost) {
        for &id in coupled {
            let Some(v) = host.current(id) else { continue };
            self.settings.set(id, v);
            let when = host.timing(id);
            self.effective[id.index()] = when;
            if when != When::Start {
                self.restart.mark_applied(id, v);
            }
        }
    }

    fn refresh_linked(&mut self, id: SettingId, live: bool, host: &mut dyn OverlayHost) {
        let partner = match id {
            SettingId::Upscaler => SettingId::RayReconstruction,
            SettingId::RayReconstruction => SettingId::Upscaler,
            _ => return,
        };
        let Some(v) = host.current(partner) else {
            return;
        };
        self.settings.set(partner, v);
        if live {
            self.restart.mark_applied(partner, v);
        }
    }

    fn refresh_preset(&mut self, id: SettingId, host: &dyn OverlayHost) {
        if id == SettingId::GraphicsPreset {
            if let Some(held) = host.snapshot() {
                self.settings = held;
                for id in SettingId::ALL {
                    let when = host.timing(id);
                    self.effective[id.index()] = when;
                    if when != When::Start {
                        self.restart.adopt(id, &held);
                    }
                }
            }
        } else if let Some(v) = host.current(SettingId::GraphicsPreset) {
            self.settings.set(SettingId::GraphicsPreset, v);
        }
    }

    fn preset_step(&self, delta: i32, wrap: bool) -> u16 {
        let is_offered = |v: &u16| {
            usize::from(*v).checked_sub(usize::from(value::PRESET_FIRST_SAVED)).is_none_or(|i| self.saved_presets[i].is_some())
        };
        let mut offered = [0u16; crate::settings::PRESET_CHOICES.len()];
        let mut n = 0;
        for v in (0..offered.len() as u16).filter(is_offered) {
            offered[n] = v;
            n += 1;
        }
        let current = self.settings.get(SettingId::GraphicsPreset);
        let at = offered[..n].iter().position(|&v| v == current).unwrap_or(0) as i32 + delta;
        let at = if wrap { at.rem_euclid(n as i32) } else { at.clamp(0, n as i32 - 1) };
        offered[at as usize]
    }

    fn edit(&mut self, id: SettingId, v: u16, t: f64, host: &mut dyn OverlayHost) {
        if let Ok(true) = self.write(id, v, true, t, host) {
            self.undo = None;
        }
    }

    fn export_preset(&mut self, t: f64, host: &mut dyn OverlayHost) {
        let kind = match host.export_preset() {
            Ok(name) => ToastKind::PresetExported(name),
            Err(_) => ToastKind::ExportFailed,
        };
        self.notify(kind, bundle::TOAST_S, t, host);
    }

    fn export_slot(&self) -> usize {
        self.focus_slots() - 3
    }

    fn bundle_slot(&self) -> usize {
        self.focus_slots() - 2
    }

    fn exit_game_slot(&self) -> usize {
        self.focus_slots() - 1
    }

    pub fn bundle_focused(&self) -> bool {
        self.sheet_open && self.focus == self.bundle_slot()
    }

    pub fn exit_game_focused(&self) -> bool {
        self.sheet_open && self.focus == self.exit_game_slot()
    }

    fn exit_game(&mut self, t: f64, host: &mut dyn OverlayHost) {
        if !self.exit_confirm {
            self.set_focus(self.exit_game_slot(), t, true);
            self.exit_confirm = true;
            return;
        }
        self.exit_confirm = false;
        if host.exit_game() {
            self.close_sheet(t);
            self.sheet.set(0.0, t, true);
        }
    }

    /// Asks the host for a bug bundle (the Quick panel's button or Ctrl+F12) and says so in a toast.
    pub fn request_bug_bundle(&mut self, t: f64, host: &mut dyn OverlayHost) -> bool {
        let t = t.max(self.now);
        if host.request_bug_bundle().is_err() {
            return false;
        }
        self.bundle_since = Some(t);
        self.notify(ToastKind::BundleCapturing, bundle::GIVE_UP_S, t, host);
        true
    }

    fn poll_bundle(&mut self, t: f64, host: &mut dyn OverlayHost) {
        let Some(since) = self.bundle_since else {
            return;
        };
        if let Some(notice) = host.poll_bundle_toast() {
            self.bundle_since = None;
            self.notify(ToastKind::Bundle(notice), bundle::TOAST_S, t, host);
        } else if t - since >= bundle::GIVE_UP_S {
            self.bundle_since = None;
            if self.notice.kind == ToastKind::BundleCapturing {
                self.notice.dismiss(t);
            }
        }
    }

    fn scroll(&mut self, notches: i8, t: f64) {
        if self.tab == Tab::Achievements {
            let count = self.ach_filtered_count();
            if count == 0 {
                return;
            }
            let content = count as f32 * paint::ACH_ROW_H;
            let max_scroll = (content - 240.0).max(0.0);
            self.ach_scroll_px = (self.ach_scroll_px - f32::from(notches) * paint::ACH_ROW_H)
                .clamp(0.0, max_scroll);
            self.ach_scroll_manual = true;
            return;
        }
        let n = self.rows().len();
        if n == 0 {
            return;
        }
        let at = self.focus.min(n - 1) as i32 - i32::from(notches);
        self.set_focus(at.clamp(0, n as i32 - 1) as usize, t, false);
    }

    fn set_ach_filter(&mut self, filter: AchievementFilter, t: f64) {
        if self.ach_filter == filter {
            return;
        }
        self.ach_filter = filter;
        self.ach_scroll_px = 0.0;
        self.ach_scroll_manual = false;
        self.relayout();
        self.clamp_focus(t, true);
    }

    fn edit_ach_settings(
        &mut self,
        t: f64,
        host: &mut dyn OverlayHost,
        mutate: impl FnOnce(&mut AchievementSettingsView),
    ) {
        let mut next = self.achievements.settings;
        mutate(&mut next);
        next.volume = next.volume.min(100);
        if next == self.achievements.settings {
            return;
        }
        self.achievements.settings = next;
        let _ = host.set_achievement_settings(next);
        self.relayout();
        self.clamp_focus(t, true);
    }

    fn ach_step_control(&mut self, ctrl_idx: usize, delta: i32, wrap: bool, t: f64, host: &mut dyn OverlayHost) {
        match ctrl_idx {
            0 => self.edit_ach_settings(t, host, |s| s.toasts = s.toasts.step(delta)),
            1 => self.edit_ach_settings(t, host, |s| s.sound = !s.sound),
            2 => self.edit_ach_settings(t, host, |s| {
                let cur = i32::from(s.volume);
                let next = if wrap {
                    let stepped = ((cur / 10) * 10) + delta * 10;
                    if stepped > 100 { 0 } else if stepped < 0 { 100 } else { stepped }
                } else {
                    (cur + delta * 10).clamp(0, 100)
                };
                s.volume = next as u8;
            }),
            3 => self.edit_ach_settings(t, host, |s| s.position = s.position.step(delta)),
            4 => self.edit_ach_settings(t, host, |s| s.hide_secrets = !s.hide_secrets),
            5 => {
                if host.trigger_test_achievement_toast().is_ok() {
                    self.poll_achievements(t, host);
                }
            }
            _ => {}
        }
    }

    pub fn export_focused(&self) -> bool {
        self.sheet_open && self.focus == self.export_slot()
    }

    fn step(&mut self, id: SettingId, delta: i32, wrap: bool, t: f64, host: &mut dyn OverlayHost) {
        if self.is_locked(id) || row_disabled_reason(&self.settings, id).is_some() {
            return;
        }
        let toggle = id.spec().control == Control::Toggle;
        let v = if id == SettingId::GraphicsPreset {
            self.preset_step(delta, wrap)
        } else {
            self.settings.stepped(id, delta, wrap || toggle)
        };
        self.edit(id, v, t, host);
    }

    fn auto_fix(&mut self, t: f64, host: &mut dyn OverlayHost) {
        let mut record = UndoRecord::default();
        for _ in 0..UNDO_MAX {
            let Some((id, v)) = self.truth().first_fix() else {
                break;
            };
            let old = self.settings.get(id);
            match self.write(id, v, false, t, host) {
                Ok(true) => {}
                Ok(false) => break,
                Err(_) => return,
            }
            record.push(id, old, self.settings.get(id));
            self.flash[id.index()] = t;
        }
        if record.is_empty() {
            return;
        }
        self.fixed = record;
        if self.notice.shown(t) && matches!(self.notice.kind, ToastKind::SaveFailed(_)) {
            return;
        }
        self.undo = Some(record);
        self.notify(ToastKind::AutoFixed, UNDO_SECONDS, t, host);
    }

    fn undo_fix(&mut self, t: f64, host: &mut dyn OverlayHost) {
        let Some(record) = self.undo.take() else {
            return;
        };
        let mut restored = [(SettingId::Upscaler, 0); UNDO_MAX];
        let mut n = 0;
        let mut failed = false;
        for i in (0..record.len()).rev() {
            let Some((id, old, _)) = record.get(i) else {
                continue;
            };
            if self.write(id, old, false, t, host).is_err() {
                failed = true;
                break;
            }
            restored[n] = (id, old);
            n += 1;
            self.flash[id.index()] = t;
        }
        if n > 0 {
            host.undo_last(&restored[..n]);
        }
        if !failed
            && !(self.notice.shown(t) && matches!(self.notice.kind, ToastKind::SaveFailed(_)))
        {
            self.notify(ToastKind::Undone, UNDONE_SECONDS, t, host);
        }
    }

    fn later(&mut self, t: f64) {
        let pending = self.pending_restart();
        self.restart.later(pending, &self.settings);
        self.clamp_focus(t, false);
    }

    fn apply(&mut self, action: Action, t: f64, host: &mut dyn OverlayHost) {
        match action {
            Action::ToggleSheet => {
                if self.sheet_open {
                    self.close_sheet(t);
                } else {
                    self.open_from_menu(t, host);
                }
            }
            Action::CycleHud => {
                let requested = HudMode::from_value(self.settings.get(SettingId::PerfHud));
                self.edit(SettingId::PerfHud, requested.next().value(), t, host);
            }
            Action::Device(_) => {}
            _ if !self.sheet_open => {}
            Action::Hover { x, y } => {
                self.focus_visible = false;
                self.hover_at(x, y);
            }
            Action::Click { .. } => self.focus_visible = false,
            _ => {
                self.hover = None;
                self.focus_visible = true;
            }
        }
        match action {
            Action::ToggleSheet
            | Action::CycleHud
            | Action::Device(_)
            | Action::Hover { .. } => {}
            _ if !self.sheet_open => {}
            Action::Nav(dir) => self.nav(dir, t, host),
            Action::Scroll(notches) => self.scroll(notches, t),
            Action::Activate if self.typing => self.typing = false,
            Action::Activate => {
                if self.tab == Tab::Achievements {
                    if self.focus == 0 {
                        self.set_ach_filter(self.ach_filter.step(1), t);
                    } else if self.focus >= self.ach_ctrl_base()
                        && self.focus < self.ach_ctrl_base() + ACH_CTRL_COUNT
                    {
                        let idx = self.focus - self.ach_ctrl_base();
                        self.ach_step_control(idx, 1, true, t, host);
                    } else if self.exit_game_focused() {
                        self.exit_game(t, host);
                    } else if self.bundle_focused() {
                        self.request_bug_bundle(t, host);
                    } else if self.export_focused() {
                        self.export_preset(t, host);
                    }
                } else {
                    match self.focused() {
                        Some(id) => self.step(id, 1, true, t, host),
                        None if self.exit_game_focused() => self.exit_game(t, host),
                        None if self.bundle_focused() => {
                            self.request_bug_bundle(t, host);
                        }
                        None if self.export_focused() => self.export_preset(t, host),
                        None if self.restart_banner_visible() => self.later(t),
                        None => {}
                    }
                }
            }
            Action::Back if self.typing || self.found.is_some() => self.end_search(t),
            Action::Back => self.close_sheet(t),
            Action::Search => {
                if self.tab == Tab::Achievements {
                    self.set_tab(Tab::Graphics, t);
                }
                self.typing = true;
            }
            Action::Type(c) => self.type_query(c, t),
            Action::PrevTab => self.step_tab(-1, t),
            Action::NextTab => self.step_tab(1, t),
            Action::FixOrUndo => {
                if self.truth().first_fix().is_some() {
                    self.auto_fix(t, host);
                } else if self.undo_available() {
                    self.undo_fix(t, host);
                }
            }
            Action::ToggleMode => {
                let next = match self.view_mode {
                    ViewMode::Simple => ViewMode::Advanced,
                    ViewMode::Advanced => ViewMode::Simple,
                };
                self.set_view_mode(next, t);
            }
            Action::Click { x, y, displayed } => self.click(x, y, displayed, t, host),
        }
    }

    fn nav(&mut self, dir: Dir, t: f64, host: &mut dyn OverlayHost) {
        let slots = self.focus_slots();
        match dir {
            Dir::Up if slots > 0 => self.set_focus((self.focus + slots - 1) % slots, t, false),
            Dir::Down if slots > 0 => self.set_focus((self.focus + 1) % slots, t, false),
            Dir::Right if self.export_focused() => self.set_focus(self.bundle_slot(), t, false),
            Dir::Right if self.bundle_focused() => self.set_focus(self.exit_game_slot(), t, false),
            Dir::Left if self.exit_game_focused() => self.set_focus(self.bundle_slot(), t, false),
            Dir::Left if self.bundle_focused() => self.set_focus(self.export_slot(), t, false),
            Dir::Left | Dir::Right => {
                let delta = if dir == Dir::Left { -1 } else { 1 };
                if self.tab == Tab::Achievements {
                    if self.focus == 0 {
                        self.set_ach_filter(self.ach_filter.step(delta), t);
                    } else if self.focus >= self.ach_ctrl_base()
                        && self.focus < self.ach_ctrl_base() + ACH_CTRL_COUNT
                    {
                        let idx = self.focus - self.ach_ctrl_base();
                        if idx < 5 {
                            self.ach_step_control(idx, delta, idx != 2, t, host);
                        }
                    }
                } else if let Some(id) = self.focused() {
                    self.step(id, delta, id.spec().control != Control::Slider, t, host);
                }
            }
            _ => {}
        }
    }

    fn hit(&self, x: f32, y: f32, displayed: Stamp) -> Option<larp_ui::hits::Hit> {
        let shown = self.presented.filter(|p| p.stamp == displayed)?;
        self.hits
            .iter()
            .zip(self.hit_layout)
            .find(|(m, layout)| m.stamp() == displayed && *layout == self.layout)
            .and_then(|(m, _)| m.test(x, y, displayed, shown.drawn_mask))
    }

    fn hover_at(&mut self, x: f32, y: f32) {
        let row_end = node::ROW_BASE + SETTING_COUNT as u32;
        self.hover = self
            .presented
            .and_then(|p| self.hit(x, y, p.stamp))
            .filter(|hit| (node::ROW_BASE..row_end).contains(&hit.node))
            .map(|hit| SettingId::ALL[(hit.node - node::ROW_BASE) as usize])
            .and_then(|id| self.rows().as_slice().iter().position(|&r| r == id));
    }

    pub fn hovered(&self) -> Option<SettingId> {
        self.hover.and_then(|i| self.rows().as_slice().get(i).copied())
    }

    pub fn focus_ring_visible(&self) -> bool {
        self.focus_visible
    }

    pub fn fps_delta(&self) -> Option<f32> {
        let stats = self.telemetry.stats();
        self.fps_base
            .filter(|(_, at)| self.now - at >= DELTA_SETTLE_S && stats.samples > 0)
            .map(|(base, _)| stats.fps - base)
    }

    fn click(&mut self, x: f32, y: f32, displayed: Stamp, t: f64, host: &mut dyn OverlayHost) {
        if !self.sheet_open {
            return;
        }
        let Some(hit) = self.hit(x, y, displayed) else {
            return;
        };
        let row_end = node::ROW_BASE + SETTING_COUNT as u32;
        let tab_end = node::TAB_BASE + Tab::ALL.len() as u32;
        match hit.node {
            node::SCRIM => self.close_sheet(t),
            node::MODE_SIMPLE => self.set_view_mode(ViewMode::Simple, t),
            node::MODE_ADVANCED => self.set_view_mode(ViewMode::Advanced, t),
            node::FIX if self.truth().first_fix().is_some() => self.auto_fix(t, host),
            node::LATER if self.restart_banner_visible() => self.later(t),
            node::UNDO if self.undo_available() => self.undo_fix(t, host),
            node::EXPORT => self.export_preset(t, host),
            node::BUG_BUNDLE => {
                self.request_bug_bundle(t, host);
            }
            node::EXIT_GAME => self.exit_game(t, host),
            node::ACH_FILTER_ALL => {
                self.set_focus(0, t, false);
                self.set_ach_filter(AchievementFilter::All, t);
            }
            node::ACH_FILTER_UNLOCKED => {
                self.set_focus(0, t, false);
                self.set_ach_filter(AchievementFilter::Unlocked, t);
            }
            node::ACH_FILTER_LOCKED => {
                self.set_focus(0, t, false);
                self.set_ach_filter(AchievementFilter::Locked, t);
            }
            node::ACH_CTRL_TOASTS => {
                self.set_focus(self.ach_ctrl_base(), t, false);
                let delta = if hit.part == Part::StepLeft { -1 } else { 1 };
                self.ach_step_control(0, delta, true, t, host);
            }
            node::ACH_CTRL_SOUND => {
                self.set_focus(self.ach_ctrl_base() + 1, t, false);
                self.ach_step_control(1, 1, true, t, host);
            }
            node::ACH_CTRL_VOLUME => {
                self.set_focus(self.ach_ctrl_base() + 2, t, false);
                match hit.part {
                    Part::StepLeft => self.ach_step_control(2, -1, false, t, host),
                    Part::StepRight => self.ach_step_control(2, 1, false, t, host),
                    _ => self.ach_step_control(2, 1, true, t, host),
                }
            }
            node::ACH_CTRL_POSITION => {
                self.set_focus(self.ach_ctrl_base() + 3, t, false);
                let delta = if hit.part == Part::StepLeft { -1 } else { 1 };
                self.ach_step_control(3, delta, true, t, host);
            }
            node::ACH_CTRL_SECRETS => {
                self.set_focus(self.ach_ctrl_base() + 4, t, false);
                self.ach_step_control(4, 1, true, t, host);
            }
            node::ACH_CTRL_TEST_TOAST => {
                self.set_focus(self.ach_ctrl_base() + 5, t, false);
                self.ach_step_control(5, 1, true, t, host);
            }
            n if (node::ACH_ROW_BASE..node::ACH_ROW_BASE + MAX_ACHIEVEMENTS as u32).contains(&n) => {
                let row_idx = (n - node::ACH_ROW_BASE) as usize;
                if row_idx < self.ach_filtered_count() {
                    self.set_focus(1 + row_idx, t, false);
                }
            }
            n if (node::TAB_BASE..tab_end).contains(&n) => {
                let tab = Tab::ALL[(n - node::TAB_BASE) as usize];
                self.set_tab(tab, t);
            }
            n if (node::ROW_BASE..row_end).contains(&n) => {
                let id = SettingId::ALL[(n - node::ROW_BASE) as usize];
                let Some(i) = self.rows().as_slice().iter().position(|&r| r == id) else {
                    return;
                };
                self.set_focus(i, t, false);
                match hit.part {
                    Part::StepLeft => self.step(id, -1, false, t, host),
                    Part::StepRight => self.step(id, 1, false, t, host),
                    Part::Toggle => self.step(id, 1, true, t, host),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn boot_hint_pending(&self) -> bool {
        !self.hint_shown
            && !self.prewarm_only
            && self.pause == GamePauseState::Playing
            && self.live(SettingId::BootHint) == value::ON
    }

    fn storage_warning_ready(&self) -> bool {
        self.storage_warning_pending
            && self.pause == GamePauseState::Playing
            && !self.notice.shown(self.now)
            && !self.boot_hint_pending()
            && (self.prewarm_only || !self.hint.active(self.now))
    }

    /// Includes timers that can be armed while there is nothing to draw.
    pub fn needs_tick(&self) -> bool {
        !self.is_idle()
            || self.boot_hint_pending()
            || self.storage_warning_ready()
            || self.input.pending_deadline().is_some()
    }

    pub fn is_idle(&self) -> bool {
        let t = self.now;
        if !self.prewarm.idle(t) {
            return false;
        }
        let toasting = self.notice.active(t) || self.ach_toast.active(t) || self.bundle_since.is_some();
        if self.prewarm_only {
            return !toasting;
        }
        !self.sheet_open
            && self.sheet.resting_at(0.0, t)
            && (self.hud_hidden || self.hud_vis.resting_at(0.0, t))
            && !self.hint.active(t)
            && !toasting
    }

    fn flash_level(&self, id: SettingId) -> f32 {
        let age = self.now - self.flash[id.index()];
        if (0.0..FLASH_CUTOFF_S).contains(&age) {
            (-age / FLASH_DECAY_S).exp() as f32
        } else {
            0.0
        }
    }

    pub fn hud_visible(&self) -> bool {
        self.hud_visibility() > crate::paint::VISIBLE
    }

    fn hud_visibility(&self) -> f32 {
        if self.hud_hidden || self.prewarm_only {
            0.0
        } else {
            self.hud_vis.value(self.now).clamp(0.0, 1.0)
        }
    }

    pub fn set_hud_hidden(&mut self, hidden: bool) {
        self.hud_hidden = hidden;
    }

    pub fn set_prewarm(&mut self, report: PrewarmReport, t: f64) {
        let t = t.max(self.now);
        self.now = t;
        let instant = self.reduce_motion();
        self.prewarm.set(report, t, instant);
    }

    pub fn set_prewarm_titles(&mut self, compiling: &str, loading: &str) {
        self.prewarm.set_titles(compiling, loading);
    }

    pub fn set_prewarm_only(&mut self, only: bool) {
        self.prewarm_only = only;
    }

    pub fn prewarm_report(&self) -> PrewarmReport {
        self.prewarm.latest()
    }

    pub fn prewarm_visible(&self) -> bool {
        !self.prewarm.idle(self.now)
    }

    pub fn view(&self) -> View {
        let t = self.now;
        let pending = self.pending_restart();
        let show_sheet = !self.prewarm_only && !self.input.peeking(t);
        let mut spark = [0.0; SPARK_FRAMES];
        let spark_n = if self.settings.get(SettingId::PerfOverlayStyle) == value::PERF_STYLE_CLASSIC
        {
            self.telemetry.spark(&mut spark)
        } else {
            0
        };
        View {
            t,
            reduce_motion: self.reduce_motion(),
            settings: self.settings,
            effective: self.effective,
            locked: self.locked,
            lock_reasons: self.lock_reasons,
            clamped: self.clamped,
            held: self.held,
            running_bvh: self.running_bvh,
            display: self.display,
            sheet: if show_sheet { self.sheet.value(t) } else { 0.0 },
            sheet_open: self.sheet_open && show_sheet,
            exit_confirm: self.exit_confirm,
            tab: self.tab,
            tab_pos: self.tab_pos.value(t),
            mode: self.view_mode,
            mode_pos: self.mode.value(t),
            rows: self.rows(),
            hover: self.hover,
            focus_visible: self.focus_visible,
            fps_delta: self.fps_delta(),
            focus: self.focus,
            focus_y: self.focus_y.value(t),
            flash: SettingId::ALL.map(|id| self.flash_level(id)),
            truth: self.truth(),
            saved_presets: self.saved_presets,
            custom_labels: self.custom_labels,
            query: self.query,
            searching: self.typing,
            pending,
            banner: self.restart_banner_visible(),
            spark,
            spark_n,
            hud_vis: self.hud_visibility(),
            hud_morph: self.hud_morph.value(t),
            stats: self.telemetry.stats(),
            status: self.status,
            hint: if self.prewarm_only { 0.0 } else { self.hint.level(t) },
            notice: self.notice.level(t),
            notice_kind: self.notice.kind,
            undo_live: self.undo_available(),
            fixed: self.fixed,
            device: self.device(),
            prewarm: self.prewarm.view(t, self.reduce_motion()),
            achievements_enabled: self.achievements_enabled(),
            ach_filter: self.ach_filter,
            ach_scroll_px: self.ach_scroll_px,
            ach_scroll_manual: self.ach_scroll_manual,
            ach_toast: self.ach_toast.current,
            ach_toast_level: self.ach_toast.level(t),
            footer_slot_base: self.footer_slot_base(),
        }
    }

    pub fn build(
        &mut self,
        packet: &mut FramePacket,
        text: &mut TextSystem,
        spec: OutputSpec,
        revision: u64,
    ) -> Result<u32, PacketError> {
        check_spec(spec)?;
        if self.last_spec != Some(spec) {
            self.last_spec = Some(spec);
            self.relayout();
        }
        packet.reset(spec, revision);
        let mut error = None;
        if !self.is_idle() {
            text.set_scale(ui_scale(spec.width, spec.height));
            let view = self.view();
            let mut p = Painter::new(packet, text);
            paint::overlay_with_achievements(&mut p, &view, Some(&self.achievements));
            error = p
                .error()
                .or((p.depth() != 0).then_some(PacketError::ClipDepth));
        }
        packet.finish();
        packet.set_atlas_generation(text.atlas().generation());
        if let Some(e) = error {
            return Err(e);
        }
        packet.validate(spec)?;
        let slot = self.free_hit_slot();
        let kept = &mut self.hits[slot];
        kept.reset(packet.hits().stamp());
        self.hit_layout[slot] = 0;
        for h in packet.hits().iter() {
            kept.set_slot(h.slot);
            kept.push(h.node, h.part, h.rect, h.clip)?;
        }
        self.hit_layout[slot] = self.layout;
        self.latest_hits = slot;
        self.next_hits = (slot + 1) % HIT_HISTORY;
        Ok(packet.slot_mask())
    }

    fn free_hit_slot(&self) -> usize {
        let on_screen = |i: usize| {
            self.hit_layout[i] != 0
                && self
                    .presented
                    .is_some_and(|p| p.stamp == self.hits[i].stamp())
        };
        (0..HIT_HISTORY)
            .map(|k| (self.next_hits + k) % HIT_HISTORY)
            .find(|&i| !on_screen(i))
            .unwrap_or(self.next_hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::BundleNotice;
    use crate::input::{InputKind, Key, PadButton, PadFamily, Verdict};
    use crate::showcase::{RecordingHost, display_4k};
    use crate::truth::Status;
    use larp_settings_core::pipeline::{GpuVendor, NvidiaArch, PipelineIntent, SystemCaps};
    use larp_ui::primitives::{Kind, Rect, Shape};

    const SPEC: OutputSpec = OutputSpec::new(1920, 1080, 1);
    const SPEC_4K: OutputSpec = OutputSpec::new(3840, 2160, 1);

    struct Rig {
        shell: OverlayShell,
        host: RecordingHost,
        packet: FramePacket,
        text: TextSystem,
        revision: u64,
        t: f64,
        spec: OutputSpec,
    }

    impl Rig {
        fn with_spec(boot: Settings, spec: OutputSpec) -> Self {
            Self {
                shell: OverlayShell::new(boot, display_4k(), 0.0),
                host: RecordingHost::default(),
                packet: FramePacket::with_capacity(),
                text: TextSystem::new(),
                revision: 0,
                t: 0.0,
                spec,
            }
        }

        fn new(boot: Settings) -> Self {
            Self::with_spec(boot, SPEC)
        }

        fn quiet_boot() -> Settings {
            Settings::defaults()
                .with(SettingId::BootHint, value::OFF)
                .with(SettingId::PerfHud, value::HUD_OFF)
        }

        fn quiet() -> Self {
            Self::new(Self::quiet_boot())
        }

        fn advance(&mut self, dt: f64) {
            self.t += dt;
            self.shell.tick(self.t, &mut self.host);
        }

        fn build_unpresented(&mut self) -> u32 {
            self.revision += 1;
            self.shell
                .build(&mut self.packet, &mut self.text, self.spec, self.revision)
                .expect("packet")
        }

        fn build(&mut self) -> u32 {
            let mask = self.build_unpresented();
            self.shell.presented(self.packet.stamp(), mask);
            mask
        }

        fn key(&mut self, key: Key) -> Verdict {
            let v = self.press(key, true);
            self.press(key, false);
            v
        }

        fn press(&mut self, key: Key, down: bool) -> Verdict {
            self.send(InputKind::Key { key, down }).verdict
        }

        fn pad(&mut self, button: PadButton) {
            for down in [true, false] {
                self.pad_edge(button, down);
            }
        }

        fn pad_edge(&mut self, button: PadButton, down: bool) -> Verdict {
            self.send(InputKind::Pad {
                button,
                down,
                family: PadFamily::Xbox,
            })
            .verdict
        }

        fn send(&mut self, kind: InputKind) -> Routed {
            self.shell
                .handle(InputEvent { t: self.t, kind }, &mut self.host)
        }

        fn row_hit(&self, id: SettingId, part: Part) -> Rect {
            let node = node::ROW_BASE + id.index() as u32;
            self.shell
                .hit_map()
                .iter()
                .find(|h| h.node == node && h.part == part)
                .unwrap_or_else(|| panic!("no {part:?} hit for {id:?}"))
                .rect
        }

        fn hit_center(&self, node: u32, part: Option<Part>) -> (f32, f32) {
            let h = self
                .shell
                .hit_map()
                .iter()
                .find(|h| h.node == node && part.is_none_or(|p| h.part == p))
                .unwrap_or_else(|| panic!("no hit for node {node}"));
            (h.rect.x + h.rect.w * 0.5, h.rect.y + h.rect.h * 0.5)
        }

        fn arrows(&self, id: SettingId) -> ((f32, f32), (f32, f32)) {
            let row = self.row_hit(id, Part::Label);
            let center = |shape: Shape| {
                let found: Vec<(f32, f32)> = self
                    .packet
                    .quads()
                    .iter()
                    .filter(|q| q.kind() == Kind::Solid && q.shape == shape as u8)
                    .map(|q| ((q.rect[0] + q.rect[2]) * 0.5, (q.rect[1] + q.rect[3]) * 0.5))
                    .filter(|&(x, y)| row.contains(x, y))
                    .collect();
                assert_eq!(found.len(), 1, "{id:?} {shape:?}: {found:?}");
                found[0]
            };
            (center(Shape::TriangleLeft), center(Shape::TriangleRight))
        }

        fn click(&mut self, at: (f32, f32), displayed: Stamp) -> Verdict {
            let v = self.pointer(at, displayed, true);
            self.pointer(at, displayed, false);
            v
        }

        fn pointer(&mut self, at: (f32, f32), displayed: Stamp, down: bool) -> Verdict {
            self.send(InputKind::PointerButton {
                x: at.0,
                y: at.1,
                down,
                displayed,
            })
            .verdict
        }

        fn focus(&mut self, id: SettingId) {
            if !self.shell.rows().as_slice().contains(&id) {
                self.shell.set_tab(id.spec().home, self.t);
            }
            let i = self
                .shell
                .rows()
                .as_slice()
                .iter()
                .position(|&r| r == id)
                .unwrap_or_else(|| panic!("{id:?} is not on {:?}", self.shell.tab()));
            self.shell.set_focus(i, self.t, true);
        }

        fn open_settled(&mut self) -> Stamp {
            self.key(Key::F10);
            self.advance(1.0);
            self.build();
            self.packet.stamp()
        }

        fn open_by(&mut self, pad: bool) {
            if !pad {
                self.key(Key::F10);
                return;
            }
            for (button, down) in [
                (PadButton::Select, true),
                (PadButton::Start, true),
                (PadButton::Start, false),
                (PadButton::Select, false),
            ] {
                self.pad_edge(button, down);
            }
        }

        fn glyphs_in(packet: &FramePacket, area: Rect) -> Vec<([f32; 4], [u16; 4], u32)> {
            packet
                .quads()
                .iter()
                .filter(|q| q.kind() == Kind::Glyph)
                .filter(|q| area.contains((q.rect[0] + q.rect[2]) * 0.5, (q.rect[1] + q.rect[3]) * 0.5))
                .map(|q| (q.rect, q.uv, q.color[0]))
                .collect()
        }

        fn drawn_alone(
            &mut self,
            label: &str,
            token: larp_ui::theme::TypeToken,
            color: larp_ui::theme::Rgba,
        ) -> Vec<([f32; 4], [u16; 4], u32)> {
            let mut packet = FramePacket::with_capacity();
            packet.reset(self.spec, 1);
            packet.begin_slot(larp_ui::primitives::SLOT_MIDDLE).unwrap();
            Painter::new(&mut packet, &mut self.text).text(label, 40.0, 200.0, token, color, false);
            Self::glyphs_in(&packet, Rect::new(0.0, 0.0, self.spec.width as f32, self.spec.height as f32))
        }

        fn assert_tab_bar(&mut self, tabs: &[Tab], case: &str) {
            use larp_ui::theme::{ty, vd};
            self.advance(1.0);
            self.build();
            let current = self.shell.tab();
            let slots: Vec<(u32, Rect)> = self
                .shell
                .hit_map()
                .iter()
                .filter(|h| h.part == Part::Tab)
                .map(|h| (h.node - node::TAB_BASE, h.rect))
                .collect();
            let nodes: Vec<u32> = slots.iter().map(|&(n, _)| n).collect();
            let reachable: Vec<u32> = tabs.iter().map(|tab| tab.index() as u32).collect();
            assert_eq!(nodes, reachable, "{case} on {current:?}");
            for (n, slot) in slots {
                let tab = Tab::ALL[n as usize];
                let color = if tab == current { vd::TEXT_PRIMARY } else { vd::TEXT_SECONDARY };
                let expected = self.drawn_alone(tab.short_label(), ty::CAPTION, color);
                let shown = Self::glyphs_in(&self.packet, slot);
                let look = |g: &[([f32; 4], [u16; 4], u32)]| g.iter().map(|&(_, uv, color)| (uv, color)).collect::<Vec<_>>();
                assert!(!shown.is_empty(), "{case} on {current:?}: {tab:?} has no label");
                assert_eq!(look(&shown), look(&expected), "{case} on {current:?}: {tab:?}");
                for (rect, ..) in shown {
                    assert!(
                        rect[0] >= slot.x && rect[2] <= slot.right() && rect[1] >= slot.y && rect[3] <= slot.bottom(),
                        "{case} on {current:?}: {tab:?} is cut off, {rect:?} in {slot:?}"
                    );
                }
            }
            let title = self.drawn_alone(current.label(), ty::TITLE_L, vd::TEXT_PRIMARY);
            let drawn: Vec<[u16; 4]> = self.packet.quads().iter().filter(|q| q.kind() == Kind::Glyph).map(|q| q.uv).collect();
            let wanted: Vec<[u16; 4]> = title.iter().map(|&(_, uv, _)| uv).collect();
            assert!(drawn.windows(wanted.len()).any(|w| w == wanted), "{case}: no title for {current:?}");
        }

        fn assert_closed_gate(&mut self) {
            assert!(self.shell.is_idle());
            assert_eq!(self.build(), 0);
            assert!(self.packet.quads().is_empty());
            assert!(self.packet.glass().is_empty());
            assert!(self.packet.hits().is_empty());
            assert!(self.shell.hit_map().is_empty());
        }
    }

    fn typed(r: &mut Rig, text: &str) {
        for b in text.bytes() {
            r.key(match b {
                b'm' => Key::M,
                b'x' => Key::X,
                b => Key::Other(b.to_ascii_uppercase()),
            });
        }
    }

    #[test]
    fn raw_engine_rows_list_only_while_raw_engine_tweaks_is_on() {
        let mut r = Rig::quiet();
        r.open_settled();
        r.key(Key::M);
        r.focus(SettingId::RawTweaks);
        assert!(!r.shell.rows().as_slice().iter().any(|id| id.is_raw()));
        r.key(Key::Enter);
        assert!(r.shell.settings().is_on(SettingId::RawTweaks));
        assert_eq!(r.host.applied.last(), Some(&(SettingId::RawTweaks, value::ON, When::Now)));
        let raw = r.shell.rows().as_slice().iter().filter(|id| id.is_raw()).count();
        assert_eq!(raw, larp_settings_core::registry::RAW_BLOCK_REGISTRY.len());
        r.key(Key::Enter);
        assert!(!r.shell.rows().as_slice().iter().any(|id| id.is_raw()));
    }

    #[test]
    fn slash_search_lists_rows_from_every_tab_and_tier_and_escape_clears_before_closing() {
        let mut r = Rig::quiet();
        r.open_settled();
        let mode = r.shell.view_mode();
        r.key(Key::Other(0xBF));
        typed(&mut r, "water");
        assert_eq!(r.shell.view().query.as_str(), "water");
        assert!(r.shell.view().searching);
        assert_eq!(r.shell.view_mode(), mode, "typing never toggles the view");
        let rows = r.shell.rows();
        for id in [SettingId::WaterQuality, SettingId::WaterDisturberOrder] {
            assert!(rows.as_slice().contains(&id), "{id:?} in {:?}", rows.as_slice());
        }
        assert!(!rows.as_slice().iter().any(|id| id.is_raw()), "raw rows wait for Raw Engine Tweaks");
        r.key(Key::Other(BACKSPACE));
        assert_eq!(r.shell.view().query.as_str(), "wate");
        r.key(Key::Enter);
        assert!(!r.shell.view().searching);
        assert_eq!(r.shell.view().query.as_str(), "wate");
        r.key(Key::Escape);
        assert!(r.shell.view().sheet_open, "the first Esc only clears the search");
        assert_eq!(r.shell.view().query.as_str(), "");
        assert_eq!(r.shell.rows(), Rows::for_view(r.shell.tab(), mode == ViewMode::Advanced, false));
        r.key(Key::Escape);
        assert!(!r.shell.view().sheet_open);
    }

    #[test]
    fn search_reaches_raw_engine_fields_once_raw_engine_tweaks_is_on() {
        let mut r = Rig::new(Rig::quiet_boot().with(SettingId::RawTweaks, value::ON));
        r.open_settled();
        r.key(Key::Other(0xBF));
        typed(&mut r, "mirror");
        assert!(r.shell.rows().as_slice().contains(&SettingId::RawMirrorQuality), "{:?}", r.shell.rows().as_slice());
    }

    #[test]
    fn the_graphics_preset_steps_over_empty_saved_slots_and_shows_saved_names() {
        let mut r = Rig::quiet();
        r.host.saved = [Some("Mine"), None, Some("Theirs"), None];
        r.open_settled();
        r.focus(SettingId::GraphicsPreset);
        let mut seen = Vec::new();
        for _ in 0..8 {
            r.key(Key::Right);
            seen.push(r.shell.settings().get(SettingId::GraphicsPreset));
        }
        assert_eq!(seen, [1, 2, 3, 4, 5, 6, 8, 0]);
        assert_eq!(r.shell.view().saved_presets[2].map(|name| name.as_str().to_owned()).as_deref(), Some("Theirs"));
        r.key(Key::Left);
        assert_eq!(r.shell.settings().get(SettingId::GraphicsPreset), 8);
    }

    #[test]
    fn any_edit_reads_the_preset_back_so_a_broken_template_shows_custom() {
        let mut r = Rig::new(Rig::quiet_boot().with(SettingId::GraphicsPreset, 2));
        r.open_settled();
        r.host.holds.push((SettingId::GraphicsPreset, 0));
        r.focus(SettingId::Upscaler);
        r.key(Key::Right);
        assert_eq!(r.shell.settings().get(SettingId::GraphicsPreset), 0);
    }

    #[test]
    fn loading_a_template_takes_every_value_the_host_now_holds() {
        let mut r = Rig::quiet();
        r.open_settled();
        assert_ne!(r.shell.settings().get(SettingId::Upscaler), value::UPSCALER_OFF);
        let loaded = r.shell.settings().with(SettingId::GraphicsPreset, 1).with(SettingId::Upscaler, value::UPSCALER_OFF);
        r.host.held = Some(loaded);
        r.focus(SettingId::GraphicsPreset);
        r.key(Key::Right);
        assert_eq!(r.host.persisted.last(), Some(&(SettingId::GraphicsPreset, 1)));
        assert_eq!(*r.shell.settings(), loaded);
    }

    #[test]
    fn leaving_a_path_tracing_prerequisite_shows_path_tracing_off_with_nothing_pending() {
        for (id, off) in [
            (SettingId::Upscaler, value::UPSCALER_OFF),
            (SettingId::RayReconstruction, value::OFF),
            (SettingId::RtGiUltra, value::OFF),
        ] {
            let on = Rig::quiet_boot()
                .with(SettingId::Upscaler, value::UPSCALER_DLSS)
                .with(SettingId::RayReconstruction, value::ON)
                .with(SettingId::RtGiUltra, value::ON)
                .with(SettingId::PathTracing, value::PT_FULL);
            let mut r = Rig::new(on);
            r.open_settled();
            r.host.holds.push((SettingId::PathTracing, value::PT_OFF));
            r.shell.write(id, off, false, r.t, &mut r.host).unwrap();
            assert_eq!(r.shell.settings().get(SettingId::PathTracing), value::PT_OFF, "{id:?}");
            assert_eq!(r.shell.effective(SettingId::PathTracing), When::Reset, "{id:?}");
            assert_eq!(r.shell.restart.applied().get(SettingId::PathTracing), value::PT_OFF, "{id:?}");
            assert!(r.shell.pending_restart().is_empty(), "{id:?}: {:?}", r.shell.pending_restart());
        }
    }

    #[test]
    fn a_choice_that_is_not_running_shows_why_until_it_runs() {
        for (id, v) in [(SettingId::PathTracing, value::PT_FULL), (SettingId::StandaloneRtao, value::ON)] {
            let mut r = Rig::new(Rig::quiet_boot().with(id, v));
            r.open_settled();
            assert_eq!(r.shell.view().held[id.index()], None);
            r.host.held_back.push((id, "waiting for its upscaler"));
            r.shell.tick(r.t + 0.1, &mut r.host);
            assert_eq!(r.shell.view().held[id.index()], Some("waiting for its upscaler"));
            r.host.held_back.clear();
            r.shell.tick(r.t + 0.2, &mut r.host);
            assert_eq!(r.shell.view().held[id.index()], None);
        }
    }

    #[test]
    fn the_running_bvh_tier_is_read_each_time_the_menu_opens() {
        let spec = SettingId::RawBvhQuality.spec();
        assert_eq!((spec.label, spec.options.last()), ("RT BVH Quality", Some(&"Ultra+ (Tier 4)")));
        let mut r = Rig::quiet();
        r.open_settled();
        assert_eq!(r.shell.view().running_bvh, None);
        let mut r = Rig::quiet();
        r.host.running_bvh = Some("Running: Ultra+ (Tier 4)");
        r.open_settled();
        assert_eq!(r.shell.view().running_bvh, Some("Running: Ultra+ (Tier 4)"));
    }

    #[test]
    fn the_standalone_ray_tracing_switches_change_nothing_else_and_need_no_restart() {
        for (switch, when) in [
            (SettingId::StandaloneRtao, When::Reset),
            (SettingId::RtDistantFull, When::Now),
        ] {
            let mut r = Rig::quiet();
            r.open_settled();
            let others = || SettingId::ALL.into_iter().filter(|&id| id != switch);
            let before: Vec<u16> = others().map(|id| r.shell.settings().get(id)).collect();
            r.shell.write(switch, value::ON, false, r.t, &mut r.host).unwrap();
            assert!(r.shell.settings().is_on(switch));
            assert_eq!(r.shell.effective(switch), when);
            assert_eq!(others().map(|id| r.shell.settings().get(id)).collect::<Vec<_>>(), before);
            assert!(r.shell.pending_restart().is_empty(), "{:?}", r.shell.pending_restart());
        }
    }

    #[test]
    fn turning_path_tracing_on_adopts_its_prerequisites_without_a_restart_banner() {
        let mut r = Rig::quiet();
        r.open_settled();
        r.host.holds.extend([
            (SettingId::Upscaler, value::UPSCALER_DLSS),
            (SettingId::RayReconstruction, value::ON),
            (SettingId::RtQuality, value::RT_CRISP),
            (SettingId::RtGiUltra, value::ON),
        ]);
        r.shell.write(SettingId::PathTracing, value::PT_LITE, false, r.t, &mut r.host).unwrap();
        for id in [SettingId::RayReconstruction, SettingId::RtGiUltra] {
            assert!(r.shell.settings().is_on(id), "{id:?}");
        }
        assert_eq!(r.shell.settings().get(SettingId::RtQuality), value::RT_CRISP);
        assert!(r.shell.pending_restart().is_empty(), "{:?}", r.shell.pending_restart());
    }

    #[test]
    fn a_loaded_template_leaves_only_its_restart_rows_pending() {
        let mut r = Rig::quiet();
        r.open_settled();
        let live = r.shell.settings().with(SettingId::RtGiUltra, value::ON);
        let loaded = live.with(SettingId::GraphicsPreset, 1).with(SettingId::StreamlineFg, 2);
        r.host.held = Some(loaded);
        r.shell.write(SettingId::GraphicsPreset, 1, false, r.t, &mut r.host).unwrap();
        assert_eq!(r.shell.pending_restart().iter().collect::<Vec<_>>(), [SettingId::StreamlineFg]);
    }

    #[test]
    fn the_closed_gate_is_empty_before_and_after_a_full_open_close_cycle() {
        let mut r = Rig::quiet();
        r.advance(0.016);
        r.assert_closed_gate();
        r.key(Key::F10);
        r.advance(0.3);
        assert_ne!(r.build(), 0);
        assert!(!r.packet.glass().is_empty());
        r.key(Key::F9);
        r.advance(0.3);
        r.build();
        r.key(Key::Escape);
        r.key(Key::F9);
        r.key(Key::F9);
        assert_eq!(r.shell.hud_mode(), HudMode::Off);
        r.advance(0.05);
        assert!(!r.shell.is_idle());
        r.advance(3.0);
        r.assert_closed_gate();
    }

    #[test]
    fn keyboard_and_pad_wrap_focus_but_wheel_stops_at_the_edge() {
        let mut r = Rig::quiet();
        r.open_settled();
        r.shell.set_focus(0, r.t, true);
        r.shell.scroll(1, r.t);
        assert_eq!(r.shell.focus, 0);
        r.key(Key::Up);
        assert_eq!(r.shell.focus, r.shell.exit_game_slot());
        r.key(Key::Down);
        assert_eq!(r.shell.focus, 0);
        r.pad(PadButton::DpadUp);
        assert_eq!(r.shell.focus, r.shell.focus_slots() - 1);
        r.pad(PadButton::DpadDown);
        assert_eq!(r.shell.focus, 0);
    }

    #[test]
    fn arrows_cycle_choices_and_stop_at_both_slider_ends() {
        for id in [SettingId::Refresh, SettingId::Sharpening] {
            let last = id.spec().options.len() as u16 - 1;
            for (start, key, wrapped) in [(0, Key::Left, last), (last, Key::Right, 0)] {
                let mut r = Rig::new(Rig::quiet_boot().with(id, start));
                r.open_settled();
                r.focus(id);
                r.key(key);
                let expected = if id.spec().control == Control::Slider { start } else { wrapped };
                assert_eq!(r.shell.settings.get(id), expected, "{id:?} {key:?}");
            }
        }
    }

    #[test]
    fn fresh_settings_show_the_compact_hud() {
        let mut r = Rig::new(Settings::defaults());
        assert_eq!(r.shell.hud_mode(), HudMode::Compact);
        assert_ne!(r.build() & larp_ui::primitives::SLOT_CORNER, 0);
    }

    #[test]
    fn storage_warning_renders_once_after_loading_and_expires() {
        let mut r = Rig::quiet();
        r.shell.set_pause_state(GamePauseState::Loading, 0.0);
        r.shell.queue_storage_warning();
        r.advance(25.0);
        assert_eq!(r.build(), 0);
        assert!(r.host.toasts.is_empty());
        r.shell.set_pause_state(GamePauseState::Playing, r.t);
        assert!(r.shell.needs_tick());
        r.advance(0.016);
        r.advance(9.0);
        assert_eq!(r.shell.view().notice_kind, ToastKind::StorageWarning);
        assert_eq!(r.build(), larp_ui::primitives::SLOT_TOP);
        r.advance(4.0);
        assert_eq!(r.build(), 0);
        assert_eq!(r.host.toasts, [ToastKind::StorageWarning]);
    }

    #[test]
    fn the_storage_warning_waits_for_the_boot_hint_then_shows_for_ten_seconds() {
        let mut r = Rig::new(Settings::defaults().with(SettingId::PerfHud, value::HUD_OFF));
        r.shell.set_pause_state(GamePauseState::Loading, 0.0);
        r.shell.queue_storage_warning();
        r.advance(25.0);
        r.shell.set_pause_state(GamePauseState::Playing, r.t);
        let playing = r.t;
        let mut seen = Vec::new();
        while r.t < playing + 20.0 {
            r.advance(0.05);
            let view = r.shell.view();
            assert!(view.hint == 0.0 || view.notice == 0.0, "both toasts at +{:.2} s", r.t - playing);
            seen.push((r.t - playing, r.shell.hint.shown(r.t), r.shell.notice.shown(r.t)));
            assert!(r.shell.needs_tick() || r.host.toasts.len() == 2);
        }
        assert_eq!(r.host.toasts, [ToastKind::BootHint, ToastKind::StorageWarning]);
        let span = |shown: fn(&(f64, bool, bool)) -> bool| {
            let at: Vec<f64> = seen.iter().filter(|s| shown(s)).map(|s| s.0).collect();
            (at[0], at[at.len() - 1])
        };
        let (hint_from, hint_to) = span(|s| s.1);
        let (warning_from, warning_to) = span(|s| s.2);
        assert!(hint_from < 0.1 && (3.9..4.1).contains(&hint_to), "{hint_from} {hint_to}");
        assert!(warning_from > hint_to && warning_from < 5.5, "{warning_from}");
        assert!((9.8..10.1).contains(&(warning_to - warning_from)), "{warning_from} {warning_to}");
        assert_eq!(r.build(), 0);
    }

    #[test]
    fn the_classic_menu_style_shows_the_storage_warning_and_saves_the_boot_hint() {
        let mut r = Rig::new(Settings::defaults().with(SettingId::PerfHud, value::HUD_OFF));
        r.shell.set_prewarm_only(true);
        r.shell.set_pause_state(GamePauseState::Loading, 0.0);
        r.shell.queue_storage_warning();
        r.advance(25.0);
        assert!(!r.shell.needs_tick());
        r.shell.set_pause_state(GamePauseState::Playing, r.t);
        assert!(r.shell.needs_tick());
        r.advance(0.016);
        r.advance(1.0);
        assert_eq!(r.host.toasts, [ToastKind::StorageWarning]);
        assert_eq!(r.build(), larp_ui::primitives::SLOT_TOP);
        r.advance(13.0);
        assert!(!r.shell.needs_tick());
        r.shell.set_prewarm_only(false);
        r.advance(0.016);
        assert_eq!(r.host.toasts, [ToastKind::StorageWarning, ToastKind::BootHint]);
    }

    #[test]
    fn a_style_change_during_the_boot_hint_never_strands_the_storage_warning() {
        let mut r = Rig::new(Settings::defaults().with(SettingId::PerfHud, value::HUD_OFF));
        r.shell.set_pause_state(GamePauseState::Playing, 0.0);
        r.shell.queue_storage_warning();
        r.advance(0.016);
        assert!(r.shell.hint_visible());
        r.shell.set_prewarm_only(true);
        assert!(r.shell.needs_tick());
        r.advance(0.016);
        assert_eq!(r.host.toasts, [ToastKind::BootHint, ToastKind::StorageWarning]);
    }

    #[test]
    fn toasts_shown_together_stack_without_touching() {
        let mut r = Rig::new(Settings::defaults().with(SettingId::PerfHud, value::HUD_OFF));
        r.shell.set_pause_state(GamePauseState::Playing, 0.0);
        r.advance(0.016);
        r.shell.notify(ToastKind::StorageWarning, 10.0, r.t, &mut r.host);
        r.advance(2.0);
        assert!(r.shell.hint_visible() && r.shell.notice.shown(r.t));
        let tops = |r: &mut Rig| {
            assert_eq!(r.build(), larp_ui::primitives::SLOT_TOP);
            let mut spans: Vec<[i32; 2]> = r.packet.glass().iter().map(|g| [g.rect[1], g.rect[3]]).collect();
            spans.sort_unstable();
            spans
        };
        let both = tops(&mut r);
        assert_eq!(both.len(), 2, "{both:?}");
        assert!(both[0][1] < both[1][0], "{both:?}");
        r.advance(5.0);
        let alone = tops(&mut r);
        assert_eq!(alone, [both[0]], "the notice takes the top row once the hint is gone");
    }

    fn assert_toasts_never_touch(hud: u16, style: u16, spec: OutputSpec, notice_at: f64, notice_seconds: f64, achievement: bool) {
        use crate::achievements::{AchievementTier, AchievementToastPosition};
        use crate::line::Line;
        use larp_ui::primitives::{SLOT_CORNER, SLOT_TOP};

        const TICK: f64 = 1.0 / 120.0;
        let settings = Settings::defaults()
            .with(SettingId::PerfHud, hud)
            .with(SettingId::PerfOverlayStyle, style);
        let mut r = Rig::with_spec(settings, spec);
        r.shell.set_perf_status(PerfStatus {
            hud_corner: crate::telemetry::HudCorner::TopCenter,
            ..PerfStatus::default()
        });
        r.shell.set_pause_state(GamePauseState::Loading, 0.0);
        r.advance(1.0);
        let hint_at = r.t + 1.0;
        let mut notified = false;
        let mut together = [0; 4];
        while r.t < hint_at + 9.0 {
            r.advance(TICK);
            if r.t >= hint_at && r.shell.pause != GamePauseState::Playing {
                r.shell.set_pause_state(GamePauseState::Playing, r.t);
            }
            if r.t >= hint_at + notice_at && !notified {
                notified = true;
                r.shell.notify(ToastKind::StorageWarning, notice_seconds, r.t, &mut r.host);
                if achievement {
                    r.shell.push_achievement_toast(
                        AchievementNotice {
                            id: 1,
                            title: Line::format(format_args!("Keys Arrival")),
                            subtitle: Line::format(format_args!("Achievement Unlocked · 10G")),
                            gamerscore: 10,
                            tier: AchievementTier::Bronze,
                            secret: false,
                            progress_only: false,
                            position: AchievementToastPosition::TopCenter,
                        },
                        r.t,
                    );
                }
            }
            r.build();
            let at = format!("hud {hud} style {style} notice {notice_at} at {:.4} s", r.t - hint_at);
            let rects = |slot: u32| -> Vec<[i32; 4]> {
                r.packet.glass().iter().filter(|g| g.slot == slot).map(|g| g.rect).collect()
            };
            let toasts = rects(SLOT_TOP);
            let panels = rects(SLOT_CORNER);
            assert_eq!(panels.is_empty(), hud == value::HUD_OFF, "{at}");
            together[toasts.len()] += 1;
            for (i, a) in toasts.iter().enumerate() {
                assert!(a[1] > 0, "{at}: {a:?} reaches the top edge");
                for b in toasts[i + 1..].iter().chain(&panels) {
                    let apart = a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1];
                    assert!(apart, "{at}: {a:?} crosses {b:?}");
                }
            }
        }
        assert!(together[2] >= 20, "{together:?}");
        assert_eq!(together[3] >= 20, achievement, "{together:?}");
        assert_eq!(r.shell.toast_state(), ToastState::Hidden);
    }

    #[test]
    fn overlapping_toasts_never_touch_on_any_frame_of_their_entrance_or_exit() {
        for (hud, style) in [
            (value::HUD_OFF, value::PERF_STYLE_MODERN),
            (value::HUD_COMPACT, value::PERF_STYLE_MODERN),
            (value::HUD_EXPANDED, value::PERF_STYLE_MODERN),
            (value::HUD_COMPACT, value::PERF_STYLE_CLASSIC),
            (value::HUD_EXPANDED, value::PERF_STYLE_CLASSIC),
        ] {
            assert_toasts_never_touch(hud, style, SPEC, 1.5, 1.0, false);
            assert_toasts_never_touch(hud, style, SPEC, 3.95, 2.0, false);
            assert_toasts_never_touch(hud, style, SPEC, -0.5, 2.0, false);
            assert_toasts_never_touch(hud, style, SPEC, 0.0, 2.0, true);
            assert_toasts_never_touch(hud, style, SPEC_4K, 1.5, 4.0, true);
        }
    }

    #[test]
    fn the_boot_hint_shows_once_and_fades_at_four_seconds() {
        let mut r = Rig::new(Settings::defaults().with(SettingId::PerfHud, value::HUD_OFF));
        r.shell.set_pause_state(GamePauseState::Loading, 0.0);
        assert!(!r.shell.needs_tick());
        r.shell.set_pause_state(GamePauseState::Playing, 0.0);
        assert!(r.shell.is_idle() && r.shell.needs_tick());
        r.advance(0.016);
        assert!(r.shell.hint_visible());
        assert!(r.shell.needs_tick());
        assert_eq!(r.host.toasts, vec![ToastKind::BootHint]);
        r.advance(3.9);
        assert!(r.shell.hint_visible());
        assert_eq!(r.build(), larp_ui::primitives::SLOT_TOP);
        r.advance(0.2);
        assert!(!r.shell.hint_visible());
        assert_eq!(r.shell.toast_state(), ToastState::Visible);
        r.advance(2.0);
        assert_eq!(r.shell.toast_state(), ToastState::Hidden);
        r.shell.set_pause_state(GamePauseState::Loading, r.t);
        r.shell.set_pause_state(GamePauseState::Playing, r.t);
        r.advance(0.5);
        assert!(!r.shell.hint_visible());
        assert_eq!(r.host.toasts.len(), 1);
        assert!(!r.shell.needs_tick());
        r.assert_closed_gate();
    }

    #[test]
    fn a_closed_sheet_ticks_until_a_notice_finishes_fading() {
        let mut r = Rig::quiet();
        assert!(!r.shell.needs_tick());
        r.shell.notify(ToastKind::Undone, 1.0, r.t, &mut r.host);
        assert!(r.shell.needs_tick());
        r.advance(0.5);
        assert_eq!(r.shell.toast_state(), ToastState::Visible);
        r.advance(0.6);
        assert!(r.shell.needs_tick());
        r.advance(3.0);
        assert_eq!(r.shell.toast_state(), ToastState::Hidden);
        assert!(!r.shell.needs_tick());
    }

    #[test]
    fn every_reachable_tab_draws_its_whole_label_however_the_sheet_opens() {
        const SPECS: [(u32, u32); 6] =
            [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (3440, 1440), (5120, 1440)];
        let opens = [GamePauseState::Playing, GamePauseState::NativePauseMenu]
            .into_iter()
            .flat_map(|pause| [(pause, false), (pause, true)]);
        for (pause, by_pad) in opens {
            for (width, height) in SPECS {
                for (achievements, tabs) in [(true, &Tab::ALL[..]), (false, &Tab::ALL[..5])] {
                    let case = format!("{width}x{height} {pause:?} by_pad={by_pad} achievements={achievements}");
                    let mut r = Rig::with_spec(Rig::quiet_boot(), OutputSpec::new(width, height, 1));
                    let mut snapshot = AchievementsSnapshot::default();
                    snapshot.settings.enabled = achievements;
                    r.host.achievements = Some(snapshot);
                    r.shell.set_pause_state(pause, r.t);
                    r.advance(1.0);
                    r.open_by(by_pad);
                    assert_eq!(r.shell.sheet_state(), SheetState::Open, "{case}");
                    assert_eq!(r.shell.tab(), Tab::Graphics, "{case}");
                    r.assert_tab_bar(tabs, &case);
                    let mut at = 0;
                    for (button, delta) in [(PadButton::Rb, 1), (PadButton::Lb, tabs.len() - 1)] {
                        for _ in 0..=tabs.len() {
                            at = (at + delta) % tabs.len();
                            r.pad(button);
                            assert_eq!(r.shell.tab(), tabs[at], "{case}");
                            r.assert_tab_bar(tabs, &case);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_native_pause_menu_takes_over_from_the_sheet_without_a_panel() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        r.shell
            .set_pause_state(GamePauseState::NativePauseMenu, r.t);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
        r.advance(1.5);
        assert_eq!(r.build(), 0);
        assert_eq!(r.key(Key::Escape), Verdict::Pass);
        assert_eq!(r.key(Key::Enter), Verdict::Pass);
        r.key(Key::F10);
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        r.shell.set_pause_state(GamePauseState::Cutscene, r.t);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
        assert_eq!(r.key(Key::F10), Verdict::Pass);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
    }

    #[test]
    fn f10_opens_the_fallback_and_esc_and_b_return_to_native_pause() {
        let mut r = Rig::quiet();
        r.shell.set_pause_state(GamePauseState::NativePauseMenu, r.t);
        r.advance(2.0);
        assert_eq!(r.build(), 0);
        let shown = r.packet.stamp();
        assert_eq!(r.click((5.0, 5.0), shown), Verdict::Pass);
        assert_eq!(r.key(Key::F10), Verdict::Consume);
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        assert_eq!(r.shell.pause_state(), GamePauseState::NativePauseMenu);
        assert_eq!(r.shell.tab(), Tab::Graphics);
        assert_eq!(r.key(Key::Escape), Verdict::Consume);
        assert_eq!(r.key(Key::F10), Verdict::Consume);
        r.pad(PadButton::B);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
        r.key(Key::F10);
        r.send(InputKind::FocusLost);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
    }

    #[test]
    fn screenshot_completion_toasts_with_the_sheet_closed() {
        use crate::{host::ScreenshotNotice, line::Line};

        let mut r = Rig::quiet();
        let notice = ScreenshotNotice::Saved(Line::format(format_args!("screenshots/example.png")));
        r.host.shot_done = Some(notice);
        r.advance(0.2);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
        assert_eq!(r.shell.view().notice_kind, ToastKind::Screenshot(notice));
        assert_eq!(r.host.toasts, [ToastKind::Screenshot(notice)]);
        r.advance(bundle::TOAST_S + 1.0);
        r.assert_closed_gate();
    }

    #[test]
    fn the_classic_menu_style_still_shows_toasts_but_never_the_sheet() {
        use crate::{host::ScreenshotNotice, line::Line};

        let mut r = Rig::quiet();
        r.shell.set_prewarm_only(true);
        assert!(r.shell.is_idle());
        let notice = ScreenshotNotice::Saved(Line::format(format_args!("screenshots/example.png")));
        r.host.shot_done = Some(notice);
        r.advance(0.2);
        assert!(!r.shell.is_idle(), "a pending toast keeps the overlay drawing in the classic style");
        r.advance(0.3);
        let view = r.shell.view();
        assert!(view.notice > 0.0, "the screenshot toast shows");
        assert_eq!((view.sheet, view.sheet_open, view.hint), (0.0, false, 0.0));
        r.advance(bundle::TOAST_S + 1.0);
        assert!(r.shell.is_idle());
    }

    #[test]
    fn picking_the_classic_menu_style_saves_it_and_closes_the_sheet() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        r.focus(SettingId::OverlayStyle);
        r.key(Key::Right);
        assert_eq!(r.host.persisted.last(), Some(&(SettingId::OverlayStyle, value::OVERLAY_STYLE_CLASSIC)));
        assert_eq!(r.shell.sheet_state(), SheetState::Closed, "the classic menu takes F10 from here");
    }

    #[test]
    fn the_pause_menu_chord_hands_the_forwarded_select_release_back_to_the_game() {
        let mut r = Rig::quiet();
        r.shell
            .set_pause_state(GamePauseState::NativePauseMenu, r.t);
        assert_eq!(r.pad_edge(PadButton::Select, true), Verdict::Pass);
        r.t += 0.05;
        assert_eq!(r.pad_edge(PadButton::Start, true), Verdict::Consume);
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        r.t += 0.2;
        assert_eq!(r.pad_edge(PadButton::Select, false), Verdict::Pass);
        assert_eq!(r.pad_edge(PadButton::Start, false), Verdict::Consume);
        assert!(!r.shell.input().game_holds_anything());
    }

    #[test]
    fn space_peek_keeps_hud_and_selection_and_blocks_panel_inputs() {
        use crate::input::SPACE;
        use larp_ui::primitives::{SLOT_CORNER, SLOT_MIDDLE};

        let mut r = Rig::new(Rig::quiet_boot().with(SettingId::PerfHud, value::HUD_COMPACT));
        r.key(Key::F10);
        r.key(Key::Down);
        r.advance(1.0);
        let before = r.shell.view();
        let shown = r.build();
        assert_ne!(shown & SLOT_MIDDLE, 0);
        assert_ne!(shown & SLOT_CORNER, 0);

        assert_eq!(r.press(SPACE, true), Verdict::Consume);
        r.key(Key::Down);
        r.key(Key::Enter);
        r.pad(PadButton::A);
        r.advance(1.0);
        let hidden = r.build();
        assert_eq!(hidden & SLOT_MIDDLE, 0);
        assert_ne!(hidden & SLOT_CORNER, 0);
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        assert_eq!(r.shell.view().focus, before.focus);
        assert!(r.host.persisted.is_empty());

        assert_eq!(r.press(SPACE, false), Verdict::Consume);
        assert_ne!(r.build() & SLOT_MIDDLE, 0);
        assert_eq!(r.shell.view().focus, before.focus);
    }

    #[test]
    fn start_peek_waits_for_the_chord_and_returns_on_release_or_disconnect() {
        use crate::input::CHORD_WINDOW_S;

        let mut r = Rig::quiet();
        r.pad_edge(PadButton::Select, true);
        r.pad_edge(PadButton::Start, true);
        r.advance(1.0);
        assert!(r.shell.view().sheet_open, "opening chord does not peek");
        r.pad_edge(PadButton::Select, false);
        r.pad_edge(PadButton::Start, false);
        let before = r.shell.view().focus;

        for disconnect in [false, true] {
            assert_eq!(r.pad_edge(PadButton::Start, true), Verdict::Consume);
            assert!(r.shell.view().sheet_open, "wait for a possible closing chord");
            r.advance(CHORD_WINDOW_S + 0.01);
            assert!(!r.shell.view().sheet_open);
            r.pad(PadButton::A);
            if disconnect {
                r.send(InputKind::ControllerDisconnected);
            } else {
                assert_eq!(r.pad_edge(PadButton::Start, false), Verdict::Consume);
            }
            assert!(r.shell.view().sheet_open);
            assert_eq!(r.shell.view().focus, before);
            assert!(r.host.persisted.is_empty());
        }

        r.pad_edge(PadButton::Start, true);
        r.pad_edge(PadButton::Select, true);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
    }

    #[test]
    fn space_types_into_search_without_peeking() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        r.key(Key::Other(0xbf));
        r.key(Key::Other(0x41));
        r.press(crate::input::SPACE, true);
        assert!(r.shell.view().sheet_open);
        assert_eq!(r.shell.view().query.as_str(), "a ");
        assert!(r.host.persisted.is_empty());
    }

    #[test]
    fn f9_cycles_the_hud_through_the_single_write_path() {
        let mut r = Rig::quiet();
        let mut seen = Vec::new();
        for _ in 0..3 {
            r.key(Key::F9);
            seen.push(r.shell.hud_mode());
        }
        assert_eq!(seen, [HudMode::Compact, HudMode::Expanded, HudMode::Off]);
        let writes: Vec<_> = r
            .host
            .applied
            .iter()
            .filter(|w| w.0 == SettingId::PerfHud)
            .map(|w| w.1)
            .collect();
        assert_eq!(writes, [1, 2, 0]);
        assert_eq!(r.host.persisted.len(), 3);
    }

    #[test]
    fn auto_fix_repairs_flashes_and_undo_restores_through_the_host() {
        let boot = Rig::quiet_boot()
            .with(SettingId::RayReconstruction, value::ON)
            .with(SettingId::Upscaler, 1);
        let mut r = Rig::new(boot);
        r.key(Key::F10);
        assert_eq!(r.shell.truth().first().map(|(f, _)| f), Some(Feature::RayReconstruction));
        r.key(Key::X);
        assert!(r.shell.truth().is_empty());
        assert_eq!(r.shell.settings().get(SettingId::Upscaler), value::UPSCALER_DLSS);
        assert_eq!(r.shell.settings().get(SettingId::RayReconstruction), value::ON);
        assert!(r.shell.flash_level(SettingId::Upscaler) > 0.99);
        assert!(r.shell.undo_available());
        assert_eq!(r.host.toasts, vec![ToastKind::AutoFixed]);
        r.advance(0.5);
        assert!(r.shell.flash_level(SettingId::Upscaler) < 0.3);
        r.key(Key::X);
        assert_eq!(r.shell.truth().first().map(|(f, _)| f), Some(Feature::RayReconstruction));
        assert_eq!(r.host.undone, vec![vec![(SettingId::Upscaler, 1)]]);
        assert_eq!(r.host.toasts, vec![ToastKind::AutoFixed, ToastKind::Undone]);
        assert!(!r.shell.undo_available());
    }

    #[test]
    fn auto_fix_clears_every_blocked_feature_in_one_press() {
        let boot = Rig::quiet_boot()
            .with(SettingId::RayReconstruction, value::ON)
            .with(SettingId::Upscaler, 1)
            .with(SettingId::Hdr, value::ON);
        let mut r = Rig::new(boot);
        r.host.caps = Some(SystemCaps { hdr_capable: false, ..crate::showcase::rtx_50_caps() });
        r.key(Key::F10);
        assert_eq!(r.shell.truth().count(), 2);
        r.key(Key::X);
        assert!(r.shell.truth().is_empty());
        assert_eq!(r.shell.settings().get(SettingId::Hdr), value::OFF);
        r.key(Key::X);
        assert_eq!(r.shell.truth().count(), 2);
        assert_eq!(r.shell.settings(), &boot);
    }

    #[test]
    fn an_adjusted_feature_shows_a_card_without_a_fix_and_x_stays_undo_only() {
        let boot = Rig::quiet_boot()
            .with(SettingId::Vsync, value::ON)
            .with(SettingId::FrameGen, value::FG_3X);
        let mut r = Rig::new(boot);
        r.host.caps = Some(SystemCaps { refresh_hz: Some(60), ..crate::showcase::rtx_50_caps() });
        r.open_settled();
        let truth = r.shell.truth();
        assert!(matches!(truth.status(Feature::FrameGen), Status::Adjusted(_)), "{truth:?}");
        assert_eq!(truth.first_fix(), None);
        assert!(truth.involves(SettingId::FrameGen));
        r.build();
        assert!(r.packet.hits().iter().all(|h| h.node != node::FIX));
        r.key(Key::X);
        assert_eq!(r.shell.settings(), &boot);
        assert!(r.host.persisted.is_empty());
    }

    #[test]
    fn without_a_host_pipeline_no_feature_is_flagged() {
        let boot = Rig::quiet_boot()
            .with(SettingId::RayReconstruction, value::ON)
            .with(SettingId::Upscaler, 1);
        let mut r = Rig::new(boot);
        r.host.no_pipeline = true;
        r.key(Key::F10);
        assert!(r.shell.truth().is_empty());
        r.key(Key::X);
        assert_eq!(r.shell.settings(), &boot);
    }

    #[test]
    fn a_locked_row_keeps_its_feature_flagged_but_offers_no_fix() {
        let boot = Rig::quiet_boot()
            .with(SettingId::RayReconstruction, value::ON)
            .with(SettingId::Upscaler, 1)
            .with(SettingId::Reflex, 0);
        let mut r = Rig::new(boot);
        r.host.caps = Some(SystemCaps { gpu_vendor: GpuVendor::Amd, nvidia_arch: NvidiaArch::None, ..crate::showcase::rtx_50_caps() });
        r.host.fixed = vec![SettingId::RayReconstruction];
        r.host.intent = Some(PipelineIntent { ray_reconstruction: true, ..PipelineIntent::default() });
        r.key(Key::F10);
        let truth = r.shell.truth();
        assert!(matches!(truth.status(Feature::RayReconstruction), Status::Blocked { fix: None, .. }), "{truth:?}");
        r.key(Key::X);
        assert_eq!(r.shell.settings(), &boot);
    }

    #[test]
    fn a_manual_edit_after_auto_fix_retires_the_undo_and_keeps_the_toast_honest() {
        let boot = Rig::quiet_boot().with(SettingId::FrameGen, value::FG_2X).with(SettingId::StreamlineFg, 1);
        let mut r = Rig::new(boot);
        r.key(Key::F10);
        r.key(Key::X);
        assert_eq!(r.shell.settings().get(SettingId::FrameGen), value::FG_OFF);
        assert!(r.shell.undo_available());
        r.focus(SettingId::FrameGen);
        r.key(Key::Right);
        assert_eq!(r.shell.settings().get(SettingId::FrameGen), value::FG_2X);
        assert!(!r.shell.undo_available());
        assert!(!r.shell.view().undo_live);
        let undone = r.host.undone.len();
        r.key(Key::X);
        assert_eq!(r.shell.settings().get(SettingId::FrameGen), value::FG_OFF);
        assert_eq!(r.host.undone.len(), undone);
        let v = r.shell.view();
        assert_eq!(v.notice_kind, ToastKind::AutoFixed);
        assert_eq!(
            v.fixed.get(0),
            Some((SettingId::FrameGen, value::FG_2X, value::FG_OFF))
        );
    }

    #[test]
    fn closing_the_sheet_hides_undo_and_x_reaches_the_game() {
        let boot = Rig::quiet_boot()
            .with(SettingId::RayReconstruction, value::ON)
            .with(SettingId::Upscaler, 1);
        let mut r = Rig::new(boot);
        r.key(Key::F10);
        r.key(Key::X);
        assert!(r.shell.undo_available());
        r.key(Key::Escape);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
        assert!(!r.shell.undo_available());
        assert!(!r.shell.view().undo_live);
        assert_eq!(r.key(Key::X), Verdict::Pass);
        assert!(r.host.undone.is_empty());
        assert_eq!(r.shell.settings().get(SettingId::Upscaler), value::UPSCALER_DLSS);
    }

    #[test]
    fn the_restart_banner_tracks_running_values_and_respects_later() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        r.shell.set_tab(Tab::DisplayHdr, r.t);
        r.focus(SettingId::Hdr);
        r.key(Key::Right);
        assert_eq!(r.shell.pending_restart().count(), 1);
        assert!(r.shell.restart_banner_visible());
        r.key(Key::Left);
        assert!(r.shell.pending_restart().is_empty());
        assert!(!r.shell.restart_banner_visible());
        r.key(Key::Right);
        r.advance(0.5);
        r.build();
        let later = r.hit_center(node::LATER, None);
        let stamp = r.packet.stamp();
        r.click(later, stamp);
        assert!(!r.shell.restart_banner_visible());
        assert_eq!(r.shell.pending_restart().count(), 1);
    }

    #[test]
    fn a_host_that_cannot_apply_live_downgrades_the_badge_and_counts_as_a_restart() {
        let mut r = Rig::quiet();
        r.host.force_restart = Some(SettingId::Hdr);
        r.key(Key::F10);
        r.shell.set_tab(Tab::DisplayHdr, r.t);
        r.focus(SettingId::Hdr);
        r.key(Key::Enter);
        assert_eq!(r.shell.effective(SettingId::Hdr), When::Start);
        assert!(r.shell.pending_restart().contains(SettingId::Hdr));
    }

    #[test]
    fn a_live_value_put_back_to_boot_is_pending_once_the_host_downgrades_it() {
        let boot = Rig::quiet_boot().with(SettingId::Sharpening, 1);
        let mut r = Rig::new(boot);
        r.key(Key::F10);
        r.focus(SettingId::Sharpening);
        r.key(Key::Right);
        assert_eq!(r.shell.settings().get(SettingId::Sharpening), 2);
        assert_eq!(r.shell.effective(SettingId::Sharpening), When::Now);
        assert!(r.shell.pending_restart().is_empty());
        r.host.force_restart = Some(SettingId::Sharpening);
        r.key(Key::Left);
        assert_eq!(r.shell.settings().get(SettingId::Sharpening), 1);
        assert_eq!(r.shell.effective(SettingId::Sharpening), When::Start);
        assert_eq!(r.shell.pending_restart().count(), 1);
        assert!(r.shell.pending_restart().contains(SettingId::Sharpening));
        assert!(r.shell.restart_banner_visible());
    }

    #[test]
    fn a_host_apply_error_rolls_back_persists_nothing_and_says_so() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        r.focus(SettingId::Sharpening);
        let before = *r.shell.settings();
        r.host.fail_apply = Some(SettingId::Sharpening);
        r.key(Key::Right);
        assert_eq!(r.shell.settings(), &before);
        assert!(r.host.applied.is_empty());
        assert!(r.host.persisted.is_empty());
        assert!(r.shell.pending_restart().is_empty());
        assert_eq!(
            r.host.toasts,
            vec![ToastKind::ApplyFailed(SettingId::Sharpening)]
        );
        assert_eq!(
            r.shell.view().notice_kind,
            ToastKind::ApplyFailed(SettingId::Sharpening)
        );
    }

    #[test]
    fn a_failed_auto_fix_keeps_the_conflict_and_offers_no_undo() {
        let boot = Rig::quiet_boot()
            .with(SettingId::RayReconstruction, value::ON)
            .with(SettingId::Upscaler, 1);
        let mut r = Rig::new(boot);
        r.host.fail_apply = Some(SettingId::Upscaler);
        r.key(Key::F10);
        r.key(Key::X);
        assert_eq!(r.shell.truth().first().map(|(f, _)| f), Some(Feature::RayReconstruction));
        assert!(!r.shell.undo_available());
        assert!(r.host.persisted.is_empty());
        assert_eq!(
            r.host.toasts,
            vec![ToastKind::ApplyFailed(SettingId::Upscaler)]
        );
    }

    #[test]
    fn a_persist_error_keeps_the_live_value_and_never_claims_it_was_saved() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        r.focus(SettingId::Sharpening);
        r.host.fail_persist = Some(SettingId::Sharpening);
        r.key(Key::Right);
        assert_eq!(r.shell.settings().get(SettingId::Sharpening), 1);
        assert_eq!(r.host.applied.len(), 1);
        assert!(r.host.persisted.is_empty());
        assert_eq!(
            r.host.toasts,
            vec![ToastKind::SaveFailed(SettingId::Sharpening)]
        );
        assert_eq!(
            r.shell.view().notice_kind,
            ToastKind::SaveFailed(SettingId::Sharpening)
        );
        r.advance(0.3);
        r.build();
        assert!(r.shell.toast_state() == ToastState::Visible);
    }

    #[test]
    fn a_hud_change_the_host_defers_to_restart_has_no_live_effect() {
        let mut r = Rig::quiet();
        r.host.force_restart = Some(SettingId::PerfHud);
        r.key(Key::F9);
        assert_eq!(
            r.shell.settings().get(SettingId::PerfHud),
            value::HUD_COMPACT
        );
        assert_eq!(r.shell.hud_mode(), HudMode::Off);
        assert!(r.shell.pending_restart().contains(SettingId::PerfHud));
        r.advance(1.0);
        assert_eq!(r.shell.view().hud_vis, 0.0);
        assert!(r.shell.is_idle());
        assert_eq!(r.build(), 0);
    }

    #[test]
    fn f9_after_a_deferred_hud_change_cycles_from_the_requested_mode() {
        let mut r = Rig::quiet();
        r.host.force_restart = Some(SettingId::PerfHud);
        let mut requested = Vec::new();
        for _ in 0..3 {
            r.key(Key::F9);
            requested.push(r.shell.settings().get(SettingId::PerfHud));
            assert_eq!(r.shell.hud_mode(), HudMode::Off);
        }
        assert_eq!(
            requested,
            [value::HUD_COMPACT, value::HUD_EXPANDED, value::HUD_OFF]
        );
        let writes: Vec<_> = r
            .host
            .applied
            .iter()
            .filter(|w| w.0 == SettingId::PerfHud)
            .map(|w| w.1)
            .collect();
        assert_eq!(writes, [1, 2, 0]);
    }

    #[test]
    fn reduce_motion_snaps_hud_visibility_and_morph_without_animating() {
        let boot = Rig::quiet_boot()
            .with(SettingId::ReduceMotion, value::ON)
            .with(SettingId::PerfHud, value::HUD_OFF);
        let mut r = Rig::new(boot);
        r.shell.set_hud_mode(value::HUD_COMPACT, 1.0);
        let v = r.shell.view();
        assert_eq!(v.hud_vis, 1.0);
        assert_eq!(v.hud_morph, 0.0);

        r.shell.set_hud_mode(value::HUD_EXPANDED, 1.0);
        let v = r.shell.view();
        assert_eq!(v.hud_vis, 1.0);
        assert_eq!(v.hud_morph, 1.0);

        r.shell.set_hud_mode(value::HUD_OFF, 1.0);
        assert_eq!(r.shell.view().hud_vis, 0.0);
    }

    #[test]
    fn a_sheet_the_renderer_did_not_draw_never_receives_clicks() {
        use larp_ui::primitives::{SLOT_CORNER, SLOT_MIDDLE};
        let boot = Rig::quiet_boot().with(SettingId::PerfHud, value::HUD_COMPACT);
        let mut r = Rig::new(boot);
        r.key(Key::F10);
        r.advance(1.0);
        let built = r.build_unpresented();
        assert_eq!(
            built & (SLOT_MIDDLE | SLOT_CORNER),
            SLOT_MIDDLE | SLOT_CORNER
        );
        let shown = r.packet.stamp();
        let id = SettingId::Reflex;
        let at = r.hit_center(node::ROW_BASE + id.index() as u32, Some(Part::StepRight));
        let before = *r.shell.settings();
        let focus = r.shell.focused();
        let calls = r.host.calls();
        r.shell.presented(shown, SLOT_CORNER);
        assert_eq!(r.click(at, shown), Verdict::Consume);
        assert_eq!(r.shell.settings(), &before);
        assert_eq!(r.shell.focused(), focus);
        assert_eq!(r.host.calls(), calls);
        assert!(r.shell.view().sheet_open);
        r.shell.presented(shown, SLOT_MIDDLE | SLOT_CORNER);
        r.click(at, shown);
        assert_eq!(r.shell.settings().get(id), before.get(id) + 1);
    }

    #[test]
    fn the_painted_arrows_step_and_the_label_and_value_only_focus_at_1x_and_2x() {
        #[derive(Clone, Copy, Debug)]
        enum Arrow {
            Left,
            Right,
        }
        let cases = [
            (
                SettingId::Upscaler,
                value::UPSCALER_DLSS,
                [(Arrow::Right, 1), (Arrow::Left, 0), (Arrow::Left, 0)],
            ),
            (
                SettingId::RtQuality,
                5,
                [(Arrow::Left, 4), (Arrow::Right, 5), (Arrow::Right, 5)],
            ),
        ];
        for spec in [SPEC, SPEC_4K] {
            let scale = spec.width as f32 / 1920.0;
            for (id, start, steps) in cases {
                let mut r = Rig::with_spec(Rig::quiet_boot().with(id, start), spec);
                r.open_settled();
                r.shell.set_tab(id.spec().home, r.t);
                r.focus(SettingId::Reflex);
                r.build();
                let stamp = r.packet.stamp();
                let label = r.row_hit(id, Part::Label);
                let ((lx, cy), (rx, _)) = r.arrows(id);
                let calls = r.host.calls();
                let before = *r.shell.settings();
                r.click((label.x + 40.0 * scale, cy), stamp);
                assert_eq!(r.shell.focused(), Some(id), "{spec:?} {id:?} label");
                assert_eq!(r.shell.settings(), &before);
                assert_eq!(r.host.calls(), calls);
                r.focus(SettingId::Reflex);
                r.build();
                let stamp = r.packet.stamp();
                r.click(((lx + rx) * 0.5, cy), stamp);
                assert_eq!(r.shell.focused(), Some(id), "{spec:?} {id:?} value");
                assert_eq!(r.shell.settings(), &before);
                assert_eq!(r.host.calls(), calls);
                for (arrow, want) in steps {
                    r.build();
                    let stamp = r.packet.stamp();
                    let (left, right) = r.arrows(id);
                    let at = match arrow {
                        Arrow::Left => left,
                        Arrow::Right => right,
                    };
                    let was = r.shell.settings().get(id);
                    let writes = r.host.applied.len();
                    r.click(at, stamp);
                    assert_eq!(
                        r.shell.settings().get(id),
                        want,
                        "{spec:?} {id:?} {arrow:?} at {at:?}"
                    );
                    assert_eq!(r.host.applied.len() - writes, usize::from(want != was));
                }
            }
        }
    }

    #[test]
    fn toggles_flip_from_their_track() {
        let mut r = Rig::quiet();
        r.shell.set_tab(Tab::DisplayHdr, r.t);
        let stamp = r.open_settled();
        let on = r.shell.settings().is_on(SettingId::Hdr);
        r.click(
            r.hit_center(
                node::ROW_BASE + SettingId::Hdr.index() as u32,
                Some(Part::Toggle),
            ),
            stamp,
        );
        assert_eq!(r.shell.settings().is_on(SettingId::Hdr), !on);
    }

    #[test]
    fn clicks_resolve_only_against_the_frame_that_was_presented() {
        let mut r = Rig::quiet();
        let shown = r.open_settled();
        let id = SettingId::FrameGen;
        let at = r.hit_center(node::ROW_BASE + id.index() as u32, Some(Part::StepRight));
        let start = r.shell.settings().get(id);
        r.advance(0.016);
        r.build_unpresented();
        let queued = r.packet.stamp();
        r.click(at, queued);
        assert_eq!(r.shell.settings().get(id), start);
        r.click(at, shown);
        assert_eq!(r.shell.settings().get(id), start + 1);
        for _ in 0..HIT_HISTORY + 2 {
            r.advance(0.016);
            r.build_unpresented();
        }
        r.click(at, shown);
        assert_eq!(r.shell.settings().get(id), start + 2);
        let stale = Stamp {
            epoch: shown.epoch,
            revision: shown.revision.wrapping_sub(5),
        };
        r.click(at, stale);
        assert_eq!(r.shell.settings().get(id), start + 2);
    }

    #[test]
    fn an_old_sharpening_click_after_switching_to_controls_changes_nothing() {
        let mut r = Rig::quiet();
        let quick = r.open_settled();
        let id = SettingId::Sharpening;
        let at = r.hit_center(node::ROW_BASE + id.index() as u32, Some(Part::StepRight));
        let before = *r.shell.settings();
        r.shell.set_tab(Tab::Controls, r.t);
        let focus = r.shell.focused();
        let calls = r.host.calls();
        r.click(at, quick);
        r.build();
        r.click(at, quick);
        assert_eq!(r.shell.settings(), &before);
        assert_eq!(r.host.calls(), calls);
        assert_eq!(r.shell.tab(), Tab::Controls);
        assert_eq!(r.shell.focused(), focus);
    }

    #[test]
    fn a_row_hidden_by_the_active_tab_is_never_stepped_from_a_current_map() {
        let mut r = Rig::quiet();
        let quick = r.open_settled();
        let id = SettingId::Sharpening;
        let at = r.hit_center(node::ROW_BASE + id.index() as u32, Some(Part::StepRight));
        let before = *r.shell.settings();
        r.shell.tab = Tab::Controls;
        let calls = r.host.calls();
        r.click(at, quick);
        assert_eq!(r.shell.settings(), &before);
        assert_eq!(r.host.calls(), calls);
    }

    #[test]
    fn a_click_from_before_a_mode_switch_changes_nothing() {
        let mut r = Rig::quiet();
        r.shell.set_tab(Tab::Graphics, r.t);
        let simple = r.open_settled();
        let id = SettingId::FrameGen;
        let at = r.hit_center(node::ROW_BASE + id.index() as u32, Some(Part::StepRight));
        let before = *r.shell.settings();
        r.key(Key::M);
        assert_eq!(r.shell.view_mode(), ViewMode::Advanced);
        let calls = r.host.calls();
        r.click(at, simple);
        assert_eq!(r.shell.settings(), &before);
        assert_eq!(r.host.calls(), calls);
    }

    #[test]
    fn a_click_from_before_a_resize_changes_nothing() {
        let mut r = Rig::quiet();
        let small = r.open_settled();
        let id = SettingId::Sharpening;
        let at = r.hit_center(node::ROW_BASE + id.index() as u32, Some(Part::StepRight));
        let before = *r.shell.settings();
        r.spec = OutputSpec::new(2560, 1440, 2);
        r.build_unpresented();
        r.click(at, small);
        assert_eq!(r.shell.settings(), &before);
        assert_eq!(r.host.calls(), 0);
    }

    #[test]
    fn a_click_on_a_closed_sheet_reaches_the_game_and_changes_nothing() {
        let mut r = Rig::quiet();
        let open = r.open_settled();
        let id = SettingId::Sharpening;
        let at = r.hit_center(node::ROW_BASE + id.index() as u32, Some(Part::StepRight));
        let before = *r.shell.settings();
        r.key(Key::Escape);
        assert_eq!(r.click(at, open), Verdict::Pass);
        assert_eq!(r.shell.settings(), &before);
        assert_eq!(r.host.calls(), 0);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
    }

    #[test]
    fn clicking_the_dimmed_game_closes_the_sheet() {
        let mut r = Rig::quiet();
        let stamp = r.open_settled();
        r.click((40.0, 500.0), stamp);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
    }

    fn held_right_then(after: impl FnOnce(&mut Rig)) -> usize {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        r.focus(SettingId::Sharpening);
        r.press(Key::Right, true);
        assert_eq!(r.host.applied.len(), 1);
        assert!(r.shell.input().repeating());
        after(&mut r);
        let writes = r.host.applied.len();
        for _ in 0..10 {
            r.advance(0.1);
        }
        r.host.applied.len() - writes
    }

    #[test]
    fn focus_loss_stops_a_held_repeat() {
        assert_eq!(
            held_right_then(|r| {
                r.send(InputKind::FocusLost);
            }),
            0
        );
    }

    #[test]
    fn closing_and_reopening_the_sheet_stops_a_held_repeat() {
        assert_eq!(
            held_right_then(|r| {
                r.key(Key::F10);
                r.key(Key::F10);
                assert_eq!(r.shell.sheet_state(), SheetState::Open);
            }),
            0
        );
    }

    #[test]
    fn a_tab_switch_stops_a_held_repeat() {
        assert_eq!(
            held_right_then(|r| {
                r.shell.set_tab(Tab::Graphics.step(1), r.t);
                r.focus(SettingId::FrameGen);
            }),
            0
        );
    }

    #[test]
    fn a_held_repeat_keeps_going_without_an_interruption() {
        assert!(held_right_then(|_| {}) > 0);
    }

    #[test]
    fn a_pause_change_stops_a_held_repeat_even_when_the_sheet_stays_open() {
        let mut r = Rig::quiet();
        r.shell
            .set_pause_state(GamePauseState::NativePauseMenu, r.t);
        r.key(Key::F10);
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        r.focus(SettingId::Sharpening);
        r.press(Key::Right, true);
        r.shell.set_pause_state(GamePauseState::Playing, r.t);
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        let writes = r.host.applied.len();
        for _ in 0..10 {
            r.advance(0.1);
        }
        assert_eq!(r.host.applied.len(), writes);
    }

    #[test]
    fn a_controller_disconnect_stops_a_held_dpad_repeat() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        r.focus(SettingId::Sharpening);
        r.pad_edge(PadButton::DpadRight, true);
        r.send(InputKind::ControllerDisconnected);
        let writes = r.host.applied.len();
        for _ in 0..10 {
            r.advance(0.1);
        }
        assert_eq!(r.host.applied.len(), writes);
    }

    #[test]
    fn simple_and_advanced_keep_the_focused_setting() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        assert_eq!(r.shell.tab(), Tab::Graphics);
        r.focus(SettingId::FrameGen);
        r.pad(PadButton::Y);
        assert_eq!(r.shell.view_mode(), ViewMode::Advanced);
        assert_eq!(r.shell.focused(), Some(SettingId::FrameGen));
        r.key(Key::M);
        assert_eq!(r.shell.view_mode(), ViewMode::Simple);
        assert_eq!(r.shell.focused(), Some(SettingId::FrameGen));
    }

    #[test]
    fn reduce_motion_snaps_focus_but_keeps_the_sheet_fade() {
        let boot = Rig::quiet_boot().with(SettingId::ReduceMotion, value::ON);
        let mut r = Rig::new(boot);
        r.key(Key::F10);
        r.key(Key::Down);
        assert_eq!(r.shell.view().focus_y, ROW_H);
        r.advance(0.05);
        let v = r.shell.view();
        assert!(v.sheet > 0.0 && v.sheet < 1.0);
        assert!(v.reduce_motion);
    }

    fn frames(r: &mut Rig, ms: f32) {
        for _ in 0..crate::telemetry::SPARK_FRAMES {
            r.shell.push_frame_sample(FrameSample {
                frame_ms: ms,
                gpu_ms: Some(ms * 0.8),
                cpu_ms: 0.0,
            });
        }
    }

    #[test]
    fn hovering_a_row_marks_it_at_once_and_leaving_the_rows_clears_it() {
        let mut r = Rig::quiet();
        r.open_settled();
        let id = SettingId::Upscaler;
        let index = r.shell.rows().as_slice().iter().position(|&x| x == id).expect("on the tab");
        let (x, y) = r.hit_center(node::ROW_BASE + id.index() as u32, Some(Part::Label));
        r.send(InputKind::PointerMove { x, y });
        assert_eq!(r.shell.hovered(), Some(id));
        assert_eq!(r.shell.view().hover, Some(index), "no fade-in: the very next view has it");
        r.send(InputKind::PointerMove { x: 40.0, y: 500.0 });
        assert_eq!(r.shell.hovered(), None);
    }

    #[test]
    fn pointer_motion_hides_the_ring_and_keys_or_pads_take_the_hover_away() {
        let mut r = Rig::quiet();
        r.open_settled();
        let (x, y) = r.hit_center(node::ROW_BASE + SettingId::Upscaler.index() as u32, Some(Part::Label));
        r.send(InputKind::PointerMove { x, y });
        assert!(!r.shell.focus_ring_visible(), "the mouse is now in charge");
        assert_eq!(r.shell.view().hover, Some(0));
        r.key(Key::Down);
        assert!(r.shell.focus_ring_visible());
        assert_eq!(r.shell.hovered(), None);
        assert_eq!(r.shell.view().explained(), r.shell.focused());
        r.send(InputKind::PointerMove { x, y });
        assert_eq!(r.shell.hovered(), Some(SettingId::Upscaler));
        r.pad(PadButton::DpadDown);
        assert!(r.shell.focus_ring_visible());
        assert_eq!(r.shell.view().hover, None);
    }

    #[test]
    fn restart_badges_start_from_the_host_timing_not_the_catalog() {
        let mut r = Rig::quiet();
        let glyphs = SettingId::Prompts;
        assert_eq!(r.shell.effective(SettingId::Hdr), When::Start);
        r.host.timing = vec![(SettingId::FrameGen, When::Start), (glyphs, When::Start)];
        assert_eq!(r.shell.effective(SettingId::FrameGen), When::Reset);
        r.shell.adopt_timing(&r.host);
        assert_eq!(r.shell.effective(SettingId::FrameGen), When::Start);
        assert_eq!(r.shell.effective(glyphs), When::Start);
        assert_eq!(r.shell.view().effective[glyphs.index()], When::Start);
        assert_eq!(r.shell.effective(SettingId::Sharpening), When::Now);
        r.key(Key::F10);
        r.shell.set_tab(Tab::Controls, r.t);
        r.focus(glyphs);
        r.key(Key::Right);
        assert_eq!(r.host.applied.last(), Some(&(glyphs, 1, When::Start)));
        assert!(r.shell.pending_restart().contains(glyphs));
    }

    #[test]
    fn leaving_dlss_rr_refreshes_the_ray_reconstruction_row_from_the_host() {
        let boot = Rig::quiet_boot().with(SettingId::RayReconstruction, value::ON);
        let mut r = Rig::new(boot);
        r.host.holds = vec![(SettingId::RayReconstruction, value::OFF)];
        r.key(Key::F10);
        r.shell.set_tab(Tab::Graphics, r.t);
        r.focus(SettingId::Upscaler);
        r.key(Key::Right);
        assert_eq!(r.shell.settings().get(SettingId::Upscaler), 1);
        assert_eq!(r.shell.settings().get(SettingId::RayReconstruction), value::OFF);
        assert!(r.shell.truth().is_empty());
        assert!(r.shell.pending_restart().is_empty());
        assert!(r.host.applied.iter().all(|w| w.0 != SettingId::RayReconstruction));
    }

    #[test]
    fn an_unknown_saved_choice_is_kept_until_the_player_edits_that_row() {
        let boot = Rig::quiet_boot().with_unknown(SettingId::Refresh);
        let mut r = Rig::new(boot);
        r.key(Key::F10);
        r.shell.set_tab(Tab::DisplayHdr, r.t);
        r.focus(SettingId::Sharpening);
        r.key(Key::Right);
        assert!(r.host.applied.iter().all(|w| w.0 != SettingId::Refresh));
        assert!(r.host.persisted.iter().all(|w| w.0 != SettingId::Refresh));
        assert_eq!(r.shell.settings().label(SettingId::Refresh), "Custom");
        r.focus(SettingId::Refresh);
        r.key(Key::Right);
        assert_eq!(r.host.persisted.last(), Some(&(SettingId::Refresh, value::FPS_UNLIMITED)));
        assert_eq!(r.shell.settings().label(SettingId::Refresh), "Unlimited");
    }

    #[test]
    fn export_preset_writes_a_file_by_click_and_pad_and_keeps_the_box_open() {
        let mut r = Rig::quiet();
        let stamp = r.open_settled();
        let at = r.hit_center(node::EXPORT, Some(Part::Button));
        r.click(at, stamp);
        assert_eq!(r.host.exports, 1);
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        assert!(matches!(r.host.toasts.last(), Some(ToastKind::PresetExported(_))));

        for _ in 0..r.shell.rows().len() {
            r.pad(PadButton::DpadDown);
        }
        assert!(r.shell.export_focused());
        r.pad(PadButton::A);
        assert_eq!(r.host.exports, 2);

        r.host.refuse_export = true;
        r.pad(PadButton::A);
        assert_eq!(r.host.toasts.last(), Some(&ToastKind::ExportFailed));
        assert_eq!(r.shell.sheet_state(), SheetState::Open);
        assert!(r.host.applied.is_empty() && r.host.persisted.is_empty());
    }

    #[test]
    fn shift_f10_toggles_the_drawer_like_f10() {
        let mut r = Rig::quiet();
        r.open_settled();
        assert_eq!(r.key(Key::ShiftF10), Verdict::Consume);
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
        assert_eq!(r.host.exports, 0);
    }

    #[test]
    fn a_row_fixed_at_launch_is_drawn_locked_and_never_changes() {
        let id = SettingId::StreamlineFg;
        let actionable = |r: &Rig| {
            let row = node::ROW_BASE + id.index() as u32;
            r.shell
                .hit_map()
                .iter()
                .any(|h| h.node == row && matches!(h.part, Part::Toggle | Part::StepLeft | Part::StepRight))
        };
        let mut free = Rig::quiet();
        free.open_settled();
        free.shell.set_tab(Tab::Graphics, free.t);
        free.build();
        assert!(actionable(&free));

        let mut r = Rig::quiet();
        r.host.fixed = vec![id];
        r.open_settled();
        r.shell.set_tab(Tab::Graphics, r.t);
        r.build();
        let stamp = r.packet.stamp();
        assert!(!actionable(&r));
        let before = *r.shell.settings();
        r.focus(id);
        for key in [Key::Enter, Key::Right, Key::Left] {
            r.key(key);
        }
        let row = r.row_hit(id, Part::Label);
        r.click((row.x + row.w * 0.5, row.y + row.h * 0.5), stamp);
        assert_eq!(*r.shell.settings(), before);
        assert!(r.host.applied.is_empty() && r.host.persisted.is_empty());
    }

    #[test]
    fn close_and_release_input_leave_nothing_held_for_the_overlay() {
        let mut r = Rig::quiet();
        r.open_settled();
        assert_eq!(r.press(Key::Down, true), Verdict::Consume);
        assert_eq!(r.pad_edge(PadButton::DpadDown, true), Verdict::Consume);
        r.shell.close(r.t);
        let replays = r.shell.release_input();
        assert!(replays.is_empty());
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
        assert_eq!(r.shell.input().key_owner(Key::Down), None);
        assert_eq!(r.shell.input().pad_owner(PadButton::DpadDown), None);
        assert!(!r.shell.input().repeating());
        assert_eq!(r.press(Key::Down, false), Verdict::Pass);
        assert_eq!(r.pad_edge(PadButton::DpadDown, false), Verdict::Pass);
    }

    #[test]
    fn the_focus_ring_shows_for_keys_and_pads_and_hides_after_a_click() {
        let mut r = Rig::quiet();
        let stamp = r.open_settled();
        assert!(r.shell.focus_ring_visible(), "opened from the keyboard");
        let at = r.hit_center(node::ROW_BASE + SettingId::Sharpening.index() as u32, Some(Part::StepRight));
        r.click(at, stamp);
        assert!(!r.shell.focus_ring_visible(), "a mouse click hides the ring");
        r.key(Key::Down);
        assert!(r.shell.focus_ring_visible());
        r.click(at, r.packet.stamp());
        r.pad(PadButton::DpadDown);
        assert!(r.shell.focus_ring_visible());
        r.click(at, r.packet.stamp());
        r.key(Key::Tab);
        assert!(r.shell.focus_ring_visible(), "a tab switch by key shows it on the new tab");
    }

    #[test]
    fn a_live_change_shows_the_frame_rate_it_gained_or_lost_once_it_settles() {
        let mut r = Rig::quiet();
        frames(&mut r, 1000.0 / 60.0);
        r.open_settled();
        r.focus(SettingId::Sharpening);
        r.key(Key::Right);
        assert_eq!(r.shell.fps_delta(), None, "nothing until the new frames have settled");
        frames(&mut r, 1000.0 / 80.0);
        r.advance(DELTA_SETTLE_S + 0.1);
        let gained = r.shell.fps_delta().expect("a delta once settled");
        assert!((gained - 20.0).abs() < 0.5, "{gained}");
        assert_eq!(r.shell.view().fps_delta, Some(gained));

        r.key(Key::Right);
        frames(&mut r, 1000.0 / 75.0);
        r.advance(DELTA_SETTLE_S + 0.1);
        let lost = r.shell.fps_delta().expect("a new baseline at each live change");
        assert!((lost + 5.0).abs() < 0.5, "{lost}");

        r.key(Key::F10);
        assert_eq!(r.shell.fps_delta(), None, "closing forgets the baseline");
    }

    #[test]
    fn a_restart_only_change_takes_no_frame_rate_baseline() {
        let mut r = Rig::quiet();
        frames(&mut r, 1000.0 / 60.0);
        r.open_settled();
        r.shell.set_tab(Tab::DisplayHdr, r.t);
        r.focus(SettingId::Hdr);
        r.key(Key::Right);
        assert_eq!(r.shell.effective(SettingId::Hdr), When::Start);
        frames(&mut r, 1000.0 / 90.0);
        r.advance(DELTA_SETTLE_S + 0.1);
        assert_eq!(r.shell.fps_delta(), None);
    }

    #[test]
    fn the_open_settings_leave_most_of_the_game_undimmed() {
        let mut r = Rig::quiet();
        r.open_settled();
        let left = SPEC.width as f32 * 0.68;
        for q in r.packet.quads() {
            assert!(q.rect[0] >= left, "a quad reaches into the game at {:?}", q.rect);
        }
        for g in r.packet.glass() {
            assert!(g.rect[0] as f32 >= left, "glass reaches into the game at {:?}", g.rect);
        }
    }

    #[test]
    fn out_of_range_viewports_are_rejected_before_any_cast() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        r.advance(1.0);
        for (w, h) in [
            (0, 1080),
            (1920, 0),
            (MAX_OUTPUT_DIM + 1, 1080),
            (1920, MAX_OUTPUT_DIM + 1),
            (u32::MAX, u32::MAX),
            (1 << 31, 1 << 31),
        ] {
            let spec = OutputSpec::new(w, h, 9);
            let got = r.shell.build(&mut r.packet, &mut r.text, spec, 1);
            let want = if w == 0 || h == 0 {
                PacketError::ZeroOutput
            } else {
                PacketError::OutputTooLarge {
                    width: w,
                    height: h,
                }
            };
            assert_eq!(got, Err(want), "{w}x{h}");
        }
        let edge = OutputSpec::new(MAX_OUTPUT_DIM, 1, 10);
        assert!(r.shell.build(&mut r.packet, &mut r.text, edge, 2).is_ok());
    }

    #[test]
    fn every_overlay_state_builds_inside_packet_limits_at_4k() {
        let spec = SPEC_4K;
        let mut text = TextSystem::new();
        let mut packet = FramePacket::with_capacity();
        for (name, mut shell) in crate::showcase::states(spec).unwrap() {
            let mask = shell
                .build(&mut packet, &mut text, spec, 1)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_ne!(mask, 0, "{name}");
            let counts = packet.validate(spec).unwrap();
            assert!(counts.glass <= larp_ui::primitives::MAX_GLASS, "{name}");
            let replacement = text.atlas().replacement_uv();
            for q in packet.quads() {
                if q.kind() == larp_ui::primitives::Kind::Glyph {
                    assert_ne!(
                        q.uv, replacement,
                        "{name}: a glyph is missing from the font"
                    );
                }
            }
            for g in packet.glass() {
                let r = Rect::new(
                    g.rect[0] as f32,
                    g.rect[1] as f32,
                    (g.rect[2] - g.rect[0]) as f32,
                    (g.rect[3] - g.rect[1]) as f32,
                );
                assert!(r.w > 0.0 && r.h > 0.0 && r.right() <= 3840.0 && r.bottom() <= 2160.0);
            }
        }
    }

    fn row_label(r: &Rig, id: SettingId) -> Option<larp_ui::hits::Hit> {
        let node = node::ROW_BASE + id.index() as u32;
        r.shell
            .hit_map()
            .iter()
            .find(|h| h.node == node && h.part == Part::Label)
            .copied()
    }

    fn shows_whole(h: &larp_ui::hits::Hit) -> bool {
        h.rect.y >= h.clip.y && h.rect.bottom() <= h.clip.bottom()
    }

    #[test]
    fn the_bundle_button_asks_the_host_once_and_its_toast_runs_its_course() {
        let mut r = Rig::quiet();
        let stamp = r.open_settled();
        let at = r.hit_center(node::BUG_BUNDLE, Some(Part::Button));
        r.click(at, stamp);
        assert_eq!(r.host.bundles, 1);
        assert_eq!(r.host.toasts.last(), Some(&ToastKind::BundleCapturing));
        assert_eq!(r.shell.view().notice_kind, ToastKind::BundleCapturing);
        r.advance(1.0);
        assert_eq!(r.shell.view().notice_kind, ToastKind::BundleCapturing);

        let saved = BundleNotice::saved("bug-repro-20261215-192500.zip");
        r.host.bundle_done = Some(saved);
        r.advance(0.05);
        assert_eq!(r.shell.view().notice_kind, ToastKind::Bundle(saved));
        assert_eq!(r.host.toasts.last(), Some(&ToastKind::Bundle(saved)));
        r.key(Key::F10);
        r.advance(bundle::TOAST_S - 1.0);
        assert!(!r.shell.is_idle());
        r.advance(3.0);
        r.assert_closed_gate();
        assert_eq!(r.host.bundles, 1);
    }

    #[test]
    fn a_short_notice_over_capturing_keeps_the_bundle_polled_after_the_sheet_closes() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        assert!(r.shell.request_bug_bundle(r.t, &mut r.host));
        r.focus(SettingId::Sharpening);
        r.host.fail_apply = Some(SettingId::Sharpening);
        r.key(Key::Right);
        assert_eq!(r.shell.view().notice_kind, ToastKind::ApplyFailed(SettingId::Sharpening));
        r.key(Key::F10);
        r.advance(FAILED_SECONDS + 2.0);
        assert_eq!(r.shell.view().notice, 0.0);
        assert!(!r.shell.is_idle(), "the bundle is still waited on");
        let saved = BundleNotice::saved("bug-repro-20261215-192500.zip");
        r.host.bundle_done = Some(saved);
        r.advance(0.05);
        assert_eq!(r.shell.view().notice_kind, ToastKind::Bundle(saved));
        r.advance(bundle::TOAST_S + 1.0);
        r.assert_closed_gate();
    }

    #[test]
    fn giving_up_on_a_bundle_takes_down_only_its_own_notice() {
        let mut r = Rig::quiet();
        r.key(Key::F10);
        assert!(r.shell.request_bug_bundle(r.t, &mut r.host));
        r.focus(SettingId::Sharpening);
        r.advance(bundle::GIVE_UP_S - 1.0);
        r.host.fail_apply = Some(SettingId::Sharpening);
        r.key(Key::Right);
        r.advance(1.5);
        assert_eq!(r.shell.view().notice_kind, ToastKind::ApplyFailed(SettingId::Sharpening));
        assert!(r.shell.view().notice > 0.0, "the failure toast runs its course");

        let mut r = Rig::quiet();
        assert!(r.shell.request_bug_bundle(r.t, &mut r.host));
        r.advance(bundle::GIVE_UP_S + 0.5);
        r.advance(1.0);
        assert_eq!(r.shell.view().notice, 0.0);
        r.assert_closed_gate();
    }

    #[test]
    fn reopening_the_sheet_moves_focus_off_the_bundle_button() {
        let mut r = Rig::quiet();
        r.open_settled();
        let rows = r.shell.rows().as_slice().to_vec();
        for _ in 0..rows.len() {
            r.key(Key::Down);
        }
        r.key(Key::Right);
        assert!(r.shell.bundle_focused());
        r.key(Key::F10);
        r.advance(1.0);
        r.open_settled();
        assert!(!r.shell.bundle_focused());
        assert_eq!(r.shell.focused(), rows.first().copied());
        r.key(Key::Enter);
        assert_eq!(r.host.bundles, 0, "a reopen and Enter never starts a bundle");
    }

    #[test]
    fn the_export_and_bundle_buttons_sit_side_by_side_for_keys_and_pads() {
        let mut r = Rig::quiet();
        r.open_settled();
        let rows = r.shell.rows().as_slice().to_vec();
        for _ in 0..rows.len() {
            r.key(Key::Down);
        }
        assert!(r.shell.export_focused());
        r.key(Key::Right);
        assert!(r.shell.bundle_focused() && !r.shell.export_focused());
        r.key(Key::Enter);
        assert_eq!(r.host.bundles, 1);
        r.advance(bundle::COOLDOWN_S);
        r.pad(PadButton::A);
        assert_eq!(r.host.bundles, 2);
        r.key(Key::Right);
        assert!(r.shell.exit_game_focused());
        r.key(Key::Right);
        assert!(r.shell.exit_game_focused());
        r.key(Key::Left);
        assert!(r.shell.bundle_focused());
        r.key(Key::Left);
        assert!(r.shell.export_focused());
        assert_eq!(r.host.exports, 0);
        r.key(Key::Up);
        assert_eq!(r.shell.focused(), rows.last().copied());
    }

    #[test]
    fn a_bundle_asked_for_in_play_toasts_and_then_leaves_the_closed_gate_empty() {
        let mut r = Rig::quiet();
        r.advance(0.016);
        r.assert_closed_gate();
        assert!(r.shell.request_bug_bundle(r.t, &mut r.host));
        assert_eq!(r.shell.sheet_state(), SheetState::Closed);
        r.advance(0.3);
        assert_ne!(r.build(), 0);
        assert!(r.packet.hits().is_empty() && r.shell.hit_map().is_empty());
        r.host.bundle_done = Some(BundleNotice::failed());
        r.advance(0.05);
        assert_eq!(r.shell.view().notice_kind, ToastKind::Bundle(BundleNotice::failed()));
        r.advance(bundle::TOAST_S + 1.0);
        r.assert_closed_gate();
    }

    #[test]
    fn a_refused_or_silent_bundle_never_leaves_a_toast_hanging() {
        let mut r = Rig::quiet();
        r.advance(0.016);
        r.host.refuse_bundle = true;
        assert!(!r.shell.request_bug_bundle(r.t, &mut r.host));
        assert!(r.host.toasts.is_empty());
        r.assert_closed_gate();

        r.host.refuse_bundle = false;
        assert!(r.shell.request_bug_bundle(r.t, &mut r.host));
        r.advance(bundle::GIVE_UP_S - 1.0);
        assert!(!r.shell.is_idle());
        r.advance(2.0);
        r.advance(2.0);
        r.assert_closed_gate();
        r.host.bundle_done = Some(BundleNotice::saved("late.zip"));
        r.advance(0.1);
        r.assert_closed_gate();
    }

    #[test]
    fn the_wheel_moves_focus_through_the_rows_and_stops_at_either_end() {
        let mut r = Rig::quiet();
        r.open_settled();
        let rows = r.shell.rows().as_slice().to_vec();
        r.send(InputKind::Wheel { notches: -3 });
        assert_eq!(r.shell.focused(), Some(rows[3]));
        r.send(InputKind::Wheel { notches: -100 });
        assert_eq!(r.shell.focused(), rows.last().copied());
        r.send(InputKind::Wheel { notches: 2 });
        assert_eq!(r.shell.focused(), Some(rows[rows.len() - 3]));
        r.send(InputKind::Wheel { notches: 100 });
        assert_eq!(r.shell.focused(), Some(rows[0]));
    }

    #[test]
    fn every_focused_row_shows_whole_with_its_blurb_at_1080p_1440p_and_4k() {
        for spec in [SPEC, OutputSpec::new(2560, 1440, 1), SPEC_4K] {
            let mut r = Rig::with_spec(Rig::quiet_boot(), spec);
            r.open_settled();
            for tab in Tab::ALL.into_iter().filter(|&tab| tab != Tab::Achievements) {
                r.shell.set_tab(tab, r.t);
                let rows = r.shell.rows().as_slice().to_vec();
                assert!(!rows.is_empty(), "{tab:?}");
                for &focus in &rows {
                    r.focus(focus);
                    r.advance(1.0);
                    r.build();
                    assert_eq!(r.shell.view().explained(), Some(focus), "{spec:?}");
                    assert!(row_label(&r, focus).is_some_and(|h| shows_whole(&h)), "{spec:?} {tab:?}: {focus:?} is cut off");
                }
            }
        }
    }

    #[test]
    fn rows_that_overflow_scroll_to_keep_the_focused_one_whole() {
        let boot = Rig::quiet_boot()
            .with(SettingId::RayReconstruction, value::ON)
            .with(SettingId::Upscaler, 1);
        let mut r = Rig::new(boot);
        r.open_settled();
        assert!(!r.shell.truth().is_empty());
        let rows = r.shell.rows().as_slice().to_vec();
        let (first, last) = (rows[0], rows[rows.len() - 1]);
        r.focus(last);
        r.advance(1.0);
        r.build();
        assert!(row_label(&r, last).is_some_and(|h| shows_whole(&h)));
        assert!(
            row_label(&r, first).is_none_or(|h| !shows_whole(&h)),
            "ten rows, the blurb and the conflict card overflow at 1080p"
        );
        let (cut, h) = rows
            .iter()
            .find_map(|&id| row_label(&r, id).filter(|h| !shows_whole(h)).map(|h| (id, h)))
            .expect("a row half scrolled out");
        let stamp = r.packet.stamp();
        let above = (h.rect.x + 8.0, (h.rect.y + h.clip.y) * 0.5);
        assert!(h.rect.contains(above.0, above.1) && !h.clip.contains(above.0, above.1));
        let hit = r.shell.hit_map().test(above.0, above.1, stamp, u32::MAX);
        assert!(hit.is_none_or(|x| x.node != h.node), "{cut:?} takes a click outside its view");
        r.focus(first);
        r.advance(1.0);
        r.build();
        assert!(row_label(&r, first).is_some_and(|h| shows_whole(&h)));
        assert!(row_label(&r, last).is_none_or(|h| !shows_whole(&h)));
    }

    #[test]
    fn v070_exit_game_clamped_and_dlss_rr_dimming_work_in_quick_panel() {
        use crate::settings::row_disabled_reason;

        // DLSS-RR dimming: RrMode disabled when not RR, DlssPreset disabled under RR.
        let mut s = Settings::defaults();
        s.set(SettingId::Upscaler, value::UPSCALER_DLSS);
        s.set(SettingId::RayReconstruction, value::OFF);
        assert_eq!(row_disabled_reason(&s, SettingId::RrMode), Some("Needs DLSS RR"));
        assert_eq!(row_disabled_reason(&s, SettingId::DlssPreset), None);

        s.set(SettingId::Upscaler, value::UPSCALER_DLSS_RR);
        assert_eq!(row_disabled_reason(&s, SettingId::RrMode), None);
        assert_eq!(row_disabled_reason(&s, SettingId::DlssPreset), Some("DLSS only"));

        // Clamped bitmask propagated from host to view, and Exit Game activates host.exit_game().
        let mut r = Rig::quiet();
        r.host.clamped = vec![SettingId::RtQuality];
        r.open_settled();
        assert!(r.shell.view().clamped.contains(SettingId::RtQuality));
        assert!(!r.shell.view().clamped.contains(SettingId::Upscaler));

        // Unchanged Start setting is NOT pending restart; changing it marks it pending.
        assert!(!r.shell.pending_restart().contains(SettingId::Hdr));
        r.shell.set_tab(Tab::DisplayHdr, r.t);
        r.focus(SettingId::Hdr);
        r.key(Key::Right);
        assert!(r.shell.pending_restart().contains(SettingId::Hdr));

        // Navigate to Exit Game footer button and press Enter.
        r.shell.set_focus(r.shell.exit_game_slot(), r.t, true);
        assert!(r.shell.exit_game_focused());
        r.key(Key::Enter);
        assert!(r.shell.view().exit_confirm);
        assert_eq!(r.host.exits, 0);
        r.key(Key::Enter);
        assert_eq!(r.host.exits, 1);
    }

    #[test]
    fn achievement_toasts_queue_fifo_and_animate_sequentially() {
        use crate::achievements::{AchievementNotice, AchievementTier, AchievementToastPosition};
        use crate::line::Line;

        let mut r = Rig::quiet();
        let n1 = AchievementNotice {
            id: 1,
            title: Line::format(format_args!("Keys Arrival")),
            subtitle: Line::format(format_args!("Achievement Unlocked · 10G")),
            gamerscore: 10,
            tier: AchievementTier::Bronze,
            secret: false,
            progress_only: false,
            position: AchievementToastPosition::TopCenter,
        };
        let n2 = AchievementNotice {
            id: 1000,
            title: Line::format(format_args!("Completionist")),
            subtitle: Line::format(format_args!("All Achievements Unlocked · Mythic")),
            gamerscore: 0,
            tier: AchievementTier::Mythic,
            secret: false,
            progress_only: false,
            position: AchievementToastPosition::BottomRight,
        };
        r.host.ach_toasts.push(n1);
        r.host.ach_toasts.push(n2);

        r.advance(0.05);
        assert_eq!(r.shell.achievement_toast(), Some(n1));
        assert!(!r.shell.is_idle());
        assert_eq!(r.shell.toast_state(), ToastState::Visible);
        r.advance(1.0 / 60.0);
        assert!(r.build() != 0);

        // Hold across 4.5s + fade out -> second toast advances cleanly in FIFO order.
        for _ in 0..360 {
            r.advance(1.0 / 60.0);
            if r.shell.achievement_toast() == Some(n2) {
                break;
            }
        }
        assert_eq!(r.shell.achievement_toast(), Some(n2));
        r.advance(1.0 / 60.0);
        assert!(r.build() != 0);

        // Let second toast finish and settle back to idle.
        for _ in 0..420 {
            r.advance(1.0 / 60.0);
        }
        assert_eq!(r.shell.achievement_toast(), None);
        assert!(r.shell.is_idle());
    }

    #[test]
    fn achievements_tab_respects_enabled_filters_settings_and_test_toast() {
        use crate::achievements::{
            AchievementFilter, AchievementRowView, AchievementSettingsView, AchievementTier,
            AchievementToastPosition, AchievementToastsMode, AchievementsSnapshot,
        };
        use crate::line::Line;

        let mut snap = AchievementsSnapshot::default();
        snap.settings = AchievementSettingsView {
            enabled: true,
            toasts: AchievementToastsMode::Auto,
            sound: true,
            volume: 50,
            position: AchievementToastPosition::TopCenter,
            hide_secrets: true,
            progress_toasts: false,
        };
        snap.unlocked_base = 1;
        snap.total_base = 54;
        snap.earned_gamerscore = 10;
        snap.total_gamerscore = 1000;
        snap.external_mod = Line::format(format_args!("Achievements.dll"));
        snap.rows[0] = AchievementRowView {
            id: 1,
            title: Line::format(format_args!("Keys Arrival")),
            description: Line::format(format_args!("Complete the opening story sequence.")),
            gamerscore: 10,
            tier: AchievementTier::Bronze,
            percent: 100,
            max_value: 1,
            hidden: true,
            imported: false,
            unlocked_date: Line::format(format_args!("2026-12-17")),
        };
        snap.rows[1] = AchievementRowView {
            id: 14,
            title: Line::format(format_args!("Daredevil Circuit")),
            description: Line::format(format_args!("Complete all 250 stunt challenges.")),
            gamerscore: 40,
            tier: AchievementTier::Silver,
            percent: 48,
            max_value: 250,
            hidden: false,
            imported: false,
            unlocked_date: Line::new(),
        };
        snap.rows[2] = AchievementRowView {
            id: 12,
            title: Line::format(format_args!("Sunset Over Vice")),
            description: Line::format(format_args!("Complete the main story finale.")),
            gamerscore: 100,
            tier: AchievementTier::Gold,
            percent: 0,
            max_value: 1,
            hidden: true,
            imported: false,
            unlocked_date: Line::new(),
        };
        snap.len = 3;

        let mut r = Rig::quiet();
        r.host.achievements = Some(snap);
        r.open_settled();
        r.shell.open_achievements_tab(r.t, &r.host);
        assert_eq!(r.shell.tab(), Tab::Achievements);
        r.build();

        // Filter bar starts at focus 0: Right cycles All -> Unlocked -> Locked -> All.
        assert_eq!(r.shell.achievement_filter(), AchievementFilter::All);
        r.pad(PadButton::DpadRight);
        assert_eq!(r.shell.achievement_filter(), AchievementFilter::Unlocked);
        r.pad(PadButton::DpadRight);
        assert_eq!(r.shell.achievement_filter(), AchievementFilter::Locked);
        r.pad(PadButton::DpadRight);
        assert_eq!(r.shell.achievement_filter(), AchievementFilter::All);

        // Navigate down past 3 rows into settings strip: Toasts, Sound, Volume, Position, Secrets, Test Toast.
        for _ in 0..4 {
            r.pad(PadButton::DpadDown);
        }
        // Toasts: Auto -> On
        r.pad(PadButton::DpadRight);
        assert_eq!(r.host.ach_settings_saved.last().unwrap().toasts, AchievementToastsMode::On);
        // Sound: On -> Off
        r.pad(PadButton::DpadDown);
        r.pad(PadButton::A);
        assert!(!r.host.ach_settings_saved.last().unwrap().sound);
        // Volume: 50 -> 60
        r.pad(PadButton::DpadDown);
        r.pad(PadButton::DpadRight);
        assert_eq!(r.host.ach_settings_saved.last().unwrap().volume, 60);
        // Position: TopCenter -> BottomCenter
        r.pad(PadButton::DpadDown);
        r.pad(PadButton::DpadRight);
        assert_eq!(r.host.ach_settings_saved.last().unwrap().position, AchievementToastPosition::BottomCenter);
        // Hide Secrets: true -> false
        r.pad(PadButton::DpadDown);
        r.pad(PadButton::A);
        assert!(!r.host.ach_settings_saved.last().unwrap().hide_secrets);
        // Test Toast button
        r.pad(PadButton::DpadDown);
        r.pad(PadButton::A);
        assert_eq!(r.host.ach_test_toasts, 1);
        assert!(r.shell.achievement_toast().is_some());
        assert!(r.build() != 0);

        // When disabled, Achievements tab is hidden and skipped by LB/RB.
        r.host.achievements.as_mut().unwrap().settings.enabled = false;
        r.shell.close(r.t);
        r.open_settled();
        assert!(!r.shell.achievements_enabled());
        assert_ne!(r.shell.tab(), Tab::Achievements);
        for _ in 0..Tab::ALL.len() {
            r.pad(PadButton::Rb);
            assert_ne!(r.shell.tab(), Tab::Achievements);
        }

        // Toggling the F10 master Achievements switch re-enables and disables the tab live.
        r.host.achievements.as_mut().unwrap().settings.enabled = true;
        r.shell.set_tab(Tab::Controls, r.t);
        r.focus(SettingId::Achievements);
        r.key(Key::Enter); // default ON -> OFF
        assert_eq!(r.host.persisted.last(), Some(&(SettingId::Achievements, value::OFF)));
        assert!(!r.shell.achievements_enabled());
        r.key(Key::Enter); // OFF -> ON
        assert_eq!(r.host.persisted.last(), Some(&(SettingId::Achievements, value::ON)));
        assert!(r.shell.achievements_enabled());
    }

    #[test]
    fn switching_fg_camera_away_from_the_real_default_emits_a_warning_toast() {
        let mut r = Rig::quiet();
        r.open_settled();
        r.focus(SettingId::FgCamera);
        assert_eq!(r.shell.settings().get(SettingId::FgCamera), value::FG_CAMERA_REAL);

        r.key(Key::Right);
        assert_eq!(r.shell.settings().get(SettingId::FgCamera), value::FG_CAMERA_PROJECTION);
        assert_eq!(r.host.toasts.last(), Some(&ToastKind::FgCameraWarning));
        assert_eq!(r.shell.view().notice_kind, ToastKind::FgCameraWarning);

        r.key(Key::Right);
        assert_eq!(r.shell.settings().get(SettingId::FgCamera), value::FG_CAMERA_REAL);
        assert_eq!(
            r.host.toasts.last(),
            Some(&ToastKind::SettingSaved(SettingId::FgCamera, When::Now))
        );
    }

}
