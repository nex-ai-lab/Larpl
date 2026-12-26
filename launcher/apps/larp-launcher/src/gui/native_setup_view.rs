#![allow(dead_code)]
//! First-run Native Setup view-model and renderer.
//!
//! Strongly typed, self-contained state designed so Wave 3 can bind setup progress
//! (`SetupProgress`) and hardware preflight (`NativePreflightReport`) directly into
//! [`NativeSetupViewState`] with minimal glue.

use super::{
    launching::{format_elapsed, format_gib, progress_fraction},
    design::*,
    paint::{boxy, fit, label, wrap_clamped},
    *,
};
use std::path::PathBuf;

/// Expected number of texture packs baked during first-run native setup.
pub const DEFAULT_TEXTURE_PACK_TOTAL: u32 = 57;
/// Approximate free disk space budget for required texture packs.
pub const DEFAULT_REQUIRED_FREE_BYTES: u64 = 65 * 1024 * 1024 * 1024;

pub(crate) const NATIVE_SETUP_BROWSE_SOURCE: u32 = 3500;
pub(crate) const NATIVE_SETUP_BROWSE_INSTALL: u32 = 3501;
pub(crate) const NATIVE_SETUP_START: u32 = 3502;
pub(crate) const NATIVE_SETUP_RESUME: u32 = 3503;
pub(crate) const NATIVE_SETUP_CANCEL: u32 = 3504;
pub(crate) const NATIVE_SETUP_RETRY: u32 = 3505;
pub(crate) const NATIVE_SETUP_SHADER_MODE: u32 = 3506;
pub(crate) const NATIVE_SETUP_PLAY: u32 = 3507;
pub(crate) const NATIVE_SETUP_SETTINGS: u32 = 3508;
pub(crate) const NATIVE_SETUP_BAKE: u32 = 3509;
pub(crate) const NATIVE_SETUP_BADGE_BASE: u32 = 3510;
pub(crate) const NATIVE_SETUP_BADGE_MAX: u32 = 3517;
pub(crate) const NATIVE_SETUP_COPY_ERROR: u32 = 3518;
pub(crate) const NATIVE_SETUP_CHOOSE_SOURCE: u32 = 3519;
pub(crate) const NATIVE_SETUP_CHOOSE_INSTALL: u32 = 3520;
pub(crate) const NATIVE_SETUP_MOVE_INSTALL: u32 = 3521;
const CHECKING: &str = "Checking…";
const WAITING_FOR_SHADERS: &str = "Pending — waiting for Shader setup";
const ERROR_LINES: usize = 3;

/// Validation state of the user-supplied source title folder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SourceFolderStatus {
    #[default]
    Unselected,
    Ready,
    MissingRequiredFiles(Vec<String>),
    Moved {
        previous: PathBuf,
    },
    InstallInsideSource {
        suggested: Option<PathBuf>,
    },
}

impl SourceFolderStatus {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }

    pub fn pill_label(&self) -> &'static str {
        match self {
            Self::Unselected => "Not Selected",
            Self::Ready => "Ready",
            Self::MissingRequiredFiles(_) => "Missing Files",
            Self::Moved { .. } => "Folder Moved",
            Self::InstallInsideSource { .. } => "Choose different install folder",
        }
    }

    pub fn detail(&self) -> String {
        match self {
            Self::Unselected => {
                "Select the folder containing your legally owned title files.".into()
            }
            Self::Ready => "Source folder verified and ready for conversion.".into(),
            Self::MissingRequiredFiles(files) if files.is_empty() => {
                "Required source files are missing from the selected folder.".into()
            }
            Self::MissingRequiredFiles(files) => {
                let shown: Vec<&str> = files.iter().take(3).map(String::as_str).collect();
                let extra = files.len().saturating_sub(shown.len());
                if extra > 0 {
                    format!("Missing required files: {} (+{extra} more)", shown.join(", "))
                } else {
                    format!("Missing required files: {}", shown.join(", "))
                }
            }
            Self::Moved { previous } => format!(
                "Previously located at {}. Browse to its new folder.",
                previous.display()
            ),
            Self::InstallInsideSource {
                suggested: Some(dir),
            } => format!(
                "The install folder cannot be inside the source game folder. Use {} (the launcher copies itself there and reopens) or change it to another folder.",
                dir.display()
            ),
            Self::InstallInsideSource { suggested: None } => {
                "The install folder cannot be inside the source game folder. Extract the launcher package to another folder and open it there.".into()
            }
        }
    }
}

/// Strategy used for the final Shader setup stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShaderSetupMode {
    #[default]
    RuntimeCompiler,
    LocalBaker,
}

impl ShaderSetupMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::RuntimeCompiler => "Prepare during play",
            Self::LocalBaker => "Pre-bake",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::RuntimeCompiler => Self::LocalBaker,
            Self::LocalBaker => Self::RuntimeCompiler,
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Self::RuntimeCompiler => "Optional pre-bake. You can also prepare shaders during play.",
            Self::LocalBaker => "Prepare shaders on this PC before playing",
        }
    }
}

/// Ordered stages of the first-run native setup pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupStageKind {
    ConvertExecutable,
    BakeTexturePacks,
    VerifyPacks,
    LocalShaderSetup,
}

impl SetupStageKind {
    pub const ALL: [Self; 4] = [
        Self::ConvertExecutable,
        Self::LocalShaderSetup,
        Self::BakeTexturePacks,
        Self::VerifyPacks,
    ];

    pub fn index(self) -> usize {
        match self {
            Self::ConvertExecutable => 0,
            Self::LocalShaderSetup => 1,
            Self::BakeTexturePacks => 2,
            Self::VerifyPacks => 3,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::ConvertExecutable => "Prepare game files",
            Self::BakeTexturePacks => "Texture packs",
            Self::VerifyPacks => "Check texture packs",
            Self::LocalShaderSetup => "Shader setup",
        }
    }
}

/// Execution state for an individual setup stage.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SetupStageStatus {
    #[default]
    Pending,
    Resumable {
        done: u32,
        total: u32,
    },
    Running {
        done: u32,
        total: u32,
        detail: String,
    },
    Done {
        summary: String,
    },
    Failed {
        error: String,
    },
    Skipped {
        reason: String,
    },
}

impl SetupStageStatus {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Running { .. })
    }

    pub fn is_done(&self) -> bool {
        matches!(self, Self::Done { .. } | Self::Skipped { .. })
    }

    pub fn is_failed(&self) -> bool {
        matches!(self, Self::Failed { .. })
    }

    pub fn is_resumable(&self) -> bool {
        matches!(self, Self::Resumable { done, total } if *done > 0 && *done < *total)
    }

    pub fn badge_text(&self) -> String {
        match self {
            Self::Pending => "Pending".into(),
            Self::Resumable { done, total } => format!("Resume · {done}/{total}"),
            Self::Running { done, total, .. } if *total > 0 => format!("{done}/{total}"),
            Self::Running { .. } => "Running".into(),
            Self::Done { .. } => "Done".into(),
            Self::Failed { .. } => "Failed".into(),
            Self::Skipped { .. } => "Skipped".into(),
        }
    }
}

/// Single displayed row in the step-by-step setup list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupStageRow {
    pub kind: SetupStageKind,
    pub title: String,
    pub status: SetupStageStatus,
}

impl SetupStageRow {
    pub fn new(kind: SetupStageKind) -> Self {
        Self {
            kind,
            title: kind.title().into(),
            status: SetupStageStatus::Pending,
        }
    }
}

/// Readiness tier for a hardware or storage preflight capability chip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapabilityLevel {
    Checking,
    Ready,
    Advisory,
    Required,
}

impl CapabilityLevel {
    pub fn label(self) -> &'static str {
        match self {
            Self::Checking => CHECKING,
            Self::Ready => "Ready",
            Self::Advisory => "Advisory",
            Self::Required => "Required",
        }
    }

    pub fn is_blocking(self) -> bool {
        matches!(self, Self::Required)
    }
}

/// Compact hardware or storage preflight chip with actionable remediation guidance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityBadge {
    pub id: String,
    pub label: String,
    pub status_text: String,
    pub level: CapabilityLevel,
    pub summary: String,
    pub remediation: String,
}

impl CapabilityBadge {
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        level: CapabilityLevel,
        summary: impl Into<String>,
        remediation: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            status_text: level.label().into(),
            level,
            summary: summary.into(),
            remediation: remediation.into(),
        }
    }

    pub fn checking(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self::new(
            id,
            label,
            CapabilityLevel::Checking,
            CHECKING,
            "This check is still running.",
        )
    }

    pub fn ready(
        id: impl Into<String>,
        label: impl Into<String>,
        summary: impl Into<String>,
    ) -> Self {
        let summary = summary.into();
        let remediation = summary.clone();
        Self::new(id, label, CapabilityLevel::Ready, summary, remediation)
    }

    pub fn advisory(
        id: impl Into<String>,
        label: impl Into<String>,
        summary: impl Into<String>,
        remediation: impl Into<String>,
    ) -> Self {
        Self::new(id, label, CapabilityLevel::Advisory, summary, remediation)
    }

    pub fn required(
        id: impl Into<String>,
        label: impl Into<String>,
        summary: impl Into<String>,
        remediation: impl Into<String>,
    ) -> Self {
        Self::new(id, label, CapabilityLevel::Required, summary, remediation)
    }
}

/// Strongly typed user intent emitted by the first-run Native Setup UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SetupUiAction {
    BrowseSourceFolder,
    BrowseInstallFolder,
    MoveInstall(PathBuf),
    StartSetup,
    ResumeSetup,
    BakeTextures,
    CancelSetup,
    RetrySetup,
    ToggleShaderMode(ShaderSetupMode),
    Play,
    OpenSettings,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupPhase {
    Checking,
    Ready,
    Running,
    Blocked,
    Failed,
    Resumable,
    Fresh,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeSetupViewState {
    pub source_dir: Option<PathBuf>,
    pub source_status: SourceFolderStatus,
    pub install_dir: Option<PathBuf>,
    pub available_bytes: u64,
    pub space_unknown: bool,
    pub needed_bytes: u64,
    pub filesystem_name: String,
    pub stages: [SetupStageRow; 4],
    pub texture_packs_done: u32,
    pub texture_packs_total: u32,
    pub textures_finished: bool,
    pub shader_mode: ShaderSetupMode,
    pub shader_baker_available: bool,
    pub scanning: bool,
    pub choosing_source: bool,
    pub current_item: String,
    pub elapsed_secs: u64,
    pub running: bool,
    pub baking_textures: bool,
    pub verifying_existing: bool,
    pub canceling: bool,
    pub play_pending: bool,
    pub last_error: Option<String>,
    pub core_ready: bool,
    pub ready_to_play: bool,
    pub capabilities: Vec<CapabilityBadge>,
    pub selected_badge: Option<usize>,
}

impl Default for NativeSetupViewState {
    fn default() -> Self {
        Self::new(None)
    }
}

impl NativeSetupViewState {
    pub fn new(install_dir: Option<PathBuf>) -> Self {
        Self {
            source_dir: None,
            source_status: SourceFolderStatus::Unselected,
            install_dir,
            available_bytes: 0,
            space_unknown: false,
            needed_bytes: DEFAULT_REQUIRED_FREE_BYTES,
            filesystem_name: CHECKING.into(),
            stages: SetupStageKind::ALL.map(SetupStageRow::new),
            texture_packs_done: 0,
            texture_packs_total: DEFAULT_TEXTURE_PACK_TOTAL,
            textures_finished: false,
            shader_mode: ShaderSetupMode::RuntimeCompiler,
            shader_baker_available: true,
            scanning: false,
            choosing_source: false,
            current_item: String::new(),
            elapsed_secs: 0,
            running: false,
            baking_textures: false,
            verifying_existing: false,
            canceling: false,
            play_pending: false,
            last_error: None,
            core_ready: false,
            ready_to_play: false,
            capabilities: native_setup_backend::checking_badges(),
            selected_badge: None,
        }
    }

    pub fn begin_check(&mut self, capabilities: Vec<CapabilityBadge>) {
        self.scanning = true;
        self.filesystem_name = CHECKING.into();
        self.space_unknown = false;
        self.available_bytes = 0;
        self.current_item = "Checking the installation and hardware…".into();
        self.last_error = None;
        self.selected_badge = None;
        self.capabilities = capabilities;
    }

    pub fn phase(&self) -> SetupPhase {
        if self.scanning {
            SetupPhase::Checking
        } else if self.ready_to_play {
            SetupPhase::Ready
        } else if self.running {
            SetupPhase::Running
        } else if !self.source_status.is_ready()
            || self.has_blocking_capability()
            || !self.has_sufficient_space()
        {
            SetupPhase::Blocked
        } else if self.has_error() {
            SetupPhase::Failed
        } else if self.has_partial_resume() {
            SetupPhase::Resumable
        } else {
            SetupPhase::Fresh
        }
    }

    pub fn stage(&self, kind: SetupStageKind) -> &SetupStageRow {
        &self.stages[kind.index()]
    }

    pub fn stage_mut(&mut self, kind: SetupStageKind) -> &mut SetupStageRow {
        &mut self.stages[kind.index()]
    }

    pub fn set_stage_status(&mut self, kind: SetupStageKind, status: SetupStageStatus) {
        if kind == SetupStageKind::BakeTexturePacks {
            match &status {
                SetupStageStatus::Resumable { done, total }
                | SetupStageStatus::Running { done, total, .. } => {
                    self.texture_packs_done = *done;
                    if *total > 0 {
                        self.texture_packs_total = *total;
                    }
                }
                SetupStageStatus::Done { .. } => {
                    self.texture_packs_done = self.texture_packs_total;
                }
                _ => {}
            }
        }
        self.stages[kind.index()].status = status;
    }

    pub fn has_sufficient_space(&self) -> bool {
        self.needed_bytes == 0 || self.available_bytes >= self.needed_bytes
    }

    pub fn has_blocking_capability(&self) -> bool {
        self.capabilities.iter().any(|b| b.level.is_blocking())
    }

    pub fn can_bake_textures(&self) -> bool {
        self.core_ready
            && self.can_start_or_resume()
            && !self.textures_finished
            && self.texture_packs_total > 0
    }

    pub fn has_partial_resume(&self) -> bool {
        if self.running || self.ready_to_play {
            return false;
        }
        let partial_packs =
            self.texture_packs_done > 0 && self.texture_packs_done < self.texture_packs_total;
        partial_packs
            || self
                .stages
                .iter()
                .any(|s| s.status.is_resumable() || s.status.is_done())
    }

    pub fn has_error(&self) -> bool {
        self.last_error.is_some() || self.stages.iter().any(|s| s.status.is_failed())
    }

    pub fn error_message(&self) -> Option<&str> {
        if let Some(err) = self.last_error.as_deref()
            && !err.trim().is_empty()
        {
            return Some(err);
        }
        self.stages.iter().find_map(|s| match &s.status {
            SetupStageStatus::Failed { error } if !error.trim().is_empty() => Some(error.as_str()),
            _ => None,
        })
    }

    pub fn callout_error(&self) -> Option<&str> {
        match self.phase() {
            SetupPhase::Checking | SetupPhase::Running => None,
            _ => self.error_message(),
        }
    }

    pub fn can_start_or_resume(&self) -> bool {
        self.source_status.is_ready()
            && !self.scanning
            && !self.running
            && !self.ready_to_play
            && !self.has_blocking_capability()
            && self.has_sufficient_space()
    }

    /// Primary footer action available for the current state (never returns a dead action).
    pub fn primary_action(&self) -> Option<SetupUiAction> {
        match self.phase() {
            SetupPhase::Checking => None,
            SetupPhase::Blocked => self
                .suggested_install()
                .map(|dir| SetupUiAction::MoveInstall(dir.to_owned())),
            SetupPhase::Ready => Some(SetupUiAction::Play),
            SetupPhase::Running => (!self.canceling).then_some(SetupUiAction::CancelSetup),
            _ if self.can_bake_textures() => Some(SetupUiAction::BakeTextures),
            SetupPhase::Failed => Some(SetupUiAction::RetrySetup),
            SetupPhase::Resumable => Some(SetupUiAction::ResumeSetup),
            SetupPhase::Fresh => Some(SetupUiAction::StartSetup),
        }
    }

    pub fn install_is_inside_source(&self) -> bool {
        matches!(
            self.source_status,
            SourceFolderStatus::InstallInsideSource { .. }
        )
    }

    pub fn suggested_install(&self) -> Option<&Path> {
        match &self.source_status {
            SourceFolderStatus::InstallInsideSource { suggested } => suggested.as_deref(),
            _ => None,
        }
    }

    fn texture_counts(&self) -> (u32, u32) {
        match self.stage(SetupStageKind::VerifyPacks).status {
            SetupStageStatus::Running { done, total, .. } if total > 0 => (done, total),
            _ => (self.texture_packs_done, self.texture_packs_total),
        }
    }

    pub fn texture_fraction(&self) -> f32 {
        if self.textures_finished {
            return 1.0;
        }
        let (done, total) = self.texture_counts();
        progress_fraction(done, total).unwrap_or(0.0).min(0.99)
    }

    pub fn texture_percent(&self) -> Option<u32> {
        let measured = !self.running || self.textures_finished || self.texture_stage_active();
        let percent = (self.texture_fraction() * 100.0).round() as u32;
        (!self.scanning && measured && (percent > 0 || !self.running)).then_some(percent)
    }

    fn texture_stage_active(&self) -> bool {
        [SetupStageKind::BakeTexturePacks, SetupStageKind::VerifyPacks]
            .into_iter()
            .any(|kind| self.stage(kind).status.is_active())
    }

    fn textures_wait_for_shaders(&self) -> bool {
        self.running
            && !self.baking_textures
            && !self.textures_finished
            && !self.texture_stage_active()
    }

    fn texture_activity(&self) -> &'static str {
        if self.stage(SetupStageKind::VerifyPacks).status.is_active() {
            "Verifying texture packs"
        } else if self.verifying_existing {
            "Verifying existing texture packs"
        } else {
            "Baking texture packs"
        }
    }

    fn texture_status_pill(&self) -> String {
        let activity = if !self.texture_stage_active() {
            "Checking Textures"
        } else if self.texture_activity().starts_with("Verifying") {
            "Verifying Textures"
        } else {
            "Baking Textures"
        };
        match self.texture_percent() {
            Some(percent) => format!("{activity} · {percent}%"),
            None => activity.into(),
        }
    }

    pub fn texture_progress_text(&self) -> String {
        let (done, total) = self.texture_counts();
        if self.textures_wait_for_shaders() {
            return format!("Texture packs: {WAITING_FOR_SHADERS}");
        }
        if total == 0 {
            return "Choose the source folder to check its texture packs".into();
        }
        if self.textures_finished {
            return format!("{total} / {total} texture packs ready");
        }
        if self.running && self.texture_stage_active() {
            return format!("{}: {done} / {total}", self.texture_activity());
        }
        if self.running {
            return "Checking texture packs…".into();
        }
        if done == total {
            return format!("{done} / {total} texture packs found — finish verification");
        }
        format!(
            "{done} / {total} texture packs ready — {} remaining",
            total.saturating_sub(done)
        )
    }

    pub fn stage_title(&self, row: &SetupStageRow) -> String {
        match row.kind {
            SetupStageKind::BakeTexturePacks
                if self.textures_wait_for_shaders() && self.texture_packs_done == 0 =>
            {
                row.title.clone()
            }
            SetupStageKind::BakeTexturePacks => format!(
                "{} ({}/{})",
                row.title, self.texture_packs_done, self.texture_packs_total
            ),
            SetupStageKind::LocalShaderSetup => {
                format!("{} · {}", row.title, self.shader_mode.label())
            }
            _ => row.title.clone(),
        }
    }

    pub fn stage_subtitle(&self, row: &SetupStageRow) -> String {
        match &row.status {
            SetupStageStatus::Pending => match row.kind {
                SetupStageKind::LocalShaderSetup => self.shader_mode.subtitle().into(),
                SetupStageKind::BakeTexturePacks if self.textures_wait_for_shaders() => {
                    WAITING_FOR_SHADERS.into()
                }
                SetupStageKind::BakeTexturePacks => "All texture packs are required to play".into(),
                SetupStageKind::VerifyPacks => "Verification starts after preparation".into(),
                SetupStageKind::ConvertExecutable => "Waiting to start".into(),
            },
            SetupStageStatus::Resumable { done, total } => {
                format!("{done} / {total} texture packs verified on disk")
            }
            SetupStageStatus::Running { detail, .. } => {
                if detail.is_empty() {
                    "Working…".into()
                } else {
                    detail.clone()
                }
            }
            SetupStageStatus::Done { summary } => summary.clone(),
            SetupStageStatus::Failed { error } => error.clone(),
            SetupStageStatus::Skipped { reason } => reason.clone(),
        }
    }

    fn checking_space(&self) -> bool {
        self.scanning || (self.filesystem_name == CHECKING && self.available_bytes == 0)
    }

    pub fn free_space_text(&self) -> String {
        if self.checking_space() {
            return CHECKING.into();
        }
        if self.space_unknown {
            return if self.needed_bytes == 0 {
                "Free space unknown".into()
            } else {
                format!(
                    "Free space unknown · ~{} needed",
                    format_gib(self.needed_bytes)
                )
            };
        }
        let avail = format_gib(self.available_bytes);
        let needed = format_gib(self.needed_bytes);
        if self.needed_bytes == 0 {
            format!("{avail} available")
        } else {
            format!("{avail} available · ~{needed} needed for texture packs")
        }
    }

    fn is_baking_textures(&self) -> bool {
        self.baking_textures
            || self
                .stage(SetupStageKind::BakeTexturePacks)
                .status
                .is_active()
            || self.stage(SetupStageKind::VerifyPacks).status.is_active()
    }

    fn stop_copy(&self) -> StopCopy {
        if self.is_baking_textures() && self.verifying_existing {
            StopCopy {
                button: "Pause Texture Check",
                progress: "Pausing…",
                toast: "Pausing texture check…",
            }
        } else if self.is_baking_textures() {
            StopCopy {
                button: "Pause Texture Bake",
                progress: "Pausing…",
                toast: "Pausing texture bake…",
            }
        } else if self.ready_to_play {
            StopCopy {
                button: "Stop Shader Pre-Bake",
                progress: "Stopping…",
                toast: "Stopping shader pre-bake…",
            }
        } else {
            StopCopy {
                button: "Cancel Setup",
                progress: "Canceling…",
                toast: "Canceling setup…",
            }
        }
    }

    pub fn elapsed_text(&self) -> String {
        if self.canceling {
            return self.stop_copy().progress.into();
        }
        format!("Elapsed {}", format_elapsed(self.elapsed_secs))
    }

    pub fn active_badge_index(&self, hovered_control: Option<u32>) -> Option<usize> {
        if let Some(id) = hovered_control
            && (NATIVE_SETUP_BADGE_BASE..=NATIVE_SETUP_BADGE_MAX).contains(&id)
        {
            let idx = (id - NATIVE_SETUP_BADGE_BASE) as usize;
            if idx < self.capabilities.len() {
                return Some(idx);
            }
        }
        if let Some(idx) = self.selected_badge
            && idx < self.capabilities.len()
        {
            return Some(idx);
        }
        self.capabilities
            .iter()
            .position(|b| b.level == CapabilityLevel::Required)
            .or_else(|| {
                self.capabilities
                    .iter()
                    .position(|b| b.level == CapabilityLevel::Advisory)
            })
            .or_else(|| (!self.capabilities.is_empty()).then_some(0))
    }

    /// Apply immediate local UI state transitions for a user action.
    pub fn apply_local_action(&mut self, action: &SetupUiAction) {
        match action {
            SetupUiAction::ToggleShaderMode(mode) if !self.running => {
                self.shader_mode = *mode;
            }
            SetupUiAction::CancelSetup if self.running => {
                self.canceling = true;
            }
            SetupUiAction::RetrySetup if !self.running => {
                self.last_error = None;
                self.canceling = false;
                for row in &mut self.stages {
                    if row.status.is_failed() {
                        row.status = if row.kind == SetupStageKind::BakeTexturePacks
                            && self.texture_packs_done > 0
                            && self.texture_packs_done < self.texture_packs_total
                        {
                            SetupStageStatus::Resumable {
                                done: self.texture_packs_done,
                                total: self.texture_packs_total,
                            }
                        } else {
                            SetupStageStatus::Pending
                        };
                    }
                }
            }
            _ => {}
        }
    }

    pub fn blocked_summary(&self) -> Option<String> {
        if self.scanning {
            return None;
        }
        if !self.source_status.is_ready() {
            return Some(self.source_status.detail());
        }
        if !self.has_sufficient_space() {
            return Some(if self.space_unknown {
                "Check free space on the install drive before baking texture packs.".into()
            } else {
                format!(
                    "Free up about {} on the install drive to continue.",
                    format_gib(self.needed_bytes.saturating_sub(self.available_bytes))
                )
            });
        }
        if let Some(req) = self
            .capabilities
            .iter()
            .find(|b| b.level == CapabilityLevel::Required)
        {
            return Some(format!(
                "{} needs attention. Select the check for details.",
                req.label
            ));
        }
        None
    }
}

struct StopCopy {
    button: &'static str,
    progress: &'static str,
    toast: &'static str,
}

fn level_color(level: CapabilityLevel) -> Rgba {
    match level {
        CapabilityLevel::Checking => SUB,
        CapabilityLevel::Ready => GREEN,
        CapabilityLevel::Advisory => AMBER,
        CapabilityLevel::Required => PINK,
    }
}

fn stage_accent(status: &SetupStageStatus) -> Rgba {
    match status {
        SetupStageStatus::Pending => SUB,
        SetupStageStatus::Resumable { .. } => AMBER,
        SetupStageStatus::Running { .. } => CYAN,
        SetupStageStatus::Done { .. } => GREEN,
        SetupStageStatus::Failed { .. } => PINK,
        SetupStageStatus::Skipped { .. } => SUB,
    }
}

fn draw_pill(p: &mut Painter, r: Rect, text: &str, fill: Rgba, border: Rgba, fg: Rgba) {
    p.rect(r, fill, ROUND);
    p.border(r, border, 1., ROUND, None);
    let fitted = fit(p, text, (r.w - 14.).max(16.), font::CAPTION);
    p.text_center(&fitted, r.x + r.w * 0.5, r.y + r.h * 0.5 + 5., font::CAPTION, fg);
}

fn paint_native_callout(
    p: &mut Painter,
    strip: Rect,
    text: &str,
    text_w: f32,
    fill: Rgba,
    accent: Rgba,
) {
    p.rect(strip, fill, RADIUS_SM);
    p.border(strip, accent, 1., RADIUS_SM, None);
    let token = font::CAPTION_REG;
    for (n, line) in wrap_clamped(p, text, text_w, token, ERROR_LINES)
        .iter()
        .enumerate()
    {
        let baseline = strip.y + 23. + n as f32 * token.line;
        p.text(line, strip.x + 12., baseline, token, accent, false);
    }
}

impl AppState {
    pub fn native_setup(&self) -> &NativeSetupViewState {
        &self.native_setup
    }

    pub fn native_setup_mut(&mut self) -> &mut NativeSetupViewState {
        &mut self.native_setup
    }

    pub fn open_native_setup(&mut self, state: NativeSetupViewState) {
        self.native_setup = state;
        self.native_setup_actions.clear();
        self.goto(Page::NativeSetup);
    }

    pub fn take_native_setup_actions(&mut self) -> Vec<SetupUiAction> {
        std::mem::take(&mut self.native_setup_actions)
    }

    pub(crate) fn native_setup_initial_focus(&self) -> u32 {
        if self.native_setup.choosing_source && !self.native_setup.running {
            return NATIVE_SETUP_BROWSE_SOURCE;
        }
        match self.native_setup.primary_action() {
            Some(SetupUiAction::Play) => NATIVE_SETUP_PLAY,
            Some(SetupUiAction::BakeTextures) => NATIVE_SETUP_BAKE,
            Some(SetupUiAction::CancelSetup) => NATIVE_SETUP_CANCEL,
            Some(SetupUiAction::RetrySetup) => NATIVE_SETUP_RETRY,
            Some(SetupUiAction::ResumeSetup) => NATIVE_SETUP_RESUME,
            Some(SetupUiAction::StartSetup) => NATIVE_SETUP_START,
            Some(SetupUiAction::MoveInstall(_)) => NATIVE_SETUP_MOVE_INSTALL,
            None if self.native_setup.install_is_inside_source() => NATIVE_SETUP_BROWSE_INSTALL,
            _ => NATIVE_SETUP_BROWSE_SOURCE,
        }
    }

    pub(crate) fn activate_native_setup(&mut self, id: u32) -> Result<Action> {
        let action = self.native_setup_control(id)?;
        if self.native_backend.is_none() {
            return Ok(action);
        }
        for intent in self.take_native_setup_actions() {
            self.native_setup_intent(intent)?;
        }
        Ok(match action {
            Action::Pick => Action::PickNativeSource,
            Action::PickCache => Action::PickNativeInstall,
            other => other,
        })
    }

    fn native_setup_control(&mut self, id: u32) -> Result<Action> {
        match id {
            NATIVE_SETUP_BROWSE_SOURCE | NATIVE_SETUP_CHOOSE_SOURCE => {
                if !self.native_setup.running {
                    self.native_setup_actions
                        .push(SetupUiAction::BrowseSourceFolder);
                    return Ok(Action::Pick);
                }
            }
            NATIVE_SETUP_MOVE_INSTALL => {
                if let Some(action @ SetupUiAction::MoveInstall(_)) =
                    self.native_setup.primary_action()
                {
                    self.native_setup_actions.push(action);
                }
            }
            NATIVE_SETUP_BROWSE_INSTALL | NATIVE_SETUP_CHOOSE_INSTALL => {
                if !self.native_setup.running {
                    self.native_setup_actions
                        .push(SetupUiAction::BrowseInstallFolder);
                    return Ok(Action::PickCache);
                }
            }
            NATIVE_SETUP_SHADER_MODE => {
                if !self.native_setup.running
                    && !self.native_setup.scanning
                    && self.native_setup.shader_baker_available
                {
                    let next = self.native_setup.shader_mode.toggle();
                    let action = SetupUiAction::ToggleShaderMode(next);
                    self.native_setup.apply_local_action(&action);
                    self.native_setup_actions.push(action);
                    if self.native_setup.ready_to_play {
                        self.native_setup_actions.push(SetupUiAction::StartSetup);
                    } else {
                        self.toast(format!("Shader setup · {}", next.label()), None);
                    }
                }
            }
            NATIVE_SETUP_START => {
                if self.native_setup.primary_action() == Some(SetupUiAction::StartSetup) {
                    self.native_setup_actions.push(SetupUiAction::StartSetup);
                    self.toast("Starting native setup…".into(), None);
                }
            }
            NATIVE_SETUP_RESUME => {
                if self.native_setup.primary_action() == Some(SetupUiAction::ResumeSetup) {
                    self.native_setup_actions.push(SetupUiAction::ResumeSetup);
                    self.toast("Continuing native setup…".into(), None);
                }
            }
            NATIVE_SETUP_BAKE => {
                if self.native_setup.can_bake_textures() {
                    self.native_setup_actions.push(SetupUiAction::BakeTextures);
                }
            }
            NATIVE_SETUP_CANCEL => {
                if self.native_setup.running && !self.native_setup.canceling {
                    let action = SetupUiAction::CancelSetup;
                    self.native_setup.apply_local_action(&action);
                    self.native_setup_actions.push(action);
                    self.toast(self.native_setup.stop_copy().toast.into(), None);
                }
            }
            NATIVE_SETUP_RETRY => {
                if self.native_setup.primary_action() == Some(SetupUiAction::RetrySetup) {
                    let action = SetupUiAction::RetrySetup;
                    self.native_setup.apply_local_action(&action);
                    self.native_setup_actions.push(action);
                    self.toast("Retrying native setup…".into(), None);
                }
            }
            NATIVE_SETUP_PLAY => {
                if self.native_setup.ready_to_play && !self.native_setup.play_pending {
                    self.native_setup_actions.push(SetupUiAction::Play);
                    return self.request_play();
                }
            }
            NATIVE_SETUP_SETTINGS => {
                if self.native_setup.ready_to_play {
                    self.native_setup_actions.push(SetupUiAction::OpenSettings);
                    self.goto(Page::Graphics);
                }
            }
            NATIVE_SETUP_COPY_ERROR => {
                if let Some(error) = self.native_setup.error_message() {
                    return Ok(Action::Copy(error.to_owned()));
                }
            }
            NATIVE_SETUP_BADGE_BASE..=NATIVE_SETUP_BADGE_MAX => {
                let idx = (id - NATIVE_SETUP_BADGE_BASE) as usize;
                if idx < self.native_setup.capabilities.len() {
                    self.native_setup.selected_badge = Some(idx);
                    self.focus = id;
                }
            }
            _ => {}
        }
        Ok(Action::None)
    }

    pub(crate) fn paint_native_setup(&mut self, p: &mut Painter, x: f32, y: f32) {
        let state = self.native_setup.clone();
        let left = x + 48.;
        let right = x + 1232.;

        // Header strip
        label(
            p,
            "LARP MORE BETTER · NATIVE SETUP",
            left,
            y + 24.,
            font::LABEL,
            PINK,
        );
        let phase = state.phase();
        let headline = match phase {
            SetupPhase::Checking => "Checking Native Setup",
            SetupPhase::Ready => "Ready to Play",
            SetupPhase::Running => "Preparing Native Install",
            _ if state.has_error() => "Setup Needs Attention",
            _ if state.can_bake_textures() => "Prepare Required Texture Packs",
            SetupPhase::Resumable => "Resume Native Setup",
            _ => "First-Run Native Setup",
        };
        label(p, headline, left, y + 60., font::TITLE, WHITE);

        let (status_text, status_color) = match phase {
            SetupPhase::Checking => (CHECKING.into(), SUB),
            SetupPhase::Ready if state.play_pending => ("Starting Play…".into(), AMBER),
            SetupPhase::Ready => ("Ready to Play".into(), GREEN),
            SetupPhase::Running if state.baking_textures => (state.texture_status_pill(), CYAN),
            SetupPhase::Running => ("In Progress".into(), CYAN),
            SetupPhase::Blocked => ("Action Required".into(), PINK),
            SetupPhase::Failed => ("Setup Failed".into(), PINK),
            SetupPhase::Resumable => (
                format!(
                    "Resume · {}/{}",
                    state.texture_packs_done, state.texture_packs_total
                ),
                AMBER,
            ),
            SetupPhase::Fresh => ("Ready to Start".into(), CYAN),
        };
        self.paint_native_recovery_actions(p, right - 232., y + 16.);
        draw_pill(
            p,
            Rect::new(right - 220., y + 16., 220., BTN_MD),
            &status_text,
            PANEL.with_alpha(235),
            status_color,
            status_color,
        );

        // Left column: Source & Install readiness card + Setup stages card
        self.paint_native_source_card(p, &state, Rect::new(left, y + 80., 736., 196.));
        self.paint_native_stages_card(p, &state, Rect::new(left, y + 290., 736., 390.));

        // Right column: Hardware capability chips + remediation detail panel
        self.paint_native_capabilities_card(p, &state, Rect::new(left + 756., y + 80., 428., 600.));

        // Footer action bar (zero dead controls)
        self.paint_native_footer(p, &state, left, right, y + 692.);
    }

    fn paint_native_recovery_actions(
        &mut self,
        p: &mut Painter,
        right: f32,
        top: f32,
    ) {
        let update = match &self.update {
            Some(update) if update.has_download() => (UPDATE_APPLY, "Update & Restart"),
            Some(_) => (UPDATE_OPEN, "Release Notes"),
            None if self.update_job.is_some() => (UPDATE_CHECK, "Checking for Updates…"),
            None => (UPDATE_CHECK, "Check for Updates"),
        };
        let actions = [
            (update, 204.),
            ((REPORT, "Bug Report"), 124.),
            ((LOGS, "Open Log"), 110.),
        ];
        let mut edge = right;
        let mut placed = Vec::with_capacity(actions.len());
        for ((id, text), width) in actions {
            edge -= width;
            placed.push((id, text, Rect::new(edge, top, width, BTN_MD)));
            edge -= 10.;
        }
        for (id, text, rect) in placed.into_iter().rev() {
            self.button(p, id, rect, text, id == UPDATE_APPLY);
        }
    }

    fn paint_native_error(&mut self, p: &mut Painter, strip: Rect, error: &str) {
        const BUTTON_W: f32 = 104.;
        paint_native_callout(
            p,
            strip,
            &format!("Error: {error}"),
            strip.w - BUTTON_W - 36.,
            ALERT,
            PINK,
        );
        let left = strip.right() - BUTTON_W - 12.;
        self.button(
            p,
            NATIVE_SETUP_COPY_ERROR,
            Rect::new(left, strip.y + (strip.h - BTN_SM) * 0.5, BUTTON_W, BTN_SM),
            "Copy",
            false,
        );
    }

    fn paint_native_source_card(&mut self, p: &mut Painter, state: &NativeSetupViewState, r: Rect) {
        boxy(p, r, PANEL.with_alpha(240));
        label(p, "Source & Install Folders", r.x + 20., r.y + 30., font::BODY, WHITE);

        let src_color = match &state.source_status {
            _ if state.scanning => SUB,
            SourceFolderStatus::Ready => GREEN,
            SourceFolderStatus::MissingRequiredFiles(_) => PINK,
            SourceFolderStatus::Moved { .. } | SourceFolderStatus::InstallInsideSource { .. } => {
                AMBER
            }
            SourceFolderStatus::Unselected => SUB,
        };
        let src_status = if state.scanning {
            CHECKING
        } else {
            state.source_status.pill_label()
        };
        let conflict = !state.scanning && state.install_is_inside_source();
        let pill_w = if conflict { 262. } else { 146. };
        draw_pill(
            p,
            Rect::new(r.right() - 20. - pill_w, r.y + 10., pill_w, 28.),
            src_status,
            BASE.with_alpha(220),
            src_color,
            src_color,
        );

        // Source folder row
        let row_w = if state.running { r.w - 40. } else { r.w - 186. };
        label(
            p,
            "Source folder",
            r.x + 20.,
            r.y + 56.,
            font::CAPTION_REG,
            MUTED,
        );
        let src_path = state
            .source_dir
            .as_ref()
            .map(|d| d.display().to_string())
            .unwrap_or_else(|| "No source folder selected".into());
        let src_fit = fit(p, &src_path, row_w, font::LABEL_REG);
        label(
            p,
            &src_fit,
            r.x + 20.,
            r.y + 78.,
            font::LABEL_REG,
            if conflict || state.source_status.is_ready() {
                MUTED
            } else {
                src_color
            },
        );
        if !state.scanning && !conflict && !state.source_status.is_ready() {
            let detail = fit(p, &state.source_status.detail(), row_w, font::CAPTION);
            label(p, &detail, r.x + 20., r.y + 98., font::CAPTION, src_color);
        }
        if !state.running {
            self.button(
                p,
                NATIVE_SETUP_BROWSE_SOURCE,
                Rect::new(r.right() - 152., r.y + 42., 132., BTN_MD),
                "Browse…",
                false,
            );
        }

        // Install folder row
        label(
            p,
            "Install folder",
            r.x + 20.,
            r.y + 122.,
            font::CAPTION_REG,
            MUTED,
        );
        let dst_path = state
            .install_dir
            .as_ref()
            .map(|d| d.display().to_string())
            .unwrap_or_else(|| self.root.display().to_string());
        let dst_fit = fit(p, &dst_path, row_w, font::LABEL_REG);
        let dst_color = if conflict { AMBER } else { MUTED };
        label(p, &dst_fit, r.x + 20., r.y + 142., font::LABEL_REG, dst_color);
        if conflict {
            let hint = match state.suggested_install() {
                Some(dir) => format!("Inside the source folder. Suggested: {}", dir.display()),
                None => "Inside the source folder. Choose a folder outside it.".into(),
            };
            let hint = fit(p, &hint, r.w - 40., font::CAPTION);
            label(p, &hint, r.x + 20., r.y + 160., font::CAPTION, AMBER);
        }
        if !state.running {
            self.button(
                p,
                NATIVE_SETUP_BROWSE_INSTALL,
                Rect::new(r.right() - 152., r.y + 108., 132., BTN_MD),
                "Change…",
                false,
            );
        }

        // Separate free-space readout
        let (space_color, space_text) = if state.checking_space() {
            (SUB, "Checking disk space…".into())
        } else if state.space_unknown {
            (SUB, state.free_space_text())
        } else if state.has_sufficient_space() {
            (GREEN, state.free_space_text())
        } else {
            (AMBER, state.free_space_text())
        };
        let space_text = fit(p, &space_text, r.w - 210., font::CAPTION);
        label(p, &space_text, r.x + 20., r.y + 178., font::CAPTION, space_color);

        let meter = Rect::new(r.right() - 188., r.y + 168., 168., 10.);
        p.rect(meter, BASE, ROUND);
        let ratio = if state.checking_space() || state.space_unknown {
            0.0
        } else if state.needed_bytes == 0 {
            1.0
        } else {
            (state.available_bytes as f64 / state.needed_bytes as f64).clamp(0.0, 1.0) as f32
        };
        if ratio > 0.0 {
            p.rect(
                Rect::new(meter.x, meter.y, (meter.w * ratio).max(8.), meter.h),
                space_color,
                ROUND,
            );
        }
    }

    fn paint_native_stages_card(&mut self, p: &mut Painter, state: &NativeSetupViewState, r: Rect) {
        boxy(p, r, PANEL.with_alpha(240));
        label(p, "Setup Progress", r.x + 20., r.y + 30., font::BODY, WHITE);

        let offers_shaders = !state.scanning && state.shader_baker_available;
        if state.running {
            let elapsed = state.elapsed_text();
            p.text_right(
                &elapsed,
                r.right() - 20.,
                r.y + 30.,
                font::LABEL,
                if state.canceling { AMBER } else { CYAN },
                true,
            );
        } else if offers_shaders {
            let mode_label = match (state.ready_to_play, state.shader_mode) {
                (true, ShaderSetupMode::RuntimeCompiler) => "Pre-bake Shaders (~2–5 min)".into(),
                (true, ShaderSetupMode::LocalBaker) => "Prepare Shaders During Play".into(),
                (false, mode) => format!("Shaders: {}", mode.label()),
            };
            self.button(
                p,
                NATIVE_SETUP_SHADER_MODE,
                Rect::new(r.right() - 322., r.y + 11., 302., BTN_SM),
                &mode_label,
                false,
            );
        }

        // 4 stage rows
        for (idx, row) in state.stages.iter().enumerate() {
            let row_rect = Rect::new(r.x + 20., r.y + 52. + idx as f32 * 50., r.w - 40., 44.);
            let accent = stage_accent(&row.status);
            let bg = if row.status.is_active() {
                SELECTED
            } else if row.status.is_failed() {
                ALERT
            } else {
                BASE.with_alpha(215)
            };
            p.rect(row_rect, bg, RADIUS_SM);
            p.border(
                row_rect,
                if row.status.is_active() || row.status.is_failed() {
                    accent
                } else {
                    LINE
                },
                1.,
                RADIUS_SM,
                None,
            );

            // Step indicator circle/badge
            let badge_box = Rect::new(row_rect.x + 12., row_rect.y + 8., 28., 28.);
            p.rect(badge_box, accent.alpha(0.18), ROUND);
            p.border(badge_box, accent, 1., ROUND, None);
            if row.status.is_done() {
                p.check(badge_box.x + 6., badge_box.y + 6., 16., GREEN);
            } else {
                p.text_center(
                    &format!("{}", idx + 1),
                    badge_box.x + 14.,
                    badge_box.y + 19.,
                    font::CAPTION,
                    accent,
                );
            }

            // Stage title + subtitle
            let title_x = row_rect.x + 52.;
            let title_text = state.stage_title(row);
            let title_fit = fit(p, &title_text, row_rect.w - 236., font::LABEL);
            label(p, &title_fit, title_x, row_rect.y + 19., font::LABEL, WHITE);

            let sub_text = state.stage_subtitle(row);
            let sub_fit = fit(p, &sub_text, row_rect.w - 236., font::CAPTION_REG);
            label(
                p,
                &sub_fit,
                title_x,
                row_rect.y + 37.,
                font::CAPTION_REG,
                if row.status.is_failed() { PINK } else { MUTED },
            );

            // Right status pill (includes Resume badge when partial packs exist)
            let pill_text = row.status.badge_text();
            draw_pill(
                p,
                Rect::new(row_rect.right() - 166., row_rect.y + 8., 154., 28.),
                &pill_text,
                PANEL.with_alpha(230),
                accent,
                accent,
            );
        }

        let status_y = r.y + 274.;
        let (status, color) = if state.scanning {
            (CHECKING.into(), SUB)
        } else {
            let color = if state.textures_finished {
                GREEN
            } else if state.has_error() {
                PINK
            } else {
                CYAN
            };
            (state.texture_progress_text(), color)
        };
        label(p, &status, r.x + 20., status_y, font::CAPTION, color);
        self.paint_setup_bar(p, r, state.texture_percent(), color, state.running);

        let strip = Rect::new(r.x + 20., r.y + 304., r.w - 40., 80.);
        if let Some(error) = state.callout_error() {
            self.paint_native_error(p, strip, error);
            return;
        }
        if let Some(blocker) = state.blocked_summary().filter(|_| !state.running) {
            let text_w = strip.w - 24.;
            let lines = wrap_clamped(p, &blocker, text_w, font::CAPTION_REG, ERROR_LINES).len();
            let height = 18. + lines as f32 * font::CAPTION.line;
            let strip = Rect::new(strip.x, strip.y, strip.w, height);
            paint_native_callout(p, strip, &blocker, text_w, CAUTION, AMBER);
            return;
        }

        // Current item line
        let item_text = if !state.current_item.trim().is_empty() {
            state.current_item.clone()
        } else if state.ready_to_play {
            "Texture packs verified.".into()
        } else if state.core_ready {
            "Finish baking the required texture packs to play.".into()
        } else {
            "Ready to prepare local native assets from your source folder.".into()
        };
        let item_fit = fit(p, &item_text, r.w - 40., font::LABEL_REG);
        label(
            p,
            &item_fit,
            r.x + 20.,
            r.y + 328.,
            font::LABEL_REG,
            if state.running { CYAN } else { MUTED },
        );
    }

    fn paint_setup_bar(
        &mut self,
        p: &mut Painter,
        r: Rect,
        percent: Option<u32>,
        color: Rgba,
        running: bool,
    ) {
        let bar = Rect::new(r.x + 20., r.y + 284., r.w - 110., 12.);
        p.rect(bar, LINE, ROUND);
        if let Some(percent) = percent.filter(|percent| *percent > 0) {
            let done = percent as f32 / 100.0;
            let fill = Rect::new(bar.x, bar.y, (bar.w * done).max(12.), bar.h);
            p.rect(fill, color, ROUND);
        } else if running {
            let t = if self.reduced() {
                0.35
            } else {
                self.animate = true;
                (self.now() * 0.6).fract() as f32
            };
            let seg = bar.w * 0.24;
            p.rect(
                Rect::new(bar.x + (bar.w - seg) * t, bar.y, seg, bar.h),
                CYAN,
                ROUND,
            );
        }
        if let Some(percent) = percent {
            p.text_right(
                &format!("{percent}%"),
                r.right() - 20.,
                r.y + 295.,
                font::LABEL,
                WHITE,
                true,
            );
        }
    }

    fn paint_native_capabilities_card(
        &mut self,
        p: &mut Painter,
        state: &NativeSetupViewState,
        r: Rect,
    ) {
        boxy(p, r, PANEL.with_alpha(240));
        label(p, "Hardware Capabilities", r.x + 20., r.y + 30., font::BODY, WHITE);
        label(
            p,
            "Hover or click any check for details",
            r.x + 20.,
            r.y + 52.,
            font::CAPTION_REG,
            MUTED,
        );

        let active_idx = state.active_badge_index(self.hover);
        let max_badges = state
            .capabilities
            .len()
            .min((NATIVE_SETUP_BADGE_MAX - NATIVE_SETUP_BADGE_BASE + 1) as usize)
            .min(5);

        // Reserve for the longest remediation so hovering never moves a hit target.
        let lines = state
            .capabilities
            .iter()
            .take(max_badges)
            .map(|badge| wrap_clamped(p, &badge.remediation, r.w - 68., font::CAPTION_REG, 5).len())
            .max()
            .unwrap_or(3)
            .max(3);
        let extra = (lines - 3) as f32 * font::CAPTION_REG.line;
        let detail_h = SETUP_DETAIL_H + extra;
        let chip_h = SETUP_CHECK_H - extra / 5.;
        for (idx, badge) in state.capabilities.iter().take(max_badges).enumerate() {
            let id = NATIVE_SETUP_BADGE_BASE + idx as u32;
            let chip = Rect::new(
                r.x + 20.,
                r.y + 68. + idx as f32 * (chip_h + 10.),
                r.w - 40.,
                chip_h,
            );
            let accent = level_color(badge.level);
            let selected = active_idx == Some(idx);
            let bg = if badge.level == CapabilityLevel::Required {
                ALERT
            } else if selected {
                RAISED
            } else {
                BASE.with_alpha(220)
            };
            p.rect(chip, bg, RADIUS_MD);
            p.border(
                chip,
                if selected || badge.level != CapabilityLevel::Ready {
                    accent
                } else {
                    LINE
                },
                if selected { 1.5 } else { 1.0 },
                RADIUS_MD,
                None,
            );

            let title = fit(p, &badge.label, chip.w - 146., font::LABEL);
            label(p, &title, chip.x + 14., chip.y + 28., font::LABEL, WHITE);

            draw_pill(
                p,
                Rect::new(chip.right() - 120., chip.y + 12., 108., 24.),
                &badge.status_text,
                PANEL.with_alpha(235),
                accent,
                accent,
            );

            let summary = fit(p, &badge.summary, chip.w - 28., font::CAPTION_REG);
            label(
                p,
                &summary,
                chip.x + 14.,
                chip.bottom() - 16.,
                font::CAPTION_REG,
                MUTED,
            );

            p.hit(id, Part::Button, chip);
            self.mark(p, id, chip);
        }

        // Tooltip / remediation detail box
        let detail_rect = Rect::new(r.x + 20., r.bottom() - 20. - detail_h, r.w - 40., detail_h);
        let (head, detail, accent) = if self.highlighted(NATIVE_SETUP_SHADER_MODE) {
            (
                "Optional shader setup".into(),
                "Shader pre-baking can reduce stutter. Texture packs are prepared separately.",
                CYAN,
            )
        } else if let Some(badge) = active_idx.and_then(|i| state.capabilities.get(i)) {
            (
                format!("{} · {}", badge.label, badge.status_text),
                badge.remediation.as_str(),
                level_color(badge.level),
            )
        } else {
            return;
        };
        p.rect(detail_rect, RAISED, RADIUS_MD);
        p.border(detail_rect, accent.alpha(0.75), 1., RADIUS_MD, None);
        let head = fit(p, &head, detail_rect.w - 28., font::LABEL);
        label(
            p,
            &head,
            detail_rect.x + 14.,
            detail_rect.y + 26.,
            font::LABEL,
            accent,
        );
        for (line, text) in wrap_clamped(p, detail, detail_rect.w - 28., font::CAPTION_REG, lines)
            .iter()
            .enumerate()
        {
            label(
                p,
                text,
                detail_rect.x + 14.,
                detail_rect.y + 48. + line as f32 * font::CAPTION_REG.line,
                font::CAPTION_REG,
                SUB,
            );
        }
    }

    fn paint_native_footer(
        &mut self,
        p: &mut Painter,
        state: &NativeSetupViewState,
        left: f32,
        right: f32,
        top: f32,
    ) {
        if self.can_leave_native_setup() {
            self.button(p, BACK, Rect::new(left, top, 150., BTN_LG), "‹ Back", false);
        }

        let phase = state.phase();
        if phase == SetupPhase::Checking {
            draw_pill(
                p,
                Rect::new(right - 204., top + 8., 204., BTN_MD),
                CHECKING,
                PANEL,
                LINE,
                SUB,
            );
            return;
        }
        if phase == SetupPhase::Ready {
            let play = Rect::new(right - 220., top, 220., BTN_LG);
            let settings = Rect::new(play.x - 12. - 200., top, 200., BTN_LG);
            let stop = Rect::new(settings.x - 12. - 210., top, 210., BTN_LG);
            if !state.play_pending {
                if state.running && !state.canceling {
                    self.button(
                        p,
                        NATIVE_SETUP_CANCEL,
                        stop,
                        state.stop_copy().button,
                        false,
                    );
                } else if state.running && state.canceling {
                    draw_pill(
                        p,
                        stop.inset(0., 8.),
                        state.stop_copy().progress,
                        PANEL,
                        AMBER,
                        AMBER,
                    );
                }
            }
            self.button(
                p,
                NATIVE_SETUP_SETTINGS,
                settings,
                "Customize Settings",
                false,
            );
            if state.play_pending {
                draw_pill(p, play.inset(0., 8.), "Starting Play…", PANEL, AMBER, AMBER);
            } else {
                self.button(p, NATIVE_SETUP_PLAY, play, "PLAY", false);
            }
            return;
        }

        match state.primary_action() {
            Some(SetupUiAction::BakeTextures) => {
                let label = if state.texture_packs_done > 0 {
                    "Resume Texture Bake"
                } else {
                    "Bake Texture Packs"
                };
                self.button(
                    p,
                    NATIVE_SETUP_BAKE,
                    Rect::new(right - 248., top, 248., BTN_LG),
                    label,
                    false,
                );
            }
            Some(SetupUiAction::CancelSetup) => {
                self.button(
                    p,
                    NATIVE_SETUP_CANCEL,
                    Rect::new(right - 204., top, 204., BTN_LG),
                    state.stop_copy().button,
                    false,
                );
            }
            Some(SetupUiAction::RetrySetup) => {
                self.button(
                    p,
                    NATIVE_SETUP_RETRY,
                    Rect::new(right - 216., top, 216., BTN_LG),
                    "Retry Setup",
                    false,
                );
            }
            Some(SetupUiAction::ResumeSetup) => {
                self.button(
                    p,
                    NATIVE_SETUP_RESUME,
                    Rect::new(right - 232., top, 232., BTN_LG),
                    "Resume Setup",
                    false,
                );
            }
            Some(SetupUiAction::StartSetup) => {
                self.button(
                    p,
                    NATIVE_SETUP_START,
                    Rect::new(right - 216., top, 216., BTN_LG),
                    "Prepare to Play",
                    false,
                );
            }
            Some(SetupUiAction::MoveInstall(_)) => {
                self.button(
                    p,
                    NATIVE_SETUP_MOVE_INSTALL,
                    Rect::new(right - 280., top, 280., BTN_LG),
                    "Use Suggested Folder",
                    false,
                );
            }
            _ if !state.running && state.install_is_inside_source() => {
                self.button(
                    p,
                    NATIVE_SETUP_CHOOSE_INSTALL,
                    Rect::new(right - 280., top, 280., BTN_LG),
                    "Change Install Folder",
                    false,
                );
            }
            None if state.running && state.canceling => {
                draw_pill(
                    p,
                    Rect::new(right - 204., top + 8., 204., BTN_MD),
                    state.stop_copy().progress,
                    PANEL,
                    AMBER,
                    AMBER,
                );
            }
            _ if !state.running && !state.source_status.is_ready() => {
                self.button(
                    p,
                    NATIVE_SETUP_CHOOSE_SOURCE,
                    Rect::new(right - 260., top, 260., BTN_LG),
                    "Choose Source Folder",
                    false,
                );
            }
            _ => {
                draw_pill(
                    p,
                    Rect::new(right - 280., top + 8., 280., BTN_MD),
                    "Resolve Required Checks",
                    ALERT,
                    PINK,
                    PINK,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready_idle_state() -> NativeSetupViewState {
        let mut s = NativeSetupViewState::new(Some(PathBuf::from(r"D:\NativeInstall")));
        s.source_dir = Some(PathBuf::from(r"D:\SourceTitle"));
        s.source_status = SourceFolderStatus::Ready;
        s.available_bytes = 120 * 1024 * 1024 * 1024;
        s
    }

    #[test]
    fn idle_fresh_setup_starts_cleanly_and_toggles_shader_mode() {
        let mut s = ready_idle_state();
        assert!(!s.has_partial_resume());
        assert!(!s.has_blocking_capability());
        assert!(s.can_start_or_resume());
        assert_eq!(s.primary_action(), Some(SetupUiAction::StartSetup));
        assert_eq!(s.texture_fraction(), 0.0);

        let next = s.shader_mode.toggle();
        assert_eq!(next, ShaderSetupMode::LocalBaker);
        s.apply_local_action(&SetupUiAction::ToggleShaderMode(next));
        assert_eq!(s.shader_mode, ShaderSetupMode::LocalBaker);
    }

    #[test]
    fn partial_resume_23_of_57_exposes_resume_action_and_progress() {
        let mut s = ready_idle_state();
        s.set_stage_status(
            SetupStageKind::ConvertExecutable,
            SetupStageStatus::Done {
                summary: "Converted executable".into(),
            },
        );
        s.set_stage_status(
            SetupStageKind::BakeTexturePacks,
            SetupStageStatus::Resumable {
                done: 23,
                total: 57,
            },
        );
        assert!(s.has_partial_resume());
        assert_eq!(s.texture_packs_done, 23);
        assert_eq!(s.texture_packs_total, 57);
        assert_eq!(s.primary_action(), Some(SetupUiAction::ResumeSetup));
        assert!(
            s.stage(SetupStageKind::BakeTexturePacks)
                .status
                .badge_text()
                .contains("23/57")
        );
        assert_eq!(s.texture_fraction(), 23.0 / 57.0);
    }

    #[test]
    fn active_baking_exposes_cancel_and_updates_canceling_state() {
        let mut s = ready_idle_state();
        s.running = true;
        s.elapsed_secs = 142;
        s.current_item = "Baking pack_031.txp".into();
        s.set_stage_status(
            SetupStageKind::ConvertExecutable,
            SetupStageStatus::Done {
                summary: "Converted executable".into(),
            },
        );
        s.set_stage_status(
            SetupStageKind::BakeTexturePacks,
            SetupStageStatus::Running {
                done: 31,
                total: 57,
                detail: "pack_031.txp".into(),
            },
        );
        assert_eq!(s.primary_action(), Some(SetupUiAction::CancelSetup));
        assert_eq!(s.elapsed_text(), "Elapsed 02:22");
        s.apply_local_action(&SetupUiAction::CancelSetup);
        assert!(s.canceling);
        assert_eq!(s.primary_action(), None);
        assert_eq!(s.elapsed_text(), "Pausing…");
    }

    #[test]
    fn error_and_retry_clears_failure_and_preserves_partial_packs() {
        let mut s = ready_idle_state();
        s.texture_packs_done = 19;
        s.last_error = Some("I/O error writing pack_020".into());
        s.set_stage_status(
            SetupStageKind::BakeTexturePacks,
            SetupStageStatus::Failed {
                error: "I/O error writing pack_020".into(),
            },
        );
        assert!(s.has_error());
        assert_eq!(s.primary_action(), Some(SetupUiAction::RetrySetup));

        s.apply_local_action(&SetupUiAction::RetrySetup);
        assert!(!s.has_error());
        assert!(s.has_partial_resume());
        assert_eq!(s.primary_action(), Some(SetupUiAction::ResumeSetup));
    }

    #[test]
    fn blocked_capabilities_distinguish_advisory_from_required() {
        let mut low_disk = ready_idle_state();
        low_disk.available_bytes = 15 << 30;
        assert!(!low_disk.has_blocking_capability());
        assert_eq!(low_disk.primary_action(), None);
        assert!(
            low_disk
                .free_space_text()
                .contains("65 GB needed for texture packs")
        );
        assert!(low_disk.blocked_summary().unwrap().contains("Free up"));

        // Missing ReBAR is Advisory -> does NOT block setup
        let mut no_rebar = ready_idle_state();
        no_rebar.capabilities[1] = CapabilityBadge::advisory(
            "rebar",
            "ReBAR / GPU Upload",
            "Resizable BAR disabled",
            "Enable Above 4G Decoding and Resizable BAR in BIOS for faster streaming.",
        );
        assert!(!no_rebar.has_blocking_capability());
        assert_eq!(no_rebar.primary_action(), Some(SetupUiAction::StartSetup));
        assert_eq!(no_rebar.active_badge_index(None), Some(1));

        // Missing SM 6.6 when Required -> hard blocks setup
        let mut no_sm66 = ready_idle_state();
        no_sm66.capabilities[2] = CapabilityBadge::required(
            "sm66",
            "SM 6.6 Bindless",
            "GPU driver lacks SM 6.6 dynamic resources",
            "Update your GPU driver or use a DirectX 12 Ultimate GPU with Shader Model 6.6.",
        );
        assert!(no_sm66.has_blocking_capability());
        assert_eq!(no_sm66.primary_action(), None);
        assert_eq!(no_sm66.active_badge_index(None), Some(2));
    }

    #[test]
    fn ready_to_play_returns_play_and_full_progress() {
        let mut s = ready_idle_state();
        for kind in SetupStageKind::ALL {
            s.set_stage_status(
                kind,
                SetupStageStatus::Done {
                    summary: "Verified".into(),
                },
            );
        }
        s.ready_to_play = true;
        s.textures_finished = true;
        assert_eq!(s.texture_fraction(), 1.0);
        assert_eq!(s.primary_action(), Some(SetupUiAction::Play));
    }

    #[test]
    fn missing_or_moved_source_and_skipped_stage_behave_cleanly() {
        let mut s = ready_idle_state();
        s.source_status = SourceFolderStatus::MissingRequiredFiles(vec![
            "data_00.bin".into(),
            "title.exe".into(),
        ]);
        assert!(!s.can_start_or_resume());
        assert_eq!(s.primary_action(), None);
        assert!(s.source_status.detail().contains("data_00.bin"));

        s.source_status = SourceFolderStatus::Moved {
            previous: PathBuf::from(r"E:\OldSource"),
        };
        assert_eq!(s.source_status.pill_label(), "Folder Moved");
        assert!(s.blocked_summary().unwrap().contains("OldSource"));

        s.source_status = SourceFolderStatus::Ready;
        s.stage_mut(SetupStageKind::LocalShaderSetup).status = SetupStageStatus::Skipped {
            reason: "Runtime compiler compiles on demand".into(),
        };
        assert!(s.stage(SetupStageKind::LocalShaderSetup).status.is_done());
        assert_eq!(
            s.stage(SetupStageKind::LocalShaderSetup).status.badge_text(),
            "Skipped"
        );
    }

    #[test]
    fn texture_progress_names_the_work_and_never_shows_zero_percent_while_running() {
        let mut state = ready_idle_state();
        state.running = true;
        let row = state.stage(SetupStageKind::BakeTexturePacks).clone();
        assert_eq!(state.stage_title(&row), "Texture packs");
        assert_eq!(
            state.stage_subtitle(&row),
            "Pending — waiting for Shader setup"
        );
        assert_eq!(
            state.texture_progress_text(),
            "Texture packs: Pending — waiting for Shader setup"
        );
        assert_eq!(state.texture_percent(), None);

        state.baking_textures = true;
        assert_eq!(state.texture_status_pill(), "Checking Textures");
        for (stage, existing, done, text, pill) in [
            (
                SetupStageKind::BakeTexturePacks,
                true,
                0,
                "Verifying existing texture packs: 0 / 57",
                "Verifying Textures",
            ),
            (
                SetupStageKind::BakeTexturePacks,
                true,
                22,
                "Verifying existing texture packs: 22 / 57",
                "Verifying Textures · 39%",
            ),
            (
                SetupStageKind::BakeTexturePacks,
                false,
                23,
                "Baking texture packs: 23 / 57",
                "Baking Textures · 40%",
            ),
            (
                SetupStageKind::VerifyPacks,
                false,
                40,
                "Verifying texture packs: 40 / 57",
                "Verifying Textures · 70%",
            ),
        ] {
            state.verifying_existing = existing;
            state.set_stage_status(
                stage,
                SetupStageStatus::Running {
                    done,
                    total: 57,
                    detail: String::new(),
                },
            );
            assert_eq!(state.texture_progress_text(), text);
            assert_eq!(state.texture_status_pill(), pill);
        }
    }

    #[test]
    fn required_texture_progress_keeps_play_disabled_until_verified() {
        let mut state = NativeSetupViewState::default();
        state.source_status = SourceFolderStatus::Ready;
        state.needed_bytes = 0;
        state.core_ready = true;
        state.texture_packs_total = 55;
        for (done, remaining) in [(0, 55), (23, 32), (37, 18)] {
            state.texture_packs_done = done;
            assert_eq!(state.primary_action(), Some(SetupUiAction::BakeTextures));
            assert_eq!(
                state.texture_progress_text(),
                format!("{done} / 55 texture packs ready — {remaining} remaining")
            );
        }
        state.texture_packs_done = 55;
        assert_eq!(state.primary_action(), Some(SetupUiAction::BakeTextures));
        assert!(state.texture_fraction() < 1.0);
        state.textures_finished = true;
        state.ready_to_play = true;
        assert_eq!(state.primary_action(), Some(SetupUiAction::Play));
        assert_eq!(state.texture_progress_text(), "55 / 55 texture packs ready");
    }
}
