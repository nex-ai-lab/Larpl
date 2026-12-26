use anyhow::Result;
use larp_launcher::{
    launch::PrewarmProgress,
    preflight::{self, CrashAction, CrashDiagnosis},
};
use std::{fs, path::Path, time::Instant};

pub(crate) trait GameProcess: Send {
    fn try_wait(&mut self) -> Result<Option<i32>>;
    fn kill(&mut self) -> Result<()>;
}

impl GameProcess for std::process::Child {
    fn try_wait(&mut self) -> Result<Option<i32>> {
        Ok(std::process::Child::try_wait(self)?.map(|s| s.code().unwrap_or(1)))
    }
    fn kill(&mut self) -> Result<()> {
        Ok(std::process::Child::kill(self)?)
    }
}

pub(crate) struct Launch {
    pub process: Box<dyn GameProcess>,
    pub started: i64,
    pub progress: Option<PrewarmProgress>,
    pub next_read: Instant,
    pub hidden: bool,
    pub canceled: bool,
}

impl Launch {
    pub fn new(process: Box<dyn GameProcess>, started: i64) -> Self {
        Self {
            process,
            started,
            progress: None,
            next_read: Instant::now(),
            hidden: false,
            canceled: false,
        }
    }
    pub fn fraction(&self) -> Option<f32> {
        self.progress
            .as_ref()
            .and_then(|p| progress_fraction(p.done, p.total))
    }
    pub fn phase(&self) -> String {
        match self.progress.as_ref().map(|p| p.phase.as_str()) {
            None | Some("") => "Starting the game".into(),
            Some("window_ready") => "Game window open".into(),
            Some(other) => {
                let words = other.replace(['_', '-'], " ");
                let mut chars = words.chars();
                chars
                    .next()
                    .map(|c| c.to_uppercase().chain(chars).collect())
                    .unwrap_or_default()
            }
        }
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum Outcome {
    Success,
    Canceled,
    Crash(CrashDiagnosis),
    Failed(String),
}

pub(crate) fn outcome(
    root: &Path,
    code: i32,
    started: i64,
    canceled: bool,
    gpu_vendor: &str,
) -> Outcome {
    if code == 0 {
        return Outcome::Success;
    }
    if canceled {
        return Outcome::Canceled;
    }
    let session = fs::read(root.join("logs/session.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    let game_exited = session.as_ref().is_some_and(|s| {
        s["start"].as_i64().is_some_and(|t| t >= started - 2)
            && s["exit_code"].as_i64() == Some(code as i64)
            && !s["spawn_failed"].as_bool().unwrap_or(false)
    });
    if game_exited {
        return Outcome::Crash(preflight::decode_crash(code, root, gpu_vendor));
    }
    let reason = fs::read_to_string(root.join("logs/play.log.err"))
        .ok()
        .and_then(|log| {
            log.lines()
                .rev()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| format!("The launcher exited with code {code}"));
    Outcome::Failed(reason)
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Fix {
    CleanLaunch,
    Heap,
    Skip(Vec<String>),
    V3,
    ClearCache,
    Restore,
    Report,
    Dismiss,
}

impl Fix {
    pub fn label(&self) -> &'static str {
        match self {
            Fix::CleanLaunch => "Relaunch Without Mods",
            Fix::Heap => "Fix NVIDIA Shader Heap",
            Fix::Skip(_) => "Skip Faulting Shader(s)",
            Fix::V3 => "Switch to x86-64-v3",
            Fix::ClearCache => "Clear Shader Cache",
            Fix::Restore => "Restore Last Working Settings",
            Fix::Report => "Create Bug Report Zip",
            Fix::Dismiss => "Dismiss",
        }
    }
    pub fn recommended(&self, diag: &CrashDiagnosis) -> bool {
        diag.actions.iter().any(|a| {
            matches!(
                (a, self),
                (CrashAction::CleanLaunchMods, Fix::CleanLaunch)
                    | (CrashAction::FixNvidiaHeap, Fix::Heap)
                    | (CrashAction::SkipFaultingShaders(_), Fix::Skip(_))
                    | (CrashAction::SwitchToV3Cpu, Fix::V3)
                    | (CrashAction::ClearShaderCache, Fix::ClearCache)
                    | (CrashAction::RestoreLastSettings, Fix::Restore)
                    | (CrashAction::CreateBugReport, Fix::Report)
            )
        })
    }
}

pub(crate) fn progress_fraction(done: u32, total: u32) -> Option<f32> {
    (total > 0).then(|| (done as f32 / total as f32).clamp(0., 1.))
}

pub(crate) fn format_elapsed(secs: u64) -> String {
    let mins = secs / 60;
    let rem = secs % 60;
    format!("{mins:02}:{rem:02}")
}

pub(crate) fn format_gib(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let gib = bytes as f64 / GIB;
    if (gib - gib.round()).abs() < 0.05 {
        format!("{gib:.0} GB")
    } else {
        format!("{gib:.1} GB")
    }
}

pub(crate) fn fixes(diag: &CrashDiagnosis, nv_heap_supported: bool) -> Vec<Fix> {
    let mut out = vec![];
    if diag.mods_active {
        out.push(Fix::CleanLaunch);
    }
    if nv_heap_supported && diag.actions.contains(&CrashAction::FixNvidiaHeap) {
        out.push(Fix::Heap);
    }
    if !diag.faulting_pipelines.is_empty() {
        out.push(Fix::Skip(diag.faulting_pipelines.clone()));
    }
    if diag.actions.contains(&CrashAction::SwitchToV3Cpu) {
        out.push(Fix::V3);
    }
    out.extend([
        Fix::ClearCache,
        Fix::Restore,
        Fix::Report,
        Fix::Dismiss,
    ]);
    out
}
