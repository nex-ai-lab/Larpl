use super::{
    native_setup_view::{CapabilityLevel, SetupStageKind, ShaderSetupMode, SourceFolderStatus},
    *,
};
use larp_launcher::{native_preflight as probe, native_setup as setup};
use std::{
    sync::{atomic::AtomicBool, mpsc},
    thread::{Builder, JoinHandle},
};

const THIS_PC: &str = "auto";
const CAPABILITY_CHECKS: [(&str, &[&str]); 5] = [
    (
        "Graphics card",
        &["native.d3d12", "native.bindless", "native.driver"],
    ),
    ("GPU memory access", &["native.rebar"]),
    ("CPU support", &["native.cpu"]),
    (
        "Fast asset loading",
        &["native.dstorage", "native.dstoragecore", "native.bypassio"],
    ),
    (
        "Disk space",
        &[
            "native.disk.install",
            "native.disk.source",
            "native.fs.install",
            "native.fs.source",
        ],
    ),
];

pub(super) fn checking_badges() -> Vec<CapabilityBadge> {
    CAPABILITY_CHECKS
        .iter()
        .map(|(label, ids)| CapabilityBadge::checking(ids[0], *label))
        .collect()
}

type NativeProbe = Arc<dyn probe::CapabilityProbe + Send + Sync>;
type SetupRunner = Arc<dyn setup::ToolRunner + Send + Sync>;

pub(super) struct NativeSetupBackend {
    probe: NativeProbe,
    runner: SetupRunner,
    scan: Option<JoinHandle<Snapshot>>,
    setup_completed: bool,
    run: Option<SetupWorker>,
    play_after_shader_bake: bool,
}

impl Default for NativeSetupBackend {
    fn default() -> Self {
        Self {
            probe: Arc::new(probe::SystemCapabilityProbe),
            runner: Arc::new(setup::ProcessRunner),
            scan: None,
            setup_completed: false,
            run: None,
            play_after_shader_bake: false,
        }
    }
}

struct SetupWorker {
    textures: bool,
    result: JoinHandle<(Result<setup::SetupReport>, Snapshot)>,
    progress: mpsc::Receiver<setup::SetupProgress>,
    cancel: Arc<AtomicBool>,
    start: Instant,
}

struct Snapshot {
    status: setup::SetupStatus,
    source: Option<PathBuf>,
    source_status: SourceFolderStatus,
    source_title: Option<setup::SourceTitle>,
    pack_count: usize,
    textures_finished: bool,
    setup_completed: bool,
    mode: Option<setup::ShaderMode>,
    has_shader_pack: bool,
    release: Option<discover::Release>,
    preflight: Result<probe::NativePreflightReport>,
    needed_bytes: u64,
}

impl Snapshot {
    fn read(
        root: &Path,
        preferred_source: Option<PathBuf>,
        detected_source: Option<PathBuf>,
        probe: &dyn probe::CapabilityProbe,
    ) -> Self {
        let _ = setup::retire_legacy_shaders(root);
        let recorded = setup::recorded_source(root);
        let source = preferred_source
            .or_else(|| recorded.clone())
            .or(detected_source);
        let inspected = source.as_deref().map(setup::inspect_source);
        let source_status = match &inspected {
            Some(Ok(_)) => SourceFolderStatus::Ready,
            Some(Err(error)) => {
                let missing = error.downcast_ref::<setup::SourceIncomplete>();
                if let Some(path) = &source
                    && Some(path) == recorded.as_ref()
                    && !path.is_dir()
                {
                    SourceFolderStatus::Moved {
                        previous: path.clone(),
                    }
                } else {
                    SourceFolderStatus::MissingRequiredFiles(missing.map_or_else(
                        || vec![format!("{error:#}")],
                        |missing| missing.missing.iter().map(ToString::to_string).collect(),
                    ))
                }
            }
            None => SourceFolderStatus::Unselected,
        };
        let source_title = inspected.and_then(Result::ok);
        let source_status = match &source_title {
            Some(title) if setup::install_is_inside_source(root, &title.dir) => {
                SourceFolderStatus::InstallInsideSource {
                    suggested: setup::suggested_install(root, &title.dir),
                }
            }
            _ => source_status,
        };
        let source = source_title
            .as_ref()
            .map(|title| title.dir.clone())
            .or(source);
        let mut status = setup::setup_status(root);
        if matches!(status, setup::SetupStatus::Ready)
            && source_title.as_ref().map(|title| &title.dir) != recorded.as_ref()
        {
            status = setup::SetupStatus::NeedsRepair {
                reason: "Run setup for the selected source folder".into(),
            };
        }
        let ready = status == setup::SetupStatus::Ready;
        let release = if discover::launch_target(root) == discover::LaunchTarget::Hosted {
            if ready {
                status = setup::SetupStatus::NeedsRepair {
                    reason: "Continue Native Setup to finish switching from the hosted build"
                        .into(),
                };
            }
            None
        } else if ready || matches!(status, setup::SetupStatus::NeedsRepair { .. }) {
            match discover::verify(root) {
                Ok(release) => Some(release),
                Err(error) => {
                    if ready {
                        status = setup::SetupStatus::NeedsRepair {
                            reason: format!("{error:#}"),
                        };
                    }
                    None
                }
            }
        } else {
            None
        };
        let journal = setup::SetupJournal::load(root).ok().flatten();
        let textures = source_title
            .as_ref()
            .filter(|title| Some(&title.dir) == recorded.as_ref())
            .map(|title| setup::texture_progress(root, title, journal.as_ref()))
            .unwrap_or_default();
        let policy = texture_policy(textures.complete, textures.bytes);
        let needed_bytes = if policy.txp_bake_pending {
            policy
                .txp_budget_bytes
                .saturating_sub(policy.txp_baked_bytes)
        } else {
            0
        };
        let report = probe::run_native_preflight(
            probe,
            &probe::NativeProbeRequest {
                source_dir: source.as_deref().unwrap_or(root),
                install_dir: root,
                adapter_luid: None,
            },
            &policy,
        );
        Self {
            status,
            source,
            source_status,
            source_title,
            pack_count: textures.count,
            textures_finished: textures.complete,
            setup_completed: ready
                || journal
                    .as_ref()
                    .is_some_and(|journal| journal.completed_unix.is_some()),
            mode: journal.map(|journal| journal.requested_shader_mode),
            has_shader_pack: setup::recorded_state(root)
                .is_ok_and(|ready| matches!(ready.shaders, setup::ReadyShaders::LocalPack(_))),
            release,
            preflight: report,
            needed_bytes,
        }
    }
}

fn texture_policy(complete: bool, verified_bytes: u64) -> probe::NativePreflightPolicy {
    probe::NativePreflightPolicy {
        txp_bake_pending: !complete,
        txp_baked_bytes: verified_bytes,
        ..Default::default()
    }
}

fn shader_bake(saved: Option<setup::ShaderMode>) -> setup::ShaderMode {
    match saved {
        Some(setup::ShaderMode::LocalBaker {
            profile,
            tune_table,
            catalog,
        }) => setup::ShaderMode::LocalBaker {
            profile: if Path::new(&profile).is_absolute() {
                profile
            } else {
                THIS_PC.into()
            },
            tune_table,
            catalog,
        },
        _ => setup::ShaderMode::LocalBaker {
            profile: THIS_PC.into(),
            tune_table: None,
            catalog: None,
        },
    }
}

fn done(summary: &str) -> SetupStageStatus {
    SetupStageStatus::Done {
        summary: summary.into(),
    }
}

fn shader_done(mode: ShaderSetupMode) -> SetupStageStatus {
    match mode {
        ShaderSetupMode::RuntimeCompiler => SetupStageStatus::Skipped {
            reason: "Pre-baking is optional. Shaders can load during play.".into(),
        },
        ShaderSetupMode::LocalBaker => done("Local shaders verified"),
    }
}

fn count(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn badge(
    report: &probe::NativePreflightReport,
    ids: &[&str],
    label: &'static str,
) -> CapabilityBadge {
    use probe::CheckSeverity::*;

    let checks: Vec<_> = report
        .checks
        .iter()
        .filter(|check| ids.contains(&check.id))
        .collect();
    let primary = checks.iter().max_by_key(|check| match check.severity {
        Pass => 0,
        Advisory => 1,
        Warn => 2,
        Block => 3,
    });
    let level = match primary.map(|check| check.severity) {
        Some(Block) => CapabilityLevel::Required,
        Some(Pass) => CapabilityLevel::Ready,
        _ => CapabilityLevel::Advisory,
    };
    let (technology, purpose) = match ids[0] {
        "native.d3d12" => (
            "Direct3D 12 · SM 6.6 Bindless",
            "Checks graphics features and drivers",
        ),
        "native.rebar" => (
            "Resizable BAR · GPU Upload Heaps",
            "Checks direct transfers to video memory",
        ),
        "native.cpu" => ("AVX2", "Checks processor compatibility"),
        "native.dstorage" => (
            "DirectStorage 1.4",
            "Checks support for faster texture loading",
        ),
        _ => ("Storage", "Checks free space and drive compatibility"),
    };
    let summary = if ids[0] == "native.disk.install" {
        report.capabilities.install.free_bytes.map_or_else(
            || "Free space unknown".into(),
            |n| format!("{} free", launching::format_gib(n)),
        )
    } else {
        purpose.to_owned()
    };
    let detail = primary
        .map(|check| check.action.unwrap_or(&check.detail))
        .unwrap_or("Capability could not be measured");
    let remediation = format!("{technology} · {detail}");
    CapabilityBadge::new(ids[0], label, level, summary, remediation)
}

fn failed_hardware_check(reason: impl Into<String>) -> CapabilityBadge {
    CapabilityBadge::required(
        "native.probe",
        "Hardware Check",
        reason,
        "Retry the hardware check by selecting the source folder again.",
    )
}

impl AppState {
    pub(super) fn recorded_setup_is_ready(&self) -> bool {
        self.live()
            && !self.has_hosted_release()
            && !self.native_setup.has_blocking_capability()
            && setup::recorded_source(&self.root)
                .is_some_and(|source| setup::require_texture_bake(&self.root, &source).is_ok())
    }

    pub(super) fn native_setup_needs_attention(&self) -> bool {
        let state = &self.native_setup;
        self.native_backend.is_some()
            && !self.has_hosted_release()
            && !state.scanning
            && !state.running
            && !state.ready_to_play
    }

    pub(super) fn show_native_setup(&mut self, choose_source: bool) -> Result<()> {
        ensure!(self.native_backend.is_some(), "Native Setup is unavailable");
        ensure!(
            self.task.is_none() && self.launch.is_none(),
            "Wait for the current operation"
        );
        self.commit_edits(false)?;
        self.flush()?;
        self.native_setup.choosing_source = choose_source;
        self.goto(Page::NativeSetup);
        if self.native_polling() {
            return Ok(());
        }
        self.start_native_scan()
    }

    pub(super) fn can_leave_native_setup(&self) -> bool {
        self.live() && (!self.native_setup.running || self.native_setup.ready_to_play)
    }

    pub(super) fn leave_native_setup(&mut self) -> Result<()> {
        if !self.can_leave_native_setup() {
            return Ok(());
        }
        self.goto(Page::Home);
        let recorded = setup::recorded_source(&self.root);
        let considering_another_source =
            !self.native_setup.ready_to_play && self.native_setup.source_dir != recorded;
        if considering_another_source && self.recorded_setup_is_ready() {
            self.native_setup.ready_to_play = true;
            self.native_setup.source_dir = recorded;
            self.start_native_scan()?;
        }
        Ok(())
    }

    pub(super) fn start_native_scan(&mut self) -> Result<()> {
        let Some(backend) = self.native_backend.as_mut() else {
            return Ok(());
        };
        if backend.run.is_some() {
            return Ok(());
        }
        let root = self.root.clone();
        let preferred = self.native_setup.source_dir.clone();
        let detected = self
            .game
            .as_ref()
            .and_then(|exe| exe.parent())
            .map(Path::to_path_buf);
        let probe = backend.probe.clone();
        backend.scan = Some(
            Builder::new()
                .spawn(move || Snapshot::read(&root, preferred, detected, probe.as_ref()))?,
        );
        self.native_setup.begin_check(checking_badges());
        Ok(())
    }

    pub fn choose_native_source(&mut self, source: PathBuf) -> Result<()> {
        self.native_setup.source_dir = Some(source);
        self.native_setup.source_status = SourceFolderStatus::Unselected;
        self.native_setup.ready_to_play = false;
        self.native_setup.choosing_source = false;
        self.start_native_scan()
    }

    pub fn open_native_install(&self, dir: &Path) -> Result<Action> {
        let dir = core::resolved_root(dir)?;
        if dir == self.root {
            return Ok(Action::None);
        }
        let exe = core::inside(&dir, Path::new(setup::LAUNCHER_EXE))?;
        ensure!(
            exe.is_file() && discover::launch_target(&dir) == discover::LaunchTarget::NativeDirect,
            "Choose a folder containing an extracted Native launcher package"
        );
        Ok(Action::Restart(exe))
    }

    pub fn choose_native_install(&mut self, dir: &Path) -> Result<Action> {
        if self.native_setup.install_is_inside_source()
            && let Some(source) = &self.native_setup.source_dir
        {
            ensure!(
                !setup::install_is_inside_source(dir, source),
                "Choose an install folder outside the source game folder"
            );
            if !dir.join(setup::LAUNCHER_EXE).exists() {
                self.move_native_install(dir.to_owned())?;
                return Ok(Action::None);
            }
        }
        self.open_native_install(dir)
    }

    fn move_native_install(&mut self, target: PathBuf) -> Result<()> {
        ensure!(
            !self.busy() && self.launch.is_none() && !self.game_running,
            "Wait for the current operation"
        );
        let source = self
            .native_setup
            .source_dir
            .clone()
            .context("Select the source game folder")?;
        self.commit_edits(false)?;
        self.flush()?;
        let root = self.root.clone();
        self.start("Copying the launcher to the new install folder", move |copied| {
            setup::copy_install(&root, &source, &target, &mut |files| {
                copied.store(files, Ordering::Relaxed)
            })
            .map(Job::InstallMoved)
        })
    }

    pub(super) fn native_setup_intent(&mut self, action: SetupUiAction) -> Result<()> {
        match action {
            SetupUiAction::StartSetup | SetupUiAction::ResumeSetup | SetupUiAction::RetrySetup => {
                self.start_native_worker(false)?;
            }
            SetupUiAction::BakeTextures => self.start_native_worker(true)?,
            SetupUiAction::CancelSetup => self.cancel_native_worker(),
            SetupUiAction::MoveInstall(target) => self.move_native_install(target)?,
            _ => {}
        }
        Ok(())
    }

    fn start_native_worker(&mut self, textures: bool) -> Result<()> {
        ensure!(
            !self.busy() && self.launch.is_none() && !self.game_running,
            "Wait for the current operation"
        );
        if textures {
            ensure!(
                self.native_setup.can_bake_textures(),
                "Texture baking is unavailable"
            );
        }
        let source = self
            .native_setup
            .source_dir
            .clone()
            .context("Select the source game folder")?;
        let backend = self
            .native_backend
            .as_mut()
            .context("Native setup is unavailable")?;
        ensure!(backend.scan.is_none(), "Wait for the installation check");
        let root = self.root.clone();
        let probe = backend.probe.clone();
        let runner = backend.runner.clone();
        let mode = self.native_setup.shader_mode;
        let saved_mode = self.native_shader_mode.clone();
        let needs_textures = !self.native_setup.textures_finished;
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let (sender, progress) = mpsc::channel();
        let result = Builder::new().spawn(move || {
            let mut request = setup::SetupRequest::new(&root, &source);
            if !textures && mode == ShaderSetupMode::LocalBaker {
                request.shader_mode = shader_bake(saved_mode);
            }
            let outcome = (|| {
                let mut report_progress = |event| {
                    let _ = sender.send(event);
                };
                if needs_textures {
                    let title = setup::inspect_source(&source)?;
                    let journal = setup::SetupJournal::load(&root).ok().flatten();
                    let textures = setup::texture_progress(&root, &title, journal.as_ref());
                    let report = probe::run_native_preflight(
                        probe.as_ref(),
                        &probe::NativeProbeRequest {
                            source_dir: &title.dir,
                            install_dir: &root,
                            adapter_luid: None,
                        },
                        &texture_policy(textures.complete, textures.bytes),
                    )?;
                    if let Some(check) = report.checks.iter().find(|check| {
                        check.id == "native.disk.install"
                            && check.severity == probe::CheckSeverity::Block
                    }) {
                        bail!("{}", check.detail);
                    }
                }
                if textures {
                    return setup::bake_texture_packs(
                        &request,
                        runner.as_ref(),
                        &worker_cancel,
                        &mut report_progress,
                    );
                }
                let hosted = discover::launch_target(&root) == discover::LaunchTarget::Hosted;
                let migration = if hosted {
                    migrate::migrate_hosted_to_native(&root, false)?
                } else {
                    None
                };
                let report = setup::prepare_core(
                    &request,
                    runner.as_ref(),
                    &worker_cancel,
                    &mut report_progress,
                )?;
                if migration.is_some() {
                    migrate::migrate_hosted_to_native(&root, true)?;
                }
                Ok(report)
            })();
            (
                outcome,
                Snapshot::read(&root, Some(source), None, probe.as_ref()),
            )
        })?;
        backend.run = Some(SetupWorker {
            textures,
            result,
            progress,
            cancel,
            start: Instant::now(),
        });
        self.native_setup.running = true;
        self.native_setup.baking_textures = textures;
        self.native_setup.verifying_existing = false;
        self.native_setup.canceling = false;
        self.native_setup.last_error = None;
        self.native_setup.current_item = if textures {
            "Preparing required texture packs…"
        } else if self.native_setup.ready_to_play {
            "Preparing optional shaders… Select Play to stop and launch."
        } else {
            "Starting native setup…"
        }
        .into();
        self.focus = native_setup_view::NATIVE_SETUP_CANCEL;
        Ok(())
    }

    pub(super) fn native_busy(&self) -> bool {
        self.native_backend
            .as_ref()
            .is_some_and(|backend| backend.run.is_some())
    }

    pub(super) fn native_polling(&self) -> bool {
        self.native_backend
            .as_ref()
            .is_some_and(|backend| backend.scan.is_some())
    }

    pub(super) fn cancel_native_worker(&self) {
        if let Some(worker) = self
            .native_backend
            .as_ref()
            .and_then(|backend| backend.run.as_ref())
        {
            worker.cancel.store(true, Ordering::Relaxed);
        }
    }

    pub(super) fn defer_play_for_shader_bake(&mut self) -> bool {
        let Some(backend) = &mut self.native_backend else {
            return false;
        };
        let Some(worker) = backend
            .run
            .as_ref()
            .filter(|worker| !worker.textures && self.native_setup.ready_to_play)
        else {
            return false;
        };
        backend.play_after_shader_bake = true;
        worker.cancel.store(true, Ordering::Relaxed);
        self.native_setup.canceling = true;
        self.native_setup.play_pending = true;
        let message = "Stopping shader setup before Play…";
        self.native_setup.current_item = message.into();
        if self.page != Page::NativeSetup {
            self.toast(message.into(), None);
        }
        true
    }

    pub(super) fn poll_native_setup(&mut self) -> bool {
        let Some(backend) = self.native_backend.as_mut() else {
            return false;
        };
        if backend.scan.as_ref().is_some_and(JoinHandle::is_finished) {
            match backend.scan.take().unwrap().join() {
                Ok(snapshot) => {
                    self.apply_native_snapshot(snapshot, true);
                    if self.native_setup.ready_to_play {
                        self.start_health();
                    }
                }
                Err(_) => {
                    let state = &mut self.native_setup;
                    state.scanning = false;
                    state.ready_to_play = false;
                    state.current_item.clear();
                    state.last_error = Some("Installation check stopped".into());
                    state.capabilities = vec![failed_hardware_check("Installation check stopped")];
                }
            }
            return false;
        }
        let Some(worker) = backend.run.as_ref() else {
            return false;
        };
        self.native_setup.elapsed_secs = worker.start.elapsed().as_secs();
        for progress in worker.progress.try_iter() {
            self.native_setup.apply_progress(progress);
        }
        if worker.result.is_finished() {
            let worker = backend.run.take().unwrap();
            let first_setup = !backend.setup_completed && !worker.textures;
            let play = std::mem::take(&mut backend.play_after_shader_bake);
            for progress in worker.progress.try_iter() {
                self.native_setup.apply_progress(progress);
            }
            self.native_setup.running = false;
            self.native_setup.baking_textures = false;
            self.native_setup.verifying_existing = false;
            self.native_setup.canceling = false;
            self.native_setup.play_pending = false;
            match worker.result.join() {
                Ok((result, snapshot)) => {
                    self.apply_native_snapshot(snapshot, false);
                    match result {
                        Ok(_) => {
                            if first_setup
                                && self.native_setup.core_ready
                                && let Err(e) = self.apply_native_recommendation()
                            {
                                self.toast(
                                    format!("Could not apply recommended preset · {e:#}"),
                                    None,
                                );
                            }
                            self.start_health();
                        }
                        Err(error) if error.is::<setup::SetupCancelled>() => {
                            self.native_setup.current_item = if worker.textures {
                                "Texture baking paused. Finished packs were kept."
                            } else if self.native_setup.ready_to_play {
                                "Setup canceled. Shaders compile while you play."
                            } else {
                                "Setup canceled. Continue when ready."
                            }
                            .into();
                        }
                        Err(error) => self.native_setup.last_error = Some(format!("{error:#}")),
                    }
                }
                Err(_) => {
                    self.native_setup.ready_to_play = false;
                    self.native_setup.last_error = Some("Setup stopped".into());
                }
            }
            if self.page == Page::NativeSetup {
                self.focus = self.native_setup_initial_focus();
            }
            return play && self.native_setup.ready_to_play;
        }
        false
    }

    fn apply_native_snapshot(&mut self, snapshot: Snapshot, use_saved_mode: bool) {
        use SetupStageKind::*;

        if let Some(backend) = self.native_backend.as_mut() {
            backend.setup_completed |= snapshot.setup_completed;
        }
        let state = &mut self.native_setup;
        state.scanning = false;
        state.source_dir = snapshot.source;
        state.source_status = snapshot.source_status;
        state.needed_bytes = snapshot.needed_bytes;
        state.current_item.clear();
        state.last_error = None;
        state.selected_badge = None;
        state.stages = SetupStageKind::ALL.map(native_setup_view::SetupStageRow::new);
        state.texture_packs_done = count(snapshot.pack_count);
        state.textures_finished = snapshot.textures_finished;
        state.texture_packs_total = snapshot
            .source_title
            .as_ref()
            .map(|title| count(title.texture_archives.len()))
            .unwrap_or(0);
        if use_saved_mode && let Some(mode) = &snapshot.mode {
            state.shader_mode = match mode {
                setup::ShaderMode::RuntimeCompiler => ShaderSetupMode::RuntimeCompiler,
                setup::ShaderMode::LocalBaker { .. } => ShaderSetupMode::LocalBaker,
            };
        }
        if snapshot.status == setup::SetupStatus::Ready {
            state.shader_mode = if snapshot.has_shader_pack {
                ShaderSetupMode::LocalBaker
            } else {
                ShaderSetupMode::RuntimeCompiler
            };
        }
        self.native_shader_mode = snapshot.mode;
        state.shader_baker_available = setup::has_shader_baker(&self.root);
        if !state.shader_baker_available {
            state.shader_mode = ShaderSetupMode::RuntimeCompiler;
        }
        match snapshot.preflight {
            Ok(report) => {
                state.space_unknown = report.capabilities.install.free_bytes.is_none();
                state.available_bytes = report.capabilities.install.free_bytes.unwrap_or_default();
                state.filesystem_name = match report.capabilities.install.file_system {
                    probe::FileSystem::Ntfs => "NTFS",
                    probe::FileSystem::ExFat => "exFAT",
                    probe::FileSystem::Fat32 => "FAT32",
                    probe::FileSystem::Other | probe::FileSystem::Unknown => "Unknown filesystem",
                }
                .into();
                state.capabilities = CAPABILITY_CHECKS
                    .iter()
                    .map(|(label, ids)| badge(&report, ids, label))
                    .collect();
            }
            Err(error) => {
                state.space_unknown = true;
                state.available_bytes = 0;
                state.filesystem_name = "Unknown filesystem".into();
                state.capabilities = vec![failed_hardware_check(format!("{error:#}"))];
            }
        }
        state.core_ready = snapshot.status == setup::SetupStatus::Ready;
        state.ready_to_play =
            state.core_ready && state.textures_finished && !state.has_blocking_capability();
        match snapshot.status {
            setup::SetupStatus::NotStarted => {}
            setup::SetupStatus::Incomplete { converted, .. } => {
                if converted {
                    state.set_stage_status(ConvertExecutable, done("Executable verified"));
                }
            }
            setup::SetupStatus::NeedsRepair { reason } => {
                state.last_error = Some(reason);
            }
            setup::SetupStatus::Ready => {
                state.set_stage_status(ConvertExecutable, done("Executable verified"));
                state.set_stage_status(LocalShaderSetup, shader_done(state.shader_mode));
            }
        }
        if state.textures_finished {
            state.set_stage_status(BakeTexturePacks, done("Texture packs prepared"));
            state.set_stage_status(VerifyPacks, done("Texture packs verified"));
        } else if state.texture_packs_done > 0 {
            state.set_stage_status(
                BakeTexturePacks,
                SetupStageStatus::Resumable {
                    done: state.texture_packs_done,
                    total: state.texture_packs_total,
                },
            );
        }
        if discover::launch_target(&self.root) == discover::LaunchTarget::NativeDirect {
            self.game = snapshot.source_title.map(|title| title.exe);
            self.release = snapshot.release;
            if self.release.is_some() {
                self.version = updater::installed_version(&self.root);
                self.banner = None;
                self.recheck();
            }
        }
        if self.page == Page::NativeSetup {
            self.focus = self.native_setup_initial_focus();
        }
    }

    #[cfg(test)]
    pub(super) fn use_native_test_tools(&mut self, probe: NativeProbe, runner: SetupRunner) {
        let backend = self.native_backend.as_mut().unwrap();
        backend.probe = probe;
        backend.runner = runner;
    }
}

impl NativeSetupViewState {
    fn apply_progress(&mut self, progress: setup::SetupProgress) {
        use SetupStageKind::*;
        use setup::SetupStage::*;

        self.current_item = progress.message.clone();
        self.verifying_existing = progress.stage == VerifyingExistingTextures;
        let stage = match progress.stage {
            CheckingSource | Converting | VerifyingConversion => ConvertExecutable,
            VerifyingExistingTextures | BakingTextures => BakeTexturePacks,
            VerifyingTextures => VerifyPacks,
            BakingShaders | VerifyingShaders | Complete => LocalShaderSetup,
        };
        if stage == LocalShaderSetup {
            self.set_stage_status(ConvertExecutable, done("Executable verified"));
        } else if stage == VerifyPacks {
            self.set_stage_status(BakeTexturePacks, done("Texture packs prepared"));
        }
        if progress.stage == Complete {
            if !self.ready_to_play {
                self.set_stage_status(LocalShaderSetup, shader_done(self.shader_mode));
            }
        } else {
            self.set_stage_status(
                stage,
                SetupStageStatus::Running {
                    done: u32::try_from(progress.item_current).unwrap_or(u32::MAX),
                    total: u32::try_from(progress.item_total).unwrap_or(u32::MAX),
                    detail: progress.message,
                },
            );
        }
    }
}
