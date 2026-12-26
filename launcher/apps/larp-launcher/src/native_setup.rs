use super::*;

mod journal;
mod layout;
mod names;
mod pack_header;
mod publish;
mod ready;
mod relocate;
mod runner;
mod runtime_variant;
mod shader_pack;
mod steps;
#[cfg(test)]
pub(crate) mod testing;
#[cfg(test)]
mod tests;

pub use journal::*;
pub use layout::*;
pub use names::*;
pub use ready::*;
pub use relocate::*;
pub use runner::*;
pub use runtime_variant::RuntimeVariant;
pub use shader_pack::*;

use std::{
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

pub const DEFAULT_TEXTURE_LEVEL: u8 = 2;
pub const SETUP_LOG: &str = "native-setup.log";
pub(crate) const START_LOCK: &str = ".launcher-start.lock";
const SETUP_LOCK: &str = updater::NATIVE_SETUP_LOCK;
const TEXTURE_LOCK: &str = ".launcher-textures.lock";
const LOCK_WAIT: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SetupStage {
    CheckingSource,
    Converting,
    VerifyingConversion,
    VerifyingExistingTextures,
    BakingTextures,
    VerifyingTextures,
    BakingShaders,
    VerifyingShaders,
    Complete,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupProgress {
    pub stage: SetupStage,
    pub step_index: u32,
    pub step_total: u32,
    pub item_current: u64,
    pub item_total: u64,
    pub message: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupRequest {
    pub install_dir: PathBuf,
    pub source_dir: PathBuf,
    pub tools_dir: PathBuf,
    pub runtime_dll: PathBuf,
    pub shader_mode: ShaderMode,
    pub texture_level: u8,
    pub texture_batch_mib: Option<u32>,
    pub force: bool,
}

impl SetupRequest {
    pub fn new(install_dir: &Path, source_dir: &Path) -> Self {
        let tools_dir = install_dir.join(TOOLS_DIR);
        let runtime_dll = conversion_dll(install_dir, NativeNames::of_tools(&tools_dir).runtime);
        Self {
            install_dir: install_dir.to_path_buf(),
            source_dir: source_dir.to_path_buf(),
            tools_dir,
            runtime_dll,
            shader_mode: ShaderMode::default(),
            texture_level: DEFAULT_TEXTURE_LEVEL,
            texture_batch_mib: None,
            force: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupReport {
    pub converted: bool,
    pub textures_baked: usize,
    pub textures_kept: usize,
    pub texture_packs: usize,
    pub shaders_baked: bool,
}

fn is_lock_contention(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| matches!(cause.downcast_ref(), Some(fs::TryLockError::WouldBlock)))
}

fn wait_out_contention<T>(mut attempt: impl FnMut() -> Result<T>) -> Result<T> {
    let deadline = Instant::now() + LOCK_WAIT;
    loop {
        match attempt() {
            Err(error) if is_lock_contention(&error) && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25))
            }
            outcome => return outcome,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SetupWork {
    Core,
    Textures,
    Full,
}

pub(crate) struct TextureBakeLock(fs::File);

impl Drop for TextureBakeLock {
    fn drop(&mut self) {
        // A concurrent fork can hold a duplicate until exec. Release the lock
        // before handing off to Play instead of waiting for the last close.
        let _ = self.0.unlock();
    }
}

pub(crate) fn texture_bake_lock(root: &Path) -> Result<TextureBakeLock> {
    lock(root, TEXTURE_LOCK).map(TextureBakeLock)
}

pub fn prepare_core(
    request: &SetupRequest,
    runner: &dyn ToolRunner,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(SetupProgress),
) -> Result<SetupReport> {
    run(request, runner, cancel, on_progress, SetupWork::Core)
}

pub fn bake_texture_packs(
    request: &SetupRequest,
    runner: &dyn ToolRunner,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(SetupProgress),
) -> Result<SetupReport> {
    run(request, runner, cancel, on_progress, SetupWork::Textures)
}

pub fn run_setup(
    request: &SetupRequest,
    runner: &dyn ToolRunner,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(SetupProgress),
) -> Result<SetupReport> {
    run(request, runner, cancel, on_progress, SetupWork::Full)
}

fn run(
    request: &SetupRequest,
    runner: &dyn ToolRunner,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(SetupProgress),
    work: SetupWork,
) -> Result<SetupReport> {
    run_with_runtime_variant(
        request,
        runner,
        cancel,
        on_progress,
        work,
        RuntimeVariant::detect(),
    )
}

fn run_with_runtime_variant(
    request: &SetupRequest,
    runner: &dyn ToolRunner,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(SetupProgress),
    work: SetupWork,
    supported_variant: RuntimeVariant,
) -> Result<SetupReport> {
    let root =
        resolved_root(&request.install_dir).context("Cannot open the installation folder")?;
    let guard = wait_out_contention(|| lock(&root, SETUP_LOCK))
        .context("Setup is already running for this installation")?;
    let result = (|| {
        updater::ensure_no_legacy_setup_marker(&root)?;
        steps::Setup::open(
            root,
            request,
            runner,
            cancel,
            on_progress,
            work,
            supported_variant,
        )?
        .run(work)
    })();
    let _ = guard.unlock();
    result
}
