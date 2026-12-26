use super::*;
use std::collections::BTreeMap;

const RUN_SETUP: &str = "Open the launcher and run setup again";
const TITLE_INPUT: &str = "title_exe";
pub(crate) const TUNE_TABLE: &str = "shader_tune_table.json";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadyShaders {
    RuntimeCompiler,
    LocalPack(LocalPack),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalPack {
    pub cache_dir: PathBuf,
    pub hdr: bool,
    pub switches: BTreeMap<String, String>,
    pub tune_table: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct NativeReady {
    pub manifest: NativeManifest,
    pub runtime_variant: RuntimeVariant,
    pub shaders: ReadyShaders,
    pub source: Option<SourceRecord>,
}

pub(crate) fn check_local_pack(
    root: &Path,
    key: &ShaderKey,
    pack: &ShaderPackIdentity,
) -> Result<()> {
    let dir = shader_pack_dir(root);
    let [data, index] = SHADER_PACK_FILES.map(|name| dir.join(name));
    ensure!(
        index.is_file() && data.metadata().is_ok_and(|md| md.len() >= pack.data_bytes),
        "The prepared shader pack is missing or incomplete. {RUN_SETUP}"
    );
    for (path, expected) in &key.input_sha256 {
        ensure!(
            sha256_file(Path::new(path)).is_ok_and(|actual| actual == *expected),
            "A shader setup file is missing or changed: {path}. {RUN_SETUP}"
        );
    }
    Ok(())
}

fn ready_shaders(
    root: &Path,
    journal: Option<&SetupJournal>,
    manifest: &NativeManifest,
) -> Result<ReadyShaders> {
    let Some(journal) = journal else {
        let has_pack = !manifest.flags.skip_shaders
            && pack_format(&converter_pack_dir(root))
                .is_ok_and(|format| format == PackFormat::Bindless);
        return Ok(if has_pack {
            ReadyShaders::LocalPack(LocalPack {
                cache_dir: root.join(CACHE_DIR),
                hdr: false,
                switches: BTreeMap::new(),
                tune_table: Some(root.join(TUNE_TABLE)).filter(|path| path.is_file()),
            })
        } else {
            ReadyShaders::RuntimeCompiler
        });
    };
    if journal.has_legacy_pack() {
        return Ok(ReadyShaders::RuntimeCompiler);
    }
    match &journal.shaders {
        None | Some(ShaderRecord::RuntimeCompiler) => Ok(ReadyShaders::RuntimeCompiler),
        Some(ShaderRecord::LocalPack {
            key,
            pack,
            switches,
        }) => {
            ensure!(
                manifest.runtime_sha256() == Some(&key.runtime_sha256),
                "The prepared shader pack belongs to another build. {RUN_SETUP}"
            );
            ensure!(
                key.cache_epoch == shader_epoch(root),
                "The prepared shader pack uses an older cache format. {RUN_SETUP}"
            );
            check_local_pack(root, key, pack)?;
            Ok(ReadyShaders::LocalPack(LocalPack {
                cache_dir: root.join(BAKED_CACHE_DIR),
                hdr: key.settings.hdr,
                switches: switches.clone(),
                tune_table: match &key.mode {
                    ShaderMode::LocalBaker { tune_table, .. } => tune_table.clone(),
                    ShaderMode::RuntimeCompiler => None,
                },
            }))
        }
    }
}

fn core_journal(journal: &SetupJournal) -> bool {
    // A separately converted install can acquire a journal while baking texture packs.
    journal.conversion.is_some()
        || journal.pending.is_some()
        || journal.completed_unix.is_some()
        || journal.shaders.is_some()
        || journal.source.is_some()
        || !GENERATIONS
            .into_iter()
            .any(|names| journal.tool_versions.contains_key(names.texture_baker))
}

pub fn recorded_state(root: &Path) -> Result<NativeReady> {
    let journal = SetupJournal::load(root)
        .context(RUN_SETUP)?
        .filter(core_journal);
    if let Some(journal) = &journal {
        ensure!(
            journal.pending.is_none() && journal.conversion.is_some(),
            "Setup has not finished for this installation. {RUN_SETUP}"
        );
    }
    let manifest = NativeManifest::load(root).context(RUN_SETUP)?;
    let conversion = journal
        .as_ref()
        .and_then(|journal| journal.conversion.as_ref());
    let runtime_variant = conversion.map_or(RuntimeVariant::Generic, |key| key.runtime_variant);
    if let Some(key) = conversion {
        ensure!(
            manifest.runtime_sha256() == Some(&key.runtime_sha256),
            "The converted runtime does not match the setup journal. {RUN_SETUP}"
        );
    }
    let shaders = ready_shaders(root, journal.as_ref(), &manifest)?;
    Ok(NativeReady {
        manifest,
        runtime_variant,
        shaders,
        source: journal.and_then(|journal| journal.source),
    })
}

pub fn check_ready(root: &Path) -> Result<NativeReady> {
    check_ready_with_runtime_variant(root, RuntimeVariant::detect())
}

pub(super) fn check_ready_with_runtime_variant(
    root: &Path,
    supported_variant: RuntimeVariant,
) -> Result<NativeReady> {
    let ready = recorded_state(root)?;
    let tools = root.join(TOOLS_DIR);
    let (installed, shipped) = (ready.manifest.names, NativeNames::of_tools(&tools));
    let (wanted_variant, runtime) = supported_variant.select(&tools, &tools.join(shipped.runtime));
    ensure!(
        ready.runtime_variant == wanted_variant,
        "The runtime variant has changed. {RUN_SETUP} to install the {} runtime",
        wanted_variant.name()
    );
    for (converted, name, staged) in [
        (installed.hal, shipped.hal, tools.join(shipped.hal)),
        (installed.runtime, shipped.runtime, runtime),
    ] {
        if staged.is_file() {
            let hash = sha256_file(&staged)?;
            ensure!(
                ready.manifest.output_sha256.get(converted) == Some(&hash),
                "The update changed {name}. {RUN_SETUP} to update the executable and keep the texture packs"
            );
        }
    }
    for name in [installed.exe, installed.hal, installed.runtime] {
        ready.manifest.check_file(root, name).context(RUN_SETUP)?;
    }
    Ok(ready)
}

pub fn recorded_source(root: &Path) -> Option<PathBuf> {
    if let Ok(Some(journal)) = SetupJournal::load(root)
        && let Some(source) = journal.source
    {
        return Some(source.dir);
    }
    let text = read(&root.join(NativeNames::of_install(root).game_dir), 65536).ok()?;
    let dir = PathBuf::from(
        std::str::from_utf8(&text)
            .ok()?
            .trim_start_matches('\u{feff}')
            .lines()
            .next()?
            .trim(),
    );
    dir.is_absolute().then_some(dir)
}

fn is_converted_source(ready: &NativeReady, files: &SourceFiles) -> Result<bool> {
    let expected = ready
        .manifest
        .input_sha256
        .get(TITLE_INPUT)
        .with_context(|| {
            format!(
                "{} does not name its source game",
                ready.manifest.names.manifest
            )
        })?;
    let meta = files.exe.metadata()?;
    let unchanged = ready.source.as_ref().is_some_and(|source| {
        source.dir == files.dir
            && source.exe_bytes == meta.len()
            && source.exe_modified_ns == modified_ns(&meta)
            && source.exe_sha256 == *expected
    });
    Ok(unchanged || sha256_file(&files.exe)? == *expected)
}

pub fn launch_source(root: &Path, ready: &NativeReady) -> Result<SourceFiles> {
    let configured = store::load_lmb(root)
        .ok()
        .map(|cfg| PathBuf::from(cfg.meta.game_dir.trim()))
        .filter(|path| path.is_absolute())
        .map(|path| match path.parent() {
            Some(parent) if path.is_file() => parent.to_path_buf(),
            _ => path,
        });
    let mut problem = None;
    for dir in recorded_source(root).into_iter().chain(configured) {
        match source_files(&dir) {
            Ok(files) => {
                ensure!(
                    is_converted_source(ready, &files)?,
                    "The source game files in {} changed since setup. {RUN_SETUP}",
                    files.dir.display()
                );
                return Ok(files);
            }
            Err(error) => {
                problem.get_or_insert(error);
            }
        }
    }
    Err(match problem {
        Some(problem) => {
            anyhow::Error::new(problem).context(discover::GameFolderMissing { configured: true })
        }
        None => discover::GameFolderMissing { configured: false }.into(),
    })
}

pub fn require_texture_bake(root: &Path, source: &Path) -> Result<TextureProgress> {
    let title =
        inspect_source(source).context("Check the source texture archives in Native Setup")?;
    let journal = SetupJournal::load(root).context("Repair the pack records in Native Setup")?;
    let progress = texture_progress(root, &title, journal.as_ref());
    ensure!(
        progress.complete,
        "Finish texture baking in Native Setup before playing ({} / {} texture packs verified)",
        progress.count,
        title.texture_archives.len()
    );
    Ok(progress)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SetupStatus {
    NotStarted,
    Incomplete {
        converted: bool,
        verified_packs: usize,
        source_dir: Option<PathBuf>,
        shader_mode: ShaderMode,
    },
    NeedsRepair {
        reason: String,
    },
    /// Executable and shader preparation are complete.
    Ready,
}

pub fn setup_status(root: &Path) -> SetupStatus {
    match SetupJournal::load(root) {
        Ok(None) if !has_native_exe(root) => return SetupStatus::NotStarted,
        Ok(Some(journal))
            if core_journal(&journal)
                && (journal.conversion.is_none() || journal.pending.is_some()) =>
        {
            return SetupStatus::Incomplete {
                converted: journal.conversion.is_some() && journal.pending.is_none(),
                verified_packs: journal.textures.verified.len(),
                source_dir: journal.source.map(|source| source.dir),
                shader_mode: journal.requested_shader_mode,
            };
        }
        _ => {}
    }
    match check_ready(root).and_then(|ready| launch_source(root, &ready)) {
        Ok(_) => SetupStatus::Ready,
        Err(error) => SetupStatus::NeedsRepair {
            reason: format!("{error:#}"),
        },
    }
}
