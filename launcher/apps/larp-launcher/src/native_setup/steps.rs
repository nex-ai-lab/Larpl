use super::publish::{
    Publication, STAGING_DIR, fresh_staging, publish, remove_tree, staged_output, undo_pending,
};
use super::*;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::OsString,
    sync::atomic::Ordering,
};

const FAILURE_LINES: usize = 6;
const CONVERSION_FLAGS: [&str; 8] = [
    "--direct-boot",
    "--readonly-text",
    "--rehost-http",
    "--rehost-bink",
    "--tls-mode",
    "keep-index0",
    "--skip-shaders",
    "--skip-textures",
];
const REHOST_FLAGS: [&str; 2] = ["--rehost-http", "--rehost-bink"];

struct Reporter<'a> {
    stages: Vec<SetupStage>,
    on_progress: &'a mut dyn FnMut(SetupProgress),
}

#[derive(Clone, Copy, Default)]
struct Amount {
    items: (u64, u64),
    bytes: (u64, u64),
}

impl Amount {
    fn items(done: u64, total: u64) -> Self {
        Self {
            items: (done, total),
            bytes: (0, 0),
        }
    }
}

impl Reporter<'_> {
    fn report(&mut self, stage: SetupStage, amount: Amount, message: impl Into<String>) {
        let step_total = self.stages.len();
        let step_index = self
            .stages
            .iter()
            .position(|known| {
                *known == stage
                    || (*known == SetupStage::BakingTextures
                        && stage == SetupStage::VerifyingExistingTextures)
            })
            .map_or(step_total, |at| at + 1);
        (self.on_progress)(SetupProgress {
            stage,
            step_index: step_index as u32,
            step_total: step_total as u32,
            item_current: amount.items.0,
            item_total: amount.items.1,
            message: message.into(),
            bytes_done: amount.bytes.0,
            bytes_total: amount.bytes.1,
        });
    }
}

pub(super) struct Setup<'a> {
    root: PathBuf,
    tools_dir: PathBuf,
    names: &'static NativeNames,
    runtime_dll: PathBuf,
    runtime_variant: RuntimeVariant,
    request: &'a SetupRequest,
    runner: &'a dyn ToolRunner,
    cancel: &'a AtomicBool,
    reporter: Reporter<'a>,
    journal: SetupJournal,
    log: Option<fs::File>,
}

struct Inputs {
    source: SourceTitle,
    exe_sha256: String,
    runtime_sha256: String,
}

struct ShaderBake<'a> {
    mode: &'a ShaderMode,
    profile: &'a str,
    tune_table: Option<&'a Path>,
    catalog: Option<&'a Path>,
    settings: ShaderSettings,
}

impl ShaderBake<'_> {
    fn arguments(&self, inputs: &Inputs) -> Vec<OsString> {
        let mut args = arguments([
            ("--exe", inputs.source.exe.as_os_str()),
            ("--profile", self.profile.as_ref()),
        ]);
        for (flag, path) in [
            ("--tune-table", self.tune_table),
            ("--catalog", self.catalog),
        ] {
            if let Some(path) = path {
                args.extend(arguments([(flag, path.as_os_str())]));
            }
        }
        args.extend(self.settings.arguments().map(OsString::from));
        args
    }

    fn input_files(&self) -> impl Iterator<Item = &Path> {
        Some(Path::new(self.profile))
            .filter(|path| path.is_absolute())
            .into_iter()
            .chain(self.tune_table)
            .chain(self.catalog)
    }
}

#[derive(serde::Deserialize)]
struct BakeSummary {
    #[serde(default)]
    record_format: Option<String>,
    profile_name: String,
    build_digest: String,
    host_profile_digest: String,
    alias_build: String,
    variants_attempted: u64,
    variants_baked: u64,
    variants_failed: u64,
    variants_panicked: u64,
    dropped_puts: u64,
    pack_entries: u64,
}

impl BakeSummary {
    fn check(&self) -> Result<()> {
        ensure!(
            self.record_format.as_deref() == Some(BINDLESS_RECORDS),
            "The shader tool made shaders in an older format. Update or reinstall the launcher package"
        );
        ensure!(
            self.variants_attempted > 0
                && self.variants_baked == self.variants_attempted
                && self.variants_failed == 0
                && self.variants_panicked == 0
                && self.dropped_puts == 0
                && self.pack_entries > 0,
            "The shader pack is incomplete: {} of {} shaders were prepared",
            self.variants_baked,
            self.variants_attempted
        );
        Ok(())
    }
}

#[derive(serde::Deserialize)]
struct PackVerification {
    #[serde(default)]
    record_format: Option<String>,
    build_digest: String,
    host_profile_digest: String,
    alias_build: String,
    pack_entries: u64,
    checked_variants: u64,
    misses: u64,
    compiler_free: bool,
    passed: bool,
}

impl PackVerification {
    fn check(&self, bake: &BakeSummary) -> Result<()> {
        ensure!(
            self.passed
                && self.record_format.as_deref() == Some(BINDLESS_RECORDS)
                && self.compiler_free
                && self.checked_variants > 0
                && self.misses == 0
                && self.pack_entries == bake.pack_entries
                && self.build_digest == bake.build_digest
                && self.host_profile_digest == bake.host_profile_digest
                && self.alias_build == bake.alias_build,
            "The shader pack did not pass verification"
        );
        Ok(())
    }
}

fn arguments<const N: usize>(pairs: [(&str, &std::ffi::OsStr); N]) -> Vec<OsString> {
    pairs
        .into_iter()
        .flat_map(|(flag, value)| [OsString::from(flag), value.to_owned()])
        .collect()
}

fn converter_step(line: &str) -> Option<(u64, u64, &str)> {
    let (count, message) = line.strip_prefix('[')?.split_once(']')?;
    let (done, total) = count.split_once('/')?;
    Some((done.parse().ok()?, total.parse().ok()?, message.trim()))
}

fn finished_archive(line: &str) -> Option<(String, bool)> {
    let (name, kept) = if let Some(name) = line.strip_prefix("kept ") {
        (name, true)
    } else {
        let line = line.strip_prefix("baked ")?;
        (line.rsplit_once(" textures=")?.0, false)
    };
    Some((name.trim().replace('\\', "/"), kept))
}

#[derive(Debug)]
struct ToolFailure {
    exit: ToolExit,
    message: String,
}

impl std::fmt::Display for ToolFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ToolFailure {}

fn failure(tool: &str, exit: ToolExit, stdout: &[String], stderr: &[String]) -> ToolFailure {
    let lines = if stderr.iter().any(|line| !line.trim().is_empty()) {
        stderr
    } else {
        stdout
    };
    let lines: Vec<_> = lines
        .iter()
        .map(|line| line.trim())
        .filter(|line| !line.is_empty())
        .collect();
    let detail = lines[lines.len().saturating_sub(FAILURE_LINES)..].join(" ");
    let code = exit
        .code
        .map_or("no exit code".into(), |code| format!("exit code {code}"));
    ToolFailure {
        exit,
        message: format!("{tool} stopped with {code}. {detail}"),
    }
}

pub(super) fn archives_sha256(archives: &[TextureArchive]) -> String {
    let mut digest = Sha256::new();
    for archive in archives {
        digest.update(format!(
            "{}\n{}\n{}\n",
            archive.relative, archive.bytes, archive.modified_ns
        ));
    }
    format!("{:x}", digest.finalize())
}

#[derive(Debug)]
struct RemovedTexturePack(String);

impl std::fmt::Display for RemovedTexturePack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "The damaged texture pack {} was removed. Run setup again to prepare it",
            self.0
        )
    }
}

#[derive(serde::Deserialize)]
struct TextureReceipt {
    archive: String,
    kept: bool,
    size: u64,
    units: u32,
    blake3: String,
}

impl TextureReceipt {
    fn written_stamp(&self, path: &Path) -> Result<PackStamp> {
        let mut file = fs::File::open(path)?;
        let mut header = [0; PackStamp::HEADER_BYTES];
        std::io::Read::read_exact(&mut file, &mut header)?;
        let meta = file.metadata()?;
        ensure!(
            &header[..12] == b"NVTXP001\x01\x00\x00\x00"
                && header[16..20] == self.units.to_le_bytes()
                && header[80..88] == self.size.to_le_bytes()
                && meta.len() == self.size
                && header[96..128].iter().any(|&byte| byte != 0)
                && header[96..128]
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
                    == self.blake3,
            "The texture pack header does not match the baker's completion receipt"
        );
        Ok(PackStamp::from_header(&meta, &header))
    }
}

fn profile_switches(profile: &str) -> Result<BTreeMap<String, String>> {
    #[derive(serde::Deserialize)]
    struct Profile {
        #[serde(default)]
        switches: BTreeMap<String, String>,
    }
    let path = Path::new(profile);
    if !path.is_absolute() {
        return Ok(BTreeMap::new());
    }
    let profile: Profile = serde_json::from_slice(&fs::read(path)?)
        .with_context(|| format!("Cannot understand the shader profile {}", path.display()))?;
    for key in profile.switches.keys() {
        ensure!(
            key.starts_with("LARP_")
                && key
                    .bytes()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
                && !larp_settings::lmb_config::is_retired_ownership_override(key),
            "The shader profile has an unsupported switch {key}"
        );
    }
    Ok(profile.switches)
}

fn open_log(root: &Path) -> Result<fs::File> {
    let dir = root.join("logs");
    clean(&dir)?;
    fs::create_dir_all(&dir)?;
    let path = dir.join(SETUP_LOG);
    clean(&path)?;
    if path.try_exists()? {
        fs::rename(&path, dir.join(format!("{SETUP_LOG}.prev")))?;
    }
    Ok(fs::File::create(path)?)
}

impl<'a> Setup<'a> {
    pub(super) fn open(
        root: PathBuf,
        request: &'a SetupRequest,
        runner: &'a dyn ToolRunner,
        cancel: &'a AtomicBool,
        on_progress: &'a mut dyn FnMut(SetupProgress),
        work: SetupWork,
        supported_variant: RuntimeVariant,
    ) -> Result<Self> {
        let mut stages = vec![];
        if work != SetupWork::Textures {
            stages.extend([
                SetupStage::CheckingSource,
                SetupStage::Converting,
                SetupStage::VerifyingConversion,
            ]);
            if matches!(request.shader_mode, ShaderMode::LocalBaker { .. }) {
                stages.extend([SetupStage::BakingShaders, SetupStage::VerifyingShaders]);
            }
        }
        if work != SetupWork::Core {
            stages.extend([SetupStage::BakingTextures, SetupStage::VerifyingTextures]);
        }
        let journal = SetupJournal::load(&root).ok().flatten().unwrap_or_default();
        let tools_dir = std::path::absolute(&request.tools_dir)?;
        let names = NativeNames::of_tools(&tools_dir);
        let mut generic_runtime = std::path::absolute(&request.runtime_dll)?;
        if generic_runtime == root.join(names.runtime)
            && journal
                .conversion
                .as_ref()
                .is_some_and(|key| key.runtime_variant == RuntimeVariant::Znver5)
        {
            // The installed optimized DLL cannot replace a missing generic payload.
            generic_runtime = tools_dir.join(names.runtime);
        }
        let (runtime_variant, runtime_dll) = supported_variant.select(&tools_dir, &generic_runtime);
        Ok(Self {
            log: open_log(&root).ok(),
            journal,
            root,
            tools_dir,
            names,
            runtime_dll,
            runtime_variant,
            request,
            runner,
            cancel,
            reporter: Reporter {
                stages,
                on_progress,
            },
        })
    }

    pub(super) fn run(mut self, work: SetupWork) -> Result<SetupReport> {
        let outcome = self.run_steps(work);
        if let Err(error) = &outcome {
            self.write_log(&format!("setup stopped: {error:#}"));
        }
        outcome
    }

    fn run_steps(&mut self, work: SetupWork) -> Result<SetupReport> {
        let (converted, shaders_baked, source) = if work == SetupWork::Textures {
            (false, false, inspect_source(&self.request.source_dir)?)
        } else {
            if self.journal.pending.is_some() {
                let _exclusive = self.exclusive()?;
                undo_pending(&self.root, &mut self.journal)?;
            }
            let inputs = self.check_inputs(work == SetupWork::Full)?;
            let converted = self.convert(&inputs)?;
            self.keep_playable(&inputs)?;
            let shaders_baked = self.prepare_shaders(&inputs)?;
            self.check_cancelled()?;
            if self.journal.completed_unix.is_none() || converted || shaders_baked {
                self.journal.completed_unix =
                    Some(time::OffsetDateTime::now_utc().unix_timestamp());
            }
            self.journal.save(&self.root)?;
            let _ = remove_tree(&self.root.join(STAGING_DIR));
            (converted, shaders_baked, inputs.source)
        };

        let (textures_baked, textures_kept) = if work == SetupWork::Core {
            (0, 0)
        } else {
            let _textures = texture_bake_lock(&self.root)
                .context("This installation is playing or already baking texture packs")?;
            launch::ensure_idle(&self.root)?;
            self.check_cancelled()?;
            let ready = super::ready::recorded_state(&self.root)?;
            ensure!(
                launch_source(&self.root, &ready)?.dir == source.dir,
                "Prepare the selected source folder before baking its texture packs"
            );
            self.bake_textures(&source)?
        };
        self.reporter.report(
            SetupStage::Complete,
            Amount::items(1, 1),
            if work == SetupWork::Core {
                "Executable and shader setup complete"
            } else {
                "Texture packs verified"
            },
        );
        Ok(SetupReport {
            converted,
            textures_baked,
            textures_kept,
            texture_packs: texture_packs(&self.root)?.packs.len(),
            shaders_baked,
        })
    }

    fn write_log(&mut self, line: &str) {
        if let Some(log) = &mut self.log {
            let _ = writeln!(log, "{line}");
        }
    }

    fn check_cancelled(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(SetupCancelled.into());
        }
        Ok(())
    }

    fn exclusive(&self) -> Result<fs::File> {
        let guard = wait_out_contention(|| lock(&self.root, START_LOCK)).context(
            "The game or a settings save is using this installation. Close it, then continue setup",
        )?;
        launch::ensure_idle(&self.root).context("Close the game, then continue setup")?;
        Ok(guard)
    }

    fn tool(&self, tool: Tool) -> PathBuf {
        self.tools_dir.join(tool.file_name(self.names))
    }

    fn invoke(
        &mut self,
        tool: Tool,
        args: Vec<OsString>,
        mut on_output: impl FnMut(&mut Reporter<'a>, &str),
    ) -> Result<Vec<String>> {
        self.check_cancelled()?;
        let name = tool.file_name(self.names);
        self.write_log(&format!("> {name} {args:?}"));
        let command = ToolCommand {
            tool,
            program: self.tool(tool),
            args,
            working_dir: self.root.clone(),
        };
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let Self {
            runner,
            cancel,
            reporter,
            log,
            ..
        } = self;
        let exit = runner.run(&command, cancel, &mut |stream, line| {
            if let Some(log) = log {
                let _ = writeln!(log, "{line}");
            }
            on_output(reporter, line);
            match stream {
                ToolStream::Stdout => stdout.push(line.to_owned()),
                ToolStream::Stderr => stderr.push(line.to_owned()),
            }
        })?;
        self.check_cancelled()?;
        if !exit.success() {
            return Err(failure(name, exit, &stdout, &stderr).into());
        }
        Ok(stdout)
    }

    fn check_inputs(&mut self, with_textures: bool) -> Result<Inputs> {
        self.reporter.report(
            SetupStage::CheckingSource,
            Amount::default(),
            "Checking the source game folder",
        );
        let names = self.names;
        let mut tools = vec![names.converter, PE_TOOL];
        tools.extend(with_textures.then_some(names.texture_baker));
        if self.root.join(RELEASE_MANIFEST).is_file() {
            tools.push(DETOURS_MANIFEST);
        }
        let local_shaders = matches!(self.request.shader_mode, ShaderMode::LocalBaker { .. });
        if local_shaders {
            tools.push(names.shader_baker);
        }
        let missing: Vec<_> = tools
            .into_iter()
            .map(|name| self.tools_dir.join(name))
            .chain([self.runtime_dll.clone(), self.hal_dll()])
            .filter(|path| !path.is_file())
            .filter_map(|path| Some(path.file_name()?.to_string_lossy().into_owned()))
            .collect();
        ensure!(
            missing.is_empty(),
            "This installation is missing {}. Update or reinstall the launcher package",
            missing.join(", ")
        );
        let source = inspect_source(&self.request.source_dir)?;
        ensure!(
            !install_is_inside_source(&self.root, &source.dir),
            "The installation cannot be inside the source game folder. Move it to another folder"
        );
        ensure!(
            source.dir.to_str().is_some() && self.root.to_str().is_some(),
            "The installation and source game folder names must be valid Unicode"
        );
        self.check_cancelled()?;
        let exe_sha256 = self.source_exe_sha256(&source)?;
        let runtime_sha256 = sha256_file(&self.runtime_dll)?;
        self.write_log(&format!(
            "Using {} runtime from {} (SHA-256 {runtime_sha256})",
            self.runtime_variant.name(),
            self.runtime_dll.display()
        ));
        let mut tool_versions = BTreeMap::new();
        for tool in
            std::iter::once(Tool::Converter).chain(local_shaders.then_some(Tool::ShaderBaker))
        {
            let output = self.invoke(tool, vec!["--version".into()], |_, _| {})?;
            tool_versions.insert(tool.file_name(names).to_owned(), output.join(" "));
        }
        for names in GENERATIONS {
            self.journal.tool_versions.remove(names.converter);
            self.journal.tool_versions.remove(names.shader_baker);
        }
        self.journal.tool_versions.extend(tool_versions);
        self.journal.requested_shader_mode = self.request.shader_mode.clone();
        self.journal.save(&self.root)?;
        self.reporter.report(
            SetupStage::CheckingSource,
            Amount {
                items: (1, 1),
                bytes: (source.texture_bytes, source.texture_bytes),
            },
            format!(
                "Found {} content archives and {} texture archives",
                source.content_archives,
                source.texture_archives.len()
            ),
        );
        Ok(Inputs {
            source,
            exe_sha256,
            runtime_sha256,
        })
    }

    fn source_exe_sha256(&self, source: &SourceTitle) -> Result<String> {
        let meta = source.exe.metadata()?;
        match &self.journal.source {
            Some(known)
                if known.dir == source.dir
                    && known.exe_bytes == meta.len()
                    && known.exe_modified_ns == modified_ns(&meta) =>
            {
                Ok(known.exe_sha256.clone())
            }
            _ => sha256_file(&source.exe),
        }
    }

    fn hal_dll(&self) -> PathBuf {
        let staged = self.tools_dir.join(self.names.hal);
        let installed = self.root.join(self.names.hal);
        if !staged.is_file() && installed.is_file() {
            return installed;
        }
        staged
    }

    fn conversion_key(&self, inputs: &Inputs) -> Result<ConversionRecord> {
        let tools = &self.tools_dir;
        let mut files = vec![
            tools.join(self.names.converter),
            tools.join(PE_TOOL),
            self.hal_dll(),
        ];
        for entry in fs::read_dir(tools)? {
            let path = entry?.path();
            if has_extension(&path, "json") && path.is_file() {
                files.push(path);
            }
        }
        let tool_sha256 = files
            .into_iter()
            .map(|path| {
                let name = path.file_name().context("tool name")?.to_string_lossy();
                Ok((name.into_owned(), sha256_file(&path)?))
            })
            .collect::<Result<_>>()?;
        Ok(ConversionRecord {
            source_dir: inputs.source.dir.clone(),
            source_exe_sha256: inputs.exe_sha256.clone(),
            runtime_variant: self.runtime_variant,
            runtime_sha256: inputs.runtime_sha256.clone(),
            tool_sha256,
        })
    }

    fn is_converted(&self, key: &ConversionRecord) -> bool {
        self.journal.conversion.as_ref() == Some(key)
            && NativeManifest::load_as(&self.root, self.names)
                .and_then(|manifest| manifest.check_all(&self.root))
                .is_ok()
    }

    fn convert(&mut self, inputs: &Inputs) -> Result<bool> {
        let key = self.conversion_key(inputs)?;
        if !self.request.force && self.is_converted(&key) {
            self.remove_retired_install();
            self.reporter.report(
                SetupStage::VerifyingConversion,
                Amount::items(1, 1),
                "The converted game is already up to date",
            );
            return Ok(false);
        }
        self.reporter.report(
            SetupStage::Converting,
            Amount::default(),
            "Converting the game executable",
        );
        let staging = self.root.join(STAGING_DIR);
        fresh_staging(&staging)?;
        let output = staged_output(&staging);
        let mut args = vec!["convert".into()];
        args.extend(CONVERSION_FLAGS.map(OsString::from));
        args.extend(arguments([
            ("--game-dir", inputs.source.dir.as_os_str()),
            ("--title-exe", inputs.source.exe.as_os_str()),
            ("--tools-dir", self.tools_dir.as_os_str()),
            ("--out-dir", output.as_os_str()),
            ("--runtime-dll", self.runtime_dll.as_os_str()),
        ]));
        let hal = self.hal_dll();
        if !hal.starts_with(&self.tools_dir) {
            args.extend(arguments([("--hal-dll", hal.as_os_str())]));
        }
        let converted = self
            .invoke(Tool::Converter, args, |reporter, line| {
                if let Some((done, total, message)) = converter_step(line) {
                    reporter.report(
                        SetupStage::Converting,
                        Amount::items(done.saturating_sub(1), total),
                        message,
                    );
                }
            })
            .and_then(|_| self.publish_conversion(&output, inputs, key));
        if converted.is_err() && self.journal.pending.is_none() {
            let _ = remove_tree(&staging);
        }
        converted?;
        Ok(true)
    }

    fn publish_conversion(
        &mut self,
        output: &Path,
        inputs: &Inputs,
        key: ConversionRecord,
    ) -> Result<()> {
        let manifest = NativeManifest::load_as(output, self.names)?;
        ensure!(
            manifest.runtime_sha256() == Some(&inputs.runtime_sha256)
                && manifest.input_sha256.get("title_exe") == Some(&inputs.exe_sha256),
            "The converted game does not match this source game or build"
        );
        manifest.check_all(output)?;
        let files = manifest
            .output_sha256
            .into_keys()
            .chain([self.names.manifest_sha.into(), self.names.manifest.into()])
            .collect();
        let meta = inputs.source.exe.metadata()?;
        let source = SourceRecord {
            dir: inputs.source.dir.clone(),
            exe_bytes: meta.len(),
            exe_modified_ns: modified_ns(&meta),
            exe_sha256: inputs.exe_sha256.clone(),
        };
        self.publish_verified(
            Publication {
                staging: STAGING_DIR,
                target: "",
                files,
            },
            Self::verify_conversion,
            |journal| {
                journal.source = Some(source);
                journal.conversion = Some(key);
            },
        )?;
        self.remove_retired_install();
        Ok(())
    }

    fn remove_retired_install(&mut self) {
        let retired = self.names.retired_by();
        if !is_native_exe(&self.root.join(retired.exe))
            && !self.root.join(retired.manifest).is_file()
        {
            return;
        }
        for name in retired
            .install_files()
            .into_iter()
            .chain(retired.launch_scripts)
            .chain([retired.startup_log])
        {
            let path = self.root.join(name);
            if path.is_file()
                && let Err(error) = clean(&path).and_then(|()| Ok(fs::remove_file(&path)?))
            {
                self.write_log(&format!("Could not remove the replaced {name}: {error:#}"));
            }
        }
    }

    fn publish_verified(
        &mut self,
        publication: Publication<'_>,
        verify: impl FnOnce(&mut Self) -> Result<()>,
        record: impl FnOnce(&mut SetupJournal),
    ) -> Result<()> {
        self.check_cancelled()?;
        let _exclusive = self.exclusive()?;
        let root = self.root.clone();
        let mut journal = std::mem::take(&mut self.journal);
        let outcome = publish(&root, &mut journal, publication, || verify(self), record);
        self.journal = journal;
        outcome
    }

    fn verify_conversion(&mut self) -> Result<()> {
        self.reporter.report(
            SetupStage::VerifyingConversion,
            Amount::items(0, 1),
            "Verifying the converted game",
        );
        let mut args = vec!["verify".into()];
        args.extend(arguments([("--out-dir", self.root.as_os_str())]));
        args.extend(REHOST_FLAGS.map(OsString::from));
        self.invoke(Tool::Converter, args, |_, _| {})
            .context("The converted game did not pass verification")?;
        self.reporter.report(
            SetupStage::VerifyingConversion,
            Amount::items(1, 1),
            "The converted game is verified",
        );
        Ok(())
    }

    fn texture_key(&self, source: &SourceTitle) -> Result<TextureKey> {
        Ok(TextureKey {
            source_dir: source.dir.clone(),
            archives_sha256: archives_sha256(&source.texture_archives),
            archive_count: source.texture_archives.len(),
            level: self.request.texture_level,
            baker_sha256: sha256_file(&self.tool(Tool::TextureBaker))?,
        })
    }

    fn pack_is_verified(&self, name: &str) -> bool {
        self.journal
            .textures
            .verified
            .get(name)
            .is_some_and(|known| known.matches_file(&self.root.join(PACKS_DIR).join(name)))
    }

    fn bake_textures(&mut self, source: &SourceTitle) -> Result<(usize, usize)> {
        ensure!(
            (1..=12).contains(&self.request.texture_level),
            "The texture compression level must be from 1 to 12"
        );
        let key = self.texture_key(source)?;
        let expected: Vec<_> = source
            .texture_archives
            .iter()
            .map(TextureArchive::pack_name)
            .collect();
        ensure!(
            expected
                .iter()
                .map(|name| name.to_ascii_lowercase())
                .collect::<HashSet<_>>()
                .len()
                == expected.len(),
            "The source folder contains conflicting texture archive names"
        );
        let total = expected.len() as u64;
        if !self.request.force
            && self.journal.textures.finished.as_ref() == Some(&key)
            && expected.iter().all(|name| self.pack_is_verified(name))
        {
            self.reporter.report(
                SetupStage::VerifyingTextures,
                Amount {
                    items: (total, total),
                    bytes: (source.texture_bytes, source.texture_bytes),
                },
                "Texture packs are already up to date",
            );
            return Ok((0, expected.len()));
        }
        let version = self.invoke(Tool::TextureBaker, vec!["--version".into()], |_, _| {})?;
        self.journal
            .tool_versions
            .insert(self.names.texture_baker.into(), version.join(" "));
        self.journal.textures.finished = None;
        if self.request.force {
            self.journal.textures.verified.clear();
        }
        self.journal.save(&self.root)?;
        self.remove_partial_packs()?;
        if !self.request.force {
            self.recover_existing_packs(&expected)?;
        }
        let baked = self.run_texture_baker(source);
        self.remove_partial_packs()?;
        let counts = baked?;
        self.verify_texture_packs(&expected)?;
        self.journal.textures.finished = Some(key);
        self.journal.save(&self.root)?;
        Ok(counts)
    }

    fn recover_existing_packs(&mut self, expected: &[String]) -> Result<()> {
        let dir = self.root.join(PACKS_DIR);
        let total = expected.len() as u64;
        let (known, unknown): (Vec<_>, Vec<_>) = expected
            .iter()
            .partition(|name| self.pack_is_verified(name));
        let existing: Vec<_> = unknown
            .into_iter()
            .map(|name| (name, dir.join(name)))
            .filter(|(_, path)| path.is_file())
            .collect();
        let mut verified = known.len() as u64;
        for (at, (name, path)) in existing.iter().enumerate() {
            self.reporter.report(
                SetupStage::VerifyingExistingTextures,
                Amount::items(verified, total),
                format!(
                    "Verifying existing pack {} of {} · {name}",
                    at + 1,
                    existing.len()
                ),
            );
            match self.verify_texture_pack(path, name) {
                Err(error) if error.is::<RemovedTexturePack>() => {}
                result => {
                    result?;
                    verified += 1;
                }
            }
        }
        if !existing.is_empty() {
            self.reporter.report(
                SetupStage::VerifyingExistingTextures,
                Amount::items(verified, total),
                "Finished checking existing texture packs",
            );
        }
        Ok(())
    }

    fn remove_partial_packs(&self) -> Result<()> {
        for path in files_in_packs(&self.root)? {
            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.to_ascii_lowercase().ends_with(".txp.part"))
            {
                fs::remove_file(&path)
                    .with_context(|| format!("Cannot remove {}", path.display()))?;
            }
        }
        Ok(())
    }

    fn run_texture_baker(&mut self, source: &SourceTitle) -> Result<(usize, usize)> {
        let pack_dir = self.root.join(PACKS_DIR);
        let mut args = vec!["ttpf-bake".into()];
        let mut level = self.request.texture_level;
        if self.request.force {
            args.push("--force".into());
        } else if let Some(existing) =
            super::pack_header::existing_level(&pack_dir, &source.texture_archives)
        {
            level = existing;
        }
        args.extend(arguments([
            ("--game-dir", source.dir.as_os_str()),
            ("--out-dir", self.root.join(PACKS_DIR).as_os_str()),
            ("--level", level.to_string().as_ref()),
        ]));
        if let Some(mib) = self.request.texture_batch_mib {
            args.extend(arguments([("--batch-mib", mib.to_string().as_ref())]));
        }
        let mut waiting: HashMap<_, _> = source
            .texture_archives
            .iter()
            .map(|archive| (archive.relative.as_str(), archive.bytes))
            .collect();
        let total = waiting.len() as u64;
        let ready: HashSet<_> = source
            .texture_archives
            .iter()
            .filter(|archive| self.pack_is_verified(&archive.pack_name()))
            .map(|archive| archive.relative.as_str())
            .collect();
        let (mut baked, mut kept) = (0, 0);
        let mut done = ready.len() as u64;
        let mut bytes = ready.iter().map(|name| waiting[name]).sum::<u64>();
        let amount = |done, bytes| Amount {
            items: (done, total),
            bytes: (bytes, source.texture_bytes),
        };
        let message = |done| {
            if done < total {
                format!("Preparing texture archive {} of {total}", done + 1)
            } else {
                format!("Prepared {total} texture archives")
            }
        };
        self.reporter.report(
            SetupStage::BakingTextures,
            amount(done, bytes),
            message(done),
        );
        let root = self.root.clone();
        let mut journal = self.journal.clone();
        let mut journal_error = None;
        let mut legacy_completions = Vec::new();
        let result = self.invoke(Tool::TextureBaker, args, |reporter, line| {
            let receipt = line
                .strip_prefix("TXP_COMPLETE ")
                .and_then(|json| serde_json::from_str::<TextureReceipt>(json).ok());
            let completion = receipt
                .as_ref()
                .map(|receipt| (receipt.archive.replace('\\', "/"), receipt.kept))
                .or_else(|| finished_archive(line));
            let Some((name, was_kept)) = completion else {
                return;
            };
            let Some(size) = waiting.remove(name.as_str()) else {
                return;
            };
            if !ready.contains(name.as_str()) {
                done += 1;
                bytes += size;
            }
            if was_kept {
                kept += 1;
            } else {
                baked += 1;
            }
            let pack = Path::new(&name).with_extension("txp");
            let name = pack.to_string_lossy().replace('\\', "/");
            if let Some(receipt) = receipt.filter(|receipt| !receipt.kept) {
                journal.textures.verified.remove(&name);
                if let Ok(stamp) = receipt.written_stamp(&pack_dir.join(&pack)) {
                    journal.textures.verified.insert(name, stamp);
                }
                // Record each published pack so a stopped launcher can resume with its count.
                journal_error = journal.save(&root).err();
            } else {
                legacy_completions.push(name);
            }
            reporter.report(
                SetupStage::BakingTextures,
                amount(done, bytes),
                message(done),
            );
        });
        self.journal = journal;
        if let Some(error) = journal_error {
            return Err(error);
        }
        if result.is_err() && !self.cancel.load(Ordering::Relaxed) {
            for name in legacy_completions {
                let path = pack_dir.join(&name);
                if !self.pack_is_verified(&name) && path.is_file() {
                    let _ = self.verify_texture_pack(&path, &name);
                }
            }
        }
        result.context("Texture setup stopped. Finished archives are kept for the next run")?;
        Ok((baked, kept))
    }

    fn verify_texture_packs(&mut self, expected: &[String]) -> Result<()> {
        let dir = self.root.join(PACKS_DIR);
        let total = expected.len() as u64;
        for (at, name) in expected.iter().enumerate() {
            let path = dir.join(name);
            ensure!(path.is_file(), "The texture tool did not produce {name}");
            if !self.pack_is_verified(name) {
                self.reporter.report(
                    SetupStage::VerifyingTextures,
                    Amount::items(at as u64, total),
                    format!("Verifying texture pack {} of {total}", at + 1),
                );
                self.verify_texture_pack(&path, name)?;
            }
        }
        self.journal
            .textures
            .verified
            .retain(|name, _| expected.contains(name));
        self.reporter.report(
            SetupStage::VerifyingTextures,
            Amount::items(total, total),
            "Texture packs are verified",
        );
        Ok(())
    }

    fn verify_texture_pack(&mut self, path: &Path, name: &str) -> Result<()> {
        let mut args = vec!["verify-pack".into()];
        args.extend(arguments([("--pack", path.as_os_str())]));
        match self.invoke(Tool::TextureBaker, args, |_, _| {}) {
            Ok(_) => {
                self.journal
                    .textures
                    .verified
                    .insert(name.to_owned(), PackStamp::read(path)?);
                self.journal.save(&self.root)
            }
            // The baker's verification Result returns 1 on failure. Signals,
            // exceptions, panics and CLI errors have other exit codes.
            Err(error)
                if error
                    .downcast_ref::<ToolFailure>()
                    .is_some_and(|failure| failure.exit.code == Some(1)) =>
            {
                self.journal.textures.verified.remove(name);
                self.journal.save(&self.root)?;
                fs::remove_file(path)
                    .with_context(|| format!("Cannot remove the damaged texture pack {name}"))?;
                Err(error.context(RemovedTexturePack(name.into())))
            }
            Err(error) => Err(error),
        }
    }

    fn keep_playable(&mut self, inputs: &Inputs) -> Result<()> {
        let has_pack = matches!(
            &self.journal.shaders,
            Some(ShaderRecord::LocalPack { key, pack, .. })
                if pack.is_bindless()
                    && key.runtime_sha256 == inputs.runtime_sha256
                    && key.cache_epoch == shader_epoch(&self.root)
                    && super::ready::check_local_pack(&self.root, key, pack).is_ok()
        );
        if !has_pack {
            self.journal.shaders = Some(ShaderRecord::RuntimeCompiler);
            self.journal
                .completed_unix
                .get_or_insert_with(|| time::OffsetDateTime::now_utc().unix_timestamp());
            self.journal.save(&self.root)?;
        }
        Ok(())
    }

    fn shader_settings(&self) -> ShaderSettings {
        store::load_lmb(&self.root)
            .map(|cfg| ShaderSettings::of(&cfg))
            .unwrap_or_default()
    }

    fn prepare_shaders(&mut self, inputs: &Inputs) -> Result<bool> {
        let request = self.request;
        match &request.shader_mode {
            ShaderMode::RuntimeCompiler => {
                self.journal.shaders = Some(ShaderRecord::RuntimeCompiler);
                Ok(false)
            }
            mode @ ShaderMode::LocalBaker {
                profile,
                tune_table,
                catalog,
            } => {
                let settings = self.shader_settings();
                let shipped = self.root.join(super::ready::TUNE_TABLE);
                let tune_table = tune_table
                    .as_deref()
                    .or((!settings.names_a_tune_table() && shipped.is_file()).then_some(&shipped));
                self.bake_shaders(
                    inputs,
                    &ShaderBake {
                        mode,
                        profile,
                        tune_table,
                        catalog: catalog.as_deref(),
                        settings,
                    },
                )
            }
        }
    }

    fn shader_key(&self, inputs: &Inputs, bake: &ShaderBake<'_>) -> Result<ShaderKey> {
        let meta = inputs.source.shaders.metadata()?;
        let input_sha256 = bake
            .input_files()
            .map(|path| {
                ensure!(
                    path.is_absolute(),
                    "The shader setup file {} needs a full path",
                    path.display()
                );
                let name = path.to_str().context("shader setup file name")?;
                Ok((name.to_owned(), sha256_file(path)?))
            })
            .collect::<Result<_>>()?;
        Ok(ShaderKey {
            cache_epoch: shader_epoch(&self.root),
            mode: bake.mode.clone(),
            source_dir: inputs.source.dir.clone(),
            source_exe_sha256: inputs.exe_sha256.clone(),
            shaders_bytes: meta.len(),
            shaders_modified_ns: modified_ns(&meta),
            runtime_sha256: inputs.runtime_sha256.clone(),
            baker_sha256: sha256_file(&self.tool(Tool::ShaderBaker))?,
            input_sha256,
            settings: bake.settings.clone(),
        })
    }

    fn has_shader_pack(&self, wanted: &ShaderKey) -> bool {
        let Some(ShaderRecord::LocalPack { key, pack, .. }) = &self.journal.shaders else {
            return false;
        };
        let [data, index] = SHADER_PACK_FILES.map(|name| shader_pack_dir(&self.root).join(name));
        pack.is_bindless()
            && key == wanted
            && index.is_file()
            && data
                .metadata()
                .is_ok_and(|meta| meta.len() >= pack.data_bytes)
    }

    fn bake_shaders(&mut self, inputs: &Inputs, bake: &ShaderBake<'_>) -> Result<bool> {
        let key = self.shader_key(inputs, bake)?;
        if !self.request.force && self.has_shader_pack(&key) {
            self.reporter.report(
                SetupStage::VerifyingShaders,
                Amount::items(1, 1),
                "The shader pack is already up to date",
            );
            return Ok(false);
        }
        let switches = profile_switches(bake.profile)?;
        self.reporter.report(
            SetupStage::BakingShaders,
            Amount::items(0, 1),
            "Preparing shaders for this PC",
        );
        let staging = self.root.join(CACHE_DIR).join(STAGING_DIR);
        fresh_staging(&staging)?;
        let outcome = self.bake_and_publish_shaders(inputs, bake, key, switches, &staging);
        if outcome.is_err() && self.journal.pending.is_none() {
            let _ = remove_tree(&staging);
        }
        outcome?;
        Ok(true)
    }

    fn bake_and_publish_shaders(
        &mut self,
        inputs: &Inputs,
        bake: &ShaderBake<'_>,
        key: ShaderKey,
        switches: BTreeMap<String, String>,
        staging: &Path,
    ) -> Result<()> {
        let output = staged_output(staging).join(SHADER_PACK_DIR);
        let summary_path = staging.join("shader-bake.json");
        fs::create_dir_all(&output)?;
        let mut args = vec!["bake".into()];
        args.extend(arguments([
            ("--rpf", inputs.source.shaders.as_os_str()),
            ("--out", output.as_os_str()),
            ("--summary-out", summary_path.as_os_str()),
        ]));
        args.extend(bake.arguments(inputs));
        self.invoke(Tool::ShaderBaker, args, |reporter, line| {
            if let Some((done, total, _)) = converter_step(line) {
                reporter.report(
                    SetupStage::BakingShaders,
                    Amount::items(done, total),
                    format!("Preparing shaders for this PC ({done} of {total})"),
                );
            }
        })
        .context("Shader setup stopped")?;
        let summary: BakeSummary = serde_json::from_slice(
            &fs::read(&summary_path).context("The shader tool did not write its summary")?,
        )
        .context("Cannot understand the shader tool summary")?;
        summary.check()?;
        let [data, index] = SHADER_PACK_FILES.map(|name| output.join(name));
        let pack = ShaderPackIdentity {
            record_format: summary.record_format.clone(),
            data_bytes: data.metadata()?.len(),
            data_sha256: sha256_file(&data)?,
            index_sha256: sha256_file(&index)?,
            profile_name: summary.profile_name.clone(),
            build_digest: summary.build_digest.clone(),
            host_profile_digest: summary.host_profile_digest.clone(),
            alias_build: summary.alias_build.clone(),
            pack_entries: summary.pack_entries,
        };
        let staging_name = relative_name(&self.root, staging);
        self.publish_verified(
            Publication {
                staging: &staging_name,
                target: BAKED_CACHE_DIR,
                files: SHADER_PACK_FILES
                    .map(|name| format!("{SHADER_PACK_DIR}/{name}"))
                    .into(),
            },
            |setup| setup.verify_shaders(inputs, bake, &summary),
            |journal| {
                journal.shaders = Some(ShaderRecord::LocalPack {
                    key,
                    pack,
                    switches,
                })
            },
        )
    }

    fn verify_shaders(
        &mut self,
        inputs: &Inputs,
        bake: &ShaderBake<'_>,
        summary: &BakeSummary,
    ) -> Result<()> {
        self.reporter.report(
            SetupStage::VerifyingShaders,
            Amount::items(0, 1),
            "Verifying the shader pack",
        );
        let mut args = vec!["verify".into()];
        args.extend(arguments([
            ("--pack", shader_pack_dir(&self.root).as_os_str()),
            ("--sample-rpf", inputs.source.shaders.as_os_str()),
        ]));
        args.extend(bake.arguments(inputs));
        args.push("--compiler-free".into());
        let output = self
            .invoke(Tool::ShaderBaker, args, |_, _| {})
            .context("The shader pack did not pass verification")?;
        let verification: PackVerification = serde_json::from_str(&output.join("\n"))
            .context("Cannot understand the shader verification")?;
        verification.check(summary)?;
        self.reporter.report(
            SetupStage::VerifyingShaders,
            Amount::items(1, 1),
            "The shader pack is verified",
        );
        Ok(())
    }
}
