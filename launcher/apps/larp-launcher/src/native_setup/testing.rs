use super::*;
use sha2::{Digest, Sha256};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    ffi::OsString,
    sync::atomic::Ordering,
};

pub(crate) const ARCHIVES: [&str; 5] = [
    "data/area one/a.ttpf",
    "data/area one/b.ttpf",
    "data/c.ttpf",
    "data/deep/er/d.ttpf",
    "e.ttpf",
];
pub(crate) const PACKS: [&str; 5] = [
    "data/area one/a.txp",
    "data/area one/b.txp",
    "data/c.txp",
    "data/deep/er/d.txp",
    "e.txp",
];

pub(crate) fn put(path: &Path, bytes: impl AsRef<[u8]>) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

pub(crate) fn settled<T>(attempt: impl FnMut() -> Result<T>) -> Result<T> {
    wait_out_contention(attempt)
}

pub(crate) fn put_pack(dir: &Path, tags: &[&[u8; 4]], note: &str) {
    let mut data = [b"larp packdata\0\0\0".as_slice(), &[0; 36]].concat();
    let mut index = [b"larp packidx\0\0\0\0".as_slice(), &[0; 36]].concat();
    for (at, tag) in tags.iter().enumerate() {
        let record = [&[at as u8; 32], tag.as_slice(), note.as_bytes()].concat();
        index.extend([at as u8; 32]);
        index.extend((data.len() as u64).to_le_bytes());
        index.extend((record.len() as u32).to_le_bytes());
        index.extend([0; 8]);
        data.extend([0; 48]);
        data.extend(record);
    }
    for (name, bytes) in SHADER_PACK_FILES.into_iter().zip([data, index]) {
        put(&dir.join(name), bytes);
    }
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(crate) struct Install {
    _dir: tempfile::TempDir,
    pub(crate) root: PathBuf,
    pub(crate) source: PathBuf,
    pub(crate) tools: FakeTools,
}

impl Install {
    pub(crate) fn new() -> Self {
        Self::named(&CURRENT)
    }

    pub(crate) fn put_tools(&self, names: &NativeNames, build: u32) {
        let tools = self.root.join(TOOLS_DIR);
        for (name, kind) in [
            (names.converter, "converter"),
            (names.texture_baker, "texture baker"),
            (names.shader_baker, "shader baker"),
            (names.hal, "hal"),
            (names.runtime, "runtime"),
        ] {
            put(&tools.join(name), format!("{kind} {build}"));
        }
    }

    pub(crate) fn named(names: &NativeNames) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let base = plain_directory(dir.path()).unwrap();
        let root = base.join("Direct Launch Install");
        let source = base.join("Source Drive").join("Target Title Files");
        for (name, bytes) in [
            (names.converter, "converter"),
            (PE_TOOL, "pe tool"),
            (names.texture_baker, "texture baker"),
            (names.shader_baker, "shader baker"),
            (names.hal, "hal"),
            (names.runtime, "runtime 1"),
            ("sga_157_detours.json", "[]"),
        ] {
            put(&root.join(TOOLS_DIR).join(name), bytes);
        }
        for (name, bytes) in [
            (SOURCE_EXE, "title code"),
            (SOURCE_CONFIG, "<Game><TitleId>1A2B3C4D</TitleId></Game>"),
            (SOURCE_SHADERS, "shader archive"),
            ("common.rpf", "content"),
        ] {
            put(&source.join(name), bytes);
        }
        for name in ARCHIVES {
            put(&source.join(name), format!("tiled {name}"));
        }
        Self {
            _dir: dir,
            root,
            source,
            tools: FakeTools::default(),
        }
    }

    pub(crate) fn request(&self) -> SetupRequest {
        SetupRequest::new(&self.root, &self.source)
    }

    pub(crate) fn set_up_with(
        &self,
        request: &SetupRequest,
    ) -> (Result<SetupReport>, Vec<SetupProgress>) {
        let mut events = Vec::new();
        let outcome = run_setup(request, &self.tools, &self.tools.cancel, &mut |event| {
            events.push(event)
        });
        (outcome, events)
    }

    pub(crate) fn set_up(&self) -> SetupReport {
        self.set_up_with(&self.request()).0.unwrap()
    }

    pub(crate) fn local_baker(&self) -> SetupRequest {
        let config = self.root.join("Shader Config");
        let profile = config.join("gpu profile.json");
        let tune_table = config.join("tune table.json");
        let catalog = config.join("created pipelines.bin");
        put(&profile, r#"{"switches":{"LARP_TEST_SWITCH":"7"}}"#);
        put(&tune_table, "{}");
        put(&catalog, "catalog");
        SetupRequest {
            shader_mode: ShaderMode::LocalBaker {
                profile: profile.to_str().unwrap().into(),
                tune_table: Some(tune_table),
                catalog: Some(catalog),
            },
            ..self.request()
        }
    }

    pub(crate) fn pack(&self, name: &str) -> PathBuf {
        self.root.join(PACKS_DIR).join(name)
    }

    pub(crate) fn put_baked_pack(&self, archive: &str, level: u8) {
        let source = self.source.join(archive).metadata().unwrap();
        let mut bytes = [b"NVTXP001\x01\0\0\0".as_slice(), &[0; 116], b"payload"].concat();
        let size = bytes.len() as u64;
        bytes[20] = level;
        bytes[24..32].copy_from_slice(&source.len().to_le_bytes());
        let filetime = modified_ns(&source) / 100 + 116_444_736_000_000_000;
        bytes[32..40].copy_from_slice(&filetime.to_le_bytes());
        bytes[80..88].copy_from_slice(&size.to_le_bytes());
        bytes[96..128].fill(7);
        put(&self.pack(archive).with_extension("txp"), bytes);
    }

    pub(crate) fn journal(&self) -> SetupJournal {
        SetupJournal::load(&self.root).unwrap().unwrap()
    }

    pub(crate) fn leave_an_older_shader_pack(&self) {
        self.set_up_with(&self.local_baker()).0.unwrap();
        fs::remove_dir_all(self.root.join(BAKED_CACHE_DIR)).unwrap();
        put_pack(&converter_pack_dir(&self.root), &[b"VSH4"], "older");
        let path = self.root.join(JOURNAL_FILE);
        let mut journal: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let older = serde_json::json!({
            "mode": "local-baker", "profile": "rtx5090-w2", "tune_table": null, "catalog": null,
        });
        journal["requested_shader_mode"] = older.clone();
        let shaders = &mut journal["shaders"];
        shaders["key"]["mode"] = older;
        for (part, field) in [("pack", "record_format"), ("key", "settings")] {
            let fields = shaders[part].as_object_mut().unwrap();
            fields.remove(field).unwrap();
        }
        put(&path, journal.to_string());
        self.tools.forget_calls();
    }

    pub(crate) fn published(&self) -> BTreeMap<String, Vec<u8>> {
        files_under(&self.root)
            .unwrap()
            .into_iter()
            .map(|path| (relative_name(&self.root, &path), fs::read(path).unwrap()))
            .filter(|(name, _)| {
                !name.starts_with("logs/") && !name.ends_with(".lock") && name != JOURNAL_FILE
            })
            .collect()
    }
}

#[derive(Default)]
pub(crate) struct FakeTools {
    pub(crate) calls: RefCell<Vec<(Tool, Vec<String>)>>,
    pub(crate) cancel: AtomicBool,
    pub(crate) fail_after_archives: Cell<Option<usize>>,
    pub(crate) cancel_after_archives: Cell<Option<usize>>,
    pub(crate) cancel_when_starting: Cell<Option<&'static str>>,
    pub(crate) fail_verify: Cell<bool>,
    pub(crate) fail_shader_verify: Cell<bool>,
    pub(crate) incomplete_shader_bake: Cell<bool>,
    pub(crate) older_shader_tool: Cell<bool>,
    pub(crate) write_damaged_pack: Cell<Option<&'static str>>,
}

struct Call<'a> {
    names: &'static NativeNames,
    args: &'a [String],
    say: &'a mut dyn FnMut(ToolStream, &str),
}

impl Call<'_> {
    fn value(&self, flag: &str) -> Option<&str> {
        let at = self.args.iter().position(|arg| arg == flag)?;
        self.args.get(at + 1).map(String::as_str)
    }

    fn path(&self, flag: &str) -> PathBuf {
        let path = PathBuf::from(self.value(flag).unwrap_or_else(|| panic!("missing {flag}")));
        assert!(path.is_absolute(), "{flag} {}", path.display());
        path
    }

    fn has(&self, flag: &str) -> bool {
        self.args.iter().any(|arg| arg == flag)
    }

    fn out(&mut self, line: &str) {
        (self.say)(ToolStream::Stdout, line)
    }

    fn fail(&mut self, line: &str) -> Result<ToolExit> {
        (self.say)(ToolStream::Stderr, line);
        Ok(ToolExit { code: Some(1) })
    }
}

fn done() -> Result<ToolExit> {
    Ok(ToolExit { code: Some(0) })
}

impl FakeTools {
    pub(crate) fn started(&self, action: &str) -> usize {
        self.calls
            .borrow()
            .iter()
            .filter(|(_, args)| args[0] == action)
            .count()
    }

    pub(crate) fn last(&self, tool: Tool, action: &str) -> Vec<String> {
        self.calls
            .borrow()
            .iter()
            .rev()
            .find(|(found, args)| *found == tool && args[0] == action)
            .unwrap_or_else(|| panic!("{action} was not started"))
            .1
            .clone()
    }

    pub(crate) fn forget_calls(&self) {
        self.calls.borrow_mut().clear();
    }

    fn convert(&self, call: &mut Call<'_>) -> Result<ToolExit> {
        let out = call.path("--out-dir");
        let source = call.path("--game-dir");
        let tools = call.path("--tools-dir");
        let runtime = fs::read(call.path("--runtime-dll"))?;
        if out.exists() && fs::read_dir(&out)?.next().is_some() {
            return call.fail("ERROR: output directory must be absent or empty");
        }
        call.out(&format!("[1/5] Patching and auditing {}", call.names.exe));
        let title_path = call
            .value("--title-exe")
            .map(PathBuf::from)
            .unwrap_or_else(|| source.join(SOURCE_EXE));
        let title = fs::read(title_path)?;
        let outputs: Vec<(&str, Vec<u8>)> = vec![
            (call.names.exe, [b"native ", title.as_slice()].concat()),
            (call.names.hal, fs::read(tools.join(call.names.hal))?),
            (call.names.runtime, runtime),
            (
                call.names.game_dir,
                format!("{}\n", source.display()).into(),
            ),
            ("static_byte_patches.json", b"{}".to_vec()),
        ];
        let mut hashes = serde_json::Map::new();
        for (name, bytes) in &outputs {
            put(&out.join(name), bytes);
            hashes.insert((*name).into(), sha(bytes).into());
        }
        call.out("[5/5] Writing launchers and verifying the installation");
        let manifest = serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": 1,
            "tool_versions": {"larp-convert": "0.1.0"},
            "input_sha256": {"title_exe": sha(&title)},
            "output_sha256": hashes,
            "flags": {
                "direct_boot": call.has("--direct-boot"),
                "skip_shaders": call.has("--skip-shaders"),
            },
        }))?;
        put(&out.join(call.names.manifest), &manifest);
        put(
            &out.join(call.names.manifest_sha),
            format!("{}\n", sha(&manifest)),
        );
        done()
    }

    fn verify_install(&self, call: &mut Call<'_>) -> Result<ToolExit> {
        let out = call.path("--out-dir");
        if self.fail_verify.get() {
            return call.fail(&format!(
                "ERROR: {} PE import audit differs from manifest",
                call.names.exe
            ));
        }
        NativeManifest::load_as(&out, call.names)?.check_all(&out)?;
        call.out("PASS");
        done()
    }

    fn bake_textures(&self, call: &mut Call<'_>) -> Result<ToolExit> {
        let source = call.path("--game-dir");
        let out = call.path("--out-dir");
        let force = call.args.iter().any(|arg| arg == "--force");
        let mut finished = 0;
        for path in files_under(&source)? {
            if !has_extension(&path, "ttpf") {
                continue;
            }
            let relative = relative_name(&source, &path);
            let pack = out.join(&relative).with_extension("txp");
            let partial = pack.with_extension("txp.part");
            if self.fail_after_archives.get() == Some(finished) {
                put(&partial, "half");
                return call.fail(&format!("Error: baking {relative}: disk error"));
            }
            if self.cancel_after_archives.get() == Some(finished) {
                put(&partial, "half");
                self.cancel.store(true, Ordering::Relaxed);
                return Err(SetupCancelled.into());
            }
            let wanted = format!("txp {}", sha(&fs::read(&path)?));
            let keeps_header = fs::read(&pack).is_ok_and(|found| {
                found.starts_with(b"NVTXP001")
                    && found[20].to_string() == call.value("--level").unwrap()
            });
            if !force
                && (keeps_header
                    || fs::read_to_string(&pack).is_ok_and(|found| found == wanted))
            {
                call.out(&format!("kept {relative}"));
            } else {
                put(&partial, &wanted);
                fs::rename(&partial, &pack)?;
                call.out(&format!(
                    "baked {relative} textures=1 units=1 linear_bytes=9 packed_bytes=9"
                ));
            }
            if self
                .write_damaged_pack
                .get()
                .is_some_and(|name| pack.ends_with(name))
            {
                put(&pack, "damaged");
            }
            finished += 1;
        }
        call.out("ttpf-bake PASS");
        done()
    }

    fn verify_pack(&self, call: &mut Call<'_>) -> Result<ToolExit> {
        let bytes = fs::read(call.path("--pack"))?;
        if bytes.starts_with(b"txp ") || bytes.starts_with(b"NVTXP001") {
            call.out("verify-pack PASS NVTXP001");
            done()
        } else {
            call.fail("Error: BLAKE3 mismatch")
        }
    }

    fn bake_shaders(&self, call: &mut Call<'_>) -> Result<ToolExit> {
        let out = call.path("--out");
        let profile = call.value("--profile").unwrap().to_owned();
        assert!(call.path("--rpf").is_file() && call.path("--exe").is_file());
        let bakes = self.started("bake");
        let older = self.older_shader_tool.get();
        let tag: &[u8; 4] = if older { b"VSH4" } else { b"VPC9" };
        put_pack(&out, &[tag], &format!("{profile} {bakes}"));
        for done in [1, 3] {
            (call.say)(ToolStream::Stderr, &format!("[{done}/3] shader passes"));
        }
        let baked = if self.incomplete_shader_bake.get() {
            2
        } else {
            3
        };
        put(
            &call.path("--summary-out"),
            serde_json::to_vec(&serde_json::json!({
                "record_format": (!older).then_some(BINDLESS_RECORDS),
                "profile_name": "test gpu",
                "build_digest": "b1",
                "host_profile_digest": "h1",
                "alias_build": "a1",
                "variants_attempted": 3,
                "variants_baked": baked,
                "variants_failed": 3 - baked,
                "variants_panicked": 0,
                "dropped_puts": 0,
                "pack_entries": 6,
            }))?,
        );
        done()
    }

    fn verify_shaders(&self, call: &mut Call<'_>) -> Result<ToolExit> {
        let pack = call.path("--pack");
        assert!(
            SHADER_PACK_FILES
                .iter()
                .all(|name| pack.join(name).is_file())
        );
        let misses = u64::from(self.fail_shader_verify.get());
        let report = serde_json::to_string_pretty(&serde_json::json!({
            "record_format": BINDLESS_RECORDS,
            "build_digest": "b1",
            "host_profile_digest": "h1",
            "alias_build": "a1",
            "pack_entries": 6,
            "checked_variants": 3,
            "misses": misses,
            "compiler_free": call.has("--compiler-free"),
            "passed": misses == 0,
        }))?;
        for line in report.lines() {
            call.out(line);
        }
        if misses > 0 {
            return call.fail("Error: verification failed: misses=1");
        }
        done()
    }
}

impl ToolRunner for FakeTools {
    fn run(
        &self,
        command: &ToolCommand,
        cancel: &AtomicBool,
        on_line: &mut dyn FnMut(ToolStream, &str),
    ) -> Result<ToolExit> {
        assert!(command.program.is_file(), "{}", command.program.display());
        let args: Vec<String> = command
            .args
            .iter()
            .cloned()
            .map(OsString::into_string)
            .collect::<std::result::Result<_, _>>()
            .unwrap();
        self.calls.borrow_mut().push((command.tool, args.clone()));
        if self.cancel_when_starting.get() == Some(args[0].as_str()) {
            cancel.store(true, Ordering::Relaxed);
            return Err(SetupCancelled.into());
        }
        let program = command.program.file_name().unwrap();
        let names = GENERATIONS
            .into_iter()
            .find(|names| program == command.tool.file_name(names))
            .unwrap();
        let mut call = Call {
            names,
            args: &args,
            say: on_line,
        };
        match (command.tool, args[0].as_str()) {
            (tool, "--version") => {
                call.out(&format!("{} 0.1.0", tool.file_name(names)));
                done()
            }
            (Tool::Converter, "convert") => self.convert(&mut call),
            (Tool::Converter, "verify") => self.verify_install(&mut call),
            (Tool::TextureBaker, "ttpf-bake") => self.bake_textures(&mut call),
            (Tool::TextureBaker, "verify-pack") => self.verify_pack(&mut call),
            (Tool::ShaderBaker, "bake") => self.bake_shaders(&mut call),
            (Tool::ShaderBaker, "verify") => self.verify_shaders(&mut call),
            (tool, action) => panic!("unexpected {tool:?} {action}"),
        }
    }
}
