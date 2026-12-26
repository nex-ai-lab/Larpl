use super::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const PACKS_DIR: &str = "packs";
pub const TOOLS_DIR: &str = "tools";
pub const RELEASE_MANIFEST: &str = "release-manifest.json";
pub const SHADER_EPOCH_FIELD: &str = "shader_cache_epoch";

pub(crate) fn conversion_dll(root: &Path, name: &str) -> PathBuf {
    let staged = root.join(TOOLS_DIR).join(name);
    let legacy = root.join(name);
    if !staged.is_file() && legacy.is_file() {
        return legacy;
    }
    staged
}

pub(crate) fn shader_epoch(root: &Path) -> Option<String> {
    let raw = read(&root.join(RELEASE_MANIFEST), 4 << 20).ok()?;
    let manifest: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    manifest[SHADER_EPOCH_FIELD].as_str().map(str::to_owned)
}
pub const CACHE_DIR: &str = "cache";
pub const BAKED_CACHE_DIR: &str = "cache/baked";
pub const SHADER_PACK_DIR: &str = "shaders";
pub const SHADER_PACK_FILES: [&str; 2] = ["shaders.data", "shaders.index"];
pub const DIRECT_STORAGE_DLLS: [&str; 2] = ["dstorage.dll", "dstoragecore.dll"];
pub const AGILITY_DLL: &str = "D3D12/D3D12Core.dll";
pub const PE_TOOL: &str = "scarlett-gut.exe";
pub const DETOURS_MANIFEST: &str = "sga_157_detours.json";
pub const SOURCE_EXE: &str = "scarlett.exe";
pub const RETAIL_SOURCE_EXE: &str = "game_scarlett_master.exe";
pub const SOURCE_CONFIG: &str = "MicrosoftGame.config";
pub const SOURCE_SHADERS: &str = "shaders.rpf";
const SOURCE_EXE_MISSING: &str = "game_scarlett_master.exe (or scarlett.exe)";
const CONTENT_ARCHIVES: &str = "content archives (.rpf)";
const TEXTURE_ARCHIVES: &str = "texture archives (.ttpf)";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceIncomplete {
    pub dir: PathBuf,
    pub missing: Vec<&'static str>,
}

impl std::fmt::Display for SourceIncomplete {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.missing.is_empty() {
            write!(
                f,
                "The source game folder is not at {}. Reconnect the drive or choose the folder again.",
                self.dir.display()
            )
        } else {
            write!(
                f,
                "The source game folder {} is missing {}. Repair the game files or choose another folder.",
                self.dir.display(),
                self.missing.join(", ")
            )
        }
    }
}

impl std::error::Error for SourceIncomplete {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureArchive {
    pub relative: String,
    pub bytes: u64,
    pub modified_ns: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceTitle {
    pub dir: PathBuf,
    pub exe: PathBuf,
    pub shaders: PathBuf,
    pub content_archives: usize,
    pub texture_archives: Vec<TextureArchive>,
    pub texture_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceFiles {
    pub dir: PathBuf,
    pub exe: PathBuf,
    pub shaders: PathBuf,
}

pub(crate) fn plain_directory(path: &Path) -> std::io::Result<PathBuf> {
    let path = path.canonicalize()?;
    #[cfg(windows)]
    let path = crate::launch_path(path);
    Ok(path)
}

fn entry_named(dir: &Path, name: &str, want_dir: bool) -> Option<PathBuf> {
    let exact = dir.join(name);
    if if want_dir {
        exact.is_dir()
    } else {
        exact.is_file()
    } {
        return Some(exact);
    }
    fs::read_dir(dir)
        .ok()?
        .flatten()
        .find(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|found| found.eq_ignore_ascii_case(name))
        })
        .map(|entry| entry.path())
        .filter(|path| {
            if want_dir {
                path.is_dir()
            } else {
                path.is_file()
            }
        })
}

fn file_named(dir: &Path, name: &str) -> Option<PathBuf> {
    entry_named(dir, name, false)
}

fn dir_named(dir: &Path, name: &str) -> Option<PathBuf> {
    entry_named(dir, name, true)
}

fn resolve_manifest_exe_path(dir: &Path, raw: &str) -> Option<PathBuf> {
    let normalized = raw.trim().replace('\\', "/");
    if normalized.is_empty() || normalized.starts_with('/') || normalized.contains(':') {
        return None;
    }
    let parts: Vec<&str> = normalized
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if parts.is_empty() || parts.iter().any(|part| *part == "..") {
        return None;
    }
    let mut current = dir.to_path_buf();
    for segment in &parts[..parts.len() - 1] {
        current = dir_named(&current, segment)?;
    }
    file_named(&current, parts[parts.len() - 1])
}

fn manifest_source_exe(dir: &Path, config: &Path) -> Option<PathBuf> {
    let raw = read(config, 256 << 10).ok()?;
    let text = String::from_utf8_lossy(&raw);
    static COMMENTS: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?s)<!--.*?(?:-->|$)").unwrap());
    static EXE_NAME: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r#"(?i)<Executable\b[^>]*\bName\s*=\s*["']([^"']+\.exe)["']"#).unwrap()
    });
    let stripped = COMMENTS.replace_all(&text, "");
    for cap in EXE_NAME.captures_iter(&stripped) {
        if let Some(found) = resolve_manifest_exe_path(dir, &cap[1]) {
            return Some(found);
        }
    }
    None
}

fn find_source_exe(dir: &Path, config: Option<&Path>) -> Option<PathBuf> {
    file_named(dir, RETAIL_SOURCE_EXE)
        .or_else(|| file_named(dir, SOURCE_EXE))
        .or_else(|| config.and_then(|cfg| manifest_source_exe(dir, cfg)))
}

fn source_files_in(resolved: &Path) -> std::result::Result<SourceFiles, Vec<&'static str>> {
    let config = file_named(resolved, SOURCE_CONFIG);
    let exe = find_source_exe(resolved, config.as_deref());
    let shaders = file_named(resolved, SOURCE_SHADERS);
    match (exe, config, shaders) {
        (Some(exe), Some(_), Some(shaders)) => Ok(SourceFiles {
            dir: resolved.to_path_buf(),
            exe,
            shaders,
        }),
        (exe, config, shaders) => Err([
            (exe.is_none(), SOURCE_EXE_MISSING),
            (config.is_none(), SOURCE_CONFIG),
            (shaders.is_none(), SOURCE_SHADERS),
        ]
        .into_iter()
        .filter_map(|(absent, name)| absent.then_some(name))
        .collect()),
    }
}

fn wrapped_source_files(resolved: &Path) -> Option<SourceFiles> {
    let mut children: Vec<PathBuf> = fs::read_dir(resolved)
        .ok()?
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|ft| ft.is_dir()))
        .map(|entry| entry.path())
        .collect();
    children.sort();
    let mut matches: Vec<SourceFiles> = children
        .into_iter()
        .filter_map(|child| plain_directory(&child).ok())
        .filter_map(|child| source_files_in(&child).ok())
        .collect();
    if matches.len() == 1 {
        return matches.pop();
    }
    let preferred: Vec<SourceFiles> = matches
        .into_iter()
        .filter(|found| {
            found
                .dir
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case("Content"))
        })
        .collect();
    if preferred.len() == 1 {
        return preferred.into_iter().next();
    }
    None
}

pub fn source_files(dir: &Path) -> std::result::Result<SourceFiles, SourceIncomplete> {
    let incomplete = |missing| SourceIncomplete {
        dir: dir.to_path_buf(),
        missing,
    };
    let resolved = plain_directory(dir)
        .ok()
        .filter(|path| dir.is_absolute() && path.is_dir())
        .ok_or_else(|| incomplete(Vec::new()))?;
    match source_files_in(&resolved) {
        Ok(files) => Ok(files),
        Err(missing) => wrapped_source_files(&resolved).ok_or_else(|| incomplete(missing)),
    }
}

pub(crate) fn modified_ns(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .and_then(|age| u64::try_from(age.as_nanos()).ok())
        .unwrap_or(0)
}

pub(crate) fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension()
        .is_some_and(|found| found.eq_ignore_ascii_case(extension))
}

pub(crate) fn files_under(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut pending = vec![dir.to_path_buf()];
    let mut files = Vec::new();
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                pending.push(entry.path());
            } else {
                files.push(entry.path());
            }
        }
    }
    files.sort();
    Ok(files)
}

pub(crate) fn relative_name(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

pub fn inspect_source(dir: &Path) -> Result<SourceTitle> {
    let source = source_files(dir)?;
    let files = files_under(&source.dir)
        .with_context(|| format!("Cannot list the source game folder {}", dir.display()))?;
    let content_archives = files
        .iter()
        .filter(|path| has_extension(path, "rpf") && **path != source.shaders)
        .count();
    let texture_archives = files
        .iter()
        .filter(|path| has_extension(path, "ttpf"))
        .map(|path| {
            let meta = path.metadata()?;
            Ok(TextureArchive {
                relative: relative_name(&source.dir, path),
                bytes: meta.len(),
                modified_ns: modified_ns(&meta),
            })
        })
        .collect::<std::io::Result<Vec<_>>>()
        .context("Cannot read a texture archive in the source game folder")?;
    let missing: Vec<_> = [
        (content_archives == 0, CONTENT_ARCHIVES),
        (texture_archives.is_empty(), TEXTURE_ARCHIVES),
    ]
    .into_iter()
    .filter_map(|(absent, name)| absent.then_some(name))
    .collect();
    if !missing.is_empty() {
        return Err(SourceIncomplete {
            dir: dir.to_path_buf(),
            missing,
        }
        .into());
    }
    Ok(SourceTitle {
        texture_bytes: texture_archives.iter().map(|archive| archive.bytes).sum(),
        dir: source.dir,
        exe: source.exe,
        shaders: source.shaders,
        content_archives,
        texture_archives,
    })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackInventory {
    pub packs: Vec<PathBuf>,
    pub bytes: u64,
}

pub(crate) fn files_in_packs(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    match files_under(&root.join(PACKS_DIR)) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        files => files,
    }
}

pub fn texture_packs(root: &Path) -> std::io::Result<PackInventory> {
    let packs: Vec<_> = files_in_packs(root)?
        .into_iter()
        .filter(|path| has_extension(path, "txp") && path.is_file())
        .collect();
    Ok(PackInventory {
        bytes: packs
            .iter()
            .filter_map(|path| path.metadata().ok())
            .map(|meta| meta.len())
            .sum(),
        packs,
    })
}

impl TextureArchive {
    pub(super) fn pack_name(&self) -> String {
        Path::new(&self.relative)
            .with_extension("txp")
            .to_string_lossy()
            .replace('\\', "/")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureProgress {
    pub count: usize,
    pub bytes: u64,
    pub complete: bool,
    pub sealed: bool,
}

pub fn texture_progress(
    root: &Path,
    title: &SourceTitle,
    journal: Option<&SetupJournal>,
) -> TextureProgress {
    let pack_dir = root.join(PACKS_DIR);
    let record = journal.map(|journal| &journal.textures);
    let (mut count, mut bytes, mut recorded, mut current) = (0, 0, 0, 0);
    let mut names = std::collections::HashSet::new();
    for archive in &title.texture_archives {
        let name = archive.pack_name();
        if !names.insert(name.to_ascii_lowercase()) {
            continue;
        }
        let path = pack_dir.join(&name);
        let is_recorded = record
            .and_then(|record| record.verified.get(&name))
            .is_some_and(|stamp| stamp.matches_file(&path));
        let is_current = super::pack_header::current_pack(&pack_dir, archive).is_some();
        recorded += usize::from(is_recorded);
        current += usize::from(is_current);
        if is_recorded || is_current {
            count += 1;
            bytes += path.metadata().map_or(0, |meta| meta.len());
        }
    }
    let expected = title.texture_archives.len();
    let finished = record
        .and_then(|record| record.finished.as_ref())
        .is_some_and(|key| {
            key.source_dir == title.dir
                && key.archive_count == expected
                && key.archives_sha256 == super::steps::archives_sha256(&title.texture_archives)
        });
    let all_recorded = expected > 0 && recorded == expected;
    let all_current = expected > 0 && current == expected;
    TextureProgress {
        count,
        bytes,
        complete: all_current || (all_recorded && finished),
        sealed: all_recorded,
    }
}

pub fn has_direct_storage(root: &Path) -> bool {
    DIRECT_STORAGE_DLLS
        .into_iter()
        .all(|name| root.join(name).is_file())
}

pub fn shader_pack_dir(root: &Path) -> PathBuf {
    root.join(BAKED_CACHE_DIR).join(SHADER_PACK_DIR)
}

pub fn converter_pack_dir(root: &Path) -> PathBuf {
    root.join(CACHE_DIR).join(SHADER_PACK_DIR)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeLayout {
    pub root: PathBuf,
    pub missing: Vec<&'static str>,
    pub direct_storage: bool,
    pub agility: bool,
    pub textures: PackInventory,
    pub missing_tools: Vec<&'static str>,
    pub shader_baker: bool,
}

impl NativeLayout {
    pub fn is_converted(&self) -> bool {
        self.missing.is_empty()
    }

    pub fn can_convert(&self) -> bool {
        self.missing_tools.is_empty()
    }
}

pub fn inspect_layout(root: &Path) -> NativeLayout {
    let absent = |dir: PathBuf, names: &[&'static str]| -> Vec<&'static str> {
        names
            .iter()
            .copied()
            .filter(|name| !dir.join(name).is_file())
            .collect()
    };
    let tools = root.join(TOOLS_DIR);
    let shipped = NativeNames::of_tools(&tools);
    let mut missing_tools = absent(
        tools.clone(),
        &[shipped.converter, PE_TOOL, shipped.texture_baker],
    );
    missing_tools.extend(
        [shipped.hal, shipped.runtime]
            .into_iter()
            .filter(|name| !conversion_dll(root, name).is_file()),
    );
    if root.join(RELEASE_MANIFEST).is_file() && !tools.join(DETOURS_MANIFEST).is_file() {
        missing_tools.push(DETOURS_MANIFEST);
    }
    NativeLayout {
        root: root.to_path_buf(),
        missing: absent(
            root.to_path_buf(),
            &NativeNames::of_install(root).install_files(),
        ),
        direct_storage: has_direct_storage(root),
        agility: root.join(AGILITY_DLL).is_file(),
        textures: texture_packs(root).unwrap_or_default(),
        missing_tools,
        shader_baker: tools.join(shipped.shader_baker).is_file(),
    }
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let hash = || -> std::io::Result<String> {
        let mut file = fs::File::open(path)?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    hash().with_context(|| format!("Cannot read {}", path.display()))
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct NativeManifest {
    pub schema_version: u32,
    #[serde(default)]
    pub input_sha256: BTreeMap<String, String>,
    pub output_sha256: BTreeMap<String, String>,
    pub flags: NativeManifestFlags,
    #[serde(skip)]
    pub names: &'static NativeNames,
}

#[derive(Clone, Debug, Default, serde::Deserialize)]
pub struct NativeManifestFlags {
    #[serde(default)]
    pub direct_boot: bool,
    #[serde(default)]
    pub skip_shaders: bool,
}

pub(super) fn is_published_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['\\', ':'])
        && Path::new(name)
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
}

impl NativeManifest {
    pub fn load(root: &Path) -> Result<Self> {
        Self::load_as(root, NativeNames::of_install(root))
    }

    pub fn load_as(root: &Path, names: &'static NativeNames) -> Result<Self> {
        let (manifest_file, manifest_sha_file) = (names.manifest, names.manifest_sha);
        let open =
            |name: &str| fs::read(root.join(name)).with_context(|| format!("Cannot read {name}"));
        let bytes = open(manifest_file)?;
        let recorded = open(manifest_sha_file)?;
        ensure!(
            String::from_utf8_lossy(&recorded)
                .split_whitespace()
                .next()
                .is_some_and(
                    |sha| sha.eq_ignore_ascii_case(&format!("{:x}", Sha256::digest(&bytes)))
                ),
            "{manifest_file} does not match {manifest_sha_file}"
        );
        let mut manifest: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("Cannot understand {manifest_file}"))?;
        manifest.names = names;
        ensure!(
            manifest.schema_version == 1,
            "{manifest_file} uses unsupported schema {}",
            manifest.schema_version
        );
        ensure!(
            manifest.flags.direct_boot,
            "{manifest_file} is not for a direct launch installation"
        );
        ensure!(
            [names.exe, names.hal, names.runtime]
                .into_iter()
                .all(|name| manifest.output_sha256.contains_key(name))
                && manifest
                    .output_sha256
                    .keys()
                    .all(|name| is_published_name(name)),
            "{manifest_file} has an invalid file list"
        );
        Ok(manifest)
    }

    pub fn check_file(&self, root: &Path, name: &str) -> Result<()> {
        let expected = self
            .output_sha256
            .get(name)
            .with_context(|| format!("{} does not list {name}", self.names.manifest))?;
        ensure!(
            sha256_file(&root.join(name))? == *expected,
            "{name} was changed after setup"
        );
        Ok(())
    }

    pub fn runtime_sha256(&self) -> Option<&String> {
        self.output_sha256.get(self.names.runtime)
    }

    pub fn check_all(&self, root: &Path) -> Result<()> {
        self.output_sha256
            .keys()
            .try_for_each(|name| self.check_file(root, name))
    }
}
