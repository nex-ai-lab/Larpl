use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const JOURNAL_FILE: &str = "moonshot-setup.json";
const SCHEMA: u32 = 1;
const JOURNAL_LIMIT: u64 = 16 << 20;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "kebab-case")]
pub enum ShaderMode {
    #[default]
    RuntimeCompiler,
    LocalBaker {
        profile: String,
        #[serde(default)]
        tune_table: Option<PathBuf>,
        #[serde(default)]
        catalog: Option<PathBuf>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRecord {
    pub dir: PathBuf,
    pub exe_bytes: u64,
    pub exe_modified_ns: u64,
    pub exe_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversionRecord {
    pub source_dir: PathBuf,
    pub source_exe_sha256: String,
    #[serde(default)]
    pub runtime_variant: RuntimeVariant,
    pub runtime_sha256: String,
    pub tool_sha256: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackStamp {
    pub bytes: u64,
    pub modified_ns: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header_sha256: Option<String>,
}

impl PackStamp {
    pub(super) const HEADER_BYTES: usize = 128;

    pub(super) fn from_header(meta: &fs::Metadata, header: &[u8]) -> Self {
        Self {
            bytes: meta.len(),
            modified_ns: modified_ns(meta),
            header_sha256: Some(digest(header)),
        }
    }

    pub(super) fn read(path: &Path) -> Result<Self> {
        let file = fs::File::open(path)?;
        let meta = file.metadata()?;
        let mut header = Vec::with_capacity(Self::HEADER_BYTES);
        file.take(Self::HEADER_BYTES as u64)
            .read_to_end(&mut header)?;
        Ok(Self::from_header(&meta, &header))
    }

    pub(super) fn matches_file(&self, path: &Path) -> bool {
        self.bytes > 0
            && self.modified_ns > 0
            && path.symlink_metadata().is_ok_and(|meta| {
                meta.is_file() && meta.len() == self.bytes && modified_ns(&meta) == self.modified_ns
            })
            && (self.header_sha256.is_none() || Self::read(path).is_ok_and(|stamp| stamp == *self))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureKey {
    pub source_dir: PathBuf,
    pub archives_sha256: String,
    pub archive_count: usize,
    pub level: u8,
    pub baker_sha256: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureRecord {
    #[serde(default)]
    pub finished: Option<TextureKey>,
    #[serde(default)]
    pub verified: BTreeMap<String, PackStamp>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderKey {
    #[serde(default)]
    pub cache_epoch: Option<String>,
    pub mode: ShaderMode,
    pub source_dir: PathBuf,
    pub source_exe_sha256: String,
    pub shaders_bytes: u64,
    pub shaders_modified_ns: u64,
    pub runtime_sha256: String,
    pub baker_sha256: String,
    pub input_sha256: BTreeMap<String, String>,
    #[serde(default)]
    pub settings: ShaderSettings,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderPackIdentity {
    #[serde(default)]
    pub record_format: Option<String>,
    pub profile_name: String,
    pub build_digest: String,
    pub host_profile_digest: String,
    pub alias_build: String,
    pub pack_entries: u64,
    pub data_bytes: u64,
    pub data_sha256: String,
    pub index_sha256: String,
}

impl ShaderPackIdentity {
    pub fn is_bindless(&self) -> bool {
        self.record_format.as_deref() == Some(BINDLESS_RECORDS)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "kebab-case")]
pub enum ShaderRecord {
    RuntimeCompiler,
    LocalPack {
        key: ShaderKey,
        pack: ShaderPackIdentity,
        #[serde(default)]
        switches: BTreeMap<String, String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingFile {
    pub name: String,
    pub replaces: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingPublish {
    pub staging: String,
    pub target: String,
    pub files: Vec<PendingFile>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupJournal {
    pub schema_version: u32,
    #[serde(default)]
    pub requested_shader_mode: ShaderMode,
    #[serde(default)]
    pub source: Option<SourceRecord>,
    #[serde(default)]
    pub tool_versions: BTreeMap<String, String>,
    #[serde(default)]
    pub conversion: Option<ConversionRecord>,
    #[serde(default)]
    pub textures: TextureRecord,
    #[serde(default)]
    pub shaders: Option<ShaderRecord>,
    #[serde(default)]
    pub pending: Option<PendingPublish>,
    /// When executable and shader preparation completed.
    #[serde(default)]
    pub completed_unix: Option<i64>,
}

impl SetupJournal {
    pub(crate) fn has_legacy_pack(&self) -> bool {
        matches!(&self.shaders, Some(ShaderRecord::LocalPack { pack, .. }) if !pack.is_bindless())
    }

    pub fn load(root: &Path) -> Result<Option<Self>> {
        let path = root.join(JOURNAL_FILE);
        if !path.try_exists()? {
            return Ok(None);
        }
        let journal: Self = serde_json::from_slice(&read(&path, JOURNAL_LIMIT)?)
            .with_context(|| format!("Cannot understand {JOURNAL_FILE}"))?;
        ensure!(
            journal.schema_version == SCHEMA,
            "{JOURNAL_FILE} uses unsupported schema {}",
            journal.schema_version
        );
        Ok(Some(journal))
    }

    pub(crate) fn save(&mut self, root: &Path) -> Result<()> {
        self.schema_version = SCHEMA;
        atomic(
            &root.join(JOURNAL_FILE),
            &serde_json::to_vec_pretty(self).context("Cannot write the setup journal")?,
        )
        .with_context(|| format!("Cannot save {JOURNAL_FILE}"))
    }
}
