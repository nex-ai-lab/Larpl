use super::*;
use larp_settings::lmb_config::LmbConfig;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io::{BufReader, Read, Seek, SeekFrom},
};

pub const BINDLESS_RECORDS: &str = "VPC9";
const BINDLESS_TAGS: [&[u8; 4]; 3] = [b"VPC9", b"PCA9", b"PCL9"];
const LEGACY_TAGS: [&[u8; 4]; 5] = [b"VSH3", b"VSH4", b"VPC6", b"PCA6", b"PCL6"];
const PACK_MAGIC: &[u8; 16] = b"larp packidx\0\0\0\0";
const FILE_HEADER: usize = 52;
const INDEX_ROW: usize = 52;
const INDEX_KEY: usize = 32;
const RECORD_TAG: u64 = 48 + 32;
const TUNE_SWITCH: &str = "LARP_SHADER_TUNE_JSON";
const NOT_SWITCHES: [&str; 5] = [
    "LARP_ANISO_16",
    "LARP_CACHE_DIR",
    "LARP_HDR",
    "LARP_HDR_JOIN",
    "LARP_HDR_TONEMAP",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackFormat {
    Bindless,
    Legacy,
    Unknown,
}

pub fn pack_format(dir: &Path) -> Result<PackFormat> {
    let [data, index] = SHADER_PACK_FILES.map(|name| dir.join(name));
    let index = fs::read(index)?;
    if !index.starts_with(PACK_MAGIC) {
        return Ok(PackFormat::Unknown);
    }
    let mut data = BufReader::new(fs::File::open(data)?);
    let mut legacy = false;
    for row in index
        .get(FILE_HEADER..)
        .unwrap_or_default()
        .chunks_exact(INDEX_ROW)
    {
        let offset: [u8; 8] = row[INDEX_KEY..INDEX_KEY + 8].try_into()?;
        let mut tag = [0; 4];
        let Some(at) = u64::from_le_bytes(offset).checked_add(RECORD_TAG) else {
            continue;
        };
        data.seek(SeekFrom::Start(at))?;
        if data.read_exact(&mut tag).is_err() {
            continue;
        }
        if BINDLESS_TAGS.contains(&&tag) {
            return Ok(PackFormat::Bindless);
        }
        legacy |= LEGACY_TAGS.contains(&&tag);
    }
    Ok(if legacy {
        PackFormat::Legacy
    } else {
        PackFormat::Unknown
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderSettings {
    pub hdr: bool,
    pub aniso16: bool,
    #[serde(default)]
    pub switches: BTreeMap<String, String>,
}

impl Default for ShaderSettings {
    fn default() -> Self {
        Self {
            hdr: false,
            aniso16: true,
            switches: BTreeMap::new(),
        }
    }
}

fn is_off(value: &str) -> bool {
    ["0", "off", "false", "no"]
        .iter()
        .any(|off| value.trim().eq_ignore_ascii_case(off))
}

impl ShaderSettings {
    pub fn of(cfg: &LmbConfig) -> Self {
        let mut switches = BTreeMap::new();
        for (key, value) in &cfg.overrides {
            let key = key.trim().to_ascii_uppercase();
            if !key.starts_with("LARP_")
                || larp_settings::lmb_config::is_retired_ownership_override(&key)
            {
                continue;
            }
            if value.is_empty() {
                switches.remove(&key);
            } else {
                switches.insert(key, value.clone());
            }
        }
        let set = |key: &str| switches.get(key).map(String::as_str);
        let output = set("LARP_HDR").map_or(cfg.display.hdr, |value| value.trim() == "1");
        let tonemap = set("LARP_HDR_TONEMAP").unwrap_or(&cfg.display.hdr_tonemap);
        let joined = set("LARP_HDR_JOIN").is_none_or(|value| value.trim() != "0");
        let hdr = output && joined && !tonemap.trim().eq_ignore_ascii_case("off");
        let aniso16 = set("LARP_ANISO_16").map_or(cfg.graphics.aniso_16, |value| !is_off(value));
        switches.retain(|key, _| !NOT_SWITCHES.contains(&key.as_str()));
        Self {
            hdr,
            aniso16,
            switches,
        }
    }

    pub(crate) fn names_a_tune_table(&self) -> bool {
        self.switches.contains_key(TUNE_SWITCH)
    }

    pub(crate) fn arguments(&self) -> impl Iterator<Item = String> {
        let flags = [(self.hdr, "--hdr"), (!self.aniso16, "--no-aniso16")];
        flags
            .into_iter()
            .filter(|(given, _)| *given)
            .map(|(_, flag)| flag.to_owned())
            .chain(
                self.switches
                    .iter()
                    .flat_map(|(key, value)| ["--switch".to_owned(), format!("{key}={value}")]),
            )
    }
}

fn remove_pack(dir: &Path) -> Result<()> {
    for name in SHADER_PACK_FILES {
        let path = dir.join(name);
        fs::remove_file(&path).with_context(|| format!("Cannot remove {}", path.display()))?;
    }
    Ok(())
}

fn needs_retiring(root: &Path) -> bool {
    has_native_exe(root)
        && (pack_format(&converter_pack_dir(root)).is_ok_and(|format| format == PackFormat::Legacy)
            || SetupJournal::load(root)
                .is_ok_and(|journal| journal.is_some_and(|journal| journal.has_legacy_pack())))
}

pub(crate) fn retire_legacy_shaders_locked(root: &Path) -> Result<bool> {
    if !needs_retiring(root) {
        return Ok(false);
    }
    let journal = SetupJournal::load(root)?;
    if journal
        .as_ref()
        .is_some_and(|journal| journal.pending.is_some())
    {
        return Ok(false);
    }
    let dir = converter_pack_dir(root);
    if pack_format(&dir).is_ok_and(|format| format == PackFormat::Legacy) {
        remove_pack(&dir)?;
    }
    if let Some(mut journal) = journal
        && journal.has_legacy_pack()
    {
        journal.shaders = Some(ShaderRecord::RuntimeCompiler);
        journal.requested_shader_mode = ShaderMode::RuntimeCompiler;
        journal.save(root)?;
    }
    Ok(true)
}

pub fn retire_legacy_shaders(root: &Path) -> Result<bool> {
    if !needs_retiring(root) || discover::launch_target(root) == discover::LaunchTarget::Hosted {
        return Ok(false);
    }
    let _start = lock(root, START_LOCK)?;
    launch::ensure_idle(root)?;
    retire_legacy_shaders_locked(root)
}
