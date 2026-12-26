use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use larp_gpu::shader_cache::pc::{PC_ALIAS_MAGIC, PC_LINK_MAGIC, PC_SHADER_MAGIC};
use serde::Serialize;

pub const FORMAT: &str = match std::str::from_utf8(PC_SHADER_MAGIC) {
    Ok(format) => format,
    Err(_) => panic!("the shader record format is not text"),
};
pub const PACK_FILES: [&str; 2] = ["shaders.data", "shaders.index"];
const LEGACY: &[u8; 4] = b"VSH4";
const FILE_HEADER: usize = 52;
const INDEX_RECORD: usize = 52;
const DATA_RECORD_HEADER: usize = 48;
const RECORD_TAG: usize = 32;
const FEATURE_POLICY_AT: usize = 168;
const REMOVED: u32 = u32::MAX;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct RecordCounts {
    pub shaders: usize,
    pub aliases: usize,
    pub links: usize,
    pub legacy: usize,
    pub unknown: usize,
    pub other_feature_policy: usize,
}

impl RecordCounts {
    pub fn total(&self) -> usize {
        self.shaders + self.aliases + self.links + self.legacy + self.unknown
    }

    pub fn clean(&self) -> bool {
        self.shaders > 0
            && self.links > 0
            && self.shaders == self.aliases
            && [self.legacy, self.unknown, self.other_feature_policy] == [0; 3]
    }
}

pub fn pack_dir(path: &Path) -> PathBuf {
    let names_a_file = path.file_name().is_some_and(|name| PACK_FILES.iter().any(|file| name == *file));
    match path.parent() {
        Some(parent) if names_a_file => parent.to_path_buf(),
        _ => path.to_path_buf(),
    }
}

pub fn count(dir: &Path, feature: u64) -> Result<RecordCounts> {
    let [data, index] = PACK_FILES.map(|name| {
        let path = dir.join(name);
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
    });
    count_in(&data?, &index?, feature)
}

fn count_in(data: &[u8], index: &[u8], feature: u64) -> Result<RecordCounts> {
    let rows = index.get(FILE_HEADER..).context("the pack index has no header")?;
    ensure!(rows.len().is_multiple_of(INDEX_RECORD), "the pack index is cut off");
    let mut live: BTreeMap<&[u8], Option<(usize, usize)>> = BTreeMap::new();
    for row in rows.chunks_exact(INDEX_RECORD) {
        let (key, place) = row.split_at(32);
        let (offset, length) = (u64::from_le_bytes(place[..8].try_into()?), u32::from_le_bytes(place[8..12].try_into()?));
        live.insert(key, (length != REMOVED).then_some((usize::try_from(offset)?, length as usize)));
    }
    let mut counts = RecordCounts::default();
    for (offset, length) in live.into_values().flatten() {
        let start = offset + DATA_RECORD_HEADER;
        let record = data.get(start..start + length).context("the pack index names a record past the end")?;
        match record.get(RECORD_TAG..).and_then(<[u8]>::first_chunk) {
            Some(PC_SHADER_MAGIC) => counts.shaders += 1,
            Some(PC_ALIAS_MAGIC) => counts.aliases += 1,
            Some(PC_LINK_MAGIC) => counts.links += 1,
            Some(LEGACY) => counts.legacy += 1,
            _ => counts.unknown += 1,
        }
        let policy = record.get(FEATURE_POLICY_AT..FEATURE_POLICY_AT + 8);
        counts.other_feature_policy += usize::from(policy != Some(&feature.to_le_bytes()[..]));
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(records: &[(u8, &[u8; 4], u64)]) -> (Vec<u8>, Vec<u8>) {
        let (mut data, mut index) = (vec![0; FILE_HEADER], vec![0; FILE_HEADER]);
        for &(key, magic, feature) in records {
            let mut record = vec![0; FEATURE_POLICY_AT + 8];
            record[RECORD_TAG..RECORD_TAG + 4].copy_from_slice(magic);
            record[FEATURE_POLICY_AT..].copy_from_slice(&feature.to_le_bytes());
            index.extend([key; 32]);
            index.extend((data.len() as u64).to_le_bytes());
            index.extend((record.len() as u32).to_le_bytes());
            index.extend([0; 8]);
            data.extend([0; DATA_RECORD_HEADER]);
            data.extend(record);
        }
        (data, index)
    }

    #[test]
    fn a_bindless_pack_is_clean_and_each_bad_record_is_not() {
        let good: [(u8, &[u8; 4], u64); 3] = [(1, PC_SHADER_MAGIC, 9), (2, PC_ALIAS_MAGIC, 9), (3, PC_LINK_MAGIC, 9)];
        let (data, index) = pack(&good);
        let counts = count_in(&data, &index, 9).unwrap();
        assert_eq!(counts, RecordCounts { shaders: 1, aliases: 1, links: 1, ..Default::default() });
        assert!(counts.clean());
        for bad in [(4, b"VSH4", 9), (4, b"VPC6", 9), (4, b"ZZZZ", 9), (4, PC_LINK_MAGIC, 8), (4, PC_SHADER_MAGIC, 9)] {
            let (data, index) = pack(&[&good[..], &[bad]].concat());
            assert!(!count_in(&data, &index, 9).unwrap().clean(), "{bad:?}");
        }
        assert!(!RecordCounts::default().clean());
    }

    #[test]
    fn a_later_row_replaces_an_earlier_one() {
        let (data, mut index) = pack(&[(1, b"VSH4", 9), (1, PC_SHADER_MAGIC, 9)]);
        assert_eq!(count_in(&data, &index, 9).unwrap(), RecordCounts { shaders: 1, ..Default::default() });
        let last = index.len() - INDEX_RECORD + 40;
        index[last..last + 4].copy_from_slice(&REMOVED.to_le_bytes());
        assert_eq!(count_in(&data, &index, 9).unwrap(), RecordCounts::default());
    }

    #[test]
    fn a_cut_off_pack_is_an_error() {
        let (data, index) = pack(&[(1, PC_SHADER_MAGIC, 9)]);
        assert!(count_in(&data[..data.len() - 1], &index, 9).is_err());
        assert!(count_in(&data, &index[..index.len() - 1], 9).is_err());
        assert!(count_in(&data, &[], 9).is_err());
    }

    #[test]
    fn a_pack_is_named_by_its_folder_or_either_file() {
        let dir = Path::new("cache").join("shaders");
        assert_eq!(pack_dir(&dir), dir);
        assert_eq!(pack_dir(&dir.join("shaders.index")), dir);
        assert_eq!(pack_dir(&dir.join("shaders.data")), dir);
    }
}
