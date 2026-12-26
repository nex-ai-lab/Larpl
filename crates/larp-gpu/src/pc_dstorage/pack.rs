//! Validate index structure at boot. The baker verifies the combined payload/index digest.
use super::{GDEFLATE, MAX};
use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom},
    os::windows::fs::OpenOptionsExt,
    path::Path,
};
pub(super) const MEM: [u8; 8] = *b"NVDS1\0\0\0";
#[derive(Copy, Clone)]
pub(super) struct Entry {
    pub offset: u64,
    pub stored: u32,
    pub decoded: u32,
    pub codec: u8,
}
pub(super) struct Index {
    _guard: File,
    pub entries: HashMap<[u8; 48], Entry>,
}
const BLOCK: usize = 4096;
struct Aligned {
    bytes: Vec<u8>,
    start: usize,
    len: usize,
}
impl Aligned {
    fn read(file: &mut File, at: u64, len: usize) -> Option<Self> {
        let skip = at as usize % BLOCK;
        let span = skip.checked_add(len)?;
        let count = span.checked_next_multiple_of(BLOCK)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(count + BLOCK).ok()?;
        bytes.resize(count + BLOCK, 0u8);
        let base = bytes.as_ptr().align_offset(BLOCK);
        file.seek(SeekFrom::Start(at - skip as u64)).ok()?;
        // A short final sector is legal. Never retry at an unaligned EOF.
        if file.read(&mut bytes[base..base + count]).ok()? < span {
            return None;
        }
        Some(Self {
            bytes,
            start: base + skip,
            len,
        })
    }
    fn data(&self) -> &[u8] {
        &self.bytes[self.start..self.start + self.len]
    }
}
pub(crate) fn probe(path: &Path) -> Option<(File, [u8; 64])> {
    let mut file = open(path)?;
    let header = Aligned::read(&mut file, 0, 64)?.data().try_into().ok()?;
    Some((file, header))
}
pub(crate) fn read_unbuffered(
    path: &Path,
    head: usize,
    tail: impl FnOnce(&[u8], u64) -> Result<(u64, usize), &'static str>,
) -> Result<(Vec<u8>, Vec<u8>), &'static str> {
    let mut file = open(path).ok_or("cannot open the pack")?;
    let len = file.metadata().map_err(|_| "cannot size the pack")?.len();
    let first = Aligned::read(&mut file, 0, head)
        .ok_or("a short pack header")?
        .data()
        .to_vec();
    let (at, n) = tail(&first, len)?;
    let rest = Aligned::read(&mut file, at, n)
        .ok_or("a short pack index")?
        .data()
        .to_vec();
    drop(file);
    Ok((first, rest))
}
/// Feeds `[0, len)` of the file to `each` in order, through one aligned buffer of
/// `chunk` bytes, and closes the handle before it returns.
pub(crate) fn stream_unbuffered(
    path: &Path,
    len: u64,
    chunk: usize,
    mut each: impl FnMut(u64, &[u8]),
) -> Result<(), &'static str> {
    let chunk = chunk.max(BLOCK).next_multiple_of(BLOCK);
    let mut file = open(path).ok_or("cannot open the pack")?;
    if file.metadata().map_err(|_| "cannot size the pack")?.len() != len {
        return Err("the pack's length is not its header's");
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(chunk + BLOCK).map_err(|_| "no memory for the read buffer")?;
    bytes.resize(chunk + BLOCK, 0u8);
    let base = bytes.as_ptr().align_offset(BLOCK);
    let buffer = &mut bytes[base..base + chunk];
    let mut at = 0u64;
    while at < len {
        let want = ((len - at).min(chunk as u64) as usize).next_multiple_of(BLOCK);
        let mut got = 0;
        while got < want && got % BLOCK == 0 {
            match file.read(&mut buffer[got..want]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(_) => return Err("a pack read failed"),
            }
        }
        let have = (got as u64).min(len - at) as usize;
        if have < want.min((len - at) as usize) {
            return Err("a short pack read");
        }
        each(at, &buffer[..have]);
        at += have as u64;
    }
    drop(file);
    Ok(())
}
fn open(path: &Path) -> Option<File> {
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    OpenOptions::new()
        .read(true)
        .share_mode(1)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path)
        .ok()
}
impl Index {
    pub fn load(path: &Path) -> Option<Self> {
        let (file, h) = probe(path)?;
        if h[..8] != MEM {
            return None;
        }
        let num = u64::from_le_bytes(h[8..16].try_into().ok()?);
        let end = u64::from_le_bytes(h[16..24].try_into().ok()?);
        let len = u64::from_le_bytes(h[24..32].try_into().ok()?);
        if num == 0 || len > 512 << 20 || num.checked_mul(64)? != len || end <= 64 {
            return None;
        }
        if file.metadata().ok()?.len() != end {
            return None;
        }
        let mut side = open(&path.with_extension("index"))?;
        if side.metadata().ok()?.len() != 64 + len {
            return None;
        }
        let data = Aligned::read(&mut side, 0, 64 + len as usize)?;
        if data.data()[..64] != h {
            return None;
        }
        let bytes = &data.data()[64..];
        let mut entries = HashMap::new();
        entries.try_reserve(num as usize).ok()?;
        let mut cursor = 64u64;
        for row in bytes.chunks_exact(64) {
            let key: [u8; 48] = row[..48].try_into().ok()?;
            let offset = u64::from_le_bytes(row[48..56].try_into().ok()?);
            let stored = u32::from_le_bytes(row[56..60].try_into().ok()?);
            let decoded = u32::from_le_bytes(row[60..].try_into().ok()?);
            if offset != cursor || !(1..=MAX).contains(&stored) || !(1..=MAX).contains(&decoded) {
                return None;
            }
            cursor = cursor.checked_add(stored.into())?;
            if cursor > end {
                return None;
            }
            let codec = if stored == decoded {
                0
            } else {
                GDEFLATE
            };
            if entries
                .insert(
                    key,
                    Entry {
                        offset,
                        stored,
                        decoded,
                        codec,
                    },
                )
                .is_some()
            {
                return None;
            }
        }
        if cursor != end {
            return None;
        }
        Some(Self {
            _guard: file,
            entries,
        })
    }
}
#[cfg(test)]
pub(super) fn test_data(path: &Path) -> Vec<u8> {
    let mut file = open(path).unwrap();
    let len = file.metadata().unwrap().len() as usize;
    Aligned::read(&mut file, 0, len).unwrap().data().to_vec()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nvds_corruption_and_miss() {
        let path = std::env::temp_dir().join(format!("pc-ds-{}.pack", std::process::id()));
        let mut h = [0; 64];
        h[..8].copy_from_slice(&MEM);
        h[8..16].copy_from_slice(&1u64.to_le_bytes());
        h[16..24].copy_from_slice(&96u64.to_le_bytes());
        h[24..32].copy_from_slice(&64u64.to_le_bytes());
        let mut rows = vec![9; 48];
        rows.extend(64u64.to_le_bytes());
        rows.extend(32u32.to_le_bytes());
        rows.extend(64u32.to_le_bytes());
        let hash = blake3::Hasher::new()
            .update(&[7; 32])
            .update(&rows)
            .update(&h[..32])
            .finalize();
        h[32..].copy_from_slice(hash.as_bytes());
        let write = |payload: u8, r: &[u8]| {
            let mut data = h.to_vec();
            data.extend([payload; 32]);
            std::fs::write(path.with_extension("index"), [&h[..], r].concat()).unwrap();
            std::fs::write(&path, data).unwrap();
        };
        write(7, &rows);
        let ix = Index::load(&path).unwrap();
        assert_eq!(ix.entries.get(&[9; 48]).unwrap().offset, 64);
        assert!(!ix.entries.contains_key(&[8; 48]));
        assert!(OpenOptions::new().write(true).open(&path).is_err());
        drop(ix);
        assert!(OpenOptions::new().write(true).open(&path).is_ok());
        write(6, &rows);
        assert!(
            Index::load(&path).is_some(),
            "payload verification is offline"
        );
        let mut wrong = h;
        wrong[32] ^= 1;
        std::fs::write(path.with_extension("index"), [&wrong[..], &rows].concat()).unwrap();
        assert!(Index::load(&path).is_none());
        rows[48..56].fill(255);
        write(7, &rows);
        assert!(Index::load(&path).is_none());
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(path.with_extension("index")).unwrap();
    }
    #[test]
    fn nvds_raw_fallback_and_gdeflate_codecs() {
        let path = std::env::temp_dir().join(format!("pc-ds-codecs-{}.pack", std::process::id()));
        let key_comp = [1u8; 48];
        let key_raw = [2u8; 48];
        let mut rows = Vec::new();
        rows.extend_from_slice(&key_comp);
        rows.extend_from_slice(&64u64.to_le_bytes());
        rows.extend_from_slice(&32u32.to_le_bytes());
        rows.extend_from_slice(&64u32.to_le_bytes());
        rows.extend_from_slice(&key_raw);
        rows.extend_from_slice(&96u64.to_le_bytes());
        rows.extend_from_slice(&48u32.to_le_bytes());
        rows.extend_from_slice(&48u32.to_le_bytes());
        let mut h = [0u8; 64];
        h[..8].copy_from_slice(&MEM);
        h[8..16].copy_from_slice(&2u64.to_le_bytes());
        h[16..24].copy_from_slice(&144u64.to_le_bytes());
        h[24..32].copy_from_slice(&(rows.len() as u64).to_le_bytes());
        let payload = [0xABu8; 80];
        let hash = blake3::Hasher::new()
            .update(&payload)
            .update(&rows)
            .update(&h[..32])
            .finalize();
        h[32..].copy_from_slice(hash.as_bytes());
        std::fs::write(&path, [&h[..], &payload].concat()).unwrap();
        std::fs::write(path.with_extension("index"), [&h[..], &rows].concat()).unwrap();

        let ix = Index::load(&path).expect("mixed NVDS1 load");
        let e_comp = ix.entries.get(&key_comp).unwrap();
        let e_raw = ix.entries.get(&key_raw).unwrap();
        assert_eq!(
            (e_comp.offset, e_comp.stored, e_comp.decoded, e_comp.codec),
            (64, 32, 64, GDEFLATE)
        );
        assert_eq!(
            (e_raw.offset, e_raw.stored, e_raw.decoded, e_raw.codec),
            (96, 48, 48, 0)
        );
        drop(ix);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.with_extension("index"));
    }
}
