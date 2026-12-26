use super::{BCPACK, Request, ZLIB};
use std::os::windows::fs::MetadataExt;

pub(super) struct FileId {
    path: Box<str>,
    hash: u64,
    size: u64,
    time: u64,
}

impl FileId {
    pub(super) fn new(path: &str, size: u64, time: u64) -> Self {
        let path: Box<str> = path.to_lowercase().into();
        Self {
            hash: fnv(path.as_bytes()),
            path,
            size,
            time,
        }
    }

    pub(super) fn of(path: &str, file: &std::fs::File) -> Option<Self> {
        let meta = file.metadata().ok()?;
        Some(Self::new(path, meta.file_size(), meta.last_write_time()))
    }

    pub(super) fn basename(&self) -> Option<&str> {
        self.path.rsplit(['/', '\\']).next()
    }

    pub(super) fn size(&self) -> u64 {
        self.size
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

pub(super) fn pc_key(file: &FileId, request: &Request) -> [u8; 48] {
    let mut key = [0u8; 48];
    let decoding = request.options & (ZLIB | BCPACK);
    let intermediate = if decoding & ZLIB != 0 && decoding & BCPACK != 0 {
        request.intermediate_size
    } else {
        0
    };
    let words = [file.hash, file.size, file.time, request.offset];
    for (bytes, word) in key[..32].chunks_exact_mut(8).zip(words) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    let words = [
        request.source_size,
        intermediate,
        request.destination_size,
        decoding as u32,
    ];
    for (bytes, word) in key[32..].chunks_exact_mut(4).zip(words) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    key
}

pub(super) type FastMap<V> =
    std::collections::HashMap<u64, V, std::hash::BuildHasherDefault<LaneHasher>>;

#[derive(Default)]
pub(super) struct LaneHasher(u64);

impl std::hash::Hasher for LaneHasher {
    fn finish(&self) -> u64 {
        let h = self.0 ^ (self.0 >> 33);
        let h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^ (h >> 33)
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value.wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write(&mut self, bytes: &[u8]) {
        self.0 = fnv(bytes);
    }
}
