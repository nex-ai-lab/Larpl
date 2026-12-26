use super::*;

const MAGIC: &[u8] = b"NVTXP001\x01\x00\x00\x00";
const FILETIME_UNIX_EPOCH: u64 = 116_444_736_000_000_000;

pub(super) struct PackHeader {
    pub level: u8,
    source_bytes: u64,
    source_filetime: u64,
}

impl PackHeader {
    pub(super) fn read(path: &Path) -> Option<Self> {
        let mut file = fs::File::open(path).ok()?;
        let mut header = [0; PackStamp::HEADER_BYTES];
        std::io::Read::read_exact(&mut file, &mut header).ok()?;
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
        let sealed = header[96..].iter().any(|&byte| byte != 0);
        (header.starts_with(MAGIC) && sealed && word(80) == file.metadata().ok()?.len()).then(
            || Self {
                level: header[20],
                source_bytes: word(24),
                source_filetime: word(32),
            },
        )
    }

    pub(super) fn is_from(&self, archive: &TextureArchive) -> bool {
        self.source_bytes == archive.bytes
            && self.source_filetime == archive.modified_ns / 100 + FILETIME_UNIX_EPOCH
    }
}

pub(super) fn current_pack(pack_dir: &Path, archive: &TextureArchive) -> Option<PackHeader> {
    PackHeader::read(&pack_dir.join(archive.pack_name())).filter(|header| header.is_from(archive))
}

pub(super) fn existing_level(pack_dir: &Path, archives: &[TextureArchive]) -> Option<u8> {
    let mut levels = archives
        .iter()
        .filter_map(|archive| current_pack(pack_dir, archive))
        .map(|header| header.level);
    let first = levels.next()?;
    levels.all(|level| level == first).then_some(first)
}
