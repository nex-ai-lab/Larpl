//! NVTEX2 and NVDS1 are user-local, immutable files. All integers are LE.
//! The digest covers data, rows and the first 32 header bytes in that order.
use crate::{
    gdeflate,
    store::{Compression, TextureKey, hex_decode_32},
    texture_bake::{self as tex, InputEncoding},
};
use anyhow::{Context, Result, bail, ensure};
use larp_formats::bcpack;
use rayon::prelude::*;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader, Seek, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
const MAX: usize = 128 << 20;
const TEX: [u8; 8] = *b"NVTEX2\0\0";
const MEM: [u8; 8] = *b"NVDS1\0\0\0";
const BATCH_BYTES: usize = 256 << 20;
const BATCH_ROWS: usize = 4096;
const SOURCES: usize = 64;
type Encode = fn(&[u8], u8) -> Result<Vec<u8>>;
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub memory: bool,
    pub level: u8,
    pub bcpack_only: bool,
}
enum Fallback {
    None,
    Size,
    Error(anyhow::Error),
}
struct Sealed {
    stored: Vec<u8>,
    decoded: usize,
    fallback: Fallback,
}
fn seal(magic: [u8; 8], encode: Encode, level: u8, data: Vec<u8>) -> Result<Sealed> {
    ensure!((1..=MAX).contains(&data.len()), "unsupported size");
    let decoded = data.len();
    let (stored, fallback) = match encode(&data, level) {
        Ok(stream) if magic == TEX || stream.len() < decoded => (stream, Fallback::None),
        Err(e) if magic == TEX => return Err(e),
        Ok(_) => (data, Fallback::Size),
        Err(e) => (data, Fallback::Error(e)),
    };
    ensure!(stored.len() <= MAX);
    Ok(Sealed {
        stored,
        decoded,
        fallback,
    })
}
struct Pack {
    file: File,
    digest: blake3::Hasher,
    rows: Vec<u8>,
    seen: HashSet<Vec<u8>>,
    pos: u64,
    magic: [u8; 8],
    encode: Encode,
    level: u8,
    raw_fallback: usize,
    encode_errors: usize,
}
#[derive(Debug, Default, PartialEq)]
struct Counts {
    total_rows: usize,
    bcpack_kept: usize,
    raw_skipped: usize,
    zlib_skipped: usize,
    skipped: usize,
    raw_fallback: usize,
    encode_errors: usize,
}
impl Pack {
    fn create(path: &Path, magic: [u8; 8], level: u8) -> Result<Self> {
        let mut file = File::create_new(path)?;
        file.write_all(&[0; 64])?;
        Ok(Self {
            file,
            digest: blake3::Hasher::new(),
            rows: vec![],
            seen: HashSet::new(),
            pos: 64,
            magic,
            encode: gdeflate::encode,
            level,
            raw_fallback: 0,
            encode_errors: 0,
        })
    }
    #[cfg(test)]
    fn add(&mut self, key: &[u8], data: &[u8]) -> Result<()> {
        let sealed = seal(self.magic, self.encode, self.level, data.to_vec())?;
        self.push(key, sealed)
    }
    fn push(&mut self, key: &[u8], sealed: Sealed) -> Result<()> {
        ensure!(key.len() == if self.magic == TEX { 68 } else { 48 });
        if !self.seen.insert(key.to_vec()) {
            return Ok(());
        }
        if let Fallback::Error(e) = &sealed.fallback {
            self.encode_errors += 1;
            if self.encode_errors <= 5 {
                eprintln!("NVDS1 stored a request raw after an encode error: {e:#}");
            }
        }
        if !matches!(sealed.fallback, Fallback::None) {
            self.raw_fallback += 1;
        }
        let stored = &sealed.stored;
        self.rows.extend_from_slice(key);
        self.rows.extend(self.pos.to_le_bytes());
        self.rows.extend((stored.len() as u32).to_le_bytes());
        self.rows.extend((sealed.decoded as u32).to_le_bytes());
        self.file.write_all(stored)?;
        self.digest.update(stored);
        self.pos += stored.len() as u64;
        Ok(())
    }
    fn finish(mut self, sidecar: Option<&Path>) -> Result<()> {
        ensure!(!self.rows.is_empty(), "no bakeable requests");
        let mut head = [0; 64];
        head[..8].copy_from_slice(&self.magic);
        head[8..16].copy_from_slice(&(self.seen.len() as u64).to_le_bytes());
        head[16..24].copy_from_slice(&self.pos.to_le_bytes());
        head[24..32].copy_from_slice(&(self.rows.len() as u64).to_le_bytes());
        let hash = self
            .digest
            .update(&self.rows)
            .update(&head[..32])
            .finalize();
        head[32..].copy_from_slice(hash.as_bytes());
        if let Some(path) = sidecar {
            let mut f = File::create_new(path)?;
            f.write_all(&head)?;
            f.write_all(&self.rows)?;
            f.sync_all()?;
        } else {
            self.file.write_all(&self.rows)?;
        }
        self.file.rewind()?;
        self.file.write_all(&head)?;
        self.file.sync_all()?;
        println!(
            "{} unique requests, {} payload bytes",
            self.seen.len(),
            self.pos - 64
        );
        Ok(())
    }
}
struct Source {
    file: File,
    meta: std::fs::Metadata,
}
impl Source {
    fn read(&self, offset: u64, size: u64) -> Result<Vec<u8>> {
        ensure!((1..=MAX as u64).contains(&size));
        let mut data = vec![0; size as usize];
        read_exact_at(&self.file, &mut data, offset)?;
        Ok(data)
    }
}
#[cfg(unix)]
pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}
#[cfg(windows)]
pub(crate) fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::{io::ErrorKind, os::windows::fs::FileExt};
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut std::mem::take(&mut buf)[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
enum Work {
    Memory {
        offset: u64,
        src: usize,
        inter: usize,
        dst: usize,
        bc: u8,
        mode: InputEncoding,
    },
    Texture {
        req: Box<tex::RequestLogEntry>,
        key: TextureKey,
        size: usize,
        element_bytes: u64,
    },
}
struct Job {
    line: usize,
    key: Vec<u8>,
    cost: usize,
    source: Arc<Source>,
    work: Work,
}
impl Job {
    fn load(&self, tables: &bcpack::Tables) -> Result<Option<Vec<u8>>> {
        match &self.work {
            Work::Memory {
                offset,
                src,
                inter,
                dst,
                bc,
                mode,
            } => {
                let raw = self.source.read(*offset, *src as u64)?;
                let decoded =
                    tex::decode_xbox_payload(&raw, *mode, *dst, Some(*bc), Some(*inter), tables);
                Ok(decoded.ok())
            }
            Work::Texture {
                req,
                key,
                size,
                element_bytes,
            } => {
                let raw = self.source.read(req.offset, req.raw_size)?;
                let tiled = tex::decode_xbox_payload(
                    &raw,
                    req.encoding,
                    *size,
                    req.bcpack_format,
                    req.intermediate_size,
                    tables,
                )?;
                let mut baked = tex::bake_from_tiled(*key, &tiled, Compression::None, 0)?;
                // GetCopyableFootprints excludes padding after the last row of the last mip.
                let last = baked.footprints.last().context("empty mip chain")?;
                let total = last.subresource_offset
                    + u64::from(last.row_pitch) * (u64::from(last.height_blocks) - 1)
                    + u64::from(last.width_blocks) * element_bytes;
                baked.payload.truncate(total as usize);
                Ok(Some(baked.payload))
            }
        }
    }
}
struct Planner<'a> {
    dir: &'a Path,
    limit: usize,
    sources: HashMap<PathBuf, Arc<Source>>,
    identities: HashMap<PathBuf, [u8; 32]>,
}
impl Planner<'_> {
    fn crowded(&mut self) -> bool {
        if self.sources.len() >= self.limit {
            self.sources
                .retain(|_, source| Arc::strong_count(source) > 1);
        }
        self.sources.len() >= self.limit
    }
    fn source(&mut self, path: &Path) -> Result<Arc<Source>> {
        if let Some(source) = self.sources.get(path) {
            return Ok(source.clone());
        }
        let file = File::open(path)?;
        let meta = file.metadata()?;
        let source = Arc::new(Source { file, meta });
        self.sources.insert(path.to_path_buf(), source.clone());
        Ok(source)
    }
    fn identity(&mut self, path: &Path) -> Result<[u8; 32]> {
        if let Some(identity) = self.identities.get(path) {
            return Ok(*identity);
        }
        let identity = tex::compute_file_identity_hash(path)?;
        self.identities.insert(path.to_path_buf(), identity);
        Ok(identity)
    }
    // The log carries the exact store::Key rather than translating virtual paths
    // or reconstructing a Windows FILETIME from an archive copied to Linux.
    fn memory(
        &mut self,
        line: usize,
        row: &str,
        bcpack_only: bool,
        counts: &mut Counts,
    ) -> Result<Option<Job>> {
        let (hex, path) = row.split_once('\t').context("expected key<TAB>path")?;
        ensure!(hex.len() == 96 && hex.is_ascii());
        let key = (0..96)
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
            .collect::<Result<Vec<_>, _>>()?;
        let u64_at = |i| u64::from_le_bytes(key[i..i + 8].try_into().unwrap());
        let u32_at = |i| u32::from_le_bytes(key[i..i + 4].try_into().unwrap()) as usize;
        let (size, offset) = (u64_at(8), u64_at(24));
        let (src, inter, dst, flags) = (u32_at(32), u32_at(36), u32_at(40), u32_at(44));
        ensure!(flags < 16);
        let bc = (flags >> 1) as u8;
        if bcpack_only {
            match flags {
                0 => counts.raw_skipped += 1,
                1 => counts.zlib_skipped += 1,
                _ => counts.bcpack_kept += 1,
            }
            if bc == 0 {
                return Ok(None);
            }
        }
        ensure!(dst > 0 && dst <= MAX && inter <= MAX && (flags != 0 || src == dst));
        let source = self.source(&self.dir.join(path))?;
        ensure!(source.meta.len() == size, "archive size changed");
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            ensure!(
                source.meta.last_write_time() == u64_at(16),
                "archive timestamp changed"
            );
        }
        let mode = match (flags & 1, bc) {
            (0, 0) => InputEncoding::RawTiled,
            (1, 0) => InputEncoding::ZlibTiled,
            (0, _) => InputEncoding::Bcpack,
            _ => InputEncoding::ZlibBcpack,
        };
        Ok(Some(Job {
            line,
            key,
            cost: dst,
            source,
            work: Work::Memory {
                offset,
                src,
                inter,
                dst,
                bc,
                mode,
            },
        }))
    }
    fn texture(&mut self, line: usize, row: &str) -> Result<Job> {
        use larp_formats::texture::{Dimension, Texture, TextureDesc};
        let req: tex::RequestLogEntry = serde_json::from_str(row)?;
        let path = self.dir.join(&req.file_path);
        let file_identity_hash = match req.file_identity_hash.as_deref() {
            Some(id) => hex_decode_32(id)?,
            None => self.identity(&path)?,
        };
        #[cfg(windows)]
        ensure!(
            file_identity_hash == self.identity(&path)?,
            "texture source changed"
        );
        let format = tex::parse_dxgi_format(&req.format)?;
        let swizzle = tex::parse_swizzle(&req.swizzle_mode)?;
        let desc = TextureDesc {
            dimension: Dimension::Tex2d,
            width: req.width,
            height: req.height,
            depth_or_array: 1,
            mips: req.mips,
            format,
            samples: 1,
            swizzle,
        };
        let grid = Texture::new(&desc).map_err(|e| anyhow::anyhow!("texture layout: {e:?}"))?;
        let layout = &grid.planes[0].layout;
        ensure!(layout.size <= MAX as u64 && req.intermediate_size.unwrap_or(0) <= MAX);
        let key = TextureKey {
            file_identity_hash,
            offset: req.offset,
            raw_size: req.raw_size,
            format,
            width: req.width,
            height: req.height,
            mips: layout.mips.len() as u32,
            swizzle_mode: swizzle.0,
        };
        Ok(Job {
            line,
            key: key.to_bytes().to_vec(),
            cost: layout.size as usize,
            source: self.source(&path)?,
            work: Work::Texture {
                req: Box::new(req),
                key,
                size: layout.size as usize,
                element_bytes: u64::from(layout.desc.element_bytes),
            },
        })
    }
}
fn flush(
    batch: &mut Vec<Job>,
    pack: &mut Pack,
    counts: &mut Counts,
    tables: &bcpack::Tables,
) -> Result<()> {
    let (magic, encode, level) = (pack.magic, pack.encode, pack.level);
    let sealed: Vec<Result<Option<Sealed>>> = batch
        .par_iter()
        .map(|job| {
            job.load(tables)?
                .map(|data| seal(magic, encode, level, data))
                .transpose()
        })
        .collect();
    for (job, sealed) in batch.drain(..).zip(sealed) {
        match sealed.with_context(|| format!("request line {}", job.line))? {
            Some(sealed) => pack.push(&job.key, sealed)?,
            None => {
                counts.skipped += 1;
                if counts.skipped <= 5 {
                    eprintln!("NVDS1 skipped undecodable request on line {}", job.line);
                }
            }
        }
    }
    Ok(())
}
pub fn bake(log: &Path, out: &Path, options: Options) -> Result<()> {
    let tables = bcpack::Tables::builtin().map_err(|e| anyhow::anyhow!("{}", e.0))?;
    bake_bounded(log, out, options, &tables, BATCH_BYTES, SOURCES).map(drop)
}

fn bake_bounded(
    log: &Path,
    out: &Path,
    options: Options,
    tables: &bcpack::Tables,
    batch_bytes: usize,
    sources: usize,
) -> Result<Counts> {
    let Options {
        memory,
        level,
        bcpack_only,
    } = options;
    ensure!(
        gdeflate::LEVELS.contains(&level),
        "GDeflate level {level} is outside 1..=12"
    );
    ensure!(memory || !bcpack_only, "--bcpack-only needs --memory");
    let mut planner = Planner {
        dir: log.parent().context("missing log directory")?,
        limit: sources,
        sources: HashMap::new(),
        identities: HashMap::new(),
    };
    let lines = BufReader::new(File::open(log)?).lines();
    let mut pack = Pack::create(out, if memory { MEM } else { TEX }, level)?;
    let mut counts = Counts::default();
    let mut batch = vec![];
    let mut cost = 0;
    for (i, row) in lines.enumerate() {
        let row = row?;
        if row.is_empty() || row.starts_with('#') {
            continue;
        }
        counts.total_rows += 1;
        if planner.crowded() {
            flush(&mut batch, &mut pack, &mut counts, tables)?;
            cost = 0;
            planner.sources.clear();
        }
        let planned = if memory {
            planner.memory(i + 1, &row, bcpack_only, &mut counts)
        } else {
            planner.texture(i + 1, &row).map(Some)
        };
        let job = match planned {
            Ok(Some(job)) => job,
            Ok(None) => continue,
            Err(e) => {
                flush(&mut batch, &mut pack, &mut counts, tables)?;
                return Err(e.context(format!("request line {}", i + 1)));
            }
        };
        cost += job.cost;
        batch.push(job);
        if cost >= batch_bytes || batch.len() >= BATCH_ROWS {
            flush(&mut batch, &mut pack, &mut counts, tables)?;
            cost = 0;
        }
    }
    flush(&mut batch, &mut pack, &mut counts, tables)?;
    counts.raw_fallback = pack.raw_fallback;
    counts.encode_errors = pack.encode_errors;
    if memory {
        println!(
            "NVDS1 skipped_decode={} raw_fallback={} encode_errors={}",
            counts.skipped, counts.raw_fallback, counts.encode_errors
        );
        if bcpack_only {
            println!(
                "NVDS1 bcpack_only total_rows={} bcpack_kept={} raw_skipped={} zlib_skipped={} raw_fallback={} encode_errors={}",
                counts.total_rows,
                counts.bcpack_kept,
                counts.raw_skipped,
                counts.zlib_skipped,
                counts.raw_fallback,
                counts.encode_errors
            );
        }
        pack.finish(Some(&out.with_extension("index")))?;
    } else {
        pack.finish(None)?;
    }
    Ok(counts)
}
#[derive(Debug, PartialEq)]
pub struct Verified {
    pub format: &'static str,
    pub entries: usize,
    pub gdeflate: usize,
    pub raw: usize,
    pub payload_bytes: u64,
    pub decoded_bytes: u64,
    pub blake3: String,
}
pub fn verify(pack: &Path, index: Option<&Path>, decode_check: bool) -> Result<Verified> {
    let file = File::open(pack).with_context(|| format!("opening {}", pack.display()))?;
    let size = file.metadata()?.len();
    ensure!(size >= 64, "pack is shorter than its 64-byte header");
    let data = unsafe { memmap2::Mmap::map(&file)? };
    let head = &data[..64];
    let (format, split, key) = if head[..8] == TEX {
        ("NVTEX2", false, 68)
    } else if head[..8] == MEM {
        ("NVDS1", true, 48)
    } else {
        bail!("unknown pack magic")
    };
    let word = |i: usize| u64::from_le_bytes(head[i..i + 8].try_into().unwrap());
    let (count, end, len) = (word(8), word(16), word(24));
    ensure!(
        count != 0
            && len <= 512 << 20
            && count.checked_mul(key as u64 + 16) == Some(len)
            && end > 64,
        "bad pack header"
    );
    ensure!(
        end.checked_add(if split { 0 } else { len }) == Some(size),
        "pack size does not match its header"
    );
    let end = end as usize;
    let side;
    let rows = if split {
        let path = index.map_or_else(|| pack.with_extension("index"), Path::to_path_buf);
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        ensure!(
            file.metadata()?.len() == 64 + len,
            "index size does not match the pack header"
        );
        side = unsafe {
            memmap2::MmapOptions::new()
                .len(64 + len as usize)
                .map(&file)?
        };
        ensure!(
            &side[..64] == head,
            "index header does not match the pack header"
        );
        &side[64..]
    } else {
        ensure!(index.is_none(), "NVTEX2 keeps its index inside the pack");
        &data[end..]
    };
    let digest = blake3::Hasher::new()
        .update(&data[64..end])
        .update(rows)
        .update(&head[..32])
        .finalize();
    ensure!(digest.as_bytes() == &head[32..], "BLAKE3 mismatch");
    let entry = |row: &[u8]| {
        let word = |i: usize| u32::from_le_bytes(row[i..i + 4].try_into().unwrap()) as usize;
        let offset = u64::from_le_bytes(row[key..key + 8].try_into().unwrap());
        (offset, word(key + 8), word(key + 12))
    };
    let mut keys = HashSet::new();
    keys.try_reserve(count as usize)
        .ok()
        .with_context(|| format!("not enough memory to check {count} index rows"))?;
    let mut cursor = 64;
    let mut decoded_bytes = 0;
    let mut streams = 0;
    for (i, row) in rows.chunks_exact(key + 16).enumerate() {
        let (offset, stored, decoded) = entry(row);
        ensure!(
            offset == cursor as u64
                && (1..=MAX).contains(&stored)
                && (1..=MAX).contains(&decoded)
                && stored <= end - cursor,
            "index row {i} is out of bounds"
        );
        ensure!(keys.insert(&row[..key]), "index row {i} repeats a key");
        cursor += stored;
        decoded_bytes += decoded as u64;
        streams += usize::from(!split || stored != decoded);
    }
    ensure!(cursor == end, "index does not cover the payload");
    drop(keys);
    let broken = rows
        .par_chunks_exact(key + 16)
        .enumerate()
        .filter_map(|(i, row)| {
            let (offset, stored, decoded) = entry(row);
            if split && stored == decoded {
                return None;
            }
            let offset = offset as usize;
            gdeflate::inspect(&data[offset..offset + stored], decoded, decode_check)
                .err()
                .map(|e| (i, e))
        })
        .min_by_key(|(i, _)| *i);
    if let Some((i, e)) = broken {
        return Err(e.context(format!("GDeflate entry in index row {i}")));
    }
    Ok(Verified {
        format,
        entries: count as usize,
        gdeflate: streams,
        raw: count as usize - streams,
        payload_bytes: end as u64 - 64,
        decoded_bytes,
        blake3: digest.to_hex().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gdeflate::noise, store::hex_encode, texture_bake::bcpack_test_encoder};
    use std::fs;
    const MEMORY: Options = Options {
        memory: true,
        level: 6,
        bcpack_only: false,
    };
    const TEXTURE: Options = Options {
        memory: false,
        ..MEMORY
    };
    struct Stored {
        key: Vec<u8>,
        stored: usize,
        bytes: Vec<u8>,
    }
    fn tables() -> bcpack::Tables {
        bcpack::Tables::builtin().unwrap()
    }
    fn bake_counted(
        log: &Path,
        out: &Path,
        options: Options,
        tables: &bcpack::Tables,
        batch_bytes: usize,
    ) -> Result<Counts> {
        bake_bounded(log, out, options, tables, batch_bytes, SOURCES)
    }
    fn counted(log: &Path, out: &Path, options: Options) -> Result<Counts> {
        bake_counted(log, out, options, &tables(), BATCH_BYTES)
    }
    fn entries(path: &Path, memory: bool) -> Vec<Stored> {
        let data = fs::read(path).unwrap();
        let h = &data[..64];
        let end = u64::from_le_bytes(h[16..24].try_into().unwrap()) as usize;
        let rows = if memory {
            let side = fs::read(path.with_extension("index")).unwrap();
            assert_eq!(h, &side[..64]);
            side[64..].to_vec()
        } else {
            data[end..].to_vec()
        };
        let digest = blake3::Hasher::new()
            .update(&data[64..end])
            .update(&rows)
            .update(&h[..32])
            .finalize();
        assert_eq!(&h[32..], digest.as_bytes());
        let key = if memory { 48 } else { 68 };
        assert_eq!(rows.len() % (key + 16), 0);
        let mut next = 64;
        let all = rows
            .chunks(key + 16)
            .map(|row| {
                let pos = u64::from_le_bytes(row[key..key + 8].try_into().unwrap()) as usize;
                let stored =
                    u32::from_le_bytes(row[key + 8..key + 12].try_into().unwrap()) as usize;
                let decoded = u32::from_le_bytes(row[key + 12..].try_into().unwrap()) as usize;
                assert_eq!(pos, next);
                next += stored;
                let bytes = if memory && stored == decoded {
                    data[pos..next].to_vec()
                } else {
                    gdeflate::decode(&data[pos..next], decoded).unwrap()
                };
                Stored {
                    key: row[..key].to_vec(),
                    stored,
                    bytes,
                }
            })
            .collect();
        assert_eq!(end, next);
        all
    }
    fn payload(path: &Path, memory: bool) -> (Vec<u8>, Vec<u8>) {
        let mut all = entries(path, memory);
        assert_eq!(all.len(), 1);
        let only = all.remove(0);
        (only.key, only.bytes)
    }
    fn memory_key(file: &Path, offset: u64, src: usize, dst: usize, flag: u32) -> Vec<u8> {
        staged_key(file, offset, src, 0, dst, flag)
    }
    fn staged_key(
        file: &Path,
        offset: u64,
        src: usize,
        inter: usize,
        dst: usize,
        flag: u32,
    ) -> Vec<u8> {
        let meta = fs::metadata(file).unwrap();
        #[cfg(windows)]
        let time = std::os::windows::fs::MetadataExt::last_write_time(&meta);
        #[cfg(not(windows))]
        let time = 7u64;
        let mut key = vec![];
        for n in [123u64, meta.len(), time, offset] {
            key.extend(n.to_le_bytes());
        }
        for n in [src as u32, inter as u32, dst as u32, flag] {
            key.extend(n.to_le_bytes());
        }
        key
    }
    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut z = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::default());
        z.write_all(data).unwrap();
        z.finish().unwrap()
    }
    struct Fixture {
        dir: tempfile::TempDir,
        blob: Vec<u8>,
        rows: Vec<(usize, usize, usize, usize, u32)>,
    }
    impl Fixture {
        fn new() -> Self {
            Self {
                dir: tempfile::tempdir().unwrap(),
                blob: vec![],
                rows: vec![],
            }
        }
        fn row(&mut self, src: &[u8], inter: usize, dst: usize, flag: u32) -> usize {
            self.rows
                .push((self.blob.len(), src.len(), inter, dst, flag));
            self.blob.extend_from_slice(src);
            self.rows.len() - 1
        }
        fn repeat(&mut self, row: usize) {
            self.rows.push(self.rows[row]);
        }
        fn path(&self, name: &str) -> PathBuf {
            self.dir.path().join(name)
        }
        fn keys(&self) -> Vec<Vec<u8>> {
            let file = self.path("fixture");
            self.rows
                .iter()
                .map(|&(at, src, inter, dst, flag)| {
                    staged_key(&file, at as u64, src, inter, dst, flag)
                })
                .collect()
        }
        fn log(&self) -> PathBuf {
            fs::write(self.path("fixture"), &self.blob).unwrap();
            let log = self.path("log.tsv");
            let rows: String = self
                .keys()
                .iter()
                .map(|key| format!("{}\tfixture\n", hex_encode(key)))
                .collect();
            fs::write(&log, rows).unwrap();
            log
        }
    }
    fn mixed() -> (Fixture, Vec<Vec<u8>>) {
        let mut fixture = Fixture::new();
        let mut decoded = vec![];
        for i in 0..96usize {
            let n = 1 + (i * 7919) % 200_000;
            let data = match i % 4 {
                0 => noise::prose(n),
                1 => noise::bytes(n, 254),
                2 => vec![i as u8; n],
                _ => noise::bytes(n, 16),
            };
            if i % 3 == 0 {
                fixture.row(&zlib(&data), 0, n, 1);
            } else {
                fixture.row(&data, 0, n, 0);
            }
            decoded.push(data);
        }
        (fixture, decoded)
    }

    #[test]
    fn nvds_recorded_zlib_and_raw_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("fixture");
        for (flag, data) in [(0u32, vec![3, 8, 1]), (1, vec![9; 140000])] {
            let src = if flag == 1 { zlib(&data) } else { data.clone() };
            fs::write(&path, [&[11, 12][..], &src].concat()).unwrap();
            let key = memory_key(&path, 2, src.len(), data.len(), flag);
            let line = format!("{}\tfixture\n", hex_encode(&key));
            let log = tmp.path().join("log.tsv");
            let mut short = key.clone();
            short[40..44].copy_from_slice(&(data.len() as u32 + 1).to_le_bytes());
            short[44..48].copy_from_slice(&1u32.to_le_bytes());
            let mut invalid = short.clone();
            invalid[24..32].copy_from_slice(&0u64.to_le_bytes());
            let rows = format!(
                "{}\tfixture\n{line}{}\tfixture\n{line}",
                hex_encode(&short),
                hex_encode(&invalid)
            );
            fs::write(&log, rows).unwrap();
            let out = tmp.path().join(format!("nvds{flag}.pack"));
            let counts = Counts {
                total_rows: 4,
                skipped: 2,
                raw_fallback: usize::from(flag == 0),
                ..Counts::default()
            };
            assert_eq!(counted(&log, &out, MEMORY).unwrap(), counts);
            assert_eq!(payload(&out, true), (key, data));
            assert!(bake(&log, &out, MEMORY).is_err());
        }
    }
    #[test]
    fn incompressible_nvds_entries_are_stored_raw_at_levels_6_and_9() {
        let mut fixture = Fixture::new();
        let inputs: Vec<Vec<u8>> = noise::ALPHABETS
            .into_iter()
            .flat_map(|symbols| noise::SIZES.map(|n| noise::bytes(n, symbols)))
            .collect();
        for input in &inputs {
            fixture.row(input, 0, input.len(), 0);
        }
        let requests = fixture.log();
        let keys = fixture.keys();
        for level in [6, 9] {
            let out = fixture.path(&format!("nvds{level}.pack"));
            let counts = Counts {
                total_rows: inputs.len(),
                raw_fallback: inputs.len(),
                ..Counts::default()
            };
            let options = Options { level, ..MEMORY };
            assert_eq!(counted(&requests, &out, options).unwrap(), counts);
            let baked = entries(&out, true);
            assert_eq!(baked.len(), inputs.len());
            for ((entry, key), input) in baked.iter().zip(&keys).zip(&inputs) {
                assert_eq!(&entry.key, key);
                assert_eq!(entry.stored, input.len());
                assert!(&entry.bytes == input, "{} bytes", input.len());
            }
            verify(&out, None, true).unwrap();
        }
    }
    #[test]
    fn encoder_failure_is_raw_for_nvds_and_fatal_for_nvtex2() {
        fn broken(_: &[u8], _: u8) -> Result<Vec<u8>> {
            anyhow::bail!("encoder down")
        }
        let tmp = tempfile::tempdir().unwrap();
        let data = vec![9; 70000];
        let out = tmp.path().join("nvds.pack");
        let mut memory = Pack::create(&out, MEM, 9).unwrap();
        memory.encode = broken;
        memory.add(&[7; 48], &data).unwrap();
        assert_eq!((memory.raw_fallback, memory.encode_errors), (1, 1));
        memory.finish(Some(&out.with_extension("index"))).unwrap();
        let baked = entries(&out, true);
        assert_eq!(baked.len(), 1);
        assert_eq!(baked[0].stored, data.len());
        assert_eq!(baked[0].bytes, data);

        let mut texture = Pack::create(&tmp.path().join("broken.nvtex"), TEX, 9).unwrap();
        texture.encode = broken;
        let err = texture.add(&[7; 68], &data).unwrap_err();
        assert!(err.to_string().contains("encoder down"));
        assert_eq!((texture.raw_fallback, texture.encode_errors), (0, 0));
    }
    #[test]
    fn incompressible_nvtex2_entries_stay_gdeflate_at_levels_6_and_9() {
        let tmp = tempfile::tempdir().unwrap();
        for level in [6, 9] {
            let out = tmp.path().join(format!("textures{level}.nvtex"));
            let mut pack = Pack::create(&out, TEX, level).unwrap();
            let inputs = noise::ALPHABETS.map(|symbols| noise::bytes(150_368, symbols));
            for (i, input) in inputs.iter().enumerate() {
                pack.add(&[i as u8; 68], input).unwrap();
            }
            assert_eq!(pack.raw_fallback, 0);
            pack.finish(None).unwrap();
            let baked = entries(&out, false);
            assert_eq!(baked.len(), inputs.len());
            for (entry, input) in baked.iter().zip(&inputs) {
                assert!(entry.stored > input.len());
                assert!(&entry.bytes == input);
            }
            let report = verify(&out, None, true).unwrap();
            assert_eq!((report.format, report.gdeflate, report.raw), ("NVTEX2", 3, 0));
        }
    }
    #[test]
    fn malformed_nvds_keys_are_fatal() {
        let tmp = tempfile::tempdir().unwrap();
        let log = tmp.path().join("log.tsv");
        fs::write(&log, "not-a-key\tfile\n").unwrap();
        let err = bake(&log, &tmp.path().join("nvds.pack"), MEMORY).unwrap_err();
        assert!(err.to_string().contains("request line 1"));
    }
    #[test]
    fn the_first_failing_row_is_reported_in_log_order() {
        let mut fixture = Fixture::new();
        for i in 0..40usize {
            fixture.row(&noise::prose(3000 + i), 0, 3000 + i, 0);
        }
        let log = fixture.log();
        let mut rows: Vec<String> = fs::read_to_string(&log)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        let past_the_end = staged_key(&fixture.path("fixture"), 1 << 40, 64, 0, 64, 0);
        rows[11] = format!("{}\tfixture", hex_encode(&past_the_end));
        rows[25] = "not-a-key\tfile".into();
        rows[30] = rows[11].clone();
        fs::write(&log, rows.join("\n")).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        for attempt in 0..4 {
            let out = fixture.path(&format!("nvds{attempt}.pack"));
            let err = pool
                .install(|| bake_counted(&log, &out, MEMORY, &tables(), BATCH_BYTES))
                .unwrap_err();
            assert_eq!(err.to_string(), "request line 12");
        }
    }
    #[test]
    fn parallel_bakes_are_byte_identical_and_keep_log_order() {
        let (mut fixture, decoded) = mixed();
        fixture.repeat(5);
        fixture.repeat(0);
        fixture.row(&[1, 2, 3, 4], 0, 9, 1);
        let log = fixture.log();
        let keys = fixture.keys();
        let mut packs = vec![];
        for level in [6, 9] {
            let mut reference: Option<(Vec<u8>, Vec<u8>)> = None;
            for (run, (threads, batch_bytes)) in [
                (1, BATCH_BYTES),
                (2, 1),
                (8, 300_000),
                (24, BATCH_BYTES),
                (8, 300_000),
                (24, 70_000),
            ]
            .into_iter()
            .enumerate()
            {
                let out = fixture.path(&format!("nvds-{level}-{run}.pack"));
                let options = Options { level, ..MEMORY };
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let counts = pool
                    .install(|| bake_counted(&log, &out, options, &tables(), batch_bytes))
                    .unwrap();
                assert_eq!(
                    (counts.total_rows, counts.skipped, counts.encode_errors),
                    (99, 1, 0)
                );
                let bytes = (
                    fs::read(&out).unwrap(),
                    fs::read(out.with_extension("index")).unwrap(),
                );
                match &reference {
                    Some(first) => assert!(
                        first == &bytes,
                        "level {level}: run {run} differs from the single-threaded bake"
                    ),
                    None => {
                        let baked = entries(&out, true);
                        assert_eq!(baked.len(), 96);
                        for (i, entry) in baked.iter().enumerate() {
                            assert_eq!(entry.key, keys[i], "row {i}");
                            assert!(entry.bytes == decoded[i], "row {i}");
                        }
                        let raw = baked.iter().filter(|e| e.stored == e.bytes.len()).count();
                        assert_eq!(counts.raw_fallback, raw);
                        assert!(raw > 0 && raw < 96);
                        verify(&out, None, true).unwrap();
                        reference = Some(bytes);
                    }
                }
            }
            packs.push(reference.unwrap().0);
        }
        assert!(packs[1].len() < packs[0].len());
    }
    #[test]
    fn parallel_nvtex2_bakes_are_byte_identical_and_keep_log_order() {
        use larp_formats::texture::{Dimension, Swizzle, TextureDesc};
        use tex::SyntheticProfile::{HighEntropy, StructuredGame};
        let tmp = tempfile::tempdir().unwrap();
        let shapes = [
            ("BC7", 98, 16, 512, 256),
            ("BC4_UNORM", 80, 8, 256, 256),
            ("BC1", 71, 8, 1024, 512),
            ("BC5", 83, 16, 128, 64),
            ("BC3", 77, 16, 64, 64),
        ];
        let mut blob = vec![];
        let mut rows = vec![];
        let mut expected = vec![];
        for i in 0..15usize {
            let (name, format, block, width, height) = shapes[i % shapes.len()];
            let (swizzle, mode) = if i % 2 == 0 {
                (Swizzle::SW_64KB_S, "SW_64KB_S")
            } else {
                (Swizzle::SW_4KB_S, "SW_4KB_S")
            };
            let desc = TextureDesc {
                dimension: Dimension::Tex2d,
                width,
                height,
                depth_or_array: 1,
                mips: 0,
                format,
                samples: 1,
                swizzle,
            };
            let profile = if i % 3 == 0 { HighEntropy } else { StructuredGame };
            let mut sample =
                tex::generate_tiled_and_linear_fixture(&desc, 900 + i as u64, profile).unwrap();
            let last = sample.footprints.last().unwrap();
            sample
                .linear
                .truncate(last.subresource_offset as usize + block);
            rows.push(serde_json::json!({"file_path":"tex","offset":blob.len(),"raw_size":sample.tiled.len(),"width":width,"height":height,"format":name,"swizzle_mode":mode}).to_string());
            blob.extend_from_slice(&sample.tiled);
            expected.push((format, sample.linear));
        }
        rows.push(rows[4].clone());
        rows.push(rows[0].clone());
        fs::write(tmp.path().join("tex"), &blob).unwrap();
        let log = tmp.path().join("log.jsonl");
        fs::write(&log, rows.join("\n")).unwrap();
        let mut packs = vec![];
        for level in [6, 9] {
            let mut reference: Option<Vec<u8>> = None;
            for (run, (threads, batch_bytes)) in [
                (1, BATCH_BYTES),
                (2, 1),
                (8, 300_000),
                (24, BATCH_BYTES),
                (24, 70_000),
            ]
            .into_iter()
            .enumerate()
            {
                let out = tmp.path().join(format!("textures-{level}-{run}.nvtex"));
                let options = Options { level, ..TEXTURE };
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let counts = pool
                    .install(|| bake_counted(&log, &out, options, &tables(), batch_bytes))
                    .unwrap();
                assert_eq!(
                    counts,
                    Counts {
                        total_rows: 17,
                        ..Counts::default()
                    }
                );
                let bytes = fs::read(&out).unwrap();
                match &reference {
                    Some(first) => assert!(
                        first == &bytes,
                        "level {level}: run {run} differs from the single-threaded bake"
                    ),
                    None => {
                        let baked = entries(&out, false);
                        assert_eq!(baked.len(), expected.len());
                        for (i, (entry, (format, linear))) in baked.iter().zip(&expected).enumerate()
                        {
                            let key = crate::store::TextureKey::from_bytes(&entry.key).unwrap();
                            assert_eq!(key.format, *format, "row {i}");
                            assert!(&entry.bytes == linear, "row {i}");
                        }
                        let report = verify(&out, None, true).unwrap();
                        assert_eq!((report.format, report.gdeflate, report.raw), ("NVTEX2", 15, 0));
                        reference = Some(bytes);
                    }
                }
            }
            packs.push(reference.unwrap());
        }
        assert!(packs[1].len() < packs[0].len());
    }
    #[test]
    fn bcpack_only_bakes_bcpack_rows_and_counts_the_rest() {
        let tables = bcpack_test_encoder::uniform_tables();
        let (small, small_tiled) = bcpack_test_encoder::encode_bc4_blocks(4096, 0xCAFE);
        let (large, large_tiled) = bcpack_test_encoder::encode_bc4_blocks(20_000, 0xBEEF);
        let text = noise::prose(90_000);
        let mut fixture = Fixture::new();
        fixture.row(&text, 0, text.len(), 0);
        let plain = fixture.row(&small, 0, small_tiled.len(), 4 << 1);
        fixture.row(&zlib(&text), 0, text.len(), 1);
        fixture.row(&zlib(&large), large.len(), large_tiled.len(), 1 | 4 << 1);
        fixture.repeat(plain);
        fixture.row(&small[..small.len() / 2], 0, small_tiled.len(), 4 << 1);
        fixture.row(&noise::bytes(700, 254), 0, 700, 0);
        let log = fixture.log();
        let keys = fixture.keys();
        let options = Options {
            bcpack_only: true,
            ..MEMORY
        };
        for (level, batch_bytes) in [(6, BATCH_BYTES), (9, 1)] {
            let out = fixture.path(&format!("bcpack{level}.pack"));
            let options = Options { level, ..options };
            let counts = bake_counted(&log, &out, options, &tables, batch_bytes).unwrap();
            let baked = entries(&out, true);
            let raw = baked.iter().filter(|e| e.stored == e.bytes.len()).count();
            assert_eq!(
                counts,
                Counts {
                    total_rows: 7,
                    bcpack_kept: 4,
                    raw_skipped: 2,
                    zlib_skipped: 1,
                    skipped: 1,
                    raw_fallback: raw,
                    encode_errors: 0,
                }
            );
            assert_eq!(
                counts.total_rows,
                counts.bcpack_kept + counts.raw_skipped + counts.zlib_skipped
            );
            assert_eq!(baked.len(), 2);
            assert_eq!((&baked[0].key, &baked[1].key), (&keys[1], &keys[3]));
            assert!(baked[0].bytes == small_tiled);
            assert!(baked[1].bytes == large_tiled);
            let report = verify(&out, None, true).unwrap();
            assert_eq!((report.format, report.entries), ("NVDS1", 2));
            assert_eq!(
                report.decoded_bytes,
                (small_tiled.len() + large_tiled.len()) as u64
            );
        }
        let everything = fixture.path("everything.pack");
        let counts = bake_counted(&log, &everything, MEMORY, &tables, BATCH_BYTES).unwrap();
        assert_eq!(
            (
                counts.total_rows,
                counts.bcpack_kept,
                counts.raw_skipped,
                counts.zlib_skipped,
                counts.skipped
            ),
            (7, 0, 0, 0, 1)
        );
        let all = entries(&everything, true);
        let expected = [&keys[0], &keys[1], &keys[2], &keys[3], &keys[6]];
        assert_eq!(all.iter().map(|e| &e.key).collect::<Vec<_>>(), expected);
    }
    #[test]
    fn bcpack_only_without_bcpack_rows_or_memory_mode_is_an_error() {
        let mut fixture = Fixture::new();
        let text = noise::prose(5000);
        fixture.row(&text, 0, text.len(), 0);
        fixture.row(&zlib(&text), 0, text.len(), 1);
        let log = fixture.log();
        let options = Options {
            bcpack_only: true,
            ..MEMORY
        };
        let err = counted(&log, &fixture.path("empty.pack"), options).unwrap_err();
        assert_eq!(err.to_string(), "no bakeable requests");
        counted(&log, &fixture.path("full.pack"), MEMORY).unwrap();
        let options = Options {
            bcpack_only: true,
            ..TEXTURE
        };
        let err = counted(&log, &fixture.path("textures.nvtex"), options).unwrap_err();
        assert_eq!(err.to_string(), "--bcpack-only needs --memory");
        assert!(!fixture.path("textures.nvtex").exists());
        for level in [0, 13] {
            let options = Options { level, ..MEMORY };
            let out = fixture.path(&format!("level{level}.pack"));
            let err = counted(&log, &out, options).unwrap_err();
            assert!(err.to_string().contains("outside 1..=12"), "{err}");
            assert!(!out.exists());
        }
    }
    fn two_tiles() -> Vec<u8> {
        noise::prose(900).into_iter().cycle().take(70_000).collect()
    }
    fn small_nvds(fixture: &mut Fixture) -> PathBuf {
        let text = two_tiles();
        fixture.row(&text, 0, text.len(), 0);
        fixture.row(&noise::bytes(40, 256), 0, 40, 0);
        fixture.row(&zlib(&[7; 300]), 0, 300, 1);
        let out = fixture.path("nvds.pack");
        counted(&fixture.log(), &out, MEMORY).unwrap();
        out
    }
    fn small_nvtex(dir: &Path) -> PathBuf {
        let out = dir.join("textures.nvtex");
        let mut pack = Pack::create(&out, TEX, 6).unwrap();
        pack.add(&[1; 68], &two_tiles()).unwrap();
        pack.add(&[2; 68], &noise::bytes(40, 256)).unwrap();
        pack.add(&[3; 68], &[7; 300]).unwrap();
        pack.finish(None).unwrap();
        out
    }
    type Edit<'a> = &'a dyn Fn(&mut Vec<u8>, &mut Vec<u8>);
    fn reseal(head: &mut [u8], payload: &[u8], rows: &[u8]) {
        let digest = blake3::Hasher::new()
            .update(payload)
            .update(rows)
            .update(&head[..32])
            .finalize();
        head[32..64].copy_from_slice(digest.as_bytes());
    }
    fn rejected(pack: &Path, index: Option<&Path>) -> String {
        let quick = verify(pack, index, false).unwrap_err();
        let full = verify(pack, index, true).unwrap_err();
        assert_eq!(quick.to_string(), full.to_string());
        format!("{quick:#}")
    }
    #[test]
    fn verify_pack_passes_valid_packs_and_fails_every_single_byte_mutant() {
        let mut fixture = Fixture::new();
        let nvds = small_nvds(&mut fixture);
        let index = nvds.with_extension("index");
        let nvtex = small_nvtex(fixture.dir.path());
        let report = verify(&nvds, None, true).unwrap();
        assert_eq!(report, verify(&nvds, Some(&index), false).unwrap());
        assert_eq!(
            (report.format, report.entries, report.gdeflate, report.raw),
            ("NVDS1", 3, 2, 1)
        );
        assert_eq!(report.decoded_bytes, 70_340);
        assert_eq!(
            report.payload_bytes,
            fs::metadata(&nvds).unwrap().len() - 64
        );
        let report = verify(&nvtex, None, true).unwrap();
        assert_eq!(
            (report.format, report.entries, report.gdeflate, report.raw),
            ("NVTEX2", 3, 3, 0)
        );
        assert!(rejected(&nvtex, Some(&index)).contains("inside the pack"));

        for (target, pack, side) in [
            (&nvds, &nvds, Some(&index)),
            (&index, &nvds, Some(&index)),
            (&nvtex, &nvtex, None),
        ] {
            let good = fs::read(target).unwrap();
            assert!(good.len() >= 64 + 3 * 64);
            for at in 0..good.len() {
                let mut bad = good.clone();
                bad[at] ^= 1;
                fs::write(target, &bad).unwrap();
                rejected(pack, side.map(|p| p.as_path()));
            }
            for bad in [&good[..good.len() - 1], &[&good[..], &[0]].concat()[..]] {
                fs::write(target, bad).unwrap();
                rejected(pack, side.map(|p| p.as_path()));
            }
            fs::write(target, &good).unwrap();
            verify(pack, side.map(|p| p.as_path()), true).unwrap();
        }
        fs::write(&nvds, [0; 63]).unwrap();
        assert!(rejected(&nvds, None).contains("shorter"));
        fs::remove_file(&index).unwrap();
        fs::write(&nvds, fs::read(&nvtex).unwrap()).unwrap();
        verify(&nvds, None, true).unwrap();
        assert!(verify(&fixture.path("missing.pack"), None, true).is_err());
    }
    #[test]
    fn verify_pack_checks_index_bounds_behind_a_valid_digest() {
        let mut fixture = Fixture::new();
        let nvds = small_nvds(&mut fixture);
        let index = nvds.with_extension("index");
        let pack = fs::read(&nvds).unwrap();
        let side = fs::read(&index).unwrap();
        let attempt = |edit: Edit| {
            let (mut head, mut rows) = (pack[..64].to_vec(), side[64..].to_vec());
            edit(&mut head, &mut rows);
            reseal(&mut head, &pack[64..], &rows);
            fs::write(&nvds, [&head[..], &pack[64..]].concat()).unwrap();
            fs::write(&index, [&head[..], &rows[..]].concat()).unwrap();
            verify(&nvds, None, false).map_err(|e| format!("{e:#}"))
        };
        attempt(&|_, _| {}).unwrap();
        let row = 64;
        let grow = |rows: &mut Vec<u8>, at: usize| {
            let stored = u32::from_le_bytes(rows[at..at + 4].try_into().unwrap());
            rows[at..at + 4].copy_from_slice(&(stored + 5).to_le_bytes())
        };
        let cases: [(&str, Edit); 11] = [
            ("index row 2 is out of bounds", &|_, rows| grow(rows, 2 * row + 56)),
            ("index row 1 is out of bounds", &|_, rows| grow(rows, 56)),
            ("out of bounds", &|_, rows| rows[48] ^= 1),
            ("out of bounds", &|_, rows| {
                rows[row + 56..row + 60].fill(0)
            }),
            ("out of bounds", &|_, rows| {
                rows[row + 60..row + 64].copy_from_slice(&(MAX as u32 + 1).to_le_bytes())
            }),
            ("out of bounds", &|_, rows| {
                rows[2 * row + 56..2 * row + 60].copy_from_slice(&u32::MAX.to_le_bytes())
            }),
            ("repeats a key", &|_, rows| {
                let first = rows[..48].to_vec();
                rows[row..row + 48].copy_from_slice(&first)
            }),
            ("does not cover", &|_, rows| {
                let at = 2 * row + 56;
                let stored = u32::from_le_bytes(rows[at..at + 4].try_into().unwrap());
                rows[at..at + 4].copy_from_slice(&(stored - 1).to_le_bytes())
            }),
            ("bad pack header", &|head, _| head[8] += 1),
            ("bad pack header", &|head, rows| {
                head[8..16].fill(0);
                head[24..32].fill(0);
                rows.clear()
            }),
            ("does not match its header", &|head, _| head[16] ^= 1),
        ];
        for (i, (expected, edit)) in cases.into_iter().enumerate() {
            let err = attempt(edit).unwrap_err();
            assert!(err.contains(expected), "case {i}: {err}");
        }
        let err = attempt(&|head, _| head[..8].copy_from_slice(b"NVDS2\0\0\0")).unwrap_err();
        assert!(err.contains("unknown pack magic"), "{err}");
    }
    #[test]
    fn decode_check_catches_an_undecodable_stream_behind_a_valid_digest() {
        let mut fixture = Fixture::new();
        let nvds = small_nvds(&mut fixture);
        let index = nvds.with_extension("index");
        let nvtex = small_nvtex(fixture.dir.path());
        for (path, side) in [(&nvds, Some(&index)), (&nvtex, None)] {
            let mut pack = fs::read(path).unwrap();
            let end = u64::from_le_bytes(pack[16..24].try_into().unwrap()) as usize;
            let rows = match side {
                Some(side) => fs::read(side).unwrap()[64..].to_vec(),
                None => pack[end..].to_vec(),
            };
            let key = rows.len() / 3 - 16;
            let stored = u32::from_le_bytes(rows[key + 8..key + 12].try_into().unwrap()) as usize;
            let pages = 64 + 8 + 4 * 2;
            assert!(stored > pages - 64 + 32);
            pack[pages..64 + stored].fill(0xFF);
            let (head, body) = pack.split_at_mut(64);
            reseal(head, &body[..end - 64], &rows);
            fs::write(path, &pack).unwrap();
            if let Some(side) = side {
                fs::write(side, [&pack[..64], &rows[..]].concat()).unwrap();
            }
            verify(path, None, false).unwrap();
            let err = format!("{:#}", verify(path, None, true).unwrap_err());
            assert!(
                err.contains("index row 0") && err.contains("bad GDeflate page"),
                "{err}"
            );
        }
    }
    #[test]
    fn bcpack_only_skips_raw_rows_smaller_than_their_destination() {
        let tables = bcpack_test_encoder::uniform_tables();
        let (small, small_tiled) = bcpack_test_encoder::encode_bc4_blocks(4096, 0xCAFE);
        let (large, large_tiled) = bcpack_test_encoder::encode_bc4_blocks(20_000, 0xBEEF);
        let text = noise::prose(9000);
        let mut fixture = Fixture::new();
        fixture.row(&text[..100], 0, 4096, 0);
        fixture.row(&small, 0, small_tiled.len(), 4 << 1);
        fixture.row(&zlib(&text), 0, text.len(), 1);
        fixture.row(&zlib(&large), large.len(), large_tiled.len(), 1 | 4 << 1);
        fixture.row(&text[..2500], 0, 65_536, 0);
        let log = fixture.log();
        let keys = fixture.keys();
        let options = Options {
            bcpack_only: true,
            ..MEMORY
        };
        for (level, batch_bytes) in [(6, BATCH_BYTES), (9, 1)] {
            let out = fixture.path(&format!("bcpack{level}.pack"));
            let options = Options { level, ..options };
            let counts = bake_counted(&log, &out, options, &tables, batch_bytes).unwrap();
            let baked = entries(&out, true);
            let raw = baked.iter().filter(|e| e.stored == e.bytes.len()).count();
            assert_eq!(
                counts,
                Counts {
                    total_rows: 5,
                    bcpack_kept: 2,
                    raw_skipped: 2,
                    zlib_skipped: 1,
                    skipped: 0,
                    raw_fallback: raw,
                    encode_errors: 0,
                }
            );
            assert_eq!(baked.len(), 2);
            assert_eq!((&baked[0].key, &baked[1].key), (&keys[1], &keys[3]));
            assert!(baked[0].bytes == small_tiled);
            assert!(baked[1].bytes == large_tiled);
            let report = verify(&out, None, true).unwrap();
            assert_eq!((report.format, report.entries), ("NVDS1", 2));
        }
        let everything = fixture.path("everything.pack");
        let err = bake_counted(&log, &everything, MEMORY, &tables, BATCH_BYTES).unwrap_err();
        assert_eq!(err.to_string(), "request line 1");
    }
    #[test]
    fn archive_handles_are_bounded_and_evicted_archives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let text = noise::prose(40_000);
        let packed = zlib(&text[..9000]);
        let archives: Vec<PathBuf> = (0..9usize)
            .map(|i| {
                let path = dir.path().join(format!("archive{i}"));
                let body = [
                    &text[i * 1000..i * 1000 + 20_000],
                    &packed[..],
                    &noise::bytes(3000 + i, 254)[..],
                ]
                .concat();
                fs::write(&path, body).unwrap();
                path
            })
            .collect();
        let mut lines = vec![];
        let mut expected: Vec<(Vec<u8>, Vec<u8>)> = vec![];
        for round in 0..5usize {
            for (i, path) in archives.iter().enumerate() {
                let (offset, src, dst, flag, bytes) = match (round + i) % 3 {
                    0 => {
                        let (at, n) = (round * 100, 5000 + round);
                        let from = i * 1000 + at;
                        (at, n, n, 0, text[from..from + n].to_vec())
                    }
                    1 => (20_000, packed.len(), 9000, 1, text[..9000].to_vec()),
                    _ => {
                        let n = 3000 + i;
                        (20_000 + packed.len(), n, n, 0, noise::bytes(n, 254))
                    }
                };
                let key = memory_key(path, offset as u64, src, dst, flag);
                lines.push(format!("{}\tarchive{i}", hex_encode(&key)));
                if expected.iter().all(|(seen, _)| *seen != key) {
                    expected.push((key, bytes));
                }
            }
        }
        assert!(expected.len() < lines.len());
        let log = dir.path().join("log.tsv");
        fs::write(&log, lines.join("\n")).unwrap();
        let tables = tables();
        let files = |out: &Path| {
            (
                fs::read(out).unwrap(),
                fs::read(out.with_extension("index")).unwrap(),
            )
        };
        let reference = dir.path().join("reference.pack");
        let counts =
            bake_bounded(&log, &reference, MEMORY, &tables, BATCH_BYTES, SOURCES).unwrap();
        let baked = entries(&reference, true);
        assert_eq!(baked.len(), expected.len());
        for (entry, (key, bytes)) in baked.iter().zip(&expected) {
            assert!(entry.key == *key && entry.bytes == *bytes);
        }
        for (run, (threads, batch_bytes, sources)) in [
            (1, BATCH_BYTES, 1),
            (8, BATCH_BYTES, 1),
            (8, BATCH_BYTES, 2),
            (8, 1, 3),
            (8, 30_000, 4),
            (24, BATCH_BYTES, 8),
            (8, BATCH_BYTES, 0),
        ]
        .into_iter()
        .enumerate()
        {
            let out = dir.path().join(format!("bounded{run}.pack"));
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let bounded = pool
                .install(|| bake_bounded(&log, &out, MEMORY, &tables, batch_bytes, sources))
                .unwrap();
            assert_eq!(bounded, counts);
            assert!(files(&out) == files(&reference), "run {run}");
        }

        let mut planner = Planner {
            dir: dir.path(),
            limit: 3,
            sources: HashMap::new(),
            identities: HashMap::new(),
        };
        let mut counts = Counts::default();
        let mut pinned: Vec<Job> = lines[..3]
            .iter()
            .map(|row| planner.memory(1, row, false, &mut counts).unwrap().unwrap())
            .collect();
        assert!(planner.crowded());
        assert_eq!(planner.sources.len(), 3);
        pinned.remove(1);
        assert!(!planner.crowded());
        assert_eq!(planner.sources.len(), 2);
        assert!(!planner.sources.contains_key(&archives[1]));
        planner.limit = 1;
        assert!(planner.crowded());
        drop(pinned);
        assert!(!planner.crowded());
        assert!(planner.sources.is_empty());
    }
    #[test]
    fn verify_pack_checks_the_digest_before_it_reads_index_rows() {
        let mut fixture = Fixture::new();
        let nvds = small_nvds(&mut fixture);
        let index = nvds.with_extension("index");
        let pack = fs::read(&nvds).unwrap();
        let mut side = fs::read(&index).unwrap();
        side[64 + 56..64 + 60].fill(0);
        fs::write(&index, &side).unwrap();
        assert!(rejected(&nvds, None).contains("BLAKE3 mismatch"));
        let mut head = pack[..64].to_vec();
        reseal(&mut head, &pack[64..], &side[64..]);
        fs::write(&nvds, [&head[..], &pack[64..]].concat()).unwrap();
        fs::write(&index, [&head[..], &side[64..]].concat()).unwrap();
        assert!(rejected(&nvds, None).contains("index row 0 is out of bounds"));

        let nvtex = small_nvtex(fixture.dir.path());
        let mut pack = fs::read(&nvtex).unwrap();
        let end = u64::from_le_bytes(pack[16..24].try_into().unwrap()) as usize;
        pack[end + 76..end + 80].fill(0);
        fs::write(&nvtex, &pack).unwrap();
        assert!(rejected(&nvtex, None).contains("BLAKE3 mismatch"));
        let (head, body) = pack.split_at_mut(64);
        reseal(head, &body[..end - 64], &body[end - 64..]);
        fs::write(&nvtex, &pack).unwrap();
        assert!(rejected(&nvtex, None).contains("index row 0 is out of bounds"));
    }
    fn wrong_size_sidecar(sizes: impl Fn(u64) -> Vec<u64>) {
        let mut fixture = Fixture::new();
        let nvds = small_nvds(&mut fixture);
        let index = nvds.with_extension("index");
        let good = fs::metadata(&index).unwrap().len();
        let resize = |len: u64| {
            let file = fs::OpenOptions::new().write(true).open(&index).unwrap();
            file.set_len(len).unwrap();
        };
        for len in sizes(good) {
            resize(len);
            for side in [None, Some(index.as_path())] {
                let err = rejected(&nvds, side);
                assert!(
                    err.contains("index size does not match the pack header"),
                    "{len}: {err}"
                );
            }
        }
        fs::remove_file(&index).unwrap();
        assert!(rejected(&nvds, None).contains("opening"));
    }
    #[test]
    fn verify_pack_rejects_a_wrong_size_sidecar_by_its_length_alone() {
        wrong_size_sidecar(|good| vec![good - 1, good + 1, good + 4096]);
    }
    #[cfg(unix)]
    #[test]
    fn verify_pack_rejects_a_sparse_terabyte_sidecar_without_reading_it() {
        wrong_size_sidecar(|_| vec![1 << 40]);
    }
    #[test]
    fn nvtex2_bc7_full_chain_matches_independent_linear_bytes() {
        use larp_formats::texture::{Dimension, Swizzle, TextureDesc};
        let tmp = tempfile::tempdir().unwrap();
        let desc = TextureDesc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 256,
            depth_or_array: 1,
            mips: 0,
            format: 98,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        };
        let mut sample = tex::generate_tiled_and_linear_fixture(
            &desc,
            812,
            tex::SyntheticProfile::StructuredGame,
        )
        .unwrap();
        let last = sample.footprints.last().unwrap();
        assert!(
            sample
                .footprints
                .iter()
                .all(|fp| fp.row_pitch % 256 == 0 && fp.subresource_offset % 512 == 0)
        );
        sample
            .linear
            .truncate(last.subresource_offset as usize + 16);
        fs::write(tmp.path().join("tex"), &sample.tiled).unwrap();
        let log = tmp.path().join("log.jsonl");
        fs::write(&log,serde_json::json!({"file_path":"tex","raw_size":sample.tiled.len(),"width":512,"height":256,"format":"BC7","swizzle_mode":"SW_64KB_S"}).to_string()).unwrap();
        for level in [6, 9] {
            let out = tmp.path().join(format!("textures{level}.nvtex"));
            let options = Options { level, ..TEXTURE };
            assert_eq!(counted(&log, &out, options).unwrap().total_rows, 1);
            let (key, bytes) = payload(&out, false);
            assert_eq!(
                crate::store::TextureKey::from_bytes(&key).unwrap().format,
                98
            );
            assert!(bytes == sample.linear);
            verify(&out, None, true).unwrap();
        }
    }
}
