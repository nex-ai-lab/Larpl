//! Offline `.ttpf` texture packs: `verify-ttpf` checks every texture record
//! of every archive against its blocks, `ttpf-bake` writes one `NVTXP001`
//! pack per archive (`larp_formats::texpack`), and [`verify_pack`] checks
//! one.
use crate::{
    gdeflate,
    pack::read_exact_at,
    texture_bake::{self as tex, InputEncoding},
};
use anyhow::{Context, Result, bail, ensure};
use larp_formats::{
    bcpack,
    texpack::{self, HEADER, Header, MOST, Pack, SEALED, Source, Unit},
    ttpf::{Archive, Block, Encoding, Placed, Span},
};
use rayon::prelude::*;
use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::mpsc::sync_channel,
    thread,
};

pub const DEFAULT_LEVEL: u8 = 2;
pub const DEFAULT_BATCH_MIB: usize = 256;
pub const FILETIME_UNIX_EPOCH: u64 = 116_444_736_000_000_000;

#[derive(Clone, Debug)]
pub struct Options {
    pub level: u8,
    pub only: Option<String>,
    pub force: bool,
    pub verify_tiles: bool,
    pub verify_after_write: bool,
    pub threads: Option<usize>,
    pub batch_bytes: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            level: DEFAULT_LEVEL,
            only: None,
            force: false,
            verify_tiles: cfg!(test),
            verify_after_write: false,
            threads: None,
            batch_bytes: DEFAULT_BATCH_MIB << 20,
        }
    }
}

/// Every `.ttpf` under `game_dir` whose relative path `only` selects, in
/// path order, with its relative path.
pub fn archives(game_dir: &Path, only: Option<&str>) -> Result<Vec<(PathBuf, String)>> {
    let mut found = vec![];
    walk(game_dir, &mut found).with_context(|| format!("listing {}", game_dir.display()))?;
    found.sort();
    let mut out = vec![];
    for path in found {
        let rel = path
            .strip_prefix(game_dir)
            .unwrap_or(&path)
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        if only.is_none_or(|pattern| selects(pattern, &rel)) {
            out.push((path, rel));
        }
    }
    Ok(out)
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            walk(&path, out)?;
        } else if path
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("ttpf"))
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Case-insensitive: a pattern with `*` or `?` matches the whole relative
/// path or its file name; any other pattern matches a substring.
pub fn selects(pattern: &str, rel: &str) -> bool {
    let (pattern, rel) = (
        pattern.replace('\\', "/").to_lowercase(),
        rel.replace('\\', "/").to_lowercase(),
    );
    if !pattern.contains(['*', '?']) {
        return rel.contains(&pattern);
    }
    let name = rel.rsplit('/').next().unwrap_or(&rel);
    glob(pattern.as_bytes(), rel.as_bytes()) || glob(pattern.as_bytes(), name.as_bytes())
}

fn glob(pattern: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while t < text.len() {
        if p < pattern.len() && (pattern[p] == b'?' || pattern[p] == text[t]) {
            p += 1;
            t += 1;
        } else if p < pattern.len() && pattern[p] == b'*' {
            star = Some((p, t));
            p += 1;
        } else if let Some((sp, st)) = star {
            p = sp + 1;
            t = st + 1;
            star = Some((sp, st + 1));
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|&c| c == b'*')
}

#[cfg(windows)]
pub fn filetime(meta: &std::fs::Metadata) -> Result<u64> {
    use std::os::windows::fs::MetadataExt;
    Ok(meta.last_write_time())
}

#[cfg(not(windows))]
pub fn filetime(meta: &std::fs::Metadata) -> Result<u64> {
    let since = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?;
    Ok(since.as_secs() * 10_000_000 + u64::from(since.subsec_nanos() / 100) + FILETIME_UNIX_EPOCH)
}

/// The archive's table and records, and what a pack of it records about it.
pub fn open_archive(path: &Path) -> Result<(File, Archive, Source)> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let meta = file.metadata()?;
    let mut table = blake3::Hasher::new();
    let archive = Archive::read(meta.len(), |at, out| {
        read_exact_at(&file, out, at)?;
        table.update(&at.to_le_bytes());
        table.update(out);
        Ok(())
    })
    .with_context(|| format!("reading {}", path.display()))?;
    let source = Source {
        len: meta.len(),
        time: filetime(&meta)?,
        table: *table.finalize().as_bytes(),
    };
    Ok((file, archive, source))
}

fn inflate(src: &[u8], out: &mut [u8]) -> Result<usize> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let status = state
        .decompress(src, out, zlib_rs::InflateFlush::Finish)
        .map_err(|e| anyhow::anyhow!("zlib: {e:?}"))?;
    match status {
        zlib_rs::Status::StreamEnd => Ok(state.total_out() as usize),
        _ => bail!(
            "zlib stream does not end inside {} bytes (status {status:?})",
            out.len()
        ),
    }
}

fn inflate_whole(src: &[u8]) -> Result<Vec<u8>> {
    let mut stream = vec![];
    flate2::read::ZlibDecoder::new(src)
        .take(u64::from(MOST) + 1)
        .read_to_end(&mut stream)
        .context("zlib")?;
    ensure!(
        stream.len() <= MOST as usize,
        "zlib stream over {MOST} bytes"
    );
    Ok(stream)
}

/// Unpacks one archive block into `out` (its `size` bytes) as the title's
/// storage requests do: a raw block is its first bytes, a zlib stream may
/// end early, and what neither reaches is zero.
pub fn decode_block(
    block: &Block,
    src: &[u8],
    out: &mut [u8],
    tables: &bcpack::Tables,
) -> Result<()> {
    ensure!(out.len() == block.size as usize, "block buffer size");
    let bc = |stream: &[u8], bc: u8, out: &mut [u8]| -> Result<()> {
        let tiled = tex::decode_xbox_payload(
            stream,
            InputEncoding::Bcpack,
            out.len(),
            Some(bc),
            None,
            tables,
        )?;
        out.copy_from_slice(&tiled);
        Ok(())
    };
    match block.encoding() {
        Encoding::Raw => {
            let n = src.len().min(out.len());
            out[..n].copy_from_slice(&src[..n]);
            out[n..].fill(0);
        }
        Encoding::Zlib => {
            let n = inflate(src, out)?;
            out[n..].fill(0);
        }
        Encoding::Bcpack(f) => bc(src, f, out)?,
        Encoding::ZlibBcpack(f) => bc(&inflate_whole(src)?, f, out)?,
    }
    Ok(())
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ArchiveCheck {
    pub textures: usize,
    pub parts: usize,
    pub blocks: usize,
    pub encodings: [usize; 4],
    pub errors: Vec<String>,
}

fn encoding_slot(e: Encoding) -> usize {
    match e {
        Encoding::Raw => 0,
        Encoding::Zlib => 1,
        Encoding::Bcpack(_) => 2,
        Encoding::ZlibBcpack(_) => 3,
    }
}

fn footprint_error(archive: &Archive, span: &Span, placed: &Placed) -> Option<String> {
    let record = &archive.records[span.index as usize];
    for part in &placed.parts {
        let Some((levels, size)) = texpack::places(record, part.levels.clone()) else {
            return Some("no D3D12 footprint for its format".into());
        };
        if size == 0 || size > u64::from(MOST) {
            return Some(format!("a unit of {size} bytes"));
        }
        let mut end = 0;
        for l in &levels {
            let fits = l.offset % 512 == 0
                && l.offset >= end
                && l.row_pitch % 256 == 0
                && l.row_pitch >= l.row_bytes
                && l.rows * l.depth > 0;
            if !fits {
                return Some(format!("a footprint off the D3D12 rules: {l:?}"));
            }
            end = l.offset
                + u64::from(l.row_pitch) * u64::from(l.rows * l.depth - 1)
                + u64::from(l.row_bytes);
        }
        if end != size {
            return Some("footprint end does not match its size".into());
        }
    }
    None
}

/// Checks every record of the archive against its blocks and the D3D12
/// footprints of its parts.
pub fn check_archive(path: &Path) -> Result<ArchiveCheck> {
    let (file, archive, source) = open_archive(path)?;
    drop(file);
    let mut report = ArchiveCheck {
        blocks: archive.blocks.len(),
        ..Default::default()
    };
    let first = archive.blocks.first().map_or(archive.size, |b| b.position);
    if first > archive.size || !first.is_multiple_of(4096) {
        report.errors.push(format!(
            "blocks start at {first:#x}, the archive ends at {:#x}",
            archive.size
        ));
    }
    let mut next = first;
    for b in &archive.blocks {
        report.encodings[encoding_slot(b.encoding())] += 1;
        if b.position != next {
            report.errors.push(format!(
                "block at {:#x} does not follow {next:#x}",
                b.position
            ));
        }
        next = b.end();
        if b.at + u64::from(b.packed) > source.len {
            report
                .errors
                .push(format!("block at {:#x} runs past the file", b.position));
        }
    }
    if next != archive.size {
        report.errors.push(format!(
            "blocks end at {next:#x}, the archive at {:#x}",
            archive.size
        ));
    }
    for span in archive.spans() {
        report.textures += 1;
        let words = archive.records[span.index as usize].words;
        match archive.check(&span) {
            Ok(placed) => {
                report.parts += placed.parts.len();
                if let Some(why) = footprint_error(&archive, &span, &placed) {
                    report
                        .errors
                        .push(format!("record {} {words:08x?}: {why}", span.index));
                }
            }
            Err(fault) => report
                .errors
                .push(format!("record {} {words:08x?}: {fault}", span.index)),
        }
    }
    Ok(report)
}

struct Baked {
    stream: Vec<u8>,
    unit: Unit,
}

struct Ctx<'a> {
    archive: &'a Archive,
    level: u8,
    tables: &'a bcpack::Tables,
    verify_tiles: bool,
}

fn texture_bytes(ctx: &Ctx, file: &File, span: &Span) -> Result<Vec<u8>> {
    let blocks = ctx.archive.blocks_in(span.start, span.end);
    let from = blocks.iter().map(|b| b.at).min().context("no blocks")?;
    let to = blocks
        .iter()
        .map(|b| b.at + u64::from(b.packed))
        .max()
        .context("no blocks")?;
    let mut packed = vec![0; usize::try_from(to - from)?];
    read_exact_at(file, &mut packed, from)?;
    let mut texture = vec![0; usize::try_from(span.end - span.start)?];
    for b in blocks {
        let src = &packed[(b.at - from) as usize..][..b.packed as usize];
        let out = &mut texture[(b.position - span.start) as usize..][..b.size as usize];
        decode_block(b, src, out, ctx.tables)
            .with_context(|| format!("block at {:#x} ({:?})", b.position, b.encoding()))?;
    }
    Ok(texture)
}

fn bake_texture(ctx: &Ctx, file: &File, span: &Span, placed: &Placed) -> Result<Vec<Baked>> {
    let record = &ctx.archive.records[span.index as usize];
    let texture = texture_bytes(ctx, file, span)?;
    placed
        .parts
        .par_iter()
        .map(|part| {
            let mut linear = vec![];
            texpack::untile(record, placed, part, &texture, &mut linear).map_err(|e| {
                anyhow::anyhow!("untile entry {} slice {}: {e:?}", part.entry, part.slice)
            })?;
            ensure!(
                (1..=MOST as usize).contains(&linear.len()),
                "a unit of {} bytes",
                linear.len()
            );
            let stream = gdeflate::encode_tiles(&linear, ctx.level, ctx.verify_tiles)?;
            Ok(Baked {
                unit: Unit {
                    at: 0,
                    stored: u32::try_from(stream.len())?,
                    size: linear.len() as u32,
                    crc: texpack::crc32(&linear),
                    slice: u16::try_from(part.slice)?,
                    entry: u8::try_from(part.entry)?,
                    first: u8::try_from(part.levels.start)?,
                    levels: u8::try_from(part.levels.len())?,
                },
                stream,
            })
        })
        .collect()
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ArchiveBaked {
    pub kept: bool,
    pub textures: usize,
    pub units: usize,
    pub linear_bytes: u64,
    pub packed_bytes: u64,
    pub source_bytes: u64,
    pub size: u64,
    pub seal: [u8; 32],
}

/// Where the pack of the archive at `rel` goes.
pub fn pack_path(out_dir: &Path, rel: &str) -> PathBuf {
    let mut path = out_dir.join(rel);
    path.set_extension("txp");
    path
}

fn part_path(out: &Path) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

fn read_header(file: &File) -> Result<Header> {
    let mut bytes = [0; HEADER];
    read_exact_at(file, &mut bytes, 0)?;
    let header = Header::decode(&bytes)?;
    ensure!(
        header.file_len == file.metadata()?.len(),
        "pack size does not match its header"
    );
    ensure!(header.seal != [0; 32], "pack has no seal");
    Ok(header)
}

/// Bake a single archive or keep its current pack. Use `verify_after_write`
/// to check the entire payload of a pack before keeping or publishing it.
pub fn bake_archive(
    path: &Path,
    out: &Path,
    options: &Options,
    tables: &bcpack::Tables,
) -> Result<ArchiveBaked> {
    check_options(options)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads.unwrap_or(0))
        .build()?;
    bake_archive_in_pool(path, out, options, tables, &pool)
}

fn bake_archive_in_pool(
    path: &Path,
    out: &Path,
    options: &Options,
    tables: &bcpack::Tables,
    pool: &rayon::ThreadPool,
) -> Result<ArchiveBaked> {
    let (_, archive, source) = open_archive(path)?;
    if !options.force
        && let Ok(header) = File::open(out)
            .map_err(anyhow::Error::from)
            .and_then(|f| read_header(&f))
        && header.source == source
        && header.level == options.level
        && (!options.verify_after_write
            || pool
                .install(|| verify_pack(out, options.verify_tiles))
                .is_ok())
    {
        return Ok(ArchiveBaked {
            kept: true,
            units: header.units as usize,
            size: header.file_len,
            seal: header.seal,
            source_bytes: source.len,
            ..Default::default()
        });
    }
    let mut planned = vec![];
    for span in archive.spans() {
        let placed = archive.check(&span).map_err(|fault| {
            anyhow::anyhow!(
                "record {} {:08x?}: {fault}",
                span.index,
                archive.records[span.index as usize].words
            )
        })?;
        planned.push((span, placed));
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = part_path(out);
    let result = write_pack(
        &part,
        path,
        Ctx {
            archive: &archive,
            level: options.level,
            tables,
            verify_tiles: options.verify_tiles,
        },
        source,
        &planned,
        options,
        pool,
    )
    .and_then(|report| {
        std::fs::rename(&part, out)
            .with_context(|| format!("renaming {} to {}", part.display(), out.display()))?;
        Ok(report)
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    result
}

fn write_pack(
    part: &Path,
    archive_path: &Path,
    ctx: Ctx<'_>,
    source: Source,
    planned: &[(Span, Placed)],
    options: &Options,
    pool: &rayon::ThreadPool,
) -> Result<ArchiveBaked> {
    let mut out = File::create(part).with_context(|| format!("creating {}", part.display()))?;
    out.write_all(&[0; HEADER])?;
    let mut digest = blake3::Hasher::new();
    let mut pack = Pack {
        level: ctx.level,
        source,
        ..Default::default()
    };
    let mut at = HEADER as u64;
    let mut report = ArchiveBaked {
        source_bytes: source.len,
        ..Default::default()
    };
    const WRITE_BYTES: usize = 8 << 20;
    let mut buffer = Vec::with_capacity(WRITE_BYTES);
    let mut flush = |out: &mut File, buffer: &mut Vec<u8>| -> Result<()> {
        out.write_all(buffer)?;
        // Avoid scheduling work on the compression pool for small writes.
        if buffer.len() >= WRITE_BYTES / 2 {
            pool.install(|| {
                digest.update_rayon(buffer);
            });
        } else {
            digest.update(buffer);
        }
        buffer.clear();
        Ok(())
    };
    thread::scope(|scope| -> Result<()> {
        // One batch is written while the next is compressed. The rendezvous
        // bounds memory and leaves the Rayon pool free of channel waits.
        let (send, receive) = sync_channel(0);
        let producer = scope.spawn(|| -> Result<()> {
            let send = send;
            let mut remaining = planned;
            while !remaining.is_empty() {
                let mut bytes = 0;
                let end = remaining
                    .iter()
                    .position(|(span, _)| {
                        bytes += (span.end - span.start) as usize;
                        bytes >= options.batch_bytes
                    })
                    .map_or(remaining.len(), |i| i + 1);
                let (batch, rest) = remaining.split_at(end);
                let baked: Vec<Vec<Baked>> = pool.install(|| {
                    batch
                        .par_iter()
                        .map_init(
                            || File::open(archive_path),
                            |file, (span, placed)| {
                                let file = file.as_ref().map_err(|e| {
                                    anyhow::anyhow!("opening {}: {e}", archive_path.display())
                                })?;
                                bake_texture(&ctx, file, span, placed).with_context(|| {
                                    format!(
                                        "record {} {:08x?}",
                                        span.index, ctx.archive.records[span.index as usize].words
                                    )
                                })
                            },
                        )
                        .collect::<Result<_>>()
                })?;
                if send.send((batch, baked)).is_err() {
                    break;
                }
                remaining = rest;
            }
            Ok(())
        });
        let written = (|| -> Result<()> {
            for (batch, baked) in &receive {
                for ((span, _), baked) in batch.iter().zip(baked) {
                    pack.textures.push(texpack::Texture {
                        record: ctx.archive.records[span.index as usize],
                        index: span.index,
                        first: pack.units.len() as u32,
                        units: baked.len() as u32,
                    });
                    for mut b in baked {
                        b.unit.at = at;
                        for chunk in b.stream.chunks(WRITE_BYTES) {
                            if buffer.len() + chunk.len() > WRITE_BYTES {
                                flush(&mut out, &mut buffer)?;
                            }
                            buffer.extend_from_slice(chunk);
                        }
                        at += b.stream.len() as u64;
                        report.linear_bytes += u64::from(b.unit.size);
                        report.packed_bytes += b.stream.len() as u64;
                        pack.units.push(b.unit);
                    }
                }
            }
            Ok(())
        })();
        drop(receive);
        let compressed = producer
            .join()
            .map_err(|_| anyhow::anyhow!("texture compression thread stopped"))?;
        written?;
        compressed
    })?;
    flush(&mut out, &mut buffer)?;
    let index = pack.index();
    out.write_all(&index)?;
    pool.install(|| {
        digest.update_rayon(&index);
    });
    let open = pack.header(at, [0; 32]).encode();
    digest.update(&open[..SEALED]);
    let header = pack.header(at, *digest.finalize().as_bytes());
    out.seek(SeekFrom::Start(0))?;
    out.write_all(&header.encode())?;
    out.sync_all()?;
    drop(out);
    ensure!(
        read_header(&File::open(part)?)? == header,
        "the written pack header does not read back"
    );
    if options.verify_after_write {
        pool.install(|| verify_pack(part, options.verify_tiles))?;
    }
    report.textures = pack.textures.len();
    report.units = pack.units.len();
    report.size = header.file_len;
    report.seal = header.seal;
    Ok(report)
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Summary {
    pub archives: usize,
    pub baked: usize,
    pub kept: usize,
    pub textures: usize,
    pub units: usize,
    pub source_bytes: u64,
    pub linear_bytes: u64,
    pub packed_bytes: u64,
    pub threads: usize,
}

fn check_options(options: &Options) -> Result<()> {
    ensure!(
        gdeflate::LEVELS.contains(&options.level),
        "GDeflate level {} is outside 1..=12",
        options.level
    );
    ensure!(options.batch_bytes > 0, "the batch budget is zero");
    Ok(())
}

/// Bakes every selected archive under `game_dir` into `out_dir`, one at a
/// time, each on every worker thread.
pub fn bake(game_dir: &Path, out_dir: &Path, options: &Options) -> Result<Summary> {
    let tables = bcpack::Tables::builtin().map_err(|e| anyhow::anyhow!("{}", e.0))?;
    bake_with(game_dir, out_dir, options, &tables, |_, _| {})
}

pub fn bake_with(
    game_dir: &Path,
    out_dir: &Path,
    options: &Options,
    tables: &bcpack::Tables,
    mut each: impl FnMut(&str, &ArchiveBaked),
) -> Result<Summary> {
    check_options(options)?;
    let found = archives(game_dir, options.only.as_deref())?;
    ensure!(
        !found.is_empty(),
        "no .ttpf archives selected under {}",
        game_dir.display()
    );
    let mut outs = HashSet::new();
    for (_, rel) in &found {
        let out = pack_path(out_dir, rel).to_string_lossy().to_lowercase();
        ensure!(
            outs.insert(out),
            "two archives would share the pack of {rel}"
        );
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads.unwrap_or(0))
        .build()?;
    let mut summary = Summary {
        archives: found.len(),
        threads: pool.current_num_threads(),
        ..Default::default()
    };
    for (path, rel) in &found {
        let out = pack_path(out_dir, rel);
        let one = bake_archive_in_pool(path, &out, options, tables, &pool)
            .with_context(|| format!("baking {rel}"))?;
        each(rel, &one);
        if one.kept {
            summary.kept += 1;
        } else {
            summary.baked += 1;
            summary.textures += one.textures;
            summary.units += one.units;
        }
        summary.source_bytes += one.source_bytes;
        summary.linear_bytes += one.linear_bytes;
        summary.packed_bytes += one.packed_bytes;
    }
    Ok(summary)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxpVerified {
    pub textures: usize,
    pub units: usize,
    pub level: u8,
    pub source: Source,
    pub payload_bytes: u64,
    pub decoded_bytes: u64,
    pub blake3: String,
}

pub fn is_txp(path: &Path) -> Result<bool> {
    let mut magic = [0; 8];
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    if file.metadata()?.len() < 8 {
        return Ok(false);
    }
    read_exact_at(&file, &mut magic, 0)?;
    Ok(magic == texpack::MAGIC)
}

/// Checks an `NVTXP001` pack: its header, its length, the full BLAKE3, every
/// index row against its record, and the tile layout of every GDeflate
/// stream. `decode_check` also decodes every stream and compares its CRC-32.
pub fn verify_pack(path: &Path, decode_check: bool) -> Result<TxpVerified> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let header = read_header(&file)?;
    let data = unsafe { memmap2::Mmap::map(&file)? };
    let end = header.payload_end as usize;
    let index = &data[end..];
    let digest = blake3::Hasher::new()
        .update_rayon(&data[HEADER..])
        .update(&data[..SEALED])
        .finalize();
    ensure!(digest.as_bytes() == &header.seal, "BLAKE3 mismatch");
    let pack = Pack::decode(&header, index)?;
    let broken = pack
        .units
        .par_iter()
        .enumerate()
        .filter_map(|(i, u)| {
            let stream = &data[u.at as usize..][..u.stored as usize];
            let size = u.size as usize;
            let checked = if decode_check {
                gdeflate::decode(stream, size).and_then(|bytes| {
                    ensure!(texpack::crc32(&bytes) == u.crc, "CRC-32 mismatch");
                    Ok(())
                })
            } else {
                gdeflate::inspect(stream, size, false)
            };
            checked.err().map(|e| (i, e))
        })
        .min_by_key(|(i, _)| *i);
    if let Some((i, e)) = broken {
        return Err(e.context(format!("GDeflate unit {i}")));
    }
    Ok(TxpVerified {
        textures: pack.textures.len(),
        units: pack.units.len(),
        level: pack.level,
        source: pack.source,
        payload_bytes: header.payload_end - HEADER as u64,
        decoded_bytes: pack.units.iter().map(|u| u64::from(u.size)).sum(),
        blake3: digest.to_hex().to_string(),
    })
}

/// Builds `.ttpf` archives for tests: the title's record words, tiled bytes
/// and the encoding of each block.
pub mod synthetic {
    use crate::texture_bake::bcpack_test_encoder::encode_bc4_blocks;
    use larp_formats::ttpf::{Placed, Record};
    use std::io::Write;

    pub const RETAIL: [[u32; 4]; 4] = [
        [0x60FF_C3FF, 0x0020_031B, 0xA9E, 0],
        [0x607F_C1FF, 0x00A0_0A9A, 0x1B63, 0],
        [0x60FF_C3FF, 0x0220_0243, 0xA060_0737, 0x00B0_0106],
        [0x600F_C03F, 0x0A40_1711, 0x28C0_0570, 0],
    ];

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Enc {
        Raw,
        RawShort,
        Zlib,
        ZlibShort,
        Bcpack,
        ZlibBcpack,
    }

    pub struct Texture {
        pub words: [u32; 4],
        pub tiled: Vec<u8>,
        pub encodings: Vec<Enc>,
        pub block_bytes: u64,
    }

    pub struct Built {
        pub file: Vec<u8>,
        pub records: Vec<Record>,
        pub tiled: Vec<Vec<u8>>,
    }

    pub fn placed(words: [u32; 4]) -> Placed {
        Record { words }
            .parts()
            .expect("a retail record has places")
    }

    /// Tiled bytes of the record's whole layout, from a pattern.
    pub fn tiled(words: [u32; 4], salt: usize) -> Vec<u8> {
        let n = placed(words).bytes() as usize;
        (0..n)
            .map(|i| (i * 31 + i / 4099 + salt * 7) as u8)
            .collect()
    }

    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut z = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::default());
        z.write_all(data).unwrap();
        z.finish().unwrap()
    }

    fn entry(at: u64, position: u64, options: u32, padding: u64) -> u64 {
        assert!(at.is_multiple_of(256) && position.is_multiple_of(4096) && padding < 4096);
        let zlib = u64::from(options & 1);
        let bc = u64::from((options >> 1) & 7);
        (at >> 8) | zlib << 29 | bc << 26 | (position >> 12) << 30 | padding << 52
    }

    fn cuts(words: [u32; 4], len: u64, block_bytes: u64) -> Vec<(u64, u64)> {
        let p = placed(words);
        let mut edges: Vec<u64> = p.regions.iter().flat_map(|&(a, l)| [a, a + l]).collect();
        edges.push(len);
        edges.sort_unstable();
        edges.dedup();
        let mut blocks = vec![];
        let mut from = 0;
        for edge in edges {
            while from < edge {
                let to = edge.min(from + block_bytes);
                blocks.push((from, to));
                from = to;
            }
        }
        blocks
    }

    pub fn build(textures: Vec<Texture>) -> Built {
        build_at(0, textures)
    }

    /// Like [`build`], with the first block at `origin`, as in the title's
    /// archives, whose blocks start after the header.
    pub fn build_at(origin: u64, textures: Vec<Texture>) -> Built {
        assert!(origin.is_multiple_of(4096));
        let mut stored: Vec<(u64, u32, Vec<u8>, u64)> = vec![];
        let mut records = vec![];
        let mut tiled_out = vec![];
        let mut position = origin;
        for (t, mut tex) in textures.into_iter().enumerate() {
            let len = tex.tiled.len() as u64;
            assert_eq!(len % 4096, 0);
            let mut r = Record { words: tex.words };
            r.words[2] = (r.words[2] & !0x1F_FFFF) | (position >> 12) as u32;
            for (k, (from, to)) in cuts(tex.words, len, tex.block_bytes)
                .into_iter()
                .enumerate()
            {
                let enc = tex.encodings[k % tex.encodings.len()];
                let bytes = &mut tex.tiled[from as usize..to as usize];
                let size = bytes.len();
                let (options, data) = match enc {
                    Enc::Raw => (0, bytes.to_vec()),
                    Enc::RawShort => {
                        let keep = size.saturating_sub(512).max(256);
                        bytes[keep..].fill(0);
                        (0, bytes[..keep].to_vec())
                    }
                    Enc::Zlib => (1, zlib(bytes)),
                    Enc::ZlibShort => {
                        let keep = size / 2;
                        bytes[keep..].fill(0);
                        (1, zlib(&bytes[..keep]))
                    }
                    Enc::Bcpack | Enc::ZlibBcpack => {
                        let (stream, decoded) = encode_bc4_blocks(size / 8, (t * 1000 + k) as u64);
                        bytes.copy_from_slice(&decoded);
                        if enc == Enc::Bcpack {
                            (4 << 1, stream)
                        } else {
                            (1 | 4 << 1, zlib(&stream))
                        }
                    }
                };
                stored.push((position + from, options, data, size as u64));
            }
            records.push(r);
            tiled_out.push(tex.tiled);
            position += len;
        }
        let count = stored.len() + 1;
        let records_at = (24 + 8 * count as u64).next_multiple_of(256);
        let mut at = (records_at + 16 + 16 * records.len() as u64).next_multiple_of(256);
        let mut file = vec![0u8; at as usize];
        file[..4].copy_from_slice(b"RDS5");
        file[4..8].copy_from_slice(&((count + 1) as u32).to_le_bytes());
        file[8..12].copy_from_slice(&(position as u32).to_le_bytes());
        file[12..16].copy_from_slice(&((position >> 32) as u32).to_le_bytes());
        let mut entries = vec![];
        for (pos, options, data, _) in &stored {
            let next = (at + data.len() as u64).next_multiple_of(256);
            let padding = if *options == 0 {
                0
            } else {
                next - at - data.len() as u64
            };
            entries.push(entry(at, *pos, *options, padding));
            file.extend_from_slice(data);
            file.resize(next as usize, 0);
            at = next;
        }
        entries.push(entry(at, position, 0, 0));
        for (i, e) in entries.iter().enumerate() {
            file[24 + 8 * i..32 + 8 * i].copy_from_slice(&e.to_le_bytes());
        }
        let r = records_at as usize;
        file[r..r + 4].copy_from_slice(b"ETPF");
        file[r + 8..r + 12].copy_from_slice(&(records.len() as u32).to_le_bytes());
        for (i, rec) in records.iter().enumerate() {
            for (k, w) in rec.words.iter().enumerate() {
                let o = r + 16 + 16 * i + 4 * k;
                file[o..o + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        Built {
            file,
            records,
            tiled: tiled_out,
        }
    }

    /// The four retail forms, every block encoded by `encodings` in turn.
    pub fn retail_archive(salt: usize, encodings: &[Enc]) -> Built {
        build(
            RETAIL
                .into_iter()
                .enumerate()
                .map(|(i, words)| Texture {
                    words,
                    tiled: tiled(words, salt + i),
                    encodings: encodings.to_vec(),
                    block_bytes: 64 << 10,
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::synthetic::{Built, Enc, RETAIL, Texture, build, build_at, retail_archive, tiled};
    use super::*;
    use crate::gdeflate::noise;
    use crate::texture_bake::bcpack_test_encoder::{encode_bc4_blocks, uniform_tables};
    use larp_formats::ttpf::Storage;
    use std::fs;

    fn builtin() -> bcpack::Tables {
        bcpack::Tables::builtin().unwrap()
    }

    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut z = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::default());
        z.write_all(data).unwrap();
        z.finish().unwrap()
    }

    fn block(size: u32, options: u32) -> Block {
        Block {
            at: 0,
            packed: 1,
            position: 0,
            size,
            options,
        }
    }

    fn game(files: &[(&str, &[u8])]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (rel, bytes) in files {
            let path = dir.path().join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
        dir
    }

    fn run(game: &Path, out: &Path, options: &Options, tables: &bcpack::Tables) -> Result<Summary> {
        bake_with(game, out, options, tables, |_, _| {})
    }

    fn read_pack(path: &Path) -> (Pack, Vec<u8>) {
        let data = fs::read(path).unwrap();
        let header = Header::decode(&data[..HEADER]).unwrap();
        let pack = Pack::decode(&header, &data[header.payload_end as usize..]).unwrap();
        (pack, data)
    }

    fn units(path: &Path) -> Vec<Vec<u8>> {
        let (pack, data) = read_pack(path);
        pack.units
            .iter()
            .map(|u| {
                gdeflate::decode(&data[u.at as usize..][..u.stored as usize], u.size as usize)
                    .unwrap()
            })
            .collect()
    }

    fn untiled(built: &Built) -> Vec<Vec<u8>> {
        let mut all = vec![];
        for (r, tiled) in built.records.iter().zip(&built.tiled) {
            let p = r.parts().unwrap();
            for part in &p.parts {
                let mut out = vec![];
                texpack::untile(r, &p, part, tiled, &mut out).unwrap();
                all.push(out);
            }
        }
        all
    }

    #[test]
    fn decode_block_follows_the_title_for_all_four_encodings() {
        let tables = uniform_tables();
        let text = noise::prose(8192);
        let mut out = vec![0xAA; 8192];
        decode_block(&block(8192, 0), &text, &mut out, &tables).unwrap();
        assert_eq!(out, text);
        out.fill(0xAA);
        decode_block(&block(8192, 0), &text[..5000], &mut out, &tables).unwrap();
        assert_eq!(&out[..5000], &text[..5000]);
        assert!(out[5000..].iter().all(|&b| b == 0));
        out.fill(0xAA);
        decode_block(&block(8192, 1), &zlib(&text), &mut out, &tables).unwrap();
        assert_eq!(out, text);
        out.fill(0xAA);
        decode_block(&block(8192, 1), &zlib(&text[..3000]), &mut out, &tables).unwrap();
        assert_eq!(&out[..3000], &text[..3000]);
        assert!(out[3000..].iter().all(|&b| b == 0));
        let longer = zlib(&noise::prose(8193));
        assert!(decode_block(&block(8192, 1), &longer, &mut out, &tables).is_err());
        let whole = zlib(&text);
        let cut = &whole[..whole.len() / 2];
        assert!(decode_block(&block(8192, 1), cut, &mut out, &tables).is_err());
        let (stream, decoded) = encode_bc4_blocks(1024, 77);
        assert_eq!(decoded.len(), 8192);
        out.fill(0xAA);
        decode_block(&block(8192, 4 << 1), &stream, &mut out, &tables).unwrap();
        assert_eq!(out, decoded);
        out.fill(0xAA);
        decode_block(&block(8192, 1 | 4 << 1), &zlib(&stream), &mut out, &tables).unwrap();
        assert_eq!(out, decoded);
        assert!(decode_block(&block(8192, 1 | 4 << 1), &stream, &mut out, &tables).is_err());
        let whole = zlib(&stream);
        let cut = &whole[..whole.len() / 2];
        assert!(decode_block(&block(8192, 1 | 4 << 1), cut, &mut out, &tables).is_err());
        assert!(decode_block(&block(4096, 0), &text, &mut out, &tables).is_err());
    }

    #[test]
    fn packs_hold_the_untiled_bytes_of_all_three_storages() {
        let built = retail_archive(3, &[Enc::Raw, Enc::Zlib, Enc::RawShort, Enc::ZlibShort]);
        let tmp = game(&[("a/b.ttpf", &built.file)]);
        let out = tmp.path().join("packs");
        let summary = run(tmp.path(), &out, &Options::default(), &builtin()).unwrap();
        assert_eq!((summary.archives, summary.baked, summary.kept), (1, 1, 0));
        let pack = out.join("a/b.txp");
        let (index, _) = read_pack(&pack);
        let forms: Vec<_> = index.textures.iter().map(|t| t.record.storage()).collect();
        assert_eq!(
            forms,
            [
                Storage::Levels,
                Storage::Levels,
                Storage::Prefixes,
                Storage::Images
            ]
        );
        assert_eq!(
            index.textures.iter().map(|t| t.index).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        assert_eq!(
            index.textures.iter().map(|t| t.record).collect::<Vec<_>>(),
            built.records
        );
        let got = units(&pack);
        assert!(got == untiled(&built));
        assert_eq!(summary.units, got.len());
        assert_eq!(summary.textures, 4);
        for (u, bytes) in index.units.iter().zip(&got) {
            assert_eq!(u.crc, texpack::crc32(bytes));
        }
        let report = verify_pack(&pack, true).unwrap();
        assert_eq!(
            (report.textures, report.units, report.level),
            (4, got.len(), DEFAULT_LEVEL)
        );
        assert_eq!(
            report.decoded_bytes,
            got.iter().map(|u| u.len() as u64).sum::<u64>()
        );
        let (_, _, source) = open_archive(&tmp.path().join("a/b.ttpf")).unwrap();
        assert_eq!(report.source, source);
        assert_eq!(source.len, built.file.len() as u64);
    }

    #[test]
    fn bcpack_and_zlib_bcpack_blocks_bake_to_the_untiled_source() {
        let textures = RETAIL
            .into_iter()
            .enumerate()
            .map(|(i, words)| Texture {
                words,
                tiled: tiled(words, i),
                encodings: vec![Enc::Bcpack, Enc::Raw, Enc::ZlibBcpack, Enc::Zlib],
                block_bytes: 32 << 10,
            })
            .collect();
        let built = build(textures);
        let tmp = game(&[("bc.ttpf", &built.file)]);
        let check = check_archive(&tmp.path().join("bc.ttpf")).unwrap();
        assert!(check.errors.is_empty(), "{:?}", check.errors);
        assert!(
            check.encodings.iter().all(|&n| n > 0),
            "{:?}",
            check.encodings
        );
        let out = tmp.path().join("o");
        run(tmp.path(), &out, &Options::default(), &uniform_tables()).unwrap();
        assert!(units(&out.join("bc.txp")) == untiled(&built));
        verify_pack(&out.join("bc.txp"), true).unwrap();
    }

    #[test]
    fn thread_counts_and_batch_sizes_give_byte_identical_packs() {
        let mut textures: Vec<Texture> = RETAIL
            .into_iter()
            .enumerate()
            .map(|(i, words)| Texture {
                words,
                tiled: tiled(words, 9 + i),
                encodings: vec![Enc::Zlib, Enc::Raw],
                block_bytes: 64 << 10,
            })
            .collect();
        let n = tiled(RETAIL[1], 0).len();
        textures.push(Texture {
            words: RETAIL[1],
            tiled: noise::bytes(n, 256),
            encodings: vec![Enc::Raw],
            block_bytes: 1 << 20,
        });
        let built = build(textures);
        let tmp = game(&[("t.ttpf", &built.file)]);
        let mut packs = vec![];
        for (threads, batch_bytes) in [(1, 256 << 20), (8, 1), (24, 300_000), (8, 256 << 20)] {
            let out = tmp.path().join(format!("o{threads}-{batch_bytes}"));
            let options = Options {
                threads: Some(threads),
                batch_bytes,
                ..Options::default()
            };
            let s = run(tmp.path(), &out, &options, &builtin()).unwrap();
            assert_eq!(s.threads, threads);
            packs.push(fs::read(out.join("t.txp")).unwrap());
        }
        assert!(packs.iter().all(|p| *p == packs[0]));
        let first = tmp.path().join("o1-268435456/t.txp");
        let (pack, _) = read_pack(&first);
        let noisy = pack.units_of(&pack.textures[4]);
        let widest = noisy.iter().max_by_key(|u| u.size).unwrap();
        assert!(
            widest.size >= 1 << 16 && widest.stored > widest.size,
            "{widest:?}"
        );
        assert!(
            pack.units_of(&pack.textures[0])
                .iter()
                .all(|u| u.stored < u.size)
        );
        let all = units(&first);
        assert!(all == untiled(&built));
        let level9 = tmp.path().join("l9");
        let options = Options {
            level: 9,
            ..Options::default()
        };
        run(tmp.path(), &level9, &options, &builtin()).unwrap();
        assert_ne!(fs::read(level9.join("t.txp")).unwrap(), packs[0]);
        assert!(units(&level9.join("t.txp")) == all);
        for level in [0, 13] {
            let options = Options {
                level,
                ..Options::default()
            };
            assert!(run(tmp.path(), &tmp.path().join("bad"), &options, &builtin()).is_err());
        }
    }

    #[test]
    fn fast_bake_receipts_match_decode_checked_packs_and_full_verify_repairs_damage() {
        let fixture = retail_archive(41, &[Enc::Raw, Enc::Zlib]);
        let tmp = game(&[("a.ttpf", &fixture.file), ("nested/b.ttpf", &fixture.file)]);
        let out = tmp.path().join("output");
        let options = Options {
            threads: Some(1),
            batch_bytes: 1,
            verify_tiles: false,
            ..Options::default()
        };
        let tables = builtin();
        let mut receipts = Vec::new();
        bake_with(tmp.path(), &out, &options, &tables, |name, receipt| {
            receipts.push((name.to_owned(), receipt.clone()));
        })
        .unwrap();
        assert_eq!(receipts.len(), 2);
        for (name, receipt) in receipts {
            let path = pack_path(&out, &name);
            let verified = verify_pack(&path, true).unwrap();
            assert_eq!(units(&path), untiled(&fixture));
            assert_eq!(receipt.size, fs::metadata(path).unwrap().len());
            assert_eq!(receipt.units, verified.units);
            assert_eq!(
                blake3::Hash::from_bytes(receipt.seal).to_hex().as_str(),
                verified.blake3
            );
        }

        let path = out.join("a.txp");
        let mut damaged = fs::read(&path).unwrap();
        damaged[HEADER] ^= 1;
        fs::write(&path, damaged).unwrap();
        assert!(verify_pack(&path, true).is_err());
        let repair = Options {
            verify_after_write: true,
            verify_tiles: true,
            ..options
        };
        let summary = bake(tmp.path(), &out, &repair).unwrap();
        assert_eq!((summary.baked, summary.kept), (1, 1));
        verify_pack(&path, true).unwrap();
    }

    #[test]
    fn existing_packs_are_kept_until_the_archive_level_or_force_changes() {
        let built = retail_archive(1, &[Enc::Raw]);
        let tmp = game(&[("d/k.ttpf", &built.file), ("d/other.ttpf", &built.file)]);
        let out = tmp.path().join("o");
        let bake = |options: &Options| {
            let mut seen = vec![];
            let s = bake_with(tmp.path(), &out, options, &builtin(), |rel, b| {
                seen.push((rel.to_string(), b.kept))
            })
            .unwrap();
            (s, seen)
        };
        let (s, _) = bake(&Options::default());
        assert_eq!((s.baked, s.kept), (2, 0));
        let first = fs::read(out.join("d/k.txp")).unwrap();
        let (s, seen) = bake(&Options::default());
        assert_eq!((s.baked, s.kept), (0, 2));
        assert_eq!(
            seen,
            [
                ("d/k.ttpf".to_string(), true),
                ("d/other.ttpf".to_string(), true)
            ]
        );
        let (s, _) = bake(&Options {
            force: true,
            ..Options::default()
        });
        assert_eq!((s.baked, s.kept), (2, 0));
        assert_eq!(fs::read(out.join("d/k.txp")).unwrap(), first);
        let (s, _) = bake(&Options {
            level: 7,
            only: Some("K.TTPF".into()),
            ..Options::default()
        });
        assert_eq!((s.archives, s.baked), (1, 1));
        assert_eq!(read_pack(&out.join("d/k.txp")).0.level, 7);
        let (s, _) = bake(&Options {
            only: Some("d/k*".into()),
            ..Options::default()
        });
        assert_eq!((s.archives, s.baked, s.kept), (1, 1, 0));
        let mut moved = built.file.clone();
        moved.extend_from_slice(&[0; 256]);
        fs::write(tmp.path().join("d/k.ttpf"), &moved).unwrap();
        let (s, _) = bake(&Options::default());
        assert_eq!((s.baked, s.kept), (1, 1));
        let mut torn = fs::read(out.join("d/k.txp")).unwrap();
        torn.truncate(torn.len() - 1);
        fs::write(out.join("d/k.txp"), &torn).unwrap();
        let (s, _) = bake(&Options::default());
        assert_eq!((s.baked, s.kept), (1, 1));
        let nothing = Options {
            only: Some("nothing".into()),
            ..Options::default()
        };
        assert!(run(tmp.path(), &out, &nothing, &builtin()).is_err());
        let leftovers: Vec<_> = walk_all(&out)
            .into_iter()
            .filter(|p| p.extension().is_some_and(|x| x == "part"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    fn walk_all(dir: &Path) -> Vec<PathBuf> {
        let mut out = vec![];
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                out.extend(walk_all(&path));
            } else {
                out.push(path);
            }
        }
        out
    }

    #[test]
    fn only_matches_substrings_and_globs_without_case() {
        assert!(selects("maps", "ttdb_MAPS_3.ttpf"));
        assert!(selects("ttdb_ui/*", "ttdb_ui/Platform.ttpf"));
        assert!(selects("platform.TTPF", "ttdb_ui/Platform.ttpf"));
        assert!(selects("ttdb_maps_?.ttpf", "x/ttdb_maps_7.ttpf"));
        assert!(!selects("ttdb_maps_?.ttpf", "x/ttdb_maps_17.ttpf"));
        assert!(selects("*maps*", "a/b/ttdb_maps_17.ttpf"));
        assert!(!selects("graphics", "ttdb_ui/Platform.ttpf"));
        assert!(!selects("ttdb_ui", "ttdb_maps.ttpf"));
        assert!(selects("ttdb_ui\\*", "ttdb_ui/Platform.ttpf"));
        assert!(selects("TTDB_UI\\platform", "ttdb_ui/Platform.ttpf"));
        assert!(!selects("ttdb_ui\\*", "ttdb_maps.ttpf"));
    }

    #[test]
    fn verify_pack_rejects_every_single_byte_mutant() {
        let built = retail_archive(5, &[Enc::Zlib]);
        let tmp = game(&[("m.ttpf", &built.file)]);
        let out = tmp.path().join("o");
        run(tmp.path(), &out, &Options::default(), &builtin()).unwrap();
        let good = fs::read(out.join("m.txp")).unwrap();
        let header = Header::decode(&good[..HEADER]).unwrap();
        let end = header.payload_end as usize;
        let probe = tmp.path().join("probe.txp");
        let mut offsets: Vec<usize> = (0..HEADER).collect();
        offsets.extend(end..good.len());
        offsets.extend((HEADER..end).step_by(997));
        offsets.push(end - 1);
        for at in offsets {
            let mut m = good.clone();
            m[at] ^= 0x10;
            fs::write(&probe, &m).unwrap();
            assert!(verify_pack(&probe, false).is_err(), "byte {at}");
        }
        fs::write(&probe, &good[..good.len() - 1]).unwrap();
        assert!(verify_pack(&probe, false).is_err());
        fs::write(&probe, [&good[..], &[0]].concat()).unwrap();
        assert!(verify_pack(&probe, false).is_err());
        fs::write(&probe, &good).unwrap();
        verify_pack(&probe, true).unwrap();
        assert!(is_txp(&probe).unwrap());
        assert!(!is_txp(&tmp.path().join("m.ttpf")).unwrap());
    }

    fn reseal(data: &mut [u8]) {
        let header = Header::decode(&data[..HEADER]).unwrap();
        let end = header.payload_end as usize;
        data[96..128].fill(0);
        let digest = blake3::Hasher::new()
            .update(&data[HEADER..end])
            .update(&data[end..])
            .update(&data[..SEALED])
            .finalize();
        data[96..128].copy_from_slice(digest.as_bytes());
    }

    #[test]
    fn decode_check_catches_streams_that_only_decoding_can_see() {
        let built = retail_archive(2, &[Enc::Zlib]);
        let tmp = game(&[("c.ttpf", &built.file)]);
        let out = tmp.path().join("o");
        run(tmp.path(), &out, &Options::default(), &builtin()).unwrap();
        let (pack, good) = read_pack(&out.join("c.txp"));
        let probe = tmp.path().join("p.txp");
        let mut resealed = good.clone();
        reseal(&mut resealed);
        assert_eq!(resealed, good);
        let u = pack.units.iter().max_by_key(|u| u.stored).unwrap();
        let mut garbage = good.clone();
        let tiles = (u.size as usize).div_ceil(65536);
        let first = u.at as usize + 8 + 4 * tiles;
        garbage[first..(u.at + u64::from(u.stored)) as usize].fill(0xFF);
        reseal(&mut garbage);
        fs::write(&probe, &garbage).unwrap();
        verify_pack(&probe, false).unwrap();
        assert!(verify_pack(&probe, true).is_err());
        let mut crc = good.clone();
        let index = Header::decode(&good[..HEADER]).unwrap().payload_end as usize;
        let row = index + pack.textures.len() * texpack::TEXTURE_ROW;
        crc[row + 16] ^= 1;
        reseal(&mut crc);
        fs::write(&probe, &crc).unwrap();
        verify_pack(&probe, false).unwrap();
        let err = verify_pack(&probe, true).unwrap_err();
        assert!(format!("{err:#}").contains("CRC-32"), "{err:#}");
    }

    #[test]
    fn archives_whose_blocks_start_after_the_header_check_bake_and_verify() {
        let textures = RETAIL
            .into_iter()
            .enumerate()
            .map(|(i, words)| Texture {
                words,
                tiled: tiled(words, 9 + i),
                encodings: vec![Enc::Zlib, Enc::Raw, Enc::ZlibShort],
                block_bytes: 64 << 10,
            })
            .collect();
        let built = build_at(0xc000, textures);
        let tmp = game(&[("r.ttpf", &built.file)]);
        let path = tmp.path().join("r.ttpf");
        let archive = open_archive(&path).unwrap().1;
        assert_eq!(archive.blocks[0].position, 0xc000);
        let report = check_archive(&path).unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(report.textures, 4);
        let out = tmp.path().join("o");
        run(tmp.path(), &out, &Options::default(), &builtin()).unwrap();
        assert!(units(&out.join("r.txp")) == untiled(&built));
        verify_pack(&out.join("r.txp"), true).unwrap();
    }

    #[test]
    fn check_archive_counts_parts_and_names_broken_records() {
        let built = retail_archive(4, &[Enc::Raw, Enc::Zlib]);
        let tmp = game(&[("v.ttpf", &built.file)]);
        let report = check_archive(&tmp.path().join("v.ttpf")).unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        let parts: usize = RETAIL
            .iter()
            .map(|&w| synthetic::placed(w).parts.len())
            .sum();
        assert_eq!((report.textures, report.parts), (4, parts));
        assert_eq!(report.encodings[0] + report.encodings[1], report.blocks);
        assert!(report.encodings[0] > 0 && report.encodings[1] > 0);
        let blocks = open_archive(&tmp.path().join("v.ttpf"))
            .unwrap()
            .1
            .blocks
            .len();
        let records_at = (24 + 8 * (blocks + 1)).next_multiple_of(256);
        let mut broken = built.file.clone();
        broken[records_at + 16 + 16 + 4] ^= 1;
        fs::write(tmp.path().join("v.ttpf"), &broken).unwrap();
        let report = check_archive(&tmp.path().join("v.ttpf")).unwrap();
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert!(
            report.errors[0].starts_with("record 1 "),
            "{:?}",
            report.errors
        );
        let out = tmp.path().join("o");
        let err = run(tmp.path(), &out, &Options::default(), &builtin()).unwrap_err();
        assert!(format!("{err:#}").contains("record 1"), "{err:#}");
        assert!(!out.join("v.txp").exists() && !out.join("v.txp.part").exists());
    }

    #[test]
    fn a_corrupt_block_fails_the_bake_and_leaves_no_pack() {
        let built = retail_archive(6, &[Enc::Zlib]);
        let tmp = game(&[("z.ttpf", &built.file)]);
        let b = open_archive(&tmp.path().join("z.ttpf")).unwrap().1.blocks[3];
        let mut broken = built.file.clone();
        broken[b.at as usize..][..b.packed as usize].fill(0x55);
        fs::write(tmp.path().join("z.ttpf"), &broken).unwrap();
        assert!(
            check_archive(&tmp.path().join("z.ttpf"))
                .unwrap()
                .errors
                .is_empty()
        );
        let out = tmp.path().join("o");
        let err = run(tmp.path(), &out, &Options::default(), &builtin()).unwrap_err();
        assert!(format!("{err:#}").contains("zlib"), "{err:#}");
        assert!(walk_all(&out).is_empty());
    }

    #[test]
    fn a_failed_rename_removes_the_part_file() {
        let built = retail_archive(7, &[Enc::Raw]);
        let tmp = game(&[("n.ttpf", &built.file)]);
        let out = tmp.path().join("o");
        fs::create_dir_all(out.join("n.txp/keep")).unwrap();
        let err = run(tmp.path(), &out, &Options::default(), &builtin()).unwrap_err();
        assert!(format!("{err:#}").contains("renaming"), "{err:#}");
        assert!(!out.join("n.txp.part").exists());
        assert!(out.join("n.txp/keep").is_dir());
    }

    #[test]
    fn filetime_counts_ticks_from_1601() {
        let tmp = game(&[("f.ttpf", b"x")]);
        let meta = fs::metadata(tmp.path().join("f.ttpf")).unwrap();
        let ticks = filetime(&meta).unwrap();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let secs = (ticks - FILETIME_UNIX_EPOCH) / 10_000_000;
        assert!(secs.abs_diff(now) < 3600, "{secs} vs {now}");
    }
}
