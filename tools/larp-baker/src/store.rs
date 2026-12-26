//! Phase 3 Route A `NVTEX1` binary store format:
//! content-addressed, D3D12-footprint-aligned linear BCn mip chains ready for
//! zero-decode, zero-detile `CopyTextureRegion`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use flate2::write::ZlibEncoder;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

pub const NVTEX_MAGIC: &[u8; 8] = b"NVTEX1\0\0";
pub const NVTEX_VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 64;
pub const ENTRY_MAGIC: &[u8; 4] = b"NVTE";
pub const INDEX_MAGIC: &[u8; 4] = b"NVIX";

/// Standard D3D12 `CopyTextureRegion` row-pitch alignment (256 bytes).
pub const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: u32 = 256;
/// Standard D3D12 `CopyTextureRegion` subresource placement alignment (512 bytes).
pub const D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: u64 = 512;

pub const TEXTURE_KEY_BYTES: usize = 68;
pub const MIP_FOOTPRINT_BYTES: usize = 72;
pub const INDEX_ENTRY_BYTES: usize = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    None = 0,
    Zlib = 1,
    Zstd = 2,
}

impl Compression {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Zlib),
            2 => Ok(Self::Zstd),
            other => bail!("unknown NVTEX1 compression codec id: {other}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Zlib => "zlib",
            Self::Zstd => "zstd",
        }
    }

    pub fn compress(self, raw: &[u8], zstd_level: i32) -> Result<Vec<u8>> {
        match self {
            Self::None => Ok(raw.to_vec()),
            Self::Zlib => {
                let mut enc = ZlibEncoder::new(
                    Vec::with_capacity(raw.len() / 2),
                    flate2::Compression::default(),
                );
                enc.write_all(raw)?;
                Ok(enc.finish()?)
            }
            Self::Zstd => {
                zstd::bulk::compress(raw, zstd_level).context("zstd bulk compress failed")
            }
        }
    }

    pub fn decompress(self, encoded: &[u8], expected_len: usize) -> Result<Vec<u8>> {
        match self {
            Self::None => {
                if encoded.len() != expected_len {
                    bail!(
                        "uncompressed payload length mismatch: got {}, expected {}",
                        encoded.len(),
                        expected_len
                    );
                }
                Ok(encoded.to_vec())
            }
            Self::Zlib => inflate_zlib_exact(encoded, expected_len)
                .context("zlib-rs inflate failed on NVTEX1 payload"),
            Self::Zstd => {
                let out = zstd::bulk::decompress(encoded, expected_len)
                    .context("zstd bulk decompress failed")?;
                if out.len() != expected_len {
                    bail!(
                        "zstd decoded length mismatch: got {}, expected {}",
                        out.len(),
                        expected_len
                    );
                }
                Ok(out)
            }
        }
    }
}

/// Fast SIMD-accelerated zlib inflate (with zlib header) verifying exact output length.
pub fn inflate_zlib_exact(src: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    inflate_impl(src, expected_len, true)
}

/// Fast SIMD-accelerated raw deflate inflate (no zlib header) verifying exact output length.
pub fn inflate_raw_exact(src: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    inflate_impl(src, expected_len, false)
}

fn inflate_impl(src: &[u8], expected_len: usize, zlib_header: bool) -> Result<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(zlib_header, 15);
    let mut out = vec![0u8; expected_len];
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == expected_len {
            let mut extra = [0u8; 1];
            let status = state
                .decompress(&src[in_pos..], &mut extra, zlib_rs::InflateFlush::NoFlush)
                .map_err(|e| anyhow::anyhow!("zlib_rs error: {e:?}"))?;
            if status == zlib_rs::Status::StreamEnd && state.total_out() as usize == expected_len {
                return Ok(out);
            }
            bail!(
                "inflate did not reach StreamEnd at expected length {expected_len} (status={status:?}, total_out={})",
                state.total_out()
            );
        }
        let status = state
            .decompress(
                &src[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .map_err(|e| anyhow::anyhow!("zlib_rs error: {e:?}"))?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                if next_out != expected_len {
                    bail!("inflate truncated: got {next_out}, expected {expected_len}");
                }
                return Ok(out);
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => {
                bail!("inflate stalled at in={in_pos}/{}, out={out_pos}/{expected_len}", src.len());
            }
        }
    }
}

/// Content-addressing key for an `NVTEX1` entry:
/// `(file_identity_hash, offset, raw_size, format, width, height, mips, swizzle_mode)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TextureKey {
    pub file_identity_hash: [u8; 32],
    pub offset: u64,
    pub raw_size: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub swizzle_mode: u32,
}

impl TextureKey {
    pub fn to_bytes(&self) -> [u8; TEXTURE_KEY_BYTES] {
        let mut buf = [0u8; TEXTURE_KEY_BYTES];
        buf[0..32].copy_from_slice(&self.file_identity_hash);
        buf[32..40].copy_from_slice(&self.offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.raw_size.to_le_bytes());
        buf[48..52].copy_from_slice(&self.format.to_le_bytes());
        buf[52..56].copy_from_slice(&self.width.to_le_bytes());
        buf[56..60].copy_from_slice(&self.height.to_le_bytes());
        buf[60..64].copy_from_slice(&self.mips.to_le_bytes());
        buf[64..68].copy_from_slice(&self.swizzle_mode.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < TEXTURE_KEY_BYTES {
            bail!("truncated TextureKey: {} < {TEXTURE_KEY_BYTES}", buf.len());
        }
        let mut file_identity_hash = [0u8; 32];
        file_identity_hash.copy_from_slice(&buf[0..32]);
        Ok(Self {
            file_identity_hash,
            offset: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
            raw_size: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
            format: u32::from_le_bytes(buf[48..52].try_into().unwrap()),
            width: u32::from_le_bytes(buf[52..56].try_into().unwrap()),
            height: u32::from_le_bytes(buf[56..60].try_into().unwrap()),
            mips: u32::from_le_bytes(buf[60..64].try_into().unwrap()),
            swizzle_mode: u32::from_le_bytes(buf[64..68].try_into().unwrap()),
        })
    }

    pub fn key_hash(&self) -> [u8; 32] {
        *blake3::hash(&self.to_bytes()).as_bytes()
    }

    pub fn key_hex16(&self) -> String {
        let h = self.key_hash();
        hex_encode(&h[..8])
    }
}

/// Exact D3D12 `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` layout + per-mip BLAKE3 hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MipFootprint {
    pub mip_level: u32,
    pub width_texels: u32,
    pub height_texels: u32,
    pub width_blocks: u32,
    pub height_blocks: u32,
    /// Row pitch in bytes, strictly a multiple of 256 (`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`).
    pub row_pitch: u32,
    /// Offset in bytes within the uncompressed linear chain, strictly a multiple of 512
    /// (`D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`).
    pub subresource_offset: u64,
    /// Exact byte size of this mip (`row_pitch * height_blocks`).
    pub subresource_size: u64,
    /// Bit-exact BLAKE3 hash of this mip's linear bytes.
    pub mip_blake3: [u8; 32],
}

impl MipFootprint {
    pub fn to_bytes(&self) -> [u8; MIP_FOOTPRINT_BYTES] {
        let mut buf = [0u8; MIP_FOOTPRINT_BYTES];
        buf[0..4].copy_from_slice(&self.mip_level.to_le_bytes());
        buf[4..8].copy_from_slice(&self.width_texels.to_le_bytes());
        buf[8..12].copy_from_slice(&self.height_texels.to_le_bytes());
        buf[12..16].copy_from_slice(&self.width_blocks.to_le_bytes());
        buf[16..20].copy_from_slice(&self.height_blocks.to_le_bytes());
        buf[20..24].copy_from_slice(&self.row_pitch.to_le_bytes());
        buf[24..32].copy_from_slice(&self.subresource_offset.to_le_bytes());
        buf[32..40].copy_from_slice(&self.subresource_size.to_le_bytes());
        buf[40..72].copy_from_slice(&self.mip_blake3);
        buf
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < MIP_FOOTPRINT_BYTES {
            bail!(
                "truncated MipFootprint: {} < {MIP_FOOTPRINT_BYTES}",
                buf.len()
            );
        }
        let mut mip_blake3 = [0u8; 32];
        mip_blake3.copy_from_slice(&buf[40..72]);
        Ok(Self {
            mip_level: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            width_texels: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            height_texels: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            width_blocks: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
            height_blocks: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
            row_pitch: u32::from_le_bytes(buf[20..24].try_into().unwrap()),
            subresource_offset: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            subresource_size: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
            mip_blake3,
        })
    }
}

/// A baked, D3D12-ready texture ready to be written to an `NVTEX1` store.
#[derive(Debug, Clone)]
pub struct BakedTexture {
    pub key: TextureKey,
    pub key_hash: [u8; 32],
    pub codec: Compression,
    pub footprints: Vec<MipFootprint>,
    pub uncompressed_size: u64,
    pub full_chain_blake3: [u8; 32],
    pub payload: Vec<u8>,
}

/// Compact fixed-size entry inside the `NVIX` index table at the tail of an `NVTEX1` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexEntry {
    pub key_hash: [u8; 32],
    pub key: TextureKey,
    pub record_offset: u64,
    pub payload_offset: u64,
    pub uncompressed_size: u64,
    pub stored_size: u64,
    pub codec: Compression,
    pub mip_count: u16,
    pub full_chain_blake3: [u8; 32],
}

impl IndexEntry {
    pub fn to_bytes(&self) -> [u8; INDEX_ENTRY_BYTES] {
        let mut buf = [0u8; INDEX_ENTRY_BYTES];
        buf[0..32].copy_from_slice(&self.key_hash);
        buf[32..100].copy_from_slice(&self.key.to_bytes());
        buf[100..108].copy_from_slice(&self.record_offset.to_le_bytes());
        buf[108..116].copy_from_slice(&self.payload_offset.to_le_bytes());
        buf[116..124].copy_from_slice(&self.uncompressed_size.to_le_bytes());
        buf[124..132].copy_from_slice(&self.stored_size.to_le_bytes());
        buf[132] = self.codec as u8;
        buf[133] = 0;
        buf[134..136].copy_from_slice(&self.mip_count.to_le_bytes());
        buf[136..160].copy_from_slice(&self.full_chain_blake3[..24]);
        buf
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < INDEX_ENTRY_BYTES {
            bail!("truncated IndexEntry: {} < {INDEX_ENTRY_BYTES}", buf.len());
        }
        let mut key_hash = [0u8; 32];
        key_hash.copy_from_slice(&buf[0..32]);
        let key = TextureKey::from_bytes(&buf[32..100])?;
        let mut full_chain_blake3 = [0u8; 32];
        full_chain_blake3[..24].copy_from_slice(&buf[136..160]);
        Ok(Self {
            key_hash,
            key,
            record_offset: u64::from_le_bytes(buf[100..108].try_into().unwrap()),
            payload_offset: u64::from_le_bytes(buf[108..116].try_into().unwrap()),
            uncompressed_size: u64::from_le_bytes(buf[116..124].try_into().unwrap()),
            stored_size: u64::from_le_bytes(buf[124..132].try_into().unwrap()),
            codec: Compression::from_u8(buf[132])?,
            mip_count: u16::from_le_bytes(buf[134..136].try_into().unwrap()),
            full_chain_blake3,
        })
    }
}

/// Parsed record header + footprints from an `NVTEX1` file.
#[derive(Debug, Clone)]
pub struct StoredEntry {
    pub key: TextureKey,
    pub key_hash: [u8; 32],
    pub codec: Compression,
    pub footprints: Vec<MipFootprint>,
    pub uncompressed_size: u64,
    pub stored_size: u64,
    pub full_chain_blake3: [u8; 32],
    pub record_offset: u64,
    pub payload_offset: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct StoreWriteStats {
    pub unique_entries: usize,
    pub duplicate_entries: usize,
    pub total_uncompressed_bytes: u64,
    pub total_stored_payload_bytes: u64,
    pub total_file_bytes: u64,
}

/// Streaming writer for an `NVTEX1` binary texture store.
pub struct NvTexStoreWriter {
    writer: BufWriter<File>,
    default_codec: Compression,
    cursor: u64,
    seen: HashMap<[u8; 32], usize>,
    index: Vec<IndexEntry>,
    duplicate_entries: usize,
    total_uncompressed_bytes: u64,
    total_stored_payload_bytes: u64,
}

impl NvTexStoreWriter {
    pub fn create(path: &Path, default_codec: Compression) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("creating NVTEX1 store at {}", path.display()))?;
        let mut writer = BufWriter::with_capacity(4 << 20, file);
        // Reserve 64-byte header (filled on finish).
        writer.write_all(&[0u8; HEADER_BYTES])?;
        Ok(Self {
            writer,
            default_codec,
            cursor: HEADER_BYTES as u64,
            seen: HashMap::new(),
            index: Vec::new(),
            duplicate_entries: 0,
            total_uncompressed_bytes: 0,
            total_stored_payload_bytes: 0,
        })
    }

    pub fn write_entry(&mut self, tex: &BakedTexture) -> Result<bool> {
        if self.seen.contains_key(&tex.key_hash) {
            self.duplicate_entries += 1;
            return Ok(false);
        }
        if tex.footprints.len() > u16::MAX as usize {
            bail!("too many mips in texture: {}", tex.footprints.len());
        }
        // Align each entry header to 16 bytes.
        let pad = (16 - (self.cursor % 16)) % 16;
        if pad > 0 {
            self.writer.write_all(&[0u8; 16][..pad as usize])?;
            self.cursor += pad;
        }
        let record_offset = self.cursor;
        let mip_count = tex.footprints.len() as u16;
        let stored_size = tex.payload.len() as u64;

        let mut rec_hdr = [0u8; 156];
        rec_hdr[0..4].copy_from_slice(ENTRY_MAGIC);
        rec_hdr[4] = tex.codec as u8;
        rec_hdr[5] = 0;
        rec_hdr[6..8].copy_from_slice(&mip_count.to_le_bytes());
        rec_hdr[8..76].copy_from_slice(&tex.key.to_bytes());
        rec_hdr[76..108].copy_from_slice(&tex.key_hash);
        rec_hdr[108..116].copy_from_slice(&tex.uncompressed_size.to_le_bytes());
        rec_hdr[116..124].copy_from_slice(&stored_size.to_le_bytes());
        rec_hdr[124..156].copy_from_slice(&tex.full_chain_blake3);
        self.writer.write_all(&rec_hdr)?;
        self.cursor += rec_hdr.len() as u64;

        for fp in &tex.footprints {
            self.writer.write_all(&fp.to_bytes())?;
            self.cursor += MIP_FOOTPRINT_BYTES as u64;
        }

        let payload_offset = self.cursor;
        self.writer.write_all(&tex.payload)?;
        self.cursor += stored_size;

        let idx = self.index.len();
        self.seen.insert(tex.key_hash, idx);
        self.index.push(IndexEntry {
            key_hash: tex.key_hash,
            key: tex.key,
            record_offset,
            payload_offset,
            uncompressed_size: tex.uncompressed_size,
            stored_size,
            codec: tex.codec,
            mip_count,
            full_chain_blake3: tex.full_chain_blake3,
        });
        self.total_uncompressed_bytes += tex.uncompressed_size;
        self.total_stored_payload_bytes += stored_size;
        Ok(true)
    }

    pub fn finish(mut self) -> Result<StoreWriteStats> {
        let pad = (16 - (self.cursor % 16)) % 16;
        if pad > 0 {
            self.writer.write_all(&[0u8; 16][..pad as usize])?;
            self.cursor += pad;
        }
        let index_offset = self.cursor;

        let mut index_buf = Vec::with_capacity(12 + self.index.len() * INDEX_ENTRY_BYTES);
        index_buf.extend_from_slice(INDEX_MAGIC);
        index_buf.extend_from_slice(&(self.index.len() as u64).to_le_bytes());
        for entry in &self.index {
            index_buf.extend_from_slice(&entry.to_bytes());
        }
        let index_bytes = index_buf.len() as u64;
        let index_hash = blake3::hash(&index_buf);

        self.writer.write_all(&index_buf)?;
        self.cursor += index_bytes;
        let total_file_bytes = self.cursor;

        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..8].copy_from_slice(NVTEX_MAGIC);
        hdr[8..12].copy_from_slice(&NVTEX_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&(self.default_codec as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&(self.index.len() as u64).to_le_bytes());
        hdr[24..32].copy_from_slice(&index_offset.to_le_bytes());
        hdr[32..40].copy_from_slice(&index_bytes.to_le_bytes());
        hdr[40..64].copy_from_slice(&index_hash.as_bytes()[..24]);

        self.writer.flush()?;
        self.writer.seek(SeekFrom::Start(0))?;
        self.writer.write_all(&hdr)?;
        self.writer.flush()?;

        Ok(StoreWriteStats {
            unique_entries: self.index.len(),
            duplicate_entries: self.duplicate_entries,
            total_uncompressed_bytes: self.total_uncompressed_bytes,
            total_stored_payload_bytes: self.total_stored_payload_bytes,
            total_file_bytes,
        })
    }
}

/// Zero-copy mmap reader for an `NVTEX1` store.
pub struct NvTexStoreReader {
    mmap: Mmap,
    pub default_codec: Compression,
    pub entries: Vec<IndexEntry>,
    by_hash: HashMap<[u8; 32], usize>,
}

impl NvTexStoreReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("opening NVTEX1 store at {}", path.display()))?;
        // SAFETY: read-only mapping of an immutable store file on disk.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < HEADER_BYTES {
            bail!("NVTEX1 store truncated: {} < {HEADER_BYTES}", mmap.len());
        }
        if &mmap[0..8] != NVTEX_MAGIC {
            bail!("invalid NVTEX1 magic");
        }
        let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        if version != NVTEX_VERSION {
            bail!("unsupported NVTEX1 version: {version}");
        }
        let default_codec = Compression::from_u8(u32::from_le_bytes(
            mmap[12..16].try_into().unwrap(),
        ) as u8)?;
        let entry_count = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
        let index_offset = u64::from_le_bytes(mmap[24..32].try_into().unwrap()) as usize;
        let index_bytes = u64::from_le_bytes(mmap[32..40].try_into().unwrap()) as usize;
        let expected_index_hash = &mmap[40..64];

        let index_slice = mmap
            .get(index_offset..index_offset + index_bytes)
            .ok_or_else(|| anyhow::anyhow!("NVTEX1 index out of bounds"))?;
        let actual_index_hash = blake3::hash(index_slice);
        if &actual_index_hash.as_bytes()[..24] != expected_index_hash {
            bail!("NVTEX1 index checksum mismatch (store header/index corrupted)");
        }
        if index_slice.len() < 12 || &index_slice[0..4] != INDEX_MAGIC {
            bail!("invalid NVIX index magic");
        }
        let idx_count = u64::from_le_bytes(index_slice[4..12].try_into().unwrap()) as usize;
        if idx_count != entry_count {
            bail!("NVTEX1 entry count mismatch: header={entry_count}, index={idx_count}");
        }
        if index_slice.len() != 12 + entry_count * INDEX_ENTRY_BYTES {
            bail!("NVTEX1 index size mismatch");
        }

        let mut entries = Vec::with_capacity(entry_count);
        let mut by_hash = HashMap::with_capacity(entry_count);
        for i in 0..entry_count {
            let off = 12 + i * INDEX_ENTRY_BYTES;
            let entry = IndexEntry::from_bytes(&index_slice[off..off + INDEX_ENTRY_BYTES])?;
            by_hash.insert(entry.key_hash, i);
            entries.push(entry);
        }

        Ok(Self {
            mmap,
            default_codec,
            entries,
            by_hash,
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn file_size(&self) -> usize {
        self.mmap.len()
    }

    pub fn get_index(&self, key_hash: &[u8; 32]) -> Option<&IndexEntry> {
        self.by_hash.get(key_hash).map(|&i| &self.entries[i])
    }

    pub fn read_entry(&self, key_hash: &[u8; 32]) -> Result<StoredEntry> {
        let idx = self
            .get_index(key_hash)
            .ok_or_else(|| anyhow::anyhow!("key not found in NVTEX1 store"))?;
        self.read_entry_at(idx.record_offset)
    }

    pub fn read_entry_at(&self, record_offset: u64) -> Result<StoredEntry> {
        let off = record_offset as usize;
        let hdr = self
            .mmap
            .get(off..off + 156)
            .ok_or_else(|| anyhow::anyhow!("NVTE record header out of bounds"))?;
        if &hdr[0..4] != ENTRY_MAGIC {
            bail!("invalid NVTE record magic at offset {record_offset}");
        }
        let codec = Compression::from_u8(hdr[4])?;
        let mip_count = u16::from_le_bytes(hdr[6..8].try_into().unwrap()) as usize;
        let key = TextureKey::from_bytes(&hdr[8..76])?;
        let mut key_hash = [0u8; 32];
        key_hash.copy_from_slice(&hdr[76..108]);
        let uncompressed_size = u64::from_le_bytes(hdr[108..116].try_into().unwrap());
        let stored_size = u64::from_le_bytes(hdr[116..124].try_into().unwrap());
        let mut full_chain_blake3 = [0u8; 32];
        full_chain_blake3.copy_from_slice(&hdr[124..156]);

        let fp_start = off + 156;
        let fp_bytes = mip_count * MIP_FOOTPRINT_BYTES;
        let fp_slice = self
            .mmap
            .get(fp_start..fp_start + fp_bytes)
            .ok_or_else(|| anyhow::anyhow!("NVTE mip footprints out of bounds"))?;
        let mut footprints = Vec::with_capacity(mip_count);
        for i in 0..mip_count {
            let p = i * MIP_FOOTPRINT_BYTES;
            footprints.push(MipFootprint::from_bytes(&fp_slice[p..p + MIP_FOOTPRINT_BYTES])?);
        }
        let payload_offset = (fp_start + fp_bytes) as u64;
        if (payload_offset as usize)
            .checked_add(stored_size as usize)
            .is_none_or(|end| end > self.mmap.len())
        {
            bail!("NVTE payload out of bounds at offset {payload_offset}");
        }

        Ok(StoredEntry {
            key,
            key_hash,
            codec,
            footprints,
            uncompressed_size,
            stored_size,
            full_chain_blake3,
            record_offset,
            payload_offset,
        })
    }

    pub fn raw_payload(&self, entry: &StoredEntry) -> &[u8] {
        let start = entry.payload_offset as usize;
        let end = start + entry.stored_size as usize;
        &self.mmap[start..end]
    }

    /// Reads and decompresses the linear BCn mip chain WITHOUT checking `full_chain_blake3`
    /// (used by the verification oracle so it can pinpoint exact `(mip_level, byte_offset)` on corruption).
    pub fn read_linear_chain_unchecked(&self, entry: &StoredEntry) -> Result<Vec<u8>> {
        let encoded = self.raw_payload(entry);
        entry
            .codec
            .decompress(encoded, entry.uncompressed_size as usize)
    }

    /// Reads, decompresses, and verifies the full-chain BLAKE3 hash.
    pub fn read_linear_chain(&self, key_hash: &[u8; 32]) -> Result<(StoredEntry, Vec<u8>)> {
        let entry = self.read_entry(key_hash)?;
        let linear = self.read_linear_chain_unchecked(&entry)?;
        let actual = *blake3::hash(&linear).as_bytes();
        if actual != entry.full_chain_blake3 {
            bail!(
                "full-chain BLAKE3 mismatch for key {}: expected {}, got {}",
                hex_encode(&entry.key_hash[..8]),
                hex_encode(&entry.full_chain_blake3[..8]),
                hex_encode(&actual[..8]),
            );
        }
        Ok((entry, linear))
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn hex_decode_32(s: &str) -> Result<[u8; 32]> {
    let s = s.trim();
    if s.len() != 64 {
        bail!("expected 64 hex chars for 32-byte hash, got {}", s.len());
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)
            .with_context(|| format!("invalid hex at byte {i}"))?;
    }
    Ok(out)
}
