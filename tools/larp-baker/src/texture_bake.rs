//! Xbox tiled BCn / BCPack / zlib texture ingestion, D3D12-footprint linear untiling,
//! request-log JSONL crawler, and deterministic BCn/BCPack synthetic payload generator.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use larp_formats::bcpack;
use larp_formats::texture::{Dimension, Layout, Swizzle, Texture, TextureDesc};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::store::{
    BakedTexture, Compression, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, MipFootprint, NvTexStoreWriter, StoreWriteStats,
    TextureKey, hex_decode_32, hex_encode, inflate_zlib_exact,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatInfo {
    pub name: &'static str,
    pub dxgi: u32,
    pub block_dim: u32,
    pub element_bytes: u32,
    pub bcpack_id: Option<u8>,
}

pub const CORE_TITLE_FORMATS: [FormatInfo; 7] = [
    FormatInfo {
        name: "BC1_UNORM",
        dxgi: 71,
        block_dim: 4,
        element_bytes: 8,
        bcpack_id: Some(1),
    },
    FormatInfo {
        name: "BC3_UNORM",
        dxgi: 77,
        block_dim: 4,
        element_bytes: 16,
        bcpack_id: Some(3),
    },
    FormatInfo {
        name: "BC4_UNORM",
        dxgi: 80,
        block_dim: 4,
        element_bytes: 8,
        bcpack_id: Some(4),
    },
    FormatInfo {
        name: "BC5_UNORM",
        dxgi: 83,
        block_dim: 4,
        element_bytes: 16,
        bcpack_id: Some(5),
    },
    FormatInfo {
        name: "BC6H_UF16",
        dxgi: 95,
        block_dim: 4,
        element_bytes: 16,
        bcpack_id: Some(6),
    },
    FormatInfo {
        name: "BC7_UNORM",
        dxgi: 98,
        block_dim: 4,
        element_bytes: 16,
        bcpack_id: Some(7),
    },
    FormatInfo {
        name: "R8G8B8A8_UNORM",
        dxgi: 28,
        block_dim: 1,
        element_bytes: 4,
        bcpack_id: None,
    },
];

pub fn format_name(dxgi: u32) -> &'static str {
    CORE_TITLE_FORMATS
        .iter()
        .find(|f| f.dxgi == dxgi)
        .map(|f| f.name)
        .unwrap_or("DXGI_CUSTOM")
}

pub fn parse_dxgi_format(spec: &str) -> Result<u32> {
    let up = spec.trim().to_ascii_uppercase();
    if let Ok(n) = up.parse::<u32>() {
        if larp_formats::texture::format(n).is_none() {
            bail!("unsupported DXGI format id: {n}");
        }
        return Ok(n);
    }
    let stripped = up.strip_prefix("DXGI_FORMAT_").unwrap_or(&up);
    match stripped {
        "BC1_UNORM" | "BC1" => Ok(71),
        "BC1_UNORM_SRGB" => Ok(72),
        "BC2_UNORM" | "BC2" => Ok(74),
        "BC3_UNORM" | "BC3" => Ok(77),
        "BC3_UNORM_SRGB" => Ok(78),
        "BC4_UNORM" | "BC4" => Ok(80),
        "BC4_SNORM" => Ok(81),
        "BC5_UNORM" | "BC5" => Ok(83),
        "BC5_SNORM" => Ok(84),
        "BC6H_UF16" | "BC6H" => Ok(95),
        "BC6H_SF16" => Ok(96),
        "BC7_UNORM" | "BC7" => Ok(98),
        "BC7_UNORM_SRGB" => Ok(99),
        "R8G8B8A8_UNORM" | "RGBA8" => Ok(28),
        "R8G8B8A8_UNORM_SRGB" => Ok(29),
        other => bail!("unknown DXGI format name: {other}"),
    }
}

pub fn swizzle_name(swizzle: Swizzle) -> &'static str {
    match swizzle.0 {
        0 => "LINEAR",
        1 => "SW_256B_S",
        2 => "SW_256B_D",
        5 => "SW_4KB_S",
        6 => "SW_4KB_D",
        9 => "SW_64KB_S",
        10 => "SW_64KB_D",
        21 => "SW_4KB_S_X",
        22 => "SW_4KB_D_X",
        25 => "SW_64KB_S_X",
        26 => "SW_64KB_D_X",
        _ => "SW_OTHER",
    }
}

pub fn parse_swizzle(spec: &str) -> Result<Swizzle> {
    let up = spec.trim().to_ascii_uppercase();
    if let Ok(n) = up.parse::<u32>() {
        return Ok(Swizzle(n));
    }
    match up.as_str() {
        "LINEAR" => Ok(Swizzle::LINEAR),
        "SW_256B_S" => Ok(Swizzle::SW_256B_S),
        "SW_256B_D" => Ok(Swizzle::SW_256B_D),
        "SW_4KB_S" | "SW_4KB" => Ok(Swizzle::SW_4KB_S),
        "SW_4KB_D" => Ok(Swizzle::SW_4KB_D),
        "SW_64KB_S" | "SW_64KB" => Ok(Swizzle::SW_64KB_S),
        "SW_64KB_D" => Ok(Swizzle::SW_64KB_D),
        other => bail!("unknown swizzle mode: {other}"),
    }
}

/// Computes the exact D3D12 `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` layout for every mip
/// of a 2D texture without modifying any bytes.
pub fn compute_d3d12_mip_footprints(layout: &Layout) -> (Vec<MipFootprint>, u64) {
    let mut footprints = Vec::with_capacity(layout.mips.len());
    let mut cursor = 0u64;
    let block = layout.desc.block;
    let elem_bytes = layout.desc.element_bytes;

    for (mip_idx, m) in layout.mips.iter().enumerate() {
        let mip = mip_idx as u32;
        let width_texels = (layout.desc.width >> mip).max(1);
        let height_texels = (layout.desc.height >> mip).max(1);
        let width_blocks = m.width;
        let height_blocks = m.height;
        debug_assert_eq!(width_blocks, width_texels.div_ceil(block));
        debug_assert_eq!(height_blocks, height_texels.div_ceil(block));

        let unaligned_row_bytes = width_blocks * elem_bytes;
        let row_pitch = unaligned_row_bytes.next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let subresource_offset = cursor.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        let subresource_size = u64::from(row_pitch) * u64::from(height_blocks);
        cursor = subresource_offset + subresource_size;

        footprints.push(MipFootprint {
            mip_level: mip,
            width_texels,
            height_texels,
            width_blocks,
            height_blocks,
            row_pitch,
            subresource_offset,
            subresource_size,
            mip_blake3: [0u8; 32],
        });
    }
    (footprints, cursor)
}

/// Untiles every mip level of an Xbox-tiled 2D texture into a single contiguous
/// D3D12 `256 B` row-pitch / `512 B` placement-aligned linear BCn mip chain.
pub fn detile_all_mips_to_d3d12_linear(
    tiled: &[u8],
    desc: &TextureDesc,
) -> Result<(Vec<u8>, Vec<MipFootprint>, Layout)> {
    let tex = Texture::new(desc)
        .map_err(|e| anyhow::anyhow!("invalid TextureDesc ({desc:?}): {e:?}"))?;
    let layout = tex.planes[0].layout.clone();
    if !layout.addressable() {
        bail!(
            "swizzle {:?} is not CPU-addressable in larp-formats::texture",
            desc.swizzle
        );
    }
    if (tiled.len() as u64) < layout.size {
        bail!(
            "tiled buffer too small: got {} B, layout requires {} B",
            tiled.len(),
            layout.size
        );
    }

    let (mut footprints, total_bytes) = compute_d3d12_mip_footprints(&layout);
    let mut linear = vec![0u8; total_bytes as usize];

    for fp in &mut footprints {
        let start = fp.subresource_offset as usize;
        let end = start + fp.subresource_size as usize;
        layout
            .detile(
                tiled,
                fp.mip_level,
                0,
                &mut linear[start..end],
                fp.row_pitch as usize,
                0,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "detile failed at mip {} ({}x{}, swizzle {:?}): {e:?}",
                    fp.mip_level,
                    desc.width,
                    desc.height,
                    desc.swizzle
                )
            })?;
        fp.mip_blake3 = *blake3::hash(&linear[start..end]).as_bytes();
    }

    Ok((linear, footprints, layout))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputEncoding {
    RawTiled,
    ZlibTiled,
    Bcpack,
    ZlibBcpack,
}

/// Decodes an Xbox asset payload (optionally zlib- and/or BCPack-compressed) into
/// raw Xbox tiled bytes sized to `expected_tiled_size`.
pub fn decode_xbox_payload(
    raw_src: &[u8],
    encoding: InputEncoding,
    expected_tiled_size: usize,
    bcpack_format: Option<u8>,
    intermediate_size: Option<usize>,
    tables: &bcpack::Tables,
) -> Result<Vec<u8>> {
    match encoding {
        InputEncoding::RawTiled => {
            if raw_src.len() < expected_tiled_size {
                bail!(
                    "raw_tiled payload too small: {} < {expected_tiled_size}",
                    raw_src.len()
                );
            }
            Ok(raw_src[..expected_tiled_size].to_vec())
        }
        InputEncoding::ZlibTiled => inflate_zlib_exact(raw_src, expected_tiled_size)
            .context("zlib inflate of Xbox tiled payload failed"),
        InputEncoding::Bcpack => {
            let bc = bcpack_format
                .ok_or_else(|| anyhow::anyhow!("bcpack encoding requires bcpack_format (1..7)"))?;
            let mut tiled = vec![0u8; expected_tiled_size];
            bcpack::decode(bc, raw_src, &mut tiled, tables)
                .map_err(|e| anyhow::anyhow!("BCPack BC{bc} decode failed: {}", e.0))?;
            Ok(tiled)
        }
        InputEncoding::ZlibBcpack => {
            let bc = bcpack_format.ok_or_else(|| {
                anyhow::anyhow!("zlib_bcpack encoding requires bcpack_format (1..7)")
            })?;
            let inter = intermediate_size.ok_or_else(|| {
                anyhow::anyhow!("zlib_bcpack encoding requires intermediate_size")
            })?;
            let bcpack_stream = inflate_zlib_exact(raw_src, inter)
                .context("zlib inflate stage before BCPack decode failed")?;
            let mut tiled = vec![0u8; expected_tiled_size];
            bcpack::decode(bc, &bcpack_stream, &mut tiled, tables)
                .map_err(|e| anyhow::anyhow!("BCPack BC{bc} decode after zlib failed: {}", e.0))?;
            Ok(tiled)
        }
    }
}

/// Bakes a raw Xbox tiled buffer into an `NVTEX1` `BakedTexture` with the requested codec.
pub fn bake_from_tiled(
    mut key: TextureKey,
    tiled: &[u8],
    codec: Compression,
    zstd_level: i32,
) -> Result<BakedTexture> {
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: key.width,
        height: key.height,
        depth_or_array: 1,
        mips: key.mips,
        format: key.format,
        samples: 1,
        swizzle: Swizzle(key.swizzle_mode),
    };
    let (linear, footprints, layout) = detile_all_mips_to_d3d12_linear(tiled, &desc)?;
    // Canonicalize `mips` in the key when 0 ("full chain") was passed.
    key.mips = layout.mips.len() as u32;
    let key_hash = key.key_hash();
    let full_chain_blake3 = *blake3::hash(&linear).as_bytes();
    let uncompressed_size = linear.len() as u64;
    let payload = codec.compress(&linear, zstd_level)?;
    Ok(BakedTexture {
        key,
        key_hash,
        codec,
        footprints,
        uncompressed_size,
        full_chain_blake3,
        payload,
    })
}

/// One line in a JSONL DirectStorage / texture-event request log.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestLogEntry {
    pub file_path: String,
    #[serde(default)]
    pub file_identity_hash: Option<String>,
    #[serde(default)]
    pub offset: u64,
    pub raw_size: u64,
    pub format: String,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub mips: u32,
    pub swizzle_mode: String,
    #[serde(default = "default_raw_tiled")]
    pub encoding: InputEncoding,
    #[serde(default)]
    pub bcpack_format: Option<u8>,
    #[serde(default)]
    pub intermediate_size: Option<usize>,
}

fn default_raw_tiled() -> InputEncoding {
    InputEncoding::RawTiled
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlSummary {
    pub requests_read: usize,
    pub unique_baked: usize,
    pub duplicates_skipped: usize,
    pub total_source_bytes: u64,
    pub total_linear_bytes: u64,
    pub total_stored_payload_bytes: u64,
    pub total_store_file_bytes: u64,
    pub compression: String,
    pub compression_ratio: f64,
    pub elapsed_ms: f64,
    pub linear_throughput_mb_s: f64,
    pub entries: Vec<BakedEntryManifest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BakedEntryManifest {
    pub key_hash16: String,
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub swizzle_mode: String,
    pub uncompressed_bytes: u64,
    pub stored_bytes: u64,
    pub full_chain_blake3: String,
}

pub fn compute_file_identity_hash(path: &Path) -> Result<[u8; 32]> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("stat failed for {}", path.display()))?;
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0u128, |d| d.as_nanos());
    let mut h = blake3::Hasher::new();
    h.update(canonical.to_string_lossy().as_bytes());
    h.update(&meta.len().to_le_bytes());
    h.update(&mtime_ns.to_le_bytes());
    Ok(*h.finalize().as_bytes())
}

/// Offline Request-Log Crawler: replays recorded DirectStorage / texture-event JSONL
/// requests to pre-populate an `NVTEX1` final-form linear-BCn store.
pub fn crawl_request_log(
    log_path: &Path,
    store_out: &Path,
    codec: Compression,
    zstd_level: i32,
    tables: Option<Arc<bcpack::Tables>>,
) -> Result<CrawlSummary> {
    let t0 = Instant::now();
    let log_dir = log_path.parent().unwrap_or_else(|| Path::new("."));
    let file = File::open(log_path)
        .with_context(|| format!("opening request log {}", log_path.display()))?;
    let reader = BufReader::new(file);

    let mut requests = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let req: RequestLogEntry = serde_json::from_str(trimmed).with_context(|| {
            format!("parsing JSONL line {} in {}", idx + 1, log_path.display())
        })?;
        requests.push(req);
    }

    let tables = match tables {
        Some(t) => t,
        None => Arc::new(
            bcpack::Tables::builtin()
                .map_err(|e| anyhow::anyhow!("loading builtin BCPack tables failed: {}", e.0))?,
        ),
    };

    // Pre-compute file identity hashes per unique file path.
    let mut file_id_cache: HashMap<PathBuf, [u8; 32]> = HashMap::new();
    let mut resolved_requests = Vec::with_capacity(requests.len());
    for req in requests {
        let p = PathBuf::from(&req.file_path);
        let full_path = if p.is_absolute() {
            p
        } else {
            log_dir.join(p)
        };
        let file_id = match &req.file_identity_hash {
            Some(hex) => hex_decode_32(hex)?,
            None => {
                if let Some(&cached) = file_id_cache.get(&full_path) {
                    cached
                } else {
                    let h = compute_file_identity_hash(&full_path)?;
                    file_id_cache.insert(full_path.clone(), h);
                    h
                }
            }
        };
        resolved_requests.push((req, full_path, file_id));
    }

    let total_source_bytes: u64 = resolved_requests.iter().map(|(r, _, _)| r.raw_size).sum();

    // Decode + untile + compress in parallel across cores.
    let baked_results: Vec<Result<BakedTexture>> = resolved_requests
        .par_iter()
        .map(|(req, full_path, file_id)| {
            let dxgi = parse_dxgi_format(&req.format)?;
            let swizzle = parse_swizzle(&req.swizzle_mode)?;
            let desc = TextureDesc {
                dimension: Dimension::Tex2d,
                width: req.width,
                height: req.height,
                depth_or_array: 1,
                mips: req.mips,
                format: dxgi,
                samples: 1,
                swizzle,
            };
            let tex_layout = Texture::new(&desc)
                .map_err(|e| anyhow::anyhow!("Texture::new failed for {}: {e:?}", req.file_path))?;
            let expected_tiled = tex_layout.planes[0].layout.size as usize;

            let mut f = File::open(full_path)
                .with_context(|| format!("opening asset source {}", full_path.display()))?;
            f.seek(SeekFrom::Start(req.offset))?;
            let mut raw_buf = vec![0u8; req.raw_size as usize];
            f.read_exact(&mut raw_buf).with_context(|| {
                format!(
                    "reading {} bytes at offset {} from {}",
                    req.raw_size,
                    req.offset,
                    full_path.display()
                )
            })?;

            let tiled = decode_xbox_payload(
                &raw_buf,
                req.encoding,
                expected_tiled,
                req.bcpack_format,
                req.intermediate_size,
                &tables,
            )?;

            let key = TextureKey {
                file_identity_hash: *file_id,
                offset: req.offset,
                raw_size: req.raw_size,
                format: dxgi,
                width: req.width,
                height: req.height,
                mips: tex_layout.planes[0].layout.mips.len() as u32,
                swizzle_mode: swizzle.0,
            };
            bake_from_tiled(key, &tiled, codec, zstd_level)
        })
        .collect();

    let mut writer = NvTexStoreWriter::create(store_out, codec)?;
    let mut entries = Vec::with_capacity(baked_results.len());
    for res in baked_results {
        let baked = res?;
        if writer.write_entry(&baked)? {
            entries.push(BakedEntryManifest {
                key_hash16: hex_encode(&baked.key_hash[..8]),
                format: format_name(baked.key.format).to_string(),
                width: baked.key.width,
                height: baked.key.height,
                mips: baked.key.mips,
                swizzle_mode: swizzle_name(Swizzle(baked.key.swizzle_mode)).to_string(),
                uncompressed_bytes: baked.uncompressed_size,
                stored_bytes: baked.payload.len() as u64,
                full_chain_blake3: hex_encode(&baked.full_chain_blake3),
            });
        }
    }

    let stats: StoreWriteStats = writer.finish()?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let ratio = if stats.total_stored_payload_bytes > 0 {
        stats.total_uncompressed_bytes as f64 / stats.total_stored_payload_bytes as f64
    } else {
        1.0
    };
    let mb_s = if elapsed_s > 0.0 {
        (stats.total_uncompressed_bytes as f64 / (1024.0 * 1024.0)) / elapsed_s
    } else {
        0.0
    };

    Ok(CrawlSummary {
        requests_read: resolved_requests.len(),
        unique_baked: stats.unique_entries,
        duplicates_skipped: stats.duplicate_entries,
        total_source_bytes,
        total_linear_bytes: stats.total_uncompressed_bytes,
        total_stored_payload_bytes: stats.total_stored_payload_bytes,
        total_store_file_bytes: stats.total_file_bytes,
        compression: codec.as_str().to_string(),
        compression_ratio: ratio,
        elapsed_ms: elapsed_s * 1000.0,
        linear_throughput_mb_s: mb_s,
        entries,
    })
}

/// Content profile for synthetic BCn texture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticProfile {
    /// Spatially coherent material patches, gradients, quantized endpoints, and edge detail
    /// mimicking real game albedo/normal/roughness/HDR BCn textures.
    StructuredGame,
    /// High-entropy noisy normal/detail blocks (near worst-case compression ratio).
    HighEntropy,
}

/// Deterministic fixture pairing Xbox-tiled bytes with D3D12-aligned linear mip bytes.
pub struct TiledFixture {
    pub tiled: Vec<u8>,
    pub linear: Vec<u8>,
    pub footprints: Vec<MipFootprint>,
    pub layout: Layout,
}

/// Generates a deterministic D3D12-aligned linear mip chain AND its Xbox-tiled counterpart
/// (`Layout::tile`) for any supported DXGI format, swizzle mode, and dimensions.
pub fn generate_tiled_and_linear_fixture(
    desc: &TextureDesc,
    seed: u64,
    profile: SyntheticProfile,
) -> Result<TiledFixture> {
    let tex = Texture::new(desc)
        .map_err(|e| anyhow::anyhow!("Texture::new failed for {desc:?}: {e:?}"))?;
    let layout = tex.planes[0].layout.clone();
    if !layout.addressable() {
        bail!("swizzle {:?} is not addressable", desc.swizzle);
    }

    let (mut footprints, total_linear) = compute_d3d12_mip_footprints(&layout);
    let mut linear = vec![0u8; total_linear as usize];
    let mut tiled = vec![0u8; layout.size as usize];
    let elem = layout.desc.element_bytes as usize;

    for fp in &mut footprints {
        let start = fp.subresource_offset as usize;
        let end = start + fp.subresource_size as usize;
        let mip_slice = &mut linear[start..end];
        let rp = fp.row_pitch as usize;

        for by in 0..fp.height_blocks as usize {
            let row_off = by * rp;
            for bx in 0..fp.width_blocks as usize {
                let dst = &mut mip_slice[row_off + bx * elem..row_off + (bx + 1) * elem];
                fill_synthetic_element(
                    dst,
                    desc.format,
                    fp.mip_level,
                    bx as u32,
                    by as u32,
                    seed,
                    profile,
                );
            }
        }
        fp.mip_blake3 = *blake3::hash(mip_slice).as_bytes();
        layout
            .tile(&mut tiled, fp.mip_level, 0, mip_slice, rp, 0)
            .map_err(|e| anyhow::anyhow!("Layout::tile failed at mip {}: {e:?}", fp.mip_level))?;
    }

    Ok(TiledFixture { tiled, linear, footprints, layout })
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn fill_synthetic_element(
    dst: &mut [u8],
    dxgi: u32,
    mip: u32,
    bx: u32,
    by: u32,
    seed: u64,
    profile: SyntheticProfile,
) {
    match profile {
        SyntheticProfile::HighEntropy => {
            let mut h = splitmix64(
                seed ^ (u64::from(dxgi) << 48)
                    ^ (u64::from(mip) << 40)
                    ^ (u64::from(by) << 20)
                    ^ u64::from(bx),
            );
            for chunk in dst.chunks_mut(8) {
                let b = h.to_le_bytes();
                chunk.copy_from_slice(&b[..chunk.len()]);
                h = splitmix64(h);
            }
        }
        SyntheticProfile::StructuredGame => {
            // Spatially coherent 8x8 block material patches with smooth gradients + quantized edge jitter,
            // realistic for title albedo/normal/material/HDR BCn compression behavior.
            let patch_x = bx >> 3;
            let patch_y = by >> 3;
            let patch_h = splitmix64(
                seed ^ (u64::from(dxgi) << 48)
                    ^ (u64::from(mip) << 36)
                    ^ (u64::from(patch_y) << 16)
                    ^ u64::from(patch_x),
            );
            let local_h = splitmix64(patch_h ^ ((u64::from(by & 7) << 4) | u64::from(bx & 7)));
            let is_edge = (bx & 7) == 0 || (by & 7) == 0;
            let grad = ((bx.wrapping_mul(3) + by.wrapping_mul(5)) & 0x3f) as u8;

            match dst.len() {
                4 => {
                    // RGBA8 UI/LUT texel: smooth RGB gradient + quantized alpha.
                    dst[0] = (patch_h as u8).wrapping_add(grad);
                    dst[1] = ((patch_h >> 8) as u8).wrapping_add(grad >> 1);
                    dst[2] = ((patch_h >> 16) as u8).wrapping_add((bx & 0x1f) as u8);
                    dst[3] = if (patch_h >> 24) & 3 == 0 { 0xff } else { 0xe0 };
                }
                8 => {
                    // BC1 / BC4: 2 endpoints + 4-byte or 6-byte index bitfield.
                    if dxgi == 71 || dxgi == 72 {
                        // BC1: RGB565 endpoints + 16x 2-bit selector indices
                        let c0 = (patch_h as u16) & 0xf7de;
                        let c1 = c0.wrapping_add(if is_edge { 0x0841 } else { 0x0021 });
                        dst[0..2].copy_from_slice(&c0.to_le_bytes());
                        dst[2..4].copy_from_slice(&c1.to_le_bytes());
                        let idx_bits = if is_edge {
                            local_h as u32
                        } else {
                            // Smooth interior: repeated low-variance 2-bit patterns
                            let pat = ((local_h & 0xf) as u32) * 0x1111_1111;
                            pat ^ ((local_h >> 16) as u32 & 0x0003_0003)
                        };
                        dst[4..8].copy_from_slice(&idx_bits.to_le_bytes());
                    } else {
                        // BC4: two 8-bit endpoints + 48-bit 3-bit indices
                        let e0 = (patch_h as u8).wrapping_add(grad >> 2);
                        let e1 = e0.saturating_sub(if is_edge { 24 } else { 6 });
                        dst[0] = e0;
                        dst[1] = e1;
                        let idx = if is_edge {
                            local_h
                        } else {
                            (local_h & 0x0000_ffff) * 0x0001_0001_0001
                        };
                        dst[2..8].copy_from_slice(&idx.to_le_bytes()[..6]);
                    }
                }
                16 => {
                    // BC3 / BC5 / BC6H / BC7: 16-byte block
                    let mode_byte = match dxgi {
                        98 | 99 => 1u8 << 6, // BC7 mode 6 dominant in smooth regions
                        95 | 96 => ((patch_h as u8) & 0x1f) | 0x02, // BC6H mode bits
                        _ => (patch_h as u8).wrapping_add(grad >> 2),
                    };
                    dst[0] = mode_byte;
                    dst[1] = ((patch_h >> 8) as u8).wrapping_add(grad >> 3);
                    dst[2] = (patch_h >> 16) as u8;
                    dst[3] = (patch_h >> 24) as u8;
                    dst[4] = (patch_h >> 32) as u8;
                    dst[5] = (patch_h >> 40) as u8;
                    dst[6] = (patch_h >> 48) as u8;
                    dst[7] = (patch_h >> 56) as u8;
                    if is_edge {
                        dst[8..16].copy_from_slice(&local_h.to_le_bytes());
                    } else {
                        // Coherent selector indices with light local variation
                        let pat = (local_h & 0xffff_ffff) | ((local_h & 0xffff_ffff) << 32);
                        let varied = pat ^ ((local_h >> 48) & 0x0f0f);
                        dst[8..16].copy_from_slice(&varied.to_le_bytes());
                    }
                }
                _ => {
                    for (i, b) in dst.iter_mut().enumerate() {
                        *b = ((patch_h >> ((i % 8) * 8)) as u8).wrapping_add(grad);
                    }
                }
            }
        }
    }
}

/// Builds a uniform synthetic BCPack table blob (matching `larp-formats::bcpack::TABLES_SIZE`)
/// and encodes a valid BC4 BCPack rANS stream that decodes bit-exact via `larp_formats::bcpack::decode`.
/// Used to verify the complete `zlib -> BCPack decode -> Xbox untile -> NVTEX1` pipeline end-to-end.
pub mod bcpack_test_encoder {
    use std::collections::VecDeque;
    use larp_formats::bcpack::{TABLES_SIZE, Tables};

    const MODELS: usize = 128;
    const BUCKETS: usize = 9;
    const LOW: u32 = 1 << 24;
    const BC4_LANES: [u8; 12] = [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];

    pub fn uniform_tables_bytes() -> Vec<u8> {
        let mut t = Vec::with_capacity(TABLES_SIZE);
        for m in 0..MODELS {
            let g = m / 16;
            for b in 0..BUCKETS {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend((0..=255u8).map(|v| v & 0x77)); // rank1
        t.extend(0..64u8); // rank3a
        t.extend(0..=255u8); // rank3c
        t.extend((0..64u8).map(|v| (v & 7) | ((v >> 3) << 4))); // rank4
        t.extend(0..64u8); // rank5
        for code in 0..512u16 {
            let ctrl: u16 = if code == 0 { 0x46 } else { 0 };
            t.extend_from_slice(&ctrl.to_le_bytes());
        }
        t.resize(TABLES_SIZE, 0);
        t
    }

    pub fn uniform_tables() -> Tables {
        Tables::parse(&uniform_tables_bytes()).expect("uniform BCPack tables must parse")
    }

    fn fragment(width: u8, symbols: &[u8]) -> Vec<u8> {
        let f = 1u32 << (15 - width);
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = if s == 0 {
                (f - 1, 1)
            } else {
                (f, u32::from(s) * f)
            };
            while x >= (freq << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        let mut out = vec![0];
        if bytes.len() > 256 {
            out[0] |= 0x20;
            let n = bytes.len() - 257;
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    }

    #[inline]
    fn zigzag(v: i32) -> u8 {
        if v >= 0 {
            (2 * v) as u8
        } else {
            (-2 * v - 1) as u8
        }
    }

    /// Encodes a slice of raw BC4 8-byte blocks into a valid BCPack BC4 rANS stream
    /// compatible with `uniform_tables()` and `larp_formats::bcpack::decode(4, ...)`.
    /// Also returns the exact expected decoded BC4 bytes (since BC4 encodes 3-bit code order).
    pub fn encode_bc4_blocks(block_count: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        // Inverse BC4_CODE mapping used by larp_formats::bcpack:
        // code 0 -> 0, 1 -> 2, 2 -> 3, 3 -> 4, 4 -> 5, 5 -> 6, 6 -> 7, 7 -> 1
        const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];
        let mut records: Vec<Vec<u8>> = Vec::with_capacity(block_count);
        let mut expected = Vec::with_capacity(block_count * 8);

        for i in 0..block_count {
            let h = super::splitmix64(seed ^ (i as u64));
            let e0 = ((h & 0x7f) as i32) - 64;
            let e1 = (((h >> 8) & 0x7f) as i32) - 64;
            let mut rec = vec![0u8, 0u8, zigzag(e0), zigzag(e1)];
            let mut bits = 0u64;
            for pair in 0..8 {
                let p0 = ((h >> (16 + pair * 3)) & 7) as usize;
                let p1 = ((h >> (20 + pair * 3)) & 7) as usize;
                rec.push((p0 as u8) | ((p1 as u8) << 3));
                bits |= BC4_CODE[p0] << (16 + 3 * (2 * pair));
                bits |= BC4_CODE[p1] << (16 + 3 * (2 * pair + 1));
            }
            let e0_u8 = (e0 + 128) as u8;
            let e1_u8 = (e1 + 128) as u8;
            let block = u64::from(e0_u8) | (u64::from(e1_u8) << 8) | bits;
            expected.extend_from_slice(&block.to_le_bytes());
            records.push(rec);
        }

        // Interleave the 12 lanes in exact BCPack decoder schedule order.
        let mut queues: Vec<VecDeque<u8>> = (0..BC4_LANES.len())
            .map(|j| {
                let syms: Vec<u8> = records.iter().map(|r| r[j]).collect();
                let mut bytes = fragment(BC4_LANES[j], &syms);
                bytes.extend([0, 1, 0, 0]);
                bytes.into()
            })
            .collect();

        // Simulate the exact 12-lane hardware byte-bus schedule (ROUND_BYTES = 8 per round)
        // matching `larp-formats::bcpack::reference::lanes` against uniform tables.
        const ROUND_BYTES: usize = 8;
        #[derive(Clone, Copy, Default)]
        struct Lane {
            width: u8,
            phase: u8,
            group: u8,
            long: bool,
            reset: bool,
            left: u32,
            x: u32,
            latch: Option<u8>,
            out: Option<u8>,
            need: bool,
            stalled: bool,
        }
        impl Lane {
            fn step(&mut self) {
                if self.phase < 3 {
                    let Some(b) = self.latch.take() else { return };
                    self.need = true;
                    match self.phase {
                        0 => {
                            self.group = self.width - (b >> 6);
                            self.reset = (b & 0x10) != 0;
                            self.long = (b & 0x20) != 0;
                            self.left = 0;
                            self.phase = 1;
                        }
                        1 if self.long => {
                            self.left = u32::from(b);
                            self.phase = 2;
                        }
                        1 => {
                            self.left = u32::from(b) + 1;
                            self.phase = 3;
                        }
                        _ => {
                            self.left = (u32::from(b) << 8 | self.left) + 257;
                            self.phase = 3;
                        }
                    }
                    return;
                }
                let mut x = self.x;
                if x < LOW
                    && let Some(b) = self.latch.take()
                {
                    self.left = self.left.wrapping_sub(1);
                    x = (x << 8) | u32::from(b);
                }
                self.need = self.left != 0 && self.latch.is_none();
                if x > LOW {
                    let f = 1u32 << (15 - self.group);
                    let slot = x & 0xffff;
                    let (sym, freq, rem) = if slot < f {
                        (0u32, f - 1, slot.wrapping_sub(1))
                    } else {
                        let s = slot / f;
                        (s, f, slot - s * f)
                    };
                    self.x = (x >> 16).wrapping_mul(freq).wrapping_add(rem);
                    self.out = Some(sym as u8);
                } else if self.left != 0 {
                    self.x = x;
                } else {
                    self.phase = 0;
                    self.need = self.latch.is_none();
                    if self.reset {
                        self.x = 0;
                    }
                }
            }
        }

        let mut lanes = [Lane::default(); 12];
        for (lane, &w) in lanes.iter_mut().zip(BC4_LANES.iter()) {
            lane.width = w;
            lane.need = true;
        }
        let full = (1u32 << 12) - 1;
        let (mut pos, mut done) = (0usize, 0u32);
        let mut out = Vec::new();
        while pos < block_count {
            let mut taken = 0usize;
            for (j, lane) in lanes.iter_mut().enumerate() {
                let bit = 1u32 << j;
                let before = taken;
                if !lane.stalled {
                    lane.step();
                }
                let waiting = lane.out.is_some() && (done & bit) != 0;
                if lane.need && !waiting && taken < ROUND_BYTES {
                    let b = queues[j]
                        .pop_front()
                        .expect("lane queue unexpectedly empty");
                    out.push(b);
                    lane.latch = Some(b);
                    taken += 1;
                }
                lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
                if !lane.stalled
                    && lane.out.take().is_some()
                {
                    done |= bit;
                }
            }
            if done == full {
                pos += 1;
                done = 0;
            }
        }
        (out, expected)
    }
}
