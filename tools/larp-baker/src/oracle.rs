//! 100% Bit-Exact Mip-Hash Verification Oracle, Independent `Layout::offset` Cross-Check,
//! Positive-Control 1-Byte Mutant Detector, and Compression Ratio / Decode GB/s Benchmark.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use larp_formats::texture::{Dimension, Layout, Swizzle, TextureDesc};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::store::{
    Compression, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    NvTexStoreReader, NvTexStoreWriter, StoredEntry, TextureKey, hex_encode,
};
use crate::texture_bake::{
    CORE_TITLE_FORMATS, SyntheticProfile, bake_from_tiled, detile_all_mips_to_d3d12_linear,
    format_name, generate_tiled_and_linear_fixture, swizzle_name,
};

/// Exact pinpointed corruption report emitted when any mip differs from the reference live untile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MipMismatch {
    pub tex_key: String,
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub swizzle_mode: String,
    pub mip_level: u32,
    pub byte_offset: usize,
    pub expected_byte: u8,
    pub actual_byte: u8,
    pub expected_blake3: String,
    pub actual_blake3: String,
    pub stored_footprint_blake3: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextureOracleRow {
    pub tex_key: String,
    pub format: String,
    pub dxgi_format: u32,
    pub swizzle_mode: String,
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    pub tiled_bytes: u64,
    pub linear_d3d12_bytes: u64,
    pub stored_bytes: u64,
    pub all_mips_exact: bool,
    pub offset_oracle_elements_checked: usize,
    pub full_chain_blake3: String,
    pub mismatches: Vec<MipMismatch>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutantCheckReport {
    pub target_tex_key: String,
    pub target_format: String,
    pub target_dims: String,
    pub target_swizzle: String,
    pub injected_mip_level: u32,
    pub injected_byte_offset_in_mip: usize,
    pub injected_file_offset: u64,
    pub original_byte: u8,
    pub mutated_byte: u8,
    pub caught: bool,
    pub exact_location_match: bool,
    pub false_positives_on_other_mips: usize,
    pub detected_mismatch: Option<MipMismatch>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleMatrixReport {
    pub codec: String,
    pub textures_tested: usize,
    pub total_mips_tested: usize,
    pub mips_bit_exact: usize,
    pub total_offset_oracle_elements_checked: usize,
    pub total_tiled_bytes: u64,
    pub total_linear_bytes: u64,
    pub total_stored_bytes: u64,
    pub all_passed: bool,
    pub elapsed_ms: f64,
    pub rows: Vec<TextureOracleRow>,
    pub mutant_check: MutantCheckReport,
}

/// Verifies a single stored `NVTEX1` entry against the reference `larp_formats::texture::Layout::detile`
/// output from `raw_tiled`, plus D3D12 alignment invariants and an independent `Layout::offset`
/// element-by-element cross-check.
pub fn verify_entry_against_tiled(
    entry: &StoredEntry,
    linear_from_store: &[u8],
    raw_tiled: &[u8],
    check_offset_oracle: bool,
) -> Result<(Vec<MipMismatch>, usize)> {
    let desc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: entry.key.width,
        height: entry.key.height,
        depth_or_array: 1,
        mips: entry.key.mips,
        format: entry.key.format,
        samples: 1,
        swizzle: Swizzle(entry.key.swizzle_mode),
    };
    let (ref_linear, ref_footprints, ref_layout) =
        detile_all_mips_to_d3d12_linear(raw_tiled, &desc)?;

    let tex_key = hex_encode(&entry.key_hash[..8]);
    let fmt_str = format_name(entry.key.format).to_string();
    let swz_str = swizzle_name(Swizzle(entry.key.swizzle_mode)).to_string();
    let mut mismatches = Vec::new();
    let mut offset_checked = 0usize;

    if entry.footprints.len() != ref_footprints.len() {
        bail!(
            "mip count mismatch for {tex_key}: stored={}, reference={}",
            entry.footprints.len(),
            ref_footprints.len()
        );
    }
    if linear_from_store.len() != ref_linear.len() {
        bail!(
            "linear chain size mismatch for {tex_key}: stored={}, reference={}",
            linear_from_store.len(),
            ref_linear.len()
        );
    }

    for (stored_fp, ref_fp) in entry.footprints.iter().zip(ref_footprints.iter()) {
        // Verify D3D12 alignment invariants.
        if stored_fp.row_pitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0 {
            bail!(
                "D3D12 row_pitch alignment violation at mip {}: {}",
                stored_fp.mip_level,
                stored_fp.row_pitch
            );
        }
        if stored_fp.subresource_offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0 {
            bail!(
                "D3D12 subresource_offset alignment violation at mip {}: {}",
                stored_fp.mip_level,
                stored_fp.subresource_offset
            );
        }
        if stored_fp.row_pitch != ref_fp.row_pitch
            || stored_fp.subresource_offset != ref_fp.subresource_offset
            || stored_fp.subresource_size != ref_fp.subresource_size
        {
            bail!(
                "footprint geometry mismatch at mip {} for {tex_key}",
                stored_fp.mip_level
            );
        }

        let start = ref_fp.subresource_offset as usize;
        let end = start + ref_fp.subresource_size as usize;
        let actual_mip = &linear_from_store[start..end];
        let expected_mip = &ref_linear[start..end];
        let actual_hash = *blake3::hash(actual_mip).as_bytes();

        if actual_hash != ref_fp.mip_blake3 || actual_mip != expected_mip {
            let first_diff = actual_mip
                .iter()
                .zip(expected_mip.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            mismatches.push(MipMismatch {
                tex_key: tex_key.clone(),
                format: fmt_str.clone(),
                width: entry.key.width,
                height: entry.key.height,
                swizzle_mode: swz_str.clone(),
                mip_level: ref_fp.mip_level,
                byte_offset: first_diff,
                expected_byte: expected_mip[first_diff],
                actual_byte: actual_mip[first_diff],
                expected_blake3: hex_encode(&ref_fp.mip_blake3),
                actual_blake3: hex_encode(&actual_hash),
                stored_footprint_blake3: hex_encode(&stored_fp.mip_blake3),
                reason: "mip payload BLAKE3/byte mismatch against reference live untile".to_string(),
            });
            continue;
        }
        if stored_fp.mip_blake3 != ref_fp.mip_blake3 {
            mismatches.push(MipMismatch {
                tex_key: tex_key.clone(),
                format: fmt_str.clone(),
                width: entry.key.width,
                height: entry.key.height,
                swizzle_mode: swz_str.clone(),
                mip_level: ref_fp.mip_level,
                byte_offset: 0,
                expected_byte: expected_mip[0],
                actual_byte: actual_mip[0],
                expected_blake3: hex_encode(&ref_fp.mip_blake3),
                actual_blake3: hex_encode(&actual_hash),
                stored_footprint_blake3: hex_encode(&stored_fp.mip_blake3),
                reason: "stored MipFootprint header hash disagrees with reference".to_string(),
            });
            continue;
        }

        // Independent element-by-element Layout::offset cross-check so we do not rely
        // solely on Layout::detile matching itself.
        if check_offset_oracle {
            offset_checked += cross_check_mip_via_layout_offset(
                &ref_layout,
                raw_tiled,
                actual_mip,
                ref_fp.mip_level,
                ref_fp.width_blocks,
                ref_fp.height_blocks,
                ref_fp.row_pitch as usize,
            )?;
        }
    }

    Ok((mismatches, offset_checked))
}

fn cross_check_mip_via_layout_offset(
    layout: &Layout,
    tiled: &[u8],
    linear_mip: &[u8],
    mip: u32,
    w_blocks: u32,
    h_blocks: u32,
    row_pitch: usize,
) -> Result<usize> {
    let elem = layout.desc.element_bytes as usize;
    let total_elems = (w_blocks as usize) * (h_blocks as usize);
    let mut checked = 0usize;

    // Check 100% of elements for mips up to 4096 blocks (covers all mip tails & medium mips),
    // and corners + perimeter + strided grid across large mips (2048x2048).
    let (step_x, step_y) = if total_elems <= 4096 {
        (1u32, 1u32)
    } else {
        ((w_blocks / 32).max(1), (h_blocks / 32).max(1))
    };

    let mut verify_xy = |x: u32, y: u32| -> Result<()> {
        let tiled_off = layout
            .offset(mip, x, y, 0)
            .map_err(|e| anyhow::anyhow!("Layout::offset({mip}, {x}, {y}, 0) failed: {e:?}"))?
            as usize;
        let lin_off = (y as usize) * row_pitch + (x as usize) * elem;
        let tiled_elem = &tiled[tiled_off..tiled_off + elem];
        let lin_elem = &linear_mip[lin_off..lin_off + elem];
        if tiled_elem != lin_elem {
            bail!(
                "independent Layout::offset oracle mismatch at mip={mip} ({x},{y}): tiled={tiled_elem:02x?}, linear={lin_elem:02x?}"
            );
        }
        checked += 1;
        Ok(())
    };

    let mut y = 0;
    while y < h_blocks {
        let mut x = 0;
        while x < w_blocks {
            verify_xy(x, y)?;
            x += step_x;
        }
        if step_x > 1 && w_blocks > 1 {
            verify_xy(w_blocks - 1, y)?;
        }
        y += step_y;
    }
    if step_y > 1 && h_blocks > 1 {
        let last_y = h_blocks - 1;
        verify_xy(0, last_y)?;
        verify_xy(w_blocks - 1, last_y)?;
    }

    Ok(checked)
}

/// Runs the complete title texture verification matrix:
/// - All 7 core formats (`BC1_UNORM`, `BC3_UNORM`, `BC4_UNORM`, `BC5_UNORM`, `BC6H_UF16`, `BC7_UNORM`, `R8G8B8A8_UNORM`)
/// - Both `SW_64KB_S` and `SW_4KB_S` tile modes (plus `SW_64KB_D` and `SW_4KB_D` on `R8G8B8A8_UNORM`)
/// - Full mip ladders: `2048x2048` (12 mips -> 1x1), non-square `1024x512` (11 mips), non-pow2 `1920x1080` (11 mips)
/// - Plus the mandatory positive-control 1-byte mutant detection check!
pub fn run_full_oracle_matrix(
    work_dir: &Path,
    codec: Compression,
    zstd_level: i32,
) -> Result<OracleMatrixReport> {
    let t0 = Instant::now();
    std::fs::create_dir_all(work_dir)?;

    let dims: [(u32, u32); 3] = [(2048, 2048), (1024, 512), (1920, 1080)];
    let mut specs: Vec<(u32, Swizzle, u32, u32, u64)> = Vec::new();
    let mut seed_counter = 0x1000u64;

    for fmt in CORE_TITLE_FORMATS {
        let swizzles: &[Swizzle] = if fmt.dxgi == 28 {
            &[
                Swizzle::SW_64KB_S,
                Swizzle::SW_4KB_S,
                Swizzle::SW_64KB_D,
                Swizzle::SW_4KB_D,
            ]
        } else {
            &[Swizzle::SW_64KB_S, Swizzle::SW_4KB_S]
        };
        for &swz in swizzles {
            for &(w, h) in &dims {
                seed_counter += 1;
                specs.push((fmt.dxgi, swz, w, h, seed_counter));
            }
        }
    }

    // Generate tiled fixtures & bake in parallel.
    struct PreparedCase {
        key: TextureKey,
        tiled: Vec<u8>,
        baked: crate::store::BakedTexture,
    }

    let prepared: Vec<PreparedCase> = specs
        .par_iter()
        .map(|&(dxgi, swz, w, h, seed)| -> Result<PreparedCase> {
            let desc = TextureDesc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth_or_array: 1,
                mips: 0, // full mip ladder down to 1x1
                format: dxgi,
                samples: 1,
                swizzle: swz,
            };
            let fix =
                generate_tiled_and_linear_fixture(&desc, seed, SyntheticProfile::StructuredGame)?;
            let (tiled, layout) = (fix.tiled, fix.layout);
            let mut fid = [0u8; 32];
            fid[0..8].copy_from_slice(&seed.to_le_bytes());
            fid[8..12].copy_from_slice(&dxgi.to_le_bytes());
            fid[12..16].copy_from_slice(&swz.0.to_le_bytes());
            let key = TextureKey {
                file_identity_hash: fid,
                offset: seed * 4096,
                raw_size: tiled.len() as u64,
                format: dxgi,
                width: w,
                height: h,
                mips: layout.mips.len() as u32,
                swizzle_mode: swz.0,
            };
            let baked = bake_from_tiled(key, &tiled, codec, zstd_level)?;
            Ok(PreparedCase { key, tiled, baked })
        })
        .collect::<Result<Vec<_>>>()?;

    // Write NVTEX1 store to disk.
    let store_path = work_dir.join(format!("oracle_matrix_{}.nvtex", codec.as_str()));
    let mut writer = NvTexStoreWriter::create(&store_path, codec)?;
    let mut raw_sources: HashMap<[u8; 32], Vec<u8>> = HashMap::with_capacity(prepared.len());
    for case in &prepared {
        writer.write_entry(&case.baked)?;
        raw_sources.insert(case.key.key_hash(), case.tiled.clone());
    }
    let _write_stats = writer.finish()?;

    // Re-open NVTEX1 via zero-copy mmap reader and verify every entry & every mip in parallel.
    let reader = NvTexStoreReader::open(&store_path)?;
    if reader.len() != prepared.len() {
        bail!(
            "NVTEX1 store entry count mismatch: expected {}, got {}",
            prepared.len(),
            reader.len()
        );
    }

    let rows: Vec<TextureOracleRow> = reader
        .entries
        .par_iter()
        .map(|idx| -> Result<TextureOracleRow> {
            let (entry, linear) = reader.read_linear_chain(&idx.key_hash)?;
            let raw_tiled = raw_sources
                .get(&idx.key_hash)
                .ok_or_else(|| anyhow::anyhow!("missing source fixture for key"))?;
            let (mismatches, offset_checked) =
                verify_entry_against_tiled(&entry, &linear, raw_tiled, true)?;
            Ok(TextureOracleRow {
                tex_key: hex_encode(&entry.key_hash[..8]),
                format: format_name(entry.key.format).to_string(),
                dxgi_format: entry.key.format,
                swizzle_mode: swizzle_name(Swizzle(entry.key.swizzle_mode)).to_string(),
                width: entry.key.width,
                height: entry.key.height,
                mip_count: entry.footprints.len() as u32,
                tiled_bytes: raw_tiled.len() as u64,
                linear_d3d12_bytes: entry.uncompressed_size,
                stored_bytes: entry.stored_size,
                all_mips_exact: mismatches.is_empty(),
                offset_oracle_elements_checked: offset_checked,
                full_chain_blake3: hex_encode(&entry.full_chain_blake3[..16]),
                mismatches,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let total_mips_tested: usize = rows.iter().map(|r| r.mip_count as usize).sum();
    let total_mismatched_mips: usize = rows.iter().map(|r| r.mismatches.len()).sum();
    let mips_bit_exact = total_mips_tested.saturating_sub(total_mismatched_mips);
    let total_offset_oracle_elements_checked: usize =
        rows.iter().map(|r| r.offset_oracle_elements_checked).sum();
    let total_tiled_bytes: u64 = rows.iter().map(|r| r.tiled_bytes).sum();
    let total_linear_bytes: u64 = rows.iter().map(|r| r.linear_d3d12_bytes).sum();
    let total_stored_bytes: u64 = rows.iter().map(|r| r.stored_bytes).sum();

    // Positive-control mutant test: bake an uncompressed NVTEX1 store (or reuse if codec==None),
    // flip 1 exact byte on disk inside BC7_UNORM 1024x512 SW_64KB_S mip 3 offset 1337,
    // and assert the oracle catches the exact (tex_key, mip_level, byte_offset).
    let mutant_check = run_positive_control_mutant(work_dir, &prepared, &raw_sources)?;

    let all_passed = total_mismatched_mips == 0
        && mutant_check.caught
        && mutant_check.exact_location_match
        && mutant_check.false_positives_on_other_mips == 0;

    Ok(OracleMatrixReport {
        codec: codec.as_str().to_string(),
        textures_tested: rows.len(),
        total_mips_tested,
        mips_bit_exact,
        total_offset_oracle_elements_checked,
        total_tiled_bytes,
        total_linear_bytes,
        total_stored_bytes,
        all_passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        rows,
        mutant_check,
    })
}

fn run_positive_control_mutant<T>(
    work_dir: &Path,
    _prepared: &[T],
    raw_sources: &HashMap<[u8; 32], Vec<u8>>,
) -> Result<MutantCheckReport> {
    // Select BC7_UNORM 1024x512 SW_64KB_S plus 2 clean neighbor textures for the mutant store.
    let mutant_store_path = work_dir.join("oracle_mutant_control.nvtex");
    let cases = [
        (71u32, Swizzle::SW_64KB_S, 512u32, 512u32, 0x9001u64),
        (98u32, Swizzle::SW_64KB_S, 1024u32, 512u32, 0x9002u64), // target
        (80u32, Swizzle::SW_4KB_S, 1920u32, 1080u32, 0x9003u64),
    ];
    let mut writer = NvTexStoreWriter::create(&mutant_store_path, Compression::None)?;
    let mut local_sources: HashMap<[u8; 32], Vec<u8>> = HashMap::new();
    let mut target_hash = [0u8; 32];

    for (i, &(dxgi, swz, w, h, seed)) in cases.iter().enumerate() {
        let desc = TextureDesc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth_or_array: 1,
            mips: 0,
            format: dxgi,
            samples: 1,
            swizzle: swz,
        };
        let fix =
            generate_tiled_and_linear_fixture(&desc, seed, SyntheticProfile::StructuredGame)?;
        let (tiled, layout) = (fix.tiled, fix.layout);
        let mut fid = [0u8; 32];
        fid[0..8].copy_from_slice(&seed.to_le_bytes());
        let key = TextureKey {
            file_identity_hash: fid,
            offset: 0,
            raw_size: tiled.len() as u64,
            format: dxgi,
            width: w,
            height: h,
            mips: layout.mips.len() as u32,
            swizzle_mode: swz.0,
        };
        let baked = bake_from_tiled(key, &tiled, Compression::None, 3)?;
        if i == 1 {
            target_hash = baked.key_hash;
        }
        writer.write_entry(&baked)?;
        local_sources.insert(baked.key_hash, tiled);
    }
    let _ = raw_sources;
    writer.finish()?;

    // Read target entry to compute exact file byte offset for mip 3, byte offset 1337.
    let target_mip: u32 = 3;
    let target_byte_in_mip: usize = 1337;
    let (file_offset, target_key_hex) = {
        let reader = NvTexStoreReader::open(&mutant_store_path)?;
        let entry = reader.read_entry(&target_hash)?;
        let fp = &entry.footprints[target_mip as usize];
        assert!(
            (target_byte_in_mip as u64) < fp.subresource_size,
            "mutant byte offset must lie inside target mip"
        );
        (
            entry.payload_offset + fp.subresource_offset + target_byte_in_mip as u64,
            hex_encode(&entry.key_hash[..8]),
        )
    };

    // Flip 1 bit directly in the on-disk NVTEX1 payload!
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&mutant_store_path)
        .context("opening mutant store for 1-byte flip")?;
    f.seek(SeekFrom::Start(file_offset))?;
    let mut orig_buf = [0u8; 1];
    f.read_exact(&mut orig_buf)?;
    let original_byte = orig_buf[0];
    let mutated_byte = original_byte ^ 0x01;
    f.seek(SeekFrom::Start(file_offset))?;
    f.write_all(&[mutated_byte])?;
    f.flush()?;
    drop(f);

    // Run oracle verification across ALL entries in the mutated store.
    let reader = NvTexStoreReader::open(&mutant_store_path)?;
    let mut all_mismatches = Vec::new();
    for idx in &reader.entries {
        let entry = reader.read_entry(&idx.key_hash)?;
        let linear = reader.read_linear_chain_unchecked(&entry)?;
        let raw_tiled = local_sources.get(&idx.key_hash).unwrap();
        let (ms, _) = verify_entry_against_tiled(&entry, &linear, raw_tiled, false)?;
        all_mismatches.extend(ms);
    }

    let caught = !all_mismatches.is_empty();
    let detected = all_mismatches.first().cloned();
    let exact_location_match = detected.as_ref().is_some_and(|m| {
        m.tex_key == target_key_hex
            && m.mip_level == target_mip
            && m.byte_offset == target_byte_in_mip
            && m.expected_byte == original_byte
            && m.actual_byte == mutated_byte
    });
    let false_positives_on_other_mips = all_mismatches.len().saturating_sub(1);

    Ok(MutantCheckReport {
        target_tex_key: target_key_hex,
        target_format: "BC7_UNORM".to_string(),
        target_dims: "1024x512".to_string(),
        target_swizzle: "SW_64KB_S".to_string(),
        injected_mip_level: target_mip,
        injected_byte_offset_in_mip: target_byte_in_mip,
        injected_file_offset: file_offset,
        original_byte,
        mutated_byte,
        caught,
        exact_location_match,
        false_positives_on_other_mips,
        detected_mismatch: detected,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressionCodecRow {
    pub profile: String,
    pub codec_label: String,
    pub codec: String,
    pub zstd_level: i32,
    pub textures: usize,
    pub raw_linear_bytes: u64,
    pub stored_payload_bytes: u64,
    pub store_file_bytes: u64,
    pub ratio_raw_over_stored: f64,
    pub space_savings_pct: f64,
    pub encode_mb_s_1t: f64,
    pub decode_gb_s_1t: f64,
    pub decode_gb_s_mt: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressionBenchReport {
    pub cpu_threads: usize,
    pub rows: Vec<CompressionCodecRow>,
}

/// Benchmarks `raw linear BCn (none)` vs `zlib` vs `zstd` (levels 1, 3, 6) across both
/// realistic structured game BCn textures and high-entropy worst-case BCn textures,
/// measuring exact compression ratio, encode MB/s, and single-thread + multi-thread decode GB/s.
pub fn run_compression_benchmark(work_dir: &Path) -> Result<CompressionBenchReport> {
    std::fs::create_dir_all(work_dir)?;
    let profiles = [
        ("structured_game_bcn", SyntheticProfile::StructuredGame),
        ("high_entropy_bcn", SyntheticProfile::HighEntropy),
    ];
    let configs: [(&str, Compression, i32); 5] = [
        ("none (raw linear BCn)", Compression::None, 0),
        ("zlib (default L6 / zlib-rs)", Compression::Zlib, 0),
        ("zstd (level 1)", Compression::Zstd, 1),
        ("zstd (level 3)", Compression::Zstd, 3),
        ("zstd (level 6)", Compression::Zstd, 6),
    ];

    let mut rows = Vec::new();
    for (profile_name, profile) in profiles {
        // Build a 14-texture representative suite across all 7 formats at 2048x2048 and 1024x512.
        let mut linear_fixtures: Vec<(TextureKey, Vec<u8>, Vec<crate::store::MipFootprint>)> =
            Vec::new();
        for (i, fmt) in CORE_TITLE_FORMATS.iter().enumerate() {
            for (j, &(w, h)) in [(2048u32, 2048u32), (1024u32, 512u32)].iter().enumerate() {
                let desc = TextureDesc {
                    dimension: Dimension::Tex2d,
                    width: w,
                    height: h,
                    depth_or_array: 1,
                    mips: 0,
                    format: fmt.dxgi,
                    samples: 1,
                    swizzle: Swizzle::SW_64KB_S,
                };
                let seed = 0x5000 + (i as u64) * 100 + (j as u64);
                let fix =
                    generate_tiled_and_linear_fixture(&desc, seed, profile)?;
                let (tiled, linear, fps, layout) = (fix.tiled, fix.linear, fix.footprints, fix.layout);
                let mut fid = [0u8; 32];
                fid[0..8].copy_from_slice(&seed.to_le_bytes());
                let key = TextureKey {
                    file_identity_hash: fid,
                    offset: 0,
                    raw_size: tiled.len() as u64,
                    format: fmt.dxgi,
                    width: w,
                    height: h,
                    mips: layout.mips.len() as u32,
                    swizzle_mode: Swizzle::SW_64KB_S.0,
                };
                linear_fixtures.push((key, linear, fps));
            }
        }

        let raw_linear_bytes: u64 = linear_fixtures.iter().map(|(_, l, _)| l.len() as u64).sum();

        for (label, codec, zlevel) in configs {
            let t_enc = Instant::now();
            let mut encoded_entries = Vec::with_capacity(linear_fixtures.len());
            for (key, linear, fps) in &linear_fixtures {
                let payload = codec.compress(linear, zlevel)?;
                let full_hash = *blake3::hash(linear).as_bytes();
                encoded_entries.push(crate::store::BakedTexture {
                    key: *key,
                    key_hash: key.key_hash(),
                    codec,
                    footprints: fps.clone(),
                    uncompressed_size: linear.len() as u64,
                    full_chain_blake3: full_hash,
                    payload,
                });
            }
            let enc_s = t_enc.elapsed().as_secs_f64();

            let store_path = work_dir.join(format!(
                "bench_{profile_name}_{}_{zlevel}.nvtex",
                codec.as_str()
            ));
            let mut writer = NvTexStoreWriter::create(&store_path, codec)?;
            for b in &encoded_entries {
                writer.write_entry(b)?;
            }
            let write_stats = writer.finish()?;

            // Benchmark single-threaded decode from mmap NVTEX1 (3 passes, take best/avg).
            let reader = NvTexStoreReader::open(&store_path)?;
            let stored_entries: Vec<StoredEntry> = reader
                .entries
                .iter()
                .map(|idx| reader.read_entry(&idx.key_hash))
                .collect::<Result<Vec<_>>>()?;

            let passes = 3usize;
            let t_dec_1t = Instant::now();
            let mut checksum_acc = 0usize;
            for _ in 0..passes {
                for entry in &stored_entries {
                    let dec = reader.read_linear_chain_unchecked(entry)?;
                    checksum_acc = checksum_acc.wrapping_add(dec.len());
                }
            }
            let dec_1t_s = t_dec_1t.elapsed().as_secs_f64();
            std::hint::black_box(checksum_acc);

            // Benchmark multi-threaded decode via rayon (3 passes).
            let t_dec_mt = Instant::now();
            let mut mt_acc = 0usize;
            for _ in 0..passes {
                let sum: usize = stored_entries
                    .par_iter()
                    .map(|entry| reader.read_linear_chain_unchecked(entry).unwrap().len())
                    .sum();
                mt_acc = mt_acc.wrapping_add(sum);
            }
            let dec_mt_s = t_dec_mt.elapsed().as_secs_f64();
            std::hint::black_box(mt_acc);

            let total_dec_gb = (raw_linear_bytes as f64 * passes as f64) / 1e9;
            let encode_mb_s_1t = (raw_linear_bytes as f64 / 1e6) / enc_s.max(1e-9);
            let decode_gb_s_1t = total_dec_gb / dec_1t_s.max(1e-9);
            let decode_gb_s_mt = total_dec_gb / dec_mt_s.max(1e-9);
            let ratio = raw_linear_bytes as f64 / write_stats.total_stored_payload_bytes.max(1) as f64;
            let savings = (1.0 - (write_stats.total_stored_payload_bytes as f64 / raw_linear_bytes as f64)) * 100.0;

            rows.push(CompressionCodecRow {
                profile: profile_name.to_string(),
                codec_label: label.to_string(),
                codec: codec.as_str().to_string(),
                zstd_level: zlevel,
                textures: linear_fixtures.len(),
                raw_linear_bytes,
                stored_payload_bytes: write_stats.total_stored_payload_bytes,
                store_file_bytes: write_stats.total_file_bytes,
                ratio_raw_over_stored: ratio,
                space_savings_pct: savings,
                encode_mb_s_1t,
                decode_gb_s_1t,
                decode_gb_s_mt,
            });
        }
    }

    Ok(CompressionBenchReport {
        cpu_threads: rayon::current_num_threads(),
        rows,
    })
}
