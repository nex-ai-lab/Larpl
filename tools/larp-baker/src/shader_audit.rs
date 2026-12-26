//! Offline `shaders.rpf` SGD5 / DXBC / DXIL / XDAT / XBCH / FSSM Indexer &
//! Runtime-Catalog / Hot-Corpus Cross-Referencer.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::store::{inflate_raw_exact, inflate_zlib_exact};

pub const SGD5_MAGIC: &[u8; 4] = b"SGD5";
const SGD5_MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
const SGD5_MAX_UNPACKED: usize = 64 << 20;

const SHADERS_BIN_TAG: &[u8; 8] = b"VICPSHD1";
const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

const XDAT_OFFSET: usize = 0x18;
const MAX_XDAT_ENTRIES: usize = 64;
const KIND_NATIVE: u32 = 0x0d;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER: usize = 0x18;
const FSSM_VERSION: u32 = 0x101;
const FSSM_HEADER: usize = 0x10;
const GRAPHICS_SLOT_COUNT: u64 = 6;
const ABSENT_SLOT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_SIZE: u64 = 0x54;
const RECORD_FLAGS: usize = 0x14;
const FLAG_WAVE32: u32 = 1 << 5;
const RECORD_LDS: usize = 0x4c;
const RECORD_REGS: usize = 0x50;
const CS_RSRC2: usize = 0x24;

const FSSM_SLOTS: [(&str, usize); 8] = [
    ("ls", 0x08),
    ("hs", 0x10),
    ("es", 0x18),
    ("gs", 0x20),
    ("vs", 0x28),
    ("ps", 0x30),
    ("ms", 0x48),
    ("cs", 0x60),
];

/// Exact 64-bit FNV-1a hash matching `larp_shader::emit::code_key`.
pub fn fssm_code_key_u64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[derive(Debug, Clone, Copy)]
pub struct Sgd5RawRecord<'a> {
    pub offset: usize,
    pub name: Option<&'a str>,
    pub kind: u8,
    pub packed: &'a [u8],
    pub unpacked_size: usize,
}

/// Scans an SGD5 archive (`shaders.rpf`) for all validated SGD5 records in file order.
pub fn scan_sgd5_records(file: &[u8]) -> Vec<Sgd5RawRecord<'_>> {
    memchr::memmem::find_iter(file, &SGD5_MARKER)
        .filter_map(|at| parse_sgd5_at(file, at))
        .collect()
}

fn parse_sgd5_at(file: &[u8], at: usize) -> Option<Sgd5RawRecord<'_>> {
    let n = u32_le(file, at.checked_sub(4)?)? as usize;
    let n2 = u32_le(file, at + 4)? as usize;
    let unpacked_size = u32_le(file, at + 8)? as usize;
    if n2 != n || n < 12 || unpacked_size > SGD5_MAX_UNPACKED {
        return None;
    }
    let nul = at.checked_sub(6)?;
    let packed = file.get(at + 12..at + n)?;
    let name = (file[nul] == 0).then(|| name_before(file, nul)).flatten();
    Some(Sgd5RawRecord {
        offset: at,
        name,
        kind: file[at - 5],
        packed,
        unpacked_size,
    })
}

fn name_before(file: &[u8], nul: usize) -> Option<&str> {
    let run = file[..nul]
        .iter()
        .rposition(|b| !b.is_ascii_graphic())
        .map_or(0, |p| p + 1);
    (run.saturating_sub(1)..nul)
        .find(|&l| usize::from(file[l]) == nul - l)
        .and_then(|l| std::str::from_utf8(&file[l + 1..nul]).ok())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FssmProgramInfo {
    pub stage: String,
    pub wave_size: u8,
    pub vgprs: u16,
    pub sgprs: u16,
    pub lds_bytes: u32,
    pub code_bytes: usize,
    pub fssm_code_key: String,
}

#[derive(Debug, Clone)]
pub struct ParsedDxbcFssm {
    pub blake3_hash16: String,
    pub nobc_verified: bool,
    pub has_llvm_bitcode: bool,
    pub shader_model: String,
    pub raw_fssm_bytes: usize,
    pub programs: Vec<FssmProgramInfo>,
}

/// Parses an unpacked DXBC shader container, checks `NOBC` vs LLVM bitcode,
/// extracts all `XDAT`/`XBCH`/`FSSM` native GFX10 programs and their register/wave/LDS metadata.
pub fn parse_dxbc_container(container: &[u8]) -> Result<ParsedDxbcFssm> {
    let blake3_hash16 = blake3::hash(container).to_hex()[..16].to_owned();
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        bail!("container lacks DXBC magic");
    }
    let part_count = u32_le(container, 28)
        .ok_or_else(|| anyhow::anyhow!("truncated DXBC header"))? as usize;
    let mut dxil_part: Option<&[u8]> = None;
    for i in 0..part_count {
        let part_off = u32_le(container, 32 + 4 * i)
            .ok_or_else(|| anyhow::anyhow!("truncated DXBC part offset table"))?
            as usize;
        let fourcc = container
            .get(part_off..part_off + 4)
            .ok_or_else(|| anyhow::anyhow!("DXBC part fourcc OOB"))?;
        let part_len = u32_le(container, part_off + 4)
            .ok_or_else(|| anyhow::anyhow!("DXBC part length OOB"))?
            as usize;
        let part_data = container
            .get(part_off + 8..part_off + 8 + part_len)
            .ok_or_else(|| anyhow::anyhow!("DXBC part data OOB"))?;
        if fourcc == b"DXIL" {
            dxil_part = Some(part_data);
            break;
        }
    }
    let part = dxil_part.ok_or_else(|| anyhow::anyhow!("DXBC container has no DXIL part"))?;
    if part.len() < 24 || part.get(8..12) != Some(b"DXIL") {
        bail!("DXIL part missing DXIL header magic");
    }
    let version = u32_le(part, 0).unwrap();
    let sm_major = (version >> 4) & 0xF;
    let sm_minor = version & 0xF;
    let shader_model = format!("{sm_major}.{sm_minor}");

    let bc_off = u32_le(part, 16).unwrap() as usize;
    let bc_len = u32_le(part, 20).unwrap() as usize;
    let bc_start = 8 + bc_off;
    let bitcode = part
        .get(bc_start..bc_start + bc_len)
        .ok_or_else(|| anyhow::anyhow!("DXIL bitcode slice OOB"))?;
    let nobc_verified = bitcode == b"NOBC";
    let has_llvm_bitcode = bitcode.starts_with(&LLVM_BITCODE_MAGIC);

    // Parse XDAT table at +0x18 inside DXIL part.
    let mut programs = Vec::new();
    let mut raw_fssm_bytes = 0usize;

    if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) == Some(b"XDAT") {
        let count = u32_le(part, XDAT_OFFSET + 4).unwrap_or(0) as usize;
        if count > MAX_XDAT_ENTRIES {
            bail!("implausible XDAT entry count: {count}");
        }
        for i in 0..count {
            let at = XDAT_OFFSET + 12 + 12 * i;
            let kind = u32_le(part, at).ok_or_else(|| anyhow::anyhow!("XDAT entry OOB"))?;
            if kind != KIND_NATIVE {
                continue;
            }
            let off = u32_le(part, at + 4).unwrap() as usize;
            let size = u32_le(part, at + 8).unwrap() as usize;
            let blob = part
                .get(off..off + size)
                .ok_or_else(|| anyhow::anyhow!("XDAT native blob OOB"))?;
            if blob.get(0..4) != Some(b"XBCH") {
                bail!("XDAT kind 0x0d lacks XBCH magic");
            }
            let xbch_ver = u32_le(blob, 4).ok_or_else(|| anyhow::anyhow!("XBCH header OOB"))?;
            if xbch_ver != XBCH_VERSION {
                bail!("unexpected XBCH version {xbch_ver}");
            }
            let packed_size = u64_le(blob, 8).unwrap() as usize;
            let unpacked_size = u64_le(blob, 16).unwrap() as usize;
            let zlib_stream = blob
                .get(XBCH_HEADER..XBCH_HEADER + packed_size)
                .ok_or_else(|| anyhow::anyhow!("XBCH compressed payload OOB"))?;
            let fssm = inflate_zlib_exact(zlib_stream, unpacked_size)
                .context("inflating XBCH FSSM payload")?;
            raw_fssm_bytes += fssm.len();
            parse_fssm_programs(&fssm, &mut programs)?;
        }
    }

    Ok(ParsedDxbcFssm {
        blake3_hash16,
        nobc_verified,
        has_llvm_bitcode,
        shader_model,
        raw_fssm_bytes,
        programs,
    })
}

fn parse_fssm_programs(fssm: &[u8], out: &mut Vec<FssmProgramInfo>) -> Result<()> {
    if fssm.get(0..4) != Some(b"FSSM") {
        bail!("native blob lacks FSSM magic");
    }
    if u32_le(fssm, 4) != Some(FSSM_VERSION) {
        bail!("unknown FSSM version");
    }
    let payload_len = u64_le(fssm, 8).ok_or_else(|| anyhow::anyhow!("FSSM header OOB"))? as usize;
    let payload = fssm
        .get(FSSM_HEADER..FSSM_HEADER + payload_len)
        .ok_or_else(|| anyhow::anyhow!("FSSM payload OOB"))?;
    if u64_le(payload, 0) != Some(GRAPHICS_SLOT_COUNT) {
        bail!("unexpected FSSM graphics slot count");
    }

    for &(stage_name, slot_off) in &FSSM_SLOTS {
        let start = u64_le(payload, slot_off).ok_or_else(|| anyhow::anyhow!("FSSM slot OOB"))?;
        if start == ABSENT_SLOT {
            continue;
        }
        let start_u = start as usize;
        let rec = payload
            .get(start_u..start_u + RECORD_SIZE as usize)
            .ok_or_else(|| anyhow::anyhow!("FSSM record OOB"))?;
        let code_off = u64_le(rec, 0).unwrap() as usize;
        let code_size = u64_le(rec, 8).unwrap() as usize;
        let code = payload
            .get(code_off..code_off + code_size)
            .ok_or_else(|| anyhow::anyhow!("FSSM native code OOB"))?;
        let flags = u32_le(rec, RECORD_FLAGS).unwrap();
        let wave_size: u8 = if (flags & FLAG_WAVE32) != 0 { 32 } else { 64 };
        let regs = u32_le(rec, RECORD_REGS).unwrap();
        let vgprs = (regs & 0x3FF) as u16;
        let sgprs = ((regs >> 20) & 0xFF) as u16;
        let rec_lds = u32_le(rec, RECORD_LDS).unwrap();
        let lds_bytes = if stage_name == "cs" {
            let stage_data = &payload[start_u + RECORD_SIZE as usize..];
            let rsrc2 = u32_le(stage_data, CS_RSRC2).unwrap_or(0);
            let rsrc2_lds = ((rsrc2 >> 15) & 0x1FF) * 512;
            rec_lds.max(rsrc2_lds)
        } else {
            rec_lds
        };

        out.push(FssmProgramInfo {
            stage: stage_name.to_string(),
            wave_size,
            vgprs,
            sgprs,
            lds_bytes,
            code_bytes: code.len(),
            fssm_code_key: format!("{:016x}", fssm_code_key_u64(code)),
        });
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderRpfIndexRecord {
    pub record_index: usize,
    pub sgd5_offset: usize,
    pub sgd5_kind: u8,
    pub name: Option<String>,
    pub blake3_hash16: String,
    pub fssm_code_key: String,
    pub stage: String,
    pub wave_size: u8,
    pub vgprs: u16,
    pub sgprs: u16,
    pub lds_bytes: u32,
    pub nobc_verified: bool,
    pub has_llvm_bitcode: bool,
    pub compressed_bytes: usize,
    pub unpacked_container_bytes: usize,
    pub raw_fssm_bytes: usize,
    pub code_bytes: usize,
    pub fssm_program_count: usize,
    pub in_hot_corpus: bool,
    pub in_runtime_catalog: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageBreakdown {
    pub records: usize,
    pub unique_containers: usize,
    pub wave64: usize,
    pub wave32: usize,
    pub max_vgprs: u16,
    pub max_sgprs: u16,
    pub with_lds: usize,
    pub max_lds_bytes: u32,
    pub total_code_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogCrossRef {
    pub hot_corpus_total: usize,
    pub hot_corpus_in_rpf: usize,
    pub hot_corpus_missing_from_rpf: usize,
    pub hot_corpus_missing_sample: Vec<String>,
    pub runtime_catalog_total: usize,
    pub runtime_catalog_in_rpf: usize,
    pub runtime_catalog_missing_from_rpf: usize,
    pub runtime_catalog_missing_sample: Vec<String>,
    pub rpf_unique_in_both_hot_and_runtime: usize,
    pub rpf_unique_only_in_rpf: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderAuditSummary {
    pub rpf_path: String,
    pub rpf_file_bytes: u64,
    pub total_sgd5_records: usize,
    pub parsed_ok: usize,
    pub parse_errors: usize,
    pub unique_blake3_containers: usize,
    pub duplicate_sgd5_records: usize,
    pub unique_fssm_code_keys: usize,
    pub total_fssm_programs: usize,
    pub nobc_verified_count: usize,
    pub llvm_bitcode_count: usize,
    pub named_records: usize,
    pub total_compressed_bytes: u64,
    pub total_unpacked_container_bytes: u64,
    pub total_raw_fssm_bytes: u64,
    pub total_gfx10_code_bytes: u64,
    pub scan_ms: f64,
    pub parse_and_extract_ms: f64,
    pub crossref_ms: f64,
    pub total_wall_ms: f64,
    pub rpf_throughput_mb_s: f64,
    pub records_per_sec: f64,
    pub cpu_threads: usize,
    pub by_stage: BTreeMap<String, StageBreakdown>,
    pub cross_reference: CatalogCrossRef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderRpfIndexFile {
    pub summary: ShaderAuditSummary,
    pub records: Vec<ShaderRpfIndexRecord>,
}

/// Loads all unique `blake3_hash16` keys from a `VICPSHD1` `created-shaders.bin` catalog.
pub fn load_created_shaders_bin_hashes(path: &Path) -> Result<HashSet<String>> {
    let file = File::open(path)
        .with_context(|| format!("opening created-shaders.bin at {}", path.display()))?;
    // SAFETY: read-only immutable mapping of catalog file.
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() < SHADERS_BIN_TAG.len() || &mmap[..SHADERS_BIN_TAG.len()] != SHADERS_BIN_TAG {
        bail!("{} lacks VICPSHD1 header", path.display());
    }
    let mut slices: Vec<&[u8]> = Vec::new();
    let mut pos = SHADERS_BIN_TAG.len();
    while pos + 4 <= mmap.len() {
        let len = u32::from_le_bytes(mmap[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > mmap.len() {
            break;
        }
        slices.push(&mmap[pos..pos + len]);
        pos += len;
    }
    let hashes: HashSet<String> = slices
        .par_iter()
        .map(|s| blake3::hash(s).to_hex()[..16].to_owned())
        .collect();
    Ok(hashes)
}

/// Loads all unique `blake3_hash16` keys from a hot-corpus directory (`<hash16>.dxil` or `.dxbc`)
/// OR from a `created-shaders.bin` file if `path` is a file.
pub fn load_hot_corpus_hashes(path: &Path) -> Result<HashSet<String>> {
    if path.is_file() {
        return load_created_shaders_bin_hashes(path);
    }
    let mut hashes = HashSet::new();
    for entry in std::fs::read_dir(path)
        .with_context(|| format!("reading hot corpus dir {}", path.display()))?
    {
        let entry = entry?;
        let p = entry.path();
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            // Handle `<hash16>.dxil` or `<hash16>.compute.dxil`
            let prefix = stem.split('.').next().unwrap_or(stem);
            if prefix.len() == 16 && prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
                hashes.insert(prefix.to_ascii_lowercase());
            }
        }
    }
    Ok(hashes)
}

/// Runs the full offline `shaders.rpf` audit, cross-referencing against the hot corpus
/// and runtime catalog, and writes `shaders_rpf_index.json` if `output_json` is provided.
pub fn run_shader_audit(
    rpf_path: &Path,
    hot_corpus_path: Option<&Path>,
    runtime_catalog_path: Option<&Path>,
    output_json: Option<&Path>,
) -> Result<ShaderAuditSummary> {
    let t_total = Instant::now();

    let file = File::open(rpf_path)
        .with_context(|| format!("opening shaders.rpf at {}", rpf_path.display()))?;
    let rpf_file_bytes = file.metadata()?.len();
    // SAFETY: read-only immutable mapping of shaders.rpf.
    let mmap = unsafe { Mmap::map(&file)? };

    let t_scan = Instant::now();
    let raw_records = scan_sgd5_records(&mmap);
    let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

    // Parse & extract all 26,503 records in parallel on all CPU cores.
    let t_parse = Instant::now();
    let parsed_results: Vec<Result<ShaderRpfIndexRecord>> = raw_records
        .par_iter()
        .enumerate()
        .map(|(idx, rec)| {
            let container = inflate_raw_exact(rec.packed, rec.unpacked_size).with_context(|| {
                format!(
                    "SGD5 raw deflate failed at record #{idx} offset {:#x}",
                    rec.offset
                )
            })?;
            let parsed = parse_dxbc_container(&container).with_context(|| {
                format!(
                    "DXBC/FSSM parse failed at record #{idx} offset {:#x}",
                    rec.offset
                )
            })?;
            // Primary program selection: prefer main stage (ps/cs/ms/vs) if multiple exist.
            let primary = parsed
                .programs
                .iter()
                .find(|p| matches!(p.stage.as_str(), "ps" | "cs" | "ms" | "vs"))
                .or_else(|| parsed.programs.first());
            let (stage, wave_size, vgprs, sgprs, lds_bytes, fssm_code_key, code_bytes) =
                match primary {
                    Some(p) => (
                        p.stage.clone(),
                        p.wave_size,
                        p.vgprs,
                        p.sgprs,
                        p.lds_bytes,
                        p.fssm_code_key.clone(),
                        p.code_bytes,
                    ),
                    None => (
                        "unknown".to_string(),
                        0,
                        0,
                        0,
                        0,
                        "0000000000000000".to_string(),
                        0,
                    ),
                };

            Ok(ShaderRpfIndexRecord {
                record_index: idx,
                sgd5_offset: rec.offset,
                sgd5_kind: rec.kind,
                name: rec.name.map(str::to_owned),
                blake3_hash16: parsed.blake3_hash16,
                fssm_code_key,
                stage,
                wave_size,
                vgprs,
                sgprs,
                lds_bytes,
                nobc_verified: parsed.nobc_verified,
                has_llvm_bitcode: parsed.has_llvm_bitcode,
                compressed_bytes: rec.packed.len(),
                unpacked_container_bytes: rec.unpacked_size,
                raw_fssm_bytes: parsed.raw_fssm_bytes,
                code_bytes,
                fssm_program_count: parsed.programs.len(),
                in_hot_corpus: false,
                in_runtime_catalog: false,
            })
        })
        .collect();
    let parse_and_extract_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

    let t_xref = Instant::now();
    let hot_hashes = match hot_corpus_path {
        Some(p) if p.exists() => load_hot_corpus_hashes(p)?,
        _ => HashSet::new(),
    };
    let runtime_hashes = match runtime_catalog_path {
        Some(p) if p.exists() => load_created_shaders_bin_hashes(p)?,
        _ => HashSet::new(),
    };

    let mut records = Vec::with_capacity(parsed_results.len());
    let mut parse_errors = 0usize;
    for res in parsed_results {
        match res {
            Ok(mut r) => {
                r.in_hot_corpus = hot_hashes.contains(&r.blake3_hash16);
                r.in_runtime_catalog = runtime_hashes.contains(&r.blake3_hash16);
                records.push(r);
            }
            Err(_) => {
                parse_errors += 1;
            }
        }
    }

    // Aggregate statistics.
    let mut unique_hashes: HashSet<String> = HashSet::with_capacity(records.len());
    let mut unique_code_keys: HashSet<String> = HashSet::with_capacity(records.len());
    let mut stage_unique: HashMap<String, HashSet<String>> = HashMap::new();
    let mut by_stage: BTreeMap<String, StageBreakdown> = BTreeMap::new();

    let mut total_fssm_programs = 0usize;
    let mut nobc_verified_count = 0usize;
    let mut llvm_bitcode_count = 0usize;
    let mut named_records = 0usize;
    let mut total_compressed_bytes = 0u64;
    let mut total_unpacked_container_bytes = 0u64;
    let mut total_raw_fssm_bytes = 0u64;
    let mut total_gfx10_code_bytes = 0u64;

    for r in &records {
        unique_hashes.insert(r.blake3_hash16.clone());
        unique_code_keys.insert(r.fssm_code_key.clone());
        total_fssm_programs += r.fssm_program_count;
        if r.nobc_verified {
            nobc_verified_count += 1;
        }
        if r.has_llvm_bitcode {
            llvm_bitcode_count += 1;
        }
        if r.name.is_some() {
            named_records += 1;
        }
        total_compressed_bytes += r.compressed_bytes as u64;
        total_unpacked_container_bytes += r.unpacked_container_bytes as u64;
        total_raw_fssm_bytes += r.raw_fssm_bytes as u64;
        total_gfx10_code_bytes += r.code_bytes as u64;

        let entry = by_stage.entry(r.stage.clone()).or_insert(StageBreakdown {
            records: 0,
            unique_containers: 0,
            wave64: 0,
            wave32: 0,
            max_vgprs: 0,
            max_sgprs: 0,
            with_lds: 0,
            max_lds_bytes: 0,
            total_code_bytes: 0,
        });
        entry.records += 1;
        if r.wave_size == 64 {
            entry.wave64 += 1;
        } else if r.wave_size == 32 {
            entry.wave32 += 1;
        }
        entry.max_vgprs = entry.max_vgprs.max(r.vgprs);
        entry.max_sgprs = entry.max_sgprs.max(r.sgprs);
        if r.lds_bytes > 0 {
            entry.with_lds += 1;
        }
        entry.max_lds_bytes = entry.max_lds_bytes.max(r.lds_bytes);
        entry.total_code_bytes += r.code_bytes as u64;
        stage_unique
            .entry(r.stage.clone())
            .or_default()
            .insert(r.blake3_hash16.clone());
    }
    for (stage, set) in stage_unique {
        if let Some(sb) = by_stage.get_mut(&stage) {
            sb.unique_containers = set.len();
        }
    }

    let mut hot_missing: Vec<String> = hot_hashes
        .iter()
        .filter(|h| !unique_hashes.contains(*h))
        .cloned()
        .collect();
    hot_missing.sort();
    let hot_in_rpf = hot_hashes.len() - hot_missing.len();

    let mut runtime_missing: Vec<String> = runtime_hashes
        .iter()
        .filter(|h| !unique_hashes.contains(*h))
        .cloned()
        .collect();
    runtime_missing.sort();
    let runtime_in_rpf = runtime_hashes.len() - runtime_missing.len();

    let rpf_unique_in_both = unique_hashes
        .iter()
        .filter(|h| hot_hashes.contains(*h) && runtime_hashes.contains(*h))
        .count();
    let rpf_unique_only_in_rpf = unique_hashes
        .iter()
        .filter(|h| !hot_hashes.contains(*h) && !runtime_hashes.contains(*h))
        .count();

    let crossref_ms = t_xref.elapsed().as_secs_f64() * 1000.0;
    let total_wall_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let parse_s = ((scan_ms + parse_and_extract_ms) / 1000.0).max(1e-9);
    let rpf_throughput_mb_s = (rpf_file_bytes as f64 / (1024.0 * 1024.0)) / parse_s;
    let records_per_sec = records.len() as f64 / parse_s;

    let summary = ShaderAuditSummary {
        rpf_path: rpf_path.display().to_string(),
        rpf_file_bytes,
        total_sgd5_records: raw_records.len(),
        parsed_ok: records.len(),
        parse_errors,
        unique_blake3_containers: unique_hashes.len(),
        duplicate_sgd5_records: records.len().saturating_sub(unique_hashes.len()),
        unique_fssm_code_keys: unique_code_keys.len(),
        total_fssm_programs,
        nobc_verified_count,
        llvm_bitcode_count,
        named_records,
        total_compressed_bytes,
        total_unpacked_container_bytes,
        total_raw_fssm_bytes,
        total_gfx10_code_bytes,
        scan_ms,
        parse_and_extract_ms,
        crossref_ms,
        total_wall_ms,
        rpf_throughput_mb_s,
        records_per_sec,
        cpu_threads: rayon::current_num_threads(),
        by_stage,
        cross_reference: CatalogCrossRef {
            hot_corpus_total: hot_hashes.len(),
            hot_corpus_in_rpf: hot_in_rpf,
            hot_corpus_missing_from_rpf: hot_missing.len(),
            hot_corpus_missing_sample: hot_missing.into_iter().take(10).collect(),
            runtime_catalog_total: runtime_hashes.len(),
            runtime_catalog_in_rpf: runtime_in_rpf,
            runtime_catalog_missing_from_rpf: runtime_missing.len(),
            runtime_catalog_missing_sample: runtime_missing.into_iter().take(10).collect(),
            rpf_unique_in_both_hot_and_runtime: rpf_unique_in_both,
            rpf_unique_only_in_rpf,
        },
    };

    if let Some(out_path) = output_json {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let out_file = File::create(out_path)
            .with_context(|| format!("creating {}", out_path.display()))?;
        let writer = BufWriter::with_capacity(4 << 20, out_file);
        let payload = ShaderRpfIndexFile {
            summary: summary.clone(),
            records,
        };
        serde_json::to_writer(writer, &payload)?;
    }

    Ok(summary)
}

#[inline]
fn u32_le(buf: &[u8], off: usize) -> Option<u32> {
    buf.get(off..off + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

#[inline]
fn u64_le(buf: &[u8], off: usize) -> Option<u64> {
    buf.get(off..off + 8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
}
