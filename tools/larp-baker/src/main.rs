//! `native-vi-baker` — Offline Asset De-Xboxer CLI.
//!
//! Subcommands:
//!   - `store-bake`:   Phase 3 Route A `NVTEX1` linear-BCn store baker, request-log crawler & compression bench
//!   - `verify-store`: 100% bit-exact mip-hash oracle + independent offset cross-check + 1-byte mutant verifier
//!   - `shader-audit`: Offline `shaders.rpf` SGD5/FSSM indexer & hot/runtime catalog cross-referencer
//!   - `verify-ttpf`:  Check every texture record of the title's `.ttpf` archives against its blocks
//!   - `ttpf-bake`:    Bake each `.ttpf` archive into an `NVTXP001` linear-BCn GDeflate pack

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use larp_baker::gdeflate::DEFAULT_LEVEL;
use larp_baker::oracle::{run_compression_benchmark, run_full_oracle_matrix};
use larp_baker::pack;
use larp_baker::shader_audit::run_shader_audit;
use larp_baker::store::{Compression, NvTexStoreReader};
use larp_baker::texture_bake::crawl_request_log;
use larp_baker::ttpf_bake;

#[derive(Parser, Debug)]
#[command(
    name = "larp-baker",
    version,
    about = "Offline Asset De-Xboxer: NVTEX1 linear-BCn store baker, bit-exact mip-hash oracle, and shaders.rpf indexer"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Convert a texture JSONL or (--memory) exact-key TSV to a new DirectStorage pack.
    PcBake {
        #[arg(long)]
        request_log: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        memory: bool,
        #[arg(
            long,
            default_value_t = DEFAULT_LEVEL,
            value_parser = clap::value_parser!(u8).range(1..=12),
            help = "GDeflate level 1..=12; 6 reproduces packs from the previous baker"
        )]
        level: u8,
        #[arg(
            long,
            requires = "memory",
            help = "Bake only BCPack rows and skip raw and plain-zlib rows that are read from the archives directly"
        )]
        bcpack_only: bool,
    },
    #[command(
        about = "Verify the magic, header, index bounds, full BLAKE3 and GDeflate streams of an NVTEX2, NVDS1 or NVTXP001 pack"
    )]
    VerifyPack {
        #[arg(long, help = "textures.nvtex (NVTEX2), nvds.pack (NVDS1) or <archive>.txp (NVTXP001)")]
        pack: PathBuf,
        #[arg(
            long,
            help = "NVDS1 sidecar index; defaults to the pack path with an .index extension"
        )]
        index: Option<PathBuf>,
        #[arg(long, help = "Also decode every GDeflate entry in full")]
        decode_check: bool,
    },
    /// Check every texture record of every `.ttpf` archive under a game directory against its blocks.
    VerifyTtpf {
        #[arg(long)]
        game_dir: PathBuf,
        #[arg(
            long,
            help = "Only archives whose relative path contains this text, or matches it as a * and ? pattern"
        )]
        only: Option<String>,
    },
    /// Bake every `.ttpf` archive under a game directory into one `NVTXP001` pack each.
    TtpfBake {
        #[arg(long)]
        game_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(
            long,
            default_value_t = ttpf_bake::DEFAULT_LEVEL,
            value_parser = clap::value_parser!(u8).range(1..=12),
            help = "GDeflate level 1..=12"
        )]
        level: u8,
        #[arg(
            long,
            help = "Only archives whose relative path contains this text, or matches it as a * and ? pattern"
        )]
        only: Option<String>,
        #[arg(long, help = "Worker threads; defaults to every core")]
        threads: Option<usize>,
        #[arg(
            long,
            default_value_t = ttpf_bake::DEFAULT_BATCH_MIB,
            help = "Unpacked texture bytes per compression batch, in MiB"
        )]
        batch_mib: usize,
        #[arg(long, help = "Rebake packs that are already whole and current")]
        force: bool,
        #[arg(long, help = "Decode each encoded tile and compare it with the input")]
        decode_verify: bool,
        #[arg(long, help = "Re-read and verify the complete sealed pack")]
        verify_after_write: bool,
    },
    /// Bake Xbox tiled/BCPack/zlib textures into a Phase 3 Route A `NVTEX1` final-form linear-BCn store.
    StoreBake {
        /// Path to a JSONL request log to crawl and pre-populate the `NVTEX1` store.
        #[arg(long)]
        request_log: Option<PathBuf>,

        /// Output path for the `NVTEX1` store file (e.g. `store.nvtex`).
        #[arg(long, default_value = "store.nvtex")]
        out: PathBuf,

        /// Store payload compression codec (`none`, `zlib`, or `zstd`).
        #[arg(long, value_enum, default_value = "zstd")]
        compress: Compression,

        /// Zstd compression level when `--compress zstd` is selected.
        #[arg(long, default_value_t = 3)]
        zstd_level: i32,

        /// Optional JSON output path for the bake manifest or compression benchmark.
        #[arg(long)]
        manifest_out: Option<PathBuf>,

        /// Run the full multi-format compression ratio & decode GB/s benchmark (`none` vs `zlib` vs `zstd`).
        #[arg(long)]
        bench_compression: bool,

        /// Working directory for temporary benchmark stores.
        #[arg(long, default_value = "/tmp/larp-bench")]
        work_dir: PathBuf,
    },

    /// Run the 100% bit-exact mip-hash verification oracle + positive-control 1-byte mutant test.
    VerifyStore {
        /// Run the full 7-format x 2-swizzle x 3-ladder texture oracle matrix (48 textures, 544 mips).
        #[arg(long)]
        full_matrix: bool,

        /// Existing `NVTEX1` store to inspect & verify header/index/full-chain BLAKE3 integrity.
        #[arg(long)]
        store: Option<PathBuf>,

        /// Codec used when baking the `--full-matrix` verification store.
        #[arg(long, value_enum, default_value = "zstd")]
        compress: Compression,

        /// Zstd level for `--full-matrix`.
        #[arg(long, default_value_t = 3)]
        zstd_level: i32,

        /// Working directory for `--full-matrix` verification stores.
        #[arg(long, default_value = "/tmp/larp-oracle")]
        work_dir: PathBuf,

        /// Optional JSON report output path.
        #[arg(long)]
        json_out: Option<PathBuf>,
    },

    /// Audit & index all SGD5/FSSM records in `shaders.rpf` and cross-reference hot/runtime catalogs.
    ShaderAudit {
        /// Path to `shaders.rpf`.
        #[arg(long, default_value = "shaders.rpf")]
        rpf: PathBuf,

        /// Path to the 2,527-shader hot corpus directory (`*.dxil`) or `created-shaders.bin`.
        #[arg(long, default_value = "hot-corpus")]
        hot_corpus: PathBuf,

        /// Path to the 19,050-shader runtime catalog `created-shaders.bin`.
        #[arg(long, default_value = "created-shaders.bin")]
        runtime_catalog: PathBuf,

        /// Output JSON index path (`shaders_rpf_index.json`).
        #[arg(long, default_value = "shaders_rpf_index.json")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::PcBake {
            request_log,
            out,
            memory,
            level,
            bcpack_only,
        } => {
            println!(
                "GDeflate level={level} threads={}",
                rayon::current_num_threads()
            );
            let options = pack::Options {
                memory,
                level,
                bcpack_only,
            };
            pack::bake(&request_log, &out, options)
        }
        Command::VerifyPack {
            pack,
            index: _,
            decode_check,
        } if ttpf_bake::is_txp(&pack)? => {
            let report = ttpf_bake::verify_pack(&pack, decode_check)?;
            println!(
                "verify-pack PASS NVTXP001 textures={} units={} level={} payload_bytes={} decoded_bytes={} blake3={} decode_check={}",
                report.textures,
                report.units,
                report.level,
                report.payload_bytes,
                report.decoded_bytes,
                report.blake3,
                if decode_check { "full" } else { "structure" }
            );
            Ok(())
        }
        Command::VerifyPack {
            pack,
            index,
            decode_check,
        } => {
            let report = pack::verify(&pack, index.as_deref(), decode_check)?;
            println!(
                "verify-pack PASS {} entries={} gdeflate={} raw={} payload_bytes={} decoded_bytes={} blake3={} decode_check={}",
                report.format,
                report.entries,
                report.gdeflate,
                report.raw,
                report.payload_bytes,
                report.decoded_bytes,
                report.blake3,
                if decode_check { "full" } else { "structure" }
            );
            Ok(())
        }
        Command::VerifyTtpf { game_dir, only } => verify_ttpf(&game_dir, only.as_deref()),
        Command::TtpfBake {
            game_dir,
            out_dir,
            level,
            only,
            threads,
            batch_mib,
            force,
            decode_verify,
            verify_after_write,
        } => {
            anyhow::ensure!(threads != Some(0), "--threads must be at least 1");
            anyhow::ensure!(batch_mib > 0, "--batch-mib must be at least 1");
            let options = ttpf_bake::Options {
                level,
                only,
                force,
                threads,
                batch_bytes: batch_mib
                    .checked_mul(1 << 20)
                    .context("--batch-mib is too large")?,
                verify_tiles: decode_verify,
                verify_after_write,
            };
            let tables = larp_formats::bcpack::Tables::builtin()
                .map_err(|e| anyhow::anyhow!("{}", e.0))?;
            let s = ttpf_bake::bake_with(&game_dir, &out_dir, &options, &tables, |rel, one| {
                println!(
                    "TXP_COMPLETE {}",
                    serde_json::json!({
                        "archive": rel,
                        "kept": one.kept,
                        "size": one.size,
                        "units": one.units,
                        "blake3": blake3::Hash::from_bytes(one.seal).to_hex().as_str(),
                    })
                );
                if one.kept {
                    println!("kept {rel}");
                } else {
                    println!(
                        "baked {rel} textures={} units={} linear_bytes={} packed_bytes={}",
                        one.textures, one.units, one.linear_bytes, one.packed_bytes
                    );
                }
            })?;
            println!(
                "ttpf-bake PASS archives={} baked={} kept={} textures={} units={} source_bytes={} linear_bytes={} packed_bytes={} level={level} threads={}",
                s.archives,
                s.baked,
                s.kept,
                s.textures,
                s.units,
                s.source_bytes,
                s.linear_bytes,
                s.packed_bytes,
                s.threads
            );
            Ok(())
        }
        Command::StoreBake {
            request_log,
            out,
            compress,
            zstd_level,
            manifest_out,
            bench_compression,
            work_dir,
        } => {
            if bench_compression {
                let report = run_compression_benchmark(&work_dir)?;
                println!(
                    "=== NVTEX1 Compression Ratio & Decode Throughput Benchmark ({} CPU threads) ===",
                    report.cpu_threads
                );
                println!(
                    "{:<22} {:<28} {:>10} {:>10} {:>7} {:>8} {:>10} {:>10} {:>10}",
                    "Profile",
                    "Codec",
                    "Raw(MiB)",
                    "Out(MiB)",
                    "Ratio",
                    "Saved%",
                    "Enc(MB/s)",
                    "Dec1T(GB/s)",
                    "DecMT(GB/s)"
                );
                for r in &report.rows {
                    println!(
                        "{:<22} {:<28} {:>10.2} {:>10.2} {:>6.2}x {:>7.1}% {:>10.1} {:>10.2} {:>10.2}",
                        r.profile,
                        r.codec_label,
                        r.raw_linear_bytes as f64 / (1024.0 * 1024.0),
                        r.stored_payload_bytes as f64 / (1024.0 * 1024.0),
                        r.ratio_raw_over_stored,
                        r.space_savings_pct,
                        r.encode_mb_s_1t,
                        r.decode_gb_s_1t,
                        r.decode_gb_s_mt
                    );
                }
                if let Some(json_path) = manifest_out {
                    if let Some(p) = json_path.parent()
                        && !p.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
                    println!("Saved benchmark JSON -> {}", json_path.display());
                }
                return Ok(());
            }

            let log_path = request_log.ok_or_else(|| {
                anyhow::anyhow!(
                    "pass either `--request-log <path.jsonl>` or `--bench-compression`"
                )
            })?;
            let summary = crawl_request_log(&log_path, &out, compress, zstd_level, None)?;
            println!(
                "Baked NVTEX1 store: {} ({} unique entries, {} duplicates skipped)",
                out.display(),
                summary.unique_baked,
                summary.duplicates_skipped
            );
            println!(
                "  Source: {:.2} MiB -> Linear D3D12 BCn: {:.2} MiB -> Stored ({}): {:.2} MiB ({:.2}x, file {:.2} MiB)",
                summary.total_source_bytes as f64 / (1024.0 * 1024.0),
                summary.total_linear_bytes as f64 / (1024.0 * 1024.0),
                summary.compression,
                summary.total_stored_payload_bytes as f64 / (1024.0 * 1024.0),
                summary.compression_ratio,
                summary.total_store_file_bytes as f64 / (1024.0 * 1024.0),
            );
            println!(
                "  Elapsed: {:.1} ms ({:.1} MiB/s linear throughput)",
                summary.elapsed_ms, summary.linear_throughput_mb_s
            );
            if let Some(manifest) = manifest_out {
                if let Some(p) = manifest.parent()
                    && !p.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&manifest, serde_json::to_string_pretty(&summary)?)?;
                println!("  Manifest -> {}", manifest.display());
            }
            Ok(())
        }

        Command::VerifyStore {
            full_matrix,
            store,
            compress,
            zstd_level,
            work_dir,
            json_out,
        } => {
            if full_matrix {
                let report = run_full_oracle_matrix(&work_dir, compress, zstd_level)?;
                println!(
                    "=== NVTEX1 Bit-Exact Mip-Hash Verification Oracle (codec={}) ===",
                    report.codec
                );
                println!(
                    "  Textures tested:     {} (7 formats x SW_64KB/SW_4KB x 2048x2048, 1024x512, 1920x1080)",
                    report.textures_tested
                );
                println!(
                    "  Mip levels exact:    {} / {} (100.0% = {})",
                    report.mips_bit_exact,
                    report.total_mips_tested,
                    report.mips_bit_exact == report.total_mips_tested
                );
                println!(
                    "  Offset oracle checks: {} elements cross-verified via Layout::offset",
                    report.total_offset_oracle_elements_checked
                );
                println!(
                    "  Totals:              tiled {:.2} MiB -> linear D3D12 {:.2} MiB -> stored {:.2} MiB ({:.1} ms)",
                    report.total_tiled_bytes as f64 / (1024.0 * 1024.0),
                    report.total_linear_bytes as f64 / (1024.0 * 1024.0),
                    report.total_stored_bytes as f64 / (1024.0 * 1024.0),
                    report.elapsed_ms
                );
                let mc = &report.mutant_check;
                println!(
                    "  Positive-control mutant: target={} ({} {} {}), injected mip={} byte_offset={} (0x{:02x}->0x{:02x}) => caught={}, exact_location={}, false_positives={}",
                    mc.target_tex_key,
                    mc.target_format,
                    mc.target_dims,
                    mc.target_swizzle,
                    mc.injected_mip_level,
                    mc.injected_byte_offset_in_mip,
                    mc.original_byte,
                    mc.mutated_byte,
                    mc.caught,
                    mc.exact_location_match,
                    mc.false_positives_on_other_mips
                );
                if let Some(p) = json_out {
                    if let Some(parent) = p.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(&p, serde_json::to_string_pretty(&report)?)?;
                    println!("  Report JSON -> {}", p.display());
                }
                if !report.all_passed {
                    bail!("NVTEX1 oracle verification FAILED");
                }
                return Ok(());
            }

            if let Some(store_path) = store {
                let reader = NvTexStoreReader::open(&store_path)?;
                let mut verified_mips = 0usize;
                for idx in &reader.entries {
                    let (entry, linear) = reader.read_linear_chain(&idx.key_hash)?;
                    for fp in &entry.footprints {
                        let start = fp.subresource_offset as usize;
                        let end = start + fp.subresource_size as usize;
                        let actual = *blake3::hash(&linear[start..end]).as_bytes();
                        if actual != fp.mip_blake3 {
                            bail!(
                                "stored mip hash mismatch in key {} mip {}",
                                entry.key.key_hex16(),
                                fp.mip_level
                            );
                        }
                        verified_mips += 1;
                    }
                }
                println!(
                    "Verified NVTEX1 store {}: {} entries, {} mips, all full-chain and per-mip BLAKE3 hashes OK ({} bytes)",
                    store_path.display(),
                    reader.len(),
                    verified_mips,
                    reader.file_size()
                );
                return Ok(());
            }

            bail!("pass either `--full-matrix` or `--store <path.nvtex>`");
        }

        Command::ShaderAudit {
            rpf,
            hot_corpus,
            runtime_catalog,
            out,
        } => {
            let summary = run_shader_audit(
                &rpf,
                Some(hot_corpus.as_path()),
                Some(runtime_catalog.as_path()),
                Some(out.as_path()),
            )?;
            println!("=== Offline shaders.rpf SGD5/FSSM Audit ===");
            println!(
                "  Archive:             {} ({:.2} MiB)",
                summary.rpf_path,
                summary.rpf_file_bytes as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  SGD5 records:        {} (parsed_ok={}, errors={}, named={})",
                summary.total_sgd5_records,
                summary.parsed_ok,
                summary.parse_errors,
                summary.named_records
            );
            println!(
                "  Unique containers:   {} (duplicates={}, unique fssm_code_keys={}, total FSSM programs={})",
                summary.unique_blake3_containers,
                summary.duplicate_sgd5_records,
                summary.unique_fssm_code_keys,
                summary.total_fssm_programs
            );
            println!(
                "  Bitcode check:       NOBC={} / {}, LLVM bitcode={}",
                summary.nobc_verified_count, summary.parsed_ok, summary.llvm_bitcode_count
            );
            println!(
                "  Sizes:               compressed={:.2} MiB -> DXBC={:.2} MiB -> FSSM={:.2} MiB -> GFX10 code={:.2} MiB",
                summary.total_compressed_bytes as f64 / (1024.0 * 1024.0),
                summary.total_unpacked_container_bytes as f64 / (1024.0 * 1024.0),
                summary.total_raw_fssm_bytes as f64 / (1024.0 * 1024.0),
                summary.total_gfx10_code_bytes as f64 / (1024.0 * 1024.0),
            );
            println!(
                "  Timings ({} threads): scan={:.1} ms, parse+extract={:.1} ms, crossref={:.1} ms, total={:.1} ms ({:.1} MiB/s, {:.0} rec/s)",
                summary.cpu_threads,
                summary.scan_ms,
                summary.parse_and_extract_ms,
                summary.crossref_ms,
                summary.total_wall_ms,
                summary.rpf_throughput_mb_s,
                summary.records_per_sec
            );
            println!("  By stage:");
            for (stage, sb) in &summary.by_stage {
                println!(
                    "    {:<8} records={:<6} unique={:<6} wave64={:<6} wave32={:<5} max_vgpr={:<3} max_sgpr={:<3} lds_cnt={:<5} max_lds={:<6} code={:.2} MiB",
                    stage,
                    sb.records,
                    sb.unique_containers,
                    sb.wave64,
                    sb.wave32,
                    sb.max_vgprs,
                    sb.max_sgprs,
                    sb.with_lds,
                    sb.max_lds_bytes,
                    sb.total_code_bytes as f64 / (1024.0 * 1024.0)
                );
            }
            let xr = &summary.cross_reference;
            println!(
                "  Hot corpus cross-ref:     {}/{} in shaders.rpf (missing={})",
                xr.hot_corpus_in_rpf, xr.hot_corpus_total, xr.hot_corpus_missing_from_rpf
            );
            println!(
                "  Runtime catalog cross-ref:{}/{} in shaders.rpf (missing={})",
                xr.runtime_catalog_in_rpf,
                xr.runtime_catalog_total,
                xr.runtime_catalog_missing_from_rpf
            );
            println!(
                "  Unique RPF coverage:      in_both={}, rpf_only_unseen_at_runtime={}",
                xr.rpf_unique_in_both_hot_and_runtime, xr.rpf_unique_only_in_rpf
            );
            println!("  Index JSON -> {}", out.display());
            Ok(())
        }
    }
}

fn verify_ttpf(game_dir: &std::path::Path, only: Option<&str>) -> Result<()> {
    let found = ttpf_bake::archives(game_dir, only)?;
    anyhow::ensure!(
        !found.is_empty(),
        "no .ttpf archives selected under {}",
        game_dir.display()
    );
    let (mut textures, mut parts, mut blocks, mut errors) = (0, 0, 0, 0);
    let mut encodings = [0; 4];
    for (path, rel) in &found {
        let report = match ttpf_bake::check_archive(path) {
            Ok(report) => report,
            Err(e) => {
                eprintln!("{rel}: {e:#}");
                errors += 1;
                continue;
            }
        };
        for e in &report.errors {
            eprintln!("{rel}: {e}");
        }
        textures += report.textures;
        parts += report.parts;
        blocks += report.blocks;
        errors += report.errors.len();
        for (total, n) in encodings.iter_mut().zip(report.encodings) {
            *total += n;
        }
    }
    println!(
        "archives={} textures={textures} parts={parts} errors={errors} blocks={blocks} raw={} zlib={} bcpack={} zlib_bcpack={}",
        found.len(),
        encodings[0],
        encodings[1],
        encodings[2],
        encodings[3]
    );
    if errors != 0 {
        bail!("verify-ttpf found {errors} errors");
    }
    Ok(())
}
