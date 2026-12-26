mod byte_patches;
mod counters;
mod dll_rehost;
mod entry_shim;
mod bink_rehost;
mod http_rehost;
mod named_rehost;
mod extra;
mod cut10c;
mod patcher;
mod pe;
mod scan;
mod sga_continuation;
mod subrender;
mod stubs;
mod thunks;
mod verify;

#[cfg(test)]
mod tests;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

use crate::patcher::{ClwbMode, DetourEntry, PatchOptions, PatchSummary, TlsMode, patch_pe};
use crate::pe::{
    ImportDescriptor, Pe64, SCARLETT_SHA256, SectionHeader, TlsDirectory, compute_pe_checksum,
    sha256_hex,
};
use crate::scan::{ConsoleInsnSite, scan_text};
use crate::stubs::{collect_hal_exports, write_hal_stubs};
use crate::verify::verify_pe;

#[derive(Parser)]
#[command(
    name = "scarlett-gut",
    version,
    about = "Deterministic, hash-pinned offline static PE64 de-Xboxer for scarlett.exe"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Phase 0 Manifest Freeze: verify SHA-256, parse PE64 structures, scan all console insns & TLS sites
    Inspect {
        /// Input PE64 path (read-only)
        pe: PathBuf,
        /// Write deterministic phase0_manifest.json to this path
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Allow input PE whose SHA-256 differs from pinned scarlett.exe
        #[arg(long)]
        allow_unpinned: bool,
    },
    /// Phase 1 Static larp.exe Builder: append .nvi RX section and apply all 4 static transforms
    Patch {
        /// Input scarlett.exe path (strictly read-only)
        input: PathBuf,
        /// Output patched larp.exe path
        output: PathBuf,
        /// How to handle the 8 clwb publish markers
        #[arg(long, value_enum, default_value_t = ClwbMode::Nop)]
        clwb_mode: ClwbMode,
        /// Static TLS mode (default keep-index0 for native EXE; bake-thunks for DLL-style hosting)
        #[arg(long, value_enum, default_value_t = TlsMode::KeepIndex0)]
        tls_mode: TlsMode,
        /// Optional JSON file of prologue-verified detours [{rva, expected_prologue_hex, hal_export_name}]
        #[arg(long)]
        detours: Option<PathBuf>,
        /// Additional Win64 entry manifests, in binding order. Repeat for more tables.
        #[arg(long, visible_alias = "call-redirects")]
        extra_detours: Vec<PathBuf>,
        /// Opt in to fixed .text writes (schema v1). Requires runtime guard support for live use.
        #[arg(long)]
        byte_patches: Option<PathBuf>,
        /// Preallocate eight recording threads and relocate their arrays (requires runtime support).
        #[arg(long)]
        bake_subrender_arrays: bool,
        /// Rehost the pinned 38 HTTP imports into larp_hal.dll.
        #[arg(long)]
        rehost_http: bool,
        /// Rehost the pinned 23 Bink imports into larp_hal.dll, leaving no companion DLL.
        #[arg(long, requires = "rehost_http")]
        rehost_bink: bool,
        /// Boot through the standalone Larp runtime.
        #[arg(long)]
        entry_shim: bool,
        /// Optional output path for patch_plan.json (used by verify)
        #[arg(long)]
        plan_out: Option<PathBuf>,
        /// Optional directory to write larp_hal_exports.def and .rs
        #[arg(long)]
        emit_hal_stubs: Option<PathBuf>,
        /// Allow input PE whose SHA-256 differs from pinned scarlett.exe
        #[arg(long)]
        allow_unpinned: bool,
    },
    /// Redirect a static PE64 DLL import to an ABI-compatible app-local DLL.
    PatchDll {
        input: PathBuf,
        output: PathBuf,
        /// Source and destination basenames, e.g. xmem.dll=larp_hal.dll
        #[arg(long)]
        rehost: String,
    },
    /// Comprehensive Automated Verification Gate comparing orig.exe vs patched.exe
    Verify {
        /// Require the HTTP HAL route when verifying without a plan.
        #[arg(long)]
        rehost_http: bool,
        /// Require the Bink HAL route and a Windows-only import table when verifying without a plan.
        #[arg(long)]
        rehost_bink: bool,
        /// Original scarlett.exe path (read-only)
        orig: PathBuf,
        /// Patched larp.exe path (read-only)
        patched: PathBuf,
        /// Optional patch_plan.json emitted by `patch --plan-out`
        #[arg(long)]
        plan: Option<PathBuf>,
        /// Verify against these extra manifests in addition to the plan.
        #[arg(long, visible_alias = "call-redirects")]
        extra_detours: Vec<PathBuf>,
        /// Verify original and replacement bytes against this exact manifest.
        #[arg(long)]
        byte_patches: Option<PathBuf>,
        /// Optional output JSON report path
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Generate 1:1 larp_hal_exports.def and .rs stubs from input PE + optional detours JSON
    GenHalStubs {
        /// Input PE64 path (read-only)
        pe: PathBuf,
        /// Output directory for larp_hal_exports.def and larp_hal_exports.rs
        #[arg(short, long)]
        out_dir: PathBuf,
        /// Optional detours JSON to include detour exports
        #[arg(long)]
        detours: Option<PathBuf>,
        /// Include nvi_on_clwb_range publish hook export
        #[arg(long)]
        include_clwb_hook: bool,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct Phase0Manifest {
    schema_version: u32,
    pinned_scarlett_sha256: String,
    input_sha256: String,
    sha256_matches_pinned: bool,
    file_size: usize,
    image_base: u64,
    entry_point_rva: u32,
    size_of_image: u32,
    size_of_headers: u32,
    section_alignment: u32,
    file_alignment: u32,
    header_checksum: u32,
    computed_checksum: u32,
    sections: Vec<SectionHeader>,
    pdata_entry_count: usize,
    reloc_block_count: usize,
    reloc_dir64_count: usize,
    tls_directory: Option<TlsDirectory>,
    total_decoded_insns: u64,
    console_insn_counts: ConsoleInsnCounts,
    console_insns: Vec<ConsoleInsnSite>,
    tls_site_count: usize,
    tls_sites_in_pdata: usize,
    tls_sites_in_gaps: usize,
    tls_index0_count: usize,
    tls_already_indexed_count: usize,
    tls_dual_use_count: usize,
    import_dll_count: usize,
    import_symbol_count: usize,
    xbox_dll_count: usize,
    xbox_symbol_count: usize,
    xbox_imports: Vec<ImportDescriptor>,
}

#[derive(Default, Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConsoleInsnCounts {
    total: usize,
    clzero: usize,
    clwb: usize,
    insertq: usize,
    extrq: usize,
    monitorx: usize,
    mwaitx: usize,
    rdpru: usize,
    rdpid: usize,
}

impl From<&crate::scan::ScanResult> for ConsoleInsnCounts {
    fn from(scan: &crate::scan::ScanResult) -> Self {
        ConsoleInsnCounts {
            total: scan.console_insns.len(),
            clzero: scan.clzero_count,
            clwb: scan.clwb_count,
            insertq: scan.insertq_count,
            extrq: scan.extrq_count,
            monitorx: scan.monitorx_count,
            mwaitx: scan.mwaitx_count,
            rdpru: scan.rdpru_count,
            rdpid: scan.rdpid_count,
        }
    }
}

fn load_detours(path: Option<&PathBuf>) -> Result<Vec<DetourEntry>> {
    let Some(p) = path else {
        return Ok(Vec::new());
    };
    let text = fs::read_to_string(p)
        .with_context(|| format!("failed to read detours JSON {}", p.display()))?;
    let entries: Vec<DetourEntry> = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse detours JSON {}", p.display()))?;
    Ok(entries)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Inspect {
            pe: pe_path,
            out,
            allow_unpinned,
        } => {
            let data = fs::read(&pe_path)
                .with_context(|| format!("failed to read {}", pe_path.display()))?;
            let input_sha256 = sha256_hex(&data);
            let sha256_matches_pinned = input_sha256 == SCARLETT_SHA256;
            if !allow_unpinned && !sha256_matches_pinned {
                bail!(
                    "SHA-256 mismatch: got {input_sha256}, expected {SCARLETT_SHA256} (pass --allow-unpinned to override)"
                );
            }
            let pe = Pe64::parse(&data)?;
            let computed_checksum = compute_pe_checksum(&data, pe.checksum_offset());
            let pdata = pe.parse_pdata(&data)?;
            let (reloc_block_count, reloc_dir64_count) = pe.count_relocs(&data)?;
            let tls_directory = pe.parse_tls(&data)?;
            let imports = pe.parse_imports(&data)?;
            let scan = scan_text(&pe, &data, &pdata)?;

            let import_symbol_count: usize = imports.iter().map(|d| d.symbols.len()).sum();
            let xbox_imports: Vec<ImportDescriptor> =
                imports.iter().filter(|d| d.is_xbox).cloned().collect();
            let xbox_symbol_count: usize = xbox_imports.iter().map(|d| d.symbols.len()).sum();

            let manifest = Phase0Manifest {
                schema_version: 1,
                pinned_scarlett_sha256: SCARLETT_SHA256.to_owned(),
                input_sha256,
                sha256_matches_pinned,
                file_size: data.len(),
                image_base: pe.image_base,
                entry_point_rva: pe.entry_point_rva,
                size_of_image: pe.size_of_image,
                size_of_headers: pe.size_of_headers,
                section_alignment: pe.section_alignment,
                file_alignment: pe.file_alignment,
                header_checksum: pe.checksum,
                computed_checksum,
                sections: pe.sections.clone(),
                pdata_entry_count: pdata.len(),
                reloc_block_count,
                reloc_dir64_count,
                tls_directory,
                total_decoded_insns: scan.total_decoded_insns,
                console_insn_counts: ConsoleInsnCounts::from(&scan),
                console_insns: scan.console_insns,
                tls_site_count: scan.tls_count,
                tls_sites_in_pdata: scan.tls_in_pdata,
                tls_sites_in_gaps: scan.tls_in_gaps,
                tls_index0_count: scan.tls_index0_count,
                tls_already_indexed_count: scan.tls_already_indexed_count,
                tls_dual_use_count: scan.tls_dual_use_count,
                import_dll_count: imports.len(),
                import_symbol_count,
                xbox_dll_count: xbox_imports.len(),
                xbox_symbol_count,
                xbox_imports,
            };

            eprintln!(
                "[inspect] sha256={} pinned={} size={} checksum={:#x} (computed={:#x})",
                manifest.input_sha256,
                manifest.sha256_matches_pinned,
                manifest.file_size,
                manifest.header_checksum,
                manifest.computed_checksum
            );
            eprintln!(
                "[inspect] sections={} .pdata={} .reloc_dir64={} decoded_insns={}",
                manifest.sections.len(),
                manifest.pdata_entry_count,
                manifest.reloc_dir64_count,
                manifest.total_decoded_insns
            );
            eprintln!(
                "[inspect] console_insns={} (clzero={} clwb={} insertq={} monitorx={} mwaitx={} extrq={} rdpru={} rdpid={})",
                manifest.console_insn_counts.total,
                manifest.console_insn_counts.clzero,
                manifest.console_insn_counts.clwb,
                manifest.console_insn_counts.insertq,
                manifest.console_insn_counts.monitorx,
                manifest.console_insn_counts.mwaitx,
                manifest.console_insn_counts.extrq,
                manifest.console_insn_counts.rdpru,
                manifest.console_insn_counts.rdpid
            );
            eprintln!(
                "[inspect] tls_sites={} (pdata={} gaps={}) imports={} DLLs / {} syms (xbox: {} DLLs / {} syms)",
                manifest.tls_site_count,
                manifest.tls_sites_in_pdata,
                manifest.tls_sites_in_gaps,
                manifest.import_dll_count,
                manifest.import_symbol_count,
                manifest.xbox_dll_count,
                manifest.xbox_symbol_count
            );

            let json = serde_json::to_string_pretty(&manifest)?;
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, json)?;
                eprintln!("[inspect] wrote manifest -> {}", out_path.display());
            } else {
                println!("{json}");
            }
        }
        Command::Patch {
            input,
            output,
            clwb_mode,
            tls_mode,
            detours,
            extra_detours,
            byte_patches,
            bake_subrender_arrays,
            rehost_http,
            rehost_bink,
            entry_shim,
            plan_out,
            emit_hal_stubs,
            allow_unpinned,
        } => {
            if input.canonicalize().ok() == output.canonicalize().ok() {
                bail!("refusing to overwrite input PE in place!");
            }
            let in_bytes = fs::read(&input)
                .with_context(|| format!("failed to read {}", input.display()))?;
            let detour_entries = load_detours(detours.as_ref())?;
            let (out_bytes, summary, _scan) = patch_pe(
                &in_bytes,
                &PatchOptions {
                    clwb_mode,
                    tls_mode,
                    detours: detour_entries,
                    extra_detours: extra::load(&extra_detours)?,
                    byte_patches: byte_patches::BytePatches::load(byte_patches.as_deref())?,
                    bake_subrender_arrays,
                    rehost_http,
                    rehost_bink,
                    entry_shim,
                    allow_unpinned,
                },
            )?;
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&output, &out_bytes)?;

            eprintln!(
                "[patch] wrote {} ({} B -> {} B, sha256={}, checksum={:#x})",
                output.display(),
                summary.input_size,
                summary.output_size,
                summary.output_sha256,
                summary.output_checksum
            );
            eprintln!(
                "[patch] .nvi RVA={:#x} VSize={:#x} RawOff={:#x} RawSize={:#x} Chars={:#x}",
                summary.nvi_rva,
                summary.nvi_virtual_size,
                summary.nvi_raw_offset,
                summary.nvi_raw_size,
                summary.nvi_characteristics
            );
            if let (Some(rva), Some(vsz), Some(roff), Some(rsz), Some(ch)) = (
                summary.nvid_rva,
                summary.nvid_virtual_size,
                summary.nvid_raw_offset,
                summary.nvid_raw_size,
                summary.nvid_characteristics,
            ) {
                eprintln!(
                    "[patch] .nvid RVA={:#x} VSize={:#x} RawOff={:#x} RawSize={:#x} Chars={:#x}",
                    rva, vsz, roff, rsz, ch
                );
            }
            eprintln!(
                "[patch] console patched: clzero={} clwb={}({:?}) insertq={} ({} unique thunks) monitorx={} mwaitx={} rdpru={} rdpid={} remaining={}",
                summary.clzero_patched,
                summary.clwb_patched,
                summary.clwb_mode,
                summary.insertq_patched,
                summary.insertq_unique_thunks,
                summary.monitorx_patched,
                summary.mwaitx_patched,
                summary.rdpru_patched,
                summary.rdpid_patched,
                summary.remaining_console_insns.total
            );
            eprintln!(
                "[patch] imports rehosted: {} Xbox DLLs ({} syms) -> larp_hal.dll; detours={} tls_index0_patched={}/{} already_indexed_preserved={} (dual_use={}, consumers_rewritten={} [merge={}, tramp={}]) ({:?})",
                summary.xbox_dlls_rehosted,
                summary.xbox_symbols_rehosted,
                summary.detours_baked,
                summary.tls_index0_patched,
                summary.tls_sites_found,
                summary.tls_already_indexed_preserved,
                summary.tls_dual_use_preserved,
                summary.tls_dual_use_consumers_rewritten,
                summary.tls_dual_use_adjacent_merged,
                summary.tls_dual_use_trampolines,
                summary.tls_mode
            );

            if let Some(sr) = &summary.subrender {
                eprintln!("[patch] .nvsr RVA={:#x} arrays={} capacity={} displacements={}",
                    sr.rva, sr.arrays.len(), sr.capacity, sr.displacements);
            }
            if let Some(hash) = &summary.byte_patches_sha256 {
                eprintln!("[patch] byte patches={} sha256={hash}", summary.byte_patches_baked);
            }
            if let Some(plan_path) = plan_out {
                if let Some(parent) = plan_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&plan_path, serde_json::to_string_pretty(&summary)?)?;
                eprintln!("[patch] wrote patch plan -> {}", plan_path.display());
            }
            if let Some(stub_dir) = emit_hal_stubs {
                let (def_p, rs_p) = write_hal_stubs(&summary.hal_exports, &stub_dir)?;
                eprintln!(
                    "[patch] wrote {} HAL exports -> {}, {}",
                    summary.hal_exports.len(),
                    def_p,
                    rs_p
                );
            }
        }
        Command::PatchDll { input, output, rehost } => {
            use std::io::Write;

            let (from, to) = rehost.split_once('=').context("--rehost requires old.dll=new.dll")?;
            let bytes = fs::read(&input).with_context(|| format!("reading {}", input.display()))?;
            let (patched, count) = dll_rehost::patch_dll(&bytes, from, to)?;
            // Exclusive creation protects the source even when output is an alias or hard link.
            fs::OpenOptions::new().write(true).create_new(true).open(&output)
                .with_context(|| format!("creating {}", output.display()))?
                .write_all(&patched)?;
            eprintln!("[patch-dll] redirected {count} {from} descriptor(s) to {to} in {}", output.display());
        }
        Command::Verify {
            rehost_http,
            rehost_bink,
            orig,
            patched,
            plan,
            extra_detours,
            byte_patches,
            out,
        } => {
            let orig_bytes = fs::read(&orig)
                .with_context(|| format!("failed to read {}", orig.display()))?;
            let patched_bytes = fs::read(&patched)
                .with_context(|| format!("failed to read {}", patched.display()))?;
            let plan_data: Option<PatchSummary> = match plan {
                Some(p) => Some(serde_json::from_str(&fs::read_to_string(&p)?)?),
                None => None,
            };
            let patches = byte_patches::BytePatches::load(byte_patches.as_deref())?;
            if !extra_detours.is_empty() {
                anyhow::ensure!(
                    plan_data
                        .as_ref()
                        .context("extra detours require --plan")?
                        .extra_detours
                        == extra::load(&extra_detours)?,
                    "extra manifest differs from plan"
                );
            }
            if rehost_http {
                anyhow::ensure!(plan_data.as_ref().is_none_or(|p| p.rehost_http), "--rehost-http disagrees with plan");
            }
            if rehost_bink {
                anyhow::ensure!(plan_data.as_ref().is_none_or(|p| p.rehost_bink), "--rehost-bink disagrees with plan");
            }
            let rehost_http = rehost_http || plan_data.as_ref().is_some_and(|p| p.rehost_http);
            let rehost_bink = rehost_bink || plan_data.as_ref().is_some_and(|p| p.rehost_bink);
            let report = verify_pe(&orig_bytes, &patched_bytes, plan_data.as_ref(), &patches, rehost_http, rehost_bink)?;
            let json = serde_json::to_string_pretty(&report)?;
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, &json)?;
            } else {
                println!("{json}");
            }
            if !report.passed {
                bail!("VERIFY FAILED with {} error(s): {:?}", report.errors.len(), report.errors);
            }
        }
        Command::GenHalStubs {
            pe: pe_path,
            out_dir,
            detours,
            include_clwb_hook,
        } => {
            let data = fs::read(&pe_path)?;
            let pe = Pe64::parse(&data)?;
            let imports = pe.parse_imports(&data)?;
            let detour_entries = load_detours(detours.as_ref())?;
            let detour_names: Vec<String> = detour_entries
                .into_iter()
                .map(|d| d.hal_export_name)
                .collect();
            let exports = collect_hal_exports(&imports, &detour_names, include_clwb_hook);
            let (def_p, rs_p) = write_hal_stubs(&exports, &out_dir)?;
            eprintln!(
                "[gen-hal-stubs] wrote {} exports -> {}, {}",
                exports.len(),
                def_p,
                rs_p
            );
        }
    }
    Ok(())
}
