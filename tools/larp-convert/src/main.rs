mod launch;
mod cut1;
mod manifest;
mod pack;
mod pe;

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod fixture;

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    fs,
    io::ErrorKind,
    path::{Component, Path, PathBuf},
    process::{Command, ExitCode},
};

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use manifest::{BINK, CURRENT, Flags, HOSTED_RUNTIME_TOOL, LEGACY, Manifest, Names, ShaderStats, TUNE, sha_file};
use serde::Deserialize;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Convert the user's local title and publish a verified installation.
    Convert(Box<Convert>),
    /// Verify a previously converted installation without running companion tools.
    Verify {
        #[arg(long)]
        out_dir: PathBuf,
        /// Also require the installed byte patch manifest to match this file.
        #[arg(long)]
        byte_patches: Option<PathBuf>,
        #[arg(long, help = "Require the offline HTTP installation and all 38 HAL bindings")]
        rehost_http: bool,
        #[arg(long, requires = "rehost_http", help = "Require a read-only installation with 23 Bink HAL imports")]
        rehost_bink: bool,
    },
}

#[derive(Args)]
struct Convert {
    #[arg(long)]
    game_dir: PathBuf,
    #[arg(long)]
    out_dir: PathBuf,
    #[arg(long)]
    tools_dir: PathBuf,
    #[arg(long)]
    title_exe: Option<PathBuf>,
    #[arg(long)]
    pe_gut: Option<PathBuf>,
    /// Bake an SGA detour manifest. The full 157-slot package requires the matching larp runtime.
    #[arg(long)]
    sga_detours: Option<PathBuf>,
    /// Experimental fixed .text writes. Requires runtime guards before live use.
    #[arg(long)]
    byte_patches: Option<PathBuf>,
    #[arg(long, help = "Experimental relocation of the recording-thread arrays into .nvsr. Requires a runtime that reads the NVISR01 marker.")]
    bake_subrender_arrays: bool,
    /// Emit only a verified Cut 1 PE and its plans. No runtime or installation is staged.
    #[arg(long, conflicts_with_all = ["sga_detours", "runtime_dll", "shader_baker", "asset_baker",
        "pipelines_bin", "tune_table", "nvtex_req", "nvds_req"])]
    pc_cut1: bool,
    /// Bake the full Cut 10c stack including M6. Implies direct boot and array relocation.
    #[arg(long)]
    readonly_text: bool,
    #[arg(long, requires = "readonly_text", help = "Bind the 38 HTTP imports to the offline HAL")]
    rehost_http: bool,
    #[arg(long, requires_all = ["readonly_text", "rehost_http"], help = "Bind all 23 Bink imports to the HAL")]
    rehost_bink: bool,
    /// Build an EXE that Windows can start directly with the full SGA157 HAL.
    #[arg(long)]
    direct_boot: bool,
    /// Static TLS mode (defaults to keep-index0 on --direct-boot, bake-thunks for DLL/hosted mode).
    #[arg(long, value_enum)]
    tls_mode: Option<TlsMode>,
    /// Override the path to the direct runtime DLL.
    #[arg(long, requires = "direct_boot")]
    runtime_dll: Option<PathBuf>,
    #[arg(long)]
    hal_dll: Option<PathBuf>,
    #[arg(long)]
    shader_baker: Option<PathBuf>,
    #[arg(long)]
    asset_baker: Option<PathBuf>,
    #[arg(long)]
    pipelines_bin: Option<PathBuf>,
    #[arg(long)]
    tune_table: Option<PathBuf>,
    #[arg(long)]
    nvtex_req: Option<PathBuf>,
    /// Bake DirectStorage NVTEX2 instead of NVTEX1.
    #[arg(long, requires = "nvtex_req", conflicts_with = "skip_textures")]
    nvtex2: bool,
    /// Bake an NVDS1 pair from a recorded exact-key TSV.
    #[arg(long)]
    nvds_req: Option<PathBuf>,
    #[arg(long, default_value = "rtx5090-w2")]
    gpu_profile: String,
    #[arg(long)]
    skip_shaders: bool,
    #[arg(long)]
    skip_textures: bool,
    #[arg(long)]
    dry_run: bool,
}

struct Input {
    path: PathBuf,
    sha: String,
}

impl Input {
    fn open(path: &Path, label: &str) -> Result<Self> {
        let path = resolve_file(path, label)?;
        let sha = sha_file(&path)?;
        Ok(Self { path, sha })
    }

    fn confirm(&self) -> Result<()> {
        ensure!(
            sha_file(&self.path)? == self.sha,
            "input changed during conversion: {}",
            self.path.display()
        );
        Ok(())
    }

    fn copy_to(&self, path: &Path) -> Result<()> {
        fs::copy(&self.path, path)
            .with_context(|| format!("staging {} to {}", self.path.display(), path.display()))?;
        ensure!(
            sha_file(path)? == self.sha,
            "staged copy SHA-256 mismatch: {}",
            path.display()
        );
        Ok(())
    }
}

fn resolve_file(path: &Path, label: &str) -> Result<PathBuf> {
    let path = fs::canonicalize(path)
        .with_context(|| format!("resolving {label} at {}", path.display()))?;
    ensure!(
        path.is_file(),
        "{label} is not a regular file: {}",
        path.display()
    );
    Ok(path)
}

fn maybe_exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("checking {}", path.display())),
    }
}

fn companion(tools: &Path, name: &str, override_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = override_path {
        return resolve_file(path, name);
    }
    let path = tools.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    resolve_file(&path, name)
}

fn direct_runtime(tools: &Path) -> Result<PathBuf> {
    let [current, legacy] = [&CURRENT, &LEGACY].map(|names| tools.join(names.direct_runtime));
    Ok(if !maybe_exists(&current)? && maybe_exists(&legacy)? { legacy } else { current })
}

fn check_empty(path: &Path) -> Result<bool> {
    if !maybe_exists(path)? {
        return Ok(false);
    }
    let meta = fs::symlink_metadata(path)?;
    ensure!(
        meta.is_dir() && manifest::is_plain(&meta) && fs::read_dir(path)?.next().is_none(),
        "output directory must be absent or empty: {}",
        path.display()
    );
    Ok(true)
}

fn output_location(path: &Path, game: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let leaf = absolute
        .file_name()
        .context("out-dir requires a directory name")?;
    check_empty(&absolute)?;
    let mut parent = absolute.parent().context("out-dir requires a parent")?;
    let mut suffix = Vec::new();
    while !maybe_exists(parent)? {
        let name = parent.components().next_back();
        let Some(Component::Normal(name)) = name else {
            bail!(
                "out-dir contains an unresolved path component at {}",
                parent.display()
            );
        };
        suffix.push(name);
        parent = parent.parent().context("no existing output ancestor")?;
    }
    let parent = fs::canonicalize(parent).context("resolving output ancestor")?;
    ensure!(
        parent.is_dir(),
        "output ancestor is not a directory: {}",
        parent.display()
    );
    for ancestor in parent.ancestors() {
        ensure!(
            !maybe_exists(&ancestor.join(".git"))?,
            "out-dir must be outside Git worktrees ({})",
            ancestor.display()
        );
    }
    let mut out = parent;
    out.extend(suffix.into_iter().rev());
    out.push(leaf);
    ensure!(
        !out.starts_with(game),
        "out-dir must be outside the game directory"
    );
    Ok(out)
}

fn command(tool: &Path) -> Command {
    let mut cmd = Command::new(tool);
    cmd.stdin(std::process::Stdio::null());
    cmd
}

fn run(cmd: &mut Command) -> Result<Vec<u8>> {
    let output = cmd.output().with_context(|| format!("starting {cmd:?}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "{cmd:?} failed ({}).\nstderr:\n{}\nstdout:\n{}",
            output.status,
            stderr.trim(),
            stdout.trim()
        );
    }
    Ok(output.stdout)
}

fn version(tool: &Path) -> Result<String> {
    let stdout = run(command(tool).arg("--version"))?;
    let name = String::from_utf8(stdout).context("invalid UTF-8 in tool version")?;
    let name = name.trim();
    ensure!(
        !name.is_empty() && name.lines().count() == 1,
        "invalid version from {}",
        tool.display()
    );
    Ok(name.to_owned())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum TlsMode {
    KeepIndex0,
    BakeThunks,
}

impl TlsMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::KeepIndex0 => "keep-index0",
            Self::BakeThunks => "bake-thunks",
        }
    }
}

#[derive(Deserialize)]
struct PePlan {
    pc_cut1_sha256: Option<String>,
    #[serde(default)]
    base_detours: Vec<serde_json::Value>,
    input_sha256: String,
    output_sha256: String,
    tls_mode: String,
    tls_index0_patched: usize,
    #[serde(default)]
    tls_sites_patched: usize,
    #[serde(default)]
    tls_dual_use_trampolines: usize,
    #[serde(default)]
    detours_baked: usize,
    #[serde(default)]
    extra_detours: Vec<serde_json::Value>,
    #[serde(default)]
    byte_patches_baked: usize,
    byte_patches_sha256: Option<String>,
    subrender: Option<SubrenderBake>,
    sga_continuation_rva: Option<u32>,
    original_entry_rva: Option<u32>,
    entry_shim_rva: Option<u32>,
    #[serde(default)]
    entry_shim_tls_index0_guarded: bool,
}

#[derive(Deserialize)]
struct PeVerification {
    pc_cut1_sha256: Option<String>,
    patched_sha256: Option<String>,
    extra_hal_iat_slots: Option<usize>,
    extra_continuations_verified: Option<usize>,
    tls_sites_preserved_verified: Option<usize>,
    remaining_xbox_dll_imports: Option<usize>,
    pure_windows_import_table: Option<bool>,
    passed: bool,
    #[serde(default)]
    byte_patches_verified: usize,
    #[serde(default)]
    extra_detours_verified: usize,
    byte_patches_sha256: Option<String>,
    subrender: Option<SubrenderBake>,
    #[serde(default)]
    tls_index0_patched: usize,
    #[serde(default)]
    entry_shim_tls_index0_guarded: bool,
}

#[derive(Deserialize, PartialEq)]
struct SubrenderBake {
    rva: u32,
    capacity: u32,
    arrays: Vec<serde_json::Value>,
    displacements: usize,
}

impl SubrenderBake {
    fn check(&self, title: &Path, name: &str) -> Result<usize> {
        ensure!(self.capacity == 8 && !self.arrays.is_empty() && self.displacements >= self.arrays.len(),
            "scarlett-gut reported an incomplete subrender bake");
        ensure!(pe::baked_subrender_arrays(title)? == Some((self.rva, self.arrays.len())),
            "the .nvsr section of {name} differs from the scarlett-gut plan");
        Ok(self.arrays.len())
    }
}

struct Detours {
    file: Input,
    exports: BTreeSet<String>,
}

impl Detours {
    fn read(path: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Entry {
            hal_export_name: String,
        }
        let file = Input::open(path, "SGA detour manifest")?;
        let entries: Vec<Entry> = serde_json::from_slice(&fs::read(&file.path)?)
            .context("parsing the SGA detour manifest")?;
        ensure!(!entries.is_empty(), "SGA detour manifest is empty");
        let mut exports = BTreeSet::new();
        for entry in entries {
            let name = entry.hal_export_name;
            ensure!(
                name.starts_with("nvi_sga_")
                    && name
                        .bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_'),
                "invalid SGA HAL export {name:?}"
            );
            ensure!(
                !exports.contains(&name),
                "duplicate SGA HAL export {name:?}"
            );
            exports.insert(name);
        }
        Ok(Self { file, exports })
    }
}

// Cut 10c HAL slots are positional. Both commands must see these in the
// same order. The fixed file includes Cut 8 and all seven M6 call patches.
const EXTRAS: [(&str, &str); 5] = [
    ("--extra-detours", "cut10_runtime_entry_detours.json"),
    ("--extra-detours", "m6_1_ring_rmw_detours.json"),
    ("--extra-detours", "m6_1b_escaped_rmw_detours.json"),
    ("--extra-detours", "m6_2_readbacks_detours.json"),
    ("--call-redirects", "cut10c_calls.json"),
];
const FIXED: &str = "cut10c_fixed.json";
const FIXED_SHA: &str = "261a174dfbfb73f5274e1eb839b265dc340bb19bd791b624e75e31242cf95dfc";



struct Pin {
    bake_thunks: &'static str,
    keep_index0: &'static str,
    hal: &'static str,
}

struct Pins {
    readonly: Pin,
    http: Pin,
    bink: Pin,
}

const HAL_SHA: &str = "66b97a85d0c9a94ba7425bc1725d70452f388ab5f7b114b9e2599e7c243782bb";
static CURRENT_PINS: Pins = Pins {
    readonly: Pin {
        bake_thunks: "5c83781aaea81cde93fb261321f08404ae5c058c8c1a3c062dac470977c904bd",
        keep_index0: "37f2223710b5d4ccd427dd7a0ec4f4a8719d4e690cd156c80c84e593aa99db4f",
        hal: HAL_SHA,
    },
    http: Pin {
        bake_thunks: "82b8f40c8f64cbe1cf911bba9d525f4a73ab261c53b5a7a5c8573f7ba6f75560",
        keep_index0: "e28213cdd82f87a208cf8cdc47a9a8fbaf554f4ebdc7bc6e4d9e4194e8bc92ed",
        hal: HAL_SHA,
    },
    bink: Pin {
        bake_thunks: "5c32838515759c80ad1c0df765c097d4bbea008ef4e2ebb15a1250677048edb7",
        keep_index0: "4c84b798d380060bcdb57ef6c9a380d487873bcad927cfad85de206943548079",
        hal: HAL_SHA,
    },
};
static LEGACY_PINS: Pins = Pins {
    readonly: Pin {
        bake_thunks: "5cfc0493f0754e6fea31dff4f5456b8f1e8d2a6dd06747d2631552353bb8893a",
        keep_index0: "f2676fca6cc7567277c7378d81300104b65421fb0cf76aeef0a64678779cf6a9",
        hal: "74e37ca2cebc1fded3f6ec596cf2ae0ad17352cc9a7e99bede75d97cd950c963",
    },
    http: Pin {
        bake_thunks: "97a4643c8d187bb897a3cfccb848cfbfeb1b4c4dcc2b0fd2683aa458bfdcfe50",
        keep_index0: "4d0b8f158bf3b93f5bb30f96933c2f856acc47eac01d7dd040d16b7a576860e0",
        hal: "aaca9dd10e93fe78f2441d548c7e998e14914c5fe533d8435d0b039c6697d518",
    },
    bink: Pin {
        bake_thunks: "40f86b99d462738557a755ded0a8dce05d047501915fff49fc1c0f282a237279",
        keep_index0: "d35c47788fabce3381d6ab336be23b4b42aa92fc88c2c25036534a29ddb1d3c6",
        hal: "da7e2790391936aa048774437536b2fed6121b46a463632251c6eb1d03cded30",
    },
};

fn readonly_hashes(names: &Names, rehost_http: bool, rehost_bink: bool, keep_index0: bool) -> (&'static str, &'static str) {
    let pins = if *names == LEGACY { &LEGACY_PINS } else { &CURRENT_PINS };
    let pin = match (rehost_http, rehost_bink) {
        (_, true) => &pins.bink,
        (true, false) => &pins.http,
        (false, false) => &pins.readonly,
    };
    (if keep_index0 { pin.keep_index0 } else { pin.bake_thunks }, pin.hal)
}

impl Convert {
    fn names(&self) -> &'static Names {
        if self.pc_cut1 { &LEGACY } else { &CURRENT }
    }

    fn extra_args(&self, cmd: &mut Command) {
        if self.readonly_text {
            if self.rehost_http {
                cmd.arg("--rehost-http");
            }
            if self.rehost_bink {
                cmd.arg("--rehost-bink");
            }
            if self.pc_cut1 {
                cmd.arg("--pc-cut1").arg(self.tools_dir.join(cut1::PLAN));
                return;
            }
            for (flag, name) in EXTRAS {
                cmd.arg(flag).arg(self.tools_dir.join(name));
            }
        }
    }

    fn apply_readonly(&mut self) -> Result<()> {
        if self.pc_cut1 {
            ensure!(self.tls_mode != Some(TlsMode::BakeThunks), "--pc-cut1 requires keep-index0");
            self.readonly_text = true;
            self.rehost_http = true;
            self.rehost_bink = true;
        }
        if self.readonly_text {
            if let Some(file) = &self.byte_patches {
                let hash = sha_file(file)?;
                ensure!(hash == FIXED_SHA || hash == "6db1fa8494af688bd45572cccc547e60725bd831e4860af7fd12072a99c82c8d",
                    "--readonly-text requires the pinned Cut 8 or Cut 10c byte patches");
            }
            self.byte_patches = Some(self.tools_dir.join(FIXED));
            self.direct_boot = true;
            self.bake_subrender_arrays = true;
        }
        Ok(())
    }

    fn resolved_tls_mode(&self) -> Result<TlsMode> {
        let mode = self.tls_mode.unwrap_or(if self.direct_boot {
            TlsMode::KeepIndex0
        } else {
            TlsMode::BakeThunks
        });
        ensure!(
            mode == TlsMode::BakeThunks || self.direct_boot,
            "--tls-mode keep-index0 requires --direct-boot"
        );
        Ok(mode)
    }
}

fn patch_title(
    gut: &Path,
    title: &Input,
    root: &Path,
    scratch: &Path,
    detours: Option<&Detours>,
    patches: Option<&(Input, usize)>,
    args: &Convert,
) -> Result<(pe::Audit, Option<usize>)> {
    let direct_boot = args.direct_boot;
    let tls_mode = args.resolved_tls_mode()?;
    let names = args.names();
    let target = root.join(names.title);
    let plan = scratch.join("patch-plan.json");
    let mut patch = command(gut);
    patch
        .arg("patch")
        .arg(&title.path)
        .arg(&target)
        .args(["--tls-mode", tls_mode.as_str(), "--plan-out"])
        .arg(&plan);
    if let Some(detours) = detours {
        patch.arg("--detours").arg(&detours.file.path);
    }
    let staged = root.join(manifest::BYTE_PATCHES);
    if let Some((input, _)) = patches {
        input.copy_to(&staged)?;
        patch.arg("--byte-patches").arg(&staged);
    }
    if direct_boot {
        patch.arg("--entry-shim");
    }
    if args.bake_subrender_arrays {
        patch.arg("--bake-subrender-arrays");
    }
    args.extra_args(&mut patch);
    run(&mut patch)?;
    let data: PePlan =
        serde_json::from_slice(&fs::read(&plan).context("reading scarlett-gut patch plan")?)
            .context("parsing scarlett-gut patch plan")?;
    match tls_mode {
        TlsMode::BakeThunks => ensure!(
            data.tls_mode == "bake-thunks" && data.tls_index0_patched > 0,
            "scarlett-gut did not report baked TLS thunks"
        ),
        TlsMode::KeepIndex0 => ensure!(
            data.tls_mode == "keep-index0"
                && data.tls_index0_patched == 0
                && data.tls_sites_patched == 0
                && data.tls_dual_use_trampolines == 0
                && data.entry_shim_tls_index0_guarded,
            "scarlett-gut did not report guarded keep-index0 direct-boot TLS"
        ),
    }
    ensure!(
        data.input_sha256 == title.sha && data.output_sha256 == sha_file(&target)?,
        "scarlett-gut patch plan SHA-256s do not match the input and output"
    );
    let extras = if args.pc_cut1 { 392 } else if args.readonly_text { 387 } else { 0 };
    ensure!(data.extra_detours.len() == extras, "unexpected HAL v2 slot count");
    if args.pc_cut1 {
        cut1::check_plan(&data)?;
    } else if args.readonly_text {
        ensure!(
            data.output_sha256 == readonly_hashes(names, args.rehost_http, args.rehost_bink, tls_mode == TlsMode::KeepIndex0).0,
            "unexpected Cut 10c image"
        );
    }
    if let Some(detours) = detours {
        ensure!(
            data.detours_baked == detours.exports.len() + extras,
            "scarlett-gut baked {} detours, expected {}",
            data.detours_baked,
            detours.exports.len() + extras
        );
        if detours.exports.len() == 157 {
            ensure!(
                data.sga_continuation_rva.is_some_and(|rva| rva != 0),
                "the full SGA manifest requires a verified graphics-state continuation"
            );
        }
    }
    let expected_count = patches.map_or(0, |(_, count)| *count);
    let expected_hash = patches.map(|(input, _)| &input.sha);
    ensure!(data.byte_patches_baked == expected_count && data.byte_patches_sha256.as_ref() == expected_hash,
        "scarlett-gut plan byte patch count or hash mismatch");
    ensure!(data.subrender.is_some() == args.bake_subrender_arrays,
        "scarlett-gut plan subrender bake does not match --bake-subrender-arrays");
    let subrender_arrays = data.subrender.as_ref().map(|bake| bake.check(&target, names.title)).transpose()?;
    ensure!(subrender_arrays.is_some() || pe::baked_subrender_arrays(&target)?.is_none(),
        "{} has an unrequested .nvsr section", names.title);
    let audit = pe::audit_exe(&target, names.hal)?;
    if direct_boot {
        ensure!(data.original_entry_rva == Some(0x56a1ec8)
            && data.entry_shim_rva.is_some_and(|rva| rva.is_multiple_of(16) && rva != 0),
            "invalid direct entry shim");
        pe::check_direct_title(&target, names.hal, args.readonly_text, args.rehost_http, args.rehost_bink, tls_mode == TlsMode::KeepIndex0, args.pc_cut1)?;
    }
    let mut verify = command(gut);
    verify.arg("verify")
        .arg(&title.path)
        .arg(&target)
        .arg("--plan")
        .arg(&plan);
    if patches.is_some() {
        verify.arg("--byte-patches").arg(&staged);
    }
    args.extra_args(&mut verify);
    let raw = run(&mut verify)?;
    let report: PeVerification =
        serde_json::from_slice(&raw).context("parsing scarlett-gut verify report")?;
    ensure!(report.extra_detours_verified == extras, "HAL v2 verification count mismatch");
    ensure!(!args.rehost_bink || report.pure_windows_import_table == Some(true),
        "scarlett-gut did not verify a pure Windows import table");
    ensure!(report.passed, "scarlett-gut verify did not report PASS");
    if tls_mode == TlsMode::KeepIndex0 {
        ensure!(
            report.tls_index0_patched == 0 && report.entry_shim_tls_index0_guarded,
            "scarlett-gut verify did not confirm guarded keep-index0 TLS"
        );
    }
    ensure!(report.byte_patches_verified == expected_count && report.byte_patches_sha256.as_ref() == expected_hash,
        "scarlett-gut verify byte patch count or hash mismatch");
    ensure!(report.subrender == data.subrender, "scarlett-gut verify subrender map differs from the plan");
    if args.pc_cut1 {
        cut1::check_report(&report)?;
        fs::write(root.join("verify.json"), raw)?;
    }
    Ok((audit, subrender_arrays))
}

#[derive(Deserialize)]
struct BakeReport {
    profile_name: String,
    build_digest: String,
    host_profile_digest: String,
    alias_build: String,
    alias_records_written: usize,
    skipped_learned: usize,
    quad_mask_helpers_written: usize,
    rect_list_helpers_written: usize,
    variants_attempted: usize,
    variants_baked: usize,
    variants_failed: usize,
    variants_panicked: usize,
    pack_entries: usize,
    dropped_puts: u64,
}

#[derive(Deserialize)]
struct ShaderVerification {
    profile_name: String,
    build_digest: String,
    host_profile_digest: String,
    pack_entries: usize,
    pack_corrupt_reads: u64,
    checked_variants: usize,
    hits: usize,
    misses: usize,
    refused_conversions: usize,
    corrupt_records: usize,
    bad_sampler_numbering: usize,
    compiler_free: bool,
    alias_build: String,
    aliases: AliasTally,
    helpers: HelperTally,
    passed: bool,
}

#[derive(Deserialize)]
struct AliasTally {
    checked: usize,
    hits: usize,
    skipped_learned: usize,
}

#[derive(Deserialize)]
struct HelperTally {
    expected: usize,
    hits: usize,
    quad_mask_hits: usize,
    rect_list_hits: usize,
    misses: usize,
    differ: usize,
    quad_mask_refused: usize,
    rect_list_refused: usize,
    inputs_missing: usize,
}

impl ShaderVerification {
    fn validate_compiler_free(&self, bake: &BakeReport) -> Result<()> {
        ensure!(
            self.compiler_free,
            "shader verification did not run in compiler-free mode"
        );
        ensure!(
            !self.alias_build.trim().is_empty() && self.alias_build == bake.alias_build,
            "shader alias_build is empty or differs between bake and verify"
        );

        let aliases = &self.aliases;
        ensure!(
            aliases.checked == self.checked_variants
                && aliases.hits == bake.alias_records_written
                && aliases.skipped_learned == bake.skipped_learned
                && aliases.hits.checked_add(aliases.skipped_learned) == Some(aliases.checked),
            "compiler-free shader aliases are incomplete or differ from the bake summary"
        );

        let helpers = &self.helpers;
        ensure!(
            helpers.hits == helpers.expected
                && helpers.quad_mask_hits == bake.quad_mask_helpers_written
                && helpers.rect_list_hits == bake.rect_list_helpers_written
                && helpers.quad_mask_hits.checked_add(helpers.rect_list_hits) == Some(helpers.hits)
                && helpers.misses == 0
                && helpers.differ == 0
                && helpers.quad_mask_refused == 0
                && helpers.rect_list_refused == 0
                && helpers.inputs_missing == 0,
            "compiler-free shader helpers are incomplete or differ from the bake summary"
        );
        Ok(())
    }
}

struct ShaderJob {
    tool: PathBuf,
    rpf: Input,
    profile: String,
    profile_file: Option<Input>,
    catalog: Option<Input>,
    tune: Option<Input>,
    switches: BTreeMap<String, String>,
}

impl ShaderJob {
    fn new(args: &Convert, tools: &Path, game: &Path) -> Result<Self> {
        let tool = companion(
            tools,
            "larp-shader-baker",
            args.shader_baker.as_deref(),
        )?;
        let rpf = Input::open(&game.join("shaders.rpf"), "shaders.rpf")?;
        let profile_file = match args.gpu_profile.as_str() {
            "rtx5090-w2" | "rtx5090" | "amd-rdna3" | "rdna3" => None,
            path => Some(Input::open(Path::new(path), "GPU profile JSON")?),
        };
        #[derive(Deserialize)]
        struct Switches {
            #[serde(default)]
            switches: BTreeMap<String, String>,
        }
        let switches = if let Some(file) = &profile_file {
            let switches: Switches = serde_json::from_slice(&fs::read(&file.path)?)
                .context("reading GPU profile switches")?;
            for (key, value) in &switches.switches {
                ensure!(
                    key.starts_with("LARP_")
                        && key
                            .bytes()
                            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
                        && !value.contains('\0'),
                    "invalid GPU profile environment switch {key:?}"
                );
            }
            switches.switches
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            tool,
            rpf,
            profile: args.gpu_profile.clone(),
            profile_file,
            catalog: args
                .pipelines_bin
                .as_deref()
                .map(|p| Input::open(p, "pipeline catalog"))
                .transpose()?,
            tune: args
                .tune_table
                .as_deref()
                .map(|p| Input::open(p, "shader tune table"))
                .transpose()?,
            switches,
        })
    }

    fn inputs(&self) -> impl Iterator<Item = (&'static str, &Input)> {
        std::iter::once(("shaders.rpf", &self.rpf))
            .chain(self.profile_file.iter().map(|input| ("gpu_profile", input)))
            .chain(self.catalog.iter().map(|input| ("pipelines_bin", input)))
            .chain(self.tune.iter().map(|input| ("tune_table", input)))
    }

    fn common(&self, cmd: &mut Command, title: &Input, tune: Option<&Path>) {
        let profile = self
            .profile_file
            .as_ref()
            .map_or(OsStr::new(&self.profile), |f| f.path.as_os_str());
        cmd.arg("--profile")
            .arg(profile)
            .arg("--exe")
            .arg(&title.path);
        if let Some(tune) = tune {
            cmd.arg("--tune-table").arg(tune);
        }
    }

    fn bake(&self, title: &Input, root: &Path, scratch: &Path) -> Result<ShaderStats> {
        let baked = scratch.join("shaders");
        fs::create_dir(&baked)?;
        let tune = self
            .tune
            .as_ref()
            .map(|input| {
                let staged = root.join(TUNE);
                input.copy_to(&staged)?;
                Ok::<_, anyhow::Error>(staged)
            })
            .transpose()?;
        let bake_summary = scratch.join("bake_summary.json");
        let mut bake = command(&self.tool);
        bake.arg("bake")
            .arg("--rpf")
            .arg(&self.rpf.path)
            .arg("--out")
            .arg(&baked);
        self.common(&mut bake, title, tune.as_deref());
        if let Some(catalog) = &self.catalog {
            bake.arg("--catalog").arg(&catalog.path);
        }

        bake.arg("--summary-out").arg(&bake_summary);
        run(&mut bake)?;
        let summary: BakeReport =
            serde_json::from_slice(&fs::read(&bake_summary).context("reading bake_summary.json")?)
                .context("parsing bake_summary.json")?;
        ensure!(
            summary.variants_attempted > 0
                && summary.variants_baked == summary.variants_attempted
                && summary.variants_failed == 0
                && summary.variants_panicked == 0
                && summary.dropped_puts == 0
                && summary.pack_entries > 0,
            "shader bake incomplete: {} of {} baked, {} failed, {} panicked, {} dropped puts",
            summary.variants_baked,
            summary.variants_attempted,
            summary.variants_failed,
            summary.variants_panicked,
            summary.dropped_puts
        );

        let mut verify = command(&self.tool);
        verify
            .arg("verify")
            .arg("--pack")
            .arg(&baked)
            .arg("--sample-rpf")
            .arg(&self.rpf.path);
        self.common(&mut verify, title, tune.as_deref());
        if let Some(catalog) = &self.catalog {
            verify.arg("--pipelines-bin").arg(&catalog.path);
        }
        verify.arg("--compiler-free");
        let report: ShaderVerification = serde_json::from_slice(&run(&mut verify)?)
            .context("parsing shader verify summary JSON from stdout")?;
        ensure!(
            report.passed
                && report.pack_corrupt_reads == 0
                && report.corrupt_records == 0
                && report.bad_sampler_numbering == 0
                && report.pack_entries == summary.pack_entries
                && report.profile_name == summary.profile_name
                && report.build_digest == summary.build_digest
                && report.host_profile_digest == summary.host_profile_digest,
            "shader baker verify result failed or does not agree with the bake profile, pack, or digests"
        );
        report.validate_compiler_free(&summary)?;
        let stats = ShaderStats {
            profile_name: report.profile_name,
            alias_build: report.alias_build,
            alias_records_written: summary.alias_records_written,
            skipped_learned: summary.skipped_learned,
            quad_mask_helpers_written: summary.quad_mask_helpers_written,
            rect_list_helpers_written: summary.rect_list_helpers_written,
            build_digest: report.build_digest,
            host_profile_digest: report.host_profile_digest,
            pack_entries: report.pack_entries,
            variants_baked: summary.variants_baked,
            checked_variants: report.checked_variants,
            hits: report.hits,
            misses: report.misses,
            refused_conversions: report.refused_conversions,
        };
        stats.validate()?;
        let data = root.join(pack::SHADER_DATA);
        fs::create_dir_all(data.parent().expect("static shader data parent"))?;
        for name in [pack::SHADER_DATA, pack::SHADER_INDEX] {
            let file = Path::new(name).file_name().expect("static pack file name");
            fs::rename(
                manifest::output_file(&baked, file.to_str().expect("ASCII pack file name"))?,
                root.join(name),
            )
            .with_context(|| format!("staging {name}"))?;
        }
        Ok(stats)
    }
}

fn convert(args: &mut Convert) -> Result<()> {
    args.apply_readonly()?;
    let tls_mode = args.resolved_tls_mode()?;
    let game = fs::canonicalize(&args.game_dir).context("resolving --game-dir")?;
    let tools = fs::canonicalize(&args.tools_dir).context("resolving --tools-dir")?;
    ensure!(
        game.is_dir() && tools.is_dir(),
        "--game-dir and --tools-dir must be directories"
    );
    let out = output_location(&args.out_dir, &game)?;
    let title = Input::open(
        args.title_exe
            .as_deref()
            .unwrap_or(&game.join("scarlett.exe")),
        "title executable",
    )?;
    let gut = companion(&tools, "scarlett-gut", args.pe_gut.as_deref())?;
    let patches = args.byte_patches.as_deref().map(|path| -> Result<_> {
        let input = Input::open(path, "byte patch manifest")?;
        let count = pe::BytePatches::read(&input.path)?.count();
        println!("Experimental offline bake of {count} fixed writes. Runtime guards needed for live use.");
        Ok((input, count))
    }).transpose()?;
    if args.bake_subrender_arrays {
        println!("Experimental offline relocation of the recording-thread arrays. Needs a runtime that reads .nvsr.");
    }
    if args.pc_cut1 {
        return cut1::emit(args, &title, &gut, &out, patches.as_ref().context("missing fixed writes")?);
    }
    let default_detours = tools.join("sga_157_detours.json");
    let detours = args.sga_detours.as_deref().or(args.direct_boot.then_some(default_detours.as_path()))
        .map(Detours::read).transpose()?;
    let hal = Input::open(args.hal_dll.as_deref().unwrap_or(&tools.join(CURRENT.hal)), CURRENT.hal)?;
    pe::check_header(&hal.path, true)?;
    let mut extra_inputs = Vec::new();
    if args.readonly_text {
        ensure!(hal.sha == readonly_hashes(&CURRENT, args.rehost_http, args.rehost_bink, tls_mode == TlsMode::KeepIndex0).1, "--readonly-text requires the matching Cut 10c HAL");
        ensure!(patches.as_ref().is_some_and(|(file, n)| file.sha == FIXED_SHA && *n == 23),
            "invalid unified fixed patches");
        for (_, name) in EXTRAS {
            extra_inputs.push((name, Input::open(&tools.join(name), name)?));
        }
    }
    let runtime_name = if args.direct_boot { CURRENT.direct_runtime } else { CURRENT.hosted_runtime };
    let runtime_path = if args.direct_boot { direct_runtime(&tools)? } else { tools.join(HOSTED_RUNTIME_TOOL) };
    let runtime = if args.direct_boot {
        ensure!(detours.as_ref().is_some_and(|d| d.exports.len() == 157),
            "--direct-boot requires the full 157-slot SGA detour manifest");
        pe::check_sga_registrar(&hal.path)?;
        pe::check_direct_hal(&hal.path)?;
        let input = Input::open(args.runtime_dll.as_deref().unwrap_or(&runtime_path), CURRENT.direct_runtime)?;
        pe::check_direct_runtime(&input.path)?;
        Some(input)
    } else if maybe_exists(&runtime_path)? {
        let input = Input::open(&runtime_path, HOSTED_RUNTIME_TOOL)?;
        pe::check_header(&input.path, false)?;
        Some(input)
    } else {
        None
    };
    let title_dlls = if args.direct_boot {
        manifest::title_dlls(args.rehost_http, args.rehost_bink).iter().map(|&name| {
            let dll = Input::open(&game.join(name), name)?;
            pe::check_header(&dll.path, true)?;
            Ok((name, dll))
        }).collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let shaders = (!args.skip_shaders)
        .then(|| ShaderJob::new(args, &tools, &game))
        .transpose()?;
    let textures = args
        .nvtex_req
        .as_deref()
        .filter(|_| !args.skip_textures)
        .map(|path| -> Result<_> {
            Ok((
                Input::open(path, "NVTEX request log")?,
                companion(&tools, "larp-baker", args.asset_baker.as_deref())?,
            ))
        })
        .transpose()?;
    let memory = args.nvds_req.as_deref().map(|path| -> Result<_> {
        Ok((Input::open(path, "NVDS request log")?,
            companion(&tools, "larp-baker", args.asset_baker.as_deref())?))
    }).transpose()?;
    let inputs: Vec<_> = std::iter::once(("title_exe", &title))
        .chain(extra_inputs.iter().map(|(name, input)| (*name, input)))
        .chain(memory.iter().map(|(req, _)| ("nvds_request", req)))
        .chain(shaders.iter().flat_map(ShaderJob::inputs))
        .chain(textures.iter().map(|(req, _)| ("nvtex_request", req)))
        .chain(patches.iter().map(|(input, _)| ("byte_patches", input)))
        .chain(detours.iter().map(|detours| ("sga_detours", &detours.file)))
        .chain(title_dlls.iter().map(|(name, dll)| (*name, dll)))
        .collect();
    for (name, input) in &inputs {
        println!("{name} SHA-256 {}  {}", input.sha, input.path.display());
    }
    if args.dry_run {
        println!("DRY RUN: output {}", out.display());
        println!(
            "  PE patch + verify: {} (--tls-mode {}{})",
            gut.display(), tls_mode.as_str(), if args.direct_boot { " --entry-shim" } else { "" }
        );
        println!("  HAL: {}", hal.path.display());
        if let Some((req, _)) = &memory {
            println!("  NVDS1 bake from {}", req.path.display());
        }
        if args.nvtex2 { println!("  DirectStorage NVTEX2 enabled"); }
        if args.bake_subrender_arrays { println!("  Relocate the recording-thread arrays into .nvsr"); }
        if args.rehost_bink {
            println!("  Rehost all 23 Bink imports through {}", CURRENT.hal);
        } else if args.direct_boot {
            println!("  Rehost {BINK} imports from xmem.dll to {}", CURRENT.hal);
        }
        if args.rehost_http {
            println!("  Rehost all 38 HTTP imports through {}", CURRENT.hal);
        }
        if let Some(detours) = &detours {
            println!(
                "  Bake {} SGA detours and check HAL export coverage",
                detours.exports.len()
            );
        }
        if let Some(job) = &shaders {
            println!(
                "  Shader bake + full corpus verify: {} (--profile {})",
                job.tool.display(),
                job.profile
            );
        } else {
            println!("  Shader bake skipped");
        }
        if let Some((_, tool)) = &textures {
            println!("  Texture bake: {}", tool.display());
        } else {
            println!("  Texture bake skipped");
        }
        println!(
            "  Runtime: {}",
            runtime.as_ref().map_or("supply at launch".to_owned(), |r| r
                .path
                .display()
                .to_string())
        );
        println!("  Write launchers and manifest after successful conversion");
        return Ok(());
    }

    let mut versions = BTreeMap::from([
        (
            "larp-convert".to_owned(),
            env!("CARGO_PKG_VERSION").to_owned(),
        ),
        ("scarlett-gut".to_owned(), version(&gut)?),
        (CURRENT.hal.to_owned(), format!("sha256:{}", hal.sha)),
    ]);
    if let Some(runtime) = &runtime {
        versions.insert(runtime_name.to_owned(), format!("sha256:{}", runtime.sha));
    }
    if let Some(job) = &shaders {
        versions.insert("larp-shader-baker".to_owned(), version(&job.tool)?);
    }
    if let Some((_, tool)) = textures.as_ref().or(memory.as_ref()) {
        versions.insert("larp-baker".to_owned(), version(tool)?);
    }

    let parent = out.parent().context("missing output parent")?;
    fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    let stage = tempfile::Builder::new()
        .prefix(".larp-convert-")
        .tempdir_in(parent)
        .context("creating private conversion directory")?;
    let root = stage.path().join("install");
    fs::create_dir(&root)?;

    println!("[1/5] Patching and auditing {}", CURRENT.title);
    let (audit, subrender_arrays) = patch_title(&gut, &title, &root, stage.path(), detours.as_ref(), patches.as_ref(), args)?;
    println!(
        "      {} Xbox platform DLLs, {} HAL imports in {} descriptors, {} Bink title DLL descriptors",
        audit.xbox_dll_imports,
        audit.hal_imports,
        audit.hal_descriptors,
        audit.bink_title_dll_imports
    );
    println!("[2/5] Staging and hashing HAL");
    hal.copy_to(&root.join(CURRENT.hal))?;
    if let Some(detours) = &detours {
        let imported = pe::audit_hal_bindings(&root.join(CURRENT.title), &root.join(CURRENT.hal), CURRENT.hal)?;
        ensure!(
            imported == detours.exports,
            "SGA imports differ from the detour manifest (missing {:?}, unexpected {:?})",
            detours.exports.difference(&imported).collect::<Vec<_>>(),
            imported.difference(&detours.exports).collect::<Vec<_>>()
        );
        println!(
            "      All {} HAL imports resolved, including {} SGA detours",
            audit.hal_imports,
            imported.len()
        );
        if imported.len() == 157 {
            pe::check_sga_registrar(&root.join(CURRENT.hal))?;
        }
    }

    println!(
        "[3/5] {}",
        if shaders.is_some() {
            "Baking and verifying the full shader corpus"
        } else {
            "Shader bake skipped"
        }
    );
    let stats = shaders
        .as_ref()
        .map(|job| job.bake(&title, &root, stage.path()))
        .transpose()?;
    if let Some(stats) = &stats {
        println!(
            "      {}/{} shader hits, {} misses, {} refused conversions",
            stats.hits, stats.checked_variants, stats.misses, stats.refused_conversions
        );
        println!(
            "      Compiler-free verification: {} aliases, {} learned skips, {} quad-mask helpers, {} rect-list helpers",
            stats.alias_records_written,
            stats.skipped_learned,
            stats.quad_mask_helpers_written,
            stats.rect_list_helpers_written
        );
    }

    println!(
        "[4/5] {}",
        if textures.is_some() {
            if args.nvtex2 { "Baking NVTEX2 store" } else { "Baking NVTEX1 store" }
        } else {
            "Texture bake skipped"
        }
    );
    if let Some((req, tool)) = &textures {
        let pack = root.join(pack::TEXTURE_PACK);
        fs::create_dir_all(pack.parent().expect("static NVTEX pack parent"))?;
        let mut cmd = command(tool);
        cmd.arg(if args.nvtex2 { "pc-bake" } else { "store-bake" })
            .arg("--request-log").arg(&req.path).arg("--out").arg(&pack);
        if !args.nvtex2 { cmd.args(["--compress", "none"]); }
        run(&mut cmd)?;
        pack::check_version(&pack, args.nvtex2)?;
    }
    if let Some((req, tool)) = &memory {
        let path = root.join(pack::MEMORY_PACK);
        fs::create_dir_all(path.parent().context("NVDS output parent")?)?;
        run(command(tool).args(["pc-bake", "--memory", "--request-log"])
            .arg(&req.path).arg("--out").arg(&path))?;
    }

    println!("[5/5] Writing launchers and verifying the installation");
    if let Some(runtime) = &runtime {
        let staged = root.join(runtime_name);
        fs::create_dir_all(staged.parent().context("runtime output parent")?)?;
        runtime.copy_to(&staged)?;
    }
    if args.direct_boot {
        for (name, dll) in &title_dlls {
            if *name == BINK {
                run(command(&gut)
                    .arg("patch-dll")
                    .arg(&dll.path)
                    .arg(root.join(name))
                    .arg("--rehost")
                    .arg(format!("xmem.dll={}", CURRENT.hal)))
                    .context("rehosting Bink2Scarlett.dll")?;
            } else {
                dll.copy_to(&root.join(name))?;
            }
        }
        let game_path = dunce::simplified(&game).to_str().context("game path must be Unicode")?;
        ensure!(!game_path.contains(['\r', '\n']), "game path must fit on one line");
        fs::write(root.join(CURRENT.game_dir), format!("{game_path}\n"))?;
    }
    launch::write(
        &root,
        &game,
        &title.path,
        shaders.as_ref(),
        launch::Options {
            textures: textures.is_some(),
            nvtex2: args.nvtex2,
            memory: memory.is_some(),
            partial_sga_package: detours.as_ref().is_some_and(|d| d.exports.len() != 157),
            direct_boot: args.direct_boot,
        },
    )?;
    for (_, input) in &inputs {
        input.confirm()?;
    }
    Manifest {
        schema_version: 1,
        tool_versions: versions,
        input_sha256: inputs
            .into_iter()
            .map(|(key, input)| (key.to_owned(), input.sha.clone()))
            .collect(),
        output_sha256: BTreeMap::new(),
        pe_import_audit: audit,
        byte_patches_baked: patches.as_ref().map(|(_, count)| *count),
        subrender_arrays_baked: subrender_arrays,
        sga_detours_baked: detours.as_ref().map(|d| d.exports.len()),
        shaders: stats,
        flags: Flags {
            tls_mode: tls_mode.as_str().to_owned(),
            skip_shaders: args.skip_shaders,
            skip_textures: args.skip_textures,
            textures_baked: textures.is_some(),
            runtime_staged: runtime.is_some(),
            direct_boot: args.direct_boot,
            readonly_text: args.readonly_text,
            rehost_http: args.rehost_http,
            rehost_bink: args.rehost_bink,
            direct_shader_switches: shaders.as_ref().filter(|_| args.direct_boot)
                .map_or_else(BTreeMap::new, |job| job.switches.clone()),
            gpu_profile: shaders.as_ref().map(|job| job.profile.clone()),
        },
    }
    .seal(&root)?;
    manifest::verify(&root, args.rehost_http, args.rehost_bink)?;
    if check_empty(&out)? {
        fs::remove_dir(&out)
            .with_context(|| format!("replacing empty output directory {}", out.display()))?;
    }
    fs::rename(&root, &out)
        .with_context(|| format!("publishing verified installation to {}", out.display()))?;
    println!("PASS: {}", out.display());
    Ok(())
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Action::Convert(mut args) => convert(&mut args),
        Action::Verify { out_dir, byte_patches, rehost_http, rehost_bink } => manifest::verify(&out_dir, rehost_http, rehost_bink).and_then(|manifest| {
            if rehost_bink {
                println!("Verified 0 {BINK} descriptors and 23 Bink imports resolved through {}, pure_windows_import_table=true", Names::installed(&out_dir).hal);
            }
            if rehost_http {
                println!("Verified 0 libHttpClient.GDK.dll descriptors and 38 HTTP imports resolved through {}", Names::installed(&out_dir).hal);
            }
            if let Some(path) = byte_patches {
                ensure!(manifest.input_sha256.get("byte_patches") == Some(&sha_file(&path)?),
                    "installation does not match --byte-patches");
            }
            if manifest.flags.readonly_text { println!("Verified Cut 10c image and 387 HAL v2 callbacks"); }
            if let Some(count) = manifest.byte_patches_baked {
                println!("Verified {count} byte patches and PE checksum");
            }
            if let Some(count) = manifest.subrender_arrays_baked {
                println!("Verified {count} relocated recording-thread arrays in .nvsr");
            }
            println!("PASS: {} files, {} Xbox platform DLL imports, {} HAL imports, {} Bink title DLL descriptors",
                manifest.output_sha256.len(), manifest.pe_import_audit.xbox_dll_imports,
                manifest.pe_import_audit.hal_imports, manifest.pe_import_audit.bink_title_dll_imports);
            if let Some(stats) = manifest.shaders {
                println!("{}/{} shader hits at conversion, {} misses", stats.hits, stats.checked_variants, stats.misses);
            }
            Ok(())
        }),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("ERROR: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod readonly_tests {
    use super::*;

    fn options(flags: &[&str]) -> Box<Convert> {
        let cli = Cli::parse_from(["convert-tool", "convert", "--game-dir", "game", "--tools-dir",
            "tools", "--out-dir", "out"].into_iter().chain(flags.iter().copied()));
        let Action::Convert(options) = cli.command else { unreachable!() };
        options
    }

    #[test]
    fn readonly_forwards_the_whole_ordered_stack_to_both_commands() {
        let mut args = options(&["--readonly-text"]);
        args.apply_readonly().unwrap();
        assert!(args.direct_boot && args.bake_subrender_arrays);
        assert_eq!(args.byte_patches, Some(Path::new("tools").join("cut10c_fixed.json")));
        for action in ["patch", "verify"] {
            let mut command = Command::new("scarlett-gut");
            command.arg(action);
            args.extra_args(&mut command);
            let argv = command.get_args().collect::<Vec<_>>();
            assert_eq!(argv.len(), 11);
            for (pair, name) in argv[1..].as_chunks::<2>().0.iter().zip([
                "cut10_runtime_entry_detours.json", "m6_1_ring_rmw_detours.json",
                "m6_1b_escaped_rmw_detours.json", "m6_2_readbacks_detours.json", "cut10c_calls.json"
            ]) {
                assert_eq!(pair[0], if name == "cut10c_calls.json" { "--call-redirects" } else { "--extra-detours" });
                assert_eq!(Path::new(pair[1]), Path::new("tools").join(name));
            }
        }
    }

    #[test]
    fn http_requires_readonly_and_reaches_both_companion_commands() {
        assert!(Cli::try_parse_from(["tool", "convert", "--game-dir", "g", "--tools-dir",
            "t", "--out-dir", "o", "--rehost-http"]).is_err());
        let mut args = options(&["--readonly-text", "--rehost-http"]);
        args.apply_readonly().unwrap();
        assert!(args.direct_boot && args.bake_subrender_arrays);
        assert_eq!(manifest::title_dlls(true, false), [BINK]);
        assert_eq!(manifest::title_dlls(false, false), [BINK, "libHttpClient.GDK.dll"]);
        for action in ["patch", "verify"] {
            let mut cmd = Command::new("scarlett-gut");
            cmd.arg(action);
            args.extra_args(&mut cmd);
            assert_eq!(cmd.get_args().filter(|a| *a == "--rehost-http").count(), 1);
        }
    }

    #[test]
    fn bink_requires_http_and_readonly_and_forwards_both_flags() {
        let base = ["tool", "convert", "--game-dir", "g", "--tools-dir", "t", "--out-dir", "o", "--rehost-bink"];
        for flag in ["--readonly-text", "--rehost-http"] {
            assert!(Cli::try_parse_from(base.into_iter().chain([flag])).is_err());
        }
        let verify = ["tool", "verify", "--out-dir", "o", "--rehost-bink"];
        assert!(Cli::try_parse_from(verify).is_err());
        assert!(Cli::try_parse_from(verify.into_iter().chain(["--rehost-http"])).is_ok());
        let mut args = options(&["--readonly-text", "--rehost-http", "--rehost-bink"]);
        args.apply_readonly().unwrap();
        assert!(manifest::title_dlls(args.rehost_http, args.rehost_bink).is_empty());
        for action in ["patch", "verify"] {
            let mut cmd = Command::new("scarlett-gut");
            cmd.arg(action);
            args.extra_args(&mut cmd);
            let argv: Vec<_> = cmd.get_args().take(3).collect();
            assert_eq!(argv, [action, "--rehost-http", "--rehost-bink"]);
        }
    }

    #[test]
    fn direct_boot_defaults_to_keep_index0_and_hosted_keeps_bake_thunks() {
        let mut hosted = options(&[]);
        hosted.apply_readonly().unwrap();
        assert_eq!(hosted.resolved_tls_mode().unwrap(), TlsMode::BakeThunks);

        let mut hosted_keep0 = options(&["--tls-mode", "keep-index0"]);
        hosted_keep0.apply_readonly().unwrap();
        assert!(
            hosted_keep0
                .resolved_tls_mode()
                .unwrap_err()
                .to_string()
                .contains("--tls-mode keep-index0 requires --direct-boot")
        );

        let mut direct = options(&["--direct-boot"]);
        direct.apply_readonly().unwrap();
        assert_eq!(direct.resolved_tls_mode().unwrap(), TlsMode::KeepIndex0);

        let mut ro = options(&["--readonly-text"]);
        ro.apply_readonly().unwrap();
        assert_eq!(ro.resolved_tls_mode().unwrap(), TlsMode::KeepIndex0);

        let mut direct_ab = options(&["--direct-boot", "--tls-mode", "bake-thunks"]);
        direct_ab.apply_readonly().unwrap();
        assert_eq!(direct_ab.resolved_tls_mode().unwrap(), TlsMode::BakeThunks);

        let mut ro_ab = options(&["--readonly-text", "--rehost-http", "--rehost-bink", "--tls-mode", "bake-thunks"]);
        ro_ab.apply_readonly().unwrap();
        assert_eq!(ro_ab.resolved_tls_mode().unwrap(), TlsMode::BakeThunks);

        for (http, bink) in [(false, false), (true, false), (true, true)] {
            for names in [&CURRENT, &LEGACY] {
                let (img_bake, hal_bake) = readonly_hashes(names, http, bink, false);
                let (img_keep, hal_keep) = readonly_hashes(names, http, bink, true);
                assert_ne!(img_bake, img_keep);
                assert_eq!(hal_bake, hal_keep);
                assert!([img_bake, img_keep, hal_keep].into_iter().all(manifest::is_sha));
            }
            assert_ne!(readonly_hashes(&CURRENT, http, bink, true), readonly_hashes(&LEGACY, http, bink, true));
        }
    }

    #[test]
    fn a_direct_runtime_is_found_under_either_name_and_the_current_one_wins() {
        let tools = tempfile::tempdir().unwrap();
        let [current, legacy] = [&CURRENT, &LEGACY].map(|names| tools.path().join(names.direct_runtime));
        assert_eq!(direct_runtime(tools.path()).unwrap(), current);
        fs::write(&legacy, "legacy").unwrap();
        assert_eq!(direct_runtime(tools.path()).unwrap(), legacy);
        fs::write(&current, "current").unwrap();
        assert_eq!(direct_runtime(tools.path()).unwrap(), current);
    }

    #[test]
    fn installed_names_follow_the_manifest_and_never_a_hosted_runtime() {
        let root = tempfile::tempdir().unwrap();
        let put = |name: &str| {
            let path = root.path().join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "x").unwrap();
        };
        assert_eq!(Names::installed(root.path()), &CURRENT);
        for name in [CURRENT.hosted_runtime, LEGACY.hosted_runtime, LEGACY.manifest] {
            put(name);
        }
        assert_eq!(Names::installed(root.path()), &LEGACY);
        put(CURRENT.manifest);
        assert_eq!(Names::installed(root.path()), &CURRENT);
    }

    #[test]
    fn cut1_uses_one_closed_plan_for_both_commands() {
        let mut args = options(&["--pc-cut1"]);
        args.apply_readonly().unwrap();
        assert!(args.rehost_http && args.rehost_bink && args.direct_boot && args.bake_subrender_arrays);
        assert_eq!(args.resolved_tls_mode().unwrap(), TlsMode::KeepIndex0);
        for action in ["patch", "verify"] {
            let mut cmd = Command::new("scarlett-gut");
            cmd.arg(action);
            args.extra_args(&mut cmd);
            assert_eq!(cmd.get_args().collect::<Vec<_>>(), [
                OsStr::new(action), OsStr::new("--rehost-http"), OsStr::new("--rehost-bink"),
                OsStr::new("--pc-cut1"), Path::new("tools").join("cut1_plan.json").as_os_str()
            ]);
        }
    }

    #[test]
    fn cut1_rejects_tls_override_and_external_detours() {
        assert!(options(&["--pc-cut1", "--tls-mode", "bake-thunks"]).apply_readonly().is_err());
        assert!(Cli::try_parse_from(["tool", "convert", "--game-dir", "g", "--out-dir", "o",
            "--tools-dir", "t", "--pc-cut1", "--sga-detours", "old.json"]).is_err());
    }

    #[test]
    fn old_modes_do_not_forward_extras_or_rewrite_patches() {
        for flags in [&[][..], &["--byte-patches", "old.json", "--bake-subrender-arrays"][..]] {
            let mut args = options(flags);
            let original = args.byte_patches.clone();
            args.apply_readonly().unwrap();
            let mut command = Command::new("scarlett-gut");
            args.extra_args(&mut command);
            assert_eq!(command.get_args().count(), 0);
            assert_eq!(args.byte_patches, original);
            assert!(!args.direct_boot);
        }
    }
}
