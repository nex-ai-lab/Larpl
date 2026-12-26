//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
#[cfg(feature = "runtime-shader-compiler")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_pipeline::cert::{Armed, Cert, CertError};
#[cfg(feature = "runtime-shader-compiler")]
use larp_pipeline::cert::{CertLookup, CertManifestEntry, FLAG_QUAD_MASK};
use larp_pipeline::{Cache, CacheKey, Converter};
use larp_shader::emit::{HostShader, PromoCbv, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
pub(crate) use larp_shader_abi::pack_alias::Helper;
#[cfg(any(test, feature = "runtime-shader-compiler"))]
use larp_shader_abi::pack_alias::encode_rect_expanded_payload;
use larp_shader_abi::pack_alias::{self, NativeFacts, Variant, decode_rect_expanded_payload, helper_input};
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static CERT_HITS: AtomicU64 = AtomicU64::new(0);

/// Sidecar file beside the shader cache listing pixel shader hashes learned from prior
/// AMD device removals (`larp_shader::emit::set_learned_no_live_quads`), one 16-hex hash per line.
const LEARNED_NO_LIVE_QUADS_FILE: &str = "no-live-quads-learned.txt";

const LEARNED_NO_LIVE_QUADS_MOST: usize = 1024;

fn learned_no_live_quads(dir: &Path) -> Vec<u64> {
    std::fs::read_to_string(dir.join(LEARNED_NO_LIVE_QUADS_FILE))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            (trimmed.len() == 16)
                .then(|| u64::from_str_radix(trimmed, 16).ok())
                .flatten()
        })
        .collect()
}

fn learn_no_live_quads_in(dir: &Path, programs: &[u64]) -> std::io::Result<usize> {
    use std::io::Write;
    let mut learned = learned_no_live_quads(dir);
    learned.sort_unstable();
    learned.dedup();
    let known = learned.len();
    for &program in programs {
        if learned.len() >= LEARNED_NO_LIVE_QUADS_MOST {
            break;
        }
        if let Err(at) = learned.binary_search(&program) {
            learned.insert(at, program);
        }
    }
    let added = learned.len() - known;
    if added == 0 {
        return Ok(0);
    }
    let text: String = learned.iter().map(|program| format!("{program:016x}\n")).collect();
    let unfinished = dir.join(format!("{LEARNED_NO_LIVE_QUADS_FILE}.{}.tmp", std::process::id()));
    let written = std::fs::File::create(&unfinished)
        .and_then(|mut file| file.write_all(text.as_bytes()).and_then(|()| file.sync_all()))
        .and_then(|()| std::fs::rename(&unfinished, dir.join(LEARNED_NO_LIVE_QUADS_FILE)));
    if written.is_err() {
        let _ = std::fs::remove_file(&unfinished);
    }
    written.map(|()| added)
}

pub(crate) fn learn_no_live_quads(programs: &[u64]) {
    let Some(dir) = CERT_DIR.get() else { return };
    match learn_no_live_quads_in(dir, programs) {
        Ok(0) => {}
        Ok(added) => tracing::error!(
            added,
            programs = %programs.iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(","),
            "device removal: the pixel programs under suspicion leave at the kill from the next start on (AMD, \
             {LEARNED_NO_LIVE_QUADS_FILE} beside the shader cache; delete it to forget them)"
        ),
        Err(error) => tracing::error!(%error, "device removal: {LEARNED_NO_LIVE_QUADS_FILE} cannot be written"),
    }
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    let learned = learned_no_live_quads(&dir);
    if !learned.is_empty() {
        tracing::info!(
            programs = %learned.iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(","),
            "shader translation: pixel programs an earlier run removed the device at leave at the kill (AMD, {LEARNED_NO_LIVE_QUADS_FILE})"
        );
    }
    larp_shader::emit::set_learned_no_live_quads(learned);
    let _ = CERT_DIR.set(dir.clone());
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Fails unless the shader cache keeps a packfile this process owns and writes, so every
/// translation it makes reaches the packfile a snapshot is exported from.
pub fn require_writable_packfile() -> Result<(), String> {
    writable_packfile(CACHE.get()).map(|_| ())
}

/// Writes a standalone copy of the shader cache's packfile into `dst`, holding every
/// translation made or queued so far.
pub fn export_packfile_snapshot(dst: &std::path::Path) -> Result<(), String> {
    export_snapshot_of(CACHE.get(), dst)
}

fn writable_packfile(cache: Option<&Cache>) -> Result<&std::sync::Arc<larp_pipeline::PackfileStore>, String> {
    let pack = cache
        .and_then(Cache::packfile)
        .ok_or("the shader cache keeps no packfile")?;
    if pack.is_read_only() {
        return Err(read_only_packfile(pack.root(), pack.open_stats().unlink_failed));
    }
    Ok(pack)
}

fn read_only_packfile(root: &std::path::Path, unlink_failed: bool) -> String {
    let why = if unlink_failed {
        "kept a merged shard it could not remove, so it opened read-only"
    } else {
        "is held by another process"
    };
    format!("the shader packfile in {} {why}, so translations made here would not reach it", root.display())
}

fn export_snapshot_of(cache: Option<&Cache>, dst: &std::path::Path) -> Result<(), String> {
    writable_packfile(cache)?
        .export_snapshot_to(dst)
        .map_err(|e| format!("{e:#}"))
}

#[cfg(feature = "runtime-shader-compiler")]
fn program_flags(container: &[u8]) -> u8 {
    u8::from(larp_shader::emit::differs_by_diagnostics(container))
        | (u8::from(larp_shader::emit::learned_no_live_quads_takes(container)) << 1)
}

#[cfg(feature = "runtime-shader-compiler")]
pub(crate) fn program_inputs(container: &[u8]) -> [u8; 32] {
    crate::nvapi::qualify_rt_positions();
    let _ = crate::pipeline::cs_canon::cs_bank0();
    program_inputs_of(program_flags(container), &larp_shader::emit::rules_for(container), container)
}

#[cfg(not(feature = "runtime-shader-compiler"))]
pub(crate) fn program_inputs(container: &[u8]) -> [u8; 32] {
    crate::nvapi::qualify_rt_positions();
    let _ = crate::pipeline::cs_canon::cs_bank0();
    program_inputs_of(0, alias_build(), container)
}

fn program_inputs_of(flags: u8, rules: &[u8; 32], container: &[u8]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&[flags]);
    hash.update(rules);
    hash.update(container);
    *hash.finalize().as_bytes()
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Translations served by migrating an older build's entry through a `VICCERT1` certificate.
pub fn cert_hits() -> u64 {
    CERT_HITS.load(Ordering::Relaxed)
}

/// Bounded flush budget used on title shutdown so a stalled storage writer
/// never blocks `xgamesave::drain_on_exit()`.
pub const EXIT_FLUSH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// Flushes queued translations in the shader packfile to disk (unbounded; for offline CLI tools).
pub fn flush() {
    let Some(cache) = CACHE.get() else { return };
    if let Err(error) = cache.flush() {
        tracing::warn!(%error, "shader cache: flush failed");
    }
    let (hits, misses) = counts();
    let cert_hits = cert_hits();
    tracing::info!(hits, misses, cert_hits, "shader cache: flushed");
}

/// Flushes queued translations in the shader packfile within `timeout`.
/// Returns `true` when all queued entries are persisted, or `false` on timeout/error.
pub fn flush_timeout(timeout: std::time::Duration) -> bool {
    let Some(cache) = CACHE.get() else { return true };
    flush_cache_timeout(cache, timeout)
}

fn flush_cache_timeout(cache: &Cache, timeout: std::time::Duration) -> bool {
    let (hits, misses) = counts();
    let cert_hits = cert_hits();
    match cache.flush_timeout(timeout) {
        Ok(true) => {
            tracing::info!(hits, misses, cert_hits, "shader cache: flushed at exit");
            true
        }
        Ok(false) => {
            tracing::warn!(
                timeout_ms = timeout.as_millis() as u64,
                hits,
                misses,
                cert_hits,
                "shader cache: exit flush timed out; leaving remaining queued entries for next open"
            );
            false
        }
        Err(error) => {
            tracing::warn!(
                %error,
                hits,
                misses,
                cert_hits,
                "shader cache: exit flush failed"
            );
            false
        }
    }
}

const BUILD_DOMAIN: &[u8] = b"larp-shader-cache-build-v1";
#[cfg(feature = "runtime-shader-compiler")]
const HOST_PROFILE_DOMAIN: &[u8] = b"larp-shader-cache-host-profile-v1";
const SELF_FORMAT_DOMAIN: &[u8] = b"larp-shader-cache-format-v1";
#[cfg(feature = "runtime-shader-compiler")]
const CERT_FILE: &str = "translations.viccert";
#[cfg(feature = "runtime-shader-compiler")]
const CERT_ENV: &str = "LARP_SHADER_CERT";
#[cfg(feature = "runtime-shader-compiler")]
const QUAD_MASK_ID: &str = "shader-quad-mask.dxil";
const ALIAS_BUILD_DOMAIN: &[u8] = b"larp-shader-cache-alias-build-v1";
#[cfg(feature = "runtime-shader-compiler")]
const ALIAS_SWITCH: &str = "LARP_SHADER_PACK_ALIAS";
const HELPER_ID: &str = "shader-helper";

/// Explicit serialized record format version for [`encode`]/[`decode`] (`VSH4`,
/// converter version 4). Bump ONLY when the on-disk record encoding changes;
/// editing logs, comments, or helper code in `shader_cache.rs` must not re-key
/// cached translations.
pub const RECORD_FORMAT_VERSION: u32 = 4;

static CERT: OnceLock<Option<Armed>> = OnceLock::new();
static CERT_DIR: OnceLock<PathBuf> = OnceLock::new();

fn self_digest() -> [u8; 32] {
    self_digest_for(MAGIC, RECORD_FORMAT_VERSION)
}

fn self_digest_for(magic: &[u8; 4], format_version: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&(SELF_FORMAT_DOMAIN.len() as u64).to_le_bytes());
    hash.update(SELF_FORMAT_DOMAIN);
    hash.update(magic);
    hash.update(&format_version.to_le_bytes());
    *hash.finalize().as_bytes()
}

pub fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    let digest = BUILD.get_or_init(|| {
        settle_host();
        build_digest(&larp_shader::TRANSLATOR_DIGEST, &self_digest(), host_profile())
    });
    // Arm any matching translation certificate strictly AFTER `BUILD`, `HOST`, and `PROFILE`
    // initializers have all returned, so certificate discovery can never re-enter `OnceLock`.
    #[cfg(feature = "runtime-shader-compiler")]
    if CERT.get().is_none() && CERT_DIR.get().is_some() {
        let _ = arm_default_cert_with(digest, host_profile());
    }
    digest
}

fn settle_host() {
    // Resolve HDR join settings and device capabilities before capturing any host-dependent inputs.
    let _ = crate::hdr::hdr_enabled();
    let _ = crate::host::host();
    crate::nvapi::qualify_rt_positions();
    assert!(
        larp_shader::emit::sites::host_rt_initialized(),
        "host ray tracing capabilities must be initialized before shader cache lookup"
    );
}

fn alias_profile() -> &'static [u8; 32] {
    static PROFILE: OnceLock<[u8; 32]> = OnceLock::new();
    PROFILE.get_or_init(|| {
        let _ = crate::pipeline::cs_canon::cs_bank0();
        crate::descriptor::host::probe_view_limit();
        pack_alias::profile(|name| std::env::var_os(name), larp_shader_abi::file_rules::file_rules())
    })
}

fn alias_build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        settle_host();
        alias_build_of(&self_digest(), alias_profile())
    })
}

fn alias_build_of(self_digest: &[u8; 32], profile: &[u8; 32]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&(ALIAS_BUILD_DOMAIN.len() as u64).to_le_bytes());
    hash.update(ALIAS_BUILD_DOMAIN);
    hash.update(self_digest);
    hash.update(profile);
    *hash.finalize().as_bytes()
}

#[cfg(not(feature = "runtime-shader-compiler"))]
pub fn host_profile() -> &'static [u8; 32] {
    alias_profile()
}

fn build_digest(translator: &[u8; 32], self_digest: &[u8; 32], host_profile: &[u8; 32]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&(BUILD_DOMAIN.len() as u64).to_le_bytes());
    hash.update(BUILD_DOMAIN);
    hash.update(translator);
    hash.update(self_digest);
    hash.update(host_profile);
    *hash.finalize().as_bytes()
}

#[cfg(feature = "runtime-shader-compiler")]
pub fn host_profile() -> &'static [u8; 32] {
    static PROFILE: OnceLock<[u8; 32]> = OnceLock::new();
    PROFILE.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        hash.update(&(HOST_PROFILE_DOMAIN.len() as u64).to_le_bytes());
        hash.update(HOST_PROFILE_DOMAIN);
        // Epoch-2 shader cache salt: separates native 16-bit MS/PS + bit-29..30 packed_shifts + Stage B/C blobs from Epoch-1/LC2.
        hash.update(b"epoch3-w32-d2s3s4-v2");
        let bank0 = crate::pipeline::cs_canon::cs_bank0();
        hash.update(&[
            u8::from(bank0.s23()),
            u8::from(bank0.single_root()),
            u8::from(larp_shader::emit::static_view_promo_enabled()),
            u8::from(larp_shader::emit::ps_space4_enabled()),
            u8::from(larp_shader::emit::native_blackwell_wave32()),
            larp_shader::emit::e3_gfx_uldc_ps_s2_cap(),
        ]);
        hash.update(&(larp_shader::emit::cs_space4_min_insts() as u64).to_le_bytes());
        hash.update(&limit.to_le_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then): known once the host is made, as it is now.
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        // And whether the host is NVIDIA's (USER_ZERO #2811), AMD's (max/min & RTZ f16),
        // or supports SM 6.2 native 16-bit shader ops.
        hash.update(&[
            u8::from(larp_shader::emit::sites::nvapi_op98()),
            u8::from(larp_shader::emit::sites::triangle_positions_6_10()),
            u8::from(larp_shader::emit::host_nvidia()),
            u8::from(larp_shader::emit::host_nvidia_windows()),
            u8::from(larp_shader::emit::host_blackwell()),
            u8::from(larp_shader::emit::host_is_amd()),
            u8::from(larp_shader::emit::host_native_16bit()),
            u8::from(larp_shader::emit::heap_first_lane()),
            u8::from(larp_shader::emit::bvh_fences_enabled()),
            u8::from(larp_shader::emit::coherent_views_enabled()),
        ]);
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        hash_switches(&mut hash, |name| std::env::var_os(name));
        if let Some(digest) = larp_shader::emit::blackwell_reg_table_digest() {
            hash.update(b"LARP_BLACKWELL_REG_TABLE_DIGEST=");
            hash.update(&digest);
        }
        // Active `LARP_NO_LIVE_QUADS` selection for this host (None on NVIDIA when unset).
        if let Some(value) = larp_shader::emit::no_live_quads_key() {
            hash.update(b"LARP_NO_LIVE_QUADS=");
            hash.update(value.as_bytes());
            hash.update(&[0]);
        }
        if let Some(value) = std::env::var_os("LARP_CS_PROMO_CAP") {
            hash.update(b"LARP_CS_PROMO_CAP=");
            hash.update(value.as_encoded_bytes());
            hash.update(&[0]);
        }
        // And which clean-up passes ran over the translated code.
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        hash.update(&[u8::from(larp_shader::emit::sink_lca())]);
        // Epoch 2 cache salt + native 16-bit inter-stage IO isolation so stale
        // 32-bit PS blobs can never mix with 16-bit MS/PS blobs.
        hash.update(b"crown-epoch2-stageb-v1");
        hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
        hash.update(&[
            u8::from(larp_shader::emit::mesh_f16_intrinsic_sram_enabled()),
            u8::from(larp_shader::emit::mesh_fp16_io_enabled()),
            u8::from(larp_shader::emit::load_vectorize_align_enabled()),
            u8::from(larp_shader::emit::w5_e2_lds_preload_enabled()),
            u8::from(larp_shader::emit::rayquery_dead_lds_enabled()),
            u8::from(larp_shader::emit::w14_mesh_workgroup_fold_enabled()),
            u8::from(larp_shader::emit::w14_mesh_workgroup_fold_v2_enabled()),
            u8::from(larp_shader::emit::w14_finite_legacy_mul_enabled()),
        ]);
        *hash.finalize().as_bytes()
    })
}

/// Arms the translation certificate at `cert_path` for the records under `cache_dir`: a lookup it
/// lists for `current_build` and `host_profile_digest` is served from the older build's record
/// once that record's payload matches the certified hash. Returns the entries armed.
pub fn apply_cert_if_present(
    cache_dir: &Path,
    cert_path: &Path,
    current_build: &[u8; 32],
    host_profile_digest: &[u8; 32],
) -> usize {
    let armed = CERT.get_or_init(|| arm_cert(cache_dir, cert_path, current_build, host_profile_digest));
    armed.as_ref().map_or(0, Armed::len)
}

fn arm_cert(cache_dir: &Path, cert_path: &Path, current_build: &[u8; 32], host_profile_digest: &[u8; 32]) -> Option<Armed> {
    if !cache_dir.is_dir() {
        return None;
    }
    let cert = match Cert::read(cert_path) {
        Ok(cert) => cert,
        Err(CertError::Io(_)) => return None,
        Err(e) => {
            tracing::warn!(path = %cert_path.display(), error = %e, "shader cache: translation certificate refused");
            return None;
        }
    };
    let armed = cert.arm(current_build, host_profile_digest);
    match &armed {
        Some(a) => tracing::info!(path = %cert_path.display(), entries = a.len(), "shader cache: translation certificate armed"),
        None => tracing::info!(path = %cert_path.display(), "shader cache: translation certificate is for another build or host"),
    }
    armed
}

#[cfg(feature = "runtime-shader-compiler")]
fn default_cert_candidates(cache_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(3);
    if let Some(explicit) = std::env::var_os(CERT_ENV)
        && !explicit.is_empty()
    {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            out.push(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let beside = parent.join(CERT_FILE);
        if beside.is_file() && !out.contains(&beside) {
            out.push(beside);
        }
    }
    let in_cache = cache_dir.join(CERT_FILE);
    if in_cache.is_file() && !out.contains(&in_cache) {
        out.push(in_cache);
    }
    out
}

#[cfg(feature = "runtime-shader-compiler")]
fn arm_first_matching_cert(
    cache_dir: &Path,
    candidates: &[PathBuf],
    current_build: &[u8; 32],
    host_profile_digest: &[u8; 32],
) -> Option<Armed> {
    candidates
        .iter()
        .find_map(|path| arm_cert(cache_dir, path, current_build, host_profile_digest))
}

/// Disables automatic certificate arming for this process (used by `larp shader-cert manifest`
/// so manifest generation always records genuine translations from the running binary).
pub fn suppress_cert_arming() {
    let _ = CERT.set(None);
}

#[cfg(feature = "runtime-shader-compiler")]
fn arm_default_cert_with(current_build: &[u8; 32], profile: &[u8; 32]) -> usize {
    let Some(cache_dir) = CERT_DIR.get() else {
        return 0;
    };
    let candidates = default_cert_candidates(cache_dir);
    if candidates.is_empty() {
        let _ = CERT.set(None);
        return 0;
    }
    if candidates.len() == 1 {
        return apply_cert_if_present(cache_dir, &candidates[0], current_build, profile);
    }
    let armed = CERT.get_or_init(|| {
        arm_first_matching_cert(cache_dir, &candidates, current_build, profile)
    });
    armed.as_ref().map_or(0, Armed::len)
}

#[cfg(feature = "runtime-shader-compiler")]
/// Arms the first matching `VICCERT2` certificate from default locations
/// (`LARP_SHADER_CERT`, beside the executable, or `<cache_dir>/translations.viccert`)
/// once the host device is initialized. Returns the number of armed entries.
pub fn arm_default_cert() -> usize {
    if CERT_DIR.get().is_none() {
        return 0;
    }
    // `build()` initializes `BUILD`, `HOST`, and `PROFILE`, then arms with ready-made digests.
    let current_build = build();
    let profile = host_profile();
    arm_default_cert_with(current_build, profile)
}

#[cfg(feature = "runtime-shader-compiler")]
fn armed_cert() -> Option<&'static Armed> {
    if CERT.get().is_none() && CERT_DIR.get().is_some() {
        let _ = arm_default_cert();
    }
    CERT.get().and_then(Option::as_ref)
}

#[cfg(feature = "runtime-shader-compiler")]
fn hash_switches(hash: &mut blake3::Hasher, var: impl Fn(&str) -> Option<std::ffi::OsString>) {
    for (name, value) in larp_shader::switch_values(&var) {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(&(value.len() as u64).to_le_bytes());
        hash.update(&value);
    }
    let dense = larp_shader::emit::dense_user_data_in(var("LARP_SHADER_DENSE_USER_DATA").as_deref());
    hash.update(b"LARP_SHADER_DENSE_USER_DATA=");
    hash.update(&[u8::from(dense)]);
}

#[cfg(feature = "runtime-shader-compiler")]
fn rekeyed(
    armed: &Armed,
    converter: &dyn Converter,
    input: &[u8],
    key: &CacheKey,
    read: impl FnOnce(&CacheKey) -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    let (build, rest) = input.split_first_chunk::<32>()?;
    let ([wave32, flags], rest) = rest.split_first_chunk::<2>()?;
    let (rules, container) = rest.split_first_chunk::<32>()?;
    if *build != armed.new_build {
        return None;
    }
    let quad = match converter.id() {
        "shader.dxil" => 0,
        QUAD_MASK_ID => FLAG_QUAD_MASK,
        _ => return None,
    };
    let entry = armed.find(&CertLookup {
        container_blake3: *blake3::hash(container).as_bytes(),
        wave32: *wave32,
        flags: *flags | quad,
        rules_new: *rules,
    })?;
    let old_input = [&armed.old_build[..], &[*wave32, *flags], &entry.rules_old[..], container].concat();
    let old_key = CacheKey::new(converter, &old_input);
    let record = read(&old_key)?;
    let payload = checked_payload(&old_key, &record)?;
    (entry.certifies(payload) && decode(payload).is_some())
        .then(|| [&record_tag(key, payload).as_bytes()[..], payload].concat())
}

/// Exact record selected at translation time, including thread-local
/// translation settings already reflected in its key. Reading never translates.
pub(crate) struct CacheEntry {
    stored: Stored,
    key: CacheKey,
    len: usize,
}

enum Stored {
    Cache(Cache),
    #[cfg(test)]
    File(PathBuf),
}

impl CacheEntry {
    #[cfg(feature = "runtime-shader-compiler")]
    fn cache(&self) -> Option<&Cache> {
        match &self.stored {
            Stored::Cache(cache) => Some(cache),
            #[cfg(test)]
            Stored::File(_) => None,
        }
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn test_damage(&self, with: Option<&[u8]>) {
        match (&self.stored, with) {
            (Stored::File(path), Some(bytes)) => std::fs::write(path, bytes).unwrap(),
            (Stored::File(path), None) => std::fs::remove_file(path).unwrap(),
            (Stored::Cache(cache), with) => {
                cache.remove(&self.key);
                match (with, cache.packfile()) {
                    (Some(bytes), Some(pack)) => pack.put(*self.key.as_bytes(), bytes.to_vec()).unwrap(),
                    (Some(bytes), None) => std::fs::write(cache.path_for(&self.key), bytes).unwrap(),
                    (None, _) => {}
                }
            }
        }
    }

    fn record(&self) -> Option<Vec<u8>> {
        match &self.stored {
            Stored::Cache(cache) => cache.get_bytes(&self.key),
            #[cfg(test)]
            Stored::File(path) => {
                use std::io::Read;
                let file = std::fs::File::open(path).ok()?;
                let mut record = Vec::with_capacity(self.len);
                file.take(self.len as u64 + 1).read_to_end(&mut record).ok()?;
                Some(record)
            }
        }
    }

    pub(crate) fn read_dxil(&self) -> Option<Vec<u8>> {
        let record = self.record()?;
        if record.len() != self.len {
            return None;
        }
        let payload = checked_payload(&self.key, &record)?;
        // VSH4 starts with its magic, stage, and a length-prefixed DXIL block.
        if !payload.starts_with(MAGIC) {
            return None;
        }
        let len = u32::from_le_bytes(payload.get(8..12)?.try_into().ok()?) as usize;
        Some(payload.get(12..)?.get(..len)?.to_vec())
    }

    #[cfg(feature = "runtime-shader-compiler")]
    pub(crate) fn payload_blake3(&self) -> Option<[u8; 32]> {
        let record = self.record()?;
        if record.len() != self.len {
            return None;
        }
        let payload = checked_payload(&self.key, &record)?;
        Some(*blake3::hash(payload).as_bytes())
    }

    #[cfg(test)]
    pub(crate) fn for_test(path: PathBuf, dxil: &[u8]) -> Self {
        let key = CacheKey::new(&alias_record(None), dxil);
        let mut payload = MAGIC.to_vec();
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        payload.extend_from_slice(dxil);
        let record = [&record_tag(&key, &payload).as_bytes()[..], &payload].concat();
        std::fs::write(&path, &record).unwrap();
        Self { stored: Stored::File(path), key, len: record.len() }
    }
}

#[cfg(feature = "runtime-shader-compiler")]
type Translation = (HostShader, Option<CacheEntry>);

/// The translation of a console shader container, from the cache when
/// there is one.
#[cfg(feature = "runtime-shader-compiler")]
pub(crate) fn host_shader(container: &[u8]) -> Result<Translation, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", || larp_shader::emit::rules_for(container), translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
#[cfg(feature = "runtime-shader-compiler")]
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<Translation, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", || larp_shader::emit::rules_for(container), translate)
}

#[cfg(feature = "runtime-shader-compiler")]
/// Translates (or reads from the shader cache) `container` and produces its exact
/// `VICMAN1` manifest entry for deterministic `VICCERT1` certificate generation.
pub fn manifest_entry(container: &[u8], quad_mask: bool) -> Result<CertManifestEntry, String> {
    let (shader, entry) = if quad_mask {
        host_shader_quad_masked(container)?
    } else {
        host_shader(container)?
    };
    let translated_blake3 = entry
        .as_ref()
        .and_then(CacheEntry::payload_blake3)
        .unwrap_or_else(|| *blake3::hash(&encode(&shader)).as_bytes());
    let flags = program_flags(container) | if quad_mask { FLAG_QUAD_MASK } else { 0 };
    Ok(CertManifestEntry {
        container_blake3: *blake3::hash(container).as_bytes(),
        wave32: u8::from(larp_shader::emit::host_uses_wave32()),
        flags,
        rules: larp_shader::emit::rules_for(container),
        translated_blake3,
    })
}

#[cfg(feature = "runtime-shader-compiler")]
fn translation(
    container: &[u8],
    id: &'static str,
    rules: impl FnOnce() -> [u8; 32],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<Translation, String> {
    crate::nvapi::qualify_rt_positions();
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            program_flags(container),
            &rules(),
            container,
            translate,
            &armed_cert,
        ),
        None => translate(container).map(|shader| (shader, None)),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
#[cfg(feature = "runtime-shader-compiler")]
struct Translate<'c, F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
    certified: Option<Certified<'c>>,
}

#[cfg(feature = "runtime-shader-compiler")]
#[derive(Clone, Copy)]
struct Certified<'c> {
    cache: &'c Cache,
    armed: &'c (dyn Fn() -> Option<&'static Armed> + Sync),
}

#[cfg(feature = "runtime-shader-compiler")]
impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<'_, F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        RECORD_FORMAT_VERSION
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        let key = CacheKey::new(self, input);
        let certified = self.certified.and_then(|certified| {
            let armed = (certified.armed)()?;
            rekeyed(armed, self, input, &key, |old| certified.cache.get_bytes(old))
        });
        if let Some(record) = certified {
            CERT_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(record);
        }
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(seal(&key, &shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
#[cfg(feature = "runtime-shader-compiler")]
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
#[cfg(feature = "runtime-shader-compiler")]
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    program_flags: u8,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    armed: &(dyn Fn() -> Option<&'static Armed> + Sync),
) -> Result<Translation, String> {
    let single_root = larp_shader::emit::cs_single_root_enabled();
    let gfx_title = larp_shader::emit::gfx_static_sampler_root_enabled();
    let input = [&build[..], &[u8::from(wave32)], &[program_flags], &rules[..], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
        certified: Some(Certified { cache, armed }),
    };
    let key = CacheKey::new(&converter, &input);
    for _ in 0..2 {
        let record = cache
            .get_or_convert_bytes(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            unseal(&key, &record).filter(|shader| numbered_for_lookup(shader, single_root, gfx_title))
        };
        if let Some(shader) = read {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(key = %key.to_hex(), "shader cache: {what}");
            let entry = CacheEntry { stored: Stored::Cache(cache.clone()), key, len: record.len() };
            return Ok((shader, Some(entry)));
        }
        tracing::debug!(key = %key.to_hex(), "shader cache: entry unreadable, translated again");
        cache.remove(&key);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container).map(|shader| (shader, None))
}

struct Sidecar<'a>(&'static str, Option<&'a [u8]>);

impl Converter for Sidecar<'_> {
    fn id(&self) -> &'static str {
        self.0
    }
    fn version(&self) -> u32 {
        pack_alias::CONVERTER_VERSION
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        let payload = self.1.ok_or_else(|| anyhow::anyhow!("a {} record is only written beside what it names", self.0))?;
        let key = CacheKey::new(self, input);
        Ok([&record_tag(&key, payload).as_bytes()[..], payload].concat())
    }
}

fn alias_record(payload: Option<&[u8]>) -> Sidecar<'_> {
    Sidecar(pack_alias::CONVERTER_ID, payload)
}



fn alias_input(build: &[u8; 32], variant: Variant, wave32: bool, container: &[u8]) -> Vec<u8> {
    pack_alias::input(build, variant, wave32, pack_alias::DIAGNOSTICS, container)
}

#[cfg(feature = "runtime-shader-compiler")]
fn alias_writes_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = std::env::var(ALIAS_SWITCH)
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"));
        if on {
            tracing::info!("{ALIAS_SWITCH}=1: every cached translation gets an alias record a build without the translator finds it by");
        }
        on
    })
}

#[cfg(feature = "runtime-shader-compiler")]
pub(crate) fn note_alias(container: &[u8], variant: Variant, entry: &CacheEntry, facts: impl FnOnce() -> NativeFacts) {
    if !alias_writes_enabled() {
        return;
    }
    let Some(cache) = entry.cache() else { return };
    if larp_shader::emit::root_overrides_active() || larp_shader::emit::learned_no_live_quads_takes(container) {
        return;
    }
    let wave32 = larp_shader::emit::host_uses_wave32();
    if !write_alias(cache, alias_build(), variant, wave32, container, &entry.key, facts()) {
        tracing::debug!(key = %entry.key.to_hex(), variant = variant.name(), "shader cache: alias record not written");
    }
}

#[cfg(any(test, feature = "runtime-shader-compiler"))]
fn write_alias(
    cache: &Cache,
    build: &[u8; 32],
    variant: Variant,
    wave32: bool,
    container: &[u8],
    translation: &CacheKey,
    facts: NativeFacts,
) -> bool {
    let payload = pack_alias::payload(translation.as_bytes(), facts);
    write_sidecar(cache, &alias_record(Some(&payload)), &alias_input(build, variant, wave32, container))
}

#[cfg(any(test, feature = "runtime-shader-compiler"))]
fn write_sidecar(cache: &Cache, writer: &Sidecar<'_>, input: &[u8]) -> bool {
    let key = CacheKey::new(writer, input);
    for _ in 0..2 {
        match cache.get_or_convert_bytes(writer, input) {
            Ok(record) if checked_payload(&key, &record) == writer.1 => return true,
            Ok(_) => cache.remove(&key),
            Err(_) => return false,
        }
    }
    false
}

#[cfg(any(test, feature = "runtime-shader-compiler"))]
fn write_helper(cache: &Cache, build: &[u8; 32], helper: Helper, parts: &[Option<&[u8]>], made: &[u8]) -> bool {
    write_sidecar(cache, &Sidecar(HELPER_ID, Some(made)), &helper_input(build, helper, parts))
}

#[cfg(feature = "runtime-shader-compiler")]
fn helper_writes() -> Option<&'static Cache> {
    (alias_writes_enabled() && !larp_shader::emit::root_overrides_active()).then(|| CACHE.get()).flatten()
}

#[cfg(feature = "runtime-shader-compiler")]
fn note_helper_made(cache: &Cache, helper: Helper, parts: &[Option<&[u8]>], made: &[u8]) {
    if !write_helper(cache, alias_build(), helper, parts, made) {
        tracing::debug!(helper = helper.name(), "shader cache: helper record not written");
    }
}

#[cfg(feature = "runtime-shader-compiler")]
pub(crate) fn note_helper(helper: Helper, parts: &[Option<&[u8]>], made: &[u8]) {
    if let Some(cache) = helper_writes() {
        note_helper_made(cache, helper, parts, made);
    }
}

#[cfg(feature = "runtime-shader-compiler")]
pub(crate) fn note_helper_shader(helper: Helper, parts: &[Option<&[u8]>], made: &HostShader) {
    if let Some(cache) = helper_writes() {
        note_helper_made(cache, helper, parts, &encode(made));
    }
}

fn helper_in(cache: &Cache, build: &[u8; 32], helper: Helper, parts: &[Option<&[u8]>]) -> Option<Vec<u8>> {
    let key = CacheKey::new(&Sidecar(HELPER_ID, None), &helper_input(build, helper, parts));
    let record = cache.get_bytes(&key)?;
    checked_payload(&key, &record).map(<[u8]>::to_vec)
}

pub(crate) fn packed_helper(helper: Helper, parts: &[Option<&[u8]>]) -> Option<Vec<u8>> {
    if larp_shader::emit::root_overrides_active() {
        return None;
    }
    helper_in(CACHE.get()?, alias_build(), helper, parts)
}

#[cfg(not(feature = "runtime-shader-compiler"))]
pub(crate) fn packed_helper_shader(helper: Helper, parts: &[Option<&[u8]>]) -> Option<HostShader> {
    decode(&packed_helper(helper, parts)?)
}

#[cfg(any(test, feature = "runtime-shader-compiler"))]
fn encode_rect_expanded(
    plan: larp_shader::emit::RectVsPlan,
    host: Option<&HostShader>,
    facts: NativeFacts,
) -> Vec<u8> {
    let encoded = host.map(encode);
    encode_rect_expanded_payload(plan, encoded.as_deref(), facts)
}

fn decode_rect_expanded(
    bytes: &[u8],
) -> Option<Option<(HostShader, larp_shader::emit::RectVsPlan, NativeFacts)>> {
    match decode_rect_expanded_payload(bytes)? {
        None => Some(None),
        Some((plan, facts, shader_bytes)) => Some(Some((decode(shader_bytes)?, plan, facts))),
    }
}

#[cfg(feature = "runtime-shader-compiler")]
pub(crate) fn note_rect_expanded(
    container: &[u8],
    plan: larp_shader::emit::RectVsPlan,
    host: Option<&HostShader>,
    facts: NativeFacts,
) {
    if let Some(cache) = helper_writes() {
        let payload = encode_rect_expanded(plan, host, facts);
        note_helper_made(cache, Helper::RectExpandedVs, &[Some(container)], &payload);
    }
}

pub(crate) fn packed_rect_expanded(
    container: &[u8],
) -> Option<Option<(HostShader, larp_shader::emit::RectVsPlan, NativeFacts)>> {
    if larp_shader::emit::root_overrides_active() {
        return None;
    }
    let payload = helper_in(CACHE.get()?, alias_build(), Helper::RectExpandedVs, &[Some(container)])?;
    let decoded = decode_rect_expanded(&payload)?;
    HITS.fetch_add(1, Ordering::Relaxed);
    Some(decoded)
}

#[cfg(any(test, not(feature = "runtime-shader-compiler")))]
type Packed = (HostShader, Option<CacheEntry>, Option<NativeFacts>);

#[cfg(not(feature = "runtime-shader-compiler"))]
pub(crate) fn packed(hash: &str, container: &[u8], variant: Variant) -> Result<Packed, String> {
    crate::nvapi::qualify_rt_positions();
    let cache = CACHE.get().ok_or("shader pack-only: the shader cache is not open")?;
    if larp_shader::emit::root_overrides_active() {
        return Err("shader pack-only: a translation with scoped root settings needs the runtime shader compiler".to_owned());
    }
    if larp_shader::emit::learned_no_live_quads_takes(container) {
        return Err(format!(
            "shader pack-only: {hash} is listed in {LEARNED_NO_LIVE_QUADS_FILE}, whose translation needs the runtime shader compiler"
        ));
    }
    packed_in(
        cache,
        alias_build(),
        variant,
        larp_shader::emit::host_uses_wave32(),
        container,
        larp_shader::emit::cs_single_root_enabled(),
        larp_shader::emit::gfx_static_sampler_root_enabled(),
    )
}

#[cfg(any(test, not(feature = "runtime-shader-compiler")))]
fn packed_in(
    cache: &Cache,
    build: &[u8; 32],
    variant: Variant,
    wave32: bool,
    container: &[u8],
    single_root: bool,
    gfx_title: bool,
) -> Result<Packed, String> {
    if crate::perf_flags::pc_bindless_mode() {
        return Err("shader pack-only: legacy v0.8.2 pack aliases are refused in PC bindless mode".to_owned());
    }
    let alias = CacheKey::new(&alias_record(None), &alias_input(build, variant, wave32, container));
    let named = cache
        .get_bytes(&alias)
        .and_then(|record| pack_alias::parse(checked_payload(&alias, &record)?))
        .ok_or_else(|| format!("shader pack-only cache miss: no alias record {} for the {} translation", alias.to_hex(), variant.name()))?;
    let (translation, facts) = named;
    let key = CacheKey::from_bytes(translation);
    let record = cache
        .get_bytes(&key)
        .ok_or_else(|| format!("shader pack-only cache miss: alias {} names translation {}, which the cache does not hold", alias.to_hex(), key.to_hex()))?;
    let shader = decode_record(&key, &record)
        .filter(|shader| numbered_for_lookup(shader, single_root, gfx_title))
        .ok_or_else(|| format!("shader pack-only cache miss: translation {} does not read back for this root layout", key.to_hex()))?;
    HITS.fetch_add(1, Ordering::Relaxed);
    tracing::trace!(key = %key.to_hex(), alias = %alias.to_hex(), "shader cache: from the pack by its alias");
    let entry = CacheEntry { stored: Stored::Cache(cache.clone()), key, len: record.len() };
    Ok((shader, Some(entry), Some(facts)))
}

fn decode_record(key: &CacheKey, record: &[u8]) -> Option<HostShader> {
    decode(checked_payload(key, record)?)
}

fn numbered_for_lookup(shader: &HostShader, single_root: bool, gfx_title: bool) -> bool {
    let title_samplers = if shader.stage == HwStage::Cs { single_root } else { gfx_title };
    let title_numbers_apply = shader.static_samplers.iter().all(|s| s.title_index().is_some());
    if shader.global_sampler_regs {
        title_samplers
    } else {
        !title_samplers || shader.static_samplers.is_empty() || !title_numbers_apply
    }
}

fn numbered_as_its_dxil(shader: &HostShader) -> bool {
    let expected = shader.declared_samplers().into_iter().map(|(reg, _)| reg);
    crate::shader_replace::sampler_registers(&shader.dxil).is_some_and(|declared| expected.eq(declared))
}

const RECORD_TAG_DOMAIN: &[u8] = b"larp-shader-cache-record-v1";

fn record_tag(key: &CacheKey, payload: &[u8]) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    hash.update(&(RECORD_TAG_DOMAIN.len() as u64).to_le_bytes());
    hash.update(RECORD_TAG_DOMAIN);
    let hex = key.to_hex();
    hash.update(&(hex.len() as u64).to_le_bytes());
    hash.update(hex.as_bytes());
    hash.update(&(payload.len() as u64).to_le_bytes());
    hash.update(payload);
    hash.finalize()
}

#[cfg(any(test, feature = "runtime-shader-compiler"))]
fn seal(key: &CacheKey, shader: &HostShader) -> Vec<u8> {
    let payload = encode(shader);
    [&record_tag(key, &payload).as_bytes()[..], &payload].concat()
}

fn checked_payload<'a>(key: &CacheKey, record: &'a [u8]) -> Option<&'a [u8]> {
    let (tag, payload) = record.split_first_chunk::<{ blake3::OUT_LEN }>()?;
    (record_tag(key, payload) == *tag).then_some(payload)
}

#[cfg(feature = "runtime-shader-compiler")]
fn unseal(key: &CacheKey, record: &[u8]) -> Option<HostShader> {
    decode_record(key, record)
}

const MAGIC: &[u8; 4] = b"VSH4";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

#[cfg(any(test, feature = "runtime-shader-compiler"))]
fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
#[cfg(any(test, feature = "runtime-shader-compiler"))]
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword, u.sparse] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    word(&mut out, s.flat_tables.len() as u32);
    for &(slot, min_entries) in &s.flat_tables {
        word(&mut out, u32::from(slot));
        word(&mut out, min_entries);
    }
    word(&mut out, s.promo_cbvs.len() as u32);
    for c in &s.promo_cbvs {
        word(&mut out, u32::from(c.reg));
        word(&mut out, u32::from(c.table_slot));
        word(&mut out, u32::from(c.entry_idx));
        word(&mut out, c.max_bytes);
    }
    word(&mut out, s.static_views.len() as u32);
    for sv in &s.static_views {
        word(&mut out, u32::from(sv.reg));
        word(&mut out, u32::from(sv.table_slot));
        word(&mut out, u32::from(sv.entry_idx));
        word(&mut out, u32::from(sv.uav));
        word(&mut out, u32::from(sv.shape));
        word(&mut out, u32::from(sv.comp_ty));
        word(&mut out, u32::from(sv.comp_count));
    }
    word(&mut out, u32::from(s.global_sampler_regs));
    let stores = &s.store_provenance;
    word(&mut out, u32::from(stores.store_flags));
    word(&mut out, u32::from(stores.accesses_resources));
    word(&mut out, stores.written_table_uavs.len() as u32);
    for &(slot, offset, kind) in &stores.written_table_uavs {
        word(&mut out, u32::from(slot));
        word(&mut out, offset);
        word(&mut out, kind as u32);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
            sparse: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut flat_tables = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        flat_tables.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut promo_cbvs = Vec::with_capacity(n.min(16));
    for _ in 0..n {
        promo_cbvs.push(PromoCbv {
            reg: u8::try_from(r.word()?).ok()?,
            table_slot: u8::try_from(r.word()?).ok()?,
            entry_idx: u16::try_from(r.word()?).ok()?,
            max_bytes: r.word()?,
        });
    }
    let n = r.word()? as usize;
    if n > larp_shader::emit::MAX_STATIC_SRVS_MAX + larp_shader::emit::MAX_STATIC_UAVS {
        return None;
    }
    let mut static_views = Vec::with_capacity(n);
    let mut seen_srv = 0u64;
    let mut seen_uav = 0u64;
    for _ in 0..n {
        let reg = u8::try_from(r.word()?).ok()?;
        let table_slot = u8::try_from(r.word()?).ok()?;
        let entry_idx = u16::try_from(r.word()?).ok()?;
        let uav = match r.word()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        let cap = if uav {
            larp_shader::emit::MAX_STATIC_UAVS
        } else {
            larp_shader::emit::MAX_STATIC_SRVS_MAX
        };
        if usize::from(reg) >= cap {
            return None;
        }
        let seen = if uav { &mut seen_uav } else { &mut seen_srv };
        let bit = 1u64 << reg;
        if *seen & bit != 0 {
            return None;
        }
        *seen |= bit;
        static_views.push(larp_shader::emit::StaticView {
            reg,
            table_slot,
            entry_idx,
            uav,
            shape: u8::try_from(r.word()?).ok()?,
            comp_ty: u8::try_from(r.word()?).ok()?,
            comp_count: u8::try_from(r.word()?).ok()?,
        });
    }
    let global_sampler_regs = match r.word()? {
        0 => false,
        1 if static_samplers.iter().all(|s| s.title_index().is_some()) => true,
        _ => return None,
    };
    use larp_shader::emit::{StoreKind, StoreProvenance};
    let store_flags = u16::try_from(r.word()?).ok().filter(|f| f & !StoreProvenance::ALL_FLAGS == 0)?;
    let accesses_resources = match r.word()? {
        0 if store_flags == 0 => false,
        1 => true,
        _ => return None,
    };
    let n = r.word()? as usize;
    let mut written_table_uavs = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let slot = u8::try_from(r.word()?).ok()?;
        let offset = r.word()?;
        let (kind, flag) = match r.word()? {
            0 => (StoreKind::Buffer, StoreProvenance::STORES_FIXED_TABLE_BUF),
            1 => (StoreKind::Image, StoreProvenance::STORES_FIXED_TABLE_IMG),
            _ => return None,
        };
        let place = (slot, offset, kind);
        if store_flags & flag == 0 || written_table_uavs.last().is_some_and(|last| *last >= place) {
            return None;
        }
        written_table_uavs.push(place);
    }
    let shader = HostShader {
        store_provenance: StoreProvenance { store_flags, accesses_resources, written_table_uavs },
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        global_sampler_regs,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
        flat_tables,
        promo_cbvs,
        static_views,
    };
    (r.0.is_empty() && numbered_as_its_dxil(&shader)).then_some(shader)
}


/// Phase 2 Native PC SM 6.6 Bindless versioned cache/pack isolation and codec.
///
/// Strictly isolates PC-ABI entries (`VPC6` / `PCA6`) from legacy `v0.8.2` (`VSH4` / `pack_alias`)
/// entries by binding `PC_ABI_VERSION`, `PC_ABI_DIGEST`, `UNIVERSAL_PC_ROOT_BLOB_SHA256`,
/// `PcPassLayout::link_hash`, normalized `sampler_policy_hash`, and `device_feature_policy`
/// into both cache keys and authenticated record payloads.
#[allow(dead_code)]
pub mod pc {
    use std::fmt;

    use larp_pipeline::{Cache, CacheKey, Converter};
    use larp_shader::HwStage;
    use larp_shader_abi::emit::store_provenance::{StoreKind, StoreProvenance};
    use larp_shader_abi::pc::{
        PC_ABI_DIGEST, PC_ABI_VERSION, PC_INLINE_ID_SLOTS, PC_PASS_ID_BLOCK_MAX_ROWS,
        PcConstantRead, PcConstantSource, PcKeyedConstantRead,
        PcAccessFlags, PcArrayBindingRange, PcArrayProducerKey, PcBindingLocation,
        PcBindingMetadata, PcBindingMetadataNeeds, PcBindingSourceDesc, PcCbvBank, PcCbvBankSource,
        PcCbvBankSpan, PcComponentType, PcMaterialHeader, PcPassAccessSummary, PcPassBinding, PcPassBlockAddr,
        PcPassCbvWordDesc, PcPassCbvWordKind, PcPassLayout, PcPipelineFamily, PcResourceAccess,
        PcResourceShape, PcSharedProducerKey, PcStage,
    };

    use crate::pipeline::pc_root::{
        PcPassPipelineMeta, PcRootError, UNIVERSAL_PC_ROOT_BLOB_SHA256,
        verify_pc_dxil_bindings_abi,
    };

    use super::{MAGIC, STAGES};

    pub const PC_SHADER_MAGIC: &[u8; 4] = b"VPC9";
    pub const PC_ALIAS_MAGIC: &[u8; 4] = b"PCA9";
    const PC_RECORD_TAG_DOMAIN: &[u8] = b"larp-shader-cache-pc-record-v3";
    const PC_ALIAS_TAG_DOMAIN: &[u8] = b"larp-shader-cache-pc-alias-v3";

    /// Versioned identity contract carried by every PC shader cache entry and pack alias.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PcCacheIdentity {
        pub abi_version: u32,
        pub abi_digest: [u8; 32],
        pub root_blob_sha256: [u8; 32],
        pub link_hash: [u8; 32],
        pub sampler_policy_hash: [u8; 32],
        pub device_feature_policy: u64,
    }

    impl PcCacheIdentity {
        pub fn current(
            link_hash: [u8; 32],
            sampler_policy_hash: [u8; 32],
            device_feature_policy: u64,
        ) -> Self {
            Self {
                abi_version: PC_ABI_VERSION,
                abi_digest: PC_ABI_DIGEST,
                root_blob_sha256: UNIVERSAL_PC_ROOT_BLOB_SHA256,
                link_hash,
                sampler_policy_hash,
                device_feature_policy,
            }
        }

        pub fn validate_against_runtime(&self) -> Result<(), PcCacheError> {
            if self.abi_version != PC_ABI_VERSION {
                return Err(PcCacheError::AbiVersionMismatch {
                    actual: self.abi_version,
                    expected: PC_ABI_VERSION,
                });
            }
            if self.abi_digest != PC_ABI_DIGEST {
                return Err(PcCacheError::AbiDigestMismatch);
            }
            if self.root_blob_sha256 != UNIVERSAL_PC_ROOT_BLOB_SHA256 {
                return Err(PcCacheError::RootBlobDigestMismatch);
            }
            Ok(())
        }
    }

    /// Cached Phase 2 Native PC SM 6.6 Bindless shader entry (zero `larp-shader` dependency).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct PcCachedShader {
        pub identity: PcCacheIdentity,
        pub stage: HwStage,
        pub pc_stage: PcStage,
        pub family: PcPipelineFamily,
        pub variant: u32,
        pub shader_hash: u64,
        pub dxil: Vec<u8>,
        pub pass_layout: PcPassLayout,
        pub uses_hdr_layer_cbv: bool,
        pub uses_rect_draw_cbv: bool,
        pub rect_mesh: bool,
        pub wave_size: Option<u32>,
        pub store_provenance: StoreProvenance,
        pub cbv_bank_sources: [PcCbvBankSource; PcCbvBank::COUNT],
        pub pass_cbv_words: Vec<PcPassCbvWordDesc>,
        pub binding_sources: Vec<(u32, PcBindingSourceDesc)>,
        pub static_views: Vec<larp_shader_abi::pc::PcStaticView>,
        pub bank_reads: [larp_shader_abi::pc::PcBankRead; PcCbvBank::COUNT],
        pub constant_reads: Vec<PcConstantRead>,
        pub keyed_constant_reads: Vec<PcKeyedConstantRead>,
        pub raw_srv_min: Vec<(u32, u32)>,
        pub raw_srv_zero_tail: Vec<u32>,
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn cbv_bank_source(source: larp_shader::emit::PcCbvSourceKey) -> PcCbvBankSource {
        use larp_shader::emit::PcCbvSourceKey;
        match source {
            PcCbvSourceKey::PassUserData => PcCbvBankSource::PassUserData,
            PcCbvSourceKey::RootCbv { slot } => PcCbvBankSource::RootCbv { slot },
            PcCbvSourceKey::TableCbv { table_slot, entry_idx } => PcCbvBankSource::TableCbv { table_slot, entry_idx },
        }
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn binding_source_desc(source: larp_shader::emit::PcSourceKey) -> PcBindingSourceDesc {
        use larp_shader::emit::PcSourceKey;
        match source {
            PcSourceKey::TableEntry { table_slot, entry_idx, is_sampler } => {
                PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler }
            }
            PcSourceKey::TableEntryRawAlias { table_slot, entry_idx } => {
                PcBindingSourceDesc::TableEntryRawAlias { table_slot, entry_idx }
            }
            PcSourceKey::TableDynamicArray { table_slot, base_entry, is_sampler } => {
                PcBindingSourceDesc::TableDynamicArray { table_slot, base_entry, is_sampler }
            }
            PcSourceKey::RootDescriptor { slot, is_uav } => PcBindingSourceDesc::RootDescriptor { slot, is_uav },
            PcSourceKey::DemotedRootCbv { slot } => PcBindingSourceDesc::DemotedRootCbv { slot },
            PcSourceKey::RtasView { table_slot, table_dword } => PcBindingSourceDesc::RtasView { table_slot, table_dword },
            PcSourceKey::RtasInstances { table_slot, table_dword } => {
                PcBindingSourceDesc::RtasInstances { table_slot, table_dword }
            }
            PcSourceKey::RtasPositionPool => PcBindingSourceDesc::RtasPositionPool,
            PcSourceKey::RtasDiagCounts => PcBindingSourceDesc::RtasDiagCounts,
            PcSourceKey::UnlistedImmediateSampler { words, comparison } => {
                PcBindingSourceDesc::UnlistedImmediateSampler { words, comparison }
            }
        }
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn compiler_sources(
        plan: &larp_shader::emit::PcTranslatePlan,
    ) -> Result<([PcCbvBankSource; PcCbvBank::COUNT], Vec<PcPassCbvWordDesc>, Vec<(u32, PcBindingSourceDesc)>), PcCacheError>
    {
        use larp_shader::RootType;
        let mut banks = [PcCbvBankSource::Unused; PcCbvBank::COUNT];
        for assign in &plan.cbv_bank_assignments {
            let source = cbv_bank_source(assign.source);
            let slot = &mut banks[assign.bank.as_usize()];
            if *slot != PcCbvBankSource::Unused && *slot != source {
                return Err(PcCacheError::InvalidLayout(format!("{:?} sourced from {slot:?} and {source:?}", assign.bank)));
            }
            *slot = source;
        }
        let words: Vec<PcPassCbvWordDesc> = plan
            .pass_cbv_words
            .iter()
            .map(|w| {
                let root_kind = match w.root {
                    RootType::Constants => PcPassCbvWordKind::Constants,
                    RootType::Other(code) => PcPassCbvWordKind::Other(code),
                    other => return Err(PcCacheError::InvalidLayout(format!("b2 word {} from a {other:?} root", w.index))),
                };
                Ok(PcPassCbvWordDesc { index: w.index, stage: plan.pc_stage, slot: w.slot, root_kind, dword: w.dword })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut words = words;
        words.sort();
        let b2 = &mut banks[PcCbvBank::PassB2.as_usize()];
        if !words.is_empty() && *b2 == PcCbvBankSource::Unused {
            *b2 = PcCbvBankSource::PassUserData;
        }
        let mut sources: Vec<(u32, PcBindingSourceDesc)> =
            plan.source_bindings.iter().map(|b| (b.semantic_id, binding_source_desc(b.source))).collect();
        sources.sort();
        sources.dedup();
        if let Some(pair) = sources.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(PcCacheError::InvalidLayout(format!("binding {:#x} has two sources", pair[0].0)));
        }
        Ok((banks, words, sources))
    }

    impl PcCachedShader {
        #[cfg(feature = "runtime-shader-compiler")]
        pub fn from_translate_plan(
            plan: &larp_shader::emit::PcTranslatePlan,
            sampler_policy_hash: [u8; 32],
            device_feature_policy: u64,
        ) -> Result<Self, PcCacheError> {
            let audit = verify_pc_dxil_bindings_abi(&plan.dxil)
                .map_err(PcCacheError::InvalidPcDxil)?;
            if plan.root_blob_sha256 != UNIVERSAL_PC_ROOT_BLOB_SHA256 {
                return Err(PcCacheError::RootBlobDigestMismatch);
            }
            let identity = PcCacheIdentity::current(
                plan.pass_layout.link_hash,
                sampler_policy_hash,
                device_feature_policy,
            );
            let (cbv_bank_sources, pass_cbv_words, binding_sources) = compiler_sources(plan)?;
            audit.check_promotions(&plan.pass_layout, plan.pc_stage, &cbv_bank_sources)
                .map_err(PcCacheError::InvalidPcDxil)?;
            Ok(Self {
                identity,
                stage: plan.stage,
                pc_stage: plan.pc_stage,
                family: plan.family,
                variant: plan.variant,
                shader_hash: plan.shader_hash,
                dxil: plan.dxil.clone(),
                static_views: plan.static_views.clone(),
                bank_reads: plan.bank_reads,
                constant_reads: plan.constant_reads.clone(),
                keyed_constant_reads: plan.keyed_constant_reads.clone(),
                raw_srv_min: plan.raw_srv_min.clone(),
                raw_srv_zero_tail: plan.raw_srv_zero_tail.clone(),
                pass_layout: plan.pass_layout.clone(),
                uses_hdr_layer_cbv: audit.uses_hdr_layer_cbv,
                uses_rect_draw_cbv: audit.uses_rect_draw_cbv,
                rect_mesh: plan.rect_mesh,
                wave_size: plan.wave_size,
                store_provenance: plan.store_provenance.clone(),
                cbv_bank_sources,
                pass_cbv_words,
                binding_sources,
            })
        }

        pub fn pipeline_meta(&self) -> Result<PcPassPipelineMeta, PcRootError> {
            PcPassPipelineMeta::from_pass_layout(
                &self.pass_layout,
                self.uses_hdr_layer_cbv,
                self.uses_rect_draw_cbv,
                self.identity.sampler_policy_hash,
            )?
            .with_compiler_metadata(self.cbv_bank_sources, self.pass_cbv_words.clone(), self.binding_sources.clone())
            .and_then(|meta| meta.with_constant_reads(std::slice::from_ref(self)))
        }
    }

    /// Errors raised while decoding, verifying, or looking up a PC-ABI shader cache/pack entry.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum PcCacheError {
        Truncated,
        TrailingBytes,
        TagMismatch,
        LegacyFormatRejected,
        InvalidMagic([u8; 4]),
        AbiVersionMismatch { actual: u32, expected: u32 },
        AbiDigestMismatch,
        RootBlobDigestMismatch,
        LinkHashMismatch,
        SamplerPolicyMismatch,
        DeviceFeaturePolicyMismatch,
        InvalidEnum(&'static str, u32),
        InvalidLayout(String),
        InvalidPcDxil(String),
        AliasMissing,
        TranslationMissing,
        StoreFailed(String),
        CacheUnavailable,
    }

    impl fmt::Display for PcCacheError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Truncated => write!(f, "PC cache record truncated"),
                Self::TrailingBytes => write!(f, "PC cache record has unexpected trailing bytes"),
                Self::TagMismatch => write!(f, "PC cache record authentication tag mismatch"),
                Self::LegacyFormatRejected => {
                    write!(f, "legacy v0.8.2 shader/alias record rejected in PC bindless mode")
                }
                Self::InvalidMagic(m) => write!(f, "unexpected PC cache record magic {m:?}"),
                Self::AbiVersionMismatch { actual, expected } => {
                    write!(f, "PC ABI version {actual} != expected {expected}")
                }
                Self::AbiDigestMismatch => write!(f, "PC ABI digest mismatch"),
                Self::RootBlobDigestMismatch => write!(f, "universal PC root blob SHA-256 mismatch"),
                Self::LinkHashMismatch => write!(f, "PcPassLayout link_hash mismatch"),
                Self::SamplerPolicyMismatch => write!(f, "sampler policy hash mismatch"),
                Self::DeviceFeaturePolicyMismatch => write!(f, "device feature policy mismatch"),
                Self::InvalidEnum(kind, val) => write!(f, "invalid {kind} discriminant {val}"),
                Self::InvalidLayout(why) => write!(f, "invalid PcPassLayout in cache: {why}"),
                Self::InvalidPcDxil(why) => write!(f, "cached DXIL failed PC binding verification: {why}"),
                Self::AliasMissing => write!(f, "PC shader pack alias missing"),
                Self::TranslationMissing => write!(f, "PC shader translation record missing"),
                Self::StoreFailed(why) => write!(f, "PC cache record not stored: {why}"),
                Self::CacheUnavailable => write!(f, "no shader cache is open"),
            }
        }
    }

    impl std::error::Error for PcCacheError {}

    fn tag_for(domain: &[u8], key: &CacheKey, payload: &[u8]) -> blake3::Hash {
        let mut h = blake3::Hasher::new();
        h.update(&(domain.len() as u64).to_le_bytes());
        h.update(domain);
        let hex = key.to_hex();
        h.update(&(hex.len() as u64).to_le_bytes());
        h.update(hex.as_bytes());
        h.update(&(payload.len() as u64).to_le_bytes());
        h.update(payload);
        h.finalize()
    }

    fn check_tag<'a>(domain: &[u8], key: &CacheKey, record: &'a [u8]) -> Result<&'a [u8], PcCacheError> {
        let Some((tag, payload)) = record.split_first_chunk::<{ blake3::OUT_LEN }>() else {
            return Err(PcCacheError::Truncated);
        };
        if tag_for(domain, key, payload) != *tag {
            return Err(PcCacheError::TagMismatch);
        }
        Ok(payload)
    }

    struct PcBlobWriter<'a> {
        tag: &'static str,
        payload: Option<&'a [u8]>,
    }

    impl Converter for PcBlobWriter<'_> {
        fn id(&self) -> &'static str {
            self.tag
        }
        fn version(&self) -> u32 {
            PC_ABI_VERSION
        }
        fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
            let bytes = self
                .payload
                .ok_or_else(|| anyhow::anyhow!("PC cache entry {} is read-only", self.tag))?;
            Ok(bytes.to_vec())
        }
    }

    fn identity_version_digest(id: &PcCacheIdentity) -> [u8; 32] {
        identity_version_digest_for(&larp_shader_abi::TRANSLATOR_SOURCE_DIGEST, id)
    }

    fn identity_version_digest_for(translator_digest: &[u8; 32], id: &PcCacheIdentity) -> [u8; 32] {
        use larp_shader_abi::pc::{pc_elide_proven_clamps, pc_hybrid_b4b5};
        let digest = pc_compiler_digest(translator_digest, id, pc_hybrid_b4b5(), pc_elide_proven_clamps(), larp_shader_abi::pc::pc_target_policy());
        wave_switched(digest, |name| std::env::var_os(name))
    }

    fn wave_switched(digest: [u8; 32], var: impl Fn(&str) -> Option<std::ffi::OsString>) -> [u8; 32] {
        let switches = larp_shader_abi::switch_values(var);
        switches.into_iter().fold(digest, |digest, (name, value)| {
            let mut h = blake3::Hasher::new();
            h.update(&digest);
            h.update(&(name.len() as u64).to_le_bytes());
            h.update(name.as_bytes());
            h.update(&value);
            *h.finalize().as_bytes()
        })
    }

    fn pc_compiler_digest(
        translator_digest: &[u8; 32],
        id: &PcCacheIdentity,
        hybrid_b4b5: larp_shader_abi::pc::PcHybridB4B5,
        elide_proven_clamps: bool,
        target: larp_shader_abi::pc::PcTargetPolicy,
    ) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        let bank0 = crate::pipeline::cs_canon::cs_bank0();
        h.update(b"larp-pc-cache-version-v9\0");
        h.update(translator_digest);
        h.update(&larp_shader_abi::DATA_DIGEST);
        h.update(&[
            hybrid_b4b5 as u8, u8::from(elide_proven_clamps),
            target.raw_check as u8,
            u8::from(larp_shader_abi::pc::pc_static_views_enabled()),
            u8::from(target.exact_raw_bounds),
            u8::from(bank0.s23()),
            u8::from(bank0.single_root()),
        ]);
        h.update(&id.abi_version.to_le_bytes());
        h.update(&id.abi_digest);
        h.update(&id.root_blob_sha256);
        h.update(&id.sampler_policy_hash);
        h.update(&id.device_feature_policy.to_le_bytes());
        // (a card without ray queries has other translations of the ray programs)
        if larp_shader_abi::emit::sites::rays_miss() {
            h.update(b"rays miss");
        }
        *h.finalize().as_bytes()
    }

    fn pc_key_input(
        container_hash: &[u8; 32],
        variant_tag: u32,
        identity: &PcCacheIdentity,
    ) -> Vec<u8> {
        pc_key_input_versioned(&variant_version_digest(identity, variant_tag), container_hash, variant_tag, identity)
    }

    fn variant_version_digest(identity: &PcCacheIdentity, variant_tag: u32) -> [u8; 32] {
        let stock = identity_version_digest(identity);
        if variant_tag != PcVariant::RrDistantCurrent.tag() {
            return stock;
        }
        let source = larp_shader_abi::SCOPED_SOURCE_DIGESTS.iter()
            .find_map(|&(name, digest)| (name == "emit/distant_shadow.rs").then_some(digest))
            .expect("the distant shadow variant has its own source digest");
        let mut digest = blake3::Hasher::new();
        digest.update(&stock);
        digest.update(&source);
        *digest.finalize().as_bytes()
    }

    fn pc_key_input_versioned(
        version_digest: &[u8; 32],
        container_hash: &[u8; 32],
        variant_tag: u32,
        identity: &PcCacheIdentity,
    ) -> Vec<u8> {
        let mut input = Vec::with_capacity(32 + 32 + 4 + 32);
        input.extend_from_slice(version_digest);
        input.extend_from_slice(container_hash);
        input.extend_from_slice(&variant_tag.to_le_bytes());
        input.extend_from_slice(&identity.link_hash);
        input
    }

    /// Derives the isolated PC shader cache key for `(container_hash, variant_tag, identity)`.
    pub fn pc_cache_key(
        container_hash: &[u8; 32],
        variant_tag: u32,
        identity: &PcCacheIdentity,
    ) -> CacheKey {
        let conv = PcBlobWriter { tag: "larp-pc-shader-v3", payload: None };
        CacheKey::new(&conv, &pc_key_input(container_hash, variant_tag, identity))
    }

    /// Derives the isolated PC pack alias key for `(container_hash, variant_tag, identity)`.
    pub fn pc_alias_key(
        container_hash: &[u8; 32],
        variant_tag: u32,
        identity: &PcCacheIdentity,
    ) -> CacheKey {
        let conv = PcBlobWriter { tag: "larp-pc-alias-v3", payload: None };
        CacheKey::new(&conv, &pc_key_input(container_hash, variant_tag, identity))
    }

    fn encode_meta_needs(m: PcBindingMetadataNeeds) -> u8 {
        (m.byte_length as u8)
            | ((m.stride as u8) << 1)
            | ((m.raw_bias as u8) << 2)
            | ((m.validity_word as u8) << 3)
    }

    fn decode_meta_needs(bits: u8) -> Result<PcBindingMetadataNeeds, PcCacheError> {
        if bits & !0x0f != 0 {
            return Err(PcCacheError::InvalidEnum("PcBindingMetadataNeeds", u32::from(bits)));
        }
        Ok(PcBindingMetadataNeeds {
            byte_length: bits & 1 != 0,
            stride: bits & 2 != 0,
            raw_bias: bits & 4 != 0,
            validity_word: bits & 8 != 0,
        })
    }

    fn push_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u64(out: &mut Vec<u8>, v: u64) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn push_opt_addr(out: &mut Vec<u8>, addr: Option<PcPassBlockAddr>) {
        match addr {
            Some(a) => {
                out.push(1);
                push_u32(out, a.index);
            }
            None => out.push(0),
        }
    }
    fn push_location(out: &mut Vec<u8>, at: PcBindingLocation) {
        match at {
            PcBindingLocation::InlineRoot { dword } => out.extend_from_slice(&[0, dword]),
            PcBindingLocation::PassIdBlock(addr) => {
                out.push(1);
                push_u32(out, addr.index);
            }
            PcBindingLocation::MaterialRow { dword } => {
                out.push(2);
                push_u32(out, dword);
            }
        }
    }
    fn push_metadata(out: &mut Vec<u8>, m: PcBindingMetadata) {
        out.push(u8::from(m.byte_length.is_some()));
        if let Some(at) = m.byte_length { push_location(out, at); }
        push_opt_addr(out, m.stride);
        out.push(u8::from(m.raw_bias.is_some()));
        if let Some(at) = m.raw_bias {
            push_location(out, at);
        }
        push_opt_addr(out, m.validity_word);
    }
    fn push_identity(out: &mut Vec<u8>, id: &PcCacheIdentity) {
        push_u32(out, id.abi_version);
        out.extend_from_slice(&id.abi_digest);
        out.extend_from_slice(&id.root_blob_sha256);
        out.extend_from_slice(&id.link_hash);
        out.extend_from_slice(&id.sampler_policy_hash);
        push_u64(out, id.device_feature_policy);
    }

    struct PcReader<'a>(&'a [u8]);
    impl<'a> PcReader<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], PcCacheError> {
            let (head, rest) = self.0.split_at_checked(n).ok_or(PcCacheError::Truncated)?;
            self.0 = rest;
            Ok(head)
        }
        fn u8(&mut self) -> Result<u8, PcCacheError> {
            Ok(self.take(1)?[0])
        }
        fn bool(&mut self) -> Result<bool, PcCacheError> {
            match self.u8()? {
                0 => Ok(false),
                1 => Ok(true),
                x => Err(PcCacheError::InvalidEnum("bool", u32::from(x))),
            }
        }
        fn u16(&mut self) -> Result<u16, PcCacheError> {
            Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
        }
        fn u32(&mut self) -> Result<u32, PcCacheError> {
            Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
        }
        fn u64(&mut self) -> Result<u64, PcCacheError> {
            Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
        }
        fn bytes32(&mut self) -> Result<[u8; 32], PcCacheError> {
            Ok(self.take(32)?.try_into().unwrap())
        }
        fn vec(&mut self) -> Result<Vec<u8>, PcCacheError> {
            let len = self.u32()? as usize;
            Ok(self.take(len)?.to_vec())
        }
        fn opt_addr(&mut self) -> Result<Option<PcPassBlockAddr>, PcCacheError> {
            if self.bool()? {
                let idx = self.u32()?;
                PcPassBlockAddr::from_index(idx)
                    .map(Some)
                    .map_err(|e| PcCacheError::InvalidLayout(format!("{e:?}")))
            } else {
                Ok(None)
            }
        }
        fn location(&mut self) -> Result<PcBindingLocation, PcCacheError> {
            Ok(match self.u8()? {
                0 => {
                    let dword = self.u8()?;
                    if usize::from(dword) >= PC_INLINE_ID_SLOTS {
                        return Err(PcCacheError::InvalidLayout(format!(
                            "inline dword {dword} >= {PC_INLINE_ID_SLOTS}"
                        )));
                    }
                    PcBindingLocation::InlineRoot { dword }
                }
                1 => PcBindingLocation::PassIdBlock(
                    PcPassBlockAddr::from_index(self.u32()?)
                        .map_err(|e| PcCacheError::InvalidLayout(format!("{e:?}")))?,
                ),
                2 => PcBindingLocation::MaterialRow { dword: self.u32()? },
                x => return Err(PcCacheError::InvalidEnum("PcBindingLocation", u32::from(x))),
            })
        }
        fn metadata(&mut self) -> Result<PcBindingMetadata, PcCacheError> {
            Ok(PcBindingMetadata {
                byte_length: self.bool()?.then(|| self.location()).transpose()?,
                stride: self.opt_addr()?,
                raw_bias: self.bool()?.then(|| self.location()).transpose()?,
                validity_word: self.opt_addr()?,
            })
        }
        fn cbv_bank_source(&mut self) -> Result<PcCbvBankSource, PcCacheError> {
            Ok(match self.u8()? {
                0 => PcCbvBankSource::Unused,
                1 => PcCbvBankSource::PassUserData,
                2 => PcCbvBankSource::RootCbv { slot: self.u8()? },
                3 => PcCbvBankSource::TableCbv { table_slot: self.u8()?, entry_idx: self.u16()? },
                x => return Err(PcCacheError::InvalidEnum("PcCbvBankSource", u32::from(x))),
            })
        }
        fn pass_cbv_word(&mut self) -> Result<PcPassCbvWordDesc, PcCacheError> {
            let index = self.u32()?;
            let stage = decode_pc_stage(self.u8()?)?;
            let slot = self.u8()?;
            let root_kind = match self.u8()? {
                0 => PcPassCbvWordKind::Constants,
                1 => PcPassCbvWordKind::Other(self.u32()?),
                x => return Err(PcCacheError::InvalidEnum("PcPassCbvWordKind", u32::from(x))),
            };
            Ok(PcPassCbvWordDesc { index, stage, slot, root_kind, dword: self.u32()? })
        }
        fn binding_source(&mut self) -> Result<PcBindingSourceDesc, PcCacheError> {
            Ok(match self.u8()? {
                0 => PcBindingSourceDesc::TableEntry {
                    table_slot: self.u8()?,
                    entry_idx: self.u16()?,
                    is_sampler: self.bool()?,
                },
                1 => PcBindingSourceDesc::TableEntryRawAlias { table_slot: self.u8()?, entry_idx: self.u16()? },
                2 => PcBindingSourceDesc::TableDynamicArray {
                    table_slot: self.u8()?,
                    base_entry: self.u16()?,
                    is_sampler: self.bool()?,
                },
                3 => PcBindingSourceDesc::RootDescriptor { slot: self.u8()?, is_uav: self.bool()? },
                4 => PcBindingSourceDesc::RtasView { table_slot: self.u8()?, table_dword: self.u32()? },
                5 => PcBindingSourceDesc::RtasInstances { table_slot: self.u8()?, table_dword: self.u32()? },
                6 => PcBindingSourceDesc::RtasPositionPool,
                7 => PcBindingSourceDesc::RtasDiagCounts,
                8 => {
                    let words = [self.u32()?, self.u32()?, self.u32()?, self.u32()?];
                    PcBindingSourceDesc::UnlistedImmediateSampler { words, comparison: self.bool()? }
                }
                9 => PcBindingSourceDesc::DemotedRootCbv { slot: self.u8()? },
                x => return Err(PcCacheError::InvalidEnum("PcBindingSourceDesc", u32::from(x))),
            })
        }
        fn identity(&mut self) -> Result<PcCacheIdentity, PcCacheError> {
            Ok(PcCacheIdentity {
                abi_version: self.u32()?,
                abi_digest: self.bytes32()?,
                root_blob_sha256: self.bytes32()?,
                link_hash: self.bytes32()?,
                sampler_policy_hash: self.bytes32()?,
                device_feature_policy: self.u64()?,
            })
        }
    }

    fn decode_family(v: u8) -> Result<PcPipelineFamily, PcCacheError> {
        match v {
            0 => Ok(PcPipelineFamily::Graphics),
            1 => Ok(PcPipelineFamily::Mesh),
            2 => Ok(PcPipelineFamily::Compute),
            3 => Ok(PcPipelineFamily::RayQuery),
            4 => Ok(PcPipelineFamily::RrHelper),
            x => Err(PcCacheError::InvalidEnum("PcPipelineFamily", u32::from(x))),
        }
    }
    fn decode_pc_stage(v: u8) -> Result<PcStage, PcCacheError> {
        match v {
            0 => Ok(PcStage::Vs),
            1 => Ok(PcStage::As),
            2 => Ok(PcStage::Ms),
            3 => Ok(PcStage::Ps),
            4 => Ok(PcStage::Cs),
            x => Err(PcCacheError::InvalidEnum("PcStage", u32::from(x))),
        }
    }
    fn decode_access(v: u8) -> Result<PcResourceAccess, PcCacheError> {
        match v {
            0 => Ok(PcResourceAccess::ReadOnly),
            1 => Ok(PcResourceAccess::ReadWrite),
            x => Err(PcCacheError::InvalidEnum("PcResourceAccess", u32::from(x))),
        }
    }
    fn decode_shape(v: u8) -> Result<PcResourceShape, PcCacheError> {
        match v {
            0 => Ok(PcResourceShape::BufferRaw),
            1 => Ok(PcResourceShape::BufferStructured),
            2 => Ok(PcResourceShape::BufferTyped),
            3 => Ok(PcResourceShape::Texture1D),
            4 => Ok(PcResourceShape::Texture1DArray),
            5 => Ok(PcResourceShape::Texture2D),
            6 => Ok(PcResourceShape::Texture2DArray),
            7 => Ok(PcResourceShape::Texture2DMS),
            8 => Ok(PcResourceShape::Texture3D),
            9 => Ok(PcResourceShape::TextureCube),
            10 => Ok(PcResourceShape::TextureCubeArray),
            11 => Ok(PcResourceShape::AccelerationStructure),
            12 => Ok(PcResourceShape::Sampler),
            13 => Ok(PcResourceShape::Texture2DMSArray),
            x => Err(PcCacheError::InvalidEnum("PcResourceShape", u32::from(x))),
        }
    }
    fn decode_comp(v: u8) -> Result<PcComponentType, PcCacheError> {
        match v {
            0 => Ok(PcComponentType::None),
            1 => Ok(PcComponentType::F32),
            2 => Ok(PcComponentType::F16),
            3 => Ok(PcComponentType::U32),
            4 => Ok(PcComponentType::I32),
            5 => Ok(PcComponentType::Unorm),
            6 => Ok(PcComponentType::Snorm),
            x => Err(PcCacheError::InvalidEnum("PcComponentType", u32::from(x))),
        }
    }
    fn decode_cbv_bank(v: u8) -> Result<PcCbvBank, PcCacheError> {
        PcCbvBank::ALL.get(usize::from(v)).copied()
            .ok_or(PcCacheError::InvalidEnum("PcCbvBank", u32::from(v)))
    }

    /// Encodes a [`PcCachedShader`] into a versioned `VPC6` binary payload.
    pub fn encode_pc_shader(s: &PcCachedShader) -> Vec<u8> {
        let mut out = PC_SHADER_MAGIC.to_vec();
        push_identity(&mut out, &s.identity);
        let stage_idx = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
        push_u32(&mut out, stage_idx);
        out.push(s.pc_stage as u8);
        out.push(s.family as u8);
        push_u32(&mut out, s.variant);
        push_u64(&mut out, s.shader_hash);
        push_u32(&mut out, s.dxil.len() as u32);
        out.extend_from_slice(&s.dxil);
        out.push(u8::from(s.uses_hdr_layer_cbv));
        out.push(u8::from(s.uses_rect_draw_cbv));
        out.push(u8::from(s.rect_mesh));
        match s.wave_size {
            Some(ws) => {
                out.push(1);
                push_u32(&mut out, ws);
            }
            None => out.push(0),
        }

        // PcPassLayout
        let l = &s.pass_layout;
        out.push(l.family as u8);
        push_u32(&mut out, l.variant);
        push_u32(&mut out, l.stages.len() as u32);
        for &st in &l.stages {
            out.push(st as u8);
        }
        push_u32(&mut out, l.bindings.len() as u32);
        for b in &l.bindings {
            push_u32(&mut out, b.key.semantic_id);
            push_u32(&mut out, b.key.producer_id);
            out.push(b.key.access as u8);
            out.push(b.key.shape as u8);
            out.push(b.key.comp_type as u8);
            out.push(b.key.comp_count);
            push_u32(&mut out, b.key.stride);
            out.push(u8::from(b.key.comparison));
            out.push(u8::from(b.key.statically_addressed));
            out.push(encode_meta_needs(b.key.metadata));
            push_u32(&mut out, b.key.array_element);
            push_u32(&mut out, b.stages.len() as u32);
            for &st in &b.stages {
                out.push(st as u8);
            }
            push_location(&mut out, b.location);
            push_metadata(&mut out, b.metadata);
        }
        push_u32(&mut out, l.array_ranges.len() as u32);
        for r in &l.array_ranges {
            push_u32(&mut out, r.producer.semantic_id);
            push_u32(&mut out, r.producer.producer_id);
            out.push(r.producer.access as u8);
            out.push(r.producer.shape as u8);
            out.push(r.producer.comp_type as u8);
            out.push(r.producer.comp_count);
            push_u32(&mut out, r.producer.stride);
            out.push(u8::from(r.producer.comparison));
            out.push(u8::from(r.producer.statically_addressed));
            out.push(encode_meta_needs(r.producer.metadata));
            push_u32(&mut out, r.stages.len() as u32);
            for &st in &r.stages {
                out.push(st as u8);
            }
            push_u32(&mut out, r.base.index);
            push_u32(&mut out, r.count);
            push_metadata(&mut out, r.metadata);
        }
        for span in &l.cbv_banks {
            out.push(span.bank as u8);
            push_u32(&mut out, span.byte_offset);
            push_u32(&mut out, span.byte_len);
            if let Some(p) = span.promotion {
                out.extend_from_slice(&[p.table_slot, p.stages]);
                out.extend_from_slice(&p.entry_idx.to_le_bytes());
                push_u32(&mut out, p.reach);
            }
        }
        push_u32(&mut out, l.access_flags.bits());
        out.push(l.inline_count);
        push_u32(&mut out, l.pass_id_block_dwords);
        push_u32(&mut out, l.pass_id_block_rows);
        out.push(u8::from(l.draw_record.is_some()));
        if let Some(record) = l.draw_record {
            push_u32(&mut out, record.stride_bytes);
            out.push(record.title_constant_slot);
            out.extend_from_slice(&record.inline_first_row.to_le_bytes());
            out.extend_from_slice(&record.inline_rows.to_le_bytes());
            push_u32(&mut out, l.inline_cbvs.len() as u32);
            for span in &l.inline_cbvs {
                out.push(span.table_slot);
                for word in [span.entry_idx, span.src_row, span.rows, span.dst_row] {
                    out.extend_from_slice(&word.to_le_bytes());
                }
                out.push(span.stages);
            }
        }
        for word in l.material.to_dwords() {
            push_u32(&mut out, word);
        }
        out.extend_from_slice(&l.link_hash);

        // StoreProvenance
        let sp = &s.store_provenance;
        out.extend_from_slice(&sp.store_flags.to_le_bytes());
        out.push(u8::from(sp.accesses_resources));
        push_u32(&mut out, sp.written_table_uavs.len() as u32);
        for &(slot, offset, kind) in &sp.written_table_uavs {
            out.push(slot);
            push_u32(&mut out, offset);
            out.push(kind as u8);
        }
        push_compiler_sources(&mut out, s);
        out.push(s.static_views.len() as u8);
        for view in &s.static_views {
            out.push(view.slot | (u8::from(view.raw) << 7));
            push_u32(&mut out, view.semantic_id);
        }
        for read in s.bank_reads {
            push_u32(&mut out, read.fixed_bank_end);
            out.push(u8::from(read.has_dynamic_bank_load));
        }
        push_u32(&mut out, s.constant_reads.len() as u32);
        for &(slot, dword, end, computed) in &s.constant_reads {
            out.push(slot);
            push_u32(&mut out, dword);
            push_u32(&mut out, end);
            push_u32(&mut out, computed);
        }
        push_u32(&mut out, s.keyed_constant_reads.len() as u32);
        for &(source, end, computed) in &s.keyed_constant_reads {
            match source {
                PcConstantSource::DemotedRoot { slot } => out.extend_from_slice(&[0, slot]),
                PcConstantSource::IndexedTable { table_slot, base_entry } => {
                    out.extend_from_slice(&[1, table_slot]);
                    out.extend_from_slice(&base_entry.to_le_bytes());
                }
            }
            push_u32(&mut out, end);
            push_u32(&mut out, computed);
        }
        push_u32(&mut out, s.raw_srv_min.len() as u32);
        for &(semantic, end) in &s.raw_srv_min {
            push_u32(&mut out, semantic);
            push_u32(&mut out, end);
        }
        push_u32(&mut out, s.raw_srv_zero_tail.len() as u32);
        for &semantic in &s.raw_srv_zero_tail {
            push_u32(&mut out, semantic);
        }
        out
    }

    fn push_compiler_sources(out: &mut Vec<u8>, s: &PcCachedShader) {
        for source in &s.cbv_bank_sources {
            match *source {
                PcCbvBankSource::Unused => out.push(0),
                PcCbvBankSource::PassUserData => out.push(1),
                PcCbvBankSource::RootCbv { slot } => out.extend_from_slice(&[2, slot]),
                PcCbvBankSource::TableCbv { table_slot, entry_idx } => {
                    out.extend_from_slice(&[3, table_slot]);
                    out.extend_from_slice(&entry_idx.to_le_bytes());
                }
            }
        }
        push_u32(out, s.pass_cbv_words.len() as u32);
        for w in &s.pass_cbv_words {
            push_u32(out, w.index);
            out.extend_from_slice(&[w.stage as u8, w.slot]);
            match w.root_kind {
                PcPassCbvWordKind::Constants => out.push(0),
                PcPassCbvWordKind::Other(code) => {
                    out.push(1);
                    push_u32(out, code);
                }
            }
            push_u32(out, w.dword);
        }
        push_u32(out, s.binding_sources.len() as u32);
        for (id, source) in &s.binding_sources {
            push_u32(out, *id);
            match *source {
                PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler } => {
                    out.extend_from_slice(&[0, table_slot]);
                    out.extend_from_slice(&entry_idx.to_le_bytes());
                    out.push(u8::from(is_sampler));
                }
                PcBindingSourceDesc::TableEntryRawAlias { table_slot, entry_idx } => {
                    out.extend_from_slice(&[1, table_slot]);
                    out.extend_from_slice(&entry_idx.to_le_bytes());
                }
                PcBindingSourceDesc::TableDynamicArray { table_slot, base_entry, is_sampler } => {
                    out.extend_from_slice(&[2, table_slot]);
                    out.extend_from_slice(&base_entry.to_le_bytes());
                    out.push(u8::from(is_sampler));
                }
                PcBindingSourceDesc::RootDescriptor { slot, is_uav } => out.extend_from_slice(&[3, slot, u8::from(is_uav)]),
                PcBindingSourceDesc::RtasView { table_slot, table_dword } => {
                    out.extend_from_slice(&[4, table_slot]);
                    push_u32(out, table_dword);
                }
                PcBindingSourceDesc::RtasInstances { table_slot, table_dword } => {
                    out.extend_from_slice(&[5, table_slot]);
                    push_u32(out, table_dword);
                }
                PcBindingSourceDesc::RtasPositionPool => out.push(6),
                PcBindingSourceDesc::RtasDiagCounts => out.push(7),
                PcBindingSourceDesc::UnlistedImmediateSampler { words, comparison } => {
                    out.push(8);
                    for word in words {
                        push_u32(out, word);
                    }
                    out.push(u8::from(comparison));
                }
                PcBindingSourceDesc::DemotedRootCbv { slot } => out.extend_from_slice(&[9, slot]),
            }
        }
    }

    /// Decodes and strictly validates a `VPC6` PC shader payload.
    /// Rejects legacy `VSH4`/`VSH3` payloads, ABI/digest/root/link/sampler/feature mismatches,
    /// invalid `PcPassLayout` bounds, and any DXIL failing `verify_pc_dxil_bindings_abi`.
    pub fn decode_pc_shader(
        bytes: &[u8],
        expected: Option<&PcCacheIdentity>,
    ) -> Result<PcCachedShader, PcCacheError> {
        let mut r = PcReader(bytes);
        let magic: [u8; 4] = r.take(4)?.try_into().unwrap();
        if &magic == MAGIC || &magic == b"VSH3" {
            return Err(PcCacheError::LegacyFormatRejected);
        }
        if &magic != PC_SHADER_MAGIC {
            return Err(PcCacheError::InvalidMagic(magic));
        }

        let identity = r.identity()?;
        identity.validate_against_runtime()?;
        if let Some(exp) = expected {
            if identity.link_hash != exp.link_hash {
                return Err(PcCacheError::LinkHashMismatch);
            }
            if identity.sampler_policy_hash != exp.sampler_policy_hash {
                return Err(PcCacheError::SamplerPolicyMismatch);
            }
            if identity.device_feature_policy != exp.device_feature_policy {
                return Err(PcCacheError::DeviceFeaturePolicyMismatch);
            }
        }

        let stage_idx = r.u32()? as usize;
        let stage = *STAGES
            .get(stage_idx)
            .ok_or(PcCacheError::InvalidEnum("HwStage", stage_idx as u32))?;
        let pc_stage = decode_pc_stage(r.u8()?)?;
        let family = decode_family(r.u8()?)?;
        let variant = r.u32()?;
        let shader_hash = r.u64()?;
        let dxil = r.vec()?;
        let uses_hdr_layer_cbv = r.bool()?;
        let uses_rect_draw_cbv = r.bool()?;
        let rect_mesh = r.bool()?;
        let wave_size = if r.bool()? { Some(r.u32()?) } else { None };

        // PcPassLayout
        let layout_family = decode_family(r.u8()?)?;
        let layout_variant = r.u32()?;
        let n_stages = r.u32()? as usize;
        if !(1..=8).contains(&n_stages) {
            return Err(PcCacheError::InvalidLayout("invalid stage count".into()));
        }
        let mut stages = Vec::with_capacity(n_stages.min(8));
        for _ in 0..n_stages {
            stages.push(decode_pc_stage(r.u8()?)?);
        }
        let n_bindings = r.u32()? as usize;
        if n_bindings > 2 * 16_384 + PC_INLINE_ID_SLOTS {
            return Err(PcCacheError::InvalidLayout("invalid binding count".into()));
        }
        let mut bindings = Vec::with_capacity(n_bindings.min(256));
        for _ in 0..n_bindings {
            let semantic_id = r.u32()?;
            let producer_id = r.u32()?;
            let access = decode_access(r.u8()?)?;
            let shape = decode_shape(r.u8()?)?;
            let comp_type = decode_comp(r.u8()?)?;
            let comp_count = r.u8()?;
            let stride = r.u32()?;
            let comparison = r.bool()?;
            let statically_addressed = r.bool()?;
            let metadata_needs = decode_meta_needs(r.u8()?)?;
            let array_element = r.u32()?;
            let nb_stages = r.u32()? as usize;
            let mut b_stages = Vec::with_capacity(nb_stages.min(8));
            for _ in 0..nb_stages {
                b_stages.push(decode_pc_stage(r.u8()?)?);
            }
            let location = r.location()?;
            let metadata = r.metadata()?;
            bindings.push(PcPassBinding {
                key: PcSharedProducerKey {
                    semantic_id,
                    producer_id,
                    access,
                    shape,
                    comp_type,
                    comp_count,
                    stride,
                    comparison,
                    statically_addressed,
                    metadata: metadata_needs,
                    array_element,
                },
                stages: b_stages,
                location,
                metadata,
            });
        }
        let n_ranges = r.u32()? as usize;
        let mut array_ranges = Vec::with_capacity(n_ranges.min(64));
        for _ in 0..n_ranges {
            let semantic_id = r.u32()?;
            let producer_id = r.u32()?;
            let access = decode_access(r.u8()?)?;
            let shape = decode_shape(r.u8()?)?;
            let comp_type = decode_comp(r.u8()?)?;
            let comp_count = r.u8()?;
            let stride = r.u32()?;
            let comparison = r.bool()?;
            let statically_addressed = r.bool()?;
            let metadata_needs = decode_meta_needs(r.u8()?)?;
            let nr_stages = r.u32()? as usize;
            let mut r_stages = Vec::with_capacity(nr_stages.min(8));
            for _ in 0..nr_stages {
                r_stages.push(decode_pc_stage(r.u8()?)?);
            }
            let base_idx = r.u32()?;
            let base = PcPassBlockAddr::from_index(base_idx)
                .map_err(|e| PcCacheError::InvalidLayout(format!("{e:?}")))?;
            let count = r.u32()?;
            let metadata = r.metadata()?;
            array_ranges.push(PcArrayBindingRange {
                producer: PcArrayProducerKey {
                    semantic_id,
                    producer_id,
                    access,
                    shape,
                    comp_type,
                    comp_count,
                    stride,
                    comparison,
                    statically_addressed,
                    metadata: metadata_needs,
                },
                stages: r_stages,
                base,
                count,
                metadata,
            });
        }
        let mut cbv_banks = larp_shader_abi::pc::empty_cbv_banks();
        for (slot_idx, dst) in cbv_banks.iter_mut().enumerate() {
            let bank = decode_cbv_bank(r.u8()?)?;
            if bank as usize != slot_idx {
                return Err(PcCacheError::InvalidLayout(format!(
                    "CBV bank order mismatch at {slot_idx}: got {bank:?}"
                )));
            }
            let byte_offset = r.u32()?;
            let byte_len = r.u32()?;
            *dst = PcCbvBankSpan::new(bank, byte_offset, byte_len)
                .map_err(|e| PcCacheError::InvalidLayout(format!("{e:?}")))?;
            if slot_idx >= PcCbvBank::FIRST_PROMO && dst.is_used() {
                dst.promotion = Some(larp_shader_abi::pc::PcPromotion {
                    table_slot: r.u8()?, stages: r.u8()?, entry_idx: r.u16()?, reach: r.u32()?,
                });
                dst.validate().map_err(|e| PcCacheError::InvalidLayout(format!("{e:?}")))?;
            }
        }
        let access_bits = r.u32()?;
        let access_flags = PcAccessFlags::from_bits(access_bits)
            .map_err(|e| PcCacheError::InvalidLayout(format!("{e:?}")))?;
        let access_summary = PcPassAccessSummary::from_flags(access_flags);
        let inline_count = r.u8()?;
        if usize::from(inline_count) > PC_INLINE_ID_SLOTS {
            return Err(PcCacheError::InvalidLayout(format!(
                "inline_count {inline_count} > {PC_INLINE_ID_SLOTS}"
            )));
        }
        let pass_id_block_dwords = r.u32()?;
        let pass_id_block_rows = r.u32()?;
        if pass_id_block_rows > PC_PASS_ID_BLOCK_MAX_ROWS {
            return Err(PcCacheError::InvalidLayout(format!(
                "pass_id_block_rows {pass_id_block_rows} > {PC_PASS_ID_BLOCK_MAX_ROWS}"
            )));
        }
        use larp_shader_abi::pc::{PcDrawRecord, PcInlineCbv, PC_DRAW_RECORD_MAX_BYTES, PC_DRAW_RECORD_TITLE_DWORDS};
        let mut inline_cbvs = Vec::new();
        let draw_record = match (layout_family == PcPipelineFamily::Mesh, r.u8()?) {
            (false, 0) => None,
            (true, 1) if pass_id_block_dwords >= PC_DRAW_RECORD_TITLE_DWORDS => {
                let record = PcDrawRecord {
                    stride_bytes: r.u32()?, title_constant_slot: r.u8()?,
                    inline_first_row: r.u16()?, inline_rows: r.u16()?,
                };
                if record.stride_bytes != 16 * pass_id_block_rows {
                    return Err(PcCacheError::InvalidLayout("invalid mesh record stride".into()));
                }
                let count = r.u32()?;
                if count > PC_DRAW_RECORD_MAX_BYTES / 16 {
                    return Err(PcCacheError::InvalidLayout("inlined constant span count".into()));
                }
                inline_cbvs.reserve_exact(count as usize);
                for _ in 0..count {
                    inline_cbvs.push(PcInlineCbv {
                        table_slot: r.u8()?, entry_idx: r.u16()?, src_row: r.u16()?,
                        rows: r.u16()?, dst_row: r.u16()?, stages: r.u8()?,
                    });
                }
                Some(record)
            }
            _ => return Err(PcCacheError::InvalidLayout("invalid mesh record".into())),
        };
        let (version, payload_dwords, reserved) = (r.u32()?, r.u32()?, r.u32()?);
        if version != 0 || reserved != 0 || payload_dwords > 16_384 - PcMaterialHeader::DWORDS {
            return Err(PcCacheError::InvalidLayout("invalid material header".into()));
        }
        let material = PcMaterialHeader { version, payload_dwords: payload_dwords as u16, reserved };
        use std::collections::BTreeSet;
        let inline_limit = match layout_family {
            PcPipelineFamily::Compute => larp_shader_abi::pc::PC_INLINE_COMPUTE_ID_SLOTS,
            _ => PC_INLINE_ID_SLOTS,
        };
        if usize::from(inline_count) > inline_limit || pass_id_block_dwords.div_ceil(4) != pass_id_block_rows {
            return Err(PcCacheError::InvalidLayout("invalid PC binding plane size".into()));
        }
        let mut occupied = BTreeSet::new();
        for binding in &bindings {
            let meta = binding.metadata;
            let actual = PcBindingMetadataNeeds {
                byte_length: meta.byte_length.is_some(),
                stride: meta.stride.is_some(),
                raw_bias: meta.raw_bias.is_some(),
                validity_word: meta.validity_word.is_some(),
            };
            if actual != binding.key.metadata {
                return Err(PcCacheError::InvalidLayout("binding metadata disagrees with its producer".into()));
            }
            let fields = [
                Some(binding.location), meta.raw_bias, meta.byte_length,
                meta.stride.map(PcBindingLocation::PassIdBlock),
                meta.validity_word.map(PcBindingLocation::PassIdBlock),
            ];
            for (field, at) in fields.into_iter().enumerate().filter_map(|(field, at)| Some((field, at?))) {
                let fits = match at {
                    PcBindingLocation::InlineRoot { dword } => dword < inline_count
                        && (field == 0 || layout_family == PcPipelineFamily::Compute && field <= 2)
                        && (draw_record.is_none() || actual == PcBindingMetadataNeeds::NONE),
                    PcBindingLocation::PassIdBlock(addr) => addr.index < pass_id_block_dwords
                        && (draw_record.is_none() || addr.index >= PC_DRAW_RECORD_TITLE_DWORDS),
                    PcBindingLocation::MaterialRow { dword } =>
                        (PcMaterialHeader::DWORDS..material.total_dwords()).contains(&dword),
                };
                if !fits || !occupied.insert(at) {
                    return Err(PcCacheError::InvalidLayout(format!("invalid or duplicate binding word {at:?}")));
                }
            }
        }
        let mut covered = BTreeSet::new();
        for range in &array_ranges {
            if range.count <= 1 || range.count > pass_id_block_dwords {
                return Err(PcCacheError::InvalidLayout("invalid indexed binding count".into()));
            }
            for element in 0..range.count {
                let expected = range.element_addr(element).map(PcBindingLocation::PassIdBlock)
                    .zip(range.element_metadata(element));
                if !expected.is_some_and(|(id, words)| {
                    covered.insert(id) && bindings.iter().any(|binding|
                        binding.location == id && binding.metadata == words
                            && binding.key == range.producer.with_element(element))
                }) {
                    return Err(PcCacheError::InvalidLayout("indexed range disagrees with its bindings".into()));
                }
            }
        }
        let link_hash = r.bytes32()?;
        if link_hash != identity.link_hash {
            return Err(PcCacheError::LinkHashMismatch);
        }

        // StoreProvenance
        let store_flags = u16::from_le_bytes(r.take(2)?.try_into().unwrap());
        if store_flags & !StoreProvenance::ALL_FLAGS != 0 {
            return Err(PcCacheError::InvalidEnum("StoreProvenanceFlags", u32::from(store_flags)));
        }
        let accesses_resources = r.bool()?;
        let n_uavs = r.u32()? as usize;
        let mut written_table_uavs = Vec::with_capacity(n_uavs.min(64));
        for _ in 0..n_uavs {
            let slot = r.u8()?;
            let offset = r.u32()?;
            let kind = match r.u8()? {
                0 => StoreKind::Buffer,
                1 => StoreKind::Image,
                x => return Err(PcCacheError::InvalidEnum("StoreKind", u32::from(x))),
            };
            written_table_uavs.push((slot, offset, kind));
        }
        let mut cbv_bank_sources = [PcCbvBankSource::Unused; PcCbvBank::COUNT];
        for source in &mut cbv_bank_sources {
            *source = r.cbv_bank_source()?;
        }
        let n_words = r.u32()? as usize;
        let mut pass_cbv_words = Vec::with_capacity(n_words.min(256));
        for _ in 0..n_words {
            pass_cbv_words.push(r.pass_cbv_word()?);
        }
        if pass_cbv_words.windows(2).any(|pair| pair[0].index >= pair[1].index) {
            return Err(PcCacheError::InvalidLayout("b2 pass CBV words not strictly ordered by index".to_owned()));
        }
        let n_sources = r.u32()? as usize;
        let mut binding_sources = Vec::with_capacity(n_sources.min(256));
        for _ in 0..n_sources {
            binding_sources.push((r.u32()?, r.binding_source()?));
        }
        if binding_sources.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(PcCacheError::InvalidLayout("binding sources not strictly ordered by semantic id".to_owned()));
        }
        let count = r.u8()? as usize;
        if count > larp_shader_abi::pc::PC_STATIC_VIEW_COUNT {
            return Err(PcCacheError::InvalidLayout("static descriptor count".into()));
        }
        let static_views = (0..count).map(|_| {
            let tag = r.u8()?;
            Ok(larp_shader_abi::pc::PcStaticView { slot: tag & 0x7f, raw: tag & 0x80 != 0, semantic_id: r.u32()? })
        }).collect::<Result<Vec<_>, PcCacheError>>()?;
        let mut bank_reads = [larp_shader_abi::pc::PcBankRead::default(); PcCbvBank::COUNT];
        for read in &mut bank_reads {
            read.fixed_bank_end = r.u32()?;
            read.has_dynamic_bank_load = match r.u8()? {
                0 => false,
                1 => true,
                _ => return Err(PcCacheError::InvalidLayout("invalid dynamic bank load flag".into())),
            };
        }
        let count = r.u32()? as usize;
        if count > 16_384 || count > r.0.len() / 13 {
            return Err(PcCacheError::InvalidLayout("fixed constant footprint count".into()));
        }
        let mut constant_reads = Vec::with_capacity(count);
        for _ in 0..count {
            constant_reads.push((r.u8()?, r.u32()?, r.u32()?, r.u32()?));
        }
        let count = r.u32()? as usize;
        if count > 16_384 || count > r.0.len() / 10 {
            return Err(PcCacheError::InvalidLayout("keyed constant footprint count".into()));
        }
        let mut keyed_constant_reads = Vec::with_capacity(count);
        for _ in 0..count {
            let source = match r.u8()? {
                0 => PcConstantSource::DemotedRoot { slot: r.u8()? },
                1 => PcConstantSource::IndexedTable { table_slot: r.u8()?, base_entry: r.u16()? },
                x => return Err(PcCacheError::InvalidEnum("PcConstantSource", u32::from(x))),
            };
            keyed_constant_reads.push((source, r.u32()?, r.u32()?));
        }
        if constant_reads.windows(2).any(|p| (p[0].0, p[0].1) >= (p[1].0, p[1].1))
            || keyed_constant_reads.windows(2).any(|p| p[0].0 >= p[1].0)
        {
            return Err(PcCacheError::InvalidLayout("constant footprints are not strictly ordered".into()));
        }
        let count = r.u32()? as usize;
        if count > bindings.len() || count > r.0.len() / 8 {
            return Err(PcCacheError::InvalidLayout("raw SRV footprint count".into()));
        }
        let mut raw_srv_min = Vec::with_capacity(count);
        for _ in 0..count {
            raw_srv_min.push((r.u32()?, r.u32()?));
        }
        if raw_srv_min.windows(2).any(|p| p[0].0 >= p[1].0)
            || raw_srv_min.iter().any(|&(_, end)| end == 0 || !end.is_multiple_of(4))
        {
            return Err(PcCacheError::InvalidLayout("invalid raw SRV footprints".into()));
        }
        let count = r.u32()? as usize;
        if count > bindings.len() || count > r.0.len() / 4 {
            return Err(PcCacheError::InvalidLayout("Z1 table count".into()));
        }
        let raw_srv_zero_tail = (0..count).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
        if raw_srv_zero_tail.windows(2).any(|p| p[0] >= p[1]) {
            return Err(PcCacheError::InvalidLayout("Z1 tables are not strictly ordered".into()));
        }
        if !r.0.is_empty() {
            return Err(PcCacheError::TrailingBytes);
        }

        // Fail closed on any DXIL violating the universal 47-DWORD PC root (e.g. legacy space1..=4).
        let audit = verify_pc_dxil_bindings_abi(&dxil).map_err(PcCacheError::InvalidPcDxil)?;
        audit.check_static_views(shader_hash, &static_views).map_err(PcCacheError::InvalidPcDxil)?;
        if audit.uses_hdr_layer_cbv != uses_hdr_layer_cbv
            || audit.uses_rect_draw_cbv != uses_rect_draw_cbv
        {
            return Err(PcCacheError::InvalidPcDxil(
                "cached HDR/rect flag disagrees with PSV0 DXIL bindings".to_owned(),
            ));
        }

        let pass_layout = PcPassLayout {
            family: layout_family,
            variant: layout_variant,
            stages,
            bindings,
            array_ranges,
            cbv_banks,
            access_flags,
            access_summary,
            inline_count,
            pass_id_block_dwords,
            pass_id_block_rows,
            draw_record,
            inline_cbvs,
            material,
            link_hash,
        };
        pass_layout.validate_inline_cbvs()
            .map_err(|e| PcCacheError::InvalidLayout(e.to_string()))?;

        if pass_layout.recompute_link_hash() != identity.link_hash {
            return Err(PcCacheError::LinkHashMismatch);
        }
        audit.check_promotions(&pass_layout, pc_stage, &cbv_bank_sources)
            .map_err(PcCacheError::InvalidPcDxil)?;

        Ok(PcCachedShader {
            identity,
            stage,
            pc_stage,
            family,
            variant,
            shader_hash,
            dxil,
            pass_layout,
            uses_hdr_layer_cbv,
            uses_rect_draw_cbv,
            rect_mesh,
            wave_size,
            store_provenance: StoreProvenance {
                store_flags,
                accesses_resources,
                written_table_uavs,
            },
            cbv_bank_sources,
            pass_cbv_words,
            binding_sources,
            static_views,
            bank_reads,
            constant_reads,
            keyed_constant_reads,
            raw_srv_min,
            raw_srv_zero_tail,
        })
    }

    /// Seals a [`PcCachedShader`] under `key` with domain-separated BLAKE3 authentication.
    pub fn seal_pc(key: &CacheKey, shader: &PcCachedShader) -> Vec<u8> {
        let payload = encode_pc_shader(shader);
        let tag = tag_for(PC_RECORD_TAG_DOMAIN, key, &payload);
        [&tag.as_bytes()[..], &payload].concat()
    }

    /// Authenticates and decodes a sealed PC shader record.
    pub fn unseal_pc(
        key: &CacheKey,
        record: &[u8],
        expected: Option<&PcCacheIdentity>,
    ) -> Result<PcCachedShader, PcCacheError> {
        let payload = check_tag(PC_RECORD_TAG_DOMAIN, key, record)?;
        decode_pc_shader(payload, expected)
    }

    /// Encodes and seals a `PCA6` pack alias pointing from `alias_key` to `target_key`.
    pub fn seal_pc_alias(
        alias_key: &CacheKey,
        target_key: &CacheKey,
        identity: &PcCacheIdentity,
    ) -> Vec<u8> {
        let mut payload = PC_ALIAS_MAGIC.to_vec();
        push_identity(&mut payload, identity);
        payload.extend_from_slice(target_key.as_bytes());
        let tag = tag_for(PC_ALIAS_TAG_DOMAIN, alias_key, &payload);
        [&tag.as_bytes()[..], &payload].concat()
    }

    /// Decodes a `PCA6` pack alias payload, rejecting legacy `v0.8.2` aliases or identity drift.
    pub fn parse_pc_alias(
        alias_key: &CacheKey,
        record: &[u8],
        expected: &PcCacheIdentity,
    ) -> Result<CacheKey, PcCacheError> {
        let payload = check_tag(PC_ALIAS_TAG_DOMAIN, alias_key, record)?;
        let mut r = PcReader(payload);
        let magic: [u8; 4] = r.take(4)?.try_into().unwrap();
        if &magic != PC_ALIAS_MAGIC {
            return Err(PcCacheError::LegacyFormatRejected);
        }
        let id = r.identity()?;
        id.validate_against_runtime()?;
        if id.link_hash != expected.link_hash {
            return Err(PcCacheError::LinkHashMismatch);
        }
        if id.sampler_policy_hash != expected.sampler_policy_hash {
            return Err(PcCacheError::SamplerPolicyMismatch);
        }
        if id.device_feature_policy != expected.device_feature_policy {
            return Err(PcCacheError::DeviceFeaturePolicyMismatch);
        }
        let target = r.bytes32()?;
        if !r.0.is_empty() {
            return Err(PcCacheError::TrailingBytes);
        }
        Ok(CacheKey::from_bytes(target))
    }

    #[cfg(test)]
    fn write_pc_bytes(cache: &Cache, tag: &'static str, input: &[u8], payload: &[u8]) {
        write_pc_checked(cache, tag, input, payload).unwrap();
    }

    /// Stores a PC shader and its `PCA6` pack alias in `cache`.
    pub fn store_pc_packed_in(
        cache: &Cache,
        container_hash: &[u8; 32],
        variant_tag: u32,
        shader: &PcCachedShader,
    ) -> Result<(CacheKey, CacheKey), PcCacheError> {
        shader.identity.validate_against_runtime()?;
        let _ = verify_pc_dxil_bindings_abi(&shader.dxil).map_err(PcCacheError::InvalidPcDxil)?;
        let input = pc_key_input(container_hash, variant_tag, &shader.identity);
        let target_key = pc_cache_key(container_hash, variant_tag, &shader.identity);
        let alias_key = pc_alias_key(container_hash, variant_tag, &shader.identity);
        let record = seal_pc(&target_key, shader);
        let alias_rec = seal_pc_alias(&alias_key, &target_key, &shader.identity);
        write_pc_checked(cache, PC_SHADER_WRITER, &input, &record)?;
        write_pc_checked(cache, PC_ALIAS_WRITER, &input, &alias_rec)?;
        Ok((alias_key, target_key))
    }

    /// Resolves a PC shader through its `PCA6` alias in `cache`, strictly refusing any legacy
    /// `v0.8.2` alias or legacy `VSH4` translation hidden behind a cache alias.
    pub fn lookup_pc_packed_in(
        cache: &Cache,
        container_hash: &[u8; 32],
        variant_tag: u32,
        expected: &PcCacheIdentity,
    ) -> Result<PcCachedShader, PcCacheError> {
        expected.validate_against_runtime()?;
        let alias_key = pc_alias_key(container_hash, variant_tag, expected);
        let alias_bytes = cache.get_bytes(&alias_key).ok_or(PcCacheError::AliasMissing)?;
        let target_key = parse_pc_alias(&alias_key, &alias_bytes, expected)?;
        let record = cache
            .get_bytes(&target_key)
            .ok_or(PcCacheError::TranslationMissing)?;
        unseal_pc(&target_key, &record, Some(expected))
    }

    pub const PC_LINK_MAGIC: &[u8; 4] = b"PCL9";
    const PC_LINK_TAG_DOMAIN: &[u8] = b"larp-shader-cache-pc-link-v3";
    const PC_LINK_WRITER: &str = "larp-pc-link-v3";
    const PC_SHADER_WRITER: &str = "larp-pc-shader-v3";
    const PC_ALIAS_WRITER: &str = "larp-pc-alias-v3";
    pub const PC_PACK_MESH_TIER: u32 = 10;
    const PC_STRIP_RAW_BITS: u32 = 0x7fff_ffff;
    const PC_RR_KEEP_BITS: u16 = 0x0fff;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum PcVariant {
        Stock,
        Quad,
        RectMesh,
        RectExpand,
        RectListExpand,
        RectExpandVertexBuffer,
        RectMeshQuad,
        RrRaw { keep: u16 },
        RrHashed,
        RrDistantCurrent,
        RrStrip { weight_bits: u32 },
    }

    impl PcVariant {
        pub const fn tag(self) -> u32 {
            match self {
                Self::Stock => 0,
                Self::Quad => 1,
                Self::RectMesh => 2,
                Self::RectExpand => 3,
                Self::RectListExpand => 4,
                Self::RectExpandVertexBuffer => 5,
                Self::RectMeshQuad => 6,
                Self::RrRaw { keep } => 0x0001_0000 | keep as u32,
                Self::RrHashed => 0x0002_0000,
                Self::RrDistantCurrent => 0x0003_0000,
                Self::RrStrip { weight_bits } => 0x8000_0000 | (weight_bits & PC_STRIP_RAW_BITS),
            }
        }

        pub const fn layout_tag(self) -> u32 {
            match self {
                Self::RrRaw { .. } | Self::RrHashed | Self::RrDistantCurrent | Self::RrStrip { .. } => self.tag(),
                Self::Stock
                | Self::Quad
                | Self::RectMesh
                | Self::RectExpand
                | Self::RectListExpand
                | Self::RectExpandVertexBuffer
                | Self::RectMeshQuad => 0,
            }
        }

        /// The pass family a pipeline of `family` is keyed under for this variant: a rectangle
        /// list completed in a mesh shader links as a `Mesh` pass.
        pub const fn keyed_family(self, family: PcPipelineFamily) -> PcPipelineFamily {
            match self {
                Self::RectMesh | Self::RectMeshQuad => PcPipelineFamily::Mesh,
                _ => family,
            }
        }

        /// The variant holding the quad-masked pixel stage a pipeline of this variant links with.
        pub const fn quad_masked(self) -> Option<Self> {
            match self {
                Self::Stock | Self::RectExpand | Self::RectListExpand | Self::RectExpandVertexBuffer => Some(Self::Quad),
                Self::RectMesh => Some(Self::RectMeshQuad),
                Self::Quad | Self::RectMeshQuad | Self::RrRaw { .. } | Self::RrHashed | Self::RrDistantCurrent
                | Self::RrStrip { .. } => None,
            }
        }

        /// The variant a quad-masked one is made from, whose first stage it draws with.
        pub const fn quad_source(self) -> Option<Self> {
            match self {
                Self::Quad => Some(Self::Stock),
                Self::RectMeshQuad => Some(Self::RectMesh),
                _ => None,
            }
        }

        /// The raw-sibling variant `program` is keyed under for `keep`: only the cull program's
        /// translation reads the keep mask, so every other program keys a single sibling.
        pub const fn rr_raw(program: u64, keep: u16) -> Self {
            let keep = if program == larp_shader_abi::emit::rr::RR_RAW_CULL { keep & PC_RR_KEEP_BITS } else { 0 };
            Self::RrRaw { keep }
        }

        /// Prepares a distinct cache variant so the resolve cut can toggle noise live.
        pub fn rr_hashed(program: u64) -> Option<Self> {
            static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            larp_shader_abi::emit::rr::reflection_noise_slot(program)?;
            ENABLED.get_or_init(|| std::env::var("LARP_RR_HASHED_RAYS").as_deref() != Ok("0"))
                .then_some(Self::RrHashed)
        }

        pub fn rr_strip(blend: larp_shader_abi::emit::RrRtBlend) -> Option<Self> {
            use larp_shader_abi::emit::RrRtBlend;
            match blend {
                RrRtBlend::Off => None,
                RrRtBlend::Strip(cap) => Some(Self::RrStrip { weight_bits: cap.to_bits() & PC_STRIP_RAW_BITS }),
                RrRtBlend::Raw => Some(Self::RrStrip { weight_bits: PC_STRIP_RAW_BITS }),
            }
        }

        pub fn rr_blend(self) -> Option<larp_shader_abi::emit::RrRtBlend> {
            use larp_shader_abi::emit::RrRtBlend;
            match self {
                Self::RrStrip { weight_bits: PC_STRIP_RAW_BITS } => Some(RrRtBlend::Raw),
                Self::RrStrip { weight_bits } => Some(RrRtBlend::Strip(f32::from_bits(weight_bits))),
                _ => None,
            }
        }

        pub const fn name(self) -> &'static str {
            match self {
                Self::Stock => "pc",
                Self::Quad => "pc_quad",
                Self::RectMesh => "pc_rect_mesh",
                Self::RectExpand => "pc_rect_expand",
                Self::RectListExpand => "pc_rect_list_expand",
                Self::RectExpandVertexBuffer => "pc_rect_expand_vb",
                Self::RectMeshQuad => "pc_rect_mesh_quad",
                Self::RrRaw { .. } => "pc_rr_raw",
                Self::RrHashed => "pc_rr_hashed",
                Self::RrDistantCurrent => "pc_rr_distant_current",
                Self::RrStrip { .. } => "pc_rr_strip",
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    pub struct PcPassKey {
        pub family: PcPipelineFamily,
        pub stage_hashes: Vec<[u8; 32]>,
        pub variant: PcVariant,
    }

    impl PcPassKey {
        pub fn new(family: PcPipelineFamily, stage_hashes: Vec<[u8; 32]>, variant: PcVariant) -> Self {
            Self { family, stage_hashes, variant }
        }

        pub fn of_containers(family: PcPipelineFamily, containers: &[&[u8]], variant: PcVariant) -> Self {
            let hashes = containers.iter().map(|c| *blake3::hash(c).as_bytes()).collect();
            Self::new(family, hashes, variant)
        }

        /// The key the `variant` pass of a `family` pipeline of these stage containers is looked up by.
        pub fn for_pass(family: PcPipelineFamily, containers: &[&[u8]], variant: PcVariant) -> Self {
            Self::of_containers(variant.keyed_family(family), containers, variant)
        }

        pub fn digest(&self) -> [u8; 32] {
            let _ = crate::hdr::hdr_enabled();
            self.digest_with(larp_shader_abi::emit::hdr_join::settings())
        }

        fn digest_with(&self, join: larp_shader_abi::emit::hdr_join::Settings) -> [u8; 32] {
            let mut h = blake3::Hasher::new();
            h.update(b"larp-pc-pass-v3\0");
            h.update(&[self.family as u8]);
            h.update(&(self.stage_hashes.len() as u32).to_le_bytes());
            for hash in &self.stage_hashes {
                h.update(hash);
                let program = u64::from_be_bytes(std::array::from_fn(|at| hash[at]));
                if let Some(tag) = larp_shader_abi::emit::hdr_join::tag(program, join) {
                    h.update(&tag.to_le_bytes());
                }
            }
            h.update(&self.variant.tag().to_le_bytes());
            *h.finalize().as_bytes()
        }

        pub fn stage_key(&self, index: usize) -> [u8; 32] {
            let mut h = blake3::Hasher::new();
            h.update(b"larp-pc-pass-stage-v3\0");
            h.update(&self.digest());
            h.update(&(index as u32).to_le_bytes());
            h.update(&self.stage_hashes[index]);
            *h.finalize().as_bytes()
        }

        pub fn with_variant(&self, variant: PcVariant) -> Self {
            Self { variant, ..self.clone() }
        }
    }

    pub fn feature_policy(mesh_shader_tier: u32) -> u64 {
        use crate::pipeline::pc_root::{PC_MIN_D3D_SHADER_MODEL, PC_MIN_RESOURCE_BINDING_TIER, PcDeviceCaps};
        use larp_shader_abi::pc::{PC_SAMPLER_HEAP_CAPACITY, PC_VIEW_HEAP_CAPACITY};
        let caps = PcDeviceCaps {
            highest_shader_model: PC_MIN_D3D_SHADER_MODEL,
            resource_binding_tier: PC_MIN_RESOURCE_BINDING_TIER,
            cbv_srv_uav_heap_directly_indexed: true,
            sampler_heap_directly_indexed: true,
            max_cbv_srv_uav_heap_descriptors: PC_VIEW_HEAP_CAPACITY,
            max_sampler_heap_descriptors: PC_SAMPLER_HEAP_CAPACITY,
            mesh_shader_tier: if mesh_shader_tier >= PC_PACK_MESH_TIER { PC_PACK_MESH_TIER } else { 0 },
        };
        caps.feature_policy_bits(
            larp_shader::emit::sites::nvapi_op98(),
            larp_shader::emit::host_native_16bit(),
            larp_shader::emit::host_uses_wave32(),
        )
    }

    pub fn pack_feature_policy() -> u64 {
        feature_policy(PC_PACK_MESH_TIER)
    }

    pub fn live_policies(mesh_shaders: bool, qualify_ray_tracing: impl FnOnce()) -> ([u8; 32], u64) {
        qualify_ray_tracing();
        let tier = if mesh_shaders { PC_PACK_MESH_TIER } else { 0 };
        (pack_sampler_policy(), feature_policy(tier))
    }

    fn settle_translation_hooks() -> Result<(), String> {
        let [asked, settled] = crate::hdr::composite_hooks();
        if asked != settled {
            return Err(format!("composite hooks settled as {settled:?}, this start asks for {asked:?}"));
        }
        let [asked, settled] = crate::pipeline::cs_canon::latched_cs_bank0();
        if asked != settled {
            return Err(format!("compute bank 0 settled as {settled:?}, this start asks for {asked:?}"));
        }
        Ok(())
    }

    /// The sampler policy a pack baked for this process's `LARP_ANISO_16` setting is keyed under.
    pub fn pack_sampler_policy() -> [u8; 32] {
        sampler_policy(crate::pipeline::samplers::aniso16_enabled())
    }

    pub fn sampler_policy(aniso16: bool) -> [u8; 32] {
        use larp_shader_abi::pc::{
            PC_LEGACY_SAMPLER_CLAMP_SLOT, PC_SAMPLER_HEAP_CAPACITY, PC_SAMPLER_POOL_END, PC_SAMPLER_POOL_START,
            PC_SAMPLER_SLOT_COMPARISON, PC_SAMPLER_SLOT_DEFAULT, PC_SAMPLER_SLOT_END_CLAMP,
            UNIVERSAL_PC_STATIC_SAMPLER_COUNT,
        };
        let mut h = blake3::Hasher::new();
        h.update(b"larp-pc-sampler-partition-v1\0");
        h.update(&crate::pipeline::samplers::pc_sampler_policy_hash(aniso16));
        for word in [
            PC_SAMPLER_HEAP_CAPACITY,
            PC_SAMPLER_POOL_START,
            PC_SAMPLER_POOL_END,
            PC_LEGACY_SAMPLER_CLAMP_SLOT,
            PC_SAMPLER_SLOT_DEFAULT,
            PC_SAMPLER_SLOT_COMPARISON,
            PC_SAMPLER_SLOT_END_CLAMP,
            UNIVERSAL_PC_STATIC_SAMPLER_COUNT as u32,
        ] {
            h.update(&word.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    fn write_pc_checked(cache: &Cache, tag: &'static str, input: &[u8], payload: &[u8]) -> Result<(), PcCacheError> {
        let writer = PcBlobWriter { tag, payload: Some(payload) };
        let key = CacheKey::new(&writer, input);
        cache.store_bytes(&key, payload)
            .map_err(|e| PcCacheError::StoreFailed(format!("{e:#}")))?;
        if cache.get_bytes(&key).as_deref() != Some(payload) {
            return Err(PcCacheError::StoreFailed(format!("{tag} record read back different bytes")));
        }
        Ok(())
    }

    fn link_input(key: &PcPassKey, identity: &PcCacheIdentity) -> Vec<u8> {
        let mut input = variant_version_digest(identity, key.variant.tag()).to_vec();
        input.extend_from_slice(&key.digest());
        input.extend_from_slice(&key.variant.tag().to_le_bytes());
        input
    }

    pub fn pc_link_key(key: &PcPassKey, identity: &PcCacheIdentity) -> CacheKey {
        let conv = PcBlobWriter { tag: PC_LINK_WRITER, payload: None };
        CacheKey::new(&conv, &link_input(key, identity))
    }

    pub fn seal_pc_link(link_key: &CacheKey, key: &PcPassKey, identity: &PcCacheIdentity) -> Vec<u8> {
        let mut payload = PC_LINK_MAGIC.to_vec();
        push_identity(&mut payload, identity);
        payload.push(key.family as u8);
        push_u32(&mut payload, key.stage_hashes.len() as u32);
        let tag = tag_for(PC_LINK_TAG_DOMAIN, link_key, &payload);
        [&tag.as_bytes()[..], &payload].concat()
    }

    pub fn parse_pc_link(
        link_key: &CacheKey,
        record: &[u8],
        key: &PcPassKey,
        expected: &PcCacheIdentity,
    ) -> Result<PcCacheIdentity, PcCacheError> {
        let payload = check_tag(PC_LINK_TAG_DOMAIN, link_key, record)?;
        let mut r = PcReader(payload);
        let magic: [u8; 4] = r.take(4)?.try_into().unwrap();
        if &magic != PC_LINK_MAGIC {
            return Err(PcCacheError::LegacyFormatRejected);
        }
        let id = r.identity()?;
        id.validate_against_runtime()?;
        if id.sampler_policy_hash != expected.sampler_policy_hash {
            return Err(PcCacheError::SamplerPolicyMismatch);
        }
        if id.device_feature_policy != expected.device_feature_policy {
            return Err(PcCacheError::DeviceFeaturePolicyMismatch);
        }
        let family = decode_family(r.u8()?)?;
        let stages = r.u32()? as usize;
        if !r.0.is_empty() {
            return Err(PcCacheError::TrailingBytes);
        }
        if family != key.family || stages != key.stage_hashes.len() {
            return Err(PcCacheError::InvalidLayout("pass link record names another pass".to_owned()));
        }
        Ok(id)
    }

    fn check_pass_shaders(key: &PcPassKey, shaders: &[PcCachedShader]) -> Result<PcCacheIdentity, PcCacheError> {
        let Some(first) = shaders.first() else {
            return Err(PcCacheError::InvalidLayout("a pass with no stages".to_owned()));
        };
        if shaders.len() != key.stage_hashes.len() {
            return Err(PcCacheError::InvalidLayout(format!(
                "{} shaders for a pass of {} stages",
                shaders.len(),
                key.stage_hashes.len()
            )));
        }
        if first.pass_layout.variant != key.variant.layout_tag() {
            return Err(PcCacheError::InvalidLayout(format!(
                "a {} pass linked as variant {:#x}",
                key.variant.name(),
                first.pass_layout.variant
            )));
        }
        let identity = first.identity;
        identity.validate_against_runtime()?;
        for shader in shaders {
            if shader.identity != identity || shader.pass_layout.link_hash != identity.link_hash {
                return Err(PcCacheError::LinkHashMismatch);
            }
            if shader.pass_layout != first.pass_layout || !stage_fits(key.family, shader.stage) {
                return Err(PcCacheError::InvalidLayout("stage does not belong to the pass".to_owned()));
            }
        }
        Ok(identity)
    }

    /// Whether a hardware stage can run in a pass keyed under `family`.
    pub fn stage_fits(family: PcPipelineFamily, stage: HwStage) -> bool {
        match family {
            PcPipelineFamily::Compute => stage == HwStage::Cs,
            PcPipelineFamily::Graphics => matches!(stage, HwStage::Vs | HwStage::Ps),
            PcPipelineFamily::Mesh => matches!(stage, HwStage::Ms | HwStage::Ps),
            PcPipelineFamily::RayQuery | PcPipelineFamily::RrHelper => false,
        }
    }

    /// The family a single-stage pass of `stage` is keyed under.
    pub fn key_family(stage: HwStage) -> Option<PcPipelineFamily> {
        match stage {
            HwStage::Cs => Some(PcPipelineFamily::Compute),
            HwStage::Vs => Some(PcPipelineFamily::Graphics),
            HwStage::Ms => Some(PcPipelineFamily::Mesh),
            _ => None,
        }
    }

    /// The order a pass keys its stages in.
    pub const PC_PASS_STAGE_ORDER: [&str; 4] = ["compute", "mesh", "vertex", "pixel"];

    const RECIPE_STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];
    const STATE_TOPOLOGY: u32 = 14;

    /// The family a pass of these stages, in [`PC_PASS_STAGE_ORDER`], builds as on the PC path.
    pub fn pass_family_of(stages: &[&str]) -> Option<PcPipelineFamily> {
        match stages {
            ["compute"] => Some(PcPipelineFamily::Compute),
            ["mesh"] | ["mesh", "pixel"] => Some(PcPipelineFamily::Mesh),
            ["vertex"] | ["vertex", "pixel"] => Some(PcPipelineFamily::Graphics),
            _ => None,
        }
    }

    fn draws_rectangles(state: &[u8]) -> bool {
        let mut rest = state;
        while let Some((kind, tail)) = rest.split_first_chunk::<4>()
            && let Some((len, tail)) = tail.split_first_chunk::<4>()
            && let Some((data, tail)) = tail.split_at_checked(u32::from_le_bytes(*len) as usize)
        {
            if u32::from_le_bytes(*kind) == STATE_TOPOLOGY {
                return data
                    .first_chunk::<4>()
                    .is_some_and(|topology| i32::from_le_bytes(*topology) == crate::pipeline::host::RECTANGLES);
            }
            rest = tail;
        }
        false
    }

    /// One pass a shader pack holds: its stage programs in pass order, and whether the title
    /// draws rectangles with it.
    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    pub struct PcPassTuple {
        pub family: PcPipelineFamily,
        pub programs: Vec<u64>,
        pub rectangles: bool,
    }

    impl PcPassTuple {
        /// The pass of these `(stage, program)` pairs, in any order, if the PC path builds it.
        pub fn of_stages(stages: &[(&str, u64)], rectangles: bool) -> Option<Self> {
            let ordered: Vec<(&str, u64)> = PC_PASS_STAGE_ORDER
                .iter()
                .flat_map(|name| stages.iter().copied().filter(move |(stage, _)| stage == name))
                .collect();
            if ordered.len() != stages.len() {
                return None;
            }
            let names: Vec<&str> = ordered.iter().map(|&(stage, _)| stage).collect();
            let family = pass_family_of(&names)?;
            let rectangles = rectangles && family == PcPipelineFamily::Graphics;
            Some(Self { family, programs: ordered.iter().map(|&(_, program)| program).collect(), rectangles })
        }

        /// The pass a created-pipeline recipe builds, if the PC path builds it.
        pub fn of_recipe(recipe: &larp_pipeline::catalog::Recipe) -> Option<Self> {
            let stages = recipe
                .shaders
                .iter()
                .map(|&(stage, program)| Some((*RECIPE_STAGES.get(usize::from(stage))?, program)))
                .collect::<Option<Vec<_>>>()?;
            Self::of_stages(&stages, recipe.state.as_deref().is_some_and(draws_rectangles))
        }

        /// Parses a pass-manifest line of `stage:program` words and an optional `rectangles`;
        /// a blank line names no pass.
        pub fn parse(line: &str) -> Result<Option<Self>, String> {
            let mut stages = Vec::new();
            let mut rectangles = false;
            for word in line.split_whitespace() {
                if word == "rectangles" {
                    rectangles = true;
                    continue;
                }
                let (stage, program) = word.split_once(':').ok_or_else(|| format!("`{word}` is not stage:program"))?;
                let program = u64::from_str_radix(program, 16).map_err(|e| format!("`{word}`: {e}"))?;
                stages.push((stage, program));
            }
            if stages.is_empty() && !rectangles {
                return Ok(None);
            }
            Self::of_stages(&stages, rectangles)
                .map(Some)
                .ok_or_else(|| format!("`{}` is not a compute, vertex(+pixel) or mesh(+pixel) pass", line.trim()))
        }

        /// The passes a created-pipeline (`VICPSOS1`) or master-recipe (`VICPSOS2`) catalog file
        /// builds on the PC path, or `None` when `path` names neither catalog.
        pub fn read_catalog(path: &std::path::Path) -> Result<Option<Vec<Self>>, String> {
            use larp_pipeline::catalog::{MASTER_FILE, RECIPES_FILE, decode, parse_recipes};
            let (recipes, master) = (std::ffi::OsStr::new(RECIPES_FILE), std::ffi::OsStr::new(MASTER_FILE));
            let Some(name) = path.file_name().filter(|&name| name == recipes || name == master) else {
                return Ok(None);
            };
            let failed = |e: &dyn fmt::Display| format!("{}: {e:#}", path.display());
            let bytes = std::fs::read(path).map_err(|e| failed(&e))?;
            let mut tuples = Vec::new();
            if name == recipes {
                parse_recipes(&bytes, |recipe| tuples.extend(Self::of_recipe(&recipe))).map_err(|e| failed(&e))?;
            } else {
                tuples.extend(decode(&bytes).map_err(|e| failed(&e))?.iter().filter_map(Self::of_recipe));
            }
            Ok(Some(tuples))
        }

        /// The passes a manifest of [`PcPassTuple::parse`] lines names.
        pub fn read_manifest(path: &std::path::Path) -> Result<Vec<Self>, String> {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            text.lines()
                .enumerate()
                .filter_map(|(at, line)| {
                    Self::parse(line).map_err(|e| format!("{}:{}: {e}", path.display(), at + 1)).transpose()
                })
                .collect()
        }

        /// Every variant of this pass the runtime may look up, `Stock` first: the raw siblings of
        /// an RR program under `rr_keeps`, the strip siblings of an RT program under `rr_blend`,
        /// and the zero-GS modes of a rectangle pass.
        pub fn variants(&self, rr_keeps: &[u16], rr_blend: larp_shader_abi::emit::RrRtBlend) -> Vec<PcVariant> {
            use larp_shader_abi::emit::{RrRtBlend, rr_raw, rr_strip};
            let mut made = vec![PcVariant::Stock];
            match (self.family, self.programs.as_slice()) {
                (PcPipelineFamily::Compute, &[program]) => {
                    made.extend(PcVariant::rr_hashed(program));
                    if crate::pipeline::DISTANT_CURRENT_PROGRAMS.contains(&program) {
                        made.push(PcVariant::RrDistantCurrent);
                    }
                    if rr_raw(program) {
                        made.extend(rr_keeps.iter().map(|&keep| PcVariant::rr_raw(program, keep)));
                    }
                    if rr_strip(program, RrRtBlend::Raw).is_some() {
                        let blends = [RrRtBlend::Raw, RrRtBlend::Strip(0.0), rr_blend];
                        made.extend(blends.into_iter().filter_map(PcVariant::rr_strip));
                    }
                }
                (PcPipelineFamily::Graphics, _) if self.rectangles => made.extend([
                    PcVariant::Quad,
                    PcVariant::RectExpand,
                    PcVariant::RectExpandVertexBuffer,
                    PcVariant::RectMesh,
                    PcVariant::RectListExpand,
                    PcVariant::RectMeshQuad,
                ]),
                (PcPipelineFamily::Graphics | PcPipelineFamily::Mesh, _) => made.push(PcVariant::Quad),
                _ => {}
            }
            let mut seen = std::collections::HashSet::new();
            made.retain(|variant| seen.insert(*variant));
            made
        }
    }

    pub fn pack_rr_keeps() -> Result<Vec<u16>, String> {
        let listed = std::env::var("LARP_PC_PACK_RR_KEEPS").unwrap_or_default();
        let mut keeps = vec![0x444];
        for word in listed.split(',').map(str::trim).filter(|word| !word.is_empty()) {
            let digits = word.strip_prefix("0x").or_else(|| word.strip_prefix("0X")).unwrap_or(word);
            let mask = u16::from_str_radix(digits, 16).ok()
                .filter(|&mask| mask != 0 && digits.len() <= 3 && digits.bytes().all(|b| b.is_ascii_hexdigit()))
                .ok_or_else(|| format!("invalid 12-bit keep mask in LARP_PC_PACK_RR_KEEPS `{word}`"))?;
            keeps.push(mask);
        }
        keeps.sort_unstable();
        keeps.dedup();
        Ok(keeps)
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn single_layout(container: &[u8], variant: PcVariant) -> Result<PcPassLayout, String> {
        use larp_shader::emit;
        let tag = variant.layout_tag();
        let extracted = emit::extract_pc_program(container, tag).map_err(|e| format!("pc extract: {e:?}"))?;
        let hash = u64::from_be_bytes(blake3::hash(container).as_bytes()[..8].try_into().expect("8 bytes"));
        if emit::RR_RAW_SIBLING_HASHES.contains(&hash) {
            emit::link_rr_raw_union_schema(&[&extracted], tag).map_err(|e| format!("rr raw union link: {e:?}"))
        } else {
            emit::link_pc_pass(extracted.family, tag, &[&extracted]).map_err(|e| format!("pc link: {e:?}"))
        }
    }

    #[cfg(feature = "runtime-shader-compiler")]
    type LinkedPlans = Result<(PcPassLayout, Vec<larp_shader::emit::PcTranslatePlan>), larp_shader::ShaderError>;

    #[cfg(feature = "runtime-shader-compiler")]
    fn linked_plans(linked: LinkedPlans) -> Vec<Result<larp_shader::emit::PcTranslatePlan, larp_shader::ShaderError>> {
        match linked {
            Ok((_, plans)) => plans.into_iter().map(Ok).collect(),
            Err(e) => vec![Err(e)],
        }
    }

    /// Whether a translated pass has primitives a quad mask can apply to: its first stage writes a
    /// position.
    pub fn rasterizes(shaders: &[PcCachedShader]) -> bool {
        shaders.first().is_some_and(|first| crate::pipeline::host::writes_position(&first.dxil))
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn generated_quad_stage(first: PcCachedShader) -> Result<PcCachedShader, String> {
        let dxil = larp_shader::emit::quad_mask_ps_pc(&first.dxil).map_err(|e| format!("{e:?}"))?;
        Ok(PcCachedShader {
            stage: HwStage::Ps,
            pc_stage: PcStage::Ps,
            dxil,
            uses_hdr_layer_cbv: false,
            uses_rect_draw_cbv: false,
            rect_mesh: false,
            wave_size: None,
            store_provenance: StoreProvenance::default(),
            // This cache entry carries the binding contract of its source vertex or mesh stage.
            ..first
        })
    }

    /// Translates the stage containers of the pass `key` names, in pass order, exactly as the
    /// runtime builds that pass.
    #[cfg(feature = "runtime-shader-compiler")]
    pub fn translate_pc_pass(
        key: &PcPassKey,
        containers: &[&[u8]],
        sampler_policy_hash: [u8; 32],
        device_feature_policy: u64,
    ) -> Result<Vec<PcCachedShader>, String> {
        use larp_shader::emit;
        settle_translation_hooks()?;
        if PcPassKey::of_containers(key.family, containers, key.variant) != *key {
            return Err(format!("the containers are not the stages of this {} pass", key.variant.name()));
        }
        if let (Some(source), [_]) = (key.variant.quad_source(), containers) {
            let source = key.with_variant(source);
            return translate_pc_pass(&source, containers, sampler_policy_hash, device_feature_policy)?
                .into_iter()
                .map(generated_quad_stage)
                .collect();
        }
        let plans = match (key.variant, containers) {
            (PcVariant::Stock, [single]) => vec![emit::translate_pc_with_layout(single, &single_layout(single, key.variant)?)],
            (PcVariant::Stock, many) => linked_plans(emit::translate_pc_linked(key.family, 0, many)),
            (PcVariant::Quad, [_, _]) => {
                linked_plans(emit::validator::translate_pc_linked_quad_masked(key.family, 0, containers))
            }
            (PcVariant::RectMesh, [vs, ps @ ..]) => linked_plans(emit::translate_pc_linked_rect_list(
                vs,
                ps.first().copied(),
                emit::RectTransform::MeshShader,
            )),
            (PcVariant::RectMeshQuad, [vs, ps]) => linked_plans(emit::validator::translate_pc_linked_rect_list_quad_masked(
                vs,
                ps,
                emit::RectTransform::MeshShader,
            )),
            (PcVariant::RectListExpand, [vs, ps @ ..]) => linked_plans(emit::translate_pc_linked_rect_list(
                vs,
                ps.first().copied(),
                emit::RectTransform::ExpandTriangles,
            )),
            (PcVariant::RectExpand, [vs, ps @ ..]) => {
                let (layout, plans, rect) =
                    emit::translate_pc_linked_rect_expanded(vs, ps.first().copied()).map_err(|e| format!("{e:?}"))?;
                if !rect.expands_in_vs() {
                    return Err(format!("a {rect:?} rectangle vertex shader does not expand in the shader"));
                }
                linked_plans(Ok((layout, plans)))
            }
            (PcVariant::RectExpandVertexBuffer, [vs, ..]) => {
                let (_, rect) = emit::translate_pc_rect_expanded(vs).map_err(|e| format!("{e:?}"))?;
                if rect != emit::RectVsPlan::AffineVertexBuffer {
                    return Err(format!("a {rect:?} rectangle vertex shader is not expanded in the vertex buffer"));
                }
                linked_plans(emit::translate_pc_linked(key.family, 0, containers))
            }
            (PcVariant::RrRaw { keep }, [single]) => {
                vec![emit::translate_pc_rr_raw(single, emit::RrRaw { keep }, Some(&single_layout(single, key.variant)?))]
            }
            (PcVariant::RrHashed, [single]) => {
                vec![emit::translate_pc_rr_raw(single, emit::RrRaw::HASHED, Some(&single_layout(single, key.variant)?))]
            }
            (PcVariant::RrDistantCurrent, [single]) => {
                let layout = emit::distant_shadow::layout(single, key.variant.layout_tag())
                    .map_err(|e| format!("current-frame distant shadow layout: {e:?}"))?;
                vec![emit::distant_shadow::translate(single, &layout)]
            }
            (variant @ PcVariant::RrStrip { .. }, [single]) => {
                let blend = variant.rr_blend().ok_or("no strip blend")?;
                vec![emit::translate_pc_rr_stripped(single, blend, Some(&single_layout(single, key.variant)?))]
            }
            (variant, _) => return Err(format!("{} has no PC translation", variant.name())),
        };
        plans
            .into_iter()
            .map(|plan| {
                let plan = plan.map_err(|e| format!("{e:?}"))?;
                PcCachedShader::from_translate_plan(&plan, sampler_policy_hash, device_feature_policy)
                    .map_err(|e| e.to_string())
            })
            .collect()
    }

    /// Translates `containers` as the `variant` pass of a `family` pipeline and stores it in
    /// `writer`, returning the key the runtime looks that pass up by.
    #[cfg(feature = "runtime-shader-compiler")]
    pub fn pack_pc_pass_tuple(
        writer: &mut PcPackWriter,
        family: PcPipelineFamily,
        variant: PcVariant,
        containers: &[&[u8]],
    ) -> Result<PcPassKey, String> {
        let key = PcPassKey::for_pass(family, containers, variant);
        let shaders = translate_pc_pass(&key, containers, writer.sampler, writer.feature)?;
        writer.store(&key, &shaders).map_err(|e| format!("pc pack store: {e}"))?;
        Ok(key)
    }

    pub fn store_pc_pass_in(cache: &Cache, key: &PcPassKey, shaders: &[PcCachedShader]) -> Result<(), PcCacheError> {
        let identity = check_pass_shaders(key, shaders)?;
        for (index, shader) in shaders.iter().enumerate() {
            store_pc_packed_in(cache, &key.stage_key(index), key.variant.tag(), shader)?;
        }
        let link_key = pc_link_key(key, &identity);
        write_pc_checked(cache, PC_LINK_WRITER, &link_input(key, &identity), &seal_pc_link(&link_key, key, &identity))
    }

    pub fn lookup_pc_pass_in(
        cache: &Cache,
        key: &PcPassKey,
        sampler_policy_hash: [u8; 32],
        device_feature_policy: u64,
    ) -> Result<Vec<PcCachedShader>, PcCacheError> {
        let unlinked = PcCacheIdentity::current([0; 32], sampler_policy_hash, device_feature_policy);
        let link_key = pc_link_key(key, &unlinked);
        let record = cache.get_bytes(&link_key).ok_or(PcCacheError::AliasMissing)?;
        let identity = parse_pc_link(&link_key, &record, key, &unlinked)?;
        let tag = key.variant.tag();
        let shaders = (0..key.stage_hashes.len())
            .map(|index| lookup_pc_packed_in(cache, &key.stage_key(index), tag, &identity))
            .collect::<Result<Vec<_>, _>>()?;
        check_pass_shaders(key, &shaders)?;
        Ok(shaders)
    }

    fn active_cache() -> Result<&'static Cache, PcCacheError> {
        super::CACHE.get().ok_or(PcCacheError::CacheUnavailable)
    }

    pub fn lookup_pc_pass(
        key: &PcPassKey,
        sampler_policy_hash: [u8; 32],
        device_feature_policy: u64,
    ) -> Result<Vec<PcCachedShader>, PcCacheError> {
        lookup_pc_pass_counted(key, sampler_policy_hash, device_feature_policy, true)
    }

    pub(crate) fn lookup_pc_pass_counted(
        key: &PcPassKey,
        sampler_policy_hash: [u8; 32],
        device_feature_policy: u64,
        count_miss: bool,
    ) -> Result<Vec<PcCachedShader>, PcCacheError> {
        let cache = active_cache()?;
        let result = lookup_pc_pass_in(cache, key, sampler_policy_hash, device_feature_policy);
        if result.is_ok() {
            super::HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if count_miss {
            super::MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        result
    }

    pub fn store_pc_pass(key: &PcPassKey, shaders: &[PcCachedShader]) -> Result<(), PcCacheError> {
        store_pc_pass_in(active_cache()?, key, shaders)
    }

    pub fn lookup_pc_stage(
        family: PcPipelineFamily,
        stage_hash: [u8; 32],
        variant: PcVariant,
        sampler_policy_hash: [u8; 32],
        device_feature_policy: u64,
    ) -> Result<PcCachedShader, PcCacheError> {
        let key = PcPassKey::new(family, vec![stage_hash], variant);
        let mut shaders = lookup_pc_pass(&key, sampler_policy_hash, device_feature_policy)?;
        shaders.pop().ok_or(PcCacheError::TranslationMissing)
    }

    pub fn store_pc_stage(stage_hash: [u8; 32], variant: PcVariant, shader: &PcCachedShader) -> Result<(), PcCacheError> {
        let family = key_family(shader.stage).ok_or(PcCacheError::InvalidLayout("a stage no pass starts with".to_owned()))?;
        store_pc_pass(&PcPassKey::new(family, vec![stage_hash], variant), std::slice::from_ref(shader))
    }

    pub struct PcPackWriter {
        cache: Cache,
        passes: usize,
        stages: usize,
        sampler: [u8; 32],
        feature: u64,
    }

    impl PcPackWriter {
        pub fn open(dir: &std::path::Path) -> Result<Self, String> {
            settle_translation_hooks()?;
            let cache = Cache::open_with_packfile(dir.to_path_buf(), true).map_err(|e| format!("{e:#}"))?;
            match cache.packfile() {
                Some(pack) if !pack.is_read_only() => {}
                Some(pack) => return Err(super::read_only_packfile(pack.root(), pack.open_stats().unlink_failed)),
                None => return Err(format!("{} keeps no shader packfile", dir.display())),
            }
            Ok(Self { cache, passes: 0, stages: 0, sampler: pack_sampler_policy(), feature: pack_feature_policy() })
        }

        /// The sampler and device-feature policies this pack's passes are translated under.
        pub fn policies(&self) -> ([u8; 32], u64) {
            (self.sampler, self.feature)
        }

        pub fn store(&mut self, key: &PcPassKey, shaders: &[PcCachedShader]) -> Result<(), PcCacheError> {
            store_pc_pass_in(&self.cache, key, shaders)?;
            self.passes += 1;
            self.stages += shaders.len();
            Ok(())
        }

        pub fn lookup(
            &self,
            key: &PcPassKey,
            sampler_policy_hash: [u8; 32],
            device_feature_policy: u64,
        ) -> Result<Vec<PcCachedShader>, PcCacheError> {
            lookup_pc_pass_in(&self.cache, key, sampler_policy_hash, device_feature_policy)
        }

        pub fn counts(&self) -> (usize, usize) {
            (self.passes, self.stages)
        }

        pub fn flush(&self) -> Result<(), String> {
            self.cache.flush().map_err(|e| format!("{e:#}"))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::pipeline::pc_root::synthetic_pc_dxil_for_test;
        use larp_shader_abi::pc::{
            PcBindingSpec, PcInlineCbv, PcProgramLayout, empty_cbv_banks,
        };

        fn sample_pc_shader(dxil: Vec<u8>, aniso16: bool, feature_policy: u64) -> PcCachedShader {
            let specs = vec![
                PcBindingSpec {
                    semantic_id: 0x0100_0001,
                    array_element: 0,
                    producer_id: 1,
                    access: PcResourceAccess::ReadOnly,
                    shape: PcResourceShape::Texture2D,
                    comp_type: PcComponentType::F32,
                    comp_count: 4,
                    stride: 0,
                    comparison: false,
                    statically_addressed: true,
                    metadata: PcBindingMetadataNeeds::NONE,
                },
                PcBindingSpec {
                    semantic_id: 0x0200_0001,
                    array_element: 0,
                    producer_id: 2,
                    access: PcResourceAccess::ReadWrite,
                    shape: PcResourceShape::BufferRaw,
                    comp_type: PcComponentType::U32,
                    comp_count: 1,
                    stride: 0,
                    comparison: false,
                    statically_addressed: false,
                    metadata: PcBindingMetadataNeeds { byte_length: true, ..PcBindingMetadataNeeds::NONE },
                },
                PcBindingSpec {
                    semantic_id: 0x0200_0001,
                    array_element: 1,
                    producer_id: 2,
                    access: PcResourceAccess::ReadWrite,
                    shape: PcResourceShape::BufferRaw,
                    comp_type: PcComponentType::U32,
                    comp_count: 1,
                    stride: 0,
                    comparison: false,
                    statically_addressed: false,
                    metadata: PcBindingMetadataNeeds { byte_length: true, ..PcBindingMetadataNeeds::NONE },
                },
            ];
            let mut banks = empty_cbv_banks();
            banks[PcCbvBank::PassB2 as usize] = PcCbvBankSpan::new(PcCbvBank::PassB2, 0, 256).unwrap();
            let prog = PcProgramLayout::build_with_manifest(
                PcPipelineFamily::Compute,
                PcStage::Cs,
                0,
                specs,
                banks,
                PcAccessFlags::USES_RTAS.union(PcAccessFlags::WRITES_UAV),
            )
            .expect("valid PcProgramLayout");
            let pass_layout = PcPassLayout::link(PcPipelineFamily::Compute, 0, &[prog])
                .expect("valid PcPassLayout");
            let sampler_hash = crate::pipeline::samplers::pc_sampler_policy_hash(aniso16);
            let identity = PcCacheIdentity::current(pass_layout.link_hash, sampler_hash, feature_policy);
            PcCachedShader {
                identity,
                stage: HwStage::Cs,
                pc_stage: PcStage::Cs,
                family: PcPipelineFamily::Compute,
                variant: 0,
                shader_hash: 0x191e_caed_66ee_a3b1,
                dxil,
                pass_layout,
                uses_hdr_layer_cbv: false,
                uses_rect_draw_cbv: false,
                rect_mesh: false,
                wave_size: Some(32),
                store_provenance: StoreProvenance {
                    store_flags: 1,
                    accesses_resources: true,
                    written_table_uavs: vec![(0, 4, StoreKind::Buffer)],
                },
                cbv_bank_sources: PcCbvBank::ALL.map(|bank| match bank {
                    PcCbvBank::PassB2 => PcCbvBankSource::PassUserData,
                    _ => PcCbvBankSource::Unused,
                }),
                pass_cbv_words: vec![
                    PcPassCbvWordDesc { index: 0, stage: PcStage::Cs, slot: 3, root_kind: PcPassCbvWordKind::Constants, dword: 1 },
                    PcPassCbvWordDesc { index: 1, stage: PcStage::Cs, slot: 0, root_kind: PcPassCbvWordKind::Other(0x103), dword: 0 },
                ],
                static_views: Vec::new(),
                bank_reads: Default::default(),
                constant_reads: vec![(0, 8, 16, 0)],
                keyed_constant_reads: vec![(PcConstantSource::IndexedTable { table_slot: 0, base_entry: 1 }, 0, 1)],
                raw_srv_min: Vec::new(),
                raw_srv_zero_tail: Vec::new(),
                binding_sources: vec![
                    (0x0100_0001, PcBindingSourceDesc::TableEntry { table_slot: 0, entry_idx: 1, is_sampler: false }),
                    (0x0200_0001, PcBindingSourceDesc::TableDynamicArray { table_slot: 0, base_entry: 1, is_sampler: false }),
                ],
            }
        }

        #[test]
        fn pc_cache_mesh_record_roundtrip_rejects_bad_stride_and_slot_drift() {
            let dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 4, 4), (2, 0, 5, 5)]);
            let mut shader = sample_pc_shader(dxil, false, 0x0007_0366);
            shader.stage = HwStage::Ms;
            shader.pc_stage = PcStage::Ms;
            shader.family = PcPipelineFamily::Mesh;
            let mut program = PcProgramLayout::build(shader.family, shader.pc_stage, 0, vec![]).unwrap();
            program.title_constant_slot = Some(4);
            shader.pass_layout = PcPassLayout::link(shader.family, 0, &[program]).unwrap();
            shader.identity.link_hash = shader.pass_layout.link_hash;
            shader.cbv_bank_sources.fill(PcCbvBankSource::Unused);
            shader.pass_cbv_words.clear();
            shader.binding_sources.clear();
            shader.constant_reads.clear();
            shader.keyed_constant_reads.clear();
            let decode = |s: &PcCachedShader| decode_pc_shader(&encode_pc_shader(s), None);
            assert_eq!(decode(&shader), Ok(shader.clone()));
            shader.pass_layout.draw_record.as_mut().unwrap().title_constant_slot = 3;
            assert_eq!(decode(&shader), Err(PcCacheError::LinkHashMismatch));
            shader.pass_layout.draw_record.as_mut().unwrap().stride_bytes += 16;
            assert!(matches!(decode(&shader), Err(PcCacheError::InvalidLayout(_))));
        }

        fn inlined_mesh_shader() -> PcCachedShader {
            let dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 4, 4), (2, 0, 5, 5)]);
            let mut shader = sample_pc_shader(dxil, false, 0x0007_0366);
            shader.stage = HwStage::Ps;
            shader.pc_stage = PcStage::Ps;
            shader.family = PcPipelineFamily::Mesh;
            let texture = PcBindingSpec {
                semantic_id: 0x0100_0001,
                array_element: 0,
                producer_id: 1,
                access: PcResourceAccess::ReadOnly,
                shape: PcResourceShape::Texture2D,
                comp_type: PcComponentType::F32,
                comp_count: 4,
                stride: 0,
                comparison: false,
                statically_addressed: true,
                metadata: PcBindingMetadataNeeds::NONE,
            };
            let stages = [(PcStage::Ms, vec![]), (PcStage::Ps, vec![texture])]
                .map(|(stage, specs)| PcProgramLayout::build(shader.family, stage, 0, specs).unwrap());
            let (ms, ps) = (1 << PcStage::Ms as u8, 1 << PcStage::Ps as u8);
            let rows = [((1, 7), ([0, 1, 4].into(), ps)), ((2, 4), ([2, 3].into(), ms | ps))].into();
            shader.pass_layout = PcPassLayout::link(shader.family, 0, &stages).unwrap().append_inline_cbvs(&rows).unwrap();
            shader.identity.link_hash = shader.pass_layout.link_hash;
            shader.cbv_bank_sources.fill(PcCbvBankSource::Unused);
            shader.pass_cbv_words.clear();
            shader.binding_sources =
                vec![(0x0100_0001, PcBindingSourceDesc::TableEntry { table_slot: 1, entry_idx: 1, is_sampler: false })];
            shader.constant_reads.clear();
            shader.keyed_constant_reads.clear();
            shader
        }

        fn decode_relinked(shader: &mut PcCachedShader) -> Result<PcCachedShader, PcCacheError> {
            shader.pass_layout.link_hash = shader.pass_layout.recompute_link_hash();
            shader.identity.link_hash = shader.pass_layout.link_hash;
            decode_pc_shader(&encode_pc_shader(shader), None)
        }

        fn engine_table_mesh_shader() -> PcCachedShader {
            let mut shader = inlined_mesh_shader();
            let texture = shader.pass_layout.bindings[0].key;
            let plain = |id| PcBindingSpec {
                semantic_id: id, array_element: 0, producer_id: id, access: texture.access, shape: texture.shape,
                comp_type: texture.comp_type, comp_count: texture.comp_count, stride: 0, comparison: false,
                statically_addressed: true, metadata: PcBindingMetadataNeeds::NONE,
            };
            let raw = |id| PcBindingSpec {
                shape: PcResourceShape::BufferRaw, metadata: PcBindingMetadataNeeds { byte_length: true, ..PcBindingMetadataNeeds::NONE },
                ..plain(id)
            };
            let ids: std::collections::BTreeSet<u32> = (0x0100_0001..=0x0100_000A).collect();
            let specs = ids.iter().map(|&id| if id == 0x0100_0002 { raw(id) } else { plain(id) })
                .chain([plain(0x0101_0001)]).collect();
            let stages = [(PcStage::Ms, vec![]), (PcStage::Ps, specs)]
                .map(|(stage, specs)| PcProgramLayout::build(shader.family, stage, 0, specs).unwrap());
            shader.pass_layout = PcPassLayout::link_with_tables(shader.family, 0, &stages, &Default::default(), &ids).unwrap();
            shader.identity.link_hash = shader.pass_layout.link_hash;
            shader.binding_sources = ids.iter().map(|&id| (id, 0, (id & 0xFFFF) as u16))
                .chain([(0x0101_0001, 1, 1)])
                .map(|(id, table_slot, entry_idx)| (id, PcBindingSourceDesc::TableEntry { table_slot, entry_idx, is_sampler: false }))
                .collect();
            shader
        }

        #[test]
        fn pc_cache_mesh_inline_ids_roundtrip_inside_the_inline_count() {
            let shader = engine_table_mesh_shader();
            assert_eq!(shader.pass_layout.inline_count, 8);
            let inline: Vec<usize> = (0..shader.pass_layout.bindings.len())
                .filter(|&i| matches!(shader.pass_layout.bindings[i].location, PcBindingLocation::InlineRoot { .. })).collect();
            assert_eq!(inline.len(), 8);
            assert_eq!(decode_pc_shader(&encode_pc_shader(&shader), Some(&shader.identity)), Ok(shader.clone()));
            let meta = shader.pipeline_meta().expect("mesh inline pipeline meta");
            assert_eq!(meta.inline_id_count, 8);

            let rejects = |edit: &dyn Fn(&mut PcPassLayout)| {
                let mut changed = shader.clone();
                edit(&mut changed.pass_layout);
                match decode_relinked(&mut changed) {
                    Err(PcCacheError::InvalidLayout(why)) => assert!(why.contains("binding word"), "{why}"),
                    other => panic!("{other:?}"),
                }
            };
            rejects(&|layout| layout.inline_count = 7);
            rejects(&|layout| layout.bindings[inline[1]].location = layout.bindings[inline[0]].location);
            rejects(&|layout| {
                let raw = layout.bindings.iter().position(|binding| binding.key.metadata.scalar_count() != 0).unwrap();
                let (from, to) = (layout.bindings[inline[0]].location, layout.bindings[raw].location);
                layout.bindings[raw].location = from;
                layout.bindings[inline[0]].location = to;
            });
        }

        #[test]
        fn pc_cache_inlined_rows_roundtrip_and_bind_every_span_to_the_link() {
            let shader = inlined_mesh_shader();
            assert_eq!(shader.pass_layout.inline_cbvs.len(), 3);
            let decode = |s: &PcCachedShader| decode_pc_shader(&encode_pc_shader(s), None);
            assert_eq!(decode(&shader), Ok(shader.clone()));
            let meta = shader.pipeline_meta().expect("inlined pipeline meta");
            assert_eq!(meta.inline_cbvs, shader.pass_layout.inline_cbvs);
            let edits: [fn(&mut PcInlineCbv); 3] =
                [|span| span.entry_idx += 1, |span| span.src_row += 1, |span| span.stages ^= 1 << PcStage::Ms as u8];
            for edit in edits {
                let mut changed = shader.clone();
                edit(&mut changed.pass_layout.inline_cbvs[2]);
                assert_eq!(decode(&changed), Err(PcCacheError::LinkHashMismatch));
                assert!(decode_relinked(&mut changed).is_ok());
            }
        }

        #[test]
        fn pc_cache_rejects_malformed_inlined_rows_even_when_relinked() {
            let cases: [(&str, fn(&mut PcPassLayout)); 11] = [
                ("sources out of order", |l| l.inline_cbvs[1].src_row = 0),
                ("overlapping source rows", |l| l.inline_cbvs[1].src_row = 1),
                ("record rows do not tile", |l| l.inline_cbvs[1].dst_row -= 1),
                ("record rows do not tile", |l| l.inline_cbvs[2].dst_row += 1),
                ("source rows outside a constant buffer", |l| l.inline_cbvs[2].src_row = 4095),
                ("source rows outside a constant buffer", |l| l.inline_cbvs[0].rows = 0),
                ("an engine table source", |l| l.inline_cbvs[0].table_slot = 0),
                ("invalid stage mask", |l| l.inline_cbvs[0].stages = 0),
                ("invalid stage mask", |l| l.inline_cbvs[0].stages = 1 << PcStage::Cs as u8),
                ("inlined rows without a source", |l| l.inline_cbvs.clear()),
                ("inlined rows outside the record stride", |l| {
                    let record = l.draw_record.as_mut().unwrap();
                    record.inline_rows += 64;
                    record.stride_bytes += 1024;
                    l.pass_id_block_rows += 64;
                    l.pass_id_block_dwords += 256;
                }),
            ];
            for (reason, corrupt) in cases {
                let mut shader = inlined_mesh_shader();
                corrupt(&mut shader.pass_layout);
                match decode_relinked(&mut shader) {
                    Err(PcCacheError::InvalidLayout(why)) => assert!(why.contains(reason), "{reason}: {why}"),
                    other => panic!("{reason}: {other:?}"),
                }
            }

            let mut depth = inlined_mesh_shader();
            depth.stage = HwStage::Ms;
            depth.pc_stage = PcStage::Ms;
            depth.pass_layout.stages = vec![PcStage::Ms];
            for binding in &mut depth.pass_layout.bindings {
                binding.stages = vec![PcStage::Ms];
            }
            assert!(matches!(decode_relinked(&mut depth), Err(PcCacheError::InvalidLayout(why)) if why.contains("mesh and pixel pair")));

            let mut shared = inlined_mesh_shader();
            let row = u32::from(shared.pass_layout.draw_record.unwrap().inline_first_row);
            shared.pass_layout.bindings[0].location =
                PcBindingLocation::PassIdBlock(larp_shader_abi::pc::PcPassBlockAddr::from_index(4 * row).unwrap());
            assert!(matches!(decode_relinked(&mut shared), Err(PcCacheError::InvalidLayout(why)) if why.contains("binding word")));

            let mut crowded = inlined_mesh_shader();
            let span = crowded.pass_layout.inline_cbvs[0];
            crowded.pass_layout.inline_cbvs = vec![span; 65];
            assert!(matches!(decode_relinked(&mut crowded), Err(PcCacheError::InvalidLayout(why)) if why.contains("span count")));
        }

        #[test]
        fn pc_cache_rejects_the_previous_record_format() {
            let shader = inlined_mesh_shader();
            let mut encoded = encode_pc_shader(&shader);
            assert_eq!(&encoded[..4], PC_SHADER_MAGIC);
            encoded[..4].copy_from_slice(b"VPC8");
            assert_eq!(decode_pc_shader(&encoded, None), Err(PcCacheError::InvalidMagic(*b"VPC8")));
            let mut previous = shader.clone();
            previous.identity.abi_version = 8;
            assert_eq!(
                decode_pc_shader(&encode_pc_shader(&previous), None),
                Err(PcCacheError::AbiVersionMismatch { actual: 8, expected: 9 })
            );
        }

        #[test]
        fn pc_cache_promotion_binds_source_stage_and_fixed_reach_to_the_link() {
            let dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 14, 14)]);
            let mut shader = sample_pc_shader(dxil, false, 0x0007_0366);
            let bank = PcCbvBank::PromoB14;
            let i = bank.as_usize();
            let mut span = PcCbvBankSpan::new(bank, 0, 512).unwrap();
            span.promotion = Some(larp_shader_abi::pc::PcPromotion {
                table_slot: 1, entry_idx: 27, reach: 476, stages: 1 << PcStage::Cs as u8,
            });
            shader.pass_layout.cbv_banks[i] = span;
            shader.cbv_bank_sources[i] = PcCbvBankSource::TableCbv { table_slot: 1, entry_idx: 27 };
            shader.pass_layout.link_hash = shader.pass_layout.recompute_link_hash();
            shader.identity.link_hash = shader.pass_layout.link_hash;
            let decode = |s: &PcCachedShader| decode_pc_shader(&encode_pc_shader(s), None);
            assert_eq!(decode(&shader), Ok(shader.clone()));
            let mut changed = shader.clone();
            changed.pass_layout.cbv_banks[i].promotion.as_mut().unwrap().reach = 480;
            assert_eq!(decode(&changed), Err(PcCacheError::LinkHashMismatch));
            shader.cbv_bank_sources[i] = PcCbvBankSource::TableCbv { table_slot: 1, entry_idx: 28 };
            assert!(matches!(decode(&shader), Err(PcCacheError::InvalidPcDxil(_))));
        }

        #[test]
        fn pc_cache_codec_roundtrips_every_compiler_source_kind() {
            let valid_dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 2, 2), (2, 0, 4, 4), (2, 0, 5, 5)]);
            let mut shader = sample_pc_shader(valid_dxil, false, 0x0007_0366);
            shader.cbv_bank_sources[..4].copy_from_slice(&[
                PcCbvBankSource::TableCbv { table_slot: 2, entry_idx: 0x1234 },
                PcCbvBankSource::RootCbv { slot: 7 },
                PcCbvBankSource::PassUserData,
                PcCbvBankSource::Unused,
            ]);
            shader.binding_sources = vec![
                (0x0100_0001, PcBindingSourceDesc::TableEntry { table_slot: 1, entry_idx: 0x7fff, is_sampler: true }),
                (0x0200_0001, PcBindingSourceDesc::TableEntryRawAlias { table_slot: 2, entry_idx: 3 }),
                (0x0300_0101, PcBindingSourceDesc::RootDescriptor { slot: 1, is_uav: true }),
                (0x0401_0002, PcBindingSourceDesc::RtasView { table_slot: 1, table_dword: 16 }),
                (0x0501_0002, PcBindingSourceDesc::RtasInstances { table_slot: 1, table_dword: 16 }),
                (0x0600_0000, PcBindingSourceDesc::RtasPositionPool),
                (0x0700_0000, PcBindingSourceDesc::RtasDiagCounts),
                (0x0812_3456, PcBindingSourceDesc::UnlistedImmediateSampler { words: [1, 2, 3, 0xffff_ffff], comparison: true }),
                (0x0900_0007, PcBindingSourceDesc::DemotedRootCbv { slot: 7 }),
                (0x8000_0001, PcBindingSourceDesc::TableDynamicArray { table_slot: 3, base_entry: 9, is_sampler: false }),
            ];
            let encoded = encode_pc_shader(&shader);
            assert_eq!(decode_pc_shader(&encoded, Some(&shader.identity)), Ok(shader.clone()));
            let mut unordered = shader.clone();
            unordered.binding_sources.swap(0, 1);
            assert!(matches!(
                decode_pc_shader(&encode_pc_shader(&unordered), Some(&shader.identity)),
                Err(PcCacheError::InvalidLayout(_))
            ));
            let mut overlapping = shader.clone();
            overlapping.pass_cbv_words[1].index = 0;
            assert!(matches!(
                decode_pc_shader(&encode_pc_shader(&overlapping), Some(&shader.identity)),
                Err(PcCacheError::InvalidLayout(_))
            ));
        }

        #[cfg(feature = "runtime-shader-compiler")]
        #[test]
        fn pc_overflow_root_cbv_caches_as_demoted_root_cbv_never_root_descriptor() {
            let container = include_bytes!("../../larp-shader/tests/pc-fixtures/root-cbv-overflow-cs.dxbc");
            let plan = larp_shader::emit::translate_pc(container).expect("translate the 4-root-CBV compute shader");
            let shader = PcCachedShader::from_translate_plan(&plan, sampler_policy(false), feature_policy(0))
                .expect("cacheable plan");
            let semantic_id = larp_shader::emit::PcSourceKey::DemotedRootCbv { slot: 3 }.semantic_id();
            assert!(shader.binding_sources.contains(&(semantic_id, PcBindingSourceDesc::DemotedRootCbv { slot: 3 })));
            assert!(
                shader.binding_sources.iter().all(|(_, source)| !matches!(source, PcBindingSourceDesc::RootDescriptor { .. })),
                "{:?}",
                shader.binding_sources
            );
            let decoded = decode_pc_shader(&encode_pc_shader(&shader), Some(&shader.identity)).expect("PC shader roundtrip");
            assert_eq!(decoded, shader);
            decoded.pipeline_meta().expect("pipeline meta accepts the demoted root CBV source");
        }

        #[test]
        fn pc_cache_codec_roundtrip_and_pack_lookup() {
            let valid_dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 2, 2), (2, 0, 4, 4), (2, 0, 5, 5)]);
            let shader = sample_pc_shader(valid_dxil, false, 0x0007_0366);
            let encoded = encode_pc_shader(&shader);
            let decoded = decode_pc_shader(&encoded, Some(&shader.identity)).expect("PC codec roundtrip");
            assert_eq!(decoded, shader);

            let dir = std::env::temp_dir().join(format!("larp-pc-cache-rt-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let cache = Cache::open(dir.clone()).expect("open temp cache");
            let container_hash = *blake3::hash(b"pc-test-container").as_bytes();
            store_pc_packed_in(&cache, &container_hash, 0, &shader).expect("store PC packed");
            let loaded = lookup_pc_packed_in(&cache, &container_hash, 0, &shader.identity)
                .expect("lookup PC packed");
            assert_eq!(loaded, shader);

            // Different sampler policy (aniso16) or feature policy MUST miss/reject.
            let mut diff_sampler = shader.identity;
            diff_sampler.sampler_policy_hash = crate::pipeline::samplers::pc_sampler_policy_hash(true);
            assert_eq!(
                decode_pc_shader(&encoded, Some(&diff_sampler)),
                Err(PcCacheError::SamplerPolicyMismatch)
            );
            assert!(matches!(
                lookup_pc_packed_in(&cache, &container_hash, 0, &diff_sampler),
                Err(PcCacheError::AliasMissing)
            ));

            let _ = std::fs::remove_dir_all(&dir);
        }

        fn v3_identity_version_digest(id: &PcCacheIdentity) -> [u8; 32] {
            let mut h = blake3::Hasher::new();
            h.update(b"larp-pc-cache-version-v3\0");
            h.update(&id.abi_version.to_le_bytes());
            h.update(&id.abi_digest);
            h.update(&id.root_blob_sha256);
            h.update(&id.sampler_policy_hash);
            h.update(&id.device_feature_policy.to_le_bytes());
            *h.finalize().as_bytes()
        }

        fn store_pc_under_version(
            cache: &Cache,
            version_digest: &[u8; 32],
            container_hash: &[u8; 32],
            shader: &PcCachedShader,
        ) -> CacheKey {
            let input = pc_key_input_versioned(version_digest, container_hash, 0, &shader.identity);
            let target_key = CacheKey::new(&PcBlobWriter { tag: PC_SHADER_WRITER, payload: None }, &input);
            let alias_key = CacheKey::new(&PcBlobWriter { tag: PC_ALIAS_WRITER, payload: None }, &input);
            write_pc_checked(cache, PC_SHADER_WRITER, &input, &seal_pc(&target_key, shader))
                .expect("store stale PC record");
            write_pc_checked(cache, PC_ALIAS_WRITER, &input, &seal_pc_alias(&alias_key, &target_key, &shader.identity))
                .expect("store stale PC alias");
            alias_key
        }

        #[test]
        fn pc_cache_serves_a_record_only_under_the_compute_bank_it_was_made_with() {
            use larp_shader::emit::{CsBank0, with_cs_bank0};
            let valid_dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 2, 2), (2, 0, 4, 4), (2, 0, 5, 5)]);
            let shader = sample_pc_shader(valid_dxil, false, 0x0007_0366);
            let container_hash = *blake3::hash(b"pc-bank0-container").as_bytes();
            let banks = [(false, false), (true, false), (true, true)].map(|(bank, root)| CsBank0::resolve(bank, root));
            for made in banks {
                let dir = temp_dir(&format!("bank0-{}-{}", made.s23(), made.single_root()));
                let cache = Cache::open(dir.clone()).expect("open temp cache");
                with_cs_bank0(made, || store_pc_packed_in(&cache, &container_hash, 0, &shader)).expect("store PC record");
                for read in banks {
                    let found = with_cs_bank0(read, || lookup_pc_packed_in(&cache, &container_hash, 0, &shader.identity));
                    if read == made {
                        assert_eq!(found.expect("the same bank reads its record"), shader);
                    } else {
                        assert!(matches!(found, Err(PcCacheError::AliasMissing)), "{made:?} record served to {read:?}");
                    }
                }
                let _ = std::fs::remove_dir_all(&dir);
            }
        }

        #[test]
        fn pc_pass_key_follows_the_composite_hooks_of_the_programs_that_take_them() {
            use larp_shader_abi::emit::hdr_join::{BLITS, PROGRAMS, Settings};
            let distinct = |program: u64| {
                let mut stage = [7; 32];
                stage[..8].copy_from_slice(&program.to_be_bytes());
                let key = PcPassKey::new(PcPipelineFamily::Graphics, vec![[3; 32], stage], PcVariant::Stock);
                let hooks = [(false, false), (false, true), (true, false), (true, true)];
                let digests = hooks.map(|(join, vignette_off)| key.digest_with(Settings { join, vignette_off }));
                std::collections::BTreeSet::from(digests).len()
            };
            assert!(PROGRAMS.iter().all(|&program| distinct(program) == 3));
            assert!(BLITS.iter().all(|&program| distinct(program) == 2));
            assert_eq!(distinct(0x1234_5678_9abc_def0), 1);
        }

        fn rerun_alone(env: &[(&str, &str)]) {
            let mut child = std::process::Command::new(std::env::current_exe().expect("test executable"));
            child.args(["--exact", std::thread::current().name().expect("test name"), "--nocapture"]);
            for name in ["LARP_HDR", "LARP_VIGNETTE", "LARP_NO_VIGNETTE", "LARP_VIGNETTE_RUNTIME", "LARP_CS_S23_SINGLE_BANK", "LARP_CS_SINGLE_ROOT"] {
                child.env_remove(name);
            }
            let ran = child.envs(env.iter().copied()).output().expect("run the test alone");
            assert!(ran.status.success(), "{env:?}: {}{}", String::from_utf8_lossy(&ran.stdout), String::from_utf8_lossy(&ran.stderr));
        }

        #[test]
        fn a_first_live_pipeline_reads_the_feature_policy_the_pack_was_baked_with() {
            use larp_shader_abi::emit::sites::{TrianglePositions, set_host_rt, set_host_rt_mode};
            use larp_shader_abi::emit::{set_host_max_wave, set_host_native_16bit};
            const START: &str = "LARP_TEST_FEATURE_POLICY_START";
            let Ok(start) = std::env::var(START) else {
                return ["pack", "live", "unqualified"].into_iter().for_each(|start| rerun_alone(&[(START, start)]));
            };
            set_host_max_wave(32);
            set_host_native_16bit(true);
            let op98 = || set_host_rt_mode(true, TrianglePositions::NvapiOp98, false);
            let feature = match start.as_str() {
                "pack" => {
                    op98();
                    pack_feature_policy()
                }
                "live" => {
                    set_host_rt(true, false, false);
                    live_policies(true, op98).1
                }
                _ => {
                    set_host_rt(true, false, false);
                    feature_policy(PC_PACK_MESH_TIER)
                }
            };
            assert_eq!(feature, if start == "unqualified" { 0x1b_a366 } else { 0x1f_a366 }, "{start}");
        }

        #[cfg(feature = "runtime-shader-compiler")]
        #[test]
        fn a_direct_translation_settles_its_hooks_or_refuses_other_ones() {
            use larp_shader::emit::{CsBank0, cs_bank0, set_cs_bank0};
            use larp_shader_abi::emit::hdr_join::{self, Settings};
            const SETTLED: &str = "LARP_TEST_TRANSLATION_HOOKS";
            let Ok(settled) = std::env::var(SETTLED) else {
                rerun_alone(&[(SETTLED, "nothing")]);
                rerun_alone(&[(SETTLED, "nothing"), ("LARP_HDR", "1")]);
                rerun_alone(&[(SETTLED, "hooks")]);
                return rerun_alone(&[(SETTLED, "bank")]);
            };
            let container = &include_bytes!("../../larp-shader/tests/pc-fixtures/root-cbv-overflow-cs.dxbc")[..];
            let key = PcPassKey {
                family: PcPipelineFamily::Compute,
                stage_hashes: vec![*blake3::hash(container).as_bytes()],
                variant: PcVariant::Stock,
            };
            let translate = || translate_pc_pass(&key, &[container], [0; 32], 0);
            let refused = match settled.as_str() {
                "hooks" => {
                    hdr_join::set(true, false);
                    "composite hooks settled"
                }
                "bank" => {
                    set_cs_bank0(CsBank0::resolve(true, false));
                    "compute bank 0 settled"
                }
                _ => {
                    assert_eq!((hdr_join::settings(), cs_bank0()), Default::default());
                    translate().expect("a direct translation");
                    let join = std::env::var_os("LARP_HDR").is_some();
                    assert_eq!(hdr_join::settings(), Settings { join, vignette_off: true });
                    return assert_eq!(cs_bank0(), CsBank0::resolve(true, true));
                }
            };
            assert!(translate().expect_err("settled otherwise").contains(refused));
            let dir = temp_dir("settled-otherwise");
            assert!(PcPackWriter::open(&dir).err().expect("settled otherwise").contains(refused));
        }

        #[test]
        fn a_pack_holds_one_key_for_each_start_of_a_hooked_program_and_one_for_the_rest() {
            use larp_shader_abi::emit::hdr_join::{BLITS, PROGRAMS, Settings, pack_settings, settings, with_settings};
            let _ = crate::hdr::hdr_enabled();
            let [sdr, hdr] = [false, true].map(|join| Settings { join, vignette_off: true });
            for settled in [sdr, hdr] {
                for &program in PROGRAMS.iter().chain(BLITS) {
                    let mut stage = [7; 32];
                    stage[..8].copy_from_slice(&program.to_be_bytes());
                    let key = PcPassKey::new(PcPipelineFamily::Graphics, vec![[3; 32], stage], PcVariant::Stock);
                    let baked = pack_settings(&[0x0303, program], settled);
                    let starts = [sdr, hdr, Settings::default()];
                    let expected = &starts[..if PROGRAMS.contains(&program) { 3 } else { 2 }];
                    assert_eq!(baked, expected);
                    let before = settings();
                    let digests = baked.iter().map(|&start| with_settings(start, || key.digest()));
                    assert!(digests.eq(expected.iter().map(|&start| key.digest_with(start))));
                    assert_eq!(settings(), before);
                    assert_ne!(key.digest_with(sdr), key.digest_with(hdr));
                }
                assert_eq!(pack_settings(&[0x0303, 0x0404], settled), [settled]);
            }
        }

        #[test]
        fn a_baked_pack_and_a_native_start_key_one_container_alike() {
            use larp_shader_abi::pc::{PcRawCheck, PcTargetPolicy, pc_elide_proven_clamps, pc_hybrid_b4b5};
            let valid_dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 2, 2), (2, 0, 4, 4), (2, 0, 5, 5)]);
            let shader = sample_pc_shader(valid_dxil, false, 0x0007_0366);
            let container_hash = *blake3::hash(b"pc-baked-and-live-container").as_bytes();
            let alias = |policy| {
                let version = pc_compiler_digest(
                    &larp_shader_abi::TRANSLATOR_SOURCE_DIGEST,
                    &shader.identity,
                    pc_hybrid_b4b5(),
                    pc_elide_proven_clamps(),
                    policy,
                );
                pc_key_input_versioned(&version, &container_hash, 0, &shader.identity)
            };
            let live = alias(PcTargetPolicy::at_start(None, false));
            assert_eq!(alias(PcTargetPolicy::NATIVE), live);
            let mismatched = PcTargetPolicy { raw_check: PcRawCheck::LoopG1G2, ..PcTargetPolicy::NATIVE };
            assert_ne!(alias(mismatched), live);
        }

        #[test]
        fn pc_cache_never_reuses_records_from_other_versions_or_compiler_modes() {
            let valid_dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 2, 2), (2, 0, 4, 4), (2, 0, 5, 5)]);
            let shader = sample_pc_shader(valid_dxil, false, 0x0007_0366);
            let other_translator = *blake3::hash(b"larp-translator-before-signed-image-atomics").as_bytes();
            assert_ne!(other_translator, larp_shader_abi::TRANSLATOR_SOURCE_DIGEST);
            use larp_shader_abi::pc::{PcHybridB4B5, pc_elide_proven_clamps, pc_hybrid_b4b5};
            use larp_shader_abi::pc::{PcRawCheck, PcTargetPolicy, pc_target_policy};
            let for_target = |mode, clamps, policy| {
                pc_compiler_digest(&larp_shader_abi::TRANSLATOR_SOURCE_DIGEST, &shader.identity, mode, clamps, policy)
            };
            let digest = |mode, clamps| for_target(mode, clamps, pc_target_policy());
            let wine = PcTargetPolicy { raw_check: PcRawCheck::G1, exact_raw_bounds: false };
            let native = PcTargetPolicy::NATIVE;
            let policy_key = |policy| for_target(pc_hybrid_b4b5(), pc_elide_proven_clamps(), policy);
            assert_ne!(policy_key(native), policy_key(wine));
            assert_ne!(policy_key(native), policy_key(PcTargetPolicy { exact_raw_bounds: false, ..native }));
            let other = if pc_target_policy() == native { wine } else { native };
            let mut stale_versions = vec![
                ("other target", policy_key(other)),
                ("v3", v3_identity_version_digest(&shader.identity)),
                ("other translator", identity_version_digest_for(&other_translator, &shader.identity)),
                ("other clamp mode", digest(pc_hybrid_b4b5(), !pc_elide_proven_clamps())),
            ];
            for mode in [PcHybridB4B5::MaterialRecords, PcHybridB4B5::Selective, PcHybridB4B5::All, PcHybridB4B5::NonMat] {
                if mode != pc_hybrid_b4b5() {
                    stale_versions.push((mode.as_str(), digest(mode, pc_elide_proven_clamps())));
                }
            }
            if larp_shader_abi::TRANSLATOR_DIGEST != larp_shader_abi::TRANSLATOR_SOURCE_DIGEST {
                let stock = identity_version_digest_for(&larp_shader_abi::TRANSLATOR_DIGEST, &shader.identity);
                stale_versions.push(("stock translator", stock));
            }
            let z1_translator = [
                0x13, 0xfe, 0x0f, 0x9c, 0xbb, 0x70, 0xf1, 0x9c, 0x3e, 0x4d, 0x36, 0xd3, 0x5d, 0x6f, 0x4c, 0xcc,
                0x93, 0xad, 0xf3, 0x57, 0x82, 0x81, 0xe5, 0xb3, 0x9f, 0xda, 0x6f, 0x8b, 0x7f, 0x8b, 0xdc, 0xf4,
            ];
            stale_versions.push(("Z1 before fixed raw SRVs", identity_version_digest_for(&z1_translator, &shader.identity)));
            let current = identity_version_digest(&shader.identity);
            assert_eq!(current, identity_version_digest_for(&larp_shader_abi::TRANSLATOR_SOURCE_DIGEST, &shader.identity));

            for (label, stale) in stale_versions {
                assert_ne!(stale, current, "{label} version digest must differ from the current one");
                let dir = std::env::temp_dir().join(format!(
                    "larp-pc-cache-stale-{}-{}",
                    label.replace(' ', "-"),
                    std::process::id()
                ));
                let _ = std::fs::remove_dir_all(&dir);
                let cache = Cache::open(dir.clone()).expect("open temp cache");
                let container_hash = *blake3::hash(b"pc-stale-container").as_bytes();
                let stale_alias = store_pc_under_version(&cache, &stale, &container_hash, &shader);

                let stale_bytes = cache.get_bytes(&stale_alias).expect("stale alias stored");
                let stale_target = parse_pc_alias(&stale_alias, &stale_bytes, &shader.identity)
                    .expect("stale alias still parses under its own key");
                assert!(cache.get_bytes(&stale_target).is_some(), "{label} record stored");

                assert!(
                    matches!(
                        lookup_pc_packed_in(&cache, &container_hash, 0, &shader.identity),
                        Err(PcCacheError::AliasMissing)
                    ),
                    "{label} PC cache record must never be served to the current translator"
                );
                let link_key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[&b"pc-stale-container"[..]], PcVariant::Stock);
                let mut stale_link = stale.to_vec();
                stale_link.extend_from_slice(&link_key.digest());
                stale_link.extend_from_slice(&link_key.variant.tag().to_le_bytes());
                assert_ne!(stale_link, link_input(&link_key, &shader.identity), "{label} link input must differ");

                store_pc_packed_in(&cache, &container_hash, 0, &shader).expect("store current PC record");
                assert_eq!(
                    lookup_pc_packed_in(&cache, &container_hash, 0, &shader.identity).expect("current lookup"),
                    shader
                );
                let _ = std::fs::remove_dir_all(&dir);
            }
        }

        #[test]
        fn pc_cache_strictly_rejects_legacy_v082_alias_and_vsh4_blob() {
            let valid_dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 4, 4)]);
            let shader = sample_pc_shader(valid_dxil, false, 0x0007_0366);
            let container_hash = *blake3::hash(b"legacy-alias-poison-test").as_bytes();

            // 1. Direct legacy VSH4 payload fed into decode_pc_shader MUST fail with LegacyFormatRejected.
            let legacy_host = super::super::title_numbered(HwStage::Cs);
            let legacy_vsh4 = super::super::encode(&legacy_host);
            assert_eq!(
                decode_pc_shader(&legacy_vsh4, Some(&shader.identity)),
                Err(PcCacheError::LegacyFormatRejected)
            );

            // 2. Poisoning a PC alias slot with a legacy v0.8.2 pack_alias payload MUST be rejected!
            let dir = std::env::temp_dir().join(format!("larp-pc-cache-neg-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let cache = Cache::open(dir.clone()).expect("open temp cache");
            let input = pc_key_input(&container_hash, 0, &shader.identity);
            let alias_key = pc_alias_key(&container_hash, 0, &shader.identity);
            let target_key = pc_cache_key(&container_hash, 0, &shader.identity);

            // Case A: Legacy v0.8.2 pack_alias bytes sealed under legacy tag written at alias_key.
            let legacy_alias_payload = larp_shader_abi::pack_alias::payload(
                target_key.as_bytes(),
                larp_shader_abi::pack_alias::NativeFacts::default(),
            );
            let legacy_sealed = [
                &super::super::record_tag(&alias_key, &legacy_alias_payload).as_bytes()[..],
                &legacy_alias_payload,
            ]
            .concat();
            write_pc_bytes(&cache, "larp-pc-alias-v3", &input, &legacy_sealed);
            assert!(
                lookup_pc_packed_in(&cache, &container_hash, 0, &shader.identity).is_err(),
                "legacy v0.8.2 alias must be rejected"
            );

            // Case B: Valid PCA6 alias pointing to a legacy VSH4 blob sealed with PC record tag!
            let valid_pc_alias = seal_pc_alias(&alias_key, &target_key, &shader.identity);
            let poisoned_target_tag = tag_for(PC_RECORD_TAG_DOMAIN, &target_key, &legacy_vsh4);
            let poisoned_target = [&poisoned_target_tag.as_bytes()[..], &legacy_vsh4].concat();
            write_pc_bytes(&cache, "larp-pc-alias-v3", &input, &valid_pc_alias);
            write_pc_bytes(&cache, "larp-pc-shader-v3", &input, &poisoned_target);
            assert_eq!(
                lookup_pc_packed_in(&cache, &container_hash, 0, &shader.identity),
                Err(PcCacheError::LegacyFormatRejected)
            );

            // Case C: Valid VPC6 wrapper containing legacy space1 t252 DXIL MUST be rejected!
            let legacy_dxil = synthetic_pc_dxil_for_test(6, 6, &[(4, 1, 252, 252)]);
            let bad_shader = sample_pc_shader(legacy_dxil, false, 0x0007_0366);
            let bad_encoded = encode_pc_shader(&bad_shader);
            assert!(matches!(
                decode_pc_shader(&bad_encoded, Some(&bad_shader.identity)),
                Err(PcCacheError::InvalidPcDxil(_))
            ));

            let _ = std::fs::remove_dir_all(&dir);
        }

        fn pass_fixture() -> (PcPassKey, PcCachedShader) {
            let dxil = synthetic_pc_dxil_for_test(6, 6, &[(2, 0, 2, 2), (2, 0, 4, 4), (2, 0, 5, 5)]);
            let shader = sample_pc_shader(dxil, false, 0x0007_0366);
            let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[b"pc-pass-container"], PcVariant::Stock);
            (key, shader)
        }

        fn temp_dir(tag: &str) -> std::path::PathBuf {
            let dir = std::env::temp_dir().join(format!("larp-pc-pass-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            dir
        }

        #[test]
        fn pc_pass_store_and_lookup_roundtrip_without_knowing_link_hash() {
            let (key, shader) = pass_fixture();
            let dir = temp_dir("rt");
            let cache = Cache::open(dir.clone()).expect("open temp cache");
            assert_eq!(
                lookup_pc_pass_in(&cache, &key, shader.identity.sampler_policy_hash, 0x0007_0366),
                Err(PcCacheError::AliasMissing)
            );
            store_pc_pass_in(&cache, &key, std::slice::from_ref(&shader)).expect("store pass");
            let loaded = lookup_pc_pass_in(&cache, &key, shader.identity.sampler_policy_hash, 0x0007_0366)
                .expect("pass lookup");
            assert_eq!(loaded, vec![shader.clone()]);
            assert_eq!(loaded[0].pipeline_meta().map(|m| m.to_pass_layout()), Ok(shader.pass_layout.clone()));
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn pc_pass_runtime_counts_one_miss_then_one_hit() {
            const CHILD: &str = "LARP_TEST_PC_COUNTS";
            if std::env::var_os(CHILD).is_none() {
                let child = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                    .env(CHILD, "1")
                    .output().unwrap();
                let log = String::from_utf8_lossy(&child.stdout);
                assert!(child.status.success() && log.contains("1 passed;"),
                    "{log}{}", String::from_utf8_lossy(&child.stderr));
                return;
            }
            let (key, shader) = pass_fixture();
            let lookup = || lookup_pc_pass(&key, shader.identity.sampler_policy_hash, shader.identity.device_feature_policy);
            let quiet = || lookup_pc_pass_counted(&key, shader.identity.sampler_policy_hash, shader.identity.device_feature_policy, false);
            assert_eq!(lookup(), Err(PcCacheError::CacheUnavailable));
            assert_eq!(crate::shader_cache::counts(), (0, 0));
            crate::shader_cache::use_shader_cache(temp_dir("counts"));
            assert_eq!(quiet(), Err(PcCacheError::AliasMissing));
            assert_eq!(crate::shader_cache::counts(), (0, 0));
            assert_eq!(lookup(), Err(PcCacheError::AliasMissing));
            assert_eq!(crate::shader_cache::counts(), (0, 1));
            store_pc_pass(&key, std::slice::from_ref(&shader)).unwrap();
            assert_eq!(lookup().unwrap(), std::slice::from_ref(&shader));
            assert_eq!(crate::shader_cache::counts(), (1, 1));
            assert_eq!(quiet().unwrap(), [shader]);
            assert_eq!(crate::shader_cache::counts(), (2, 1));
        }

        #[test]
        fn pc_pass_concurrent_prewarm_preserves_published_records() {
            let (key, shader) = pass_fixture();
            let sampler = shader.identity.sampler_policy_hash;
            let feature = shader.identity.device_feature_policy;
            let unlinked = PcCacheIdentity::current([0; 32], sampler, feature);
            assert_eq!(pc_link_key(&key, &shader.identity), pc_link_key(&key, &unlinked));
            let dir = temp_dir("concurrent");
            let cache = Cache::open(dir.clone()).unwrap();
            let shaders = std::slice::from_ref(&shader);
            store_pc_pass_in(&cache, &key, shaders).unwrap();
            let start = std::sync::Barrier::new(12);
            std::thread::scope(|scope| {
                for _ in 0..12 {
                    scope.spawn(|| {
                        start.wait();
                        store_pc_pass_in(&cache, &key, shaders).unwrap();
                        assert_eq!(lookup_pc_pass_in(&cache, &key, sampler, feature).unwrap(), shaders);
                    });
                }
            });
            cache.flush().unwrap();
            drop(cache);
            let reader = Cache::open(dir.clone()).unwrap();
            assert_eq!(lookup_pc_pass_in(&reader, &key, sampler, feature).unwrap(), shaders);
            drop(reader);
            let _ = std::fs::remove_dir_all(dir);
        }

        #[test]
        fn pc_pass_lookup_separates_variant_stage_sampler_and_feature_policy() {
            let (key, shader) = pass_fixture();
            let dir = temp_dir("sep");
            let cache = Cache::open(dir.clone()).expect("open temp cache");
            store_pc_pass_in(&cache, &key, std::slice::from_ref(&shader)).expect("store pass");
            let sampler = shader.identity.sampler_policy_hash;
            for other in [
                key.with_variant(PcVariant::Quad),
                key.with_variant(PcVariant::RectMesh),
                key.with_variant(PcVariant::RectExpand),
                key.with_variant(PcVariant::RectListExpand),
                key.with_variant(PcVariant::RectExpandVertexBuffer),
                key.with_variant(PcVariant::RectMeshQuad),
                key.with_variant(PcVariant::RrRaw { keep: 0x444 }),
                key.with_variant(PcVariant::RrDistantCurrent),
                key.with_variant(PcVariant::RrStrip { weight_bits: 0.5f32.to_bits() }),
                PcPassKey::of_containers(PcPipelineFamily::Compute, &[b"another-container"], PcVariant::Stock),
                PcPassKey::new(PcPipelineFamily::Graphics, key.stage_hashes.clone(), PcVariant::Stock),
            ] {
                assert_eq!(lookup_pc_pass_in(&cache, &other, sampler, 0x0007_0366), Err(PcCacheError::AliasMissing));
            }
            assert_eq!(
                lookup_pc_pass_in(&cache, &key, crate::pipeline::samplers::pc_sampler_policy_hash(true), 0x0007_0366),
                Err(PcCacheError::AliasMissing)
            );
            assert_eq!(lookup_pc_pass_in(&cache, &key, sampler, 0x0007_0367), Err(PcCacheError::AliasMissing));
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn distant_current_keys_only_its_own_records() {
            let identity = PcCacheIdentity::current([9; 32], [5; 32], 0);
            let code = [b"compute".as_slice()];
            let stock = PcPassKey::of_containers(PcPipelineFamily::Compute, &code, PcVariant::Stock);
            let current = stock.with_variant(PcVariant::RrDistantCurrent);
            let hash = &stock.stage_hashes[0];
            let version = identity_version_digest(&identity);
            let stock_input = pc_key_input_versioned(&version, hash, 0, &identity);
            assert_eq!(pc_key_input(hash, stock.variant.tag(), &identity), stock_input);
            assert_ne!(pc_key_input(hash, current.variant.tag(), &identity), stock_input);
            assert_ne!(pc_link_key(&stock, &identity), pc_link_key(&current, &identity));
            assert!(!larp_shader_abi::SCOPED_DIGESTS.iter().any(|&(name, _)| name == "emit/distant_shadow.rs"));
        }

        #[test]
        fn pc_pass_variant_tags_are_distinct() {
            let variants = [
                PcVariant::Stock,
                PcVariant::Quad,
                PcVariant::RectMesh,
                PcVariant::RectExpand,
                PcVariant::RectListExpand,
                PcVariant::RectExpandVertexBuffer,
                PcVariant::RectMeshQuad,
                PcVariant::RrRaw { keep: 0x444 },
                PcVariant::RrRaw { keep: 0 },
                PcVariant::RrHashed,
                PcVariant::RrDistantCurrent,
                PcVariant::RrStrip { weight_bits: 0.5f32.to_bits() },
                PcVariant::RrStrip { weight_bits: 0.25f32.to_bits() },
            ];
            let tags: std::collections::HashSet<u32> = variants.iter().map(|v| v.tag()).collect();
            assert_eq!(tags.len(), variants.len());
            use larp_shader_abi::emit::RrRtBlend;
            assert_eq!(PcVariant::rr_strip(RrRtBlend::Off), None);
            for blend in [RrRtBlend::Raw, RrRtBlend::Strip(0.5), RrRtBlend::Strip(0.0)] {
                assert_eq!(PcVariant::rr_strip(blend).and_then(PcVariant::rr_blend), Some(blend));
            }
            assert_ne!(PcVariant::rr_strip(RrRtBlend::Raw), PcVariant::rr_strip(RrRtBlend::Strip(0.0)));
        }

        fn subobject(kind: u32, value: i32) -> Vec<u8> {
            [kind.to_le_bytes(), 4u32.to_le_bytes(), value.to_le_bytes()].concat()
        }

        #[test]
        fn pc_pass_tuples_order_stages_and_read_rectangles_from_recipe_state() {
            use larp_pipeline::catalog::Recipe;
            let rectangles = [subobject(10, 0), subobject(14, 19)].concat();
            let graphics = Recipe { shaders: vec![(1, 0xbb), (0, 0xaa)], state: Some(rectangles.clone()) };
            let rect_pass =
                PcPassTuple { family: PcPipelineFamily::Graphics, programs: vec![0xaa, 0xbb], rectangles: true };
            assert_eq!(PcPassTuple::of_recipe(&graphics), Some(rect_pass.clone()));
            let triangles = Recipe { shaders: vec![(0, 0xaa), (1, 0xbb)], state: Some(subobject(14, 3)) };
            assert_eq!(PcPassTuple::of_recipe(&triangles), Some(PcPassTuple { rectangles: false, ..rect_pass.clone() }));
            let untopologized = Recipe { shaders: vec![(0, 0xaa)], state: Some(subobject(10, 19)) };
            assert_eq!(PcPassTuple::of_recipe(&untopologized).map(|t| t.rectangles), Some(false));
            let mesh = Recipe { shaders: vec![(1, 0xbb), (7, 0xcc)], state: Some(rectangles) };
            assert_eq!(
                PcPassTuple::of_recipe(&mesh),
                Some(PcPassTuple { family: PcPipelineFamily::Mesh, programs: vec![0xcc, 0xbb], rectangles: false })
            );
            let compute = Recipe { shaders: vec![(5, 0xdd)], state: None };
            assert_eq!(
                PcPassTuple::of_recipe(&compute),
                Some(PcPassTuple { family: PcPipelineFamily::Compute, programs: vec![0xdd], rectangles: false })
            );
            for refused in [vec![(0, 0xaa), (4, 0xee), (1, 0xbb)], vec![(1, 0xbb)], vec![(5, 0xdd), (1, 0xbb)]] {
                assert_eq!(PcPassTuple::of_recipe(&Recipe { shaders: refused.clone(), state: None }), None, "{refused:?}");
            }
            assert_eq!(PcPassTuple::parse("pixel:bb vertex:aa rectangles"), Ok(Some(rect_pass)));
            assert_eq!(PcPassTuple::parse("  "), Ok(None));
            for bad in ["vertex", "vertex:zz", "geometry:aa", "rectangles", "pixel:bb"] {
                assert!(PcPassTuple::parse(bad).is_err(), "{bad}");
            }
        }

        #[test]
        fn pc_pass_tuples_read_from_catalogs_and_manifests() {
            use larp_pipeline::catalog::{MASTER_FILE, RECIPES_FILE, Recipe, encode, recipe_list};
            let dir = temp_dir("tuples");
            std::fs::create_dir_all(&dir).expect("temp dir");
            let graphics = Recipe { shaders: vec![(0, 0xaa), (1, 0xbb)], state: Some(subobject(14, 19)) };
            let compute = Recipe { shaders: vec![(5, 0xdd)], state: None };
            let geometry = Recipe { shaders: vec![(0, 0xaa), (4, 0xee)], state: Some(subobject(14, 3)) };
            let recipes = [graphics.clone(), compute.clone(), geometry];
            let expected: Vec<PcPassTuple> = [&graphics, &compute].into_iter().filter_map(PcPassTuple::of_recipe).collect();
            std::fs::write(dir.join(RECIPES_FILE), recipe_list(&recipes)).expect("recipes");
            let mut listed = PcPassTuple::read_catalog(&dir.join(RECIPES_FILE)).expect("recipe list").expect("a catalog");
            assert_eq!(listed, expected);
            let (master, _) = encode(&recipes.iter().cloned().collect()).expect("master");
            std::fs::write(dir.join(MASTER_FILE), master).expect("master file");
            listed = PcPassTuple::read_catalog(&dir.join(MASTER_FILE)).expect("master list").expect("a catalog");
            listed.sort_by_key(|tuple| tuple.programs.clone());
            assert_eq!(listed, expected);
            std::fs::write(dir.join("other.bin"), b"VICPSOS1").expect("other");
            assert_eq!(PcPassTuple::read_catalog(&dir.join("other.bin")), Ok(None));
            std::fs::write(dir.join(RECIPES_FILE), b"VICPSHD1").expect("foreign");
            assert!(PcPassTuple::read_catalog(&dir.join(RECIPES_FILE)).is_err());
            let manifest = dir.join("passes.txt");
            std::fs::write(&manifest, "vertex:aa pixel:bb rectangles\n\ncompute:dd\n").expect("manifest");
            assert_eq!(PcPassTuple::read_manifest(&manifest), Ok(expected));
            std::fs::write(&manifest, "compute:dd\ngeometry:ee\n").expect("bad manifest");
            let refused = PcPassTuple::read_manifest(&manifest).expect_err("a geometry pass");
            assert!(refused.contains("passes.txt:2:"), "{refused}");
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn pc_pass_variants_cover_rr_keeps_strip_blends_and_rect_modes() {
            use larp_shader_abi::emit::rr::{RR_RAW_CULL, RR_RAW_OPAQUE};
            use larp_shader_abi::emit::{RT_OPAQUE_TEMPORAL_RESOLVE, RrRtBlend};
            let compute =
                |program| PcPassTuple { family: PcPipelineFamily::Compute, programs: vec![program], rectangles: false };
            assert_eq!(
                compute(RR_RAW_CULL).variants(&[0x444, 0x123, 0x1444], RrRtBlend::Off),
                vec![PcVariant::Stock, PcVariant::RrRaw { keep: 0x444 }, PcVariant::RrRaw { keep: 0x123 }]
            );
            assert_eq!(
                compute(RR_RAW_OPAQUE).variants(&[0x444, 0x123], RrRtBlend::Off),
                vec![PcVariant::Stock, PcVariant::RrHashed, PcVariant::RrRaw { keep: 0 }]
            );
            let strip = |blend| PcVariant::rr_strip(blend).expect("a strip blend");
            assert_eq!(
                compute(RT_OPAQUE_TEMPORAL_RESOLVE).variants(&[0x444], RrRtBlend::Strip(0.5)),
                vec![PcVariant::Stock, strip(RrRtBlend::Raw), strip(RrRtBlend::Strip(0.0)), strip(RrRtBlend::Strip(0.5))]
            );
            assert_eq!(
                compute(RT_OPAQUE_TEMPORAL_RESOLVE).variants(&[0x444], RrRtBlend::Off),
                vec![PcVariant::Stock, strip(RrRtBlend::Raw), strip(RrRtBlend::Strip(0.0))]
            );
            assert_eq!(compute(0x1234).variants(&[0x444], RrRtBlend::Raw), vec![PcVariant::Stock]);
            for program in crate::pipeline::DISTANT_CURRENT_PROGRAMS {
                assert_eq!(
                    compute(program).variants(&[], RrRtBlend::Off),
                    vec![PcVariant::Stock, PcVariant::RrDistantCurrent],
                );
            }
            let graphics = PcPassTuple { family: PcPipelineFamily::Graphics, programs: vec![0xaa, 0xbb], rectangles: true };
            assert_eq!(
                graphics.variants(&[0x444], RrRtBlend::Off),
                vec![
                    PcVariant::Stock,
                    PcVariant::Quad,
                    PcVariant::RectExpand,
                    PcVariant::RectExpandVertexBuffer,
                    PcVariant::RectMesh,
                    PcVariant::RectListExpand,
                    PcVariant::RectMeshQuad,
                ]
            );
            let triangles = PcPassTuple { rectangles: false, ..graphics };
            assert_eq!(triangles.variants(&[0x444], RrRtBlend::Off), vec![PcVariant::Stock, PcVariant::Quad]);
            let depth_only = PcPassTuple { programs: vec![0xaa], ..triangles };
            assert_eq!(depth_only.variants(&[0x444], RrRtBlend::Off), vec![PcVariant::Stock, PcVariant::Quad]);
            let mesh = PcPassTuple { family: PcPipelineFamily::Mesh, ..depth_only };
            assert_eq!(mesh.variants(&[0x444], RrRtBlend::Off), vec![PcVariant::Stock, PcVariant::Quad]);
            assert_eq!(PcVariant::rr_raw(RR_RAW_CULL, 0xf123), PcVariant::RrRaw { keep: 0x123 });
            assert_eq!(PcVariant::rr_raw(RR_RAW_OPAQUE, 0x444), PcVariant::RrRaw { keep: 0 });
            assert!(pack_rr_keeps().expect("pack keeps").contains(&0x444));
        }

        #[test]
        fn pc_pass_link_record_refuses_legacy_and_foreign_payloads() {
            let (key, shader) = pass_fixture();
            let dir = temp_dir("link");
            let cache = Cache::open(dir.clone()).expect("open temp cache");
            store_pc_pass_in(&cache, &key, std::slice::from_ref(&shader)).expect("store pass");
            let unlinked = PcCacheIdentity::current([0; 32], shader.identity.sampler_policy_hash, 0x0007_0366);
            let link_key = pc_link_key(&key, &unlinked);
            let input = link_input(&key, &unlinked);
            let legacy_payload = larp_shader_abi::pack_alias::payload(
                link_key.as_bytes(),
                larp_shader_abi::pack_alias::NativeFacts::default(),
            );
            let legacy = [&tag_for(PC_LINK_TAG_DOMAIN, &link_key, &legacy_payload).as_bytes()[..], &legacy_payload].concat();
            write_pc_bytes(&cache, PC_LINK_WRITER, &input, &legacy);
            assert_eq!(
                lookup_pc_pass_in(&cache, &key, shader.identity.sampler_policy_hash, 0x0007_0366),
                Err(PcCacheError::LegacyFormatRejected)
            );
            let legacy_vsh4 = super::super::encode(&super::super::title_numbered(HwStage::Cs));
            let vsh4 = [&tag_for(PC_LINK_TAG_DOMAIN, &link_key, &legacy_vsh4).as_bytes()[..], &legacy_vsh4].concat();
            write_pc_bytes(&cache, PC_LINK_WRITER, &input, &vsh4);
            assert_eq!(
                lookup_pc_pass_in(&cache, &key, shader.identity.sampler_policy_hash, 0x0007_0366),
                Err(PcCacheError::LegacyFormatRejected)
            );
            let sealed = seal_pc_link(&link_key, &key, &shader.identity);
            let mut forged = sealed.clone();
            let last = forged.len() - 1;
            forged[last] ^= 1;
            write_pc_bytes(&cache, PC_LINK_WRITER, &input, &forged);
            assert_eq!(
                lookup_pc_pass_in(&cache, &key, shader.identity.sampler_policy_hash, 0x0007_0366),
                Err(PcCacheError::TagMismatch)
            );
            let mut wrong_link = shader.identity;
            wrong_link.link_hash = [0x5a; 32];
            write_pc_bytes(&cache, PC_LINK_WRITER, &input, &seal_pc_link(&link_key, &key, &wrong_link));
            assert_eq!(
                lookup_pc_pass_in(&cache, &key, shader.identity.sampler_policy_hash, 0x0007_0366),
                Err(PcCacheError::AliasMissing)
            );
            write_pc_bytes(&cache, PC_LINK_WRITER, &input, &sealed);
            assert_eq!(
                lookup_pc_pass_in(&cache, &key, shader.identity.sampler_policy_hash, 0x0007_0366),
                Ok(vec![shader])
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[cfg(feature = "runtime-shader-compiler")]
        const RR_CULL_CS: &[u8] = include_bytes!("../../larp-shader/tests/pc-fixtures/rr-raw-cull-cs.dxbc");
        #[cfg(feature = "runtime-shader-compiler")]
        const RT_STRIP_CS: &[u8] = include_bytes!("../../larp-shader/tests/pc-fixtures/rt-opaque-strip-cs.dxbc");

        #[cfg(feature = "runtime-shader-compiler")]
        fn translated_compute(container: &[u8], variant: PcVariant) -> PcCachedShader {
            let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[container], variant);
            let made = translate_pc_pass(&key, &[container], pack_sampler_policy(), pack_feature_policy());
            let [shader] = made.unwrap_or_else(|why| panic!("{}: {why}", variant.name())).try_into().expect("one stage");
            shader
        }

        #[cfg(feature = "runtime-shader-compiler")]
        fn linked_as_stock(container: &[u8]) -> PcCachedShader {
            use larp_shader::emit;
            let extracted = emit::extract_pc_program(container, 0).unwrap();
            let program = u64::from_be_bytes(blake3::hash(container).as_bytes()[..8].try_into().unwrap());
            let layout = if emit::RR_RAW_SIBLING_HASHES.contains(&program) {
                emit::link_rr_raw_union_schema(&[&extracted], 0)
            } else {
                emit::link_pc_pass(extracted.family, 0, &[&extracted])
            };
            let plan = emit::translate_pc_with_layout(container, &layout.unwrap()).unwrap();
            PcCachedShader::from_translate_plan(&plan, pack_sampler_policy(), pack_feature_policy()).unwrap()
        }

        #[cfg(feature = "runtime-shader-compiler")]
        #[test]
        fn pc_rr_passes_carry_their_variant_tag_into_the_pipeline_meta() {
            use larp_shader_abi::emit::RrRtBlend;
            let strip = |blend| PcVariant::rr_strip(blend).expect("a strip blend");
            for (container, variant) in [
                (RR_CULL_CS, PcVariant::RrHashed),
                (RR_CULL_CS, PcVariant::RrRaw { keep: 0x444 }),
                (RR_CULL_CS, PcVariant::RrRaw { keep: 0 }),
                (RT_STRIP_CS, strip(RrRtBlend::Raw)),
                (RT_STRIP_CS, strip(RrRtBlend::Strip(0.5))),
            ] {
                let stock = translated_compute(container, PcVariant::Stock);
                assert_eq!(stock, linked_as_stock(container));
                assert_eq!((stock.variant, stock.pipeline_meta().unwrap().variant), (0, 0));
                let made = translated_compute(container, variant);
                let meta = made.pipeline_meta().unwrap();
                let name = variant.name();
                assert_eq!([made.variant, made.pass_layout.variant, meta.variant], [variant.tag(); 3], "{name}");
                assert_eq!(meta.link_hash, made.pass_layout.recompute_link_hash(), "{name}");
                assert_ne!(meta.link_hash, stock.identity.link_hash, "{name}");
                assert_eq!(made.pass_layout.bindings, stock.pass_layout.bindings, "{name}");
            }
        }

        #[cfg(feature = "runtime-shader-compiler")]
        #[test]
        fn pc_rr_records_linked_as_stock_are_refused_then_rewritten() {
            let key = PcPassKey::of_containers(PcPipelineFamily::Compute, &[RR_CULL_CS], PcVariant::RrHashed);
            let fresh = translated_compute(RR_CULL_CS, PcVariant::RrHashed);
            let (sampler, feature) = (fresh.identity.sampler_policy_hash, fresh.identity.device_feature_policy);
            let mut stale = fresh.clone();
            stale.variant = 0;
            stale.pass_layout.variant = 0;
            stale.pass_layout.link_hash = stale.pass_layout.recompute_link_hash();
            stale.identity.link_hash = stale.pass_layout.link_hash;
            let dir = temp_dir("rr-stale");
            let cache = Cache::open(dir.clone()).expect("open temp cache");
            assert!(matches!(
                store_pc_pass_in(&cache, &key, std::slice::from_ref(&stale)),
                Err(PcCacheError::InvalidLayout(_))
            ));
            store_pc_packed_in(&cache, &key.stage_key(0), key.variant.tag(), &stale).expect("stale stage");
            let link_key = pc_link_key(&key, &stale.identity);
            let link = seal_pc_link(&link_key, &key, &stale.identity);
            write_pc_bytes(&cache, PC_LINK_WRITER, &link_input(&key, &stale.identity), &link);
            assert!(matches!(lookup_pc_pass_in(&cache, &key, sampler, feature), Err(PcCacheError::InvalidLayout(_))));
            store_pc_pass_in(&cache, &key, std::slice::from_ref(&fresh)).expect("store pass");
            assert_eq!(lookup_pc_pass_in(&cache, &key, sampler, feature), Ok(vec![fresh]));
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[cfg(feature = "runtime-shader-compiler")]
        #[test]
        fn pc_hashed_ray_programs_are_recognized_by_the_prepass() {
            use larp_shader_abi::emit::rr::{
                RR_RAW_ALPHA, RR_RAW_MATERIAL, RR_RAW_OPAQUE, RR_RAW_OPAQUE_SSR, RR_RAW_WATER, RR_RAW_WATER_SSR,
                reflection_noise_slot,
            };
            let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(std::path::PathBuf::from) else {
                eprintln!("NOTICE: skipping the hashed ray programs without LARP_CORPUS_DXBC_DIR");
                return;
            };
            let programs =
                [RR_RAW_OPAQUE, RR_RAW_OPAQUE_SSR, RR_RAW_MATERIAL, RR_RAW_ALPHA, RR_RAW_WATER, RR_RAW_WATER_SSR];
            for program in programs {
                let container = std::fs::read(corpus.join(format!("{program:016x}.dxbc"))).expect("a title shader");
                let slot = reflection_noise_slot(program).expect("a noise slot");
                let hashed = translated_compute(&container, PcVariant::RrHashed).pipeline_meta().unwrap();
                let stock = translated_compute(&container, PcVariant::Stock);
                assert_eq!(stock, linked_as_stock(&container), "{program:016x}");
                assert!(crate::rrhit::reads_hashed_rays(&hashed, slot), "{program:016x}");
                assert!(!crate::rrhit::reads_hashed_rays(&stock.pipeline_meta().unwrap(), slot), "{program:016x}");
            }
        }

        #[test]
        fn pc_pass_store_rejects_mislinked_or_misshapen_passes() {
            let (key, shader) = pass_fixture();
            let dir = temp_dir("bad");
            let cache = Cache::open(dir.clone()).expect("open temp cache");
            let mut mislinked = shader.clone();
            mislinked.identity.link_hash = [0x11; 32];
            assert_eq!(
                store_pc_pass_in(&cache, &key, std::slice::from_ref(&mislinked)),
                Err(PcCacheError::LinkHashMismatch)
            );
            assert!(matches!(
                store_pc_pass_in(&cache, &key, &[shader.clone(), shader.clone()]),
                Err(PcCacheError::InvalidLayout(_))
            ));
            assert!(matches!(store_pc_pass_in(&cache, &key, &[]), Err(PcCacheError::InvalidLayout(_))));
            let graphics = PcPassKey::new(PcPipelineFamily::Graphics, key.stage_hashes.clone(), PcVariant::Stock);
            assert!(matches!(
                store_pc_pass_in(&cache, &graphics, std::slice::from_ref(&shader)),
                Err(PcCacheError::InvalidLayout(_))
            ));
            assert_eq!(
                lookup_pc_pass_in(&cache, &key, shader.identity.sampler_policy_hash, 0x0007_0366),
                Err(PcCacheError::AliasMissing)
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn pc_pack_writer_flushes_packfile_that_a_fresh_reader_loads() {
            let (key, shader) = pass_fixture();
            let dir = temp_dir("pack");
            let mut writer = PcPackWriter::open(&dir).expect("open pack writer");
            writer.store(&key, std::slice::from_ref(&shader)).expect("store into pack");
            assert_eq!(writer.counts(), (1, 1));
            writer.flush().expect("flush pack");
            drop(writer);
            assert!(dir.join("shaders.data").is_file());
            assert!(dir.join("shaders.index").is_file());
            let reader = Cache::open_with_packfile(dir.clone(), true).expect("reopen pack");
            assert_eq!(
                lookup_pc_pass_in(&reader, &key, shader.identity.sampler_policy_hash, 0x0007_0366),
                Ok(vec![shader])
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn pc_policies_are_stable_and_split_on_inputs() {
            assert_eq!(feature_policy(PC_PACK_MESH_TIER), pack_feature_policy());
            assert_eq!(feature_policy(11), feature_policy(PC_PACK_MESH_TIER));
            assert_eq!(feature_policy(1), feature_policy(0));
            assert_ne!(feature_policy(0), feature_policy(PC_PACK_MESH_TIER));
            assert_eq!(sampler_policy(false), sampler_policy(false));
            assert_ne!(sampler_policy(false), sampler_policy(true));
            assert_ne!(sampler_policy(false), crate::pipeline::samplers::pc_sampler_policy_hash(false));
        }
    }
}

#[cfg(test)]
#[cfg(feature = "runtime-shader-compiler")]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(test)]
#[cfg(feature = "runtime-shader-compiler")]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            u8::from(emit::differs_by_diagnostics(container)),
            &emit::rules_for(container),
            container,
            translate,
            &armed_cert,
        )
        .expect("load shader translation").0
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}

#[cfg(test)]
#[cfg(feature = "runtime-shader-compiler")]
#[test]
#[ignore = "requires a real D3D12 device with Shader Model 6.6"]
fn d3d12_shed_dxil_recreates_pso_and_matches_dispatch() {
    use larp_shader::emit::host::Host;
    const CHILD: &str = "LARP_TEST_SHED_DXIL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "shader_cache::d3d12_shed_dxil_recreates_pso_and_matches_dispatch",
                "--include-ignored", "--nocapture"])
            .env(CHILD, "1")
            .env("LARP_SHED_DXIL", "1")
            .env_remove("LARP_WARP")
            .env("LARP_SHADER_REPLACE", "0")
            .status()
            .unwrap();
        assert!(status.success(), "D3D12 shed child exited with {status}");
        return;
    }
    crate::shader_replace::open().expect("init shader_replace");
    let host = Host::new().expect("D3D12 hardware host");
    let path = std::env::temp_dir().join(format!("larp-d3d12-shed-{}", std::process::id()));
    use_shader_cache(path.clone());
    let container = page_boundary::boundary_shader(page_boundary::Operation::GlobalLoad, 2, true);
    crate::pipeline::shed_tests::check_recreated_pipelines(&container, |shader| {
        page_boundary::resident_boundary_load(&host, |guest| {
            assert_eq!(guest, container);
            shader
        });
    });
    std::fs::remove_dir_all(path).unwrap();
}

pub(crate) fn pc_host_shader(
    stage: HwStage,
    dxil: Vec<u8>,
    store_provenance: larp_shader::emit::StoreProvenance,
) -> HostShader {
    HostShader {
        stage,
        dxil,
        static_samplers: Vec::new(),
        global_sampler_regs: false,
        store_provenance,
        ..title_numbered(stage)
    }
}

pub(crate) fn title_numbered(stage: HwStage) -> HostShader {
    HostShader {
        stage,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: StaticSampler::title().take(1).collect(),
        global_sampler_regs: true,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        store_provenance: Default::default(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        flat_tables: Vec::new(),
        promo_cbvs: Vec::new(),
        static_views: Vec::new(),
    }
}

#[cfg(test)]
#[cfg(feature = "runtime-shader-compiler")]
#[test]
fn store_provenance_survives_cache_round_trip_and_vsh3_is_rejected() {
    use larp_shader::emit::{StoreKind, StoreProvenance as Stores};

    let console = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin");
    let mut shader = larp_shader::emit::translate(console).expect("cache test shader translates");
    shader.store_provenance = Stores {
        store_flags: Stores::STORES_FIXED_TABLE_BUF | Stores::STORES_FIXED_TABLE_IMG | Stores::HAS_ATOMICS,
        accesses_resources: true,
        written_table_uavs: vec![(3, 8, StoreKind::Buffer), (3, 16, StoreKind::Image)],
    };
    shader.static_views = vec![
        larp_shader::emit::StaticView {
            reg: 0,
            table_slot: 0,
            entry_idx: 4,
            uav: false,
            shape: 2,
            comp_ty: 9,
            comp_count: 4,
        },
        larp_shader::emit::StaticView {
            reg: 0,
            table_slot: 1,
            entry_idx: 7,
            uav: true,
            shape: 11,
            comp_ty: 0,
            comp_count: 0,
        },
    ];
    let mut encoded = encode(&shader);
    let decoded = decode(&encoded).unwrap();
    assert_eq!(decoded.store_provenance, shader.store_provenance);
    assert_eq!(decoded.static_views, shader.static_views);
    encoded[..4].copy_from_slice(b"VSH0");
    assert!(decode(&encoded).is_none());
}

#[cfg(test)]
#[test]
fn title_numbered_lookups_follow_the_stage_root_switch() {
    let ps = title_numbered(HwStage::Ps);
    assert!(numbered_for_lookup(&ps, false, true));
    assert!(!numbered_for_lookup(&ps, true, false));
    let cs = title_numbered(HwStage::Cs);
    assert!(numbered_for_lookup(&cs, true, false));
    assert!(!numbered_for_lookup(&cs, false, true));
}

#[cfg(test)]
#[cfg(not(feature = "runtime-shader-compiler"))]
fn without_samplers(marker: &[u8]) -> HostShader {
    HostShader {
        dxil: test_stores::container(marker, 0),
        static_samplers: Vec::new(),
        global_sampler_regs: false,
        ..title_numbered(HwStage::Ps)
    }
}

#[cfg(test)]
#[cfg(not(feature = "runtime-shader-compiler"))]
pub(crate) fn test_pack(container: &[u8], variant: Variant, marker: &[u8], facts: NativeFacts) -> Vec<u8> {
    let cache = CACHE.get().expect("an open shader cache");
    let shader = without_samplers(marker);
    let key = CacheKey::new(&alias_record(None), &shader.dxil);
    test_stores::store(cache, &key, seal(&key, &shader));
    assert!(write_alias(cache, alias_build(), variant, larp_shader::emit::host_uses_wave32(), container, &key, facts));
    shader.dxil
}

#[cfg(test)]
#[cfg(not(feature = "runtime-shader-compiler"))]
pub(crate) fn test_pack_rect_expanded(
    container: &[u8],
    plan: larp_shader::emit::RectVsPlan,
    marker: Option<&[u8]>,
    facts: NativeFacts,
) -> Vec<u8> {
    let cache = CACHE.get().expect("an open shader cache");
    let shader = marker.map(without_samplers);
    let payload = encode_rect_expanded(plan, shader.as_ref(), facts);
    assert!(write_helper(cache, alias_build(), Helper::RectExpandedVs, &[Some(container)], &payload));
    shader.map(|s| s.dxil).unwrap_or_default()
}

#[cfg(test)]
#[cfg(not(feature = "runtime-shader-compiler"))]
pub(crate) fn test_pack_quad_mask(first: &[u8], marker: &[u8]) -> Vec<u8> {
    let cache = CACHE.get().expect("an open shader cache");
    let shader = without_samplers(marker);
    assert!(write_helper(cache, alias_build(), Helper::QuadMaskPs, &[Some(first)], &encode(&shader)));
    shader.dxil
}

#[cfg(test)]
mod test_stores {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) enum Layout {
        Packfile,
        PerFile,
    }

    pub(super) fn open(dir: &Path, layout: Layout) -> Cache {
        let cache = Cache::open_with_packfile(dir, layout == Layout::Packfile).unwrap();
        assert_eq!(cache.packfile_enabled(), layout == Layout::Packfile);
        cache
    }

    pub(super) fn store(cache: &Cache, key: &CacheKey, record: Vec<u8>) {
        match cache.packfile() {
            Some(pack) => {
                pack.put(*key.as_bytes(), record).unwrap();
                pack.flush().unwrap();
            }
            None => {
                let path = cache.path_for(key);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, record).unwrap();
            }
        }
    }

    pub(super) fn container(marker: &[u8], samplers: u32) -> Vec<u8> {
        let mut bindings = [0u32.to_le_bytes(), samplers.to_le_bytes()].concat();
        if samplers > 0 {
            bindings.extend(16u32.to_le_bytes());
        }
        for register in 0..samplers {
            for word in [1, larp_shader::emit::SAMPLER_SPACE, register, register] {
                bindings.extend(word.to_le_bytes());
            }
        }
        let parts: [(&[u8; 4], &[u8]); 2] = [(b"DXIL", marker), (b"PSV0", &bindings)];
        let table = 0x20 + 4 * parts.len();
        let total = table + parts.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
        let mut out = b"DXBC".to_vec();
        out.extend([0u8; 16]);
        out.extend(1u16.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out.extend((total as u32).to_le_bytes());
        out.extend((parts.len() as u32).to_le_bytes());
        let mut offset = table;
        for (_, data) in parts {
            out.extend((offset as u32).to_le_bytes());
            offset += 8 + data.len();
        }
        for (fourcc, data) in parts {
            out.extend(fourcc);
            out.extend((data.len() as u32).to_le_bytes());
            out.extend(data);
        }
        out
    }
}

#[cfg(test)]
mod pack_alias_tests {
    use super::test_stores::{Layout, container, open, store};
    use super::*;
    use larp_shader::emit::RrRtBlend;

    const BUILD: [u8; 32] = [41; 32];
    const CONTAINER: &[u8] = b"a console shader container the pack names";
    const FACTS: NativeFacts =
        NativeFacts { stores: true, stores_by_address: false, stores_images: true, rt_listed: false, rt_heap_views: true };

    fn translated(marker: &[u8]) -> HostShader {
        let samplers = StaticSampler::title().count() as u32;
        HostShader { dxil: container(marker, samplers), ..title_numbered(HwStage::Ps) }
    }

    fn fresh(name: &str, layout: Layout) -> (PathBuf, Cache) {
        let dir = std::env::temp_dir().join(format!("larp-pack-alias-{name}-{layout:?}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = open(&dir, layout);
        (dir, cache)
    }

    fn translation_key(n: u8) -> CacheKey {
        CacheKey::from_bytes([n; 32])
    }

    fn packed_base(cache: &Cache) -> Result<Packed, String> {
        packed_in(cache, &BUILD, Variant::Base, false, CONTAINER, false, true)
    }

    fn refusal(found: Result<Packed, String>) -> String {
        match found {
            Ok((shader, ..)) => panic!("served {} translated bytes where a refusal was due", shader.dxil.len()),
            Err(refusal) => refusal,
        }
    }

    fn a_pack_serves_the_translation_its_alias_names(layout: Layout) {
        let (dir, cache) = fresh("served", layout);
        let key = translation_key(51);
        let shader = translated(b"translated bytes");
        store(&cache, &key, seal(&key, &shader));
        assert!(write_alias(&cache, &BUILD, Variant::Base, false, CONTAINER, &key, FACTS));
        cache.flush().unwrap();
        drop(cache);

        let reopened = open(&dir, layout);
        let hits = counts().0;
        let (served, entry, facts) = packed_base(&reopened).unwrap();
        assert_eq!(served, shader);
        assert_eq!(facts, Some(FACTS));
        assert_eq!(entry.expect("a cache entry").read_dxil().as_deref(), Some(&shader.dxil[..]));
        assert!(counts().0 > hits);
        drop(reopened);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_packfile_serves_the_translation_its_alias_names() {
        a_pack_serves_the_translation_its_alias_names(Layout::Packfile);
    }

    #[test]
    fn a_per_file_cache_serves_the_translation_its_alias_names() {
        a_pack_serves_the_translation_its_alias_names(Layout::PerFile);
    }

    #[test]
    fn an_alias_serves_only_its_own_build_variant_wave_and_container() {
        let (dir, cache) = fresh("own", Layout::Packfile);
        let key = translation_key(52);
        store(&cache, &key, seal(&key, &translated(b"translated bytes")));
        assert!(write_alias(&cache, &BUILD, Variant::Base, false, CONTAINER, &key, FACTS));
        assert!(packed_base(&cache).is_ok());

        let others = [
            packed_in(&cache, &[42; 32], Variant::Base, false, CONTAINER, false, true),
            packed_in(&cache, &BUILD, Variant::QuadMasked, false, CONTAINER, false, true),
            packed_in(&cache, &BUILD, Variant::RrStripped(RrRtBlend::Off), false, CONTAINER, false, true),
            packed_in(&cache, &BUILD, Variant::Base, true, CONTAINER, false, true),
            packed_in(&cache, &BUILD, Variant::Base, false, b"another console shader container", false, true),
        ];
        for other in others {
            assert!(refusal(other).contains("no alias record"));
        }
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_alias_made_before_a_scoped_source_or_rule_file_changed_is_not_served() {
        use larp_shader_abi::file_rules::{FileRules, OVERRIDES_NEXT_TO_EXE};
        use pack_alias::{Sources, profile_of};

        let dir = std::env::temp_dir().join(format!("larp-pack-alias-inputs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let pack = dir.join("bin").join(OVERRIDES_NEXT_TO_EXE).join("a.json");
        std::fs::create_dir_all(pack.parent().unwrap()).unwrap();
        std::fs::write(&pack, r#"{"1111111122222222":{"wave_mode":"LanePairs"}}"#).unwrap();
        let rules = || FileRules::read(|_| None, Some(&dir.join("bin").join("larp.exe")));
        let build = |scoped: &[(&str, [u8; 32])], files: &FileRules| {
            alias_build_of(&self_digest(), &profile_of(Sources { scoped, ..Sources::BUILT }, |_| None, files))
        };
        let scoped = larp_shader_abi::SCOPED_DIGESTS;
        let made_with = build(scoped, &rules());
        assert_eq!(made_with, build(scoped, &rules()));

        let cache = open(&dir.join("cache"), Layout::Packfile);
        let key = translation_key(57);
        store(&cache, &key, seal(&key, &translated(b"translated bytes")));
        assert!(write_alias(&cache, &made_with, Variant::Base, false, CONTAINER, &key, FACTS));
        let served = |build: &[u8; 32]| packed_in(&cache, build, Variant::Base, false, CONTAINER, false, true);
        assert!(served(&made_with).is_ok());

        let mut edited = scoped.to_vec();
        edited.last_mut().unwrap().1[0] ^= 1;
        assert!(refusal(served(&build(&edited, &rules()))).contains("no alias record"));

        std::fs::write(&pack, r#"{"1111111122222222":{"wave_mode":"WaveWide"}}"#).unwrap();
        assert!(refusal(served(&build(scoped, &rules()))).contains("no alias record"));
        assert!(served(&made_with).is_ok());
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn each_variant_is_served_by_an_alias_of_its_own() {
        let (dir, cache) = fresh("variants", Layout::Packfile);
        let variants = [
            Variant::Base,
            Variant::QuadMasked,
            Variant::RrStripped(RrRtBlend::Off),
            Variant::RrStripped(RrRtBlend::Strip(0.5)),
            Variant::RrStripped(RrRtBlend::Raw),
        ];
        for (n, variant) in variants.into_iter().enumerate() {
            let key = translation_key(60 + n as u8);
            store(&cache, &key, seal(&key, &translated(variant.name().as_bytes())));
            assert!(write_alias(&cache, &BUILD, variant, false, CONTAINER, &key, NativeFacts::default()));
        }
        for (n, variant) in variants.into_iter().enumerate() {
            let (served, entry, _) = packed_in(&cache, &BUILD, variant, false, CONTAINER, false, true).unwrap();
            assert_eq!(served, translated(variant.name().as_bytes()));
            assert_eq!(entry.unwrap().key, translation_key(60 + n as u8));
        }
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_translation_the_cache_no_longer_holds_is_refused() {
        let (dir, cache) = fresh("gone", Layout::Packfile);
        let key = translation_key(53);
        store(&cache, &key, seal(&key, &translated(b"translated bytes")));
        assert!(write_alias(&cache, &BUILD, Variant::Base, false, CONTAINER, &key, FACTS));
        assert!(packed_base(&cache).is_ok());
        cache.remove(&key);
        assert!(refusal(packed_base(&cache)).contains("which the cache does not hold"));
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_translation_that_does_not_read_back_is_refused() {
        let (dir, cache) = fresh("damaged", Layout::Packfile);
        let key = translation_key(54);
        let mut record = seal(&key, &translated(b"translated bytes"));
        *record.last_mut().unwrap() ^= 1;
        store(&cache, &key, record);
        assert!(write_alias(&cache, &BUILD, Variant::Base, false, CONTAINER, &key, FACTS));
        assert!(refusal(packed_base(&cache)).contains("does not read back"));
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_translation_whose_bytes_declare_other_samplers_is_refused() {
        let (dir, cache) = fresh("samplers", Layout::Packfile);
        let key = translation_key(59);
        let undeclared = HostShader { dxil: container(b"translated bytes", 0), ..title_numbered(HwStage::Ps) };
        store(&cache, &key, seal(&key, &undeclared));
        assert!(write_alias(&cache, &BUILD, Variant::Base, false, CONTAINER, &key, FACTS));
        assert!(refusal(packed_base(&cache)).contains("does not read back"));

        let bare = HostShader { dxil: b"translated bytes".to_vec(), ..title_numbered(HwStage::Ps) };
        store(&cache, &key, seal(&key, &bare));
        assert!(refusal(packed_base(&cache)).contains("does not read back"));
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_translation_numbered_for_another_root_layout_is_refused() {
        let (dir, cache) = fresh("layout", Layout::Packfile);
        let key = translation_key(55);
        store(&cache, &key, seal(&key, &translated(b"translated bytes")));
        assert!(write_alias(&cache, &BUILD, Variant::Base, false, CONTAINER, &key, FACTS));
        assert!(packed_base(&cache).is_ok());
        let other_layout = packed_in(&cache, &BUILD, Variant::Base, false, CONTAINER, false, false);
        assert!(refusal(other_layout).contains("does not read back for this root layout"));
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_alias_that_does_not_read_back_is_refused() {
        let (dir, cache) = fresh("alias", Layout::Packfile);
        let key = translation_key(56);
        store(&cache, &key, seal(&key, &translated(b"translated bytes")));
        let alias = CacheKey::new(&alias_record(None), &alias_input(&BUILD, Variant::Base, false, CONTAINER));

        let whole = pack_alias::payload(key.as_bytes(), FACTS);
        let mut damaged = [&record_tag(&alias, &whole).as_bytes()[..], &whole].concat();
        *damaged.last_mut().unwrap() ^= 1;
        store(&cache, &alias, damaged);
        assert!(refusal(packed_base(&cache)).contains("no alias record"));

        cache.remove(&alias);
        let short = &whole[..32];
        store(&cache, &alias, [&record_tag(&alias, short).as_bytes()[..], short].concat());
        assert!(refusal(packed_base(&cache)).contains("no alias record"));

        cache.remove(&alias);
        store(&cache, &alias, [&record_tag(&alias, &whole).as_bytes()[..], &whole].concat());
        assert!(packed_base(&cache).is_ok());
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_helper_record_serves_only_its_own_build_helper_and_inputs() {
        let (dir, cache) = fresh("helper", Layout::Packfile);
        let (vs, ps): (&[u8], &[u8]) = (b"a translated vertex stage", b"a translated pixel stage");
        let made = b"the geometry stage made for them";
        assert!(write_helper(&cache, &BUILD, Helper::RectListGs, &[Some(vs), Some(ps)], made));
        cache.flush().unwrap();
        drop(cache);

        let cache = open(&dir, Layout::Packfile);
        let found = |build: &[u8; 32], helper, parts: &[Option<&[u8]>]| helper_in(&cache, build, helper, parts);
        assert_eq!(found(&BUILD, Helper::RectListGs, &[Some(vs), Some(ps)]).as_deref(), Some(&made[..]));
        assert_eq!(found(&[42; 32], Helper::RectListGs, &[Some(vs), Some(ps)]), None);
        assert_eq!(found(&BUILD, Helper::QuadMaskPs, &[Some(vs), Some(ps)]), None);
        assert_eq!(found(&BUILD, Helper::RectListGs, &[Some(ps), Some(vs)]), None);
        assert_eq!(found(&BUILD, Helper::RectListGs, &[Some(vs), None]), None);
        assert_eq!(found(&BUILD, Helper::RectListGs, &[Some(vs), Some(&b""[..])]), None);
        assert_eq!(found(&BUILD, Helper::RectListGs, &[Some(vs)]), None);
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_helper_record_that_does_not_read_back_is_refused() {
        let (dir, cache) = fresh("helper-damaged", Layout::Packfile);
        let parts: [Option<&[u8]>; 1] = [Some(b"a translated first stage")];
        let made = encode(&translated(b"quad mask bytes"));
        let key = CacheKey::new(&Sidecar(HELPER_ID, None), &helper_input(&BUILD, Helper::QuadMaskPs, &parts));
        let mut damaged = [&record_tag(&key, &made).as_bytes()[..], &made].concat();
        *damaged.last_mut().unwrap() ^= 1;
        store(&cache, &key, damaged);
        assert_eq!(helper_in(&cache, &BUILD, Helper::QuadMaskPs, &parts), None);

        assert!(write_helper(&cache, &BUILD, Helper::QuadMaskPs, &parts, &made));
        let served = helper_in(&cache, &BUILD, Helper::QuadMaskPs, &parts).unwrap();
        assert_eq!(decode(&served), Some(translated(b"quad mask bytes")));
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_rewritten_alias_names_the_newer_translation() {
        let (dir, cache) = fresh("rewritten", Layout::Packfile);
        let (older, newer) = (translation_key(57), translation_key(58));
        store(&cache, &older, seal(&older, &translated(b"older bytes")));
        store(&cache, &newer, seal(&newer, &translated(b"newer bytes")));
        assert!(write_alias(&cache, &BUILD, Variant::Base, false, CONTAINER, &older, FACTS));
        assert_eq!(packed_base(&cache).unwrap().0, translated(b"older bytes"));
        assert!(write_alias(&cache, &BUILD, Variant::Base, false, CONTAINER, &newer, NativeFacts::default()));
        let (served, _, facts) = packed_base(&cache).unwrap();
        assert_eq!(served, translated(b"newer bytes"));
        assert_eq!(facts, Some(NativeFacts::default()));
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
#[cfg(feature = "runtime-shader-compiler")]
mod cert_tests {
    use super::*;
    use larp_pipeline::cert::CertEntry;

    const OLD: [u8; 32] = [1; 32];
    const NEW: [u8; 32] = [2; 32];
    const PROFILE: [u8; 32] = [3; 32];
    const RULES_OLD: [u8; 32] = [4; 32];
    const RULES_NEW: [u8; 32] = [5; 32];
    const CONTAINER: &[u8] = b"a console shader container";
    const TRANSLATED: &[u8] = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin");

    fn payload() -> &'static [u8] {
        static PAYLOAD: OnceLock<Vec<u8>> = OnceLock::new();
        PAYLOAD.get_or_init(|| encode(&larp_shader::emit::translate(TRANSLATED).expect("the fixture translates")))
    }

    fn vsh2() -> Vec<u8> {
        let mut older = payload().to_vec();
        older[..4].copy_from_slice(b"VSH2");
        older
    }

    type Never = fn(&[u8]) -> Result<HostShader, String>;

    fn converter(id: &'static str) -> Translate<'static, Never> {
        Translate {
            id,
            translate: |_| unreachable!("a certified lookup never translates"),
            ran: AtomicBool::new(false),
            certified: None,
        }
    }

    fn input(build: &[u8; 32], flags: u8, rules: &[u8; 32]) -> Vec<u8> {
        [&build[..], &[1, flags], &rules[..], CONTAINER].concat()
    }

    fn cert(translated: &[u8], flags: u8) -> Cert {
        Cert {
            old_build: OLD,
            new_build: NEW,
            host_profile_digest: PROFILE,
            entries: vec![CertEntry {
                container_blake3: *blake3::hash(CONTAINER).as_bytes(),
                wave32: 1,
                flags,
                rules_old: RULES_OLD,
                rules_new: RULES_NEW,
                translated_blake3: *blake3::hash(translated).as_bytes(),
            }],
        }
    }

    fn old_record(c: &dyn Converter, flags: u8) -> (CacheKey, Vec<u8>) {
        old_record_of(c, flags, payload())
    }

    fn old_record_of(c: &dyn Converter, flags: u8, payload: &[u8]) -> (CacheKey, Vec<u8>) {
        let key = CacheKey::new(c, &input(&OLD, flags, &RULES_OLD));
        (key, [&record_tag(&key, payload).as_bytes()[..], payload].concat())
    }

    fn rekey(c: &dyn Converter, armed: &Armed, new_input: &[u8], stored: (CacheKey, Vec<u8>)) -> Option<Vec<u8>> {
        let key = CacheKey::new(c, new_input);
        rekeyed(armed, c, new_input, &key, |k| (*k == stored.0).then(|| stored.1.clone()))
    }

    #[test]
    fn a_certified_lookup_is_served_from_the_older_record_sealed_under_its_new_key() {
        let c = converter("shader.dxil");
        let armed = cert(payload(), 0).arm(&NEW, &PROFILE).unwrap();
        let new_input = input(&NEW, 0, &RULES_NEW);
        let stored = old_record(&c, 0);
        let old_key = stored.0;
        let record = rekey(&c, &armed, &new_input, stored).expect("certified re-key");
        let new_key = CacheKey::new(&c, &new_input);
        assert_eq!(checked_payload(&new_key, &record), Some(payload()));
        assert_eq!(checked_payload(&old_key, &record), None);
    }

    #[test]
    fn a_lookup_the_certificate_does_not_vouch_for_is_translated() {
        let c = converter("shader.dxil");
        let new_input = input(&NEW, 0, &RULES_NEW);
        let other_payload = cert(b"another translation", 0).arm(&NEW, &PROFILE).unwrap();
        assert_eq!(rekey(&c, &other_payload, &new_input, old_record(&c, 0)), None);
        let armed = cert(payload(), 0).arm(&NEW, &PROFILE).unwrap();
        let (key, mut tampered) = old_record(&c, 0);
        *tampered.last_mut().unwrap() ^= 1;
        assert_eq!(rekey(&c, &armed, &new_input, (key, tampered)), None);
        let (_, record) = old_record(&c, 0);
        assert_eq!(rekey(&c, &armed, &new_input, (CacheKey::new(&c, b"elsewhere"), record)), None);
        assert_eq!(rekey(&c, &armed, &input(&OLD, 0, &RULES_NEW), old_record(&c, 0)), None);
        assert_eq!(rekey(&c, &armed, &input(&NEW, 0, &RULES_OLD), old_record(&c, 0)), None);
        assert_eq!(rekey(&c, &armed, &input(&NEW, 1, &RULES_NEW), old_record(&c, 1)), None);
        assert_eq!(rekey(&c, &armed, &new_input[..40], old_record(&c, 0)), None);
    }

    #[test]
    fn a_certified_record_of_the_older_vsh2_format_is_never_resealed() {
        let c = converter("shader.dxil");
        let new_input = input(&NEW, 0, &RULES_NEW);
        let older = vsh2();
        let vouched = cert(&older, 0).arm(&NEW, &PROFILE).unwrap();
        assert_eq!(rekey(&c, &vouched, &new_input, old_record_of(&c, 0, &older)), None);
        let current = cert(payload(), 0).arm(&NEW, &PROFILE).unwrap();
        assert!(rekey(&c, &current, &new_input, old_record_of(&c, 0, payload())).is_some());
    }

    #[test]
    fn the_quad_mask_variant_needs_an_entry_of_its_own() {
        let quad = converter(QUAD_MASK_ID);
        let new_input = input(&NEW, 0, &RULES_NEW);
        let plain = cert(payload(), 0).arm(&NEW, &PROFILE).unwrap();
        assert_eq!(rekey(&quad, &plain, &new_input, old_record(&quad, 0)), None);
        let masked = cert(payload(), FLAG_QUAD_MASK).arm(&NEW, &PROFILE).unwrap();
        assert!(rekey(&quad, &masked, &new_input, old_record(&quad, 0)).is_some());
        let c = converter("shader.dxil");
        assert_eq!(rekey(&c, &masked, &new_input, old_record(&c, 0)), None);
    }

    #[test]
    fn a_certificate_arms_only_for_its_build_and_host_profile() {
        let dir = std::env::temp_dir().join(format!("larp-viccert-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(CERT_FILE);
        std::fs::write(&path, cert(payload(), 0).encode()).unwrap();
        assert_eq!(arm_cert(&dir, &path, &NEW, &PROFILE).map(|a| a.len()), Some(1));
        assert!(arm_cert(&dir, &path, &NEW, &[9; 32]).is_none());
        assert!(arm_cert(&dir, &path, &OLD, &PROFILE).is_none());
        assert!(arm_cert(&dir.join("missing"), &path, &NEW, &PROFILE).is_none());
        assert!(arm_cert(&dir, &dir.join("absent.viccert"), &NEW, &PROFILE).is_none());
        let mut corrupt = cert(payload(), 0).encode();
        corrupt[0] ^= 1;
        std::fs::write(&path, corrupt).unwrap();
        assert!(arm_cert(&dir, &path, &NEW, &PROFILE).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_lookup_already_cached_under_its_new_key_never_reaches_the_certificate() {
        for packed in [false, true] {
            let dir = std::env::temp_dir().join(format!("larp-viccert-hit-{}-{packed}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let cache = Cache::open_with_packfile(&dir, packed).unwrap();
            fn never_translates(_: &[u8]) -> Result<HostShader, String> {
                unreachable!("a cached lookup never translates")
            }
            let consulted = || -> Option<&'static Armed> { panic!("the certificate was consulted") };
            let c = Translate {
                id: "shader.dxil",
                translate: never_translates as Never,
                ran: AtomicBool::new(false),
                certified: Some(Certified { cache: &cache, armed: &consulted }),
            };
            let new_input = input(&NEW, 0, &RULES_NEW);
            let key = CacheKey::new(&c, &new_input);
            match cache.packfile() {
                Some(pack) => pack.put(*key.as_bytes(), b"present".to_vec()).unwrap(),
                None => {
                    let path = cache.path_for(&key);
                    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                    std::fs::write(&path, b"present").unwrap();
                }
            }
            assert_eq!(cache.get_or_convert_bytes(&c, &new_input).unwrap(), b"present");
            assert!(!c.ran.load(Ordering::Relaxed));
            drop(c);
            drop(cache);
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn dense_user_data_keys_by_its_effect_not_its_spelling() {
        let profile = |set: &[(&str, &str)]| {
            let env: std::collections::BTreeMap<&str, std::ffi::OsString> =
                set.iter().map(|&(k, v)| (k, v.into())).collect();
            let mut hash = blake3::Hasher::new();
            hash_switches(&mut hash, |name| env.get(name).cloned());
            hash.finalize()
        };
        let unset = profile(&[]);
        let dense = |v| profile(&[("LARP_SHADER_DENSE_USER_DATA", v)]);
        assert_eq!(dense("1"), unset);
        assert_eq!(dense("on"), unset);
        assert_ne!(dense("0"), unset);
        assert_eq!(dense("off"), dense("0"));
        assert_eq!(profile(&[("LARP_FLM3", "1")]), unset);
        assert_eq!(profile(&[("LARP_FLM3", "on")]), unset);
        assert_ne!(profile(&[("LARP_FLM3", "0")]), unset);
        assert_eq!(profile(&[("LARP_FLM3", "off")]), profile(&[("LARP_FLM3", "0")]));
    }

    #[test]
    fn the_build_takes_the_translator_this_file_and_the_host_profile() {
        let base = build_digest(&[0; 32], &[0; 32], &[0; 32]);
        assert_ne!(build_digest(&[1; 32], &[0; 32], &[0; 32]), base);
        assert_ne!(build_digest(&[0; 32], &[1; 32], &[0; 32]), base);
        assert_ne!(build_digest(&[0; 32], &[0; 32], &[1; 32]), base);
        assert_ne!(self_digest(), [0; 32]);
    }
}

#[cfg(test)]
#[cfg(feature = "runtime-shader-compiler")]
mod cert_store_tests {
    use super::*;
    use super::test_stores::{Layout, open, store};
    use larp_pipeline::cert::CertEntry;

    const OLD: [u8; 32] = [11; 32];
    const NEW: [u8; 32] = [12; 32];
    const PROFILE: [u8; 32] = [13; 32];
    const RULES_OLD: [u8; 32] = [14; 32];
    const RULES_NEW: [u8; 32] = [15; 32];
    const CONTAINER: &[u8] = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin");

    fn never(_: &[u8]) -> Result<HostShader, String> {
        panic!("a certified upgrade never translates")
    }

    fn key_for(build: &[u8; 32], rules: &[u8; 32], wave32: bool) -> CacheKey {
        let converter = Translate { id: "shader.dxil", translate: never, ran: AtomicBool::new(false), certified: None };
        CacheKey::new(&converter, &[&build[..], &[u8::from(wave32), 0], &rules[..], CONTAINER].concat())
    }

    fn with_distinct_sparse_places(mut shader: HostShader) -> HostShader {
        if shader.user_data.is_empty() {
            shader.user_data.push(UserData {
                index: 0,
                slot: 0,
                root: RootType::Table,
                dword: 0,
                sparse: 0,
            });
        }
        for (n, u) in shader.user_data.iter_mut().enumerate() {
            u.sparse = u.index + 40 + 3 * n as u32;
        }
        shader
    }

    fn upgrade(old: Layout, new: Layout) {
        let wave32 = larp_shader::emit::host_uses_wave32();
        let shader = with_distinct_sparse_places(larp_shader::emit::translate(CONTAINER).expect("the fixture translates"));
        let payload = encode(&shader);
        let dir = std::env::temp_dir().join(format!("larp-viccert-{old:?}-{new:?}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let old_key = key_for(&OLD, &RULES_OLD, wave32);
        store(&open(&dir, old), &old_key, [&record_tag(&old_key, &payload).as_bytes()[..], &payload].concat());
        let cert = Cert {
            old_build: OLD,
            new_build: NEW,
            host_profile_digest: PROFILE,
            entries: vec![CertEntry {
                container_blake3: *blake3::hash(CONTAINER).as_bytes(),
                wave32: u8::from(wave32),
                flags: 0,
                rules_old: RULES_OLD,
                rules_new: RULES_NEW,
                translated_blake3: *blake3::hash(&payload).as_bytes(),
            }],
        };
        let armed: &'static Armed = Box::leak(Box::new(cert.arm(&NEW, &PROFILE).unwrap()));
        let new_key = key_for(&NEW, &RULES_NEW, wave32);
        let lookup = |cache: &Cache, armed: &(dyn Fn() -> Option<&'static Armed> + Sync)| {
            cached(cache, "shader.dxil", &NEW, wave32, 0, &RULES_NEW, CONTAINER, never, armed).unwrap()
        };

        let cache = open(&dir, new);
        let serve = move || Some(armed);
        let (served, entry) = lookup(&cache, &serve);
        assert_eq!(served, shader);
        assert_eq!(entry.expect("a cache entry").read_dxil().as_deref(), Some(&shader.dxil[..]));
        match cache.packfile() {
            Some(pack) => {
                assert!(pack.contains(new_key.as_bytes()));
                assert!(!cache.path_for(&new_key).exists());
            }
            None => assert!(cache.path_for(&new_key).is_file()),
        }
        cache.flush().unwrap();
        drop(cache);

        let reopened = open(&dir, new);
        let consulted = || -> Option<&'static Armed> { panic!("the new key is cached, the certificate is not consulted") };
        let (again, _) = lookup(&reopened, &consulted);
        assert_eq!(again, shader);
        drop(reopened);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_packfile_record_of_the_older_build_serves_the_packfile_without_translating() {
        upgrade(Layout::Packfile, Layout::Packfile);
    }

    #[test]
    fn a_per_file_record_of_the_older_build_serves_the_packfile_without_translating() {
        upgrade(Layout::PerFile, Layout::Packfile);
    }

    #[test]
    fn a_per_file_record_of_the_older_build_serves_the_per_file_cache_without_translating() {
        upgrade(Layout::PerFile, Layout::PerFile);
    }

    fn a_vsh2_record_under_the_current_key_is_translated_again(layout: Layout) {
        let wave32 = larp_shader::emit::host_uses_wave32();
        let shader = larp_shader::emit::translate(CONTAINER).expect("the fixture translates");
        let mut older = encode(&shader);
        older[..4].copy_from_slice(b"VSH2");
        let dir = std::env::temp_dir().join(format!("larp-shader-vsh2-{layout:?}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let key = key_for(&NEW, &RULES_NEW, wave32);
        let cache = open(&dir, layout);
        store(&cache, &key, [&record_tag(&key, &older).as_bytes()[..], &older].concat());
        let translations = std::sync::atomic::AtomicUsize::new(0);
        let translate = |c: &[u8]| {
            translations.fetch_add(1, Ordering::Relaxed);
            larp_shader::emit::translate(c).map_err(|e| e.to_string())
        };
        let unarmed = || -> Option<&'static Armed> { None };
        let (served, entry) = cached(&cache, "shader.dxil", &NEW, wave32, 0, &RULES_NEW, CONTAINER, translate, &unarmed).unwrap();
        assert_eq!(translations.load(Ordering::Relaxed), 1);
        assert_eq!(served, shader);
        assert_eq!(entry.expect("a cache entry").read_dxil().as_deref(), Some(&shader.dxil[..]));
        let record = cache.get_bytes(&key).expect("the record was replaced");
        assert_eq!(checked_payload(&key, &record).map(|p| &p[..4]), Some(&MAGIC[..]));
        drop(cache);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_vsh2_packfile_record_is_translated_again_and_replaced_by_vsh3() {
        a_vsh2_record_under_the_current_key_is_translated_again(Layout::Packfile);
    }

    #[test]
    fn a_vsh2_per_file_record_is_translated_again_and_replaced_by_vsh3() {
        a_vsh2_record_under_the_current_key_is_translated_again(Layout::PerFile);
    }

    #[test]
    fn a_worker_copy_of_the_packfile_serves_a_per_file_record_without_translating() {
        let wave32 = larp_shader::emit::host_uses_wave32();
        let shader = larp_shader::emit::translate(CONTAINER).expect("the fixture translates");
        let payload = encode(&shader);
        let dir = std::env::temp_dir().join(format!("larp-shader-worker-copy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let key = key_for(&NEW, &RULES_NEW, wave32);
        let path = open(&dir, Layout::PerFile).path_for(&key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, [&record_tag(&key, &payload).as_bytes()[..], &payload].concat()).unwrap();
        let unarmed = || -> Option<&'static Armed> { None };
        let lookup = |cache: &Cache| {
            cached(cache, "shader.dxil", &NEW, wave32, 0, &RULES_NEW, CONTAINER, never, &unarmed).unwrap().0
        };

        let main = open(&dir, Layout::Packfile);
        assert_eq!(lookup(&main).dxil, shader.dxil);
        main.flush().unwrap();
        drop(main);
        let worker = dir.join("worker");
        std::fs::create_dir_all(&worker).unwrap();
        for name in ["shaders.data", "shaders.index"] {
            std::fs::copy(dir.join(name), worker.join(name)).unwrap();
        }
        let copy = open(&worker, Layout::Packfile);
        assert_eq!(lookup(&copy).dxil, shader.dxil);
        drop(copy);
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
#[test]
fn a_shader_packfile_owned_by_another_process_is_refused_before_any_export() {
    let root = std::env::temp_dir().join(format!("larp-shader-cache-ro-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let owner = Cache::open_with_packfile(root.join("shaders"), true).unwrap();
    let reader = Cache::open_with_packfile(root.join("shaders"), true).unwrap();
    assert!(reader.packfile().unwrap().is_read_only());
    assert!(writable_packfile(None).is_err());
    assert!(writable_packfile(Some(&reader)).unwrap_err().contains("another process"));
    assert!(!read_only_packfile(&root, true).contains("another process"));
    assert!(read_only_packfile(&root, true).contains("could not remove"));
    let refused = root.join("refused");
    assert!(export_snapshot_of(Some(&reader), &refused).is_err());
    assert!(!refused.exists());
    assert!(writable_packfile(Some(&owner)).is_ok());
    export_snapshot_of(Some(&owner), &root.join("exported")).unwrap();
    drop((owner, reader));
    std::fs::remove_dir_all(&root).unwrap();
}

#[cfg(test)]
#[test]
fn a_program_s_inputs_follow_its_flags_its_rules_by_hash_and_its_bytes() {
    let base = program_inputs_of(0, &[1; 32], b"container");
    assert_eq!(base, program_inputs_of(0, &[1; 32], b"container"));
    assert_ne!(base, program_inputs_of(2, &[1; 32], b"container"));
    assert_ne!(base, program_inputs_of(0, &[2; 32], b"container"));
    assert_ne!(base, program_inputs_of(0, &[1; 32], b"container2"));
}

#[cfg(test)]
#[test]
fn a_compute_program_s_inputs_are_taken_once_the_compute_bank_is_settled() {
    const CHILD: &str = "LARP_TEST_PROGRAM_INPUTS_BANK_CHILD";
    const NAME: &str = "shader_cache::a_compute_program_s_inputs_are_taken_once_the_compute_bank_is_settled";
    const CONTAINER: &[u8] = include_bytes!("../../larp-shader/tests/rayquery-dead-lds/dead_lds_cs.bin");
    if std::env::var_os(CHILD).is_some() {
        let first = program_inputs(CONTAINER);
        assert_ne!(crate::pipeline::cs_canon::cs_bank0(), larp_shader::emit::CsBank0::default());
        assert_eq!(first, program_inputs(CONTAINER));
        return;
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", NAME, "--test-threads=1"])
        .env(CHILD, "1")
        .env("LARP_CS_S23_SINGLE_BANK", "1")
        .env("LARP_CS_SINGLE_ROOT", "1")
        .env_remove("LARP_OPT_ACTIVE")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(child.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&child.stderr));
}

#[cfg(test)]
#[cfg(feature = "runtime-shader-compiler")]
#[test]
fn static_views_decode_rejects_oob_and_duplicate_regs() {
    let console = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin");
    let mut shader = larp_shader::emit::translate(console).expect("cache test shader translates");

    // Upper-bound PS SRV register (63) must round-trip cleanly.
    shader.static_views = vec![larp_shader::emit::StaticView {
        reg: (larp_shader::emit::MAX_STATIC_SRVS_MAX - 1) as u8,
        table_slot: 0,
        entry_idx: 0,
        uav: false,
        shape: 2,
        comp_ty: 9,
        comp_count: 4,
    }];
    assert_eq!(decode(&encode(&shader)).expect("reg 63 must decode").static_views, shader.static_views);

    // Out-of-bounds SRV register (>= MAX_STATIC_SRVS_MAX) must be rejected.
    shader.static_views = vec![larp_shader::emit::StaticView {
        reg: larp_shader::emit::MAX_STATIC_SRVS_MAX as u8,
        table_slot: 0,
        entry_idx: 0,
        uav: false,
        shape: 2,
        comp_ty: 9,
        comp_count: 4,
    }];
    assert!(decode(&encode(&shader)).is_none());

    // Out-of-bounds UAV register (>= MAX_STATIC_UAVS) must be rejected.
    shader.static_views = vec![larp_shader::emit::StaticView {
        reg: larp_shader::emit::MAX_STATIC_UAVS as u8,
        table_slot: 0,
        entry_idx: 0,
        uav: true,
        shape: 11,
        comp_ty: 0,
        comp_count: 0,
    }];
    assert!(decode(&encode(&shader)).is_none());

    // Duplicate (uav, reg) must be rejected.
    shader.static_views = vec![
        larp_shader::emit::StaticView {
            reg: 3,
            table_slot: 0,
            entry_idx: 1,
            uav: false,
            shape: 2,
            comp_ty: 9,
            comp_count: 4,
        },
        larp_shader::emit::StaticView {
            reg: 3,
            table_slot: 0,
            entry_idx: 2,
            uav: false,
            shape: 2,
            comp_ty: 9,
            comp_count: 4,
        },
    ];
    assert!(decode(&encode(&shader)).is_none());
}


#[cfg(test)]
#[cfg(feature = "runtime-shader-compiler")]
mod incremental_cert_tests {
    use super::*;
    use larp_pipeline::cert::{CertManifest, CertManifestEntry};
    use std::sync::atomic::AtomicUsize;

    const CONTAINER: &[u8] = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin");

    #[test]
    fn self_digest_is_pinned_to_explicit_format_version() {
        let mut h = blake3::Hasher::new();
        h.update(&(SELF_FORMAT_DOMAIN.len() as u64).to_le_bytes());
        h.update(SELF_FORMAT_DOMAIN);
        h.update(b"VSH4");
        h.update(&4u32.to_le_bytes());
        let expected = *h.finalize().as_bytes();
        assert_eq!(self_digest(), expected, "self_digest must stay pinned to VSH4 format v4");
        assert_ne!(self_digest_for(b"VSH4", 5), expected, "bumping format version must re-key");
        assert_ne!(self_digest_for(b"VSH5", 4), expected, "changing record magic must re-key");
    }

    #[test]
    fn rekeyed_ignores_a_converter_the_cert_does_not_cover() {
        let shader = larp_shader::emit::translate(CONTAINER).expect("fixture translates");
        let payload = encode(&shader);
        let old = [0x21; 32];
        let new = [0x22; 32];
        let profile = [0x23; 32];
        let rules = [0x24; 32];
        let cert = Cert {
            old_build: old,
            new_build: new,
            host_profile_digest: profile,
            entries: vec![larp_pipeline::cert::CertEntry {
                container_blake3: *blake3::hash(CONTAINER).as_bytes(),
                wave32: 1,
                flags: 0,
                rules_old: rules,
                rules_new: rules,
                translated_blake3: *blake3::hash(&payload).as_bytes(),
            }],
        };
        let armed = cert.arm(&new, &profile).unwrap();
        let rr = Translate {
            id: "shader-other-variant.dxil",
            translate: |_: &[u8]| -> Result<HostShader, String> { unreachable!() },
            ran: AtomicBool::new(false),
            certified: None,
        };
        let new_input = [&new[..], &[1u8, 0u8], &rules[..], CONTAINER].concat();
        let new_key = CacheKey::new(&rr, &new_input);
        let old_input = [&old[..], &[1u8, 0u8], &rules[..], CONTAINER].concat();
        let old_key = CacheKey::new(&rr, &old_input);
        let old_rec = [&record_tag(&old_key, &payload).as_bytes()[..], &payload].concat();
        assert!(rekeyed(&armed, &rr, &new_input, &new_key, |_| Some(old_rec.clone())).is_none());
    }

    #[test]
    fn default_cert_candidates_skips_corrupt_and_mismatched_to_arm_valid_cert() {
        let dir = std::env::temp_dir().join(format!(
            "larp-viccert-fallback-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let old = [0x31; 32];
        let new = [0x32; 32];
        let profile = [0x33; 32];
        let corrupt = dir.join("corrupt.viccert");
        std::fs::write(&corrupt, b"NOT_A_VALID_CERT").unwrap();

        let wrong_build = dir.join("wrong.viccert");
        Cert {
            old_build: old,
            new_build: [0x99; 32],
            host_profile_digest: profile,
            entries: vec![],
        }
        .write_atomic(&wrong_build)
        .unwrap();

        let valid = dir.join("valid.viccert");
        Cert {
            old_build: old,
            new_build: new,
            host_profile_digest: profile,
            entries: vec![larp_pipeline::cert::CertEntry {
                container_blake3: [0x44; 32],
                wave32: 1,
                flags: 0,
                rules_old: [0x55; 32],
                rules_new: [0x55; 32],
                translated_blake3: [0x66; 32],
            }],
        }
        .write_atomic(&valid)
        .unwrap();

        let armed = arm_first_matching_cert(&dir, &[corrupt, wrong_build, valid], &new, &profile)
            .expect("must skip corrupt and wrong-build certs to arm valid cert");
        assert_eq!(armed.len(), 1);
        assert_eq!(armed.old_build, old);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn producer_to_apply_cert_six_changed_out_of_twenty_preserves_rest_and_blobs() {
        let base_shader = larp_shader::emit::translate(CONTAINER).expect("fixture translates");
        let wave32 = larp_shader::emit::host_uses_wave32();
        let old_build = [0x51; 32];
        let new_build = [0x52; 32];
        let profile = [0x53; 32];

        let dir = std::env::temp_dir().join(format!(
            "larp-viccert-20-6-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        // Synthesize 20 distinct containers; simulate 6 shaders changing under NEW.
        let mut containers: Vec<Vec<u8>> = Vec::with_capacity(20);
        let mut old_shaders: Vec<HostShader> = Vec::with_capacity(20);
        let mut new_shaders: Vec<HostShader> = Vec::with_capacity(20);
        let mut old_manifest_entries = Vec::with_capacity(20);
        let mut new_manifest_entries = Vec::with_capacity(20);
        let mut old_blob_names = Vec::with_capacity(20);

        let cache = Cache::open_with_packfile(&dir, true).unwrap();
        let no_cert = || -> Option<&'static Armed> { None };
        for i in 0u32..20 {
            let mut c = CONTAINER.to_vec();
            c.extend_from_slice(&i.to_le_bytes());
            let mut old_s = base_shader.clone();
            old_s.lds_meetings = [i + 1, 0];
            let mut new_s = old_s.clone();
            if i < 6 {
                // 6 changed shaders produce different translated output.
                new_s.lds_meetings = [i + 1000, 1];
            }
            let rules_old = *blake3::hash(&[b'o', i as u8]).as_bytes();
            let rules_new = *blake3::hash(&[b'n', i as u8]).as_bytes();
            let old_s_clone = old_s.clone();
            let (served, _) = cached(
                &cache,
                "shader.dxil",
                &old_build,
                wave32,
                0,
                &rules_old,
                &c,
                move |_| Ok(old_s_clone.clone()),
                &no_cert,
            )
            .unwrap();
            assert_eq!(served, old_s);
            let old_payload = encode(&old_s);
            let new_payload = encode(&new_s);
            let c_hash = *blake3::hash(&c).as_bytes();
            old_manifest_entries.push(CertManifestEntry {
                container_blake3: c_hash,
                wave32: u8::from(wave32),
                flags: 0,
                rules: rules_old,
                translated_blake3: *blake3::hash(&old_payload).as_bytes(),
            });
            new_manifest_entries.push(CertManifestEntry {
                container_blake3: c_hash,
                wave32: u8::from(wave32),
                flags: 0,
                rules: rules_new,
                translated_blake3: *blake3::hash(&new_payload).as_bytes(),
            });
            old_blob_names.push(crate::pipeline::test_blob_name_with_hdr(
                "graphics",
                b"root",
                &[&old_s.dxil],
                "state",
                false,
            ));
            containers.push(c);
            old_shaders.push(old_s);
            new_shaders.push(new_s);
        }
        cache.flush().unwrap();
        drop(cache);

        // Emit translations.viccert deterministically from manifests and write atomically.
        let old_m = CertManifest {
            build: old_build,
            host_profile_digest: profile,
            entries: old_manifest_entries,
        };
        let new_m = CertManifest {
            build: new_build,
            host_profile_digest: profile,
            entries: new_manifest_entries,
        };
        let (cert, stats) = Cert::from_manifests(&old_m, &new_m).unwrap();
        assert_eq!(stats.certified, 14);
        assert_eq!(stats.changed, 6);
        let cert_path = dir.join(CERT_FILE);
        cert.write_atomic(&cert_path).unwrap();

        // Arm the cert on disk (exact arm_cert path called by apply_cert_if_present).
        let armed: &'static Armed =
            Box::leak(Box::new(arm_cert(&dir, &cert_path, &new_build, &profile).unwrap()));
        assert_eq!(armed.len(), 14);
        let serve = move || Some(armed);

        // Reopen cache under NEW build and run all 20 shaders.
        let cache = Cache::open_with_packfile(&dir, true).unwrap();
        let retranslated = AtomicUsize::new(0);
        let cert_hits_before = cert_hits();
        for i in 0usize..20 {
            let rules_new = *blake3::hash(&[b'n', i as u8]).as_bytes();
            let expected = new_shaders[i].clone();
            let (served, entry) = cached(
                &cache,
                "shader.dxil",
                &new_build,
                wave32,
                0,
                &rules_new,
                &containers[i],
                |_| {
                    assert!(i < 6, "unchanged shader {i} must NOT be retranslated");
                    retranslated.fetch_add(1, Ordering::Relaxed);
                    Ok(expected.clone())
                },
                &serve,
            )
            .unwrap();
            assert_eq!(served, new_shaders[i]);
            assert_eq!(entry.unwrap().read_dxil().as_deref(), Some(&new_shaders[i].dxil[..]));
            if i >= 6 {
                let new_blob_name = crate::pipeline::test_blob_name_with_hdr(
                    "graphics",
                    b"root",
                    &[&served.dxil],
                    "state",
                    false,
                );
                assert_eq!(
                    new_blob_name, old_blob_names[i],
                    "unchanged shader {i} must keep its compiled pipeline blob key"
                );
            }
        }
        assert_eq!(retranslated.load(Ordering::Relaxed), 6, "only the 6 changed shaders may retranslate");
        assert!(cert_hits() >= cert_hits_before + 14, "14 unchanged shaders must migrate via VICCERT1");
        cache.flush().unwrap();
        drop(cache);

        // Next boot under NEW serves all 20 directly without consulting the certificate or translating.
        let cache = Cache::open_with_packfile(&dir, true).unwrap();
        let panic_cert = || -> Option<&'static Armed> { panic!("already migrated; cert must not be consulted") };
        for i in 0usize..20 {
            let rules_new = *blake3::hash(&[b'n', i as u8]).as_bytes();
            let (served, _) = cached(
                &cache,
                "shader.dxil",
                &new_build,
                wave32,
                0,
                &rules_new,
                &containers[i],
                |_| panic!("warm NEW cache must not translate shader {i}"),
                &panic_cert,
            )
            .unwrap();
            assert_eq!(served, new_shaders[i]);
        }
        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_length_corrupted_and_mixed_generation_cert_is_refused_before_arming() {
        let dir = std::env::temp_dir().join(format!(
            "larp-viccert-samelen-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let old = [0x61; 32];
        let new = [0x62; 32];
        let profile = [0x63; 32];
        let good = Cert {
            old_build: old,
            new_build: new,
            host_profile_digest: profile,
            entries: vec![
                larp_pipeline::cert::CertEntry {
                    container_blake3: [0x11; 32],
                    wave32: 1,
                    flags: 0,
                    rules_old: [0x21; 32],
                    rules_new: [0x31; 32],
                    translated_blake3: [0x41; 32],
                },
                larp_pipeline::cert::CertEntry {
                    container_blake3: [0x12; 32],
                    wave32: 1,
                    flags: 0,
                    rules_old: [0x22; 32],
                    rules_new: [0x32; 32],
                    translated_blake3: [0x42; 32],
                },
            ],
        };
        let mut flipped = good.encode();
        // Same-length 1-bit flip inside entry table while header & count remain intact.
        flipped[larp_pipeline::cert::HEADER_LEN + 7] ^= 0x01;
        let same_len_bad = dir.join("same-len-flipped.viccert");
        std::fs::write(&same_len_bad, &flipped).unwrap();
        assert!(
            arm_cert(&dir, &same_len_bad, &new, &profile).is_none(),
            "same-length 1-bit corrupted certificate must fail closed before arming"
        );

        // Mixed-generation splice: valid header for `new` + entries of equal length from `prev`.
        let prev = Cert {
            old_build: old,
            new_build: [0x69; 32],
            host_profile_digest: profile,
            entries: vec![
                larp_pipeline::cert::CertEntry {
                    container_blake3: [0x11; 32],
                    wave32: 1,
                    flags: 0,
                    rules_old: [0x21; 32],
                    rules_new: [0x31; 32],
                    translated_blake3: [0x99; 32],
                },
                good.entries[1],
            ],
        };
        let good_bytes = good.encode();
        let prev_bytes = prev.encode();
        assert_eq!(good_bytes.len(), prev_bytes.len());
        let mut mixed = Vec::with_capacity(good_bytes.len());
        mixed.extend_from_slice(&good_bytes[..larp_pipeline::cert::HEADER_LEN]);
        mixed.extend_from_slice(&prev_bytes[larp_pipeline::cert::HEADER_LEN..]);
        let mixed_path = dir.join("mixed-gen.viccert");
        std::fs::write(&mixed_path, &mixed).unwrap();
        assert!(
            arm_cert(&dir, &mixed_path, &new, &profile).is_none(),
            "same-length mixed-generation certificate must fail closed before arming"
        );

        // Fallback still skips both same-length damaged files and arms a valid certificate.
        let valid_path = dir.join("valid.viccert");
        good.write_atomic(&valid_path).unwrap();
        let armed = arm_first_matching_cert(&dir, &[same_len_bad, mixed_path, valid_path], &new, &profile)
            .expect("must skip same-length damaged certs and arm the valid fallback");
        assert_eq!(armed.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn startup_build_and_cert_discovery_never_deadlock_across_cert_states() {
        const CHILD_MODE: &str = "LARP_TEST_CERT_STARTUP_MODE";
        const CHILD_DIR: &str = "LARP_TEST_CERT_STARTUP_DIR";
        if let Ok(mode) = std::env::var(CHILD_MODE) {
            let dir = PathBuf::from(std::env::var_os(CHILD_DIR).unwrap());
            match mode.as_str() {
                "print-digests" => {
                    let b = build();
                    let p = host_profile();
                    println!(
                        "DIGESTS {} {}",
                        larp_pipeline::cert::encode_hex(b),
                        larp_pipeline::cert::encode_hex(p)
                    );
                }
                "startup" => {
                    use_shader_cache(dir);
                    let _ = build();
                    let armed = arm_default_cert();
                    println!("STARTUP_OK armed={armed}");
                }
                other => panic!("unexpected child mode {other}"),
            }
            return;
        }

        let run_child_with_deadline = |mode: &str, dir: &Path| -> String {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "shader_cache::incremental_cert_tests::startup_build_and_cert_discovery_never_deadlock_across_cert_states",
                    "--nocapture",
                ])
                .env(CHILD_MODE, mode)
                .env(CHILD_DIR, dir)
                .env_remove(CERT_ENV)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .expect("spawn fresh startup child");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            loop {
                match child.try_wait().expect("poll startup child") {
                    Some(_) => {
                        let out = child.wait_with_output().expect("collect child output");
                        assert!(
                            out.status.success(),
                            "child mode={mode} failed ({}):\nstdout:\n{}\nstderr:\n{}",
                            out.status,
                            String::from_utf8_lossy(&out.stdout),
                            String::from_utf8_lossy(&out.stderr)
                        );
                        return String::from_utf8_lossy(&out.stdout).into_owned();
                    }
                    None if std::time::Instant::now() >= deadline => {
                        let _ = child.kill();
                        let _ = child.wait();
                        panic!("DEADLOCK: child mode={mode} did not finish within 20s");
                    }
                    None => std::thread::sleep(std::time::Duration::from_millis(25)),
                }
            }
        };

        let root = std::env::temp_dir().join(format!(
            "larp-cert-startup-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let probe_dir = root.join("probe");
        std::fs::create_dir_all(&probe_dir).unwrap();
        let probe_out = run_child_with_deadline("print-digests", &probe_dir);
        let line = probe_out
            .lines()
            .find(|l| l.starts_with("DIGESTS "))
            .expect("missing DIGESTS line");
        let mut parts = line.split_whitespace();
        let _ = parts.next();
        let cur_build = larp_pipeline::cert::decode_hex_32(parts.next().unwrap()).unwrap();
        let cur_profile = larp_pipeline::cert::decode_hex_32(parts.next().unwrap()).unwrap();

        // (a) Valid matching certificate
        let valid_dir = root.join("valid");
        std::fs::create_dir_all(&valid_dir).unwrap();
        let mut old_build = cur_build;
        old_build[0] ^= 0xff;
        Cert {
            old_build,
            new_build: cur_build,
            host_profile_digest: cur_profile,
            entries: vec![larp_pipeline::cert::CertEntry {
                container_blake3: [0x11; 32],
                wave32: 1,
                flags: 0,
                rules_old: [0x22; 32],
                rules_new: [0x33; 32],
                translated_blake3: [0x44; 32],
            }],
        }
        .write_atomic(&valid_dir.join(CERT_FILE))
        .unwrap();
        let out_valid = run_child_with_deadline("startup", &valid_dir);
        assert!(out_valid.contains("STARTUP_OK armed=1"), "{out_valid}");

        // (b) Stale (wrong new_build) certificate
        let stale_dir = root.join("stale");
        std::fs::create_dir_all(&stale_dir).unwrap();
        let mut stale_build = cur_build;
        stale_build[1] ^= 0xff;
        Cert {
            old_build,
            new_build: stale_build,
            host_profile_digest: cur_profile,
            entries: vec![],
        }
        .write_atomic(&stale_dir.join(CERT_FILE))
        .unwrap();
        let out_stale = run_child_with_deadline("startup", &stale_dir);
        assert!(out_stale.contains("STARTUP_OK armed=0"), "{out_stale}");

        // (c) Truncated certificate
        let trunc_dir = root.join("truncated");
        std::fs::create_dir_all(&trunc_dir).unwrap();
        std::fs::write(trunc_dir.join(CERT_FILE), b"VICCERT2\x01\x02\x03").unwrap();
        let out_trunc = run_child_with_deadline("startup", &trunc_dir);
        assert!(out_trunc.contains("STARTUP_OK armed=0"), "{out_trunc}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn exit_flush_returns_within_budget_when_writer_is_stalled() {
        use std::sync::{Arc, Condvar, Mutex};
        use std::time::{Duration, Instant};

        let dir = std::env::temp_dir().join(format!(
            "larp-shader-stalled-flush-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let g = Arc::clone(&gate);
        let e = Arc::clone(&entered);
        let options = larp_pipeline::PackfileOptions {
            before_batch: Some(larp_pipeline::WriterHook(Arc::new(move || {
                {
                    let mut s = e.0.lock().unwrap();
                    *s = true;
                    e.1.notify_all();
                }
                let mut rel = g.0.lock().unwrap();
                while !*rel {
                    rel = g.1.wait(rel).unwrap();
                }
            }))),
            ..larp_pipeline::PackfileOptions::default()
        };

        let cache = Cache::open_with_packfile_options(&dir, options).unwrap();
        cache
            .packfile()
            .unwrap()
            .put([0x77; 32], b"pending-translation".to_vec())
            .unwrap();

        {
            let started = entered.0.lock().unwrap();
            let (guard, _) = entered
                .1
                .wait_timeout_while(started, Duration::from_secs(5), |s| !*s)
                .unwrap();
            assert!(*guard, "shader packfile writer never entered before_batch");
        }

        let t0 = Instant::now();
        let flushed = flush_cache_timeout(&cache, Duration::from_millis(120));
        let elapsed = t0.elapsed();
        assert!(!flushed, "bounded exit flush must report timeout when writer is stalled");
        assert!(
            elapsed < Duration::from_secs(2),
            "bounded exit flush blocked for {elapsed:?}"
        );

        {
            let mut rel = gate.0.lock().unwrap();
            *rel = true;
            gate.1.notify_all();
        }
        assert!(flush_cache_timeout(&cache, Duration::from_secs(5)));
        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vsh4_codec_pins_distinct_field_values_and_layout() {
        let mut shader = larp_shader::emit::translate(CONTAINER).expect("fixture translates");
        shader.user_data = vec![
            UserData { index: 1, slot: 2, root: RootType::Table, dword: 3, sparse: 4 },
            UserData { index: 5, slot: 6, root: RootType::Constants, dword: 7, sparse: 8 },
        ];
        // Keep translated `samplers` / `static_samplers` consistent with `shader.dxil`
        // so `decode()`'s `numbered_as_its_dxil` check succeeds.
        shader.root_cbvs = vec![10, 11];
        shader.root_srvs = vec![12, 13, 14];
        shader.root_uavs = vec![15];
        shader.root_indexed_views = vec![RootIndexedView {
            table_slot: 1,
            constant_slot: 2,
            constant_dword: 3,
            byte_offset: 4,
            shift: 5,
        }];
        shader.half_views = vec![(7, 8)];
        shader.half_accesses = 9;
        shader.lds_meetings = [101, 202];
        shader.constant_reads = vec![(3, 4, 5, 6)];
        shader.slot_views = vec![(16, 17)];
        shader.flat_tables = vec![(18, 19)];
        shader.promo_cbvs = vec![PromoCbv {
            reg: 2,
            table_slot: 3,
            entry_idx: 4,
            max_bytes: 256,
        }];
        shader.static_views = vec![larp_shader::emit::StaticView {
            reg: 1,
            table_slot: 2,
            entry_idx: 3,
            uav: false,
            shape: 2,
            comp_ty: 9,
            comp_count: 4,
        }];
        shader.store_provenance = larp_shader::emit::StoreProvenance {
            store_flags: larp_shader::emit::StoreProvenance::STORES_ROOT_UAV
                | larp_shader::emit::StoreProvenance::STORES_FIXED_TABLE_BUF
                | larp_shader::emit::StoreProvenance::STORES_FIXED_TABLE_IMG,
            accesses_resources: true,
            written_table_uavs: vec![
                (1, 2, larp_shader::emit::StoreKind::Buffer),
                (3, 4, larp_shader::emit::StoreKind::Image),
            ],
        };

        let encoded = encode(&shader);
        assert!(encoded.starts_with(b"VSH4"));
        let decoded = decode(&encoded).expect("VSH4 fixture must decode");
        assert_eq!(decoded, shader, "every distinct field must round-trip in exact slot order");

        // Swapping any two same-width trailing fields must change the encoded bytes and decoded fields.
        let mut swapped = shader.clone();
        swapped.lds_meetings = [202, 101];
        assert_ne!(encode(&swapped), encoded);
        assert_eq!(decode(&encode(&swapped)).unwrap().lds_meetings, [202, 101]);
    }
}

#[cfg(test)]
mod learned_no_live_quads_tests {
    use super::*;

    fn cache_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-learned-quads-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn files(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect()
    }

    #[test]
    fn suspects_of_a_removal_are_merged_with_the_ones_known_and_read_back() {
        let dir = cache_dir("merge");
        let path = dir.join(LEARNED_NO_LIVE_QUADS_FILE);
        assert_eq!(learn_no_live_quads_in(&dir, &[]).unwrap(), 0);
        assert!(files(&dir).is_empty());

        assert_eq!(learn_no_live_quads_in(&dir, &[0x19ac_d330_dacc_8f32, 0x0a, 0x0a]).unwrap(), 2);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "000000000000000a\n19acd330dacc8f32\n");

        std::fs::write(&path, "19ACD330DACC8F32\r\nnot a hash\n\n43fc2af1f70920f1").unwrap();
        assert_eq!(learn_no_live_quads_in(&dir, &[0x19ac_d330_dacc_8f32]).unwrap(), 0);
        assert_eq!(learn_no_live_quads_in(&dir, &[0x01, 0x19ac_d330_dacc_8f32]).unwrap(), 1);
        assert_eq!(learned_no_live_quads(&dir), [0x01, 0x19ac_d330_dacc_8f32, 0x43fc_2af1_f709_20f1]);
        assert_eq!(files(&dir), [LEARNED_NO_LIVE_QUADS_FILE]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_learned_list_is_bounded_and_a_missing_folder_is_an_error() {
        let dir = cache_dir("bound");
        let many: Vec<u64> = (0..2 * LEARNED_NO_LIVE_QUADS_MOST as u64).collect();
        assert_eq!(learn_no_live_quads_in(&dir, &many).unwrap(), LEARNED_NO_LIVE_QUADS_MOST);
        assert_eq!(learn_no_live_quads_in(&dir, &[u64::MAX]).unwrap(), 0);
        assert_eq!(learned_no_live_quads(&dir), many[..LEARNED_NO_LIVE_QUADS_MOST]);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(learn_no_live_quads_in(&dir, &[1]).is_err());
    }
}
