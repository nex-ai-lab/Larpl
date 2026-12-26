//! Offline compilation of the pipelines a cache's catalog lists, for
//! `larp precompile`: the parent plans and checks what is already compiled,
//! each worker process makes its share of host pipelines through the same
//! path a run takes and writes their blobs into a shard of the scope's
//! packfile.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter3, IDXGIFactory6,
};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows::core::{Interface, PCSTR, w};

use super::Shader;
use super::created::{self, Listed, ListedShaders};
use super::host::{GraphicsState, HostPipeline};

use super::roots::{FILE as ROOTS_FILE, TAG as ROOTS_TAG, parse as roots, with_list_lock};
#[cfg(test)]
use super::roots::LOCK as ROOTS_LOCK;

const IDENTITY_DOMAIN: &[u8] = b"larp-precompile-identity-v1\0";
const NVAPI_INITIALIZE: u32 = 0x0150_E828;
const NVAPI_D3D1X_DISABLE_SHADER_DISK_CACHE: u32 = 0xD0CB_CA7D;

/// One recipe of the catalog chosen for compilation.
pub struct Planned {
    pub ordinal: u32,
    pub key: String,
    pub primary: String,
    pub weight: u64,
    pub inputs: [u8; 32],
}

/// The recipes of the process's pipelines folder chosen by [`plan`], with
/// the shaders they name.
pub struct Plan {
    pub records: Vec<Planned>,
    pub listed: usize,
    pub unresolved: usize,
    resolved: Vec<Vec<Arc<Shader>>>,
}

/// Picks, in file order, the recipes of `created-pipelines.bin` whose shaders
/// `created-shaders.bin` holds (with `essential`, only compute, culling and
/// shadow pipelines and those earlier runs drew), at most `limit` of them.
pub fn plan(essential: bool, limit: Option<usize>) -> Result<Plan, String> {
    crate::host::host().ok_or("no D3D12 host device")?;
    let catalog = created::container_catalog();
    let mut stored = ListedShaders::from_catalog(&catalog, created::guest_shader_mmap());
    let mut important = HashSet::new();
    if essential {
        important = created::drawn();
        important.extend(created::quads());
    }
    let mut plan = Plan {
        records: Vec::new(),
        listed: 0,
        unresolved: 0,
        resolved: Vec::new(),
    };
    let mut programs = HashMap::new();
    created::visit_list(|listed, states| {
        let ordinal = plan.listed as u32;
        plan.listed += 1;
        if limit.is_some_and(|limit| plan.records.len() >= limit) {
            return;
        }
        let Some(shaders) = resolve(&mut stored, &listed) else {
            plan.unresolved += 1;
            return;
        };
        let graphics = listed.intern_graphics(states);
        let key = listed.key_with(graphics.as_deref());
        if essential
            && !shaders
                .iter()
                .any(|s| s.stage == "compute" || s.cull || s.shadow)
            && !important.contains(&key)
        {
            return;
        }
        plan.records.push(Planned {
            ordinal,
            primary: shaders.first().map(|s| s.hash.clone()).unwrap_or_default(),
            weight: shaders.iter().map(|s| s.container.len() as u64).sum(),
            inputs: recipe_inputs(&shaders, &mut programs),
            key,
        });
        plan.resolved.push(shaders);
    });
    Ok(plan)
}

/// The container hashes every recipe of the process's pipelines folder names.
pub fn named_shaders() -> HashSet<String> {
    let mut named = HashSet::new();
    created::visit_list(|listed, _| named.extend(listed.shaders.into_iter().map(|(_, hash)| hash)));
    named
}

const NVIDIA_SHADOW_REPLACE_HASH: &str = "191ecaed66eea3b1";

/// Normalized `LARP_NVIDIA_SHADOW_REPLACE` selector for `191ecaed66eea3b1`
/// (`CS_ShadowRenderTiledCascades`) matching `shader_replace::nvidia_shadow_policy`.
fn nvidia_shadow_replace_mode(value: Option<&str>) -> u8 {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "o3" | "on") => 1,
        Some("od") => 2,
        Some("0" | "off" | "skip") => 3,
        _ => 0,
    }
}

fn shader_skipped_by_replace_env(hash: &str, skip_env: Option<&str>) -> bool {
    let Some(raw) = skip_env else {
        return false;
    };
    let lower = hash.to_ascii_lowercase();
    raw.split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_start_matches("0x").trim_start_matches("0X").to_ascii_lowercase())
        .any(|entry| entry == lower)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StageReplaceSelection {
    uses_replacement: bool,
    skipped_by_env: bool,
    nvidia_shadow_mode: Option<u8>,
}

/// Computes a per-stage replacement salt for a recipe. Returns `None` when no
/// stage in the recipe interacts with shader replacement (so unrelated recipes
/// keep identical markers across edits to other replacements). Otherwise hashes
/// every stage's index and effective selection (`uses_replacement`,
/// `LARP_SHADER_REPLACE_SKIP`, and `LARP_NVIDIA_SHADOW_REPLACE` for
/// `191ecaed66eea3b1`) plus `replace_identity` when any stage uses a replacement.
fn effective_replace_salt(
    stages: &[StageReplaceSelection],
    replace_identity: &[u8; 32],
) -> Option<[u8; 32]> {
    let any_relevant = stages
        .iter()
        .any(|s| s.uses_replacement || s.skipped_by_env || s.nvidia_shadow_mode.is_some());
    if !any_relevant {
        return None;
    }
    let any_active = stages.iter().any(|s| s.uses_replacement && !s.skipped_by_env);
    let mut hash = blake3::Hasher::new();
    hash.update(b"larp-recipe-replace-v3\0");
    hash.update(&[u8::from(any_active)]);
    if any_active {
        hash.update(replace_identity);
    }
    for (stage_idx, sel) in stages.iter().enumerate() {
        hash.update(&(stage_idx as u32).to_le_bytes());
        hash.update(&[
            u8::from(sel.uses_replacement),
            u8::from(sel.skipped_by_env),
            sel.nvidia_shadow_mode.map_or(0, |mode| mode + 1),
        ]);
    }
    Some(*hash.finalize().as_bytes())
}

fn shader_uses_replacement(shader: &Shader) -> bool {
    crate::shader_replace::has_active_replacement(&shader.hash, shader.stage)
        || crate::shader_replace::quad_fallback(&shader.hash, shader.stage)
        || crate::shader_replace::layer_constants(&shader.hash)
        || crate::shader_replace::heap_structures(&shader.hash)
}

fn recipe_inputs(shaders: &[Arc<Shader>], programs: &mut HashMap<*const Shader, [u8; 32]>) -> [u8; 32] {
    let skip_env = std::env::var("LARP_SHADER_REPLACE_SKIP").ok();
    let has_nvidia_shadow = shaders
        .iter()
        .any(|shader| shader.stage == "compute" && shader.hash == NVIDIA_SHADOW_REPLACE_HASH);
    let nvidia_shadow_env = has_nvidia_shadow
        .then(|| std::env::var("LARP_NVIDIA_SHADOW_REPLACE").ok())
        .flatten();
    let stage_selections: Vec<StageReplaceSelection> = shaders
        .iter()
        .map(|shader| {
            let uses_replacement = shader_uses_replacement(shader);
            let skipped_by_env = shader_skipped_by_replace_env(&shader.hash, skip_env.as_deref());
            let nvidia_shadow_mode = (shader.stage == "compute" && shader.hash == NVIDIA_SHADOW_REPLACE_HASH)
                .then(|| nvidia_shadow_replace_mode(nvidia_shadow_env.as_deref()));
            StageReplaceSelection {
                uses_replacement,
                skipped_by_env,
                nvidia_shadow_mode,
            }
        })
        .collect();
    let replace_identity = if stage_selections.iter().any(|s| s.uses_replacement && !s.skipped_by_env) {
        crate::shader_replace::identity()
    } else {
        [0u8; 32]
    };
    let replace = effective_replace_salt(&stage_selections, &replace_identity);
    recipe_digest_with_replace(
        shaders.iter().map(|shader| {
            let inputs = *programs
                .entry(Arc::as_ptr(shader))
                .or_insert_with(|| crate::shader_cache::program_inputs(shader.container.as_slice()));
            (shader.stage, inputs)
        }),
        replace.as_ref(),
    )
}

#[cfg(test)]
fn recipe_digest<'a>(programs: impl IntoIterator<Item = (&'a str, [u8; 32])>) -> [u8; 32] {
    recipe_digest_with_replace(programs, None)
}

fn recipe_digest_with_replace<'a>(
    programs: impl IntoIterator<Item = (&'a str, [u8; 32])>,
    replace_identity: Option<&[u8; 32]>,
) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for (stage, inputs) in programs {
        hash.update(&(stage.len() as u64).to_le_bytes());
        hash.update(stage.as_bytes());
        hash.update(&inputs);
    }
    if let Some(replace) = replace_identity {
        hash.update(b"larp-recipe-replace-v1\0");
        hash.update(replace);
    }
    *hash.finalize().as_bytes()
}

fn resolve(stored: &mut ListedShaders<'_>, listed: &Listed) -> Option<Vec<Arc<Shader>>> {
    listed
        .shaders
        .iter()
        .map(|(stage, hash)| stored.resolve(stage, hash))
        .collect()
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Translation {
    pub shaders: usize,
    pub translated: usize,
    pub failed: usize,
    pub quad_variants: usize,
}

impl Plan {
    /// Translates each distinct shader of the records at `indices` once, on
    /// `threads` threads, into the shader cache, on this process's host device.
    pub fn translate(&self, indices: &[usize], threads: usize) -> Result<Translation, String> {
        crate::host::host().ok_or("no D3D12 host device")?;
        let quads = created::quads();
        let mut seen = HashSet::new();
        let mut unique: Vec<(&Arc<Shader>, bool)> = Vec::new();
        for &at in indices {
            let quad = self.records.get(at).is_some_and(|r| quads.contains(&r.key));
            for shader in self.resolved.get(at).into_iter().flatten() {
                if seen.insert((Arc::as_ptr(shader), false)) {
                    unique.push((shader, false));
                }
                if quad && seen.insert((Arc::as_ptr(shader), true)) {
                    unique.push((shader, true));
                }
            }
        }
        let next = AtomicUsize::new(0);
        let translated = AtomicUsize::new(0);
        let quad_variants = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads.clamp(1, unique.len().max(1)) {
                scope.spawn(|| {
                    while let Some(&(shader, quad)) =
                        unique.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        if quad {
                            if shader.quad_translated().is_some() {
                                quad_variants.fetch_add(1, Ordering::Relaxed);
                            }
                        } else if shader.translated().is_some() {
                            translated.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        let shaders = unique.iter().filter(|(_, quad)| !quad).count();
        let translated = translated.into_inner();
        Ok(Translation {
            shaders,
            translated,
            failed: shaders - translated,
            quad_variants: quad_variants.into_inner(),
        })
    }
}

/// The blob scope folder under `pipelines` of the first high-performance
/// hardware adapter, found without making a device.
pub fn probe_scope(pipelines: &Path) -> Option<PathBuf> {
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let mut index = 0;
        while let Ok(adapter) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter3>(
            index,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        ) {
            index += 1;
            let software = adapter
                .GetDesc1()
                .is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
            if software {
                continue;
            }
            let identity = crate::host::windows_pipeline_identity(&adapter, false)?;
            return Some(super::blobs::scope_dir(pipelines, identity));
        }
        None
    }
}

/// A blob scope's packfile owned by this process, so no game or other
/// precompile writes the scope while it is held.
pub struct ScopeHold {
    scope: PathBuf,
    store: larp_pipeline::PackfileStore,
}

/// Takes the scope's packfile for this process; fails while a running game
/// or precompile owns it.
pub fn hold_scope(scope: &Path) -> Result<ScopeHold, String> {
    Ok(ScopeHold {
        scope: scope.to_path_buf(),
        store: writable_scope(scope)?,
    })
}

impl ScopeHold {
    pub fn scope(&self) -> &Path {
        &self.scope
    }

    /// Which of `plan`'s records the held packfile already has a precompile marker for.
    pub fn compiled(&self, plan: &Plan) -> Result<Vec<bool>, String> {
        crate::host::host().ok_or("no D3D12 host device")?;
        let records: Vec<(&str, [u8; 32])> = plan.records.iter().map(|r| (r.key.as_str(), r.inputs)).collect();
        let found = compiled_in(&self.store, &identity(), &created::quads(), &records);
        self.store.flush().map_err(|e| format!("{e:#}"))?;
        Ok(found)
    }

    /// Releases the packfile and takes it again at once, merging every shard beside it.
    pub fn merge(self) -> Result<Merged, String> {
        self.store.flush().map_err(|e| format!("{e:#}"))?;
        let scope = self.scope;
        drop(self.store);
        merge(&scope)
    }
}

const COMPILED_PARALLEL_MIN: usize = 256;
const COMPILED_PARALLEL_MAX_THREADS: usize = 8;

fn compiled_in(
    store: &larp_pipeline::PackfileStore,
    identity: &[u8; 32],
    quads: &HashSet<String>,
    records: &[(&str, [u8; 32])],
) -> Vec<bool> {
    let threads = if records.len() >= COMPILED_PARALLEL_MIN {
        std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .clamp(1, COMPILED_PARALLEL_MAX_THREADS)
    } else {
        1
    };
    compiled_in_with_threads(store, identity, quads, records, threads)
}

fn compiled_in_with_threads(
    store: &larp_pipeline::PackfileStore,
    identity: &[u8; 32],
    quads: &HashSet<String>,
    records: &[(&str, [u8; 32])],
    threads: usize,
) -> Vec<bool> {
    let threads = threads.clamp(1, records.len().max(1));
    if threads <= 1 {
        return records
            .iter()
            .map(|(key, inputs)| super::blobs::recorded(store, identity, quads.contains(*key), key, inputs))
            .collect();
    }
    let mut found = vec![false; records.len()];
    let chunk_size = records.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for (in_chunk, out_chunk) in records.chunks(chunk_size).zip(found.chunks_mut(chunk_size)) {
            scope.spawn(move || {
                for ((key, inputs), slot) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                    *slot = super::blobs::recorded(store, identity, quads.contains(*key), key, inputs);
                }
            });
        }
    });
    found
}

fn identity_from(build: &[u8; 32], shader_replace: &[u8; 32], hdr_enabled: bool) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(IDENTITY_DOMAIN);
    hash.update(build);
    hash.update(shader_replace);
    hash.update(&[u8::from(hdr_enabled)]);
    *hash.finalize().as_bytes()
}

/// Global replacement salt for recipes without a direct shader replacement:
/// depends only on global RT triangle-position usage, while recipes referencing
/// an actively replaced shader additionally fold `shader_replace::identity()`
/// into their per-recipe `inputs` digest. Updating 1 replacement shader thus
/// invalidates only the recipes that reference it rather than all 84k recipes.
fn global_replace_salt(replacements_read_positions: bool) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"larp-precompile-global-replace-v2\0");
    hash.update(&[u8::from(replacements_read_positions)]);
    *hash.finalize().as_bytes()
}

fn identity() -> [u8; 32] {
    identity_from(
        crate::shader_cache::build(),
        &global_replace_salt(crate::shader_replace::replacements_read_positions()),
        crate::hdr::hdr_enabled(),
    )
}

fn writable_scope(scope: &Path) -> Result<larp_pipeline::PackfileStore, String> {
    let store = mergeable_scope(scope)?;
    if store.is_read_only() {
        return Err(read_only_scope(scope, store.open_stats()));
    }
    Ok(store)
}

fn mergeable_scope(scope: &Path) -> Result<larp_pipeline::PackfileStore, String> {
    let store = super::blobs::open_scope(scope).map_err(|e| format!("{e:#}"))?;
    let stats = store.open_stats();
    if store.is_read_only() && (stats.unlink_failed || unmerged_shards(stats) == 0) {
        return Err(read_only_scope(scope, stats));
    }
    Ok(store)
}

fn unmerged_shards(stats: &larp_pipeline::OpenStats) -> usize {
    stats.kept_shards + stats.busy_shards
}

fn read_only_scope(scope: &Path, stats: &larp_pipeline::OpenStats) -> String {
    if stats.unlink_failed {
        format!(
            "{} kept a merged shard it could not remove, so it opened read-only; close any program that has its shard files open and run precompile again",
            scope.display()
        )
    } else if unmerged_shards(stats) > 0 {
        format!(
            "{} has {} worker shards beside it that are still being written or could not be read, so it opened read-only and merged none of them; close any program writing them and run precompile again",
            scope.display(),
            unmerged_shards(stats)
        )
    } else {
        format!(
            "{} is in use by another process (a running game or precompile); close it and run precompile again",
            scope.display()
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Made {
    Whole,
    WithoutQuadVariant,
    Nothing,
}

fn marker_payload(made: Made, blobs: &[(String, bool)]) -> Option<Vec<u8>> {
    match made {
        Made::Nothing | Made::WithoutQuadVariant => None,
        Made::Whole => (!blobs.is_empty() && blobs.iter().all(|(_, kept)| *kept))
            .then(|| super::blobs::made_marker(blobs.iter().map(|(name, _)| name.as_str()))),
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Merged {
    pub entries: usize,
    pub merged_shards: usize,
    pub merged_records: usize,
    pub data_bytes: u64,
    /// Shards left beside the pack because one could not be read or was still being written.
    pub unmerged_shards: usize,
}

/// Opens the scope's packfile so it merges every shard beside it, then
/// flushes and closes it.
pub fn merge(scope: &Path) -> Result<Merged, String> {
    let store = mergeable_scope(scope)?;
    store.flush().map_err(|e| format!("{e:#}"))?;
    let stats = store.open_stats();
    Ok(Merged {
        entries: store.len(),
        merged_shards: stats.merged_shards,
        merged_records: stats.merged_shard_records,
        data_bytes: stats.data_bytes,
        unmerged_shards: unmerged_shards(stats),
    })
}

/// Records `records` as tried without a pipeline (recipes that brought their
/// worker down) in a shard of the scope, so a later precompile skips them.
pub fn mark_faulty(scope: &Path, shard: &str, records: &[&Planned]) -> Result<(), String> {
    let identity = identity();
    let quads = created::quads();
    super::blobs::open_shard_sink(scope, shard).map_err(|e| format!("{e:#}"))?;
    for record in records {
        let key = record.key.as_str();
        super::blobs::sink_mark(&identity, quads.contains(key), key, &record.inputs, super::blobs::none_marker());
    }
    match super::blobs::close_shard_sink() {
        Some(Ok(_)) | None => Ok(()),
        Some(Err(e)) => Err(format!("{e:#}")),
    }
}

/// How a worker process is set up.
pub struct Worker<'a> {
    /// The scope's root: the cache's pipelines folder, where the shard goes.
    pub pipelines: &'a Path,
    pub shard: &'a str,
    pub threads: usize,
    pub disable_disk_cache: bool,
}

/// What a worker says as it goes.
pub enum Event<'a> {
    Scope { scope: &'a Path, shard: &'a Path },
    DiskCache(Result<i32, String>),
    Start(u32),
    Done(u32, bool),
    Shaders { found: u64, translated: u64 },
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WorkerSummary {
    pub made: usize,
    pub without: usize,
    pub blobs: u64,
    pub blob_bytes: u64,
    pub markers: u64,
    pub failed_writes: u64,
}

/// Makes the host pipelines of the recipes `ordinals` of the process's
/// pipelines folder (set with the shader cache before the call) on
/// `worker.threads` threads, writing their blobs and markers into
/// `blobs.shard-<worker.shard>.bin` of the device's scope under
/// `worker.pipelines`.
pub fn work(
    worker: &Worker<'_>,
    ordinals: &[u32],
    report: &(dyn Fn(Event<'_>) + Sync),
) -> Result<WorkerSummary, String> {
    let host = crate::host::host().ok_or("no D3D12 host device")?;
    if worker.disable_disk_cache {
        report(Event::DiskCache(disable_shader_disk_cache(&host.device)));
    }
    let scope = super::blobs::current_scope_dir(worker.pipelines)
        .ok_or("no native adapter and driver identity")?;
    let identity = identity();
    let shard =
        super::blobs::open_shard_sink(&scope, worker.shard).map_err(|e| format!("{e:#}"))?;
    report(Event::Scope {
        scope: &scope,
        shard: &shard,
    });

    let wanted: HashMap<u32, usize> = ordinals
        .iter()
        .enumerate()
        .map(|(at, &o)| (o, at))
        .collect();
    struct Job {
        key: String,
        graphics: Option<Arc<GraphicsState>>,
        shaders: Option<Vec<Arc<Shader>>>,
    }
    let mut jobs: Vec<Option<Job>> = (0..ordinals.len()).map(|_| None).collect();
    let catalog = created::container_catalog();
    let mut stored = ListedShaders::from_catalog(&catalog, created::guest_shader_mmap());
    let mut ordinal = 0u32;
    created::visit_list(|listed, states| {
        if let Some(&at) = wanted.get(&ordinal) {
            let shaders = resolve(&mut stored, &listed);
            let graphics = listed.intern_graphics(states);
            let key = listed.key_with(graphics.as_deref());
            jobs[at] = Some(Job { key, graphics, shaders });
        }
        ordinal += 1;
    });
    let quads = created::quads();
    let mut programs = HashMap::new();
    let inputs: Vec<[u8; 32]> = jobs
        .iter()
        .map(|job| {
            let shaders = job.as_ref().and_then(|job| job.shaders.as_deref());
            recipe_inputs(shaders.unwrap_or_default(), &mut programs)
        })
        .collect();
    let next = AtomicUsize::new(0);
    let made = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..worker.threads.clamp(1, jobs.len().max(1)) {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let (Some(&ordinal), Some(job), Some(inputs)) =
                        (ordinals.get(at), jobs.get(at), inputs.get(at))
                    else {
                        break;
                    };
                    report(Event::Start(ordinal));
                    let ok = job.as_ref().is_some_and(|job| {
                        let quad = quads.contains(&job.key);
                        let (made, blobs) = super::blobs::logging_blobs(|| {
                            job.shaders.as_deref().map_or(Made::Nothing, |shaders| {
                                make(shaders, job.graphics.as_deref(), quad)
                            })
                        });
                        let marked = marker_payload(made, &blobs).is_some_and(|payload| {
                            super::blobs::sink_mark(&identity, quad, &job.key, inputs, &payload)
                        });
                        made == Made::Whole && marked
                    });
                    if ok {
                        made.fetch_add(1, Ordering::Relaxed);
                    }
                    report(Event::Done(ordinal, ok));
                }
            });
        }
    });
    let (found, translated) = crate::shader_cache::counts();
    report(Event::Shaders { found, translated });
    let stats = super::blobs::close_shard_sink()
        .ok_or("the shard was closed early")?
        .map_err(|e| format!("{e:#}"))?;
    let made = made.into_inner();
    Ok(WorkerSummary {
        made,
        without: jobs.len() - made,
        blobs: stats.blobs,
        blob_bytes: stats.blob_bytes,
        markers: stats.markers,
        failed_writes: stats.failed,
    })
}

fn make(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, quad: bool) -> Made {
    if HostPipeline::new(shaders, graphics, false).is_none() {
        Made::Nothing
    } else if !quad || graphics.is_none() || HostPipeline::new(shaders, graphics, true).is_some() {
        Made::Whole
    } else {
        Made::WithoutQuadVariant
    }
}

fn disable_shader_disk_cache(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
) -> Result<i32, String> {
    type QueryInterface = unsafe extern "C" fn(u32) -> *mut c_void;
    type Initialize = unsafe extern "C" fn() -> i32;
    type DisableShaderDiskCache = unsafe extern "C" fn(*mut c_void) -> i32;
    unsafe {
        let dll = LoadLibraryExW(w!("nvapi64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
            .map_err(|e| e.to_string())?;
        let query = GetProcAddress(
            dll,
            PCSTR::from_raw(c"nvapi_QueryInterface".as_ptr().cast()),
        )
        .ok_or("nvapi_QueryInterface is missing")?;
        let query =
            std::mem::transmute::<unsafe extern "system" fn() -> isize, QueryInterface>(query);
        let initialize = query(NVAPI_INITIALIZE);
        let disable = query(NVAPI_D3D1X_DISABLE_SHADER_DISK_CACHE);
        if initialize.is_null() || disable.is_null() {
            return Err("NvAPI_D3D1x_DisableShaderDiskCache is not exported".to_owned());
        }
        let status = std::mem::transmute::<*mut c_void, Initialize>(initialize)();
        if status != 0 {
            return Err(format!("NvAPI_Initialize returned {status}"));
        }
        Ok(std::mem::transmute::<*mut c_void, DisableShaderDiskCache>(
            disable,
        )(device.as_raw()))
    }
}

/// Appends to `main`'s root signature list those of `private` it lacks, in
/// `private`'s order; returns how many were appended.
pub fn merge_roots(private: &Path, main: &Path) -> std::io::Result<usize> {
    let theirs = read_or_empty(&private.join(ROOTS_FILE))?;
    with_list_lock(main, || merge_locked(&theirs, main))
}

fn merge_locked(theirs: &[u8], main: &Path) -> std::io::Result<usize> {
    let path = main.join(ROOTS_FILE);
    let ours = read_or_empty(&path)?;
    let (known, whole) = roots(&ours);
    let known: HashSet<&[u8]> = known.into_iter().collect();
    let (fresh, _) = roots(theirs);
    let fresh: Vec<&[u8]> = fresh
        .into_iter()
        .filter(|root| !known.contains(root))
        .collect();
    if fresh.is_empty() {
        return Ok(0);
    }
    let mut out = if whole == 0 {
        ROOTS_TAG.to_vec()
    } else {
        ours[..whole].to_vec()
    };
    let mut seen = HashSet::new();
    let mut appended = 0;
    for root in fresh {
        if seen.insert(root) {
            out.extend_from_slice(&(root.len() as u32).to_le_bytes());
            out.extend_from_slice(root);
            appended += 1;
        }
    }
    let staged = main.join(format!(
        "{ROOTS_FILE}.{}-{}.precompile",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let published = publish(&staged, &path, &out);
    if published.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    published.map(|()| appended)
}

fn publish(staged: &Path, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(staged)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(staged, path)
}

fn read_or_empty(path: &Path) -> std::io::Result<Vec<u8>> {
    match std::fs::read(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        read => read,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(roots: &[&[u8]]) -> Vec<u8> {
        let mut out = ROOTS_TAG.to_vec();
        for root in roots {
            out.extend_from_slice(&(root.len() as u32).to_le_bytes());
            out.extend_from_slice(root);
        }
        out
    }

    fn base(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("larp-precompile-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        base
    }

    #[test]
    fn a_read_only_scope_says_whether_a_shard_could_not_be_removed_or_merged_or_another_process_holds_it() {
        let scope = Path::new("cache-v06").join("blobs");
        let stats = |unlink_failed, kept_shards, busy_shards| larp_pipeline::OpenStats {
            unlink_failed,
            kept_shards,
            busy_shards,
            ..Default::default()
        };
        let held = read_only_scope(&scope, &stats(false, 0, 0));
        let stuck = read_only_scope(&scope, &stats(true, 1, 0));
        let unmerged = read_only_scope(&scope, &stats(false, 1, 1));
        assert!(held.contains("in use by another process"));
        assert!(!stuck.contains("another process"));
        assert!(stuck.contains("could not remove"));
        assert!(!unmerged.contains("another process"));
        assert!(!unmerged.contains("could not remove"));
        assert!(unmerged.contains("2 worker shards"));
        for said in [&held, &stuck, &unmerged] {
            assert!(said.starts_with(&scope.display().to_string()));
        }
    }

    #[test]
    fn a_plan_makes_the_host_device_before_keying_its_records() {
        const CHILD: &str = "LARP_TEST_PRECOMPILE_PLAN_CHILD";
        const NAME: &str = "pipeline::precompile::tests::a_plan_makes_the_host_device_before_keying_its_records";
        if std::env::var_os(CHILD).is_some() {
            assert!(crate::host::host_if_initialized().is_none());
            assert_eq!(plan(true, Some(0)).map(|plan| plan.records.len()), Ok(0));
            assert!(crate::host::host_if_initialized().is_some());
            return;
        }
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--test-threads=1"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert!(child.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&child.stderr));
    }

    #[test]
    fn a_merge_reports_a_worker_shard_it_left_unmerged() {
        let scope = base("unmerged").join("blobs-x");
        let digest = super::super::blobs::open_scope(&scope).unwrap().scope_digest();
        let busy = larp_pipeline::PackfileShardWriter::create_tagged(&scope, "blobs", digest, "busy").unwrap();
        assert_eq!(merge(&scope).unwrap().unmerged_shards, 1);
        busy.finish().unwrap();
        let merged = merge(&scope).unwrap();
        assert_eq!((merged.unmerged_shards, merged.merged_shards), (0, 1));
        let _ = std::fs::remove_dir_all(scope.parent().unwrap());
    }

    #[test]
    fn a_hold_is_refused_while_a_worker_shard_is_unmerged_and_taken_once_it_finishes() {
        let scope = base("held-unmerged").join("blobs-x");
        let digest = super::super::blobs::open_scope(&scope).unwrap().scope_digest();
        let busy = larp_pipeline::PackfileShardWriter::create_tagged(&scope, "blobs", digest, "busy").unwrap();
        let refused = hold_scope(&scope).err().expect("a hold beside a busy worker shard must be refused");
        assert!(refused.contains("1 worker shards"), "{refused}");
        assert!(!refused.contains("another process"), "{refused}");
        assert!(super::super::blobs::open_scope(&scope).unwrap().is_read_only());
        busy.finish().unwrap();
        let held = hold_scope(&scope).unwrap();
        assert!(!held.store.is_read_only());
        assert!(super::super::blobs::open_scope(&scope).unwrap().is_read_only());
        drop(held);
        let _ = std::fs::remove_dir_all(scope.parent().unwrap());
    }

    #[test]
    fn compiled_counts_a_marker_only_for_this_identity_quad_need_and_stored_blobs() {
        use super::super::blobs::{made_marker, none_marker};
        let scope = base("compiled").join("blobs-x");
        let identity = [7u8; 32];
        let quads: HashSet<String> = ["q".to_owned()].into();
        let store = super::super::blobs::open_scope(&scope).unwrap();
        let inputs = recipe_digest([("vertex", [1u8; 32]), ("pixel", [2u8; 32])]);
        let records = |keys: &[&'static str]| -> Vec<(&'static str, [u8; 32])> {
            keys.iter().map(|key| (*key, inputs)).collect()
        };
        assert_eq!(compiled_in(&store, &identity, &quads, &records(&["a", "b"])), [false, false]);
        let put_marker = |quad: bool, key: &str, payload: Vec<u8>| {
            let mut h = blake3::Hasher::new();
            h.update(b"larp-precompile-record-v4\0");
            h.update(&identity);
            h.update(&[u8::from(quad)]);
            h.update(&inputs);
            h.update(key.as_bytes());
            store.put(*h.finalize().as_bytes(), payload).unwrap();
        };
        store.put(*blake3::hash(b"blob-a").as_bytes(), b"a".to_vec()).unwrap();
        put_marker(false, "a", made_marker(["blob-a"]));
        put_marker(false, "c", none_marker().to_vec());
        put_marker(false, "q", made_marker(["blob-a"]));
        put_marker(false, "gone", made_marker(["blob-missing"]));
        assert_eq!(
            compiled_in(&store, &identity, &quads, &records(&["a", "b", "c", "q", "gone"])),
            [true, false, true, false, false]
        );
        assert_eq!(compiled_in(&store, &[8u8; 32], &quads, &records(&["a", "c"])), [false, false]);
        let overridden = recipe_digest([("vertex", [1u8; 32]), ("pixel", [3u8; 32])]);
        assert_ne!(overridden, inputs);
        assert_eq!(
            compiled_in(&store, &identity, &quads, &[("a", overridden), ("c", inputs)]),
            [false, true]
        );
        assert_ne!(recipe_digest([("pixel", [2u8; 32]), ("vertex", [1u8; 32])]), inputs);
        assert_ne!(recipe_digest([("vertexp", [1u8; 32]), ("ixel", [2u8; 32])]), inputs);
        drop(store);
        let _ = std::fs::remove_dir_all(scope.parent().unwrap());
    }

    #[test]
    fn a_made_marker_needs_every_blob_kept_and_a_failed_base_is_left_for_the_next_run() {
        use super::super::blobs::made_marker;
        let kept = |name: &str| (name.to_owned(), true);
        assert_eq!(marker_payload(Made::Nothing, &[]), None);
        assert_eq!(marker_payload(Made::Nothing, &[kept("a")]), None);
        assert_eq!(marker_payload(Made::Whole, &[]), None);
        assert_eq!(marker_payload(Made::Whole, &[kept("a"), ("b".to_owned(), false)]), None);
        assert_eq!(marker_payload(Made::Whole, &[kept("a"), kept("b")]), Some(made_marker(["a", "b"])));
        assert_eq!(marker_payload(Made::WithoutQuadVariant, &[kept("a")]), None);
        assert_eq!(marker_payload(Made::WithoutQuadVariant, &[]), None);
    }

    #[test]
    fn an_unreadable_worker_root_list_is_an_error_and_leaves_the_main_list_alone() {
        let base = base("roots-unreadable");
        let (main, private) = (base.join("main"), base.join("private"));
        std::fs::create_dir_all(&main).unwrap();
        std::fs::create_dir_all(private.join(ROOTS_FILE)).unwrap();
        std::fs::write(main.join(ROOTS_FILE), list(&[b"a"])).unwrap();
        assert!(merge_roots(&private, &main).is_err());
        assert_eq!(std::fs::read(main.join(ROOTS_FILE)).unwrap(), list(&[b"a"]));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn concurrent_root_merges_keep_every_signature() {
        let base = base("roots-concurrent");
        let main = base.join("main");
        std::fs::create_dir_all(&main).unwrap();
        let privates: Vec<PathBuf> = (0..8u8)
            .map(|i| {
                let private = base.join(format!("w{i}"));
                std::fs::create_dir_all(&private).unwrap();
                std::fs::write(private.join(ROOTS_FILE), list(&[&[b'r', i]])).unwrap();
                private
            })
            .collect();
        for _ in 0..10 {
            let _ = std::fs::remove_file(main.join(ROOTS_FILE));
            std::thread::scope(|s| {
                for private in &privates {
                    s.spawn(|| merge_roots(private, &main).unwrap());
                }
            });
            let bytes = std::fs::read(main.join(ROOTS_FILE)).unwrap();
            let (merged, _) = roots(&bytes);
            let merged: HashSet<&[u8]> = merged.into_iter().collect();
            assert_eq!(merged.len(), 8);
        }
        let mut left: Vec<String> = std::fs::read_dir(&main)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, [ROOTS_FILE, ROOTS_LOCK]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn merge_roots_appends_only_new_signatures_in_worker_order() {
        let base =
            std::env::temp_dir().join(format!("larp-precompile-roots-{}", std::process::id()));
        let (main, private) = (base.join("main"), base.join("private"));
        std::fs::create_dir_all(&main).unwrap();
        std::fs::create_dir_all(&private).unwrap();
        std::fs::write(main.join(ROOTS_FILE), list(&[b"a", b"b"])).unwrap();
        let mut theirs = list(&[b"a", b"b", b"c", b"a", b"d"]);
        theirs.extend_from_slice(&[9, 0, 0, 0, 1]);
        std::fs::write(private.join(ROOTS_FILE), theirs).unwrap();
        assert_eq!(merge_roots(&private, &main).unwrap(), 2);
        assert_eq!(
            std::fs::read(main.join(ROOTS_FILE)).unwrap(),
            list(&[b"a", b"b", b"c", b"d"])
        );
        assert_eq!(merge_roots(&private, &main).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn done_marker_identity_distinguishes_hdr_from_sdr() {
        let build = [0x11; 32];
        let replace = [0x22; 32];
        let sdr = identity_from(&build, &replace, false);
        let hdr = identity_from(&build, &replace, true);
        assert_ne!(sdr, hdr, "HDR precompile markers must carry the HDR salt");
        assert_eq!(sdr, identity_from(&build, &replace, false));
        assert_eq!(hdr, identity_from(&build, &replace, true));
    }

    #[test]
    fn single_shader_replacement_invalidates_only_replaced_recipes_not_unrelated_ones() {
        let build = [0x11; 32];
        let base_id = identity_from(&build, &global_replace_salt(false), false);
        let pos_changed_id = identity_from(&build, &global_replace_salt(true), false);
        assert_ne!(base_id, pos_changed_id);

        let unaffected_before = recipe_digest_with_replace([("vertex", [1u8; 32]), ("pixel", [2u8; 32])], None);
        let unaffected_after = recipe_digest_with_replace([("vertex", [1u8; 32]), ("pixel", [2u8; 32])], None);
        assert_eq!(unaffected_before, unaffected_after);

        let replaced_v1 = recipe_digest_with_replace(
            [("vertex", [1u8; 32]), ("pixel", [9u8; 32])],
            Some(&[0xAA; 32]),
        );
        let replaced_v2 = recipe_digest_with_replace(
            [("vertex", [1u8; 32]), ("pixel", [9u8; 32])],
            Some(&[0xBB; 32]),
        );
        let unreplaced_same_shader = recipe_digest_with_replace(
            [("vertex", [1u8; 32]), ("pixel", [9u8; 32])],
            None,
        );
        assert_ne!(replaced_v1, unreplaced_same_shader);
        assert_ne!(replaced_v1, replaced_v2);
    }

    #[test]
    fn nvidia_shadow_replace_mode_and_per_stage_skip_swap_produce_distinct_markers() {
        let replace_id = [0xAA; 32];
        let shadow_stage = |env: Option<&str>| {
            [StageReplaceSelection {
                uses_replacement: true,
                skipped_by_env: false,
                nvidia_shadow_mode: Some(nvidia_shadow_replace_mode(env)),
            }]
        };
        let key_for_compute = |salt: Option<[u8; 32]>| {
            recipe_digest_with_replace([("compute", [7u8; 32])], salt.as_ref())
        };
        let shadow_off = effective_replace_salt(&shadow_stage(Some("off")), &replace_id);
        let shadow_od = effective_replace_salt(&shadow_stage(Some("od")), &replace_id);
        let shadow_o3 = effective_replace_salt(&shadow_stage(Some("o3")), &replace_id);
        let shadow_auto = effective_replace_salt(&shadow_stage(None), &replace_id);

        let keys = [
            key_for_compute(shadow_off),
            key_for_compute(shadow_od),
            key_for_compute(shadow_o3),
            key_for_compute(shadow_auto),
        ];
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                assert_ne!(keys[i], keys[j], "mode {i} collided with mode {j}");
            }
        }
        assert_eq!(
            key_for_compute(effective_replace_salt(&shadow_stage(Some("0")), &replace_id)),
            key_for_compute(shadow_off)
        );
        assert_eq!(
            key_for_compute(effective_replace_salt(&shadow_stage(Some("1")), &replace_id)),
            key_for_compute(shadow_o3)
        );

        // Unrelated non-replaced recipes produce None regardless of replace_id.
        let clean_stage = StageReplaceSelection {
            uses_replacement: false,
            skipped_by_env: false,
            nvidia_shadow_mode: None,
        };
        assert_eq!(effective_replace_salt(&[clean_stage, clean_stage], &replace_id), None);

        // 2-replacement recipe: skipping stage A vs stage B vs neither vs both
        // must produce 4 distinct marker keys.
        let active = StageReplaceSelection {
            uses_replacement: true,
            skipped_by_env: false,
            nvidia_shadow_mode: None,
        };
        let skipped = StageReplaceSelection {
            uses_replacement: true,
            skipped_by_env: true,
            nvidia_shadow_mode: None,
        };
        let key_for_gfx = |stages: &[StageReplaceSelection]| {
            let salt = effective_replace_salt(stages, &replace_id);
            recipe_digest_with_replace([("vertex", [1u8; 32]), ("pixel", [2u8; 32])], salt.as_ref())
        };
        let two_stage_keys = [
            key_for_gfx(&[active, active]),
            key_for_gfx(&[skipped, active]),
            key_for_gfx(&[active, skipped]),
            key_for_gfx(&[skipped, skipped]),
        ];
        for i in 0..two_stage_keys.len() {
            for j in (i + 1)..two_stage_keys.len() {
                assert_ne!(
                    two_stage_keys[i], two_stage_keys[j],
                    "2-stage replacement skip case {i} collided with case {j}"
                );
            }
        }
    }

    #[test]
    fn parallel_compiled_in_matches_single_threaded_results() {
        use super::super::blobs::{made_marker, none_marker};
        let scope = base("compiled-parallel").join("blobs-x");
        let id = [0x33; 32];
        let quads: HashSet<String> = ["r-0003".to_owned(), "r-0010".to_owned()].into();
        let store = super::super::blobs::open_scope(&scope).unwrap();
        let inputs = recipe_digest([("compute", [4u8; 32])]);
        let keys: Vec<String> = (0..64).map(|i| format!("r-{i:04}")).collect();
        let records: Vec<(&str, [u8; 32])> = keys.iter().map(|k| (k.as_str(), inputs)).collect();

        store.put(*blake3::hash(b"ok-blob").as_bytes(), b"payload".to_vec()).unwrap();
        let put_marker = |quad: bool, key: &str, payload: Vec<u8>| {
            let mut h = blake3::Hasher::new();
            h.update(b"larp-precompile-record-v4\0");
            h.update(&id);
            h.update(&[u8::from(quad)]);
            h.update(&inputs);
            h.update(key.as_bytes());
            store.put(*h.finalize().as_bytes(), payload).unwrap();
        };
        for (i, key) in keys.iter().enumerate() {
            if i % 3 == 0 {
                put_marker(quads.contains(key), key, made_marker(["ok-blob"]));
            } else if i % 5 == 0 {
                put_marker(quads.contains(key), key, none_marker().to_vec());
            } else if i % 7 == 0 {
                put_marker(quads.contains(key), key, made_marker(["missing-blob"]));
            }
        }
        store.flush().unwrap();

        let single = compiled_in_with_threads(&store, &id, &quads, &records, 1);
        let multi = compiled_in_with_threads(&store, &id, &quads, &records, 4);
        assert_eq!(single, multi);
        assert!(single[0]);
        assert!(!single[1]);
        assert!(single[5]);
        assert!(!single[7]);

        drop(store);
        let _ = std::fs::remove_dir_all(scope.parent().unwrap());
    }
}
