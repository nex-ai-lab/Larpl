//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry's name is split into its first two hex digits and the rest.
//!   Native Windows uses a directory for the adapter, driver and PIX mode,
//!   or keeps blobs in process if that identity is unavailable.
//!   Each file has a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written once, by one writer thread below normal priority
//!   fed by a channel, to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The one lock shared with
//!   creation is the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed},
};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

#[cfg(test)]
#[path = "blobs/hardware_test.rs"]
mod hardware_test;
#[path = "blobs_pack.rs"]
mod blobs_pack;
pub(crate) use blobs_pack::{
    close_shard_sink, current_scope_dir, made_marker, none_marker, open_scope, open_shard_sink, recorded, scope_dir,
    sink_mark,
};
#[cfg(test)]
#[path = "blobs/tests.rs"]
mod tests;

/// The cache's folder for pipelines: driver blob directories under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The persistent properties of the device used to create native blobs.
#[derive(Clone, Copy)]
pub(crate) struct WindowsIdentity {
    pub(crate) adapter: [u8; 32],
    pub(crate) driver: u64,
    pub(crate) pix: bool,
}

static WINDOWS_IDENTITY: OnceLock<Option<WindowsIdentity>> = OnceLock::new();

/// Called once the native device and its capture mode have been selected.
pub(crate) fn set_windows_identity(identity: Option<WindowsIdentity>) {
    let _ = WINDOWS_IDENTITY.set(identity);
}

enum Scope<'a> {
    NativeWindows(Option<WindowsIdentity>),
    Wine { pix: bool, vkd3d: Option<&'a str> },
}

type Pending = Mutex<HashMap<String, Arc<[u8]>>>;

#[derive(Default)]
struct Retained {
    blobs: HashMap<String, Arc<[u8]>>,
    order: std::collections::VecDeque<String>,
    bytes: usize,
}

impl Retained {
    fn insert(&mut self, name: &str, bytes: &[u8], cap: usize) -> bool {
        // Supersede the old entry even when its replacement cannot be retained.
        if let Some(previous) = self.blobs.remove(name) {
            self.bytes -= previous.len();
            self.order.retain(|key| key != name);
        }
        if cap == 0 || bytes.len() > cap {
            return false;
        }
        while self.bytes > cap - bytes.len() {
            let oldest = self.order.pop_front().expect("retained byte accounting");
            self.bytes -= self.blobs.remove(&oldest).expect("retained insertion order").len();
        }
        self.bytes += bytes.len();
        self.order.push_back(name.to_owned());
        self.blobs.insert(name.to_owned(), Arc::from(bytes));
        true
    }
}

fn retention_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("LARP_PIPELINE_BLOBS_MEMORY_MB").ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(1024)
            .saturating_mul(1 << 20)
    })
}

struct Store {
    entries: Option<PathBuf>,
    /// Optional 2-file append-only packfile (`blobs.data` + `blobs.index`) when `LARP_PACKFILE_CACHE` is on.
    pack: Option<Arc<blobs_pack::BlobsPack>>,
    /// Shared lease on `blobs.lock` held by legacy per-file openers so stale
    /// scope pruning cannot race an active legacy reader/writer.
    _legacy_lock: Option<std::fs::File>,
    /// Entries awaiting the disk writer.
    pending: Arc<Pending>,
    /// Process-only cache when the native device identity is unavailable.
    retained: Mutex<Retained>,
    memory_cap: usize,
    /// Sharded in-memory index of files present in `entries`, scanned once in
    /// parallel on first lookup so warmup avoids per-entry `stat` syscalls.
    index: Arc<OnceLock<DiskIndex>>,
}

impl Store {
    fn persists(&self) -> bool {
        self.pack.as_ref().is_none_or(|pack| pack_persists(pack.read_only(), pack.failed()))
    }

    fn open(root: &Path, scope: Scope<'_>) -> Self {
        Self::open_with_packfile(root, scope, blobs_pack::enabled())
    }

    fn open_with_packfile(root: &Path, scope: Scope<'_>, use_packfile: bool) -> Self {
        let mut store = Self::new_with_packfile(root, scope, use_packfile);
        if store.pack.is_none()
            && let Some(dir) = store.entries.as_deref()
        {
            match acquire_legacy_scope_lock(dir) {
                Some(lock) => store._legacy_lock = Some(lock),
                None => {
                    tracing::warn!(
                        dir = %dir.display(),
                        "pipeline blobs: legacy scope lease unavailable, disabling legacy disk writes and keeping blobs in memory"
                    );
                    store.entries = None;
                }
            }
        }
        store
    }

    #[cfg(test)]
    fn new(root: &Path, scope: Scope<'_>) -> Self {
        Self::new_with_packfile(root, scope, false)
    }

    fn new_with_packfile(root: &Path, scope: Scope<'_>, use_packfile: bool) -> Self {
        let entries = match scope {
            Scope::NativeWindows(Some(identity)) => {
                let adapter = blake3::Hash::from_bytes(identity.adapter);
                let mode = if identity.pix { "pix" } else { "plain" };
                Some(root.join(format!("blobs-windows-v1-{adapter}-{:016x}-{mode}", identity.driver)))
            }
            Scope::NativeWindows(None) => None,
            Scope::Wine { pix: true, .. } => Some(root.join("blobs-pix")),
            Scope::Wine { pix: false, vkd3d: Some(host) } => Some(root.join(format!("blobs-{host}"))),
            Scope::Wine { pix: false, vkd3d: None } => Some(root.join("blobs")),
        };
        let pack = if use_packfile {
            entries.as_deref().and_then(|dir| blobs_pack::BlobsPack::open(dir, queue_bytes_cap()))
        } else {
            None
        };
        Self {
            entries,
            pack,
            _legacy_lock: None,
            pending: Arc::default(),
            retained: Mutex::default(),
            memory_cap: retention_cap(),
            index: Arc::default(),
        }
    }

    fn disk_index(&self, dir: &Path) -> &DiskIndex {
        self.index.get_or_init(|| DiskIndex::scan(dir))
    }

    fn invalidate_indexed(&self, name: &str) {
        if let Some(pack) = &self.pack {
            pack.invalidate(name);
        }
        if let (Some(index), Some(key)) = (self.index.get(), parse_hex(name)) {
            index.remove(&key);
        }
    }

    fn on_disk(&self, name: &str) -> bool {
        if self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains_key(name) {
            return true;
        }
        if blobs_pack::sink_contains(name) {
            return true;
        }
        if self.pack.as_ref().is_some_and(|pack| pack.contains(name)) {
            return true;
        }
        let Some(dir) = &self.entries else {
            return self.retained.lock().unwrap_or_else(|e| e.into_inner()).blobs.contains_key(name);
        };
        if let Some(key) = parse_hex(name) {
            return self.disk_index(dir).contains(&key);
        }
        std::fs::metadata(path_of(dir, name)).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
    }
}

fn store() -> Option<&'static Store> {
    static STORE: OnceLock<Store> = OnceLock::new();
    let dir = DIR.get()?;
    if !blobs_on() {
        return None;
    }
    let native = if crate::host::on_wine() { None } else { Some(WINDOWS_IDENTITY.get()?) };
    Some(STORE.get_or_init(|| {
        let native_identity = native.and_then(|identity| *identity);
        let scope = match native {
            Some(identity) => Scope::NativeWindows(*identity),
            None => {
                let pix = crate::pix::capturing();
                let vkd3d = if pix { None } else { vkd3d_host() };
                Scope::Wine { pix, vkd3d }
            }
        };
        let store = Store::open(dir, scope);
        if let Some(entries) = &store.entries {
            tracing::debug!(folder = %entries.display(), "pipeline blobs: scoped entries");
            if let Some(identity) = native_identity && prune_old_driver_caches_enabled() {
                spawn_stale_native_scope_prune(dir.clone(), entries.clone(), identity);
            }
        } else {
            tracing::warn!("pipeline blobs: the native adapter or driver identity is unavailable, blobs are kept in this process");
        }
        store
    }))
}

/// Whether compiled pipelines are kept on disk and loaded from there
/// (`LARP_PIPELINE_BLOBS=0` turns that off). Off, every pipeline is made
/// without a blob and none is kept, while the lists of the title's
/// creations are still read and written. Under Wine with Mesa RADV on
/// RDNA2, pipelines made from their blobs drew corrupted geometry and hung
/// the GPU where the same pipelines made anew did not (#732).
fn blobs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = blobs_switch(std::env::var("LARP_PIPELINE_BLOBS").ok().as_deref());
        if !on {
            tracing::info!("pipeline blobs: off (LARP_PIPELINE_BLOBS=0), every pipeline is made anew");
        }
        on
    })
}

/// `LARP_PIPELINE_BLOBS`: `0` or `off` turns the blobs off; unset or any
/// other value keeps them.
fn blobs_switch(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_wine() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            // SAFETY: the blob's own bytes, alive until it is released.
            let bytes =
                unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            (bytes.len() >= 48).then(|| [&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

static CREATED_SAVE_GATE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

struct CreatedSaveGuard;

impl Drop for CreatedSaveGuard {
    fn drop(&mut self) {
        let mut busy = CREATED_SAVE_GATE.0.lock().unwrap_or_else(|e| e.into_inner());
        *busy = false;
        CREATED_SAVE_GATE.1.notify_one();
    }
}

fn acquire_created_save(timeout: Option<Duration>) -> Option<CreatedSaveGuard> {
    let mut busy = CREATED_SAVE_GATE.0.lock().unwrap_or_else(|e| e.into_inner());
    match timeout {
        None => {
            while *busy {
                busy = CREATED_SAVE_GATE.1.wait(busy).unwrap_or_else(|e| e.into_inner());
            }
            *busy = true;
            Some(CreatedSaveGuard)
        }
        Some(limit) => {
            let deadline = Instant::now() + limit;
            while *busy {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return None;
                };
                let (next, res) = CREATED_SAVE_GATE
                    .1
                    .wait_timeout(busy, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                busy = next;
                if res.timed_out() && *busy {
                    return None;
                }
            }
            *busy = true;
            Some(CreatedSaveGuard)
        }
    }
}

fn save_created_inner() {
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    let _guard = acquire_created_save(None);
    save_created_inner();
}

/// Bounded variant used during exit so a stalled background `Job::Created`
/// writer holding `CREATED_SAVE_GATE` never blocks shutdown or `xgamesave`.
/// Returns `true` when the lock was acquired and save completed, `false` on timeout.
pub(crate) fn save_created_timeout(timeout: Duration) -> bool {
    let Some(_guard) = acquire_created_save(Some(timeout)) else {
        tracing::warn!(
            timeout_ms = timeout.as_millis() as u64,
            "pipeline creations: exit save timed out waiting for in-flight catalog writer"
        );
        return false;
    };
    save_created_inner();
    true
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
const APP_CACHE: &str = "pipeline_library_app_cache";

/// Called before the host device is made: under Wine (vkd3d-proton), with
/// pipelines kept on disk, asks vkd3d-proton to keep no cache of its own,
/// so that a pipeline's cached blob holds what it is made from.
///
/// vkd3d-proton keeps a shader cache of its own (`vkd3d-proton.cache` in
/// the working folder) and then gives the application a library of names
/// only: it enforces `global_pipeline_cache` (`device_workarounds.c`,
/// "shader_cache is used, global_pipeline_cache is enforced"), with which
/// `CreatePipelineLibrary` stores neither the SPIR-V nor the driver's
/// compiled pipeline (`d3d12_device_CreatePipelineLibrary`). Its own cache
/// on an NVIDIA card holds shader module identifiers only (2,407 entries of
/// 200 bytes in one), which answer only while the driver's cache
/// still has the pipeline; else the DXIL is converted and compiled again.
/// Measured offline under Proton on the RTX 5090 with the driver's cache
/// off, 11 compute pipelines, made by one process and loaded by the next:
/// as before, a library of 1,816 bytes and every load as slow as a compile
/// (1.7-2.6 s for the 300 KB programs); with this option, 4.2 MB and each
/// load 1-23 ms. A pipeline made without a library then has a
/// `VkPipelineCache` of its own, and its cached blob holds that cache's
/// data and the pipeline's SPIR-V (`vkd3d_serialize_pipeline_state`).
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
/// The option of vkd3d-proton's `VKD3D_CONFIG` that disables its default
/// per-handle `DescriptorHeapSize` UBO clamp (`device_workarounds` /
/// `vkd3d_bindless_state_init`): `larp-shader` already clamps every heap index
/// against [`larp_shader::emit::set_view_heap_limit`] (or `2047` for samplers)
/// at translation time, so the extra vkd3d clamp is redundant on every handle.
const NO_DEFAULT_HEAP_ROBUSTNESS: &str = "no_default_heap_robustness";

/// Explicit opt-in option in `VKD3D_CONFIG` that re-enables vkd3d-proton's
/// descriptor-heap robustness if a caller asked for it explicitly.
const DESCRIPTOR_HEAP_ROBUSTNESS: &str = "descriptor_heap_robustness";

fn parse_no_heap_robustness(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false" | "no"))
}

fn merged_vkd3d_config(current: &str, want_app_cache: bool, want_no_heap_robustness: bool) -> Option<String> {
    let has = |opt: &str| current.split([',', ';']).any(|o| o.trim() == opt);
    let mut parts: Vec<&str> = if current.trim().is_empty() {
        Vec::new()
    } else {
        vec![current.trim()]
    };
    let mut added = false;
    if want_app_cache && !has(APP_CACHE) {
        parts.push(APP_CACHE);
        added = true;
    }
    if want_no_heap_robustness
        && !has(NO_DEFAULT_HEAP_ROBUSTNESS)
        && !has(DESCRIPTOR_HEAP_ROBUSTNESS)
    {
        parts.push(NO_DEFAULT_HEAP_ROBUSTNESS);
        added = true;
    }
    added.then(|| parts.join(","))
}

/// Called before the host device is made: under Wine (vkd3d-proton), configures
/// `VKD3D_CONFIG` for application pipeline-library caching (when pipelines are
/// kept on disk) and `no_default_heap_robustness` (unless opted out via
/// `LARP_VKD3D_NO_HEAP_ROBUSTNESS=0` or explicit `descriptor_heap_robustness`).
///
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
pub(crate) fn prepare_host() {
    if !crate::host::on_wine() {
        return;
    }
    let want_app_cache = DIR.get().is_some();
    let want_no_heap_robustness =
        parse_no_heap_robustness(std::env::var("LARP_VKD3D_NO_HEAP_ROBUSTNESS").ok().as_deref());
    let current = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    let Some(config) = merged_vkd3d_config(&current, want_app_cache, want_no_heap_robustness) else {
        return;
    };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: configured host runtime options in VKD3D_CONFIG"
    );
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds, salted when the HDR layer is bound.
#[cfg(test)]
pub(crate) fn name_with_hdr(kind: &str, root: &[u8], code: &[&[u8]], state: &str, hdr_layer: bool) -> String {
    name_with_hdr_mode(kind, root, code, state, hdr_layer, None)
}

/// Deterministic, strictly isolated pipeline blob name for Phase 2 Native PC SM 6.6 Bindless
/// pipelines. Folds `PC_ABI_VERSION`, `PC_ABI_DIGEST`, `UNIVERSAL_PC_ROOT_BLOB_SHA256`,
/// `PcPassLayout::link_hash`, normalized sampler policy hash, and device feature policy so PC
/// PSO blobs can never alias legacy `v0.8.2` blobs or mismatched feature/aniso profiles.
#[allow(dead_code)]
pub(crate) fn name_pc(
    kind: &str,
    meta: &super::pc_root::PcPassPipelineMeta,
    code: &[&[u8]],
    state: &str,
    device_feature_policy: u64,
    mode: Option<u64>,
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"larp-pc-pso-blob-v4\0");
    h.update(&meta.abi_version.to_le_bytes());
    h.update(&meta.abi_digest);
    h.update(&meta.root_blob_sha256);
    h.update(&meta.link_hash);
    h.update(&meta.sampler_policy_hash);
    h.update(&device_feature_policy.to_le_bytes());
    h.update(&[
        meta.family as u8,
        larp_shader_abi::pc::pc_hybrid_b4b5() as u8,
        u8::from(larp_shader_abi::pc::pc_elide_proven_clamps()),
        larp_shader_abi::pc::pc_raw_check() as u8,
        u8::from(larp_shader_abi::pc::pc_static_views_enabled()),
        u8::from(larp_shader_abi::pc::pc_exact_raw_dword_bounds()),
        u8::from(meta.uses_hdr_layer_cbv),
        u8::from(meta.uses_rect_draw_cbv),
        u8::from(meta.uses_nvapi_op98),
    ]);
    h.update(&meta.variant.to_le_bytes());
    h.update(&(kind.len() as u64).to_le_bytes());
    h.update(kind.as_bytes());
    h.update(&(code.len() as u64).to_le_bytes());
    for part in code {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.update(&(state.len() as u64).to_le_bytes());
    h.update(state.as_bytes());
    if let Some(m) = mode {
        h.update(&[1]);
        h.update(&m.to_le_bytes());
    } else {
        h.update(&[0]);
    }
    h.finalize().to_hex().to_string()
}

pub(crate) fn name_with_hdr_mode(
    kind: &str, root: &[u8], code: &[&[u8]], state: &str, hdr_layer: bool, mode: Option<u64>,
) -> String {
    let mode = mode.map(u64::to_le_bytes);
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root]
        .into_iter()
        .chain(code.iter().copied())
        .chain([state.as_bytes()])
        .chain(hdr_layer.then_some(b"hdr".as_slice()))
        .chain(mode.as_ref().map(|tag| tag.as_slice()))
    {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The entry's file for the pipeline named `name` ([`name_with_hdr`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

fn validated_payload(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() <= HEADER || &bytes[..8] != TAG {
        return None;
    }
    let payload = &bytes[HEADER..];
    let expected = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    (expected == payload.len() as u64
        && bytes[16..HEADER] == blake3::hash(payload).as_bytes()[..16])
        .then_some(payload)
}

fn hex_pair(pair: &[u8; 2]) -> Option<u8> {
    let digit = |b: u8| char::from(b).to_digit(16).map(|n| n as u8);
    Some((digit(pair[0])? << 4) | digit(pair[1])?)
}

fn parse_hex<const N: usize>(hex: &str) -> Option<[u8; N]> {
    let (pairs, remainder) = hex.as_bytes().as_chunks::<2>();
    if pairs.len() != N || !remainder.is_empty() {
        return None;
    }
    let mut bytes = [0; N];
    for (byte, pair) in bytes.iter_mut().zip(pairs) {
        *byte = hex_pair(pair)?;
    }
    Some(bytes)
}

/// The 256 pipeline key prefixes. The scan records candidate files from
/// directory metadata; a normal load verifies the header and payload hash.
struct DiskIndex([RwLock<HashSet<[u8; 16]>>; 256]);

impl DiskIndex {
    fn scan(dir: &Path) -> Self {
        let index = Self(std::array::from_fn(|_| RwLock::new(HashSet::new())));
        let Ok(entries) = std::fs::read_dir(dir) else {
            return index;
        };
        let buckets: Vec<_> = entries
            .flatten()
            .filter_map(|entry| {
                if !entry.file_type().ok()?.is_dir() {
                    return None;
                }
                let [prefix] = parse_hex(entry.file_name().to_str()?)?;
                Some((prefix, entry.path()))
            })
            .collect();

        let next = AtomicUsize::new(0);
        let scan_buckets = || {
            while let Some((prefix, path)) = buckets.get(next.fetch_add(1, Relaxed)) {
                let Ok(entries) = std::fs::read_dir(path) else {
                    continue;
                };
                let keys: Vec<_> = entries
                    .flatten()
                    .filter_map(|entry| {
                        let name = entry.file_name();
                        let suffix: [u8; 15] = parse_hex(name.to_str()?)?;
                        if !entry
                            .metadata()
                            .is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
                        {
                            return None;
                        }
                        let mut key = [0; 16];
                        key[0] = *prefix;
                        key[1..].copy_from_slice(&suffix);
                        Some(key)
                    })
                    .collect();
                index.0[usize::from(*prefix)]
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(keys);
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..buckets.len().min(8) {
                let _ = std::thread::Builder::new().spawn_scoped(scope, &scan_buckets);
            }
            scan_buckets();
        });
        index
    }

    fn contains(&self, key: &[u8; 16]) -> bool {
        self.0[usize::from(key[0])]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(key)
    }

    fn insert(&self, key: [u8; 16]) {
        self.0[usize::from(key[0])]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key);
    }

    fn remove(&self, key: &[u8; 16]) {
        self.0[usize::from(key[0])]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
    }
}

#[derive(Clone, Copy)]
struct CacheOnly {
    budget: IdleBudget,
    idle: fn() -> bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IdleBudget {
    pub(super) bytes: usize,
    pub(super) stalled: bool,
}

impl IdleBudget {
    pub(super) fn new(bytes: usize) -> Self {
        Self { bytes, stalled: false }
    }

    pub(super) fn spent(&self) -> bool {
        self.stalled || self.bytes == 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Warmed {
    pub(crate) passed: bool,
    pub(crate) kept: u32,
    pub(crate) refused: u32,
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, Warmed)> = const {
        std::cell::Cell::new((false, Warmed { passed: false, kept: 0, refused: 0 }))
    };
    static CACHE_ONLY: std::cell::Cell<Option<CacheOnly>> = const { std::cell::Cell::new(None) };
    /// This thread is making a pipeline a title thread waited for
    /// ([`in_play`]).
    static IN_PLAY_NOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static BLOB_LOG: RefCell<Option<Vec<(String, bool)>>> = const { RefCell::new(None) };
}

pub(crate) fn logging_blobs<T>(make: impl FnOnce() -> T) -> (T, Vec<(String, bool)>) {
    BLOB_LOG.with(|log| log.replace(Some(Vec::new())));
    let made = make();
    (made, BLOB_LOG.with(|log| log.take()).unwrap_or_default())
}

fn log_blob(name: &str, kept: bool) {
    BLOB_LOG.with_borrow_mut(|log| {
        if let Some(log) = log {
            log.push((name.to_owned(), kept));
        }
    });
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`Store::on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, Warmed) {
    WARMING.set((warming, Warmed::default()));
    let made = make();
    let (_, warmed) = WARMING.replace((false, Warmed::default()));
    (made, warmed)
}

/// Try a disk entry without falling back to uncached driver compilation.
pub(super) fn cached_only<T>(budget: &mut IdleBudget, idle: fn() -> bool, make: impl FnOnce() -> T) -> T {
    CACHE_ONLY.set(Some(CacheOnly { budget: *budget, idle }));
    let (made, _) = unless_on_disk(false, make);
    *budget = CACHE_ONLY.replace(None).unwrap().budget;
    made
}

pub(super) fn is_cached_only() -> bool {
    CACHE_ONLY.get().is_some()
}

fn defer_cached<T>() -> windows::core::Result<T> {
    WARMING.set((false, Warmed { passed: true, ..Warmed::default() }));
    Err(windows::Win32::Foundation::E_ABORT.into())
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1.passed
}

fn note_kept(kept: bool) {
    let (warming, mut warmed) = WARMING.get();
    if kept {
        warmed.kept += 1;
    } else {
        warmed.refused += 1;
    }
    WARMING.set((warming, warmed));
}

pub(crate) fn can_keep_blobs() -> bool {
    store().is_some_and(Store::persists)
}

fn pack_persists(read_only: bool, failed: bool) -> bool {
    !read_only && !failed
}

/// Keep disk reads in their original allocation through pipeline creation.
/// The writer's pending blobs are already shared with the read path.
enum CachedBlob {
    Disk(Vec<u8>),
    Pack(Vec<u8>),
    Pending(Arc<[u8]>),
}

impl CachedBlob {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Disk(entry) => &entry[HEADER..],
            Self::Pack(blob) => blob,
            Self::Pending(blob) => blob,
        }
    }
}

/// Runs `f` counting the pipelines it creates as in play: made by a title
/// thread that waited for them ([`super::make::wait_for`]).
pub(crate) fn in_play<R>(f: impl FnOnce() -> R) -> R {
    /// Puts the thread's earlier state back, also if `f` unwinds.
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_PLAY_NOW.with(|now| now.set(self.0));
        }
    }
    let _restore = Restore(IN_PLAY_NOW.with(|now| now.replace(true)));
    f()
}

/// Counts a creation towards the in-play split when this thread is in
/// [`in_play`]: with its blob or compiled without one, and the time in the
/// driver's creation call.
fn note_in_play(from_blob: bool, driver: Duration) {
    if !IN_PLAY_NOW.with(std::cell::Cell::get) {
        return;
    }
    let counts = if from_blob {
        &COUNTS.in_play_from_blob
    } else {
        &COUNTS.in_play_compiled
    };
    counts.add(driver);
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(CachedBlob),
    /// No entry.
    Absent,
    /// Transient packfile read I/O failure; keep the indexed entry intact.
    ReadError,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
}

/// The entry named `name`: still in the writer's queue, or on disk.
fn read(store: &Store, name: &str) -> Found {
    if let Some(outcome) = blobs_pack::sink_read(name) {
        let began = Instant::now();
        match outcome {
            larp_pipeline::ReadOutcome::Hit(bytes) => {
                COUNTS.read.add(began.elapsed());
                return Found::Blob(CachedBlob::Pack(bytes));
            }
            larp_pipeline::ReadOutcome::Corrupt => {
                COUNTS.read.add(began.elapsed());
                return Found::Damaged;
            }
            larp_pipeline::ReadOutcome::IoError => {
                COUNTS.read.add(began.elapsed());
                return Found::ReadError;
            }
            larp_pipeline::ReadOutcome::Miss => {}
        }
    }
    if store.entries.is_none() {
        let retained = store.retained.lock().unwrap_or_else(|e| e.into_inner());
        return retained.blobs.get(name).map_or(Found::Absent, |blob| Found::Blob(CachedBlob::Pending(blob.clone())));
    }
    if let Some(blob) = store.pending.lock().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Found::Blob(CachedBlob::Pending(blob.clone()));
    }
    let Some(dir) = &store.entries else { return Found::Absent };
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    if let Some(pack) = &store.pack {
        match pack.read(name) {
            larp_pipeline::ReadOutcome::Hit(bytes) => {
                COUNTS.read.add(began.elapsed());
                return Found::Blob(CachedBlob::Pack(bytes));
            }
            larp_pipeline::ReadOutcome::Corrupt => {
                COUNTS.read.add(began.elapsed());
                return Found::Damaged;
            }
            larp_pipeline::ReadOutcome::IoError => {
                COUNTS.read.add(began.elapsed());
                return Found::ReadError;
            }
            larp_pipeline::ReadOutcome::Miss => {}
        }
    }
    let found = validate_disk_read(std::fs::read(path_of(dir, name)));
    COUNTS.read.add(began.elapsed());
    found
}

fn validate_disk_read(bytes: std::io::Result<Vec<u8>>) -> Found {
    match bytes {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(_) => Found::ReadError,
        Ok(bytes) if validated_payload(&bytes).is_some() => Found::Blob(CachedBlob::Disk(bytes)),
        Ok(_) => Found::Damaged,
    }
}

/// Only look at persisted entries, leaving repairs and cold creation to demand.
fn read_for_hydration(store: &Store, name: &str, max_payload: usize) -> Option<CachedBlob> {
    use std::io::Read;

    let dir = store.entries.as_ref()?;
    if let Some(pack) = &store.pack {
        match pack.read_persisted(name, max_payload)? {
            larp_pipeline::ReadOutcome::Hit(bytes) => return Some(CachedBlob::Pack(bytes)),
            larp_pipeline::ReadOutcome::Corrupt | larp_pipeline::ReadOutcome::IoError => return None,
            larp_pipeline::ReadOutcome::Miss => {}
        }
    }
    let max_len = max_payload + HEADER;
    let file = std::fs::File::open(path_of(dir, name)).ok()?;
    let mut bytes = Vec::new();
    file.take((max_len + 1) as u64).read_to_end(&mut bytes).ok()?;
    if bytes.len() > max_len || validated_payload(&bytes).is_none() {
        return None;
    }
    Some(CachedBlob::Disk(bytes))
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

const SLOW_FROM_BLOB: Duration = Duration::from_millis(100);

fn slow_from_blob(driver: Duration) -> bool {
    driver >= SLOW_FROM_BLOB
}

fn warn_slow_from_blob(call: &str, driver: Duration, probe: DriverProbe, blob_bytes: usize, kind: usize, name: &str) {
    let (page_faults_delta, user_cpu_ms) = DriverProbe::now().since(probe);
    tracing::warn!(
        call,
        driver_ms = driver.as_secs_f64() * 1e3,
        page_faults_delta,
        user_cpu_ms,
        blob_bytes,
        kind = KINDS[kind],
        key = name,
        shaders = %label_now(),
        "pipeline blobs: one creation from its blob took over 100 ms in the driver"
    );
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DriverProbe {
    page_faults: u64,
    user_cpu_100ns: u64,
}

impl DriverProbe {
    fn now() -> Self {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, GetThreadTimes};
        let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
        Self {
            page_faults: u64::from(counters.PageFaultCount),
            user_cpu_100ns: (u64::from(user.dwHighDateTime) << 32) | u64::from(user.dwLowDateTime),
        }
    }

    fn since(self, before: Self) -> (u64, f64) {
        let faults = self.page_faults.saturating_sub(before.page_faults);
        let user_ms = self.user_cpu_100ns.saturating_sub(before.user_cpu_100ns) as f64 / 1e4;
        (faults, user_ms)
    }
}

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    queue_dropped: AtomicU64,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// Creation by a title thread that waited for it ([`in_play`]): with its
    /// blob, and compiled without one.
    in_play_from_blob: Timed,
    in_play_compiled: Timed,
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    queue_dropped: AtomicU64::new(0),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    in_play_from_blob: Timed::new(),
    in_play_compiled: Timed::new(),
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// In-play creations of one kind (with a blob or compiled without one), with
/// the time in the driver's creation call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InPlay {
    pub(crate) n: u64,
    pub(crate) total_ms: f64,
    pub(crate) longest_ms: f64,
}

/// In-play creations from their blob and compiled without one ([`in_play`]).
pub(crate) fn in_play_counts() -> (InPlay, InPlay) {
    let one = |timed: &Timed| InPlay {
        n: timed.n(),
        total_ms: timed.0[1].load(Relaxed) as f64 / 1e3,
        longest_ms: timed.0[2].load(Relaxed) as f64 / 1e3,
    };
    (one(&COUNTS.in_play_from_blob), one(&COUNTS.in_play_compiled))
}

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
#[derive(Default)]
struct SehFault {
    code: u32,
    access_kind: u32,
    address: u64,
    access_address: u64,
}

unsafe extern "C" {
    fn larp_seh_call(
        f: unsafe extern "C-unwind" fn(*mut std::ffi::c_void),
        ctx: *mut std::ffi::c_void,
        fault: *mut SehFault,
    ) -> i32;
}

/// Driver compiler faults caught by [`invoke_create`].
pub(crate) static FAULTS: AtomicU64 = AtomicU64::new(0);

/// Whether `Create*PipelineState` calls are guarded (`LARP_COMPILER_GUARD`:
/// `1`/`on`, `0`/`off`; on by default on AMD and Intel GPUs where driver
/// compiler AVs can otherwise kill the process).
fn compiler_guard_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("LARP_COMPILER_GUARD").ok().as_deref().map(str::trim) {
            Some(v) if ["1", "on", "true", "yes"].iter().any(|w| v.eq_ignore_ascii_case(w)) => true,
            Some(v) if ["0", "off", "false", "no"].iter().any(|w| v.eq_ignore_ascii_case(w)) => false,
            _ => crate::host::host().is_some_and(|h| h.is_amd() || h.is_intel()),
        };
        tracing::info!(
            on,
            "pipelines: driver compiler faults caught around host pipeline creation (LARP_COMPILER_GUARD)"
        );
        on
    })
}

/// `module+offset` of a code address, or the address alone.
fn locate_fault_address(address: usize) -> String {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module holding `address`, its refcount unchanged.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return format!("{address:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: a loaded module and the buffer's length.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    format!("{name}+{:#x}", address.saturating_sub(module as usize))
}

fn invoke_create<F>(
    name: &str,
    kind: &str,
    mode: &str,
    create: F,
) -> windows::core::Result<ID3D12PipelineState>
where
    F: FnOnce() -> windows::core::Result<ID3D12PipelineState>,
{
    if !compiler_guard_enabled() {
        return create();
    }
    struct Ctx<F> {
        func: Option<F>,
        result: Option<windows::core::Result<ID3D12PipelineState>>,
    }
    unsafe extern "C-unwind" fn trampoline<F>(raw: *mut std::ffi::c_void)
    where
        F: FnOnce() -> windows::core::Result<ID3D12PipelineState>,
    {
        // SAFETY: `raw` points to `Ctx<F>` on `invoke_create`'s stack.
        let ctx = unsafe { &mut *raw.cast::<Ctx<F>>() };
        if let Some(func) = ctx.func.take() {
            ctx.result = Some(func());
        }
    }
    let mut ctx = Ctx { func: Some(create), result: None };
    let mut fault = SehFault::default();
    // SAFETY: `trampoline::<F>` runs synchronously inside `larp_seh_call`'s `__try`.
    let ok = unsafe { larp_seh_call(trampoline::<F>, (&raw mut ctx).cast(), &raw mut fault) };
    if ok != 0 {
        return ctx
            .result
            .unwrap_or_else(|| Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL)));
    }
    // The closure never returned; forget its partially-unwound state.
    std::mem::forget(ctx);
    let at = locate_fault_address(fault.address as usize);
    let access = if fault.code == 0xC000_0005 {
        let op = match fault.access_kind {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        format!(" ({op} {:#x})", fault.access_address)
    } else {
        String::new()
    };
    FAULTS.fetch_add(1, Relaxed);
    tracing::error!(
        thread = crate::host::thread_id(),
        mode,
        kind,
        blob = name,
        shaders = %label_now(),
        exception = %format_args!("{:#010x}", fault.code),
        at = %format!("{at}{access}"),
        "host pipeline: driver shader compiler faulted, caught (LARP_COMPILER_GUARD); leaving pipeline out"
    );
    Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL))
}

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by `create(None)`,
/// its blob then queued for the writer. Returned at once in every case.
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    #[cfg(test)]
    TEST_KEYS.with(|slot| {
        if let Some(keys) = slot.borrow_mut().as_mut() {
            keys.push(name.to_owned());
        }
    });
    pipeline_with_blob(
        store(),
        name,
        kind,
        |blob| {
            let mode = if blob.is_some() { "load" } else { "make" };
            invoke_create(name, kind, mode, || create(blob))
        },
        driver_blob,
    )
}

#[cfg(test)]
thread_local! {
    static TEST_KEYS: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(super) fn test_pipeline_keys(create: impl FnOnce()) -> Vec<String> {
    TEST_KEYS.with(|slot| slot.replace(Some(Vec::new())));
    create();
    TEST_KEYS.with(|slot| slot.take().unwrap())
}

#[cfg(test)]
fn pipeline_in<T>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
) -> windows::core::Result<T> {
    pipeline_with_blob(store, name, kind, create, cached_blob)
}

fn pipeline_with_blob<T, B: AsRef<[u8]>>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<B>,
) -> windows::core::Result<T> {
    if WARMING.get().0 && kind != "compute" && store.is_some_and(|store| store.on_disk(name)) {
        WARMING.set((true, Warmed { passed: true, ..WARMING.get().1 }));
        PASSED_OVER.fetch_add(1, Relaxed);
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    // Idle work accepts actual disk entries only. Bound the read before
    // allocating, and leave index maintenance and cold fallbacks to demand.
    if let Some(mut pass) = CACHE_ONLY.get() {
        // Cap a single allocation as well as total bytes offered to the driver.
        let left = pass.budget.bytes.min(16 << 20);
        if pass.budget.spent() || !(pass.idle)() {
            return defer_cached();
        }
        let Some(blob) = store.and_then(|store| read_for_hydration(store, name, left)) else {
            return defer_cached();
        };
        let payload = blob.bytes();
        if !(pass.idle)() {
            return defer_cached();
        }
        pass.budget.bytes -= payload.len();
        CACHE_ONLY.set(Some(pass));
        let probe = DriverProbe::now();
        let started = Instant::now();
        let made = {
            let _call = call("hydrate", name);
            create(Some(payload))
        };
        let driver = started.elapsed();
        if slow_from_blob(driver) {
            pass.budget.stalled = true;
            CACHE_ONLY.set(Some(pass));
            warn_slow_from_blob("hydrate", driver, probe, payload.len(), kind, name);
        }
        if made.is_ok() {
            COUNTS.with_blob[kind].add(driver);
            COUNTS.blob_bytes[kind].fetch_add(payload.len() as u64, Relaxed);
            LOADED.fetch_add(1, Relaxed);
            return made;
        }
        return defer_cached();
    }
    let (found, replace) = match store.map_or(Found::Absent, |store| read(store, name)) {
        Found::Blob(blob) => {
            let probe = DriverProbe::now();
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Some(blob.bytes()))
            };
            match made {
                Ok(pso) => {
                    let driver = created.elapsed();
                    if slow_from_blob(driver) {
                        warn_slow_from_blob("load", driver, probe, blob.bytes().len(), kind, name);
                    }
                    COUNTS.with_blob[kind].add(driver);
                    note_in_play(true, driver);
                    COUNTS.blob_bytes[kind].fetch_add(blob.bytes().len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    log_blob(name, true);
                    note_kept(true);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    if let Some(store) = store {
                        store.invalidate_indexed(name);
                    }
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            if let Some(store) = store {
                store.invalidate_indexed(name);
            }
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::ReadError => {
            // Keep the packfile entry untouched on transient disk I/O errors
            // instead of tombstoning it via `invalidate_indexed`.
            COUNTS.absent.fetch_add(1, Relaxed);
            ("packfile read error (kept entry)".to_owned(), false)
        }
        Found::Damaged => {
            if let Some(store) = store {
                store.invalidate_indexed(name);
            }
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        create(None)?
    };
    let driver = created.elapsed();
    COUNTS.without[kind].add(driver);
    note_in_play(false, driver);
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let Some(store) = store else {
        log_blob(name, false);
        note_kept(false);
        return Ok(pso);
    };
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    let blob = cached_blob(&pso);
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.as_ref().is_empty() => {
            let kept = keep(store, name, blob.as_ref(), replace);
            log_blob(name, kept);
            note_kept(kept);
        }
        Ok(_) => {
            log_blob(name, false);
            note_kept(false);
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            log_blob(name, false);
            note_kept(false);
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

struct DriverBlob(ID3DBlob);

impl AsRef<[u8]> for DriverBlob {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: this blob owns the bytes for the lifetime of the borrow.
        let size = unsafe { self.0.GetBufferSize() };
        if size == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.0.GetBufferPointer().cast::<u8>(), size) }
    }
}

fn driver_blob(pso: &ID3D12PipelineState) -> windows::core::Result<DriverBlob> {
    // SAFETY: the pipeline remains live through GetCachedBlob.
    unsafe { pso.GetCachedBlob().map(DriverBlob) }
}

#[cfg(test)]
fn cached_blob(pso: &ID3D12PipelineState) -> windows::core::Result<Arc<[u8]>> {
    driver_blob(pso).map(|blob| Arc::from(blob.as_ref()))
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry {
        dir: PathBuf,
        pending: Arc<Pending>,
        index: Arc<OnceLock<DiskIndex>>,
        name: String,
        header: [u8; HEADER],
        blob: Arc<[u8]>,
        replace: bool,
    },
    /// The list of the title's creations, and the counts' line after it.
    Created,
}

static FLUSH: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
static CREATED_DIRS: OnceLock<RwLock<HashSet<PathBuf>>> = OnceLock::new();
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn writer_count(logical: usize) -> usize {
    (logical / 4).clamp(2, 4)
}

fn shard(name: &str, count: usize) -> usize {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    name.hash(&mut hash);
    hash.finish() as usize % count
}

fn created_dirs() -> &'static RwLock<HashSet<PathBuf>> {
    CREATED_DIRS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn ensure_parent_dir(parent: &Path) -> std::io::Result<()> {
    let cache = created_dirs();
    if !cache
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(parent)
    {
        std::fs::create_dir_all(parent)?;
        cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(parent.to_path_buf());
    }
    Ok(())
}

/// Bounds the jobs and bytes held in the async blob-writer queue (`PR #153` / `#129`):
/// compiling workers wait on `room` when queued bytes exceed
/// `min(256 MiB, commit_headroom / 8)`. The low-RAM fast path can use
/// up to one extra queue's worth of room without waiting for the writer.
struct WriteGate {
    queued: Mutex<QueueUsage>,
    room: Condvar,
}

struct QueueUsage {
    bytes: u64,
    jobs: usize,
}

impl WriteGate {
    const fn new() -> Self {
        Self { queued: Mutex::new(QueueUsage { bytes: 0, jobs: 0 }), room: Condvar::new() }
    }

    fn acquire(&self, len: u64, cap: u64, patience: Duration, responsive: bool, wait: impl Fn() -> bool) -> bool {
        let overflow_cap = cap.saturating_mul(2);
        if responsive && len > overflow_cap {
            return false;
        }
        let deadline = Instant::now() + patience;
        let mut queued = self.queued.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let total = queued.bytes.saturating_add(len);
            let has_slot = queued.jobs < MAX_QUEUED_JOBS;
            if has_slot && (queued.jobs == 0 || total <= cap) {
                queued.bytes = total;
                queued.jobs += 1;
                return true;
            }
            if !wait() {
                if has_slot && responsive && total <= overflow_cap {
                    queued.bytes = total;
                    queued.jobs += 1;
                    return true;
                }
                return false;
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            // Poll for a draw asking for a pipeline while the writer is stuck.
            let poll = if responsive { left.min(Duration::from_millis(10)) } else { left };
            let (next, _) = self.room.wait_timeout(queued, poll).unwrap_or_else(|e| e.into_inner());
            queued = next;
        }
    }

    fn release(&self, len: u64) {
        let mut queued = self.queued.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(queued.bytes >= len && queued.jobs > 0, "blob write released without a reservation");
        queued.bytes = queued.bytes.saturating_sub(len);
        queued.jobs = queued.jobs.saturating_sub(1);
        self.room.notify_all();
    }
}

const QUEUE_BYTES_CAP: u64 = 256 << 20;
const QUEUE_BYTES_FLOOR: u64 = 16 << 20;
const ROOM_PATIENCE: Duration = Duration::from_secs(30);
const MAX_QUEUED_JOBS: usize = 16_384;
static WRITE_GATE: WriteGate = WriteGate::new();

fn queue_bytes_cap() -> u64 {
    super::make::commit_headroom()
        .map_or(QUEUE_BYTES_CAP, |h| (h / 8).clamp(QUEUE_BYTES_FLOOR, QUEUE_BYTES_CAP))
}

/// Publishes the blob for this process and, when scoped, for later runs.
fn keep(store: &Store, name: &str, bytes: &[u8], replace: bool) -> bool {
    if let Some(written) = blobs_pack::sink_put(name, bytes) {
        return written;
    }
    let responsive = super::make::total_ram_gib().is_some_and(|ram| ram <= 24);
    if let Some(pack) = &store.pack {
        let len = bytes.len() as u64;
        let accepted = pack.write(name, bytes, replace, ROOM_PATIENCE, || {
            super::make::can_wait_for_blob_writer(responsive)
        });
        if accepted {
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add(len, Relaxed);
        } else {
            COUNTS.queue_dropped.fetch_add(1, Relaxed);
        }
        return accepted;
    }
    let Some(dir) = &store.entries else {
        return store.retained.lock().unwrap_or_else(|e| e.into_inner()).insert(name, bytes, store.memory_cap);
    };
    let len = bytes.len() as u64;
    let cap = queue_bytes_cap();
    if !WRITE_GATE.acquire(len, cap, ROOM_PATIENCE, responsive, || {
        super::make::can_wait_for_blob_writer(responsive)
    }) {
        COUNTS.queue_dropped.fetch_add(1, Relaxed);
        return false;
    }
    // Compute the BLAKE3 payload header on the compile worker thread before
    // enqueueing so the legacy disk writer threads stay purely I/O-bound.
    let entry_header = header(bytes);
    // Reserve both budgets before duplicating bytes from the driver's blob.
    let blob = Arc::<[u8]>::from(bytes);
    let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
    pending.insert(name.to_owned(), Arc::clone(&blob));
    COUNTS
        .queue_peak
        .fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    // Keep insertion and submission in the same order for jobs sharing a key.
    let sent = send(Job::Entry {
        dir: dir.clone(),
        pending: store.pending.clone(),
        index: store.index.clone(),
        name: name.to_owned(),
        header: entry_header,
        blob: Arc::clone(&blob),
        replace,
    });
    drop(pending);
    if !sent {
        COUNTS.queue_dropped.fetch_add(1, Relaxed);
        forget(&store.pending, name, &blob);
    }
    sent
}

/// The entries given to the writer and not written yet.
pub(crate) fn queued_writes() -> u64 {
    COUNTS.queue.load(Relaxed)
}

/// Removes a completed job's blob if a later job has not replaced it.
fn forget(pending: &Pending, name: &str, blob: &Arc<[u8]>) {
    {
        let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob)) {
            pending.remove(name);
        }
    }
    WRITE_GATE.release(blob.len() as u64);
    if COUNTS.queue.fetch_sub(1, AcqRel) == 1 {
        let (lock, done) = &FLUSH;
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Sends `job` to a writer shard, starting the pool on first use.
fn send(job: Job) -> bool {
    static WRITERS: OnceLock<Vec<Sender<Job>>> = OnceLock::new();
    let writers = WRITERS.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let count = writer_count(logical);
        let mut writers = Vec::with_capacity(count);
        for i in 0..count {
            let (sender, jobs) = channel();
            let worker = std::thread::Builder::new().name(format!("larp-pipeline-blobs-{i}")).spawn(move || {
                let mut raised = None;
                for job in jobs {
                    super::make::follow_blob_writer_priority(&mut raised);
                    match job {
                        Job::Entry { dir, pending, index, name, header: entry_header, blob, replace } => {
                            let idx = index.get_or_init(|| DiskIndex::scan(&dir));
                            write_indexed_with_header(&dir, Some(idx), &name, Some(entry_header), &blob, replace);
                            forget(&pending, &name, &blob);
                        }
                        Job::Created => {
                            save_created();
                            say("a save of the list");
                        }
                    }
                }
            });
            match worker {
                Ok(_) => writers.push(sender),
                Err(error) => tracing::warn!(%error, worker = i, "pipeline blobs: writer thread did not start"),
            }
        }
        writers
    });
    if writers.is_empty() {
        return false;
    }
    let index = match &job {
        Job::Entry { name, .. } => shard(name, writers.len()),
        Job::Created => 0,
    };
    writers[index].send(job).is_ok()
}

/// Writes the entry named `name` without updating a `DiskIndex` (used by tests).
#[cfg(test)]
fn write(dir: &Path, name: &str, blob: &[u8], replace: bool) {
    write_indexed(dir, None, name, blob, replace);
}

/// Writes to a unique temporary path beside the entry, then renames it when whole.
#[cfg(test)]
fn write_indexed(dir: &Path, index: Option<&DiskIndex>, name: &str, blob: &[u8], replace: bool) {
    write_indexed_with_header(dir, index, name, None, blob, replace);
}

fn write_indexed_with_header(
    dir: &Path,
    index: Option<&DiskIndex>,
    name: &str,
    precomputed_header: Option<[u8; HEADER]>,
    blob: &[u8],
    replace: bool,
) {
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let path = path_of(dir, name);
    let key = parse_hex(name);
    if !replace && std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64) {
        if let (Some(index), Some(key)) = (index, key) {
            index.insert(key);
        }
        return;
    }
    let began = Instant::now();
    let seq = TMP_SEQ.fetch_add(1, Relaxed);
    let tmp = path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    let written = (|| -> std::io::Result<()> {
        let parent = path.parent().expect("blob path has a parent");
        ensure_parent_dir(parent)?;
        let mut file = match std::fs::File::create(&tmp) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                created_dirs()
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(parent);
                ensure_parent_dir(parent)?;
                std::fs::File::create(&tmp)?
            }
            result => result?,
        };
        use std::io::Write;
        thread_local! {
            static WRITE_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        WRITE_BUF.with(|buf| {
            let mut buf = buf.borrow_mut();
            buf.reserve(HEADER + blob.len());
            buf.extend_from_slice(&precomputed_header.unwrap_or_else(|| header(blob)));
            buf.extend_from_slice(blob);
            let result = file.write_all(&buf);
            buf.clear();
            if buf.capacity() > (4 << 20) {
                buf.shrink_to(1 << 20);
            }
            result
        })?;
        drop(file);
        std::fs::rename(&tmp, &path)
    })();
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(()) => {
            if let (Some(index), Some(key)) = (index, key) {
                index.insert(key);
            }
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
        }
    }
}

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list and says the counts.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::created::waiting() && WRITTEN.load(Relaxed) == written {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    send(Job::Created);
}

/// Flushes the scoped pack writer within the caller's remaining budget.
pub(super) fn flush_pack(timeout: Duration) -> bool {
    store().and_then(|s| s.pack.as_ref()).is_none_or(|pack| pack.flush(timeout))
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written, then says the counts.
#[cfg(test)]
pub(crate) fn end() {
    end_with_timeout(Duration::from_secs(2));
}

/// Bounded blob flush using an explicit timeout budget.
pub(crate) fn end_with_timeout(timeout: Duration) {
    flush_pack(timeout);
    let (lock, done) = &FLUSH;
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    drop(
        done.wait_timeout_while(held, timeout, |_| {
            COUNTS.queue.load(Acquire) > 0
        })
        .unwrap_or_else(|e| e.into_inner()),
    );
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        queue_dropped = COUNTS.queue_dropped.load(Relaxed),
        dxil_reload_failures = super::DXIL_RELOAD_FAILURES.load(Relaxed),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most, and the times: writes, GetCachedBlob, reads, creation \
         with a blob and without by kind, and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

#[cfg(test)]
mod vkd3d_config_tests {
    use super::{merged_vkd3d_config, parse_no_heap_robustness};

    #[test]
    fn merged_vkd3d_config_appends_missing_and_respects_opt_out() {
        assert_eq!(
            merged_vkd3d_config("", true, true).as_deref(),
            Some("pipeline_library_app_cache,no_default_heap_robustness")
        );
        assert_eq!(
            merged_vkd3d_config("", false, true).as_deref(),
            Some("no_default_heap_robustness")
        );
        assert_eq!(
            merged_vkd3d_config("fault;pipeline_library_app_cache", true, true).as_deref(),
            Some("fault;pipeline_library_app_cache,no_default_heap_robustness")
        );
        assert_eq!(
            merged_vkd3d_config("pipeline_library_app_cache,no_default_heap_robustness", true, true),
            None
        );
        assert_eq!(
            merged_vkd3d_config("descriptor_heap_robustness", true, true).as_deref(),
            Some("descriptor_heap_robustness,pipeline_library_app_cache")
        );
        assert_eq!(
            merged_vkd3d_config("descriptor_heap_robustness", false, true),
            None
        );
        assert!(parse_no_heap_robustness(None));
        assert!(parse_no_heap_robustness(Some("1")));
        assert!(!parse_no_heap_robustness(Some("0")));
        assert!(!parse_no_heap_robustness(Some("off")));
    }
}

#[cfg(test)]
mod read_error_tests {
    use super::{Found, validate_disk_read};

    #[test]
    fn transient_disk_read_error_maps_to_read_error_not_damaged() {
        assert!(matches!(
            validate_disk_read(Err(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"))),
            Found::Absent
        ));
        assert!(matches!(
            validate_disk_read(Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "busy"))),
            Found::ReadError
        ));
        assert!(matches!(
            validate_disk_read(Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "retry"))),
            Found::ReadError
        ));
        assert!(matches!(validate_disk_read(Ok(b"short".to_vec())), Found::Damaged));
    }
}

#[cfg(test)]
mod hdr_cache_key_tests {
    use super::{name_with_hdr, name_with_hdr_mode};

    #[test]
    fn hdr_layer_cache_keys_never_collide_and_sdr_matches_baseline() {
        let sdr = name_with_hdr("graphics", b"root", &[b"dxil"], "state", false);
        let hdr = name_with_hdr("graphics", b"root", &[b"dxil"], "state", true);
        assert_ne!(sdr, hdr);
        let joined = name_with_hdr_mode("graphics", b"root", &[b"dxil"], "state", true, Some(41));
        let vignette = name_with_hdr_mode("graphics", b"root", &[b"dxil"], "state", true, Some(43));
        for (i, key) in [&sdr, &hdr, &joined, &vignette].iter().enumerate() {
            assert!(![&sdr, &hdr, &joined, &vignette][..i].contains(key));
        }
        let mut baseline = blake3::Hasher::new();
        for part in [b"graphics".as_slice(), b"root", b"dxil", b"state"] {
            baseline.update(&(part.len() as u64).to_le_bytes());
            baseline.update(part);
        }
        assert_eq!(sdr, baseline.finalize().to_hex()[..32]);
    }
}

#[cfg(test)]
mod retention_tests {
    use super::*;

    #[test]
    fn saturated_writer_reserves_bounded_room_for_requested_pipelines() {
        let gate = WriteGate::new();
        let no_wait = || false;
        assert!(!gate.acquire(17, 8, ROOM_PATIENCE, true, no_wait));
        assert!(gate.acquire(17, 8, ROOM_PATIENCE, false, no_wait));
        gate.release(17);
        assert!(gate.acquire(8, 8, Duration::ZERO, false, no_wait));
        let started = Instant::now();
        assert!(!gate.acquire(1, 8, ROOM_PATIENCE, false, no_wait));
        assert!(gate.acquire(2, 8, ROOM_PATIENCE, true, no_wait));

        // Simulate an ask arriving while a background worker is parked.
        let checks = std::cell::Cell::new(0);
        assert!(gate.acquire(6, 8, ROOM_PATIENCE, true, || {
            checks.set(checks.get() + 1);
            checks.get() == 1
        }));
        assert!(!gate.acquire(1, 8, ROOM_PATIENCE, true, no_wait));
        assert!(started.elapsed() < Duration::from_secs(1));
        for len in [8, 2, 6] {
            gate.release(len);
        }
        assert!(gate.acquire(8, 8, Duration::ZERO, false, no_wait));
    }

    #[test]
    fn tiny_blobs_hit_the_job_ceiling_before_the_byte_cap() {
        let gate = WriteGate::new();
        for _ in 0..MAX_QUEUED_JOBS {
            assert!(gate.acquire(1, QUEUE_BYTES_CAP, Duration::ZERO, false, || false));
        }
        assert!(!gate.acquire(1, QUEUE_BYTES_CAP, Duration::ZERO, true, || false));
        assert!(!gate.acquire(1, QUEUE_BYTES_CAP, Duration::ZERO, false, || true));
        gate.release(1);
        assert!(gate.acquire(1, QUEUE_BYTES_CAP, Duration::ZERO, true, || false));
    }

    #[test]
    fn zero_and_oversized_blobs_are_not_retained() {
        let mut cache = Retained::default();
        assert!(!cache.insert("zero", &b"x"[..], 0));
        assert!(!cache.insert("big", &b"abc"[..], 2));
        assert!(cache.blobs.is_empty());
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn replacing_a_key_updates_its_age_and_size() {
        let mut cache = Retained::default();
        assert!(cache.insert("a", &b"a"[..], 4));
        cache.insert("b", &b"b"[..], 4);
        cache.insert("a", &b"aa"[..], 4);
        cache.insert("c", &b"cc"[..], 4);
        assert!(!cache.blobs.contains_key("b"));
        assert_eq!(cache.bytes, 4);
        assert_eq!(&*cache.blobs["a"], b"aa");
        assert!(!cache.insert("a", &b"oversized"[..], 4));
        assert!(!cache.blobs.contains_key("a"));
        assert_eq!(cache.bytes, 2);
    }

    #[test]
    fn an_evicted_blob_survives_in_a_concurrent_reader() {
        let store = Store::new(Path::new("unused"), Scope::NativeWindows(None));
        store.retained.lock().unwrap().insert("old", &b"first"[..], 5);
        let (claimed, claimed_rx) = channel();
        let (evicted, evicted_rx) = channel();
        std::thread::scope(|scope| {
            let store = &store;
            scope.spawn(move || {
                let Found::Blob(blob) = read(store, "old") else { panic!("missing retained blob") };
                claimed.send(()).unwrap();
                evicted_rx.recv().unwrap();
                assert_eq!(blob.bytes(), b"first");
            });
            claimed_rx.recv().unwrap();
            store.retained.lock().unwrap().insert("new", &b"last"[..], 5);
            assert!(!store.on_disk("old"));
            evicted.send(()).unwrap();
        });
    }
}

#[cfg(test)]
mod driver_probe_tests {
    use super::*;

    #[test]
    fn a_slow_creation_reports_the_page_faults_and_user_time_it_took() {
        let before = DriverProbe { page_faults: 1_000, user_cpu_100ns: 20_000 };
        let after = DriverProbe { page_faults: 1_250, user_cpu_100ns: 1_270_000 };
        assert_eq!(after.since(before), (250, 125.0));
        assert_eq!(before.since(after), (0, 0.0));
        assert_eq!(before.since(before), (0, 0.0));
    }

    #[test]
    fn the_live_probe_counts_this_threads_user_time() {
        let before = DriverProbe::now();
        let mut spun = 0u64;
        let began = Instant::now();
        while began.elapsed() < Duration::from_millis(40) {
            spun = std::hint::black_box(spun.wrapping_add(1));
        }
        let after = DriverProbe::now();
        assert!(after.page_faults >= before.page_faults, "{before:?} {after:?}");
        assert!(after.user_cpu_100ns > before.user_cpu_100ns, "{before:?} {after:?}");
    }
}

#[cfg(test)]
mod exit_flush_budget_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn orderly_exit_flushes_complete_within_budget_while_created_save_lock_is_held() {
        let locked = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let locked_bg = Arc::clone(&locked);
        let release_bg = Arc::clone(&release);

        // Simulate a stalled background `Job::Created` writer holding `CREATED_SAVE_GATE`.
        let holder = std::thread::spawn(move || {
            let _guard = acquire_created_save(None).expect("must acquire gate");
            {
                let mut ready = locked_bg.0.lock().unwrap();
                *ready = true;
                locked_bg.1.notify_all();
            }
            let mut done = release_bg.0.lock().unwrap();
            while !*done {
                done = release_bg.1.wait(done).unwrap();
            }
        });

        {
            let mut ready = locked.0.lock().unwrap();
            while !*ready {
                ready = locked.1.wait(ready).unwrap();
            }
        }

        // 1. Direct orderly-exit shader flush (used by CRT `exit` and normal `run.rs` return)
        //    never touches `CREATED_SAVE_GATE` and completes immediately.
        let t_direct = Instant::now();
        let _ = crate::shader_cache::flush_timeout(Duration::from_millis(150));
        assert!(
            t_direct.elapsed() < Duration::from_secs(1),
            "direct orderly-exit shader flush blocked while catalog writer held lock: {:?}",
            t_direct.elapsed()
        );

        // 2. Full `save_pipeline_cache_with_timeout` (used by `lifecycle::end_title`) bounds
        //    its wait on `CREATED_SAVE_GATE` instead of hanging before reaching shader flush.
        let t_save_created = Instant::now();
        assert!(
            !save_created_timeout(Duration::from_millis(120)),
            "save_created_timeout must return false when catalog writer holds gate"
        );
        assert!(
            t_save_created.elapsed() < Duration::from_secs(1),
            "save_created_timeout exceeded budget: {:?}",
            t_save_created.elapsed()
        );

        let t_full = Instant::now();
        crate::pipeline::save_pipeline_cache_with_timeout(Duration::from_millis(120));
        assert!(
            t_full.elapsed() < Duration::from_secs(1),
            "save_pipeline_cache_with_timeout blocked while catalog writer held lock: {:?}",
            t_full.elapsed()
        );

        {
            let mut done = release.0.lock().unwrap();
            *done = true;
            release.1.notify_all();
        }
        holder.join().unwrap();

        // Once the background writer releases the gate, `save_created_timeout` succeeds promptly.
        assert!(save_created_timeout(Duration::from_secs(2)));
    }
}


const NATIVE_SCOPE_PREFIX: &str = "blobs-windows-v1-";
const KEEP_PRIOR_DRIVER_SCOPES: usize = 1;

fn prune_old_driver_caches_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_prune_old_driver_caches(std::env::var("LARP_PRUNE_OLD_DRIVER_CACHES").ok().as_deref())
    })
}

fn parse_prune_old_driver_caches(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedNativeScope<'a> {
    adapter: &'a str,
    driver: u64,
    pix: bool,
}

fn parse_native_scope_name(name: &str) -> Option<ParsedNativeScope<'_>> {
    let rest = name.strip_prefix(NATIVE_SCOPE_PREFIX)?;
    let (rest, pix) = if let Some(prefix) = rest.strip_suffix("-plain") {
        (prefix, false)
    } else if let Some(prefix) = rest.strip_suffix("-pix") {
        (prefix, true)
    } else {
        return None;
    };
    let (adapter, driver_hex) = rest.split_once('-')?;
    if adapter.len() != 64 || !adapter.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    if driver_hex.len() != 16 || !driver_hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let driver = u64::from_str_radix(driver_hex, 16).ok()?;
    Some(ParsedNativeScope { adapter, driver, pix })
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PruneStats {
    pruned_scopes: usize,
    kept_prior: usize,
    skipped_locked: usize,
    freed_bytes: u64,
}

fn scope_last_modified(dir: &Path) -> std::time::SystemTime {
    let mut latest: Option<std::time::SystemTime> = None;
    let mut consider = |path: &Path| {
        if let Ok(meta) = std::fs::metadata(path)
            && let Ok(modified) = meta.modified()
            && latest.is_none_or(|prev| modified > prev)
        {
            latest = Some(modified);
        }
    };
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let path = entry.path();
            if ft.is_dir() && entry.file_name().to_str().is_some_and(is_packfile_generation_dir) {
                if let Ok(sub) = std::fs::read_dir(&path) {
                    for child in sub.flatten() {
                        consider(&child.path());
                    }
                }
            } else {
                consider(&path);
            }
        }
    }
    latest.unwrap_or_else(|| {
        std::fs::metadata(dir)
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
    })
}

const PACK_DATA_MAGIC: &[u8; 16] = b"larp packdata\0\0\0";
const PACK_INDEX_MAGIC: &[u8; 16] = b"larp packidx\0\0\0\0";
const PACK_SHARD_MAGIC: &[u8; 16] = b"larp packshd\0\0\0\0";

fn acquire_legacy_scope_lock(dir: &Path) -> Option<std::fs::File> {
    if std::fs::create_dir_all(dir).is_err() {
        return None;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("blobs.lock"))
        .ok()?;
    file.try_lock_shared().ok()?;
    Some(file)
}

fn file_has_magic(path: &Path, magic: &[u8]) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 16];
    let slice = &mut buf[..magic.len()];
    file.read_exact(slice).is_ok() && slice == magic
}

fn is_two_hex_dir(name: &str) -> bool {
    name.len() == 2 && name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_legacy_blob_entry_name(name: &str) -> bool {
    name.len() == 30 && name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_shard_tag(tag: &str) -> bool {
    !tag.is_empty() && tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Exact legacy temp name emitted by `write_indexed_with_header`:
/// `<30-hex>.<pid>.<seq>.tmp`.
fn is_legacy_tmp_entry_name(name: &str) -> bool {
    let mut parts = name.split('.');
    match (parts.next(), parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(hex), Some(pid), Some(seq), Some("tmp"), None) => {
            is_legacy_blob_entry_name(hex) && is_ascii_digits(pid) && is_ascii_digits(seq)
        }
        _ => false,
    }
}

/// Exact index rebuild temp name emitted by `PackfileStore`:
/// `blobs.index.rebuild.<pid>.<nonce>`.
fn is_packfile_rebuild_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("blobs.index.rebuild.") else {
        return false;
    };
    let Some((pid, nonce)) = rest.split_once('.') else {
        return false;
    };
    is_ascii_digits(pid) && is_ascii_digits(nonce)
}

/// Exact shard file name emitted by `PackfileShardWriter`: `blobs.shard-<tag>.bin`.
fn is_packfile_shard_name(name: &str) -> bool {
    name.strip_prefix("blobs.shard-")
        .and_then(|rest| rest.strip_suffix(".bin"))
        .is_some_and(is_shard_tag)
}

/// Exact staging shard temp name emitted by `PackfileShardWriter`:
/// `.creating-blobs.shard-<tag>.tmp`.
fn is_packfile_creating_shard_name(name: &str) -> bool {
    name.strip_prefix(".creating-blobs.shard-")
        .and_then(|rest| rest.strip_suffix(".tmp"))
        .is_some_and(is_shard_tag)
}

/// Exact generational compaction subdir emitted by `PackfileStore`:
/// `blobs-generation-<16 lowercase hex>`.
fn is_packfile_generation_dir(name: &str) -> bool {
    name.strip_prefix("blobs-generation-")
        .is_some_and(|hex| hex.len() == 16 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

/// Inspects a `blobs-generation-<hex>` directory emitted by `PackfileStore`:
/// rejects symlinks, nested subdirs, or any unexpected file.
fn inspect_packfile_generation_dir(dir: &Path) -> Option<bool> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut has_verified_pack = false;
    for entry in entries {
        let entry = entry.ok()?;
        let ft = entry.file_type().ok()?;
        if ft.is_symlink() || !ft.is_file() {
            return None;
        }
        let file_name = entry.file_name();
        let name = file_name.to_str()?;
        let path = entry.path();
        match name {
            "blobs.data" => {
                if !file_has_magic(&path, PACK_DATA_MAGIC) {
                    return None;
                }
                has_verified_pack = true;
            }
            "blobs.index" => {
                if !file_has_magic(&path, PACK_INDEX_MAGIC) {
                    return None;
                }
                has_verified_pack = true;
            }
            ".compact.incomplete" => {}
            _ if is_packfile_rebuild_name(name) => {}
            _ => return None,
        }
    }
    Some(has_verified_pack)
}

/// Inspects a legacy two-hex bucket directory: rejects symlinks, nested
/// subdirectories, unexpected filenames, or any non-temp file lacking the
/// `VICBLOB1` magic header. Returns `Some(has_verified_blob)`.
fn inspect_legacy_hex_dir(dir: &Path) -> Option<bool> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut has_verified_blob = false;
    for entry in entries {
        let entry = entry.ok()?;
        let ft = entry.file_type().ok()?;
        if ft.is_symlink() || !ft.is_file() {
            return None;
        }
        let file_name = entry.file_name();
        let name = file_name.to_str()?;
        if is_legacy_blob_entry_name(name) {
            if !file_has_magic(&entry.path(), TAG) {
                return None;
            }
            has_verified_blob = true;
        } else if is_legacy_tmp_entry_name(name) {
            // In-flight or crashed legacy temp file beside valid entries.
        } else {
            return None;
        }
    }
    Some(has_verified_blob)
}

/// Verifies that `dir` is a native-Windows blob cache scope owned by us:
/// - Contains at least one verified cache artifact: `blobs.data` (valid
///   packfile data magic), `blobs.index` (valid packfile index magic), OR at
///   least one verified `VICBLOB1` entry inside a two-hex legacy subdir.
///   An empty `blobs.lock` alone is NOT accepted as proof of ownership.
/// - Contains no symlinks or unexpected files/subdirs anywhere inside it
///   (only exact file/directory patterns emitted by `blobs.rs` and
///   `PackfileStore`).
fn is_owned_native_blob_scope(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    let mut has_verified_cache = false;
    for entry in entries {
        let Ok(entry) = entry else {
            return false;
        };
        let Ok(ft) = entry.file_type() else {
            return false;
        };
        if ft.is_symlink() {
            return false;
        }
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            return false;
        };
        let path = entry.path();
        if ft.is_dir() {
            if is_two_hex_dir(name) {
                let Some(has_blob) = inspect_legacy_hex_dir(&path) else {
                    return false;
                };
                if has_blob {
                    has_verified_cache = true;
                }
            } else if is_packfile_generation_dir(name) {
                let Some(has_pack) = inspect_packfile_generation_dir(&path) else {
                    return false;
                };
                if has_pack {
                    has_verified_cache = true;
                }
            } else {
                return false;
            }
        } else if ft.is_file() {
            match name {
                "blobs.data" => {
                    if !file_has_magic(&path, PACK_DATA_MAGIC) {
                        return false;
                    }
                    has_verified_cache = true;
                }
                "blobs.index" => {
                    if !file_has_magic(&path, PACK_INDEX_MAGIC) {
                        return false;
                    }
                    has_verified_cache = true;
                }
                "blobs.lock" => {}
                _ if is_packfile_shard_name(name) => {
                    if !file_has_magic(&path, PACK_SHARD_MAGIC) {
                        return false;
                    }
                }
                _ if is_packfile_creating_shard_name(name) || is_packfile_rebuild_name(name) => {}
                _ => return false,
            }
        } else {
            return false;
        }
    }
    has_verified_cache
}

fn try_lock_file(path: &Path) -> Result<Option<std::fs::File>, ()> {
    let file = match std::fs::OpenOptions::new().read(true).write(true).open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(()),
    };
    if file.try_lock().is_err() {
        return Err(());
    }
    Ok(Some(file))
}

/// Acquires exclusive locks on `blobs.lock` and all `blobs.shard-*.bin` files
/// in `dir` and returns the held handles. Fails if any file is locked or
/// unreadable by another process.
fn acquire_scope_locks(dir: &Path) -> Result<Vec<std::fs::File>, ()> {
    let mut held = Vec::new();
    if let Some(lock) = try_lock_file(&dir.join("blobs.lock"))? {
        held.push(lock);
    }
    let entries = std::fs::read_dir(dir).map_err(|_| ())?;
    for entry in entries {
        let entry = entry.map_err(|_| ())?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.starts_with("blobs.shard-") && name.ends_with(".bin") {
            if let Some(lock) = try_lock_file(&entry.path())? {
                held.push(lock);
            }
        }
    }
    Ok(held)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file()
                && let Ok(meta) = entry.metadata()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn quarantine_path(root: &Path, name: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Relaxed);
    root.join(format!(".pruning-{}-{seq}-{name}", std::process::id()))
}

fn prune_stale_native_scopes(
    root: &Path,
    active_scope: &Path,
    active_identity: WindowsIdentity,
    keep_prior: usize,
) -> PruneStats {
    let mut stats = PruneStats::default();
    let active_adapter = blake3::Hash::from_bytes(active_identity.adapter).to_hex();
    let active_name = active_scope.file_name();
    let Ok(entries) = std::fs::read_dir(root) else {
        return stats;
    };
    let mut siblings: Vec<(std::time::SystemTime, u64, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() || ft.is_symlink() {
            continue;
        }
        let file_name = entry.file_name();
        if active_name.is_some_and(|active| active == file_name.as_os_str()) {
            continue;
        }
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some(parsed) = parse_native_scope_name(name) else {
            continue;
        };
        if parsed.adapter != active_adapter.as_str() || parsed.pix != active_identity.pix {
            continue;
        }
        let path = entry.path();
        if path == active_scope {
            continue;
        }
        if !is_owned_native_blob_scope(&path) {
            continue;
        }
        siblings.push((scope_last_modified(&path), parsed.driver, name.to_owned(), path));
    }
    siblings.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2)));
    stats.kept_prior = siblings.len().min(keep_prior);
    for (_, _, name, stale_dir) in siblings.into_iter().skip(keep_prior) {
        // Verify no other process holds `blobs.lock` or any worker shard lock.
        let Ok(probe_locks) = acquire_scope_locks(&stale_dir) else {
            stats.skipped_locked += 1;
            continue;
        };
        // Release our own handles so Windows permits atomic directory rename;
        // on Windows `rename` fails atomically if any other process opens any
        // handle inside `stale_dir`, and on POSIX/Wine we re-verify locks in
        // the unreachable quarantine path before deleting.
        drop(probe_locks);
        let quarantine = quarantine_path(root, &name);
        if std::fs::rename(&stale_dir, &quarantine).is_err() {
            stats.skipped_locked += 1;
            continue;
        }
        let Ok(quarantine_locks) = acquire_scope_locks(&quarantine) else {
            let _ = std::fs::rename(&quarantine, &stale_dir);
            stats.skipped_locked += 1;
            continue;
        };
        if !is_owned_native_blob_scope(&quarantine) {
            drop(quarantine_locks);
            let _ = std::fs::rename(&quarantine, &stale_dir);
            continue;
        }
        let before = dir_size_bytes(&quarantine);
        drop(quarantine_locks);
        match std::fs::remove_dir_all(&quarantine) {
            Ok(()) => {
                stats.pruned_scopes += 1;
                stats.freed_bytes = stats.freed_bytes.saturating_add(before);
            }
            Err(_) => {
                let remaining = if quarantine.exists() { dir_size_bytes(&quarantine) } else { 0 };
                stats.freed_bytes = stats.freed_bytes.saturating_add(before.saturating_sub(remaining));
                let _ = std::fs::rename(&quarantine, &stale_dir);
                stats.skipped_locked += 1;
            }
        }
    }
    stats
}

fn spawn_stale_native_scope_prune(root: PathBuf, active_scope: PathBuf, identity: WindowsIdentity) {
    let _ = std::thread::Builder::new()
        .name("larp-blobs-prune".to_owned())
        .spawn(move || {
            #[cfg(windows)]
            unsafe {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            let stats = prune_stale_native_scopes(&root, &active_scope, identity, KEEP_PRIOR_DRIVER_SCOPES);
            if stats.pruned_scopes > 0 {
                tracing::info!(
                    pruned_scopes = stats.pruned_scopes,
                    kept_prior = stats.kept_prior,
                    skipped_locked = stats.skipped_locked,
                    freed_bytes = stats.freed_bytes,
                    freed_mb = stats.freed_bytes >> 20,
                    "pipeline blobs: pruned stale native-Windows driver cache scopes"
                );
            } else {
                tracing::debug!(
                    kept_prior = stats.kept_prior,
                    skipped_locked = stats.skipped_locked,
                    "pipeline blobs: no stale native-Windows driver cache scopes to prune"
                );
            }
        });
}

#[cfg(test)]
mod prune_tests {
    use super::*;
    use std::fs;
    use std::time::{Duration, SystemTime};

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "larp-blobs-prune-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_scope_file(dir: &Path, name: &str, bytes: &[u8], age_secs: u64) {
        fs::create_dir_all(dir).unwrap();
        let path = dir.join(name);
        let file = fs::File::create(&path).unwrap();
        use std::io::Write;
        (&file).write_all(bytes).unwrap();
        let ts = SystemTime::now() - Duration::from_secs(age_secs);
        let _ = file.set_modified(ts);
    }

    fn write_pack_data(dir: &Path, total_len: usize, age_secs: u64) {
        assert!(total_len >= PACK_DATA_MAGIC.len());
        let mut bytes = vec![0xA5u8; total_len];
        bytes[..PACK_DATA_MAGIC.len()].copy_from_slice(PACK_DATA_MAGIC);
        write_scope_file(dir, "blobs.data", &bytes, age_secs);
    }

    #[test]
    fn parse_native_scope_name_accepts_only_verified_native_scopes() {
        let adapter = blake3::Hash::from_bytes([0xab; 32]).to_hex();
        let plain = format!("blobs-windows-v1-{adapter}-0000000000000042-plain");
        let pix = format!("blobs-windows-v1-{adapter}-fedcba9876543210-pix");
        assert_eq!(
            parse_native_scope_name(&plain),
            Some(ParsedNativeScope { adapter: adapter.as_str(), driver: 0x42, pix: false })
        );
        assert_eq!(
            parse_native_scope_name(&pix),
            Some(ParsedNativeScope { adapter: adapter.as_str(), driver: 0xfedc_ba98_7654_3210, pix: true })
        );
        for bad in [
            "blobs",
            "blobs-pix",
            "blobs-0123456789abcdef",
            "blobs-windows-v1-short-0000000000000001-plain",
            &format!("blobs-windows-v1-{}-0000000000000001-plain", adapter.to_uppercase()),
            &format!("blobs-windows-v1-{adapter}-0000000000000001-other"),
            &format!("blobs-windows-v1-{adapter}-0001-plain"),
            "user-backup-folder",
        ] {
            assert_eq!(parse_native_scope_name(bad), None, "unexpected match for {bad}");
        }
    }

    #[test]
    fn prune_env_switch_defaults_on_and_honors_opt_out() {
        assert!(parse_prune_old_driver_caches(None));
        assert!(parse_prune_old_driver_caches(Some("")));
        assert!(parse_prune_old_driver_caches(Some("1")));
        assert!(parse_prune_old_driver_caches(Some("on")));
        assert!(!parse_prune_old_driver_caches(Some("0")));
        assert!(!parse_prune_old_driver_caches(Some("off")));
        assert!(!parse_prune_old_driver_caches(Some("FALSE")));
        assert!(!parse_prune_old_driver_caches(Some(" no ")));
    }

    #[test]
    fn prunes_stale_same_adapter_scopes_keeps_active_plus_one_prior_and_leaves_others_untouched() {
        let root = temp_root("keep-one");
        let id_active = WindowsIdentity { adapter: [0x11; 32], driver: 400, pix: false };
        let id_prior_newest = WindowsIdentity { adapter: [0x11; 32], driver: 300, pix: false };
        let id_old_1 = WindowsIdentity { adapter: [0x11; 32], driver: 200, pix: false };
        let id_old_2 = WindowsIdentity { adapter: [0x11; 32], driver: 100, pix: false };
        let id_other_adapter = WindowsIdentity { adapter: [0x22; 32], driver: 100, pix: false };
        let id_same_adapter_pix = WindowsIdentity { adapter: [0x11; 32], driver: 100, pix: true };

        let active = scope_dir(&root, id_active);
        let prior_newest = scope_dir(&root, id_prior_newest);
        let old_1 = scope_dir(&root, id_old_1);
        let old_2 = scope_dir(&root, id_old_2);
        let other_adapter = scope_dir(&root, id_other_adapter);
        let same_pix = scope_dir(&root, id_same_adapter_pix);
        let wine_dir = root.join("blobs-0123456789abcdef");
        let random_dir = root.join("custom-notes");

        write_pack_data(&active, 100, 10);
        write_pack_data(&prior_newest, 200, 60);
        write_pack_data(&old_1, 300, 600);
        write_pack_data(&old_2, 450, 1200);
        write_pack_data(&other_adapter, 500, 3600);
        write_pack_data(&same_pix, 500, 3600);
        write_pack_data(&wine_dir, 500, 3600);
        write_scope_file(&random_dir, "readme.txt", b"keep", 3600);

        let stats = prune_stale_native_scopes(&root, &active, id_active, KEEP_PRIOR_DRIVER_SCOPES);
        assert_eq!(stats.pruned_scopes, 2);
        assert_eq!(stats.kept_prior, 1);
        assert_eq!(stats.skipped_locked, 0);
        assert_eq!(stats.freed_bytes, 750);

        assert!(active.is_dir());
        assert!(prior_newest.is_dir());
        assert!(!old_1.exists());
        assert!(!old_2.exists());
        assert!(other_adapter.is_dir());
        assert!(same_pix.is_dir());
        assert!(wine_dir.is_dir());
        assert!(random_dir.is_dir());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skips_locked_stale_scope_cleanly_while_pruning_unlocked_ones() {
        let root = temp_root("locked");
        let id_active = WindowsIdentity { adapter: [0x33; 32], driver: 400, pix: false };
        let id_prior = WindowsIdentity { adapter: [0x33; 32], driver: 300, pix: false };
        let id_locked_old = WindowsIdentity { adapter: [0x33; 32], driver: 200, pix: false };
        let id_unlocked_old = WindowsIdentity { adapter: [0x33; 32], driver: 100, pix: false };

        let active = scope_dir(&root, id_active);
        let prior = scope_dir(&root, id_prior);
        let locked_old = scope_dir(&root, id_locked_old);
        let unlocked_old = scope_dir(&root, id_unlocked_old);

        write_pack_data(&active, 100, 10);
        write_pack_data(&prior, 100, 60);
        write_pack_data(&locked_old, 250, 600);
        write_pack_data(&unlocked_old, 350, 1200);

        // Hold an active PackfileStore lock on `locked_old`.
        let held_store = open_scope(&locked_old).unwrap();
        // Make `prior` strictly newer than `locked_old` (which `open_scope` just touched).
        let prior_file = fs::OpenOptions::new().write(true).open(prior.join("blobs.data")).unwrap();
        let _ = prior_file.set_modified(SystemTime::now() + Duration::from_secs(60));
        drop(prior_file);

        let stats = prune_stale_native_scopes(&root, &active, id_active, KEEP_PRIOR_DRIVER_SCOPES);
        assert_eq!(stats.kept_prior, 1);
        assert_eq!(stats.skipped_locked, 1);
        assert_eq!(stats.pruned_scopes, 1);
        assert_eq!(stats.freed_bytes, 350);
        assert!(active.is_dir());
        assert!(prior.is_dir());
        assert!(locked_old.is_dir());
        assert!(!unlocked_old.exists());

        drop(held_store);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skips_non_cache_or_user_populated_directories_matching_scope_name() {
        let root = temp_root("ownership");
        let id_active = WindowsIdentity { adapter: [0x55; 32], driver: 400, pix: false };
        let id_prior = WindowsIdentity { adapter: [0x55; 32], driver: 300, pix: false };
        let id_empty = WindowsIdentity { adapter: [0x55; 32], driver: 200, pix: false };
        let id_user_file = WindowsIdentity { adapter: [0x55; 32], driver: 150, pix: false };
        let id_valid_old = WindowsIdentity { adapter: [0x55; 32], driver: 100, pix: false };

        let active = scope_dir(&root, id_active);
        let prior = scope_dir(&root, id_prior);
        let empty = scope_dir(&root, id_empty);
        let with_user_file = scope_dir(&root, id_user_file);
        let valid_old = scope_dir(&root, id_valid_old);

        write_pack_data(&active, 100, 10);
        write_pack_data(&prior, 100, 60);
        fs::create_dir_all(&empty).unwrap();
        write_pack_data(&with_user_file, 200, 600);
        write_scope_file(&with_user_file, "my-notes.txt", b"do not delete", 600);
        write_pack_data(&valid_old, 300, 1200);

        let stats = prune_stale_native_scopes(&root, &active, id_active, KEEP_PRIOR_DRIVER_SCOPES);
        assert_eq!(stats.pruned_scopes, 1);
        assert_eq!(stats.freed_bytes, 300);
        assert!(active.is_dir());
        assert!(prior.is_dir());
        assert!(empty.is_dir(), "empty dir without cache marker must not be pruned");
        assert!(with_user_file.is_dir(), "dir with unexpected user file must not be pruned");
        assert!(with_user_file.join("my-notes.txt").is_file());
        assert!(!valid_old.exists());
        // No leftover .pruning-* directories.
        for entry in fs::read_dir(&root).unwrap().flatten() {
            assert!(
                !entry.file_name().to_string_lossy().starts_with(".pruning-"),
                "leftover quarantine dir: {:?}",
                entry.path()
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skips_stale_scope_with_locked_worker_shard() {
        let root = temp_root("locked-shard");
        let id_active = WindowsIdentity { adapter: [0x66; 32], driver: 400, pix: false };
        let id_prior = WindowsIdentity { adapter: [0x66; 32], driver: 300, pix: false };
        let id_sharded_old = WindowsIdentity { adapter: [0x66; 32], driver: 200, pix: false };

        let active = scope_dir(&root, id_active);
        let prior = scope_dir(&root, id_prior);
        let sharded_old = scope_dir(&root, id_sharded_old);

        write_pack_data(&active, 100, 10);
        write_pack_data(&prior, 100, 60);
        let digest = open_scope(&sharded_old).unwrap().scope_digest();
        let busy_shard = larp_pipeline::PackfileShardWriter::create_tagged(&sharded_old, "blobs", digest, "w0").unwrap();
        // Ensure `prior` stays strictly newer than `sharded_old`.
        let prior_file = fs::OpenOptions::new().write(true).open(prior.join("blobs.data")).unwrap();
        let _ = prior_file.set_modified(SystemTime::now() + Duration::from_secs(60));
        drop(prior_file);

        let stats = prune_stale_native_scopes(&root, &active, id_active, KEEP_PRIOR_DRIVER_SCOPES);
        assert_eq!(stats.pruned_scopes, 0);
        assert_eq!(stats.skipped_locked, 1);
        assert!(sharded_old.is_dir());

        busy_shard.finish().unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_empty_lock_only_bogus_magic_and_unexpected_files_inside_two_hex_subdirs() {
        let root = temp_root("strict-magic");
        let id_active = WindowsIdentity { adapter: [0x77; 32], driver: 500, pix: false };
        let id_prior = WindowsIdentity { adapter: [0x77; 32], driver: 400, pix: false };
        let id_lock_only = WindowsIdentity { adapter: [0x77; 32], driver: 300, pix: false };
        let id_bogus_magic = WindowsIdentity { adapter: [0x77; 32], driver: 250, pix: false };
        let id_bad_hex = WindowsIdentity { adapter: [0x77; 32], driver: 200, pix: false };
        let id_good_legacy = WindowsIdentity { adapter: [0x77; 32], driver: 150, pix: false };
        let id_legacy_locked = WindowsIdentity { adapter: [0x77; 32], driver: 100, pix: false };

        let active = scope_dir(&root, id_active);
        let prior = scope_dir(&root, id_prior);
        let lock_only = scope_dir(&root, id_lock_only);
        let bogus_magic = scope_dir(&root, id_bogus_magic);
        let bad_hex = scope_dir(&root, id_bad_hex);
        let good_legacy = scope_dir(&root, id_good_legacy);
        let legacy_locked = scope_dir(&root, id_legacy_locked);

        write_pack_data(&active, 100, 10);
        write_pack_data(&prior, 100, 60);
        // Empty blobs.lock alone must NOT prove cache ownership.
        write_scope_file(&lock_only, "blobs.lock", b"", 600);
        // blobs.data with wrong magic must NOT be pruned.
        write_scope_file(&bogus_magic, "blobs.data", b"not-a-packfile-at-all!", 700);
        // Two-hex subdir with valid VICBLOB1 plus an unexpected file must NOT be pruned.
        let mut valid_vic = Vec::from(&header(b"ok-blob")[..]);
        valid_vic.extend_from_slice(b"ok-blob");
        write_scope_file(&bad_hex.join("ab"), "0123456789abcdef0123456789abcd", &valid_vic, 800);
        write_scope_file(&bad_hex.join("ab"), "user-secret.txt", b"keep", 800);
        // Pure legacy VICBLOB1 scope IS owned and prunable.
        write_scope_file(&good_legacy.join("ab"), "0123456789abcdef0123456789abcd", &valid_vic, 900);
        // Legacy scope held open via shared lease lock on blobs.lock must be skipped.
        write_scope_file(&legacy_locked.join("cd"), "0123456789abcdef0123456789abcd", &valid_vic, 1000);
        let legacy_lease = acquire_legacy_scope_lock(&legacy_locked).expect("legacy shared lock");
        // Keep `prior` strictly newer than `legacy_locked` after creating `blobs.lock`.
        let prior_file = fs::OpenOptions::new().write(true).open(prior.join("blobs.data")).unwrap();
        let _ = prior_file.set_modified(SystemTime::now() + Duration::from_secs(60));
        drop(prior_file);

        let stats = prune_stale_native_scopes(&root, &active, id_active, KEEP_PRIOR_DRIVER_SCOPES);
        assert_eq!(stats.pruned_scopes, 1);
        assert_eq!(stats.skipped_locked, 1);
        assert_eq!(stats.freed_bytes, valid_vic.len() as u64);
        assert!(lock_only.is_dir());
        assert!(bogus_magic.is_dir());
        assert!(bad_hex.is_dir());
        assert!(bad_hex.join("ab").join("user-secret.txt").is_file());
        assert!(!good_legacy.exists());
        assert!(legacy_locked.is_dir());

        drop(legacy_lease);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn skips_scope_with_arbitrary_tmp_file_and_legacy_open_disables_disk_writes_when_lease_denied() {
        let root = temp_root("tmp-and-lease");
        let id_active = WindowsIdentity { adapter: [0x88; 32], driver: 400, pix: false };
        let id_prior = WindowsIdentity { adapter: [0x88; 32], driver: 300, pix: false };
        let id_notes_tmp = WindowsIdentity { adapter: [0x88; 32], driver: 200, pix: false };
        let id_legacy_denied = WindowsIdentity { adapter: [0x88; 32], driver: 150, pix: false };

        let active = scope_dir(&root, id_active);
        let prior = scope_dir(&root, id_prior);
        let notes_tmp = scope_dir(&root, id_notes_tmp);
        let legacy_denied = scope_dir(&root, id_legacy_denied);

        write_pack_data(&active, 100, 10);
        write_pack_data(&prior, 100, 60);
        write_pack_data(&notes_tmp, 200, 600);
        // Arbitrary `blobs.notes.tmp` is NOT an emitted PackfileStore temp name; must skip.
        write_scope_file(&notes_tmp, "blobs.notes.tmp", b"user notes", 600);

        // Underscore shard staging name (not allowed by PackfileShardWriter) must skip.
        let id_underscore_shard = WindowsIdentity { adapter: [0x88; 32], driver: 190, pix: false };
        let underscore_shard = scope_dir(&root, id_underscore_shard);
        write_pack_data(&underscore_shard, 200, 650);
        write_scope_file(&underscore_shard, ".creating-blobs.shard-manual_backup.tmp", b"keep", 650);

        // `.compact.incomplete` at the scope root (valid only inside `blobs-generation-<hex>`) must skip.
        let id_root_compact = WindowsIdentity { adapter: [0x88; 32], driver: 180, pix: false };
        let root_compact = scope_dir(&root, id_root_compact);
        write_pack_data(&root_compact, 200, 700);
        write_scope_file(&root_compact, ".compact.incomplete", b"", 700);

        // `.compact.incomplete` inside a verified `blobs-generation-<16-hex>` dir IS owned and prunable.
        let id_gen_compact = WindowsIdentity { adapter: [0x88; 32], driver: 170, pix: false };
        let gen_compact = scope_dir(&root, id_gen_compact);
        let gen_dir = gen_compact.join("blobs-generation-0000000000000001");
        write_pack_data(&gen_dir, 200, 750);
        write_scope_file(&gen_dir, ".compact.incomplete", b"", 750);

        let stats = prune_stale_native_scopes(&root, &active, id_active, KEEP_PRIOR_DRIVER_SCOPES);
        assert_eq!(stats.pruned_scopes, 1);
        assert!(prior.is_dir());
        assert!(notes_tmp.is_dir());
        assert!(notes_tmp.join("blobs.notes.tmp").is_file());
        assert!(underscore_shard.is_dir());
        assert!(root_compact.is_dir());
        assert!(!gen_compact.exists());

        // When `blobs.lock` is held exclusively (e.g. by another process/pruner),
        // legacy Store::open_with_packfile(..., false) must disable legacy disk
        // writes (entries == None) and fall back to in-memory retention.
        fs::create_dir_all(&legacy_denied).unwrap();
        let excl_lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(legacy_denied.join("blobs.lock"))
            .unwrap();
        excl_lock.try_lock().unwrap();

        let store = Store::open_with_packfile(&root, Scope::NativeWindows(Some(id_legacy_denied)), false);
        assert!(store.entries.is_none(), "denied legacy lease must disable disk persistence");
        assert!(store._legacy_lock.is_none());
        assert!(keep(&store, "0123456789abcdef0123456789abcdef", b"in-mem-blob", false));
        assert!(
            matches!(read(&store, "0123456789abcdef0123456789abcdef"), Found::Blob(b) if b.bytes() == b"in-mem-blob")
        );
        assert!(!legacy_denied.join("01").exists(), "denied legacy store must not write to disk");

        drop(excl_lock);
        let _ = fs::remove_dir_all(&root);
    }
}
