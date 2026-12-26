//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock, Weak};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicPtr, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

#[cfg(feature = "runtime-shader-compiler")]
pub(crate) use larp_shader::emit::sites;
#[cfg(not(feature = "runtime-shader-compiler"))]
pub(crate) mod packed_sites;
#[cfg(not(feature = "runtime-shader-compiler"))]
pub(crate) use packed_sites as sites;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Part of the title's culling chain, by its program's name (`crate::cullfirst`).
    pub(crate) cull: bool,
    /// Draws the title's shadows, by its program's name (`crate::cullfirst::shadow_container`).
    pub(crate) shadow: bool,
    pub(crate) flicker_foliage: bool,
    pub(crate) flicker_transform: bool,
    /// Its part in the stand-in for traced light, by its program's name (`crate::ambient`).
    pub(crate) lighting: crate::ambient::Parts,
    container: catalog::ContainerBytes,
    translated: OnceLock<Option<Box<Translated>>>,
    /// Pure translation without `shader_replace`, made only if D3D12 refuses a
    /// pipeline that used a shader replacement (490597c safeguard).
    unreplaced: OnceLock<Option<Box<Translated>>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Box<Translated>>>,
}

#[cfg(test)]
impl Shader {
    pub(crate) fn named_for_test(stage: &'static str, hash: &str) -> Arc<Self> {
        Arc::new(Shader {
            lighting: crate::ambient::Parts::default(),
            stage,
            hash: hash.to_owned(),
            cull: false,
            shadow: false,
            flicker_foliage: false,
            flicker_transform: false,
            container: Default::default(),
            translated: OnceLock::new(),
            unreplaced: OnceLock::new(),
            quad: OnceLock::new(),
        })
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
type ShaderRegistry = Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>>;
static SHADERS: ShaderRegistry = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the resident DXIL bytes of primary translations.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// The shared container for `bytes`.
pub(crate) fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(&SHADERS, stage, bytes, blake3::hash(bytes), || catalog::ContainerBytes::Owned(bytes.into()))
}

/// `full` was computed from these bytes. Only the first registration
/// takes ownership, regardless of whether it came from the catalog or title.
fn shader_hashed(
    registry: &ShaderRegistry,
    stage: &'static str,
    bytes: &[u8],
    full: blake3::Hash,
    container: impl FnOnce() -> catalog::ContainerBytes,
) -> Arc<Shader> {
    let mut shaders = registry.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let (flicker_foliage, flicker_transform) = if crate::flicker::enabled()
                && let Some(name) = crate::cullfirst::program_name(bytes)
            {
                let name = name.rsplit(':').next().unwrap_or(name);
                (name.starts_with("MS") && name.contains("PropFoliage"), name.starts_with("MS_VS_TransformD_"))
            } else {
                (false, false)
            };
            let hash = full.to_hex()[..16].to_owned();
            Arc::new(Shader {
                stage,
                cull: crate::cullfirst::of_container(stage, bytes) || crate::cullfirst::window_draw(&hash),
                hash,
                shadow: crate::cullfirst::shadow_container(bytes),
                flicker_foliage,
                flicker_transform,
                lighting: crate::ambient::Parts::of(stage, bytes),
                container: container(),
                translated: OnceLock::new(),
                unreplaced: OnceLock::new(),
                quad: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) dxil: Dxil,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// Whether the shader unpacks raw-view shifts from `SLOT_TABLES` (`t252`) bits 28..29:
    /// true for translated shaders and replacements listed in `packed_shifts.txt`; false for
    /// legacy replacements and `without_translation` shaders.
    pub(crate) packed_shifts: bool,
}

/// A bytecode allocation initially owned by the translation. Reloads
/// lease verified bytes without making them resident again.
#[derive(Clone, Copy)]
enum TranslationKind {
    Base,
    Quad,
}

type Cached = (
    larp_shader::emit::HostShader,
    Option<crate::shader_cache::CacheEntry>,
    Option<larp_shader_abi::pack_alias::NativeFacts>,
);

impl TranslationKind {
    fn of(quad_masked: bool) -> Self {
        if quad_masked { Self::Quad } else { Self::Base }
    }

    const fn variant_name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Quad => "quad",
        }
    }

    fn alias_variant(self) -> larp_shader_abi::pack_alias::Variant {
        match self {
            Self::Base => larp_shader_abi::pack_alias::Variant::Base,
            Self::Quad => larp_shader_abi::pack_alias::Variant::QuadMasked,
        }
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn compile(self, container: &[u8]) -> Result<larp_shader::emit::HostShader, larp_shader::ShaderError> {
        match self {
            Self::Base => larp_shader::emit::translate(container),
            Self::Quad => larp_shader::emit::translate_quad_masked(container),
        }
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn cached(self, _hash: &str, container: &[u8]) -> Result<Cached, String> {
        let (host, entry) = match self {
            Self::Base => crate::shader_cache::host_shader(container),
            Self::Quad => crate::shader_cache::host_shader_quad_masked(container),
        }?;
        Ok((host, entry, None))
    }

    #[cfg(not(feature = "runtime-shader-compiler"))]
    fn cached(self, hash: &str, container: &[u8]) -> Result<Cached, String> {
        crate::shader_cache::packed(hash, container, self.alias_variant())
    }
}

static SHADER_CACHE_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PACK_ONLY_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PACK_ONLY_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const PACK_ONLY_MISS_LOG_LIMIT: u64 = 64;

#[cfg(test)]
thread_local! {
    static TEST_PACK_ONLY_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_CACHE_READY_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn parse_shader_pack_only(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

pub(crate) fn shader_pack_only_enabled() -> bool {
    if cfg!(not(feature = "runtime-shader-compiler")) {
        return true;
    }
    #[cfg(test)]
    if let Some(ov) = TEST_PACK_ONLY_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_shader_pack_only(std::env::var("LARP_SHADER_PACK_ONLY").ok().as_deref());
        if on {
            tracing::info!(
                "LARP_SHADER_PACK_ONLY=1: runtime larp-shader translation disabled (cache-only mode)"
            );
        }
        on
    })
}

fn shader_cache_ready() -> bool {
    #[cfg(test)]
    if let Some(ov) = TEST_CACHE_READY_OVERRIDE.with(|c| c.get()) {
        return ov;
    }
    SHADER_CACHE_READY.load(Relaxed)
}

pub fn use_shader_cache_with_ready(dir: std::path::PathBuf) {
    let opens_before = larp_pipeline::cache_open_count();
    crate::shader_cache::use_shader_cache(dir);
    if larp_pipeline::cache_open_count() > opens_before {
        SHADER_CACHE_READY.store(true, Relaxed);
    }
}

pub(crate) fn pack_only_counts() -> (u64, u64) {
    (PACK_ONLY_HITS.load(Relaxed), PACK_ONLY_MISSES.load(Relaxed))
}

pub(crate) fn record_pack_only_miss(hash: &str, variant: &'static str, detail: &str) {
    let miss = PACK_ONLY_MISSES.fetch_add(1, Relaxed) + 1;
    if miss <= PACK_ONLY_MISS_LOG_LIMIT {
        tracing::warn!(
            hash,
            variant,
            miss,
            detail,
            "shader_pack_only: cache miss refused (0 runtime larp-shader calls)"
        );
    } else {
        tracing::trace!(hash, variant, miss, detail, "shader_pack_only: cache miss refused");
    }
}

pub fn log_shader_pack_only_summary() {
    if !shader_pack_only_enabled() {
        return;
    }
    let (hits, misses) = pack_only_counts();
    tracing::info!(
        hits,
        misses,
        "shader_pack_only: hits={hits} misses={misses} (0 runtime larp-shader calls)"
    );
}

static DXIL_RELOAD_FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// A weak reference to Arc<[u8]> would keep its inline byte allocation
// alive. Index a small owner instead so its last strong reference drops the
// payload independently of the table and any outstanding driver leases.
struct DxilPayload(Arc<[u8]>);

enum ResidentDxil {
    Interned(Arc<DxilPayload>),
    Plain(Arc<[u8]>),
}

impl ResidentDxil {
    fn bytes(&self) -> &Arc<[u8]> {
        match self {
            Self::Interned(payload) => &payload.0,
            Self::Plain(bytes) => bytes,
        }
    }

    fn last_owner(&self) -> bool {
        Arc::strong_count(self.bytes()) == 1
            && match self {
                Self::Interned(payload) => Arc::strong_count(payload) == 1,
                Self::Plain(_) => true,
            }
    }
}

#[derive(Default)]
struct DxilShard {
    entries: HashMap<[u8; 32], Vec<Weak<DxilPayload>>>,
    insertions: u64,
}

struct DxilInterner([Mutex<DxilShard>; 16]);

impl DxilInterner {
    fn new() -> Self {
        Self(std::array::from_fn(|_| Mutex::new(DxilShard::default())))
    }

    fn shard(&self, digest: &blake3::Hash) -> &Mutex<DxilShard> {
        &self.0[usize::from(digest.as_bytes()[0]) % self.0.len()]
    }

    fn intern(&self, bytes: &[u8], digest: blake3::Hash) -> Arc<DxilPayload> {
        let shard = self.shard(&digest);
        let key = digest.as_bytes();
        let mut new = None;
        loop {
            let (insertions, first, collisions) = {
                let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
                let mut first = None;
                let mut collisions = Vec::new();
                if let Some(bucket) = shard.entries.get_mut(key) {
                    bucket.retain(|weak| {
                        let Some(candidate) = weak.upgrade() else { return false };
                        if first.is_none() {
                            first = Some(candidate);
                        } else {
                            collisions.push(candidate);
                        }
                        true
                    });
                }
                (shard.insertions, first, collisions)
            };
            // Compare bytes outside the shard lock, including on hash collisions.
            for candidate in first.into_iter().chain(collisions) {
                if candidate.0.as_ref() == bytes {
                    return candidate;
                }
            }
            let payload = new.get_or_insert_with(|| Arc::new(DxilPayload(Arc::from(bytes))));
            let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
            if shard.insertions == insertions {
                shard.entries.entry(*key).or_default().push(Arc::downgrade(payload));
                shard.insertions += 1;
                return payload.clone();
            }
            // Another insertion raced the comparison. Recheck before publishing.
        }
    }

    fn prune(&self) {
        for shard in &self.0 {
            shard.lock().unwrap_or_else(|e| e.into_inner()).entries.retain(|_, bucket| {
                bucket.retain(|weak| weak.strong_count() != 0);
                !bucket.is_empty()
            });
        }
    }
}

static DXIL_INTERNER: LazyLock<DxilInterner> = LazyLock::new(DxilInterner::new);

#[derive(Default)]
pub(crate) struct Dxil {
    bytes: Mutex<Option<ResidentDxil>>,
    entry: Option<crate::shader_cache::CacheEntry>,
    digest: Option<blake3::Hash>,
    recipe: Option<TranslationKind>,
    primary: bool,
}

enum Eviction {
    Ineligible,
    Unverified,
    Evicted { owned_bytes: usize, freed_bytes: usize },
}

impl Dxil {
    pub(crate) fn seal(&mut self, bytes: Vec<u8>, pinned: bool) {
        if pinned || bytes.is_empty() {
            self.entry = None;
        }
        let resident = if bytes.is_empty() {
            self.digest = None;
            ResidentDxil::Plain(bytes.into())
        } else {
            let digest = blake3::hash(&bytes);
            self.digest = self.entry.as_ref().map(|_| digest);
            ResidentDxil::Interned(DXIL_INTERNER.intern(&bytes, digest))
        };
        *self.bytes.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(resident);
    }

    fn seal_replacement(&mut self, bytes: Arc<[u8]>) {
        self.entry = None;
        self.digest = None;
        *self.bytes.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(ResidentDxil::Plain(bytes));
    }

    fn verified_reload(&self) -> Option<Arc<[u8]>> {
        let bytes = self.entry.as_ref()?.read_dxil()?;
        (Some(blake3::hash(&bytes)) == self.digest).then(|| bytes.into())
    }

    fn lease_with(&self, recover: impl FnOnce() -> Option<Vec<u8>>) -> Option<Arc<[u8]>> {
        let mut state = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = &*state {
            return Some(bytes.bytes().clone());
        }
        if let Some(bytes) = self.verified_reload() {
            return Some(bytes);
        }
        // A failed lookup can be a delete, a torn file, or a different record
        // written by another process. Coalesce recovery on this slot only.
        let failures = DXIL_RELOAD_FAILURES.fetch_add(1, Relaxed);
        let bytes = recover().map(Arc::<[u8]>::from);
        if failures == 0 {
            tracing::warn!(recovered = bytes.is_some(), "shader: DXIL cache reload failed, retried translation");
        }
        if let Some(bytes) = &bytes {
            if self.primary {
                KEPT[3].fetch_add(bytes.len() as u64, Relaxed);
            }
            *state = Some(ResidentDxil::Plain(bytes.clone()));
        }
        bytes
    }

    #[cfg(test)]
    pub(crate) fn lease(&self) -> Option<Arc<[u8]>> {
        self.lease_with(|| None)
    }

    #[cfg(test)]
    pub(crate) fn test_with_entry(entry: crate::shader_cache::CacheEntry, bytes: Vec<u8>) -> Self {
        let mut slot = Self { entry: Some(entry), ..Default::default() };
        slot.seal(bytes, false);
        slot
    }

    #[cfg(test)]
    pub(crate) fn test_evict(&self) -> usize {
        match self.evict() {
            Eviction::Evicted { freed_bytes, .. } => freed_bytes,
            _ => panic!("verified entry was not evicted"),
        }
    }

    fn evict(&self) -> Eviction {
        if self.entry.is_none() || self.bytes.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            return Eviction::Ineligible;
        }
        // Do not fault in a cache record under any shader-table or queue lock.
        if self.verified_reload().is_none() {
            return Eviction::Unverified;
        }
        let mut state = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        let Some(resident) = state.take() else { return Eviction::Ineligible };
        let owned_bytes = resident.bytes().len();
        let freed_bytes = if resident.last_owner() { owned_bytes } else { 0 };
        drop(state);
        drop(resident);
        Eviction::Evicted { owned_bytes, freed_bytes }
    }
}

impl Translated {
    fn seal_dxil(&mut self, empty_container: bool) {
        self.dxil.seal(std::mem::take(&mut self.host.dxil), self.replaced || empty_container || !shed_dxil_enabled());
    }

    pub(crate) fn dxil_bytes(&self, shader: &Shader) -> Option<Arc<[u8]>> {
        self.dxil.lease_with(|| {
            if shader_pack_only_enabled() {
                let variant = self.dxil.recipe.map_or("unknown", TranslationKind::variant_name);
                record_pack_only_miss(&shader.hash, variant, "dxil_reload_failed");
                return None;
            }
            #[cfg(feature = "runtime-shader-compiler")]
            {
                let mut fresh = self.dxil.recipe?.compile(&shader.container).ok()?;
                let bytes = std::mem::take(&mut fresh.dxil);
                if fresh != self.host || bytes.is_empty() {
                    tracing::error!(stage = shader.stage, hash = %shader.hash, "shader: DXIL recovery changed pipeline bindings");
                    return None;
                }
                Some(bytes)
            }
            #[cfg(not(feature = "runtime-shader-compiler"))]
            {
                let _ = shader;
                None
            }
        })
    }
}

/// Root-budget translations made under explicit TLS overrides stay resident.
type RootBudgetShaders = Mutex<HashMap<[u8; 32], Option<Arc<Translated>>>>;
static WITHOUT_ULDC: OnceLock<RootBudgetShaders> = OnceLock::new();
/// Pure-native zero-GS `TOPO(19)` (`rect_list_ms` / `rect_expand_vs`) shader cache.
#[cfg(feature = "runtime-shader-compiler")]
static RECT_VARIANTS: OnceLock<RootBudgetShaders> = OnceLock::new();

#[cfg(test)]
fn parse_shed_dxil(value: Option<&str>, ram_gib: Option<u64>) -> bool {
    parse_shed_dxil_with_low_memory(value, None, ram_gib)
}

fn parse_shed_dxil_with_low_memory(value: Option<&str>, low_memory: Option<&str>, ram_gib: Option<u64>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "yes" | "true") => true,
        Some("0" | "off" | "no" | "false") => false,
        _ => match low_memory.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "yes" | "true") => true,
            Some("0" | "off" | "no" | "false") => false,
            _ => ram_gib.is_some_and(|ram| ram <= 24),
        },
    }
}

fn shed_dxil_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_shed_dxil_with_low_memory(
            std::env::var("LARP_SHED_DXIL").ok().as_deref(),
            std::env::var("LARP_LOW_MEMORY").ok().as_deref(),
            make::total_ram_gib(),
        )
    })
}

fn start_post_warmup() {
    let shed = shed_dxil_enabled();
    let name = if shed { "larp-shed-dxil" } else { "larp-post-warmup" };
    let spawned = std::thread::Builder::new().name(name.into()).spawn(move || {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
        // SAFETY: priority hint on this background thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
        if shed {
            shed_dxil();
        }
        larp_core::ram_hooks::run_post_warmup_once();
    });
    if let Err(error) = spawned {
        tracing::warn!(%error, "pipelines: could not start the post-warmup worker");
    }
}

fn shed_dxil() {
    if !shed_dxil_enabled() {
        return;
    }
    let shaders: Vec<_> = SHADERS.lock().unwrap_or_else(|e| e.into_inner())
        .iter().flat_map(|map| map.values().cloned()).collect();
    let specialized: Vec<_> = WITHOUT_ULDC.get().map(|cache| {
        cache.lock().unwrap_or_else(|e| e.into_inner()).values().flatten().cloned().collect()
    }).unwrap_or_default();

    let mut eligible = 0;
    let mut skipped = 0;
    let mut evicted = 0;
    let mut freed_bytes = 0;
    let mut inspect = |shader: &Translated, primary| {
        match shader.dxil.evict() {
            Eviction::Ineligible => skipped += 1,
            Eviction::Unverified => {
                eligible += 1;
                skipped += 1;
            }
            Eviction::Evicted { owned_bytes, freed_bytes: freed } => {
                eligible += 1;
                evicted += 1;
                freed_bytes += freed;
                if primary {
                    KEPT[3].fetch_sub(owned_bytes as u64, Relaxed);
                }
            }
        }
    };
    for shader in &shaders {
        if let Some(Some(translated)) = shader.translated.get() {
            inspect(translated, true);
        }
        for cell in [&shader.unreplaced, &shader.quad] {
            if let Some(Some(translated)) = cell.get() {
                inspect(translated, false);
            }
        }
    }
    for shader in &specialized {
        inspect(shader, false);
    }
    DXIL_INTERNER.prune();
    tracing::info!(eligible, skipped, evicted, freed_bytes, reload_failures = DXIL_RELOAD_FAILURES.load(Relaxed), "pipelines: shed translated DXIL");
}

impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        timed(
            &self.translated,
            || {
                let _ = cs_canon::cs_bank0();
                let zone = larp_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                let active = crate::shader_replace::has_active_replacement(&self.hash, self.stage);
                let save = std::env::var_os("LARP_SHADER_SAVE");
                let mut done = if active && save.is_none() && let Some(t) = self.direct_replacement() {
                    Ok(t)
                } else if active {
                    larp_shader::emit::with_cs_bank0(larp_shader::emit::CsBank0::default(), || {
                        larp_shader::emit::with_uldc_cs_s3_only(false, || larp_shader::emit::with_uldc_cs_s2_only(false, || {
                            larp_shader::emit::with_flat_table_uldc(false, || larp_shader::emit::with_promo_cbv_uldc(false, || larp_shader::emit::with_cs_single_root(false, || translate_with_overrides(&self.hash, &self.container, false))))
                        }))
                    })
                } else {
                    translate(&self.hash, &self.container, false)
                };
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(e) = &done
                    && let Some(t) = untranslated(&self.container, &self.hash, self.stage)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    without = true;
                }
                // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = save {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) if t.replaced => {} // Already validated and installed from the sidecars.
                    Ok(t) => {
                        if self.stage == "pixel" && crate::tonemap::wanted() {
                            crate::tonemap::note_translation(&self.hash, &t.host.dxil);
                        }
                        let applied = crate::shader_replace::apply_with_meta(&self.hash, self.stage, &mut t.host);
                        if let Some(applied) = applied {
                            t.replaced = true;
                            t.packed_shifts = !without && applied.packed_shifts;
                            t.dxil.seal_replacement(applied.bytes);
                        } else {
                            t.replaced = false;
                            t.packed_shifts = !without;
                            if without {
                                done = Err("it does not translate, and its replacement was refused".to_owned());
                            }
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &mut done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let len = t.dxil.bytes.get_mut().unwrap_or_else(|e| e.into_inner())
                        .as_ref().map_or(t.host.dxil.len(), |resident| resident.bytes().len());
                    KEPT[3].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                #[cfg(feature = "runtime-shader-compiler")]
                if let Some(e) = larp_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = larp_shader::emit::live_quad_kills(&self.container);
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in larp_shader::emit::lane_reads(&self.container).into_iter().enumerate() {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok().map(|mut t| {
                    t.dxil.primary = true;
                    if !t.replaced {
                        t.seal_dxil(self.container.is_empty());
                    }
                    Box::new(t)
                })
            },
        )
        .map(Box::as_ref)
    }

    /// Only a fully declared replacement can avoid the translator. Probe the
    /// heap first, as in translate(), so both paths select the same variant.
    /// Any refusal falls back to normal translation, including the cache.
    fn direct_replacement(&self) -> Option<Translated> {
        crate::descriptor::host::probe_view_limit();
        if !crate::shader_replace::has_independent_interface(&self.hash, self.stage) {
            return None;
        }
        let mut t = untranslated(&self.container, &self.hash, self.stage)?;
        let applied = crate::shader_replace::apply_with_meta(&self.hash, self.stage, &mut t.host)?;
        t.dxil.seal_replacement(applied.bytes);
        t.replaced = true;
        t.packed_shifts = false;
        Some(t)
    }

    /// Pure translation of the console container without `shader_replace`,
    /// used only as a fallback if D3D12 refuses a pipeline built with a
    /// replaced shader (e.g. an incompatible/stale replacement pack).
    pub(crate) fn unreplaced_translated(&self) -> Option<&Translated> {
        timed(&self.unreplaced, || {
            if self.container.is_empty() {
                return None;
            }
            let zone = larp_tracy::zone!("shader translation (unreplaced fallback)", "{} {}", self.stage, self.hash);
            let done = translate(&self.hash, &self.container, false);
            drop(zone);
            match done {
                Ok(mut t) => {
                    t.seal_dxil(false);
                    Some(Box::new(t))
                },
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: unreplaced fallback does not translate"
                    );
                    None
                }
            }
        }).map(Box::as_ref)
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`). For a replaced pixel
    /// program, normal unmasked draws keep the fast HLSL replacement while
    /// quad-masked draws (such as stippled LOD cross-fades) translate the
    /// original console program with the quad mask intact. None for other
    /// stages or for a program that does not translate. Each failure is said once.
    /// Re-translates this shader with `W11-FLAT-TABLE-ULDC` and/or `W11-PROMO-CBV-ULDC`
    /// disabled for the exact 64-DWORD root-signature fallback guard in `pipeline::host`.
    pub(crate) fn translated_without_uldc_cache_key(
        hash: &str,
        quad: bool,
        drop_flat: bool,
        drop_promo: bool,
        preserve_stage_defaults: bool,
    ) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"larp-no-uldc-epoch2-v1");
        h.update(hash.as_bytes());
        h.update(&[
            u8::from(quad),
            u8::from(drop_flat),
            u8::from(drop_promo),
            u8::from(preserve_stage_defaults),
        ]);
        *h.finalize().as_bytes()
    }

    pub(crate) fn translated_without_uldc(
        &self,
        quad: bool,
        drop_flat: bool,
        drop_promo: bool,
        preserve_stage_defaults: bool,
    ) -> Option<Arc<Translated>> {
        if shader_pack_only_enabled() {
            record_pack_only_miss(&self.hash, "no_uldc", "uldc_fallback_disabled");
            return None;
        }
        let key = Self::translated_without_uldc_cache_key(
            &self.hash,
            quad,
            drop_flat,
            drop_promo,
            preserve_stage_defaults,
        );
        let map = WITHOUT_ULDC.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(cached) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return cached.clone();
        }
        let made = if preserve_stage_defaults {
            // Leaving a mode alone keeps its stage-specific default, including
            // graphics S3 when the W11 compute-bank setting is disabled.
            let run = || {
                if drop_promo {
                    larp_shader::emit::with_promo_cbv_uldc(false, || translate_with_overrides(&self.hash, &self.container, quad))
                } else {
                    translate_with_overrides(&self.hash, &self.container, quad)
                }
            };
            if drop_flat {
                larp_shader::emit::with_flat_table_uldc(false, run)
            } else {
                run()
            }
        } else {
            // Exact `691ab69` fallback behavior when `LARP_W42_PS_ULDC_PRESERVE` is off.
            let flat = !drop_flat && larp_shader::emit::flat_table_uldc_enabled();
            let promo = !drop_promo && larp_shader::emit::promo_cbv_uldc_enabled();
            larp_shader::emit::with_flat_table_uldc(flat, || {
                larp_shader::emit::with_promo_cbv_uldc(promo, || translate_with_overrides(&self.hash, &self.container, quad))
            })
        }
        .ok()
        .map(|mut t| {
            t.seal_dxil(self.container.is_empty());
            Arc::new(t)
        });
        map.lock().unwrap_or_else(|e| e.into_inner()).insert(key, made.clone());
        made
    }

    #[cfg(feature = "runtime-shader-compiler")]
    pub(crate) fn translated_rect_cache_key(
        hash: &str,
        mode: larp_shader::emit::RectTransform,
        ps_cache_hash: u64,
    ) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"larp-zero-gs-rect-v1");
        h.update(hash.as_bytes());
        h.update(&[match mode {
            larp_shader::emit::RectTransform::MeshShader => 1,
            larp_shader::emit::RectTransform::ExpandTriangles => 2,
        }]);
        h.update(&ps_cache_hash.to_le_bytes());
        *h.finalize().as_bytes()
    }

    #[cfg(feature = "runtime-shader-compiler")]
    pub(crate) fn translated_rect(
        &self,
        ps_dxil: Option<&[u8]>,
        mode: larp_shader::emit::RectTransform,
    ) -> Option<Arc<Translated>> {
        if self.stage != "vertex" || self.container.is_empty() {
            return None;
        }
        let ps_info = larp_shader::emit::inspect_ps_for_rect(ps_dxil).ok()?;
        let key = Self::translated_rect_cache_key(&self.hash, mode, ps_info.cache_hash());
        let map = RECT_VARIANTS.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(cached) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return cached.clone();
        }
        let made = (|| -> Option<Arc<Translated>> {
            use larp_shader::{Container, FourCC};
            let c = Container::parse(&self.container).ok()?;
            let dxil_part = c.part(FourCC::DXIL)?;
            let programs = larp_shader::native_programs(dxil_part.data).ok()?;
            let host = larp_shader::emit::translate_rect_list(&self.container, ps_dxil, mode).ok()?;
            let mut t = native_half(host, programs, None);
            t.seal_dxil(true);
            Some(Arc::new(t))
        })();
        map.lock().unwrap_or_else(|e| e.into_inner()).insert(key, made.clone());
        made
    }

    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" || self.container.is_empty() {
                    return None;
                }
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&self.hash, &self.container, true);
                drop(zone);
                match done {
                    Ok(mut t) => {
                        let first = depth_first(&self.container);
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        t.seal_dxil(false);
                        Some(Box::new(t))
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        ).map(Box::as_ref)
    }

    pub(crate) fn rect_expanded_translated(
        &self,
    ) -> Option<(Arc<Translated>, larp_shader::emit::RectVsPlan)> {
        if self.stage != "vertex" || self.container.is_empty() {
            return None;
        }
        static CACHE: OnceLock<
            Mutex<HashMap<String, Option<(Arc<Translated>, larp_shader::emit::RectVsPlan)>>>,
        > = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&self.hash).cloned() {
            return hit;
        }
        if shader_pack_only_enabled() {
            if !shader_cache_ready() {
                record_pack_only_miss(&self.hash, "rect_expanded", "cache_uninitialized");
                return None;
            }
            let packed = match crate::shader_cache::packed_rect_expanded(&self.container) {
                Some(entry) => {
                    PACK_ONLY_HITS.fetch_add(1, Relaxed);
                    entry
                }
                None => {
                    record_pack_only_miss(&self.hash, "rect_expanded", "helper_shader_not_in_the_pack");
                    return None;
                }
            };
            let val = packed.and_then(|(host, plan, facts)| {
                self.finish_rect_expanded(host, plan, Some(facts))
            });
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            return guard.entry(self.hash.clone()).or_insert_with(|| val.clone()).clone();
        }
        let val = if let Some(packed) = crate::shader_cache::packed_rect_expanded(&self.container) {
            packed.and_then(|(host, plan, facts)| self.finish_rect_expanded(host, plan, Some(facts)))
        } else {
            self.rect_expanded_made()
        };
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(self.hash.clone())
            .or_insert_with(|| val.clone())
            .clone()
    }

    fn finish_rect_expanded(
        &self,
        host: larp_shader::emit::HostShader,
        plan: larp_shader::emit::RectVsPlan,
        facts: Option<larp_shader_abi::pack_alias::NativeFacts>,
    ) -> Option<(Arc<Translated>, larp_shader::emit::RectVsPlan)> {
        if plan == larp_shader::emit::RectVsPlan::FallbackGs {
            return None;
        }
        let c = larp_shader::Container::parse(&self.container).ok()?;
        let programs = match c.part(larp_shader::FourCC::DXIL) {
            Some(part) => larp_shader::native_programs(part.data).ok()?,
            None => Vec::new(),
        };
        #[cfg(not(feature = "runtime-shader-compiler"))]
        if let Some(facts) = facts {
            sites::note(&self.hash, facts);
        }
        let mut t = native_half(host, programs, facts);
        t.seal_dxil(false);
        Some((Arc::new(t), plan))
    }

    #[cfg(feature = "runtime-shader-compiler")]
    fn rect_expanded_made(&self) -> Option<(Arc<Translated>, larp_shader::emit::RectVsPlan)> {
        crate::descriptor::host::probe_view_limit();
        let c = larp_shader::Container::parse(&self.container).ok()?;
        let programs = match c.part(larp_shader::FourCC::DXIL) {
            Some(part) => larp_shader::native_programs(part.data).ok()?,
            None => Vec::new(),
        };
        let (host, plan) = larp_shader::emit::translate_rect_expanded(&self.container).ok()?;
        let facts = native_facts(&self.hash, &programs);
        crate::shader_cache::note_rect_expanded(
            &self.container,
            plan,
            (plan != larp_shader::emit::RectVsPlan::FallbackGs).then_some(&host),
            facts,
        );
        self.finish_rect_expanded(host, plan, Some(facts))
    }

    #[cfg(not(feature = "runtime-shader-compiler"))]
    fn rect_expanded_made(&self) -> Option<(Arc<Translated>, larp_shader::emit::RectVsPlan)> {
        None
    }

}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
#[inline]
fn timed<T>(cell: &OnceLock<Option<T>>, init: impl FnOnce() -> Option<T>) -> Option<&T> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    timed_init(cell, init)
}

#[cold]
#[inline(never)]
fn timed_init<T>(cell: &OnceLock<Option<T>>, init: impl FnOnce() -> Option<T>) -> Option<&T> {
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`larp_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    pixel_controls(container)
        .iter()
        .any(|control| control & 1 << 12 != 0 && control & (0b111 | 1 << 8) == 0)
}

fn pixel_controls(container: &[u8]) -> Vec<u32> {
    use larp_shader::{Container, FourCC, HwStage, native::StageIo};
    let programs = Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
        .unwrap_or_default();
    let control = |p: &larp_shader::NativeProgram| match (p.stage, &p.io) {
        (HwStage::Ps, StageIo::Ps { db_shader_control, .. }) => Some(*db_shader_control),
        _ => None,
    };
    programs.iter().filter_map(control).collect()
}

/// Whether the pixel program of `container` writes memory, by the depth control bits that make
/// the console run it where nothing would be drawn; `None` if it has no readable program.
pub fn pixel_writes_memory(container: &[u8]) -> Option<bool> {
    writes_memory(&pixel_controls(container))
}

fn writes_memory(controls: &[u32]) -> Option<bool> {
    const EXEC_ON_HIER_FAIL: u32 = 1 << 9;
    const EXEC_ON_NOOP: u32 = 1 << 10;
    let runs_unseen = |control: &u32| control & (EXEC_ON_HIER_FAIL | EXEC_ON_NOOP) != 0;
    (!controls.is_empty()).then(|| controls.iter().any(runs_unseen))
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing.
#[cfg(feature = "runtime-shader-compiler")]
fn quad_mask_made(first: &str, first_dxil: &[u8]) -> Option<larp_shader::emit::HostShader> {
    match larp_shader::emit::quad_mask_ps(first_dxil) {
        Ok(host) => {
            crate::shader_cache::note_helper_shader(crate::shader_cache::Helper::QuadMaskPs, &[Some(first_dxil)], &host);
            Some(host)
        }
        Err(e) => {
            tracing::warn!(first = %first, error = %e, "quad mask variant: no pixel stage made");
            None
        }
    }
}

#[cfg(not(feature = "runtime-shader-compiler"))]
fn quad_mask_made(first: &str, first_dxil: &[u8]) -> Option<larp_shader::emit::HostShader> {
    let helper = crate::shader_cache::Helper::QuadMaskPs;
    let packed = crate::shader_cache::packed_helper_shader(helper, &[Some(first_dxil)]);
    if packed.is_none() {
        record_pack_only_miss(first, helper.name(), "helper_shader_not_in_the_pack");
    }
    packed
}

pub(crate) fn quad_mask_stage(first: &Shader) -> Option<Arc<Shader>> {
    let host = quad_mask_made(&first.hash, &first.translated()?.dxil_bytes(first)?)?;
    let translated = OnceLock::new();
    let mut shader = Translated {
        host,
        dxil: Dxil::default(),
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        packed_shifts: true,
    };
    shader.seal_dxil(true);
    let _ = translated.set(Some(Box::new(shader)));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask", first.hash),
        cull: first.cull,
        shadow: first.shadow,
        flicker_foliage: false,
        flicker_transform: false,
        lighting: crate::ambient::Parts::default(),
        container: catalog::ContainerBytes::default(),
        translated,
        unreplaced: OnceLock::new(),
        quad: OnceLock::new(),
    }))
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(container: &[u8], hash: &str, stage: &str) -> Option<Translated> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    use larp_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs, None))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`).
fn translate(hash: &str, container: &[u8], quad_masked: bool) -> Result<Translated, String> {
    translate_for(hash, container, TranslationKind::of(quad_masked), false)
}

fn translate_with_overrides(hash: &str, container: &[u8], quad_masked: bool) -> Result<Translated, String> {
    translate_for(hash, container, TranslationKind::of(quad_masked), true)
}

fn translate_for(hash: &str, container: &[u8], kind: TranslationKind, overrides: bool) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let (host, entry, facts) = if shader_pack_only_enabled() {
        if !shader_cache_ready() {
            record_pack_only_miss(hash, kind.variant_name(), "cache_uninitialized");
            return Err("shader_pack_only: shader cache not initialized".to_owned());
        }
        let (res, _refused) = larp_pipeline::with_no_convert(|| kind.cached(hash, container));
        match res {
            Ok(pair) => {
                PACK_ONLY_HITS.fetch_add(1, Relaxed);
                pair
            }
            Err(e) => {
                record_pack_only_miss(hash, kind.variant_name(), &e);
                return Err(e);
            }
        }
    } else {
        translated_here(hash, container, kind, overrides)?
    };
    #[cfg(feature = "runtime-shader-compiler")]
    if !overrides && let Some(entry) = &entry {
        crate::shader_cache::note_alias(container, kind.alias_variant(), entry, || native_facts(hash, &programs));
    }
    #[cfg(not(feature = "runtime-shader-compiler"))]
    if let Some(facts) = facts {
        sites::note(hash, facts);
    }
    let mut translated = native_half(host, programs, facts);
    translated.dxil.entry = if overrides { None } else { entry };
    translated.dxil.recipe = Some(kind);
    Ok(translated)
}

#[cfg(feature = "runtime-shader-compiler")]
fn translated_here(hash: &str, container: &[u8], kind: TranslationKind, overrides: bool) -> Result<Cached, String> {
    if overrides && shed_dxil_enabled() {
        Ok((kind.compile(container).map_err(|e| e.to_string())?, None, None))
    } else {
        kind.cached(hash, container)
    }
}

#[cfg(not(feature = "runtime-shader-compiler"))]
fn translated_here(hash: &str, _container: &[u8], kind: TranslationKind, _overrides: bool) -> Result<Cached, String> {
    record_pack_only_miss(hash, kind.variant_name(), "no_runtime_shader_compiler");
    Err("shader pack-only: this build has no runtime shader compiler".to_owned())
}

#[cfg(feature = "runtime-shader-compiler")]
fn store_facts(programs: &[larp_shader::NativeProgram]) -> [bool; 3] {
    [
        programs.is_empty() || programs.iter().any(stores),
        programs.is_empty() || programs.iter().any(stores_by_address),
        programs.is_empty() || programs.iter().any(stores_images),
    ]
}

#[cfg(not(feature = "runtime-shader-compiler"))]
fn store_facts(_programs: &[larp_shader::NativeProgram]) -> [bool; 3] {
    [true; 3]
}

#[cfg(feature = "runtime-shader-compiler")]
fn native_facts(hash: &str, programs: &[larp_shader::NativeProgram]) -> larp_shader_abi::pack_alias::NativeFacts {
    let [stores, stores_by_address, stores_images] = store_facts(programs);
    let hash = u64::from_str_radix(hash, 16).ok();
    larp_shader_abi::pack_alias::NativeFacts {
        stores,
        stores_by_address,
        stores_images,
        rt_listed: hash.is_some_and(sites::listed),
        rt_heap_views: hash.is_some_and(sites::heap_views),
    }
}

fn native_half(
    host: larp_shader::emit::HostShader,
    programs: Vec<larp_shader::NativeProgram>,
    facts: Option<larp_shader_abi::pack_alias::NativeFacts>,
) -> Translated {
    use larp_shader::HwStage;
    let [stores, stores_by_address, stores_images] = match facts {
        Some(facts) => [facts.stores, facts.stores_by_address, facts.stores_images],
        None => store_facts(&programs),
    };
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated { host, dxil: Dxil::default(), used, stores, stores_by_address, stores_images, threads, replaced: false, packed_shifts: true }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use larp_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| larp_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(feature = "runtime-shader-compiler")]
fn stores(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to a texture through unordered
/// access: an image store or atomic, or code that does not decode. With
/// [`stores`] these are all of a program's unordered-access writes.
#[cfg(feature = "runtime-shader-compiler")]
fn stores_images(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Mimg) && i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
    })
}

/// Whether a console program can store through a raw address (title
/// memory by address, `memory.rs`): a flat, global or scalar-memory store
/// or atomic, or code that is not all known. A program that reads by
/// address and stores only through its views writes no copy of title
/// memory by address.
#[cfg(feature = "runtime-shader-compiler")]
fn stores_by_address(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
            }
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// The settled pipeline inside `host` once a caller has run first-use bookkeeping.
    settled: AtomicPtr<host::HostPipeline>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// Lazy `RectMode::GeometryShader` fallback for indexed or misaligned `TOPO(19)` draws.
    rect_gs: OnceLock<Box<host::HostPipeline>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
    /// One of its shaders is in `LARP_SKIP_PIPELINES` ([`skipped_shader`]),
    /// decided once at creation rather than scanning on every draw/dispatch.
    skipped: bool,
    /// Preclassified at creation: one of its shaders is a menu-toggleable heatwave pass.
    heatwave: bool,
    /// Runtime Depth of Field toggle action (`crate::dof`, #108). Purely runtime;
    /// never affects shader cache keys, PSO blob keys, or `LARP_SKIP_PIPELINES`.
    dof_action: crate::dof::Action,
    distant: Option<u8>,
}

/// Ready `CS_SkipComposite` (`0e0a8a266fe79a4a`) pending pipeline registered at
/// creation so `CS_Composite` can substitute it live when DoF is disabled (#108).
static DOF_SKIP_COMPOSITE: OnceLock<Arc<make::Pending>> = OnceLock::new();
pub(crate) const DISTANT_CURRENT_PROGRAMS: [u64; 2] = [0xa1b2_0bc4_7e3c_9597, 0xe8c9_6235_8d86_2e3f];
static DISTANT_CURRENT: [OnceLock<Arc<make::Pending>>; 2] = [const { OnceLock::new() }; 2];
static DISTANT_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_distant_full(enabled: bool) {
    DISTANT_FULL.store(enabled, Ordering::Release);
}

pub fn distant_full_enabled() -> bool {
    DISTANT_FULL.load(Ordering::Acquire)
}

fn wants_distant_current() -> bool {
    distant_full_enabled() && crate::upscaler::control::rr_denoising()
}

const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
/// Thread builder configured with the same stack size policy as pipeline
/// worker threads (translator threads may compile a pipeline on demand).
pub(crate) fn worker_builder() -> std::thread::Builder {
    let mut builder = std::thread::Builder::new();
    if let Some(stack) = make::worker_stack() {
        builder = builder.stack_size(stack);
    }
    builder
}

pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.load(std::sync::atomic::Ordering::Relaxed)
        || p.bound.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if !crate::dof::enabled() && p.dof_action == crate::dof::Action::SubstituteSkipComposite {
        if let Some(sub) = DOF_SKIP_COMPOSITE.get().and_then(|pending| make::ready(pending)) {
            return Some(sub);
        }
    }
    if let Some(index) = p.distant
        && wants_distant_current()
        && let Some(pending) = DISTANT_CURRENT[index as usize].get()
        && let Some(current) = pending.finished()
        && DISTANT_CURRENT.iter().all(|sibling| sibling.get().and_then(|p| p.finished()).is_some())
    {
        return Some(current);
    }
    let settled = p.settled.load(Ordering::Acquire);
    if !settled.is_null() {
        make::note_pointer_hit();
        // SAFETY: the pointer borrows from p.host's OnceLock, which is never cleared.
        return Some(unsafe { &*settled });
    }
    let made = make::ready(&p.host);
    if crate::perf_flags::pipeline_ready_fast()
        && let Some(host) = made
    {
        p.settled.store(std::ptr::from_ref(host).cast_mut(), Ordering::Release);
    }
    made
}

/// Stable pipeline key and first shader hash for an indirect-drop report.
pub(crate) fn indirect_drop_identity(this: This) -> (Option<u128>, Option<u64>) {
    if this.is_null() {
        return (None, None);
    }
    let p = pipeline(this);
    (
        u128::from_str_radix(p.host.key(), 16).ok(),
        p.shaders.first().and_then(|s| u64::from_str_radix(&s.hash, 16).ok()),
    )
}

/// The hash of the first program of a pipeline the title holds.
///
/// # Safety
/// `title_pipeline` is null or a live pipeline of this device.
pub unsafe fn title_program(title_pipeline: usize) -> Option<u64> {
    indirect_drop_identity(title_pipeline as This).1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineState {
    Ready,
    Making,
    Failed,
}

/// # Safety
/// `title_pipeline` is null or a live pipeline of this device.
pub unsafe fn request_title_pipeline(title_pipeline: usize) -> PipelineState {
    let this = title_pipeline as This;
    if this.is_null() { PipelineState::Failed } else { make::request(&pipeline(this).host) }
}

pub unsafe fn request_distant_pipeline(title_pipeline: usize) -> PipelineState {
    let this = title_pipeline as This;
    if this.is_null() {
        return PipelineState::Failed;
    }
    let p = pipeline(this);
    if !wants_distant_current() {
        return make::request(&p.host);
    }
    let Some(index) = p.distant else { return PipelineState::Failed };
    let pending = DISTANT_CURRENT[index as usize].get_or_init(|| {
        make::shared(make::Pending::distant_current(&p.host))
    });
    make::request(pending)
}

pub(crate) fn flicker_shader_class(this: This) -> Option<&'static str> {
    let shader = (!this.is_null()).then(|| pipeline(this))?.shaders.first()?;
    if shader.flicker_foliage {
        Some("foliage")
    } else {
        shader.flicker_transform.then_some("transform")
    }
}

/// Why a host pipeline lookup failed. If it became ready after the lookup,
/// the operation still missed it while it was being made.
pub(crate) fn indirect_missing(this: This) -> crate::list::indirect_drops::Reason {
    use crate::list::indirect_drops::Reason;
    if this.is_null() {
        Reason::NoPipeline
    } else if make::failed(&pipeline(this).host) {
        Reason::PipelineUnavailable
    } else {
        Reason::BeingMade
    }
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// Lazy `RectMode::GeometryShader` fallback for a `RECTANGLES` (`TOPO(19)`)
/// pipeline when an indexed draw (possible arbitrary IB permutation) or
/// misaligned `ExpandTriangles` draw hits a zero-GS rect pipeline.
pub(crate) fn rect_gs_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if let Some(existing) = p.rect_gs.get() {
        return Some(existing);
    }
    let _making = host::MakingForDraw::enter();
    let made = host::HostPipeline::make_with_zero_gs(
        p.host.name(),
        &p.shaders,
        p.host.graphics.as_deref(),
        false,
        false,
    )?;
    let _ = p.rect_gs.set(Box::new(made));
    p.rect_gs.get().map(|b| &**b)
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

static LIVE_SKIP_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LIVE_SKIP_HASHES: RwLock<Vec<String>> = RwLock::new(Vec::new());

fn parse_live_skip(spec: &str) -> Result<Vec<String>, String> {
    let spec = spec.trim();
    if ["", "none", "off", "clear", "0"].iter().any(|v| spec.eq_ignore_ascii_case(v)) {
        return Ok(Vec::new());
    }
    let mut hashes = Vec::new();
    for hash in spec.split(',').map(str::trim) {
        if !matches!(hash.len(), 8 | 16) || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid diag.skip_pipelines token {hash:?} (expected 8 or 16 hex digits)"));
        }
        hashes.push(hash.to_ascii_lowercase());
    }
    Ok(hashes)
}

pub fn set_live_skip_pipelines(spec: &str) -> Result<usize, String> {
    let hashes = parse_live_skip(spec)?;
    let count = hashes.len();
    {
        let mut current = LIVE_SKIP_HASHES.write().unwrap_or_else(|e| e.into_inner());
        *current = hashes;
        LIVE_SKIP_ACTIVE.store(count != 0, Relaxed);
    }
    if count == 0 {
        tracing::info!("live skip pipelines: cleared");
    } else {
        tracing::info!("live skip pipelines: active count={} hashes={}", count, spec);
    }
    Ok(count)
}

#[inline]
fn live_skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    if !LIVE_SKIP_ACTIVE.load(Relaxed) || (crate::cullfirst::on() && shaders.iter().any(|s| s.cull)) {
        return None;
    }
    let hashes = LIVE_SKIP_HASHES.read().unwrap_or_else(|e| e.into_inner());
    shaders.iter().map(|s| s.hash.as_str()).find(|h| hashes.iter().any(|prefix| h.starts_with(prefix)))
}

fn skipped_shader_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("LARP_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    })
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    let hashes = skipped_shader_hashes();
    if hashes.is_empty() {
        return None;
    }
    // (`LARP_CULL_FIRST`) The culling chain is never skipped: draws would read another frame's counts.
    if crate::cullfirst::on() && shaders.iter().any(|shader| shader.cull) {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

fn dof_skip_composite_ready() -> bool {
    DOF_SKIP_COMPOSITE.get().is_some_and(|pending| make::is_ready(pending))
}

fn dof_should_skip(action: crate::dof::Action, dof_enabled: bool, skip_composite_ready: bool) -> bool {
    if dof_enabled {
        return false;
    }
    match action {
        crate::dof::Action::Skip => true,
        crate::dof::Action::SkipWhenComputeCompositeReady => skip_composite_ready,
        crate::dof::Action::Keep | crate::dof::Action::SubstituteSkipComposite => false,
    }
}

const HEATWAVE_HASHES: [&str; 3] = [
    "0ae87df57872cddb",
    "a9f81cb27f8acf70",
    "731a39171b568298",
];

static HEATWAVE_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_heatwave_enabled(enabled: bool) {
    HEATWAVE_ENABLED.store(enabled, std::sync::atomic::Ordering::Release);
}

pub fn heatwave_pinned_off() -> bool {
    skipped_shader_hashes().iter().any(|hash| HEATWAVE_HASHES.contains(&hash.as_str()))
}

pub fn heatwave_enabled() -> bool {
    HEATWAVE_ENABLED.load(std::sync::atomic::Ordering::Acquire)
}

fn is_heatwave_pipeline(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| HEATWAVE_HASHES.contains(&s.hash.as_str()))
}

pub(crate) fn is_skipped(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let p = pipeline(this);
    p.skipped
        || (p.heatwave && !heatwave_enabled())
        || dof_should_skip(p.dof_action, crate::dof::enabled(), dof_skip_composite_ready())
        || live_skipped_shader(&p.shaders).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                dof_should_skip(p.dof_action, crate::dof::enabled(), dof_skip_composite_ready())
                    .then(|| "depth of field disabled (LARP_DOF=0)".to_owned())
            })
            .or_else(|| live_skipped_shader(&p.shaders).map(|hash| format!("skipped shader {hash}")))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let rt0_blend = graphics.as_deref().is_some_and(host::GraphicsState::rt0_blend_enabled);
    let dof_action = crate::dof::action_for_hashes(shaders.iter().map(|s| s.hash.as_str()), rt0_blend);
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    if shaders.len() == 1 && shaders[0].hash == crate::dof::SKIP_COMPOSITE_HASH {
        let _ = DOF_SKIP_COMPOSITE.set(host.clone());
    }
    let distant = match shaders.as_slice() {
        [shader] if shader.stage == "compute" => u64::from_str_radix(&shader.hash, 16).ok().and_then(|program| {
            DISTANT_CURRENT_PROGRAMS.iter().position(|&hash| hash == program).map(|index| index as u8)
        }),
        _ => None,
    };
    let quad = OnceLock::new();
    let heatwave = is_heatwave_pipeline(&shaders);
    let skipped = skipped_shader(&shaders).is_some();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        settled: AtomicPtr::new(std::ptr::null_mut()),
        host,
        quad,
        rect_gs: OnceLock::new(),
        builder,
        skipped,
        heatwave,
        dof_action,
        distant,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes before the next subobject.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>(),
        17 => std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}
/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(crate) use blobs::name_with_hdr as test_blob_name_with_hdr;
pub(crate) use blobs::{WindowsIdentity, set_windows_identity};
mod catalog;
mod created;
mod dxil_ops;
pub(crate) mod first_bind;
pub(crate) mod host;
pub(crate) mod replaced;
pub(crate) mod dual;
pub(crate) mod gfx_canon;
pub(crate) mod make;
pub use make::{compile_speed_limit, set_compile_speed, set_prewarm_tier};
pub mod precompile;
pub(crate) mod pc_build;
pub(crate) mod native_plan;
pub(crate) mod pc_root;
mod roots;
pub(crate) mod cs_canon;
pub(crate) mod samplers;

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`larp_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

pub use created::{read_shader_containers, seed_pipelines};
pub use make::configure_graphics_pipeline_residency;

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

/// Whether the title is kept at its menu while its pipelines are made
/// (`make::holding_input`).
pub fn holding_input() -> bool {
    make::holding_input()
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), the title's creations the lists on disk lack
/// (`created::save`), and the shader translation packfile is flushed
/// (`shader_cache::flush`).
pub fn save_pipeline_cache() {
    log_shader_pack_only_summary();
    save_pipeline_cache_with_timeout(crate::shader_cache::EXIT_FLUSH_TIMEOUT);
}

pub(crate) fn save_pipeline_cache_with_timeout(timeout: std::time::Duration) {
    blobs::end_with_timeout(timeout);
    let _ = blobs::save_created_timeout(timeout);
    let _ = crate::shader_cache::flush_timeout(timeout);
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`larp_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`larp_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`larp_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}

#[cfg(test)]
mod stream_tests {
    use super::{subobject_data_size, subobject_end};

    #[test]
    fn stream_subobject_bounds_allow_only_missing_final_padding() {
        // Blend (336 padded, 332 read) and sample description (16 padded,
        // 12 read) may omit their final 4-byte alignment tail.
        assert_eq!(subobject_data_size(8, 336), 332);
        assert_eq!(subobject_data_size(17, 16), 12);
        assert_eq!(subobject_end(0, 336, 332, 336), Some(336));
        assert_eq!(subobject_end(0, 336, 332, 332), Some(332));
        assert_eq!(subobject_end(0, 16, 12, 12), Some(12));

        // Rasterizer's 48 bytes are its 4-byte type plus 44-byte data, not
        // trailing padding; other subobjects have no optional tail either.
        assert_eq!(subobject_data_size(10, 48), 48);
        assert_eq!(subobject_data_size(9, 8), 8);
        assert_eq!(subobject_end(0, 48, 48, 48), Some(48));
        assert_eq!(subobject_end(0, 8, 8, 8), Some(8));
        assert_eq!(subobject_end(8, 8, 8, 16), Some(16));

        // Partial padding is not enough to start another subobject.
        assert_eq!(subobject_end(0, 336, 332, 333), None);
        assert_eq!(subobject_end(0, 336, 332, 335), None);
        assert_eq!(subobject_end(0, 336, 332, 331), None);
        assert_eq!(subobject_end(0, 16, 12, 13), None);
        assert_eq!(subobject_end(0, 16, 12, 15), None);

        // Checked arithmetic still rejects wrapped offsets and ends.
        assert_eq!(subobject_end(usize::MAX, 8, 4, usize::MAX), None);
        assert_eq!(subobject_end(usize::MAX - 3, 8, 4, usize::MAX), None);
    }
}

#[cfg(test)]
pub(crate) struct TestPipeline(Box<Pipeline>);

#[cfg(test)]
impl TestPipeline {
    pub(crate) fn as_this(&self) -> This {
        std::ptr::from_ref(self.0.as_ref()) as This
    }
}

#[cfg(test)]
pub(crate) fn test_indirect_split_compute_pipeline(
    hash: &str,
    plan: host::Plan,
    mut translated: Translated,
) -> TestPipeline {
    translated.seal_dxil(true);
    let translated_lock = OnceLock::new();
    let _ = translated_lock.set(Some(Box::new(translated)));
    let shader = Arc::new(Shader {
        stage: "compute",
        hash: hash.to_owned(),
        cull: false,
        shadow: false,
        flicker_foliage: false,
        flicker_transform: false,
        lighting: crate::ambient::Parts::default(),
        container: catalog::ContainerBytes::default(),
        translated: translated_lock,
        unreplaced: OnceLock::new(),
        quad: OnceLock::new(),
    });
    let host = host::HostPipeline::test_indirect_split_compute(shader.clone(), plan, (0, 0));
    test_pipeline(vec![shader], host)
}

#[cfg(test)]
pub(crate) fn test_pipeline(shaders: Vec<Arc<Shader>>, host: host::HostPipeline) -> TestPipeline {
    test_pipeline_with(shaders, None, host)
}

#[cfg(test)]
pub(crate) fn test_pipeline_with(
    shaders: Vec<Arc<Shader>>, graphics: Option<Arc<host::GraphicsState>>, host: host::HostPipeline,
) -> TestPipeline {
    let pending = make::Pending::ready_for_test(shaders.clone(), graphics, host);
    TestPipeline(Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        settled: AtomicPtr::new(std::ptr::null_mut()),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(true),
        host: pending,
        quad: OnceLock::new(),
        rect_gs: OnceLock::new(),
        builder: false,
        skipped: false,
        heatwave: false,
        dof_action: crate::dof::Action::Keep,
        distant: None,
    }))
}

#[cfg(test)]
mod live_skip_tests {
    use super::*;

    #[test]
    fn live_skip_parses_clear_aliases_and_rejects_malformed_tokens() {
        for raw in ["", " none ", "OFF", "clear", "0"] {
            assert!(parse_live_skip(raw).unwrap().is_empty());
        }
        for raw in ["123", "123456789", "+1234567", "abcdef01,", "34992f2b,zzzzzzzz"] {
            assert!(parse_live_skip(raw).is_err(), "{raw}");
        }
    }

    #[test]
    fn live_skip_matches_existing_stages_and_rejects_partial_updates() {
        let stages = [
            Shader::named_for_test("compute", "117143a200001234"),
            Shader::named_for_test("compute", "34992f2b65a789a5"),
        ];
        assert_eq!(set_live_skip_pipelines("34992F2B65A789A5"), Ok(1));
        assert_eq!(live_skipped_shader(&stages), Some("34992f2b65a789a5"));
        assert_eq!(set_live_skip_pipelines("34992f2b65a789a6"), Ok(1));
        assert_eq!(live_skipped_shader(&stages), None);
        assert_eq!(set_live_skip_pipelines("06bb6e72, 117143A2"), Ok(2));
        assert!(set_live_skip_pipelines("34992f2b,bad").is_err());
        assert_eq!(live_skipped_shader(&stages), Some("117143a200001234"));
        assert_eq!(set_live_skip_pipelines("none"), Ok(0));
        assert_eq!(live_skipped_shader(&stages), None);
    }
}

#[cfg(test)]
pub(crate) mod shed_tests {
    use super::*;

    #[cfg(feature = "runtime-shader-compiler")]
    pub(crate) fn check_recreated_pipelines(
        compute_container: &[u8],
        dispatch: impl Fn(larp_shader::emit::HostShader),
    ) {
        // Real guest shader fixtures with matching mesh and pixel signatures.
        let mesh = shader("mesh", include_bytes!("../../larp-shader/tests/mesh-fp16-io/ms-fp16-pack2.bin"));
        let pixel = shader("pixel", include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin"));
        let compute = shader("compute", compute_container);
        let graphics = host::GraphicsState::shed_test_state();
        let pair = [mesh.clone(), pixel.clone()];
        let build = || blobs::test_pipeline_keys(|| {
            assert!(host::HostPipeline::new(std::slice::from_ref(&compute), None, false).is_some(), "compute PSO");
            assert!(host::HostPipeline::new(&pair, Some(&graphics), false).is_some(), "base mesh PSO");
            assert!(host::HostPipeline::new(&pair, Some(&graphics), true).is_some(), "quad mesh PSO");
        });
        let before = build();
        assert_eq!(before.len(), 3);

        let cs = compute.translated().unwrap();
        let ps = pixel.translated().unwrap();
        let quad = pixel.quad_translated().unwrap();
        let mesh_primary = mesh.translated().unwrap();
        let specialized = pixel.translated_without_uldc(false, true, true, true).unwrap();
        assert!(specialized.dxil.entry.is_none(), "TLS overrides must not enter the shared bytecode cache");
        let variants = [(cs, &compute), (ps, &pixel), (quad, &pixel), (mesh_primary, &mesh), (&specialized, &pixel)];
        let expected: Vec<_> = variants.iter().map(|&(t, shader)| {
            blake3::hash(&t.dxil_bytes(shader).unwrap())
        }).collect();
        let run_dispatch = || {
            let mut host = cs.host.clone();
            host.dxil = cs.dxil_bytes(&compute).unwrap().to_vec();
            dispatch(host);
        };
        run_dispatch();
        let kept = KEPT[3].load(Relaxed);
        assert!(kept > 0);

        shed_dxil();
        assert!(KEPT[3].load(Relaxed) < kept);
        for (t, _) in &variants[..4] {
            assert!(t.dxil.bytes.lock().unwrap().is_none(), "ordinary variant must shed");
        }
        assert!(specialized.dxil.bytes.lock().unwrap().is_some());
        assert_eq!(build(), before);
        for (&(t, shader), digest) in variants.iter().zip(expected) {
            assert_eq!(blake3::hash(&t.dxil_bytes(shader).unwrap()), digest);
        }

        let failures = DXIL_RELOAD_FAILURES.load(Relaxed);
        cs.dxil.entry.as_ref().unwrap().test_damage(None);
        quad.dxil.entry.as_ref().unwrap().test_damage(Some(b"truncated cache record"));
        assert_eq!(build(), before, "normal PSO creation must recover both broken shader records");
        assert_eq!(DXIL_RELOAD_FAILURES.load(Relaxed), failures + 2);
        assert!(cs.dxil.bytes.lock().unwrap().is_some());
        assert!(quad.dxil.bytes.lock().unwrap().is_some());
        run_dispatch();
    }

    fn fixture(tag: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("larp-shed-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn shader_size_keeps_only_one_inline_translation() {
        assert!(std::mem::size_of::<Shader>() <= 700);
        let shader = super::shader("vertex", b"");
        assert!(shader.unreplaced_translated().is_none());
        assert!(shader.quad_translated().is_none());
        assert!(matches!(shader.unreplaced.get(), Some(None)));
        assert!(matches!(shader.quad.get(), Some(None)));
    }

    #[test]
    fn sealed_translations_share_exact_dxil_bytes() {
        let seal = |bytes: &[u8]| {
            let mut dxil = Dxil::default();
            dxil.seal(bytes.to_vec(), true);
            dxil
        };
        let a = seal(b"identical bytes");
        let b = seal(b"identical bytes");
        let c = seal(b"different bytes");
        assert!(Arc::ptr_eq(&a.lease().unwrap(), &b.lease().unwrap()));
        assert!(!Arc::ptr_eq(&a.lease().unwrap(), &c.lease().unwrap()));
    }

    #[test]
    fn dxil_interner_checks_collisions_and_prunes_expired_owners() {
        let interner = DxilInterner::new();
        let digest = blake3::hash(b"inject a collision");
        let a = interner.intern(b"first", digest);
        let b = interner.intern(b"second", digest);
        assert!(!Arc::ptr_eq(&a.0, &b.0));
        assert!(Arc::ptr_eq(&b.0, &interner.intern(b"second", digest).0));

        let owner = Arc::downgrade(&a);
        let driver_lease = a.0.clone();
        drop(a);
        assert!(owner.upgrade().is_none());
        assert_eq!(Arc::strong_count(&driver_lease), 1);
        drop(driver_lease);
        interner.prune();
        let entries = &interner.shard(&digest).lock().unwrap().entries;
        assert_eq!(entries[digest.as_bytes()].len(), 1);
        drop(b);
        // Dropping a strong owner neither requires the table lock nor leaves
        // a strong byte owner indexed.
        assert!(entries[digest.as_bytes()][0].upgrade().is_none());
    }

    #[test]
    fn shed_dxil_preserves_shader_variants_and_pipeline_blob_keys() {
        assert!(parse_shed_dxil(None, Some(24)));
        assert!(!parse_shed_dxil(None, Some(25)));
        assert!(!parse_shed_dxil(None, None));
        assert!(parse_shed_dxil(Some("1"), Some(64)));
        assert!(!parse_shed_dxil(Some(" false "), Some(8)));
        assert!(!parse_shed_dxil_with_low_memory(None, Some("0"), Some(16)));
        assert!(parse_shed_dxil_with_low_memory(None, Some("1"), Some(64)));
        assert!(parse_shed_dxil_with_low_memory(None, None, Some(16)));
        assert!(!parse_shed_dxil_with_low_memory(Some("0"), Some("1"), Some(8)));
        let path = fixture("variants");
        for variant in ["primary", "unreplaced", "quad", "canonical", "uldc"] {
            let code = variant.as_bytes();
            let entry = crate::shader_cache::CacheEntry::for_test(path.join(variant), code);
            let slot = Dxil::test_with_entry(entry, code.to_vec());
            let name = |code: &[u8]| blobs::name_with_hdr("graphics", b"root", &[code], "state", false);
            let before = name(&slot.lease().unwrap());
            assert_eq!(slot.test_evict(), code.len());
            let after = slot.lease().unwrap();
            assert_eq!(&*after, code);
            assert_eq!(name(&after), before);
            assert!(matches!(slot.evict(), Eviction::Ineligible));
        }
        for (variant, pin) in [("replacement", true), ("synthetic", true), ("no-cache", false)] {
            let mut slot = Dxil::default();
            if pin {
                slot.entry = Some(crate::shader_cache::CacheEntry::for_test(path.join(variant), variant.as_bytes()));
            }
            slot.seal(variant.as_bytes().to_vec(), pin);
            assert!(matches!(slot.evict(), Eviction::Ineligible));
            assert_eq!(&*slot.lease().unwrap(), variant.as_bytes());
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn shed_dxil_concurrent_create_keeps_bytecode_alive() {
        let path = fixture("concurrent");
        let record = path.join("shader.dxil");
        let code = b"verified DXIL for a shader";
        let slot = Dxil::test_with_entry(crate::shader_cache::CacheEntry::for_test(record.clone(), code), code.to_vec());
        let hash = blake3::hash(code);
        let (claimed, claim) = std::sync::mpsc::channel();
        let (resume, resumed) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            let slot = &slot;
            threads.spawn(move || {
                let bytes = slot.lease().unwrap();
                claimed.send(()).unwrap();
                resumed.recv().unwrap();
                assert_eq!(blake3::hash(&bytes), hash);
            });
            claim.recv().unwrap();
            assert!(matches!(slot.evict(), Eviction::Evicted { owned_bytes, freed_bytes: 0 } if owned_bytes == code.len()));
            assert!(matches!(slot.evict(), Eviction::Ineligible));
            assert_eq!(blake3::hash(&slot.lease().unwrap()), hash);
            std::fs::write(&record, b"truncated").unwrap();
            assert!(slot.lease().is_none());
            std::fs::remove_file(&record).unwrap();
            assert!(slot.lease().is_none());
            resume.send(()).unwrap();
        });
        std::fs::remove_dir(path).unwrap();
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn missing_quad_dxil_retranslates_from_its_guest_container() {
        let path = fixture("recover-quad");
        let record = path.join("quad.dxil");
        let pixel = shader("pixel", include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin"));
        let kind = TranslationKind::Quad;
        let mut host = kind.compile(&pixel.container).unwrap();
        let code = std::mem::take(&mut host.dxil);
        let entry = crate::shader_cache::CacheEntry::for_test(record.clone(), &code);
        let mut t = native_half(host, Vec::new(), None);
        t.dxil = Dxil::test_with_entry(entry, code.clone());
        t.dxil.recipe = Some(kind);
        assert!(matches!(t.dxil.evict(), Eviction::Evicted { owned_bytes, .. } if owned_bytes == code.len()));
        std::fs::remove_file(&record).unwrap();
        let recovered = t.dxil_bytes(&pixel).expect("a shed shader must survive losing its disk copy");
        assert_eq!(recovered.as_ref(), code);
        assert!(Arc::ptr_eq(&recovered, &t.dxil_bytes(&pixel).unwrap()));
        std::fs::remove_dir(path).unwrap();
    }

    #[test]
    fn dof_compute_blur_only_skips_when_skip_composite_is_ready() {
        use crate::dof::Action;
        // DoF enabled: never skip any DoF action.
        assert!(!dof_should_skip(Action::Skip, true, true));
        assert!(!dof_should_skip(Action::SkipWhenComputeCompositeReady, true, true));
        // DoF disabled: compute blur runs until CS_SkipComposite is compiled and ready.
        assert!(!dof_should_skip(Action::SkipWhenComputeCompositeReady, false, false));
        assert!(dof_should_skip(Action::SkipWhenComputeCompositeReady, false, true));
        // Blended pixel composites skip regardless of CS_SkipComposite; Keep / Substitute never skip.
        assert!(dof_should_skip(Action::Skip, false, false));
        assert!(!dof_should_skip(Action::Keep, false, true));
        assert!(!dof_should_skip(Action::SubstituteSkipComposite, false, true));
        // An uncompiled Pending must not report ready.
        let pending = make::Pending::new(Vec::new(), None);
        assert!(!make::is_ready(&pending));
    }

}

#[cfg(test)]
mod pixel_control_tests {
    use super::*;

    #[test]
    fn a_pixel_program_writes_memory_when_the_console_must_run_it_unseen() {
        for (controls, writes) in [
            (&[][..], None),
            (&[0x10], Some(false)),
            (&[0x1010], Some(false)),
            (&[0x31], Some(false)),
            (&[0x1410], Some(true)),
            (&[0x600], Some(true)),
            (&[0x200], Some(true)),
            (&[0x10, 0x600], Some(true)),
        ] {
            assert_eq!(writes_memory(controls), writes, "{controls:x?}");
        }
        assert_eq!(pixel_writes_memory(b"not a container"), None);
    }
}

#[cfg(test)]
mod pack_only_tests {
    use super::*;

    #[cfg(feature = "runtime-shader-compiler")]
    fn with_pack_only<R>(enabled: bool, cache_ready: Option<bool>, f: impl FnOnce() -> R) -> R {
        struct Guard {
            prev_enabled: Option<bool>,
            prev_ready: Option<bool>,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_PACK_ONLY_OVERRIDE.with(|c| c.set(self.prev_enabled));
                TEST_CACHE_READY_OVERRIDE.with(|c| c.set(self.prev_ready));
            }
        }
        let prev_enabled = TEST_PACK_ONLY_OVERRIDE.with(|c| c.replace(Some(enabled)));
        let prev_ready = TEST_CACHE_READY_OVERRIDE.with(|c| c.replace(cache_ready));
        let _guard = Guard { prev_enabled, prev_ready };
        f()
    }

    fn shader(stage: &'static str, bytes: &[u8]) -> Shader {
        Shader {
            lighting: crate::ambient::Parts::default(),
            stage,
            hash: format!("{:016x}", u64::from_be_bytes(blake3::hash(bytes).as_bytes()[..8].try_into().unwrap())),
            cull: false,
            shadow: false,
            flicker_foliage: false,
            flicker_transform: false,
            container: catalog::ContainerBytes::Owned(bytes.to_vec().into()),
            translated: OnceLock::new(),
            unreplaced: OnceLock::new(),
            quad: OnceLock::new(),
        }
    }

    #[cfg(not(feature = "runtime-shader-compiler"))]
    #[test]
    fn a_build_without_the_translator_serves_its_pack_and_counts_every_refusal() {
        use larp_shader_abi::pack_alias::{NativeFacts, Variant};

        larp_shader::emit::sites::set_host_rt(false, false, false);
        let dir = std::env::temp_dir().join(format!("larp-packed-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        use_shader_cache_with_ready(dir.clone());
        assert!(SHADER_CACHE_READY.load(Relaxed), "shader cache must initialize cleanly");

        let hit_bytes = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin");
        let miss_bytes = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ms-fp16-pack2.bin");
        let hit_shader = shader("pixel", hit_bytes);
        let miss_shader = shader("mesh", miss_bytes);
        let facts =
            NativeFacts { stores: false, stores_by_address: false, stores_images: true, rt_listed: true, rt_heap_views: false };
        let packed = crate::shader_cache::test_pack(hit_bytes, Variant::Base, b"the packed translation", facts);
        let rect_vs = shader("vertex", hit_bytes);
        let fallback_vs = shader("vertex", miss_bytes);
        let rect_dxil = crate::shader_cache::test_pack_rect_expanded(
            hit_bytes,
            larp_shader::emit::RectVsPlan::TiledVertsPerTile3To6,
            Some(b"the packed rect expanded vs"),
            facts,
        );
        let _ = crate::shader_cache::test_pack_rect_expanded(
            miss_bytes,
            larp_shader::emit::RectVsPlan::FallbackGs,
            None,
            facts,
        );

        let (hits_before, misses_before) = pack_only_counts();
        let served = translate_for(&hit_shader.hash, hit_bytes, TranslationKind::Base, false)
            .expect("the alias entry serves without larp-shader");
        assert_eq!(served.host.dxil, packed);
        assert!((served.stores, served.stores_by_address, served.stores_images) == (false, false, true));
        assert!(sites::listed(u64::from_str_radix(&hit_shader.hash, 16).unwrap()));
        assert!(!sites::heap_views(u64::from_str_radix(&hit_shader.hash, 16).unwrap()));

        assert!(translate_for(&miss_shader.hash, miss_bytes, TranslationKind::Base, false).is_err());
        assert!(translate_for(&hit_shader.hash, hit_bytes, TranslationKind::Quad, false).is_err());
        let scoped = larp_shader::emit::with_cs_single_root(true, || {
            translate_for(&hit_shader.hash, hit_bytes, TranslationKind::Base, true)
        });
        assert!(scoped.is_err_and(|refusal| refusal.contains("scoped root settings")));

        assert!(quad_mask_made(&hit_shader.hash, &packed).is_none());
        let quad = crate::shader_cache::test_pack_quad_mask(&packed, b"the packed quad mask");
        let stage = quad_mask_made(&hit_shader.hash, &packed).expect("packed quad_mask_ps helper");
        assert_eq!(stage.dxil, quad);

        let (rect_served, rect_plan) = rect_vs
            .rect_expanded_translated()
            .expect("packed rect_expanded VS must serve without runtime compiler");
        assert_eq!(rect_plan, larp_shader::emit::RectVsPlan::TiledVertsPerTile3To6);
        assert_eq!(rect_served.dxil_bytes(&rect_vs).as_deref(), Some(rect_dxil.as_slice()));
        let misses_pre_fb = pack_only_counts().1;
        assert!(fallback_vs.rect_expanded_translated().is_none(), "FallbackGs sentinel returns None");
        assert_eq!(pack_only_counts().1, misses_pre_fb, "FallbackGs sentinel must record 0 pack-only misses");
        assert_eq!(pack_only_counts().0, hits_before + 3);
        assert_eq!(pack_only_counts().1, misses_before + 4);
        assert_eq!(crate::shader_cache::counts().1, 0);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(feature = "runtime-shader-compiler")]
    #[test]
    fn pack_only_serves_cache_hits_and_blocks_cache_misses_without_translating() {
        larp_shader::emit::sites::set_host_rt(false, false, false);
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "larp-pack-only-test-{}-{unique}",
            std::process::id()
        ));
        use_shader_cache_with_ready(dir.clone());
        assert!(SHADER_CACHE_READY.load(Relaxed), "shader cache must initialize cleanly");

        let hit_bytes = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ps-fp16-pack2.bin");
        let miss_bytes = include_bytes!("../../larp-shader/tests/mesh-fp16-io/ms-fp16-pack2.bin");
        let hit_shader = shader("pixel", hit_bytes);
        let miss_shader = shader("mesh", miss_bytes);

        with_pack_only(false, None, || {
            let warmed = translate_for(&hit_shader.hash, hit_bytes, TranslationKind::Base, false)
                .expect("normal mode warms cache");
            assert!(!warmed.host.dxil.is_empty());
        });

        let (hits_before, misses_before) = pack_only_counts();
        let (_, cache_misses_before) = crate::shader_cache::counts();

        with_pack_only(true, None, || {
            let served = translate_for(&hit_shader.hash, hit_bytes, TranslationKind::Base, false)
                .expect("cached shader must hit under LARP_SHADER_PACK_ONLY=1");
            assert!(!served.host.dxil.is_empty());
            assert!(translate_for(&miss_shader.hash, miss_bytes, TranslationKind::Base, false).is_err());
            assert!(translate_for(&hit_shader.hash, hit_bytes, TranslationKind::Quad, false).is_err());
        });

        let (hits_after, misses_after) = pack_only_counts();
        let (_, cache_misses_after) = crate::shader_cache::counts();
        assert!(hits_after >= hits_before + 1);
        assert!(misses_after >= misses_before + 2);
        assert_eq!(cache_misses_after, cache_misses_before);
        let _ = std::fs::remove_dir_all(dir);
    }
}
