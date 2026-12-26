use std::cell::Cell;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};

use crate::Converter;
use crate::packfile::{PackfileOptions, PackfileStore, packfile_cache_enabled};

const SHADERS_PACK_NAME: &str = "shaders";
const SHADERS_SCOPE_DOMAIN: &[u8] = b"larp-pipeline-shaders-pack-v1";

fn shaders_scope_digest() -> [u8; 32] {
    *blake3::hash(SHADERS_SCOPE_DOMAIN).as_bytes()
}

static CACHE_OPEN_COUNT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static NO_CONVERT: Cell<bool> = const { Cell::new(false) };
    static NO_CONVERT_REFUSED: Cell<bool> = const { Cell::new(false) };
}

/// Monotonic count of successful [`Cache::open`] / [`Cache::open_with_packfile`] calls.
pub fn cache_open_count() -> u64 {
    CACHE_OPEN_COUNT.load(Ordering::Relaxed)
}

/// Runs `f` with [`Cache::get_or_convert_bytes`] restricted to cache hits only:
/// any cache miss refuses to invoke [`Converter::convert`] and returns an error.
/// Returns `(result, refused_miss)` where `refused_miss` is `true` if a miss was blocked.
pub fn with_no_convert<T>(f: impl FnOnce() -> T) -> (T, bool) {
    struct Guard {
        prev_active: bool,
        prev_refused: bool,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            NO_CONVERT.with(|c| c.set(self.prev_active));
            NO_CONVERT_REFUSED.with(|c| c.set(self.prev_refused));
        }
    }
    let prev_active = NO_CONVERT.with(|c| c.replace(true));
    let prev_refused = NO_CONVERT_REFUSED.with(|c| c.replace(false));
    let _guard = Guard { prev_active, prev_refused };
    let out = f();
    let refused = NO_CONVERT_REFUSED.with(|c| c.get());
    (out, refused)
}

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        CacheKey(h.finalize())
    }

    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        CacheKey(blake3::Hash::from_bytes(bytes))
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Content-addressed store under the user's cache directory.
///
/// When `LARP_PACKFILE_CACHE` is enabled (the default), byte-oriented lookups
/// and writes use the append-only `shaders.data` + `shaders.index` packfile
/// store with seamless fallback reads from legacy per-file `xx/rest` entries.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
    packfile: Option<Arc<PackfileStore>>,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        Self::open_with_packfile(root, packfile_cache_enabled())
    }

    /// Opens (creating) a cache at `root` with an explicit packfile toggle.
    pub fn open_with_packfile(root: impl Into<PathBuf>, use_packfile: bool) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        Self::open_unchecked(root, use_packfile)
    }

    /// Opens (creating) a packfile-backed cache at `root` with custom [`PackfileOptions`].
    pub fn open_with_packfile_options(
        root: impl Into<PathBuf>,
        options: PackfileOptions,
    ) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        let store =
            PackfileStore::open_with_options(&root, SHADERS_PACK_NAME, shaders_scope_digest(), options)?;
        Ok(Cache {
            root,
            packfile: Some(Arc::new(store)),
        })
    }

    fn open_unchecked(root: PathBuf, use_packfile: bool) -> Result<Self> {
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        let packfile = if use_packfile {
            match PackfileStore::open(&root, SHADERS_PACK_NAME, shaders_scope_digest()) {
                Ok(store) => Some(Arc::new(store)),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        root = %root.display(),
                        "shader cache: packfile store failed to open, falling back to per-file layout"
                    );
                    None
                }
            }
        } else {
            None
        };
        CACHE_OPEN_COUNT.fetch_add(1, Ordering::Relaxed);
        Ok(Cache { root, packfile })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn packfile_enabled(&self) -> bool {
        self.packfile.is_some()
    }

    pub fn packfile(&self) -> Option<&Arc<PackfileStore>> {
        self.packfile.as_ref()
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Returns true if `key` exists in either the packfile store or legacy per-file layout.
    pub fn contains(&self, key: &CacheKey) -> bool {
        if let Some(pack) = &self.packfile
            && pack.contains(key.as_bytes())
        {
            return true;
        }
        self.path_for(key).is_file()
    }

    /// Reads cached bytes for `key` from the packfile store, falling back seamlessly
    /// to any legacy `xx/rest` file on disk.
    pub fn get_bytes(&self, key: &CacheKey) -> Option<Vec<u8>> {
        if let Some(pack) = &self.packfile
            && let Some(bytes) = pack.get(key.as_bytes())
        {
            return Some(bytes);
        }
        std::fs::read(self.path_for(key)).ok()
    }

    fn get_stored(&self, key: &CacheKey) -> Option<Vec<u8>> {
        match &self.packfile {
            Some(pack) => pack.get(key.as_bytes()),
            None => std::fs::read(self.path_for(key)).ok(),
        }
    }

    fn get_promoting(&self, key: &CacheKey) -> Option<Vec<u8>> {
        let Some(pack) = &self.packfile else {
            return std::fs::read(self.path_for(key)).ok();
        };
        if let Some(bytes) = pack.get(key.as_bytes()) {
            return Some(bytes);
        }
        let bytes = std::fs::read(self.path_for(key)).ok()?;
        if let Err(error) = pack.put(*key.as_bytes(), bytes.clone()) {
            tracing::debug!(%error, key = %key.to_hex(), "cache: legacy entry not copied into the packfile");
        }
        Some(bytes)
    }

    /// Returns the cached output bytes for `input`, converting and storing in
    /// `shaders.data` + `shaders.index` (when `LARP_PACKFILE_CACHE` is enabled)
    /// or legacy per-file layout (when disabled).
    pub fn get_or_convert_bytes(
        &self,
        converter: &dyn Converter,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        let looking = larp_tracy::zone!("cache: look up");
        let key = CacheKey::new(converter, input);
        if let Some(bytes) = self.get_stored(&key) {
            drop(looking);
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache: hit");
            return Ok(bytes);
        }
        drop(looking);

        let path = self.path_for(&key);
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = self.get_promoting(&key) {
            return Ok(bytes);
        }
        if NO_CONVERT.with(|c| c.get()) {
            NO_CONVERT_REFUSED.with(|c| c.set(true));
            anyhow::bail!(
                "shader pack-only cache miss for {} key {}",
                converter.id(),
                key.to_hex()
            );
        }

        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let _zone = larp_tracy::zone!("cache: write");
        let stored = match &self.packfile {
            Some(pack) => pack.put(*key.as_bytes(), output.clone()),
            None => write_legacy_file(&path, &output),
        };
        if let Err(error) = stored {
            tracing::warn!(%error, converter = converter.id(), key = %key.to_hex(), "cache: converted output not persisted");
        }
        Ok(output)
    }

    pub fn store_bytes(&self, key: &CacheKey, payload: &[u8]) -> Result<()> {
        let path = self.path_for(key);
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if self.get_stored(key).as_deref() == Some(payload) {
            return Ok(());
        }
        if NO_CONVERT.with(|c| c.get()) {
            NO_CONVERT_REFUSED.with(|c| c.set(true));
            anyhow::bail!("shader pack-only cache write for key {}", key.to_hex());
        }
        match &self.packfile {
            Some(pack) => pack.put(*key.as_bytes(), payload),
            None => write_legacy_file(&path, payload),
        }
    }

    /// Removes `key` from both the packfile store (via tombstone) and legacy layout.
    pub fn remove(&self, key: &CacheKey) {
        let path = self.path_for(key);
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        let _ = std::fs::remove_file(&path);
        if let Some(pack) = &self.packfile {
            pack.delete(*key.as_bytes());
        }
    }

    /// Flushes any queued packfile writes to disk.
    pub fn flush(&self) -> Result<()> {
        if let Some(pack) = &self.packfile {
            pack.flush()?;
        }
        Ok(())
    }

    /// Flushes any queued packfile writes to disk, waiting at most `timeout`.
    /// Returns `Ok(true)` if all queued writes were persisted, or `Ok(false)` on timeout.
    pub fn flush_timeout(&self, timeout: std::time::Duration) -> Result<bool> {
        if let Some(pack) = &self.packfile {
            return pack.flush_timeout(timeout);
        }
        Ok(true)
    }

    /// Returns the cached output path for `input`, converting it first if needed.
    ///
    /// Legacy path-returning API retained for callers that read the file path directly;
    /// prefers the packfile when `get_or_convert_bytes` is used.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let looking = larp_tracy::zone!("cache: look up");
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        let found = path.is_file();
        drop(looking);
        if found {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache: hit");
            return Ok(path);
        }
        // Skip the registry on hits; coalesce only concurrent misses for this path.
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if path.is_file() {
            return Ok(path.clone());
        }
        let output = if let Some(bytes) = self.packfile.as_ref().and_then(|p| p.get(key.as_bytes()))
        {
            bytes
        } else {
            let converted = converter
                .convert(input)
                .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
            if let Some(pack) = &self.packfile {
                let _ = pack.put(*key.as_bytes(), converted.clone());
            }
            converted
        };
        let _zone = larp_tracy::zone!("cache: write");
        write_legacy_file(&path, &output)?;
        Ok(path.clone())
    }
}

fn write_legacy_file(path: &Path, output: &[u8]) -> Result<()> {
    let dir = path.parent().expect("hashed path has a parent");
    std::fs::create_dir_all(dir)?;
    // Write-then-rename so readers never see partial output.
    let tmp = tempfile_in(dir);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let written = file.write_all(output);
    drop(file);
    let published = written.and_then(|()| std::fs::rename(&tmp, path));
    if published.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    published?;
    Ok(())
}

type FlightMap = HashMap<PathBuf, Arc<Mutex<()>>>;

fn flights() -> &'static Mutex<FlightMap> {
    static FLIGHTS: OnceLock<Mutex<FlightMap>> = OnceLock::new();
    FLIGHTS.get_or_init(Mutex::default)
}

struct Flight<'a> {
    path: &'a Path,
    lock: Option<Arc<Mutex<()>>>,
}

impl<'a> Flight<'a> {
    fn new(path: &'a Path) -> Self {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        let lock = match active.get(path) {
            Some(lock) => Arc::clone(lock),
            None => Arc::clone(active.entry(path.to_path_buf()).or_default()),
        };
        Self {
            path,
            lock: Some(lock),
        }
    }

    fn lock(&self) -> &Mutex<()> {
        self.lock.as_deref().expect("live flight")
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        // Release our Arc under the registry lock, otherwise two departing callers
        // could both see a remaining caller and neither remove the entry.
        drop(self.lock.take());
        if active
            .get(self.path)
            .is_some_and(|lock| Arc::strong_count(lock) == 1)
        {
            active.remove(self.path);
        }
    }
}

fn tempfile_in(dir: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Barrier, Condvar};
    use std::time::Duration;

    struct TestDir(Cache);

    impl TestDir {
        fn new() -> Self {
            Self::with_packfile(false)
        }

        fn with_packfile(use_packfile: bool) -> Self {
            let root = tempfile_in(&std::env::temp_dir());
            std::fs::create_dir(&root).unwrap();
            Self(Cache::open_unchecked(root, use_packfile).unwrap())
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0.root);
        }
    }

    struct TestConverter<F>(F);

    impl<F: Fn(&[u8]) -> Result<Vec<u8>> + Send + Sync> Converter for TestConverter<F> {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            (self.0)(input)
        }
    }

    #[test]
    fn one_cold_conversion_for_concurrent_requests() {
        const WORKERS: usize = 16;
        let dir = TestDir::new();
        let cache = &dir.0;
        let start = Barrier::new(WORKERS);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(50));
            Ok(input.iter().rev().copied().collect())
        });
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    let path = cache.get_or_convert(converter, b"test").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"tset");
                });
            }
        });
        let warm = cache.get_or_convert(&converter, b"test").unwrap();
        assert_eq!(std::fs::read(&warm).unwrap(), b"tset");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!flights().lock().unwrap().contains_key(&warm));
    }

    #[test]
    fn different_keys_can_convert_in_parallel() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let entered = (Mutex::new(0usize), Condvar::new());
        let converter = TestConverter(|input: &[u8]| {
            let (count, ready) = &entered;
            let mut count = count.lock().unwrap();
            *count += 1;
            ready.notify_all();
            let (_count, deadline) = ready
                .wait_timeout_while(count, Duration::from_secs(3), |n| *n < 2)
                .unwrap();
            assert!(!deadline.timed_out(), "independent keys were serialized");
            Ok(input.to_vec())
        });
        std::thread::scope(|scope| {
            for input in [b"one", b"two"] {
                let converter = &converter;
                scope.spawn(move || {
                    let path = cache.get_or_convert(converter, input).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), input);
                });
            }
        });
    }

    #[test]
    fn failed_conversion_can_be_retried() {
        let dir = TestDir::new();
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            anyhow::ensure!(calls.fetch_add(1, Ordering::Relaxed) != 0, "first attempt");
            Ok(input.to_vec())
        });
        assert!(dir.0.get_or_convert(&converter, b"retry").is_err());
        let path = dir.0.get_or_convert(&converter, b"retry").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"retry");
        assert!(!flights().lock().unwrap().contains_key(&path));
    }

    #[test]
    fn a_conversion_whose_packfile_write_fails_still_returns_its_bytes() {
        let owner = TestDir::with_packfile(true);
        let reader = Cache::open_unchecked(owner.0.root().to_path_buf(), true).unwrap();
        assert!(reader.packfile().unwrap().is_read_only());
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(input.iter().rev().copied().collect())
        });
        assert_eq!(reader.get_or_convert_bytes(&converter, b"unsaved").unwrap(), b"devasnu");
        assert_eq!(reader.get_or_convert_bytes(&converter, b"unsaved").unwrap(), b"devasnu");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(owner.0.get_or_convert_bytes(&converter, b"unsaved").unwrap(), b"devasnu");
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn a_legacy_entry_is_promoted_into_the_packfile_once_under_concurrent_hits() {
        const WORKERS: usize = 16;
        let dir = TestDir::with_packfile(true);
        let cache = &dir.0;
        let converter = TestConverter(|_: &[u8]| -> Result<Vec<u8>> { panic!("legacy entry must be served") });
        let key = CacheKey::new(&converter, b"legacy");
        write_legacy_file(&cache.path_for(&key), b"from-legacy").unwrap();
        let start = Barrier::new(WORKERS);
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    assert_eq!(cache.get_or_convert_bytes(converter, b"legacy").unwrap(), b"from-legacy");
                });
            }
        });
        cache.flush().unwrap();
        let pack = cache.packfile().unwrap();
        assert_eq!(pack.get(key.as_bytes()).unwrap(), b"from-legacy");
        assert_eq!(pack.written_records(), 1);
    }

    #[test]
    fn packfile_get_or_convert_bytes_uses_two_files_and_persists() {
        let dir = TestDir::with_packfile(true);
        assert!(dir.0.packfile_enabled());
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(input.iter().rev().copied().collect())
        });

        for i in 0..50u32 {
            let input = format!("shader-{i:03}");
            let out = dir.0.get_or_convert_bytes(&converter, input.as_bytes()).unwrap();
            let expected: Vec<u8> = input.as_bytes().iter().rev().copied().collect();
            assert_eq!(out, expected);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 50);
        dir.0.flush().unwrap();

        let mut names: Vec<_> = std::fs::read_dir(dir.0.root())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, vec!["shaders.data", "shaders.index", "shaders.lock"]);

        let reopened = Cache::open_unchecked(dir.0.root().to_path_buf(), true).unwrap();
        for i in 0..50u32 {
            let input = format!("shader-{i:03}");
            let out = reopened.get_or_convert_bytes(&converter, input.as_bytes()).unwrap();
            let expected: Vec<u8> = input.as_bytes().iter().rev().copied().collect();
            assert_eq!(out, expected);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 50);
    }

    #[test]
    fn packfile_reads_legacy_per_file_fallback_seamlessly() {
        let dir = TestDir::with_packfile(false);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok([b"converted:", input].concat())
        });

        let legacy_path = dir.0.get_or_convert(&converter, b"legacy-shader").unwrap();
        assert!(legacy_path.is_file());
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let packed = Cache::open_unchecked(dir.0.root().to_path_buf(), true).unwrap();
        let key = CacheKey::new(&converter, b"legacy-shader");
        assert!(packed.contains(&key));
        let got = packed.get_or_convert_bytes(&converter, b"legacy-shader").unwrap();
        assert_eq!(got, b"converted:legacy-shader");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_legacy_hit_is_copied_into_the_packfile_and_the_legacy_file_stays() {
        let dir = TestDir::with_packfile(false);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok([b"converted:", input].concat())
        });
        let legacy_path = dir.0.get_or_convert(&converter, b"v052-shader").unwrap();
        let key = CacheKey::new(&converter, b"v052-shader");

        let packed = Cache::open_unchecked(dir.0.root().to_path_buf(), true).unwrap();
        assert!(!packed.packfile().unwrap().contains(key.as_bytes()));
        let got = packed.get_or_convert_bytes(&converter, b"v052-shader").unwrap();
        assert_eq!(got, b"converted:v052-shader");
        packed.flush().unwrap();
        assert_eq!(packed.packfile().unwrap().get(key.as_bytes()).as_deref(), Some(&got[..]));
        assert!(legacy_path.is_file());

        let copy = tempfile_in(&std::env::temp_dir());
        std::fs::create_dir(&copy).unwrap();
        for name in ["shaders.data", "shaders.index"] {
            std::fs::copy(dir.0.root().join(name), copy.join(name)).unwrap();
        }
        let private = Cache::open_unchecked(copy.clone(), true).unwrap();
        assert_eq!(private.get_or_convert_bytes(&converter, b"v052-shader").unwrap(), got);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        drop(private);
        std::fs::remove_dir_all(copy).unwrap();
    }

    #[test]
    fn packfile_remove_deletes_and_allows_reconversion() {
        let dir = TestDir::with_packfile(true);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            let n = calls.fetch_add(1, Ordering::Relaxed);
            Ok(format!("v{n}:{}", String::from_utf8_lossy(input)).into_bytes())
        });

        let first = dir.0.get_or_convert_bytes(&converter, b"abc").unwrap();
        assert_eq!(first, b"v0:abc");
        let key = CacheKey::new(&converter, b"abc");
        dir.0.remove(&key);
        dir.0.flush().unwrap();
        assert!(!dir.0.contains(&key));

        let second = dir.0.get_or_convert_bytes(&converter, b"abc").unwrap();
        assert_eq!(second, b"v1:abc");
    }

    #[test]
    fn a_remove_waits_for_a_legacy_promotion_in_flight_and_wins_over_it() {
        let dir = TestDir::with_packfile(true);
        let cache = &dir.0;
        let converter = TestConverter(|input: &[u8]| Ok(input.to_vec()));
        let key = CacheKey::new(&converter, b"raced");
        let path = cache.path_for(&key);
        write_legacy_file(&path, b"from-legacy").unwrap();
        let pack = cache.packfile().unwrap();

        let promoter = Flight::new(&path);
        let promoting = promoter.lock().lock().unwrap();
        assert!(pack.get(key.as_bytes()).is_none());
        let legacy = std::fs::read(&path).unwrap();
        std::thread::scope(|scope| {
            let remover = scope.spawn(|| cache.remove(&key));
            std::thread::sleep(Duration::from_millis(100));
            assert!(!remover.is_finished());
            assert!(path.is_file());
            pack.put(*key.as_bytes(), legacy).unwrap();
            drop(promoting);
            remover.join().unwrap();
        });
        drop(promoter);
        cache.flush().unwrap();
        assert!(!path.exists());
        assert!(pack.get(key.as_bytes()).is_none());
        assert!(!cache.contains(&key));
        assert!(!flights().lock().unwrap().contains_key(&path));
    }

    #[test]
    fn with_no_convert_serves_hits_and_refuses_misses_without_converting() {
        let dir = TestDir::with_packfile(true);
        let cache = &dir.0;
        let calls = AtomicU64::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(input.to_vec())
        });

        // Populate one entry normally.
        assert_eq!(cache.get_or_convert_bytes(&converter, b"cached-hit").unwrap(), b"cached-hit");
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Cache hit under with_no_convert succeeds without calling converter.
        let (hit, refused_hit) = with_no_convert(|| cache.get_or_convert_bytes(&converter, b"cached-hit"));
        assert_eq!(hit.unwrap(), b"cached-hit");
        assert!(!refused_hit);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Cache miss under with_no_convert fails and never calls converter.
        let (miss, refused_miss) = with_no_convert(|| cache.get_or_convert_bytes(&converter, b"uncached-miss"));
        assert!(miss.is_err());
        assert!(refused_miss);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn flush_timeout_returns_false_within_budget_when_writer_is_stalled() {
        use std::sync::Condvar;
        use std::time::{Duration, Instant};

        let dir = std::env::temp_dir().join(format!(
            "larp-cache-stalled-flush-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let g = Arc::clone(&gate);
        let e = Arc::clone(&entered);
        let options = PackfileOptions {
            before_batch: Some(crate::WriterHook(Arc::new(move || {
                {
                    let mut started = e.0.lock().unwrap();
                    *started = true;
                    e.1.notify_all();
                }
                let mut released = g.0.lock().unwrap();
                while !*released {
                    released = g.1.wait(released).unwrap();
                }
            }))),
            ..PackfileOptions::default()
        };

        let cache = Cache::open_with_packfile_options(&dir, options).unwrap();
        let pack = cache.packfile().unwrap();
        pack.put([0x42; 32], b"queued-while-stalled".to_vec()).unwrap();

        // Wait until the writer thread is parked inside before_batch.
        {
            let mut started = entered.0.lock().unwrap();
            let (guard, _) = entered
                .1
                .wait_timeout_while(started, Duration::from_secs(5), |s| !*s)
                .unwrap();
            started = guard;
            assert!(*started, "writer thread never entered before_batch");
        }

        let t0 = Instant::now();
        let completed = cache.flush_timeout(Duration::from_millis(100)).unwrap();
        let elapsed = t0.elapsed();
        assert!(!completed, "flush_timeout must time out while writer is held");
        assert!(
            elapsed < Duration::from_secs(2),
            "bounded exit flush hung for {elapsed:?}"
        );

        // Release the stalled writer and confirm a subsequent flush persists cleanly.
        {
            let mut released = gate.0.lock().unwrap();
            *released = true;
            gate.1.notify_all();
        }
        assert!(cache.flush_timeout(Duration::from_secs(5)).unwrap());
        drop(cache);

        let reopened = Cache::open_with_packfile(&dir, true).unwrap();
        assert_eq!(
            reopened.packfile().unwrap().get(&[0x42; 32]).as_deref(),
            Some(b"queued-while-stalled".as_slice())
        );
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
