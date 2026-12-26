//! Append-only 2-file packfile adapter (`blobs.data` + `blobs.index`) for
//! [`super`] pipeline driver blobs.
//!
//! Replaces up to ~77,500 individual `VICBLOB1` files per scope directory with
//! two crash-safe append-only files while preserving seamless read fallback to
//! existing per-file legacy `VICBLOB1` entries.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use larp_pipeline::{
    PackfileOptions, PackfileShardWriter, PackfileStore, ReadOutcome, WriterHook, packfile_cache_enabled,
};

const PACK_NAME: &str = "blobs";
const SCOPE_DOMAIN: &[u8] = b"larp-gpu-blobs-pack-v1\0";
#[allow(dead_code)]
const PC_SCOPE_DOMAIN: &[u8] = b"larp-gpu-pc-blobs-pack-v3\0";
const MARKER_DOMAIN: &[u8] = b"larp-precompile-record-v4\0";
#[allow(dead_code)]
const PC_MARKER_DOMAIN: &[u8] = b"larp-pc-precompile-record-v5\0";
const MARKER_MADE: &[u8] = b"made";
const MARKER_NONE: &[u8] = b"none";

/// PC-ABI isolated precompile marker key incorporating `PC_ABI_VERSION`, `PC_ABI_DIGEST`,
/// universal root blob SHA-256, `PcPassLayout::link_hash`, sampler policy, and device feature policy.
#[allow(dead_code)]
pub(crate) fn pc_marker_key(
    identity: &[u8; 32],
    link_hash: &[u8; 32],
    sampler_policy_hash: &[u8; 32],
    device_feature_policy: u64,
    quad: bool,
    record: &str,
    inputs: &[u8; 32],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(PC_MARKER_DOMAIN);
    h.update(&larp_shader_abi::pc::PC_ABI_VERSION.to_le_bytes());
    h.update(&[
        larp_shader_abi::pc::pc_raw_check() as u8,
        u8::from(larp_shader_abi::pc::pc_static_views_enabled()),
        u8::from(larp_shader_abi::pc::pc_exact_raw_dword_bounds()),
    ]);
    h.update(&larp_shader_abi::pc::PC_ABI_DIGEST);
    h.update(&crate::pipeline::pc_root::UNIVERSAL_PC_ROOT_BLOB_SHA256);
    h.update(identity);
    h.update(link_hash);
    h.update(sampler_policy_hash);
    h.update(&device_feature_policy.to_le_bytes());
    h.update(&[u8::from(quad)]);
    h.update(inputs);
    h.update(record.as_bytes());
    *h.finalize().as_bytes()
}

pub(crate) fn marker_key(identity: &[u8; 32], quad: bool, record: &str, inputs: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(MARKER_DOMAIN);
    h.update(identity);
    h.update(&[u8::from(quad)]);
    h.update(inputs);
    h.update(record.as_bytes());
    *h.finalize().as_bytes()
}

pub(crate) fn made_marker<'a>(blob_names: impl IntoIterator<Item = &'a str>) -> Vec<u8> {
    let mut payload = MARKER_MADE.to_vec();
    for name in blob_names {
        payload.extend_from_slice(&key_for_name(name));
    }
    payload
}

pub(crate) fn recorded(
    store: &PackfileStore,
    identity: &[u8; 32],
    quad: bool,
    record: &str,
    inputs: &[u8; 32],
) -> bool {
    let Some(payload) = store.get(&marker_key(identity, quad, record, inputs)) else {
        return false;
    };
    if payload == MARKER_NONE {
        return true;
    }
    let Some(keys) = payload.strip_prefix(MARKER_MADE) else {
        return false;
    };
    !keys.is_empty()
        && keys.len() % 32 == 0
        && keys.chunks_exact(32).all(|key| {
            matches!(store.get_checked(key.try_into().expect("32-byte chunk")), ReadOutcome::Hit(blob) if !blob.is_empty())
        })
}

pub(crate) fn scope_dir(root: &Path, identity: super::WindowsIdentity) -> PathBuf {
    let store = super::Store::new_with_packfile(root, super::Scope::NativeWindows(Some(identity)), false);
    store.entries.expect("a native identity names a scope folder")
}

pub(crate) fn current_scope_dir(root: &Path) -> Option<PathBuf> {
    let identity = (*super::WINDOWS_IDENTITY.get()?)?;
    Some(scope_dir(root, identity))
}

pub(crate) fn open_scope(scope: &Path) -> anyhow::Result<PackfileStore> {
    PackfileStore::open(scope, PACK_NAME, scope_digest(scope))
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SinkStats {
    pub(crate) blobs: u64,
    pub(crate) blob_bytes: u64,
    pub(crate) markers: u64,
    pub(crate) failed: u64,
}

struct Sink {
    writer: PackfileShardWriter,
    /// Read-only view of the main scope packfile so precompile workers reuse
    /// blobs already stored in the main cache instead of recompiling them.
    reader: Arc<PackfileStore>,
    stats: SinkStats,
    broken: Option<anyhow::Error>,
}

impl Sink {
    fn append(&mut self, key: [u8; 32], payload: &[u8]) -> bool {
        if self.broken.is_some() {
            self.stats.failed += 1;
            return false;
        }
        match self.writer.append(key, payload) {
            Ok(()) => true,
            Err(error) => {
                self.stats.failed += 1;
                self.broken = Some(error);
                false
            }
        }
    }
}

static SINK: Mutex<Option<Sink>> = Mutex::new(None);

pub(crate) fn open_shard_sink(scope: &Path, tag: &str) -> anyhow::Result<PathBuf> {
    let digest = scope_digest(scope);
    let writer = PackfileShardWriter::create_tagged(scope, PACK_NAME, digest, tag)?;
    let reader = Arc::new(PackfileStore::open_read_only(scope, PACK_NAME, digest));
    let path = writer.path().to_path_buf();
    *SINK.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(Sink { writer, reader, stats: SinkStats::default(), broken: None });
    Ok(path)
}

pub(super) fn sink_read(name: &str) -> Option<ReadOutcome> {
    // Clone the read-only store handle out under the mutex so concurrent compile
    // threads never hold `SINK` across disk I/O.
    let reader = {
        let sink = SINK.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(&sink.as_ref()?.reader)
    };
    Some(reader.get_checked(&key_for_name(name)))
}

pub(super) fn sink_contains(name: &str) -> bool {
    let reader = {
        let sink = SINK.lock().unwrap_or_else(|e| e.into_inner());
        sink.as_ref().map(|s| Arc::clone(&s.reader))
    };
    reader.is_some_and(|r| r.contains(&key_for_name(name)))
}

pub(super) fn sink_put(name: &str, blob: &[u8]) -> Option<bool> {
    let mut sink = SINK.lock().unwrap_or_else(|e| e.into_inner());
    let sink = sink.as_mut()?;
    let written = sink.append(key_for_name(name), blob);
    if written {
        sink.stats.blobs += 1;
        sink.stats.blob_bytes += blob.len() as u64;
    }
    Some(written)
}

pub(crate) fn sink_mark(identity: &[u8; 32], quad: bool, record: &str, inputs: &[u8; 32], payload: &[u8]) -> bool {
    let mut sink = SINK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(sink) = sink.as_mut() else { return false };
    let appended = sink.append(marker_key(identity, quad, record, inputs), payload);
    if appended {
        sink.stats.markers += 1;
    }
    appended
}

pub(crate) fn none_marker() -> &'static [u8] {
    MARKER_NONE
}

pub(crate) fn close_shard_sink() -> Option<anyhow::Result<SinkStats>> {
    let sink = SINK.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let stats = sink.stats;
    let finished = sink.writer.finish();
    Some(match sink.broken {
        Some(error) => Err(error.context("a shard write failed, later blobs and markers were not written")),
        None => finished.map(|_| stats),
    })
}

/// Returns whether `LARP_PACKFILE_CACHE` is enabled (default ON).
pub(super) fn enabled() -> bool {
    packfile_cache_enabled()
}

/// PC-ABI isolated packfile scope digest so PC packs never share a packfile namespace with legacy blobs.
#[allow(dead_code)]
pub(crate) fn pc_scope_digest(dir: &Path) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(PC_SCOPE_DOMAIN);
    h.update(&larp_shader_abi::pc::PC_ABI_VERSION.to_le_bytes());
    h.update(&[
        larp_shader_abi::pc::pc_raw_check() as u8,
        u8::from(larp_shader_abi::pc::pc_static_views_enabled()),
        u8::from(larp_shader_abi::pc::pc_exact_raw_dword_bounds()),
    ]);
    h.update(&larp_shader_abi::pc::PC_ABI_DIGEST);
    h.update(&crate::pipeline::pc_root::UNIVERSAL_PC_ROOT_BLOB_SHA256);
    if let Some(leaf) = dir.file_name() {
        h.update(leaf.as_encoded_bytes());
    }
    *h.finalize().as_bytes()
}

fn scope_digest(dir: &Path) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(SCOPE_DOMAIN);
    if let Some(leaf) = dir.file_name() {
        h.update(leaf.as_encoded_bytes());
    }
    *h.finalize().as_bytes()
}

fn key_for_name(name: &str) -> [u8; 32] {
    *blake3::hash(name.as_bytes()).as_bytes()
}

fn writer_policy() -> WriterHook {
    let raised = Mutex::new(None);
    WriterHook(Arc::new(move || {
        super::super::make::follow_blob_writer_priority(&mut raised.lock().unwrap_or_else(|e| e.into_inner()))
    }))
}

/// Packfile-backed driver blob store inside a single blob scope directory.
pub(super) struct BlobsPack {
    store: PackfileStore,
}

impl BlobsPack {
    fn options(max_queue_bytes: u64) -> PackfileOptions {
        PackfileOptions {
            max_queue_bytes,
            writer_thread_name: Some("larp-blob-pack".to_owned()),
            before_batch: Some(writer_policy()),
            ..PackfileOptions::default()
        }
    }

    pub(super) fn open(dir: &Path, max_queue_bytes: u64) -> Option<Arc<Self>> {
        match PackfileStore::open_with_options(dir, PACK_NAME, scope_digest(dir), Self::options(max_queue_bytes)) {
            Ok(store) => {
                let st = store.open_stats();
                tracing::debug!(
                    dir = %dir.display(),
                    entries = st.live_entries,
                    data_mb = st.data_bytes >> 20,
                    rebuilt = st.rebuilt_index,
                    merged_shards = st.merged_shards,
                    "pipeline blobs: packfile opened"
                );
                Some(Arc::new(Self { store }))
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    dir = %dir.display(),
                    "pipeline blobs: packfile open failed, falling back to legacy per-file blobs"
                );
                None
            }
        }
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.store.contains(&key_for_name(name))
    }

    pub(super) fn read(&self, name: &str) -> ReadOutcome {
        self.store.get_checked(&key_for_name(name))
    }

    pub(super) fn read_persisted(&self, name: &str, max_payload: usize) -> Option<ReadOutcome> {
        self.store.get_persisted_bounded(&key_for_name(name), max_payload)
    }

    pub(super) fn write(
        &self,
        name: &str,
        blob: &[u8],
        replace: bool,
        patience: Duration,
        may_wait: impl Fn() -> bool,
    ) -> bool {
        self.store.put_bytes_waiting(key_for_name(name), blob, replace, patience, may_wait)
    }

    pub(super) fn read_only(&self) -> bool {
        self.store.is_read_only()
    }

    pub(super) fn failed(&self) -> bool {
        self.store.write_failed()
    }

    pub(super) fn invalidate(&self, name: &str) {
        self.store.delete(key_for_name(name));
    }

    pub(super) fn flush(&self, timeout: Duration) -> bool {
        matches!(self.store.flush_timeout(timeout), Ok(true))
    }

    #[cfg(test)]
    pub(super) fn flush_blocking(&self) {
        self.store.flush().expect("packfile flush");
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.store.len()
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use windows::Win32::Foundation::E_INVALIDARG;

    use super::super::*;

    const PSO_1: &str = "0123456789abcdef0123456789abcdef";
    const IDENTITY: [u8; 32] = [0x11; 32];
    const INPUTS: [u8; 32] = [0x5a; 32];
    pub(super) static SINK_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    const PSO_2: &str = "fedcba9876543210fedcba9876543210";
    const ID_A: WindowsIdentity = WindowsIdentity {
        adapter: [0xA5; 32],
        driver: 42,
        pix: false,
    };

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target")
                .join(format!("larp-blobs-pack-{tag}-{}-{seq}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn packfile_store_writes_two_files_and_reopens_warm() {
        let dir = TempDir::new("warm");
        let blob1: Arc<[u8]> = Arc::from(&b"compiled-blob-one"[..]);
        let blob2: Arc<[u8]> = Arc::from(&b"compiled-blob-two"[..]);

        {
            let store = Store::new_with_packfile(&dir.0, Scope::NativeWindows(Some(ID_A)), true);
            assert!(store.pack.is_some());
            pipeline_in(
                Some(&store),
                PSO_1,
                "compute",
                |cached| {
                    assert!(cached.is_none());
                    Ok(Arc::clone(&blob1))
                },
                |pso| Ok(Arc::clone(pso)),
            )
            .unwrap();
            pipeline_in(
                Some(&store),
                PSO_2,
                "graphics",
                |cached| {
                    assert!(cached.is_none());
                    Ok(Arc::clone(&blob2))
                },
                |pso| Ok(Arc::clone(pso)),
            )
            .unwrap();
            store.pack.as_ref().unwrap().flush_blocking();
            assert_eq!(store.pack.as_ref().unwrap().len(), 2);

            let scope_dir = store.entries.as_deref().unwrap();
            let mut names: Vec<_> = fs::read_dir(scope_dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            assert_eq!(names, vec!["blobs.data", "blobs.index", "blobs.lock"]);
        }

        // Reopen in fresh Store: both entries hit from packfile with zero recompile.
        let store = Store::new_with_packfile(&dir.0, Scope::NativeWindows(Some(ID_A)), true);
        assert!(store.on_disk(PSO_1));
        assert!(store.on_disk(PSO_2));
        pipeline_in(
            Some(&store),
            PSO_1,
            "compute",
            |cached| {
                assert_eq!(cached, Some(&b"compiled-blob-one"[..]));
                Ok(Arc::clone(&blob1))
            },
            |pso| Ok(Arc::clone(pso)),
        )
        .unwrap();
    }

    #[test]
    fn shard_sink_blobs_and_markers_merge_into_two_files() {
        let dir = TempDir::new("shard-sink");
        let scope = blobs_pack::scope_dir(&dir.0, ID_A);
        let _sink = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let shard = blobs_pack::open_shard_sink(&scope, "7-1").unwrap();
        assert!(shard.ends_with("blobs.shard-7-1.bin"));
        assert_eq!(blobs_pack::sink_put(PSO_1, b"driver-blob"), Some(true));
        assert!(blobs_pack::sink_mark(&IDENTITY, false, "record-a", &INPUTS, &blobs_pack::made_marker([PSO_1])));
        assert!(blobs_pack::sink_mark(&IDENTITY, false, "record-b", &INPUTS, blobs_pack::none_marker()));
        let stats = blobs_pack::close_shard_sink().unwrap().unwrap();
        assert_eq!((stats.blobs, stats.markers, stats.failed), (1, 2, 0));
        assert_eq!(blobs_pack::sink_put(PSO_2, b"after-close"), None);

        let store = blobs_pack::open_scope(&scope).unwrap();
        assert_eq!(store.open_stats().merged_shards, 1);
        assert_eq!(store.get(&blobs_pack::key_for_name(PSO_1)).as_deref(), Some(&b"driver-blob"[..]));
        assert!(blobs_pack::recorded(&store, &IDENTITY, false, "record-a", &INPUTS));
        assert!(blobs_pack::recorded(&store, &IDENTITY, false, "record-b", &INPUTS));
        assert!(!blobs_pack::recorded(&store, &IDENTITY, false, "record-c", &INPUTS));
        store.flush().unwrap();
        drop(store);
        let mut names: Vec<_> =
            fs::read_dir(&scope).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, vec!["blobs.data", "blobs.index", "blobs.lock"]);

        let reopened = Store::new_with_packfile(&dir.0, Scope::NativeWindows(Some(ID_A)), true);
        assert!(reopened.on_disk(PSO_1));
    }

    #[test]
    fn the_blob_log_names_each_pipeline_blob_and_whether_it_was_kept() {
        let _sink = SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TempDir::new("blob-log");
        let store = Store::new_with_packfile(&dir.0, Scope::NativeWindows(Some(ID_A)), true);
        let made = |blob: &'static [u8]| move |_: Option<&[u8]>| Ok(Arc::<[u8]>::from(blob));
        let (both, log) = logging_blobs(|| {
            let kept = pipeline_in(Some(&store), PSO_1, "compute", made(b"pso-1"), |pso| Ok(Arc::clone(pso)));
            let empty = pipeline_in(Some(&store), PSO_2, "compute", made(b""), |pso| Ok(Arc::clone(pso)));
            kept.is_ok() && empty.is_ok()
        });
        assert!(both);
        assert_eq!(log, [(PSO_1.to_owned(), true), (PSO_2.to_owned(), false)]);
        store.pack.as_ref().unwrap().flush_blocking();

        let (_, log) = logging_blobs(|| {
            pipeline_in(Some(&store), PSO_1, "compute", made(b"pso-1"), |pso| Ok(Arc::clone(pso))).unwrap()
        });
        assert_eq!(log, [(PSO_1.to_owned(), true)]);
        let (_, log) = logging_blobs(|| ());
        assert!(log.is_empty());
    }

    #[test]
    fn packfile_reads_legacy_vicblob1_fallback_and_replaces_refused() {
        let dir = TempDir::new("legacy-fallback");
        let scope_dir = Store::new_with_packfile(&dir.0, Scope::NativeWindows(Some(ID_A)), false)
            .entries
            .unwrap();
        let legacy_blob = b"legacy-per-file-driver-blob";
        write(&scope_dir, PSO_1, legacy_blob, false);

        // Open with packfile enabled: must seamlessly read legacy file without recompiling.
        let store = Store::new_with_packfile(&dir.0, Scope::NativeWindows(Some(ID_A)), true);
        assert!(store.on_disk(PSO_1));
        pipeline_in(
            Some(&store),
            PSO_1,
            "graphics",
            |cached| {
                assert_eq!(cached, Some(&legacy_blob[..]));
                Ok(Arc::<[u8]>::from(&legacy_blob[..]))
            },
            |pso| Ok(Arc::clone(pso)),
        )
        .unwrap();

        // Now simulate driver refusing legacy blob -> replaced into packfile.
        let fresh_blob: Arc<[u8]> = Arc::from(&b"fresh-recompiled-blob"[..]);
        let saw_refusal = std::sync::atomic::AtomicBool::new(false);
        pipeline_in(
            Some(&store),
            PSO_1,
            "graphics",
            |cached| {
                if cached == Some(&legacy_blob[..]) {
                    saw_refusal.store(true, Ordering::Relaxed);
                    return Err(E_INVALIDARG.into());
                }
                assert!(cached.is_none());
                Ok(Arc::clone(&fresh_blob))
            },
            |pso| Ok(Arc::clone(pso)),
        )
        .unwrap();
        assert!(saw_refusal.load(Ordering::Relaxed));
        store.pack.as_ref().unwrap().flush_blocking();

        // Subsequent reads serve the new packfile entry rather than the stale legacy file.
        let reopened = Store::new_with_packfile(&dir.0, Scope::NativeWindows(Some(ID_A)), true);
        pipeline_in(
            Some(&reopened),
            PSO_1,
            "graphics",
            |cached| {
                assert_eq!(cached, Some(&b"fresh-recompiled-blob"[..]));
                Ok(Arc::clone(&fresh_blob))
            },
            |pso| Ok(Arc::clone(pso)),
        )
        .unwrap();
    }
}

#[cfg(test)]
mod marker_tests {
    use std::path::PathBuf;

    use super::*;

    const IDENTITY: [u8; 32] = [0x22; 32];
    const INPUTS: [u8; 32] = [0x6b; 32];

    fn scope(tag: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("larp-blobs-marker-{tag}-{}", std::process::id()))
            .join("blobs-marker");
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_made_marker_counts_only_while_every_blob_it_names_is_stored_under_the_same_build_and_quad_need() {
        let dir = scope("made");
        let store = open_scope(&dir).unwrap();
        store.put(key_for_name("base"), b"base-blob".to_vec()).unwrap();
        store.put(key_for_name("quad"), b"quad-blob".to_vec()).unwrap();
        store.put(marker_key(&IDENTITY, true, "both", &INPUTS), made_marker(["base", "quad"])).unwrap();
        store.put(marker_key(&IDENTITY, false, "tried", &INPUTS), MARKER_NONE.to_vec()).unwrap();
        store.put(marker_key(&IDENTITY, false, "bare", &INPUTS), MARKER_MADE.to_vec()).unwrap();
        store.put(marker_key(&IDENTITY, false, "ragged", &INPUTS), [MARKER_MADE, &[1, 2, 3]].concat()).unwrap();

        assert!(recorded(&store, &IDENTITY, true, "both", &INPUTS));
        assert!(!recorded(&store, &IDENTITY, true, "both", &[0x01; 32]));
        assert!(recorded(&store, &IDENTITY, false, "tried", &INPUTS));
        assert!(!recorded(&store, &IDENTITY, false, "tried", &[0x01; 32]));
        assert!(!recorded(&store, &IDENTITY, false, "both", &INPUTS));
        assert!(!recorded(&store, &[0x23; 32], true, "both", &INPUTS));
        assert!(!recorded(&store, &IDENTITY, false, "bare", &INPUTS));
        assert!(!recorded(&store, &IDENTITY, false, "ragged", &INPUTS));

        store.delete(key_for_name("quad"));
        assert!(!recorded(&store, &IDENTITY, true, "both", &INPUTS));
        drop(store);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn a_marker_written_before_failed_bases_were_retried_does_not_count() {
        let dir = scope("earlier-domain");
        let store = open_scope(&dir).unwrap();
        let mut earlier = blake3::Hasher::new();
        earlier.update(b"larp-precompile-record-v3\0");
        earlier.update(&IDENTITY);
        earlier.update(&[0]);
        earlier.update(&INPUTS);
        earlier.update(b"tried");
        store.put(*earlier.finalize().as_bytes(), MARKER_NONE.to_vec()).unwrap();
        assert!(!recorded(&store, &IDENTITY, false, "tried", &INPUTS));
        store.put(marker_key(&IDENTITY, false, "tried", &INPUTS), MARKER_NONE.to_vec()).unwrap();
        assert!(recorded(&store, &IDENTITY, false, "tried", &INPUTS));
        drop(store);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn a_made_marker_does_not_count_once_a_blob_it_names_reads_back_damaged() {
        let dir = scope("damaged");
        let blob = b"a driver blob whose bytes are damaged on disk".to_vec();
        let store = open_scope(&dir).unwrap();
        store.put(key_for_name("base"), blob.clone()).unwrap();
        store.put(marker_key(&IDENTITY, false, "record", &INPUTS), made_marker(["base"])).unwrap();
        store.flush().unwrap();
        assert!(recorded(&store, &IDENTITY, false, "record", &INPUTS));
        drop(store);

        let data = the_data_file_in(&dir);
        let mut bytes = std::fs::read(&data).unwrap();
        let at = bytes.windows(blob.len()).position(|w| w == blob.as_slice()).unwrap();
        bytes[at + 3] ^= 0xff;
        std::fs::write(&data, &bytes).unwrap();

        let store = open_scope(&dir).unwrap();
        assert!(store.contains(&key_for_name("base")));
        assert!(!recorded(&store, &IDENTITY, false, "record", &INPUTS));
        drop(store);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    fn the_data_file_in(dir: &Path) -> PathBuf {
        let mut found = Vec::new();
        let mut pending = vec![dir.to_path_buf()];
        while let Some(at) = pending.pop() {
            for entry in std::fs::read_dir(&at).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().is_some_and(|e| e == "data") {
                    found.push(path);
                }
            }
        }
        assert_eq!(found.len(), 1, "{found:?}");
        found.remove(0)
    }

    #[test]
    fn a_failed_shard_write_fails_every_later_write_and_the_close() {
        let dir = scope("broken");
        let _sink = super::tests::SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        open_shard_sink(&dir, "9-1").unwrap();
        assert_eq!(sink_put("first", b"kept"), Some(true));
        assert_eq!(sink_put("huge", &vec![0u8; larp_pipeline::packfile::MAX_PAYLOAD_LEN + 1]), Some(false));
        assert_eq!(sink_put("after", b"small"), Some(false));
        assert!(!sink_mark(&IDENTITY, false, "record", &INPUTS, &made_marker(["first"])));
        assert!(close_shard_sink().unwrap().is_err());

        let store = open_scope(&dir).unwrap();
        assert!(store.contains(&key_for_name("first")));
        assert!(!store.contains(&key_for_name("after")));
        assert!(!recorded(&store, &IDENTITY, false, "record", &INPUTS));
        drop(store);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn shard_sink_reads_existing_blobs_from_main_store_while_parent_holds_lock() {
        let dir = scope("sink-reads-main");
        let _sink = super::tests::SINK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // Parent holds the exclusive write lock with a previously cached blob.
        let held = open_scope(&dir).unwrap();
        assert!(!held.is_read_only());
        held.put(key_for_name("cached-blob"), b"main-store-bytes".to_vec()).unwrap();
        held.flush().unwrap();

        open_shard_sink(&dir, "7-1").unwrap();
        assert!(sink_contains("cached-blob"));
        assert!(!sink_contains("missing-blob"));
        assert_eq!(sink_read("cached-blob"), Some(ReadOutcome::Hit(b"main-store-bytes".to_vec())));
        assert_eq!(sink_read("missing-blob"), Some(ReadOutcome::Miss));
        // Only genuinely new blobs are written to the worker shard.
        assert_eq!(sink_put("missing-blob", b"fresh-bytes"), Some(true));
        let stats = close_shard_sink().unwrap().unwrap();
        assert_eq!(stats.blobs, 1);
        assert!(sink_read("cached-blob").is_none());

        drop(held);
        let merged = open_scope(&dir).unwrap();
        assert_eq!(merged.get(&key_for_name("cached-blob")).as_deref(), Some(b"main-store-bytes".as_slice()));
        assert_eq!(merged.get(&key_for_name("missing-blob")).as_deref(), Some(b"fresh-bytes".as_slice()));
        drop(merged);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }
}

#[cfg(test)]
mod writer_policy_tests {
    use super::*;

    #[test]
    fn the_blob_pack_writer_follows_the_blob_writer_priority_outside_bulk_building() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        assert!(!super::super::super::make::blob_writers_raised());
        let dir = std::env::temp_dir().join(format!("larp-blob-pack-policy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut options = BlobsPack::options(1 << 20);
        let policy = options.before_batch.take().expect("the blob pack sets a writer policy");
        let probe = Arc::clone(&seen);
        options.before_batch = Some(WriterHook(Arc::new(move || {
            (policy.0)();
            let name = std::thread::current().name().map(str::to_owned);
            probe.lock().unwrap().push((name, unsafe { GetThreadPriority(GetCurrentThread()) }));
        })));
        let store = PackfileStore::open_with_options(&dir, PACK_NAME, scope_digest(&dir), options).unwrap();
        store.put([7; 32], b"blob".to_vec()).unwrap();
        store.flush().unwrap();
        drop(store);
        let seen = seen.lock().unwrap();
        assert!(!seen.is_empty());
        for (name, priority) in seen.iter() {
            assert_eq!(name.as_deref(), Some("larp-blob-pack"));
            assert_eq!(*priority, THREAD_PRIORITY_BELOW_NORMAL);
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
