//! The decoded-result store: the bytes a BCPack request with a file source
//! decoded to, kept across runs so that the same request again is a read
//! of the store and a copy, with no inflate and no BCPack decode.
//!
//! An entry is keyed by what decides its bytes: the file as the title
//! opened it (its path, size and modification time), the source offset and
//! size, the size between the zlib and BCPack stages (with zlib), the
//! options' decoding bits and the destination size. A request from a
//! memory source is never served, and a decode that failed is never
//! stored.
//!
//! Two files in `dstorage` of the cache: `data.bin`, records appended one
//! after another (magic, path length, key, path, decoded bytes), and
//! `index.bin`, one fixed record per entry (key, where its data record
//! starts, its lengths, the decoded bytes' CRC-32, the record's own CRC-32),
//! written after the data record. Both start with the store's identity: a
//! magic and the BLAKE3 of the store's format, the BCPack decoder's source
//! and tables, and this module's sources; another identity empties both.
//! At the start the index is read whole: a record whose CRC fails or that
//! points past the data is ignored, a torn record at the end and data no
//! record names (a run killed while writing) are cut off. A hit reads the
//! record and checks its magic, key, path and CRC before it is served; one
//! that fails is dropped from the index and decoded again.
//!
//! Entries are written by one thread from a queue of at most 256 MiB of
//! decoded bytes; a result that does not fit is not stored (counted). The
//! store stops taking entries at `LARP_DSTORAGE_CACHE_GB` of data
//! (256 by default).

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::os::windows::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::Instant;

use super::{BCPACK, MEMORY_SOURCE, Request, ZLIB};

/// `LARP_DSTORAGE_CACHE_CHECK=1`, diagnostics builds: a hit is decoded
/// as well and the two compared.
pub(crate) fn check() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics")
        && *CHECK.get_or_init(|| std::env::var_os("LARP_DSTORAGE_CACHE_CHECK").is_some_and(|v| v == "1"))
}

const MAGIC: &[u8; 16] = b"larp dstorage\0\0\0";
/// The layout of the two files.
const FORMAT: u32 = 1;
/// Magic and identity.
const HEADER: u64 = 48;
const KEY: usize = 48;
/// Key, data offset, path length, decoded length, decoded CRC, own CRC.
const INDEX_RECORD: usize = KEY + 8 + 4 + 4 + 4 + 4;
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"LDSR");
/// Magic, path length, key.
const RECORD_HEAD: usize = 4 + 4 + KEY;
/// Decoded bytes waiting for the writer.
const QUEUE_BYTES: u64 = 64 << 20;
const DEFAULT_CAP_GB: u64 = 256;
const LARGE_ADMISSION_BYTES: usize = 64 << 10;
const ADAPTIVE_FILTER_PCT: u64 = 60;
const AUTO_TRIM_TRIGGER_PCT: u64 = 85;
const AUTO_TRIM_TARGET_PCT: u64 = 50;
const GHOST_SLOTS: usize = 65_536;
const REWRITE_DISK_RESERVE: u64 = 8 << 30;
const COMPACTION_STAGING: &str = "compact.incomplete";
const GEN_PREFIX: &str = "generation-";
/// Largest thread-local read/write scratch buffer retained between requests.
const SCRATCH_RETAIN_CAP: usize = 1 << 20;
/// Payloads up to this size are merged with their record header into one write.
const WRITE_MERGE_MAX: usize = 16 << 10;
const WRITE_GROUP_BYTES: usize = 256 << 10;
const WRITE_BATCH_MAX: usize = 32;
const WRITE_BATCH_BYTES: usize = 16 << 20;
const SHARD_BITS: u32 = 4;
const INDEX_SHARDS: usize = 1 << SHARD_BITS;
const ZLIB_STORE_MIN_BYTES: u32 = 16 << 10;
const DEFAULT_ZLIB_CAP_MB: u64 = 8192;
const DISK_MARGIN: u64 = 4 << 20;
/// Records read per chunk when loading `index.bin` at startup (~64 KiB).
const INDEX_CHUNK_RECORDS: usize = 910;

const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;

/// Cache-line-isolated wrapper to prevent false sharing between read-mostly
/// state flags, the hot `PENDING` byte counter, and worker/writer counters.
#[repr(align(64))]
struct Aligned<T>(T);

impl<T> std::ops::Deref for Aligned<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Not opened yet, being read, serving, or failed to open (nothing served
/// or stored). Read-mostly flags isolated from frequently mutated counters.
const OFF: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
static STATE: Aligned<AtomicU8> = Aligned(AtomicU8::new(OFF));
/// Enables decoded write admission. Paused during compaction and cleared on write failure.
static WRITING: AtomicBool = AtomicBool::new(true);
static FULL: AtomicBool = AtomicBool::new(false);
/// Hot cross-thread queue depth shared between dstorage workers and writer.
static PENDING: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));

// Worker-updated counts since the last report, on their own cache line(s).
static HITS: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static BAD: AtomicU64 = AtomicU64::new(0);
static MEMORY: AtomicU64 = AtomicU64::new(0);
static UNREADY: AtomicU64 = AtomicU64::new(0);
static UNKNOWN_FILE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static OVER_CAP: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);
static DIFFERENT: AtomicU64 = AtomicU64::new(0);

// Writer-thread-only counts and store size, isolated from worker counters.
static STORED: Aligned<AtomicU64> = Aligned(AtomicU64::new(0));
static STORED_BYTES: AtomicU64 = AtomicU64::new(0);
static DUPLICATES: AtomicU64 = AtomicU64::new(0);
static ENTRIES: AtomicU64 = AtomicU64::new(0);
static DATA_END: AtomicU64 = AtomicU64::new(0);
static GHOST_ADMITTED: AtomicU64 = AtomicU64::new(0);
static GHOST_REFUSED: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
pub(super) struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        self.write_u64((bytes.len() as u64).wrapping_add(1));
        while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
            self.write_u64(u64::from_le_bytes(*chunk));
            bytes = rest;
        }
        if !bytes.is_empty() {
            let mut tail = 0u64;
            for (shift, &b) in bytes.iter().enumerate() {
                tail |= u64::from(b) << (shift * 8);
            }
            self.write_u64(tail | (1u64 << (bytes.len() * 8)));
        }
    }
}

pub(super) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<KeyHasher>>;
type IndexMap = FastMap<Key, Loc>;

/// Lock-free 2-way direct-mapped fingerprint table (~512 KiB RAM) used by
/// adaptive 2-hit admission so one-hit large blocks never pollute the SSD once
/// the cache fills past `ADAPTIVE_FILTER_PCT`.
struct GhostFilter {
    slots: Box<[AtomicU64]>,
}

impl GhostFilter {
    fn new(enabled: bool) -> Self {
        let count = if enabled { GHOST_SLOTS } else { 0 };
        let slots = (0..count).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice();
        Self { slots }
    }

    /// Returns `true` if `key` was already seen in the filter (2nd+ hit),
    /// otherwise records its fingerprint and returns `false`.
    fn admit(&self, key: &Key) -> bool {
        if self.slots.is_empty() {
            return true;
        }
        let h1 = fnv(&key.0);
        let mut h2_hasher = KeyHasher::default();
        key.hash(&mut h2_hasher);
        let h2 = h2_hasher.finish();
        let tag = h2 | 1;
        let mask = self.slots.len() - 1;
        let i0 = (h1 as usize) & mask;
        let i1 = i0 ^ 1;
        for slot in [&self.slots[i0], &self.slots[i1]] {
            match slot.compare_exchange(0, tag, Relaxed, Relaxed) {
                Ok(_) => return false,
                Err(existing) if existing == tag => return true,
                Err(_) => {}
            }
        }
        let pick = if (h2 & 2) == 0 { i0 } else { i1 };
        self.slots[pick].swap(tag, Relaxed) == tag
    }
}

struct Shards([RwLock<IndexMap>; INDEX_SHARDS]);

impl Shards {
    fn new(map: IndexMap) -> Self {
        let per_shard = map.len() / INDEX_SHARDS;
        let mut maps: [IndexMap; INDEX_SHARDS] =
            std::array::from_fn(|_| IndexMap::with_capacity_and_hasher(per_shard, Default::default()));
        for (key, loc) in map {
            maps[key.shard()].insert(key, loc);
        }
        Self(maps.map(RwLock::new))
    }

    fn shard(&self, key: &Key) -> &RwLock<IndexMap> {
        &self.0[key.shard()]
    }

    fn get(&self, key: &Key) -> Option<Loc> {
        self.shard(key).read().unwrap_or_else(|e| e.into_inner()).get(key).copied()
    }

    fn contains_key(&self, key: &Key) -> bool {
        self.get(key).is_some()
    }

    fn len(&self) -> usize {
        self.0.iter().map(|shard| shard.read().unwrap_or_else(|e| e.into_inner()).len()).sum()
    }

    fn is_empty(&self) -> bool {
        self.0.iter().all(|shard| shard.read().unwrap_or_else(|e| e.into_inner()).is_empty())
    }

    fn snapshot(&self) -> IndexMap {
        let mut all = IndexMap::with_capacity_and_hasher(self.len(), Default::default());
        for shard in &self.0 {
            all.extend(shard.read().unwrap_or_else(|e| e.into_inner()).iter().map(|(&k, &v)| (k, v)));
        }
        all
    }

    fn evict(&self, key: &Key, bad: Loc) {
        let mut index = self.shard(key).write().unwrap_or_else(|e| e.into_inner());
        if index.get(key) == Some(&bad) {
            index.remove(key);
        }
    }

    fn publish(&self, committed: &mut [(Key, Loc)]) -> usize {
        committed.sort_unstable_by_key(|(key, _)| key.shard());
        let mut added = 0;
        for group in committed.chunk_by(|a, b| a.0.shard() == b.0.shard()) {
            let mut index = self.shard(&group[0].0).write().unwrap_or_else(|e| e.into_inner());
            let before = index.len();
            index.extend(group.iter().copied());
            added += index.len() - before;
        }
        added
    }
}

struct Active {
    data: Arc<Path>,
    /// The data handle and these offsets always name the same generation.
    index: Shards,
}

struct Store {
    active: RwLock<Arc<Active>>,
    data_end: AtomicU64,
    zlib_bytes: AtomicU64,
    cap: u64,
    zlib_cap: u64,
    free_floor: Option<u64>,
    low_space_logged: AtomicBool,
    ghost: GhostFilter,
    queue: Mutex<VecDeque<Entry>>,
    wake: Condvar,
}

impl Store {
    fn new(dir: &Path, cap: u64) -> Self {
        let setting = std::env::var("LARP_DSTORAGE_CACHE_TWO_HIT").ok();
        let enabled = two_hit_admission(setting.as_deref(), super::total_ram_gib(), cap);
        Self {
            active: RwLock::new(Arc::new(Active {
                data: dir.join("data.bin").into(),
                index: Shards::new(IndexMap::default()),
            })),
            data_end: AtomicU64::new(HEADER),
            zlib_bytes: AtomicU64::new(0),
            cap,
            zlib_cap: DEFAULT_ZLIB_CAP_MB << 20,
            free_floor: None,
            low_space_logged: AtomicBool::new(false),
            ghost: GhostFilter::new(enabled),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        }
    }

    fn current(&self) -> Arc<Active> {
        self.active.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn bcpack_bytes(&self) -> u64 {
        self.data_end.load(Relaxed).saturating_sub(self.zlib_bytes.load(Relaxed))
    }

    fn publish_usage(&self, data_end: u64, zlib_bytes: u64) {
        DATA_END.store(data_end, Relaxed);
        self.zlib_bytes.store(zlib_bytes, Relaxed);
        self.data_end.store(data_end, Relaxed);
    }

    fn activate(&self, dir: &Path, files: &Files, index: IndexMap) {
        ENTRIES.store(index.len() as u64, Relaxed);
        self.publish_usage(files.data_end, files.zlib_bytes);
        let active = Arc::new(Active { data: dir.join("data.bin").into(), index: Shards::new(index) });
        let old = {
            let mut guard = self.active.write().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *guard, active)
        };
        drop(old);
    }

    fn allows_keep(&self, key: &Key, len: usize, data_end: u64) -> bool {
        if self.cap == 0 {
            return false;
        }
        if self.ghost.slots.is_empty() || len <= LARGE_ADMISSION_BYTES
            || !at_percent(data_end, self.cap, ADAPTIVE_FILTER_PCT)
        {
            return true;
        }
        let admitted = self.ghost.admit(key);
        let count = if admitted { &GHOST_ADMITTED } else { &GHOST_REFUSED };
        count.fetch_add(1, Relaxed);
        admitted
    }
}

fn two_hit_admission(value: Option<&str>, ram_gib: Option<u64>, cap: u64) -> bool {
    cap != 0 && match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => cap <= 32 << 30 || ram_gib.is_some_and(|ram| ram <= 24),
    }
}

fn at_percent(bytes: u64, cap: u64, percent: u64) -> bool {
    u128::from(bytes) * 100 >= u128::from(cap) * u128::from(percent)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Loc {
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        (RECORD_HEAD + self.path_len as usize + self.len as usize) as u64
    }
}

struct Entry {
    key: Key,
    path: Box<str>,
    bytes: Kept,
}

static STORE: OnceLock<Store> = OnceLock::new();

fn parse_cap_bytes(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CAP_GB)
        .saturating_mul(1 << 30)
}

fn parse_zlib_cap_bytes(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_ZLIB_CAP_MB)
        .saturating_mul(1 << 20)
}

fn retention_floor(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20))
        .filter(|&bytes| bytes >= 2 << 30)
        .unwrap_or(4 << 30)
}

fn disk_budget(free: u64, floor: u64) -> u64 {
    if free == u64::MAX {
        return 0;
    }
    free.saturating_sub(floor).saturating_sub(DISK_MARGIN)
}

fn zlib_persist_setting(raw: Option<&str>) -> bool {
    matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true"))
}

fn zlib_persist() -> bool {
    static PERSIST: OnceLock<bool> = OnceLock::new();
    *PERSIST.get_or_init(|| {
        let on = zlib_persist_setting(std::env::var("LARP_DSTORAGE_ZLIB_PERSIST").ok().as_deref());
        if on {
            tracing::info!("dstorage store: plain zlib results of 16 KiB or more persist (LARP_DSTORAGE_ZLIB_PERSIST)");
        }
        on
    })
}

/// Disables further writes and drops any queued entries under `store.queue`'s
/// lock so no racing producer can push an entry after the queue is cleared.
fn stop_writing_with(store: &Store, writing: &AtomicBool) {
    let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
    writing.store(false, Release);
    queue.clear();
}

/// Marks store startup as failed, disables writes, and drains any entries
/// queued while `STATE == LOADING` so their decoded buffers are not leaked
/// for the rest of the process lifetime.
fn fail_open_with(store: &Store, state: &AtomicU8, writing: &AtomicBool) {
    state.store(FAILED, Release);
    stop_writing_with(store, writing);
}

/// Enqueues `entry` if writing is still enabled under `store.queue`'s lock.
/// Returns `false` (dropping `entry` immediately) once `stop_writing_with`
/// has disabled writes.
fn enqueue_entry(store: &Store, writing: &AtomicBool, entry: Entry) -> bool {
    let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
    if !writing.load(Acquire) {
        return false;
    }
    queue.push_back(entry);
    drop(queue);
    store.wake.notify_one();
    true
}

/// Keeps decoded results in `dir` (a folder of the cache) across runs. The
/// store is read on a thread of its own; until it is, nothing is served.
pub(crate) fn open(dir: PathBuf) {
    let cap = parse_cap_bytes(std::env::var("LARP_DSTORAGE_CACHE_GB").ok().as_deref());
    let mut store = Store::new(&dir, cap);
    store.zlib_cap = parse_zlib_cap_bytes(std::env::var("LARP_DSTORAGE_ZLIB_CAP_MB").ok().as_deref());
    store.free_floor =
        zlib_persist().then(|| retention_floor(std::env::var("LARP_KEEP_MIN_FREE_MB").ok().as_deref()));
    if STORE.set(store).is_err() {
        return;
    }
    STATE.store(LOADING, Release);
    let started = std::thread::Builder::new()
        .name("dstorage store".into())
        .spawn(move || {
            let Some(store) = STORE.get() else { return };
            match load(store, &dir) {
                Ok(files) => {
                    STATE.store(READY, Release);
                    tracing::info!(two_hit = !store.ghost.slots.is_empty(), "dstorage store: serving active generation");
                    let files = maintain(
                        store, &dir, files, &WRITING, || super::super::storage::disk_free(&dir),
                        |_| Ok(()),
                    );
                    if files.writable {
                        write(store, files);
                    } else {
                        stop_writing_with(store, &WRITING);
                    }
                }
                Err(error) => {
                    fail_open_with(store, &STATE, &WRITING);
                    tracing::warn!(dir = %dir.display(), %error, "dstorage store: cannot be opened; nothing is stored or served");
                }
            }
        });
    if started.is_err() {
        if let Some(store) = STORE.get() {
            fail_open_with(store, &STATE, &WRITING);
        } else {
            STATE.store(FAILED, Release);
            WRITING.store(false, Release);
        }
    }
}

/// The store's identity: its format and the decoder (its source and
/// tables), which fix an entry's bytes. A change to what a key means or
/// to the stages before the decoder (`super::unpacked_source`) raises
/// [`FORMAT`].
fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&FORMAT.to_le_bytes());
    for part in larp_formats::bcpack::IDENTITY {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    // the A/B switch changes what the decoder writes for BC7
    hash.update(&[u8::from(larp_formats::bcpack::old_bc7_reading())]);
    *hash.finalize().as_bytes()
}

/// The open data and index files and where each ends.
struct Files {
    data: std::fs::File,
    index: std::fs::File,
    data_end: u64,
    index_end: u64,
    zlib_bytes: u64,
    writer_lock: Option<std::fs::File>,
    writable: bool,
    unavailable: Vec<PathBuf>,
}

fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        match file.seek_read(out, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        match file.seek_write(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                bytes = &bytes[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn generations(dir: &Path) -> std::io::Result<Vec<(u64, PathBuf)>> {
    let mut found = std::fs::read_dir(dir)?.filter_map(|entry| {
        let entry = entry.ok()?;
        let filename = entry.file_name();
        let hex = filename.to_str()?.strip_prefix(GEN_PREFIX)?;
        if hex.len() != 16 || !entry.file_type().ok()?.is_dir() {
            return None;
        }
        Some((u64::from_str_radix(hex, 16).ok()?, entry.path()))
    }).collect::<Vec<_>>();
    found.sort_unstable_by_key(|(number, _)| std::cmp::Reverse(*number));
    Ok(found)
}

fn load(store: &Store, dir: &Path) -> std::io::Result<Files> {
    // Hold one lock across generation selection, maintenance and append.
    // Older writers also conflict with write handles on the legacy pair.
    let lock = open_store_file(&dir.join("writer.lock"), true)?;
    let mut found = None;
    let mut unavailable = Vec::new();
    for (_, path) in generations(dir)? {
        match load_pair(&path, false) {
            Ok((files, map)) => {
                found = Some((path, files, map));
                break;
            }
            Err(error) => {
                tracing::warn!(generation = %path.display(), %error, "dstorage store: generation unavailable");
                if !matches!(error.kind(), std::io::ErrorKind::InvalidData | std::io::ErrorKind::NotFound) {
                    // A sharing or I/O failure is not evidence this generation is stale.
                    unavailable.push(path);
                }
            }
        }
    }
    let (path, mut files, map) = match found {
        Some(found) => found,
        None => {
            let (files, map) = load_pair(dir, true)?;
            (dir.to_owned(), files, map)
        }
    };
    files.writer_lock = Some(lock);
    files.unavailable = unavailable;
    store.activate(&path, &files, map);
    Ok(files)
}

/// Runs on the only writer after the active index is serving hits. Readers
/// keep using their original file and offsets until the new pair is installed.
/// We leave that predecessor in place for reads already in flight, and GC it
/// under the writer lock on the next launch.
fn maintain(
    store: &Store,
    dir: &Path,
    mut files: Files,
    writing: &AtomicBool,
    free_disk: impl FnOnce() -> u64,
    mut checkpoint: impl FnMut(CompactionStep) -> std::io::Result<()>,
) -> Files {
    debug_assert!(files.writer_lock.is_some());
    let Ok(generations) = generations(dir) else { return files };
    let next = generations.first().map_or(Some(1), |(number, _)| number.checked_add(1));
    let active = store.active.read().unwrap_or_else(|e| e.into_inner()).data.clone();
    let active = active.parent().unwrap_or(dir);
    gc(dir, active, &generations, &files.unavailable);

    let Some(retention) = Retention::after(&files, store.cap, store.zlib_cap) else { return files };
    let Some(next) = next else { return files };
    let active = store.current();
    if active.index.is_empty() {
        return files;
    }
    // No writer drains the queue during the rewrite. Clear any entries
    // admitted while loading and close admission under the enqueue lock.
    stop_writing_with(store, writing);
    let map = active.index.snapshot();
    drop(active);
    let original_bytes = files.data_end;
    let start = Instant::now();
    tracing::info!(original_bytes, "dstorage store: compacting while serving active generation");
    let mut published = false;
    let result = compact_background(dir, next, &files, &map, retention, free_disk(), |step| {
        published |= step == CompactionStep::Published;
        checkpoint(step)
    });
    drop(map);
    let files = match result {
        Ok((published, mut trimmed, kept)) => {
            let compacted_bytes = trimmed.data_end;
            trimmed.writer_lock = files.writer_lock.take();
            store.activate(&published, &trimmed, kept);
            tracing::info!(original_bytes, compacted_bytes, ms = start.elapsed().as_millis() as u64,
                "dstorage store: serving compacted generation");
            trimmed
        }
        Err(error) => {
            // If the committed pair cannot be reopened, keep serving read
            // hits on the predecessor and resume writes on the next launch.
            files.writable = !published;
            tracing::warn!(%error, original_bytes, published, ms = start.elapsed().as_millis() as u64,
                "dstorage store: compaction deferred; keeping current read generation");
            files
        }
    };
    if files.writable {
        writing.store(true, Release);
    }
    files
}

fn gc(dir: &Path, active: &Path, generations: &[(u64, PathBuf)], unavailable: &[PathBuf]) {
    let remove = |path: &Path, result: std::io::Result<()>| {
        if let Err(error) = result && error.kind() != std::io::ErrorKind::NotFound {
            tracing::debug!(path = %path.display(), %error, "dstorage store: stale cache cleanup deferred");
        }
    };
    let staging = dir.join(COMPACTION_STAGING);
    remove(&staging, std::fs::remove_dir_all(&staging));
    for (_, path) in generations {
        if path != active && !unavailable.contains(path) {
            remove(path, std::fs::remove_dir_all(path));
        }
    }
    if active != dir {
        for name in ["data.bin", "index.bin"] {
            let path = dir.join(name);
            remove(&path, std::fs::remove_file(&path));
        }
    }
}

fn compact_background(
    dir: &Path, next: u64, files: &Files, map: &IndexMap, retention: Retention, free: u64,
    checkpoint: impl FnMut(CompactionStep) -> std::io::Result<()>,
) -> std::io::Result<(PathBuf, Files, IndexMap)> {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN, THREAD_MODE_BACKGROUND_END};
    struct RestorePriority(bool);
    impl Drop for RestorePriority {
        fn drop(&mut self) {
            if self.0 {
                // SAFETY: restoring priority on our own thread.
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END) };
            }
        }
    }
    // SAFETY: priority hint on our own thread. Failure leaves normal priority.
    let _priority = RestorePriority(unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) } != 0);
    compact(dir, next, files, map, retention, free, checkpoint)
}

fn open_store_file(path: &Path, create: bool) -> std::io::Result<std::fs::File> {
    OpenOptions::new().read(true).write(true).create(create).truncate(false)
        .share_mode(FILE_SHARE_READ).open(path)
}

fn store_header() -> [u8; HEADER as usize] {
    let mut header = [0; HEADER as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..].copy_from_slice(&identity());
    header
}

/// Reads one data/index pair. Only the original legacy path can be created
/// or reset, so an incomplete generation never shadows its predecessor.
fn load_pair(dir: &Path, create: bool) -> std::io::Result<(Files, IndexMap)> {
    let data = open_store_file(&dir.join("data.bin"), create)?;
    let index = open_store_file(&dir.join("index.bin"), create)?;
    let header = store_header();
    let ours = |file: &std::fs::File| {
        let mut found = [0u8; HEADER as usize];
        read_all_at(file, &mut found, 0).is_ok() && found == header
    };
    if !(ours(&data) && ours(&index)) {
        if !create {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "store generation header"));
        }
        let had = data.metadata()?.len();
        data.set_len(0)?;
        index.set_len(0)?;
        write_all_at(&data, &header, 0)?;
        write_all_at(&index, &header, 0)?;
        tracing::info!(
            dir = %dir.display(),
            emptied_mb = had >> 20,
            "dstorage store: new (another decoder, format or none before)"
        );
        return Ok((Files {
            data,
            index,
            data_end: HEADER,
            index_end: HEADER,
            zlib_bytes: 0,
            writer_lock: None,
            writable: true,
            unavailable: Vec::new(),
        }, IndexMap::default()));
    }
    let data_len = data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let whole = (index_len - HEADER) as usize / INDEX_RECORD;
    let mut map = IndexMap::with_capacity_and_hasher(whole, Default::default());
    let (mut data_end, mut bad, mut zlib_bytes) = (HEADER, 0u64, 0u64);
    let mut chunk = vec![0u8; INDEX_CHUNK_RECORDS.min(whole.max(1)) * INDEX_RECORD];
    let mut remaining = whole;
    let mut at = HEADER;
    while remaining > 0 {
        let take = remaining.min(INDEX_CHUNK_RECORDS);
        let bytes = take * INDEX_RECORD;
        read_all_at(&index, &mut chunk[..bytes], at)?;
        for record in chunk[..bytes].chunks_exact(INDEX_RECORD) {
            let word = |off: usize| u32::from_le_bytes(record[off..off + 4].try_into().unwrap_or_default());
            let own = word(INDEX_RECORD - 4);
            let loc = Loc {
                offset: u64::from_le_bytes(record[KEY..KEY + 8].try_into().unwrap_or_default()),
                path_len: word(KEY + 8),
                len: word(KEY + 12),
                crc: word(KEY + 16),
            };
            if zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]) != own
                || loc.offset < HEADER
                || loc.offset.saturating_add(loc.record_len()) > data_len
            {
                bad += 1;
                continue;
            }
            let key = Key(record[..KEY].try_into().unwrap_or([0; KEY]));
            if key.plain_zlib() {
                zlib_bytes = zlib_bytes.saturating_add(loc.record_len());
            }
            // A later record of a key (one stored again after a bad read) wins.
            map.insert(key, loc);
            data_end = data_end.max(loc.offset + loc.record_len());
        }
        remaining -= take;
        at += bytes as u64;
    }
    let index_end = HEADER + (whole * INDEX_RECORD) as u64;
    if index_len > index_end {
        index.set_len(index_end)?;
    }
    if data_len > data_end {
        data.set_len(data_end)?;
    }
    tracing::info!(
        dir = %dir.display(),
        entries = map.len(),
        mb = data_end >> 20,
        bad_records = bad,
        torn_index_bytes = index_len - index_end,
        unindexed_data_bytes = data_len - data_end,
        "dstorage store: read"
    );
    Ok((Files {
        data,
        index,
        data_end,
        index_end,
        zlib_bytes,
        writer_lock: None,
            writable: true,
            unavailable: Vec::new(),
    }, map))
}

fn index_record(key: &Key, loc: Loc) -> [u8; INDEX_RECORD] {
    let mut record = [0u8; INDEX_RECORD];
    record[..KEY].copy_from_slice(&key.0);
    record[KEY..KEY + 8].copy_from_slice(&loc.offset.to_le_bytes());
    record[KEY + 8..KEY + 12].copy_from_slice(&loc.path_len.to_le_bytes());
    record[KEY + 12..KEY + 16].copy_from_slice(&loc.len.to_le_bytes());
    record[KEY + 16..KEY + 20].copy_from_slice(&loc.crc.to_le_bytes());
    let own = zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]);
    record[INDEX_RECORD - 4..].copy_from_slice(&own.to_le_bytes());

    record
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Retention {
    bcpack_end: u64,
    zlib_bytes: u64,
}

impl Retention {
    const KEEP_ALL: Self = Self { bcpack_end: u64::MAX, zlib_bytes: u64::MAX };

    fn after(files: &Files, cap: u64, zlib_cap: u64) -> Option<Self> {
        let bcpack_bytes = files.data_end.saturating_sub(files.zlib_bytes);
        let bcpack_full = cap > HEADER * 2 && at_percent(bcpack_bytes, cap, AUTO_TRIM_TRIGGER_PCT);
        let zlib_full = files.zlib_bytes > 0 && at_percent(files.zlib_bytes, zlib_cap, AUTO_TRIM_TRIGGER_PCT);
        let mut retention = Self::KEEP_ALL;
        if bcpack_full {
            retention.bcpack_end = trim_target(cap).max(HEADER + 1);
        }
        if zlib_full {
            retention.zlib_bytes = trim_target(zlib_cap);
        }
        (bcpack_full || zlib_full).then_some(retention)
    }
}

fn trim_target(cap: u64) -> u64 {
    (u128::from(cap) * u128::from(AUTO_TRIM_TARGET_PCT) / 100) as u64
}

fn select_kept_entries(map: &IndexMap, retention: Retention) -> Vec<(Key, Loc)> {
    let target_end = retention.bcpack_end.max(HEADER + 1);
    let small_budget = HEADER + (target_end - HEADER) / 3;
    let mut all: Vec<(Key, Loc)> = map.iter().map(|(&k, &v)| (k, v)).collect();
    // Newest first by offset so recently used areas and recently written items survive.
    all.sort_unstable_by(|a, b| b.1.offset.cmp(&a.1.offset));

    let mut chosen = vec![false; all.len()];
    let mut zlib_running = 0u64;
    for (i, (key, loc)) in all.iter().enumerate() {
        if !key.plain_zlib() {
            continue;
        }
        let next = zlib_running.saturating_add(loc.record_len());
        if next <= retention.zlib_bytes {
            chosen[i] = true;
            zlib_running = next;
        }
    }
    let mut running = HEADER;
    // Pass 1: preserve small hot entries (<= 64 KiB) up to 1/3 of target budget.
    for (i, (key, loc)) in all.iter().enumerate() {
        if key.plain_zlib() || loc.len as usize > LARGE_ADMISSION_BYTES {
            continue;
        }
        let next = running.saturating_add(loc.record_len());
        if next <= small_budget {
            chosen[i] = true;
            running = next;
        }
    }
    for (i, (key, loc)) in all.iter().enumerate() {
        if chosen[i] || key.plain_zlib() {
            continue;
        }
        let next = running.saturating_add(loc.record_len());
        if next <= target_end {
            chosen[i] = true;
            running = next;
        }
    }
    let mut kept: Vec<(Key, Loc)> = all
        .into_iter()
        .enumerate()
        .filter_map(|(i, item)| chosen[i].then_some(item))
        .collect();
    // Preserve ascending original offset order for sequential writes and reads.
    kept.sort_unstable_by(|a, b| a.1.offset.cmp(&b.1.offset));
    kept
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompactionStep {
    Created, HeaderData, HeaderIndex, RecordData, RecordIndex,
    FlushedData, FlushedIndex, Validated, Published, Reopened,
}

/// Publishes data and index together by renaming their directory. The
/// source directory is on the same volume. Startup ignores that name,
/// including after a crash during any copy, flush or validation step.
fn compact(
    root: &Path,
    generation: u64,
    source: &Files,
    map: &IndexMap,
    retention: Retention,
    free: u64,
    mut checkpoint: impl FnMut(CompactionStep) -> std::io::Result<()>,
) -> std::io::Result<(PathBuf, Files, IndexMap)> {
    let chosen = select_kept_entries(map, retention);
    if chosen.is_empty() {
        return Err(std::io::Error::other("no cache records fit compaction target"));
    }
    let bytes = HEADER * 2 + chosen.iter().map(|(_, loc)| loc.record_len() + INDEX_RECORD as u64).sum::<u64>();
    if free == u64::MAX || free.saturating_sub(REWRITE_DISK_RESERVE) < bytes {
        return Err(std::io::Error::other("insufficient disk space for a cache rewrite"));
    }

    let staging = root.join(COMPACTION_STAGING);
    remove_unpublished(&staging)?;
    std::fs::create_dir(&staging)?;
    let published = root.join(format!("{GEN_PREFIX}{generation:016x}"));
    let result = (|| {
        checkpoint(CompactionStep::Created)?;
        let data = open_store_file(&staging.join("data.bin"), true)?;
        let index = open_store_file(&staging.join("index.bin"), true)?;
        let header = store_header();
        write_all_at(&data, &header, 0)?;
        checkpoint(CompactionStep::HeaderData)?;
        write_all_at(&index, &header, 0)?;
        checkpoint(CompactionStep::HeaderIndex)?;
        let (mut data_end, mut index_end) = (HEADER, HEADER);
        let mut expected = IndexMap::with_capacity_and_hasher(chosen.len(), Default::default());
        let mut scratch = vec![0; 1 << 20];
        for (key, old) in chosen {
            let mut copied = 0;
            while copied < old.record_len() {
                let n = (old.record_len() - copied).min(scratch.len() as u64) as usize;
                read_all_at(&source.data, &mut scratch[..n], old.offset + copied)?;
                write_all_at(&data, &scratch[..n], data_end + copied)?;
                copied += n as u64;
            }
            checkpoint(CompactionStep::RecordData)?;
            let loc = Loc { offset: data_end, ..old };
            write_all_at(&index, &index_record(&key, loc), index_end)?;
            checkpoint(CompactionStep::RecordIndex)?;
            data_end += loc.record_len();
            index_end += INDEX_RECORD as u64;
            expected.insert(key, loc);
        }
        data.sync_all()?;
        checkpoint(CompactionStep::FlushedData)?;
        index.sync_all()?;
        checkpoint(CompactionStep::FlushedIndex)?;
        drop((data, index));

        let (check, records) = load_pair(&staging, false)?;
        if records != expected || check.data_end != data_end || check.index_end != index_end {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "compacted index mismatch"));
        }
        drop(expected);
        for (key, loc) in &records {
            validate_compacted_record(&check.data, key, *loc, &mut scratch)?;
        }
        drop((check, records));
        checkpoint(CompactionStep::Validated)?;
        publish_generation(&staging, &published)?;
        // Publication is the commit point. A recoverable error after it
        // cannot make the old generation the active writer again.
        let publication = checkpoint(CompactionStep::Published);
        let (files, records) = load_pair(&published, false).or_else(|_| load_pair(&published, false))?;
        let reopen = checkpoint(CompactionStep::Reopened);
        if let Err(error) = publication.and(reopen) {
            tracing::warn!(%error, "dstorage store: recovered published generation");
        }
        Ok((published, files, records))
    })();
    if result.is_err() {
        let _ = remove_unpublished(&staging);
    }
    result
}

fn validate_compacted_record(
    file: &std::fs::File,
    key: &Key,
    loc: Loc,
    scratch: &mut [u8],
) -> std::io::Result<()> {
    let corrupt = || std::io::Error::new(std::io::ErrorKind::InvalidData, "compacted record mismatch");
    let mut head = [0; RECORD_HEAD];
    read_all_at(file, &mut head, loc.offset)?;
    if head[..4] != RECORD_MAGIC.to_le_bytes() || head[4..8] != loc.path_len.to_le_bytes() || head[8..] != key.0 {
        return Err(corrupt());
    }
    let mut crc = 0;
    let mut at = loc.offset + RECORD_HEAD as u64 + u64::from(loc.path_len);
    let mut remaining = loc.len as usize;
    while remaining > 0 {
        let n = remaining.min(scratch.len());
        read_all_at(file, &mut scratch[..n], at)?;
        crc = zlib_rs::crc32::crc32(crc, &scratch[..n]);
        at += n as u64;
        remaining -= n;
    }
    if crc != loc.crc {
        return Err(corrupt());
    }
    Ok(())
}

fn remove_unpublished(staging: &Path) -> std::io::Result<()> {
    match std::fs::remove_dir_all(staging) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

fn publish_generation(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
    let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<u16>>();
    let from = wide(from);
    let to = wide(to);
    // SAFETY: both strings are NUL terminated and in the same parent directory.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
enum WriteOutcome {
    Stored,
    Duplicate,
    OverCap,
    Oversized,
}

#[cfg(test)]
fn append_entry(
    store: &Store,
    files: &mut Files,
    entry: &Entry,
    write_buf: &mut Vec<u8>,
) -> std::io::Result<WriteOutcome> {
    let appended = append_batch(store, files, std::slice::from_ref(entry), write_buf, &mut Vec::new())?;
    Ok(if appended.stored > 0 {
        WriteOutcome::Stored
    } else if appended.duplicates > 0 {
        WriteOutcome::Duplicate
    } else if appended.oversized > 0 {
        WriteOutcome::Oversized
    } else {
        WriteOutcome::OverCap
    })
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Appended {
    stored: u64,
    stored_bytes: u64,
    duplicates: u64,
    over_cap: u64,
    bcpack_over_cap: u64,
    oversized: u64,
    no_space: u64,
}

impl Appended {
    fn count(&self, store: &Store) {
        STORED.fetch_add(self.stored, Relaxed);
        STORED_BYTES.fetch_add(self.stored_bytes, Relaxed);
        DUPLICATES.fetch_add(self.duplicates, Relaxed);
        DROPPED.fetch_add(self.oversized, Relaxed);
        OVER_CAP.fetch_add(self.over_cap + self.no_space, Relaxed);
        if self.bcpack_over_cap > 0 && !FULL.swap(true, Relaxed) {
            tracing::debug!(
                cap_gb = store.cap >> 30,
                "dstorage store: full (LARP_DSTORAGE_CACHE_GB); nothing more is stored"
            );
        }
    }
}

fn append_batch(
    store: &Store,
    files: &mut Files,
    batch: &[Entry],
    write_buf: &mut Vec<u8>,
    index_buf: &mut Vec<u8>,
) -> std::io::Result<Appended> {
    append_batch_with(store, files, batch, write_buf, index_buf, super::super::storage::disk_free, write_all_at)
}

fn append_batch_with(
    store: &Store,
    files: &mut Files,
    batch: &[Entry],
    write_buf: &mut Vec<u8>,
    index_buf: &mut Vec<u8>,
    disk_free: impl FnOnce(&Path) -> u64,
    write_at: impl Fn(&std::fs::File, &[u8], u64) -> std::io::Result<()>,
) -> std::io::Result<Appended> {
    let flush_data = |buf: &mut Vec<u8>, end: u64| -> std::io::Result<()> {
        if !buf.is_empty() {
            write_at(&files.data, buf, end - buf.len() as u64)?;
            buf.clear();
        }
        Ok(())
    };
    let active = store.current();
    let mut appended = Appended::default();
    let mut pending: Vec<&Entry> = Vec::with_capacity(batch.len());
    for entry in batch {
        if active.index.contains_key(&entry.key) || pending.iter().any(|earlier| earlier.key == entry.key) {
            appended.duplicates += 1;
        } else {
            pending.push(entry);
        }
    }
    if pending.is_empty() {
        return Ok(appended);
    }

    write_buf.clear();
    index_buf.clear();
    index_buf.reserve(pending.len() * INDEX_RECORD);
    let mut committed: Vec<(Key, Loc)> = Vec::with_capacity(pending.len());
    let mut available = store
        .free_floor
        .map(|floor| disk_budget(disk_free(active.data.parent().unwrap_or(Path::new("."))), floor));
    let mut next_data_end = files.data_end;
    let mut zlib_bytes = files.zlib_bytes;

    for entry in pending {
        let bytes = &entry.bytes.0;
        let (Ok(path_len), Ok(len)) = (u32::try_from(entry.path.len()), u32::try_from(bytes.len())) else {
            appended.oversized += 1;
            continue;
        };
        let head_len = RECORD_HEAD + entry.path.len();
        let record_len = head_len as u64 + u64::from(len);
        let plain_zlib = entry.key.plain_zlib();
        let remaining = if plain_zlib {
            store.zlib_cap.saturating_sub(zlib_bytes)
        } else {
            store.cap.saturating_sub(next_data_end.saturating_sub(zlib_bytes))
        };
        if record_len > remaining {
            appended.over_cap += 1;
            appended.bcpack_over_cap += u64::from(!plain_zlib);
            continue;
        }
        let growth = record_len + INDEX_RECORD as u64;
        if let Some(available) = &mut available {
            if growth > *available {
                if !store.low_space_logged.swap(true, Relaxed) {
                    tracing::warn!(
                        floor_mb = store.free_floor.unwrap_or(0) >> 20,
                        "dstorage store: insufficient or unknown free space (LARP_KEEP_MIN_FREE_MB), skipping writes"
                    );
                }
                appended.no_space += 1;
                continue;
            }
            *available -= growth;
        }
        if plain_zlib {
            zlib_bytes += record_len;
        }
        let loc = Loc {
            offset: next_data_end,
            path_len,
            len,
            crc: zlib_rs::crc32::crc32(0, bytes),
        };
        let merge = bytes.len() <= WRITE_MERGE_MAX;
        let buffered = if merge { head_len + bytes.len() } else { head_len };
        if write_buf.len() + buffered > WRITE_GROUP_BYTES {
            flush_data(write_buf, loc.offset)?;
        }
        write_buf.reserve(buffered);
        write_buf.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        write_buf.extend_from_slice(&loc.path_len.to_le_bytes());
        write_buf.extend_from_slice(&entry.key.0);
        write_buf.extend_from_slice(entry.path.as_bytes());
        if merge {
            write_buf.extend_from_slice(bytes);
        } else {
            let payload_at = loc.offset + head_len as u64;
            flush_data(write_buf, payload_at)?;
            write_at(&files.data, bytes, payload_at)?;
        }
        index_buf.extend_from_slice(&index_record(&entry.key, loc));
        next_data_end += loc.record_len();
        appended.stored_bytes += u64::from(loc.len);
        committed.push((entry.key, loc));
    }

    flush_data(write_buf, next_data_end)?;
    if write_buf.capacity() > SCRATCH_RETAIN_CAP {
        *write_buf = Vec::new();
    }
    if committed.is_empty() {
        return Ok(appended);
    }

    write_at(&files.index, index_buf, files.index_end)?;
    files.data_end = next_data_end;
    files.index_end += index_buf.len() as u64;
    files.zlib_bytes = zlib_bytes;
    appended.stored = committed.len() as u64;
    let added = active.index.publish(&mut committed);
    ENTRIES.fetch_add(added as u64, Relaxed);
    store.publish_usage(files.data_end, files.zlib_bytes);
    Ok(appended)
}

fn take_batch(queue: &mut VecDeque<Entry>, batch: &mut Vec<Entry>) {
    let mut bytes = 0;
    let mut count = 0;
    for entry in queue.iter().take(WRITE_BATCH_MAX) {
        let next = bytes + entry.bytes.0.len();
        if count != 0 && next > WRITE_BATCH_BYTES {
            break;
        }
        bytes = next;
        count += 1;
    }
    batch.extend(queue.drain(..count));
}

fn write(store: &Store, mut files: Files) {
    let mut write_buf = Vec::new();
    let mut index_buf = Vec::new();
    let mut batch = Vec::with_capacity(WRITE_BATCH_MAX);
    loop {
        batch.clear();
        {
            let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !WRITING.load(Acquire) {
                    queue.clear();
                    return;
                }
                if !queue.is_empty() {
                    take_batch(&mut queue, &mut batch);
                    break;
                }
                queue = store.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        }
        match append_batch(store, &mut files, &batch, &mut write_buf, &mut index_buf) {
            Ok(appended) => appended.count(store),
            Err(error) => {
                tracing::warn!(%error, "dstorage store: a write failed; nothing more is stored in this run");
                stop_writing_with(store, &WRITING);
                return;
            }
        }
    }
}

/// A file the title opened, as the store tells it apart: its path as the
/// title gave it (lower case), its size and its modification time.
pub(crate) struct FileId {
    path: Box<str>,
    path_hash: u64,
    size: u64,
    time: u64,
}

impl FileId {
    pub(super) fn basename(&self) -> Option<&str> {
        self.path.rsplit(['/', '\\']).next()
    }

    pub(super) fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn of(path: &str, file: &std::fs::File) -> Option<FileId> {
        let meta = file.metadata().ok()?;
        let path: Box<str> = path.to_lowercase().into();
        Some(FileId {
            path_hash: fnv(path.as_bytes()),
            path,
            size: meta.file_size(),
            time: meta.last_write_time(),
        })
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// What decides a request's decoded bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key([u8; KEY]);

impl Hash for Key {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for chunk in self.0.chunks_exact(8) {
            state.write_u64(u64::from_le_bytes(chunk.try_into().unwrap_or_default()));
        }
    }
}

impl Key {
    fn plain_zlib(&self) -> bool {
        u32::from_le_bytes(self.0[44..].try_into().unwrap_or_default()) == ZLIB as u32
    }

    fn shard(&self) -> usize {
        let path = u64::from_le_bytes(self.0[..8].try_into().unwrap_or_default());
        let offset = u64::from_le_bytes(self.0[24..32].try_into().unwrap_or_default());
        ((path ^ offset).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SHARD_BITS)) as usize
    }

    fn of(file: &FileId, request: &Request) -> Key {
        let mut key = [0u8; KEY];
        let decoding = request.options & (ZLIB | BCPACK);
        let intermediate =
            if decoding & ZLIB != 0 && decoding & BCPACK != 0 { request.intermediate_size } else { 0 };
        let words = [file.path_hash, file.size, file.time, request.offset];
        for (i, w) in words.iter().enumerate() {
            key[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let small = [request.source_size, intermediate, request.destination_size, decoding as u32];
        for (i, w) in small.iter().enumerate() {
            key[32 + i * 4..36 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Key(key)
    }
}

/// A request the store could serve or keep.
pub(crate) struct Wanted<'a> {
    key: Key,
    file: &'a FileId,
}

/// The store's interest in a request: a BCPack request (with or without
/// zlib) from a file the store can tell apart, while the store is open.
pub(crate) fn wanted<'a>(request: &Request, file: Option<&'a FileId>) -> Option<Wanted<'a>> {
    if !eligible(request, zlib_persist()) {
        return None;
    }
    match STATE.load(Acquire) {
        LOADING | READY => {}
        _ => return None,
    }
    if request.options & MEMORY_SOURCE != 0 {
        MEMORY.fetch_add(1, Relaxed);
        return None;
    }
    let Some(file) = file else {
        UNKNOWN_FILE.fetch_add(1, Relaxed);
        return None;
    };
    Some(Wanted {
        key: Key::of(file, request),
        file,
    })
}

/// Per-thread reader handle and reusable scratch buffer for cache hits.
struct Reader {
    open: Option<(PathBuf, std::fs::File)>,
    scratch: Vec<u8>,
}

impl Reader {
    const fn new() -> Self {
        Self {
            open: None,
            scratch: Vec::new(),
        }
    }

    fn file_for(&mut self, path: &Path) -> Option<&std::fs::File> {
        let matches = self.open.as_ref().is_some_and(|(p, _)| p == path);
        if !matches {
            self.open = OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
                .open(path)
                .ok()
                .map(|file| (path.to_path_buf(), file));
        }
        self.open.as_ref().map(|(_, file)| file)
    }

    fn return_scratch(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= SCRATCH_RETAIN_CAP && buf.capacity() > self.scratch.capacity() {
            self.scratch = buf;
        }
    }
}

thread_local! {
    static READER: RefCell<Reader> = const { RefCell::new(Reader::new()) };
}

/// A stored result read back: the thread-local scratch buffer returned on
/// drop, and the slice of decoded bytes inside it.
pub(crate) struct Stored {
    record: Vec<u8>,
    start: usize,
    end: usize,
}

impl Stored {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.record[self.start..self.end]
    }
}

impl Drop for Stored {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.record);
        if buf.capacity() <= SCRATCH_RETAIN_CAP && !buf.is_empty() {
            let _ = READER.try_with(|cell| {
                if let Ok(mut reader) = cell.try_borrow_mut() {
                    reader.return_scratch(buf);
                }
            });
        }
    }
}

/// Why a stored result was not served: this thread has no handle on the
/// data file, or the record did not check (dropped from the index).
enum Unread {
    NoReader,
    Bad,
}

/// Decoded bytes held for the writer; their room in its queue is given
/// back when they are dropped.
pub(crate) struct Kept(Vec<u8>);

fn eligible(request: &Request, persist: bool) -> bool {
    let bcpack = request.options & BCPACK != 0;
    bcpack || (persist && request.options & ZLIB != 0 && request.destination_size >= ZLIB_STORE_MIN_BYTES)
}

fn reserve_queue_bytes(pending: &AtomicU64, bytes: u64) -> bool {
    pending
        .fetch_update(Relaxed, Relaxed, |used| used.checked_add(bytes).filter(|&total| total <= QUEUE_BYTES))
        .is_ok()
}

impl Drop for Kept {
    fn drop(&mut self) {
        let n = self.0.len() as u64;
        drop(std::mem::take(&mut self.0));
        PENDING.fetch_sub(n, Relaxed);
    }
}

fn keep_in(store: &Store, key: &Key, path_len: usize, bytes: &[u8]) -> Option<Kept> {
    if key.plain_zlib() {
        let record = (RECORD_HEAD + path_len + bytes.len()) as u64;
        if record > store.zlib_cap.saturating_sub(store.zlib_bytes.load(Relaxed)) {
            OVER_CAP.fetch_add(1, Relaxed);
            return None;
        }
    } else {
        if FULL.load(Relaxed) {
            OVER_CAP.fetch_add(1, Relaxed);
            return None;
        }
        if !store.allows_keep(key, bytes.len(), store.bcpack_bytes()) {
            return None;
        }
    }
    let n = bytes.len() as u64;
    if !reserve_queue_bytes(&PENDING, n) {
        DROPPED.fetch_add(1, Relaxed);
        return None;
    }
    let mut copy = Vec::new();
    if copy.try_reserve_exact(bytes.len()).is_err() {
        PENDING.fetch_sub(n, Relaxed);
        DROPPED.fetch_add(1, Relaxed);
        return None;
    }
    copy.extend_from_slice(bytes);
    Some(Kept(copy))
}

impl Wanted<'_> {
    /// The stored result, checked, if there is one.
    pub(crate) fn get(&self) -> Option<Stored> {
        if STATE.load(Acquire) != READY {
            UNREADY.fetch_add(1, Relaxed);
            return None;
        }
        let store = STORE.get()?;
        self.get_from(store)
    }

    fn get_from(&self, store: &Store) -> Option<Stored> {
        let active = store.current();
        let Some(loc) = active.index.get(&self.key) else {
            MISSES.fetch_add(1, Relaxed);
            return None;
        };
        match self.read(&active.data, loc) {
            Ok(stored) => {
                HITS.fetch_add(1, Relaxed);
                HIT_BYTES.fetch_add(u64::from(loc.len), Relaxed);
                Some(stored)
            }
            Err(Unread::NoReader) => {
                UNREADY.fetch_add(1, Relaxed);
                None
            }
            Err(Unread::Bad) => {
                BAD.fetch_add(1, Relaxed);
                active.index.evict(&self.key, loc);
                None
            }
        }
    }

    /// Reads and checks the record at `loc`, through this thread's own
    /// handle on the snapshotted generation and reusable scratch buffer.
    fn read(&self, data: &Path, loc: Loc) -> Result<Stored, Unread> {
        let need = loc.record_len() as usize;
        let (mut record, read) = READER.with(|cell| {
            let mut reader = cell.borrow_mut();
            let mut record = std::mem::take(&mut reader.scratch);
            let Some(file) = reader.file_for(data) else {
                reader.return_scratch(record);
                return (Vec::new(), None);
            };
            if record.len() < need {
                record.resize(need, 0);
            }
            let ok = read_all_at(file, &mut record[..need], loc.offset).is_ok();
            (record, Some(ok))
        });
        let Some(read) = read else {
            return Err(Unread::NoReader);
        };
        let start = RECORD_HEAD + loc.path_len as usize;
        let slice = &record[..need];
        let ok = read
            && slice[..4] == RECORD_MAGIC.to_le_bytes()
            && slice[4..8] == loc.path_len.to_le_bytes()
            && slice[8..RECORD_HEAD] == self.key.0
            && slice[RECORD_HEAD..start] == *self.file.path.as_bytes()
            && zlib_rs::crc32::crc32(0, &slice[start..]) == loc.crc;
        if ok {
            Ok(Stored { record, start, end: need })
        } else {
            READER.with(|cell| cell.borrow_mut().return_scratch(std::mem::take(&mut record)));
            Err(Unread::Bad)
        }
    }

    /// A copy of `bytes` for the writer, if its queue has room for them.
    pub(crate) fn keep(&self, bytes: &[u8]) -> Option<Kept> {
        if !WRITING.load(Acquire) || STATE.load(Acquire) == FAILED {
            return None;
        }
        let store = STORE.get()?;
        keep_in(store, &self.key, self.file.path.len(), bytes)
    }

    /// Hands a request's decoded bytes (its decode and destination done) to
    /// the writer.
    pub(crate) fn put(self, bytes: Kept) {
        let Some(store) = STORE.get() else { return };
        let entry = Entry {
            key: self.key,
            path: self.file.path.clone(),
            bytes,
        };
        let _ = enqueue_entry(store, &WRITING, entry);
    }

    /// The check's result: the stored bytes against a decode of the same
    /// request (`None`: the decode failed). The first mismatches are said.
    pub(crate) fn checked(&self, request: &Request, stored: &[u8], decoded: Option<&[u8]>) {
        CHECKED.fetch_add(1, Relaxed);
        if decoded == Some(stored) {
            return;
        }
        let n = DIFFERENT.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let first = decoded.map(|d| d.iter().zip(stored).position(|(a, b)| a != b));
            tracing::warn!(
                mismatches = n,
                path = &*self.file.path,
                offset = request.offset,
                source_size = request.source_size,
                destination_size = request.destination_size,
                options = format_args!("{:#x}", request.options),
                stored = stored.len(),
                decoded = ?decoded.map(<[u8]>::len),
                first_difference = ?first,
                "dstorage store: a stored result differs from its decode"
            );
        }
    }
}

/// The store's line of the diagnostics report.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let state = match STATE.load(Acquire) {
        OFF => "off",
        LOADING => "being read",
        READY if FULL.load(Relaxed) => "full",
        READY if !WRITING.load(Acquire) => "on, not writing",
        READY => "on",
        _ => "failed",
    };
    let mb = |b: u64| b as f64 / 1e6;
    tracing::debug!(
        two_hit_admitted = take(&GHOST_ADMITTED),
        two_hit_refused = take(&GHOST_REFUSED),
        "dstorage store ({state}): BCPack requests served {} ({:.1} MB), not found {}, bad entries {}, \
         not looked up: memory source {}, store not read yet {}, file not known {}; stored {} ({:.1} MB), \
         already stored {}, not stored: writer's queue full {}, over the cap {}; in the store {} entries, \
         {:.2} GB; checked {}, different {}",
        take(&HITS),
        mb(take(&HIT_BYTES)),
        take(&MISSES),
        take(&BAD),
        take(&MEMORY),
        take(&UNREADY),
        take(&UNKNOWN_FILE),
        take(&STORED),
        mb(take(&STORED_BYTES)),
        take(&DUPLICATES),
        take(&DROPPED),
        take(&OVER_CAP),
        ENTRIES.load(Relaxed),
        DATA_END.load(Relaxed) as f64 / 1e9,
        take(&CHECKED),
        take(&DIFFERENT),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Relaxed);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!(
                "larp-dstorage-store-{label}-{}-{stamp}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = READER.try_with(|cell| {
                if let Ok(mut reader) = cell.try_borrow_mut()
                    && reader.open.as_ref().is_some_and(|(p, _)| p.starts_with(&self.0))
                {
                    reader.open = None;
                }
            });
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn fake_file(path: &str) -> FileId {
        let lower: Box<str> = path.to_lowercase().into();
        FileId {
            path_hash: fnv(lower.as_bytes()),
            path: lower,
            size: 123_456,
            time: 789_012,
        }
    }

    fn fake_key(file: &FileId, offset: u64, len: u32) -> Key {
        let req = Request {
            options: BCPACK,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: len,
            source: std::ptr::null(),
            offset,
            source_size: len / 2,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        Key::of(file, &req)
    }

    fn make_entry(file: &FileId, offset: u64, payload: Vec<u8>) -> Entry {
        let key = fake_key(file, offset, payload.len() as u32);
        PENDING.fetch_add(payload.len() as u64, Relaxed);
        Entry {
            key,
            path: file.path.clone(),
            bytes: Kept(payload),
        }
    }

    #[test]
    fn pending_writer_bytes_are_capped_at_64_mib() {
        let cap = 64 << 20;
        let pending = AtomicU64::new(0);
        assert!(!reserve_queue_bytes(&pending, cap + 1));
        assert_eq!(pending.load(Relaxed), 0);
        assert!(reserve_queue_bytes(&pending, cap - 1));
        assert!(reserve_queue_bytes(&pending, 1));
        assert!(!reserve_queue_bytes(&pending, 1));
        assert_eq!(pending.load(Relaxed), cap);
    }

    #[test]
    fn cap_parsing_saturates_without_overflow() {
        assert_eq!(parse_cap_bytes(None), DEFAULT_CAP_GB << 30);
        assert_eq!(parse_cap_bytes(Some("0")), 0);
        assert_eq!(parse_cap_bytes(Some(" 64 ")), 64 << 30);
        assert_eq!(parse_cap_bytes(Some("not-a-number")), DEFAULT_CAP_GB << 30);
        assert_eq!(parse_cap_bytes(Some("18446744073709551615")), u64::MAX);
    }

    #[test]
    fn admission_switches_at_sixty_percent_and_keeps_64k_on_first_hit() {
        let dir = TempDir::new("admission");
        let store = Store::new(&dir.0, 100 << 20);
        let file = fake_file("G:/data/ghost.rpf");
        let key = fake_key(&file, 0, 64 << 10);
        assert!(store.allows_keep(&key, 1 << 20, 59 << 20));
        assert!(store.allows_keep(&key, 64 << 10, 60 << 20));
        assert!(!store.allows_keep(&key, (64 << 10) + 1, 60 << 20));
        assert!(store.allows_keep(&key, (64 << 10) + 1, 60 << 20));
        assert_eq!(store.ghost.slots.len(), 65_536);
        assert!(two_hit_admission(None, Some(24), 256 << 30));
        assert!(two_hit_admission(None, Some(64), 32 << 30));
        assert!(!two_hit_admission(None, Some(64), 256 << 30));
        assert!(!two_hit_admission(None, None, 256 << 30));
        assert!(two_hit_admission(Some("1"), Some(64), 256 << 30));
        assert!(!two_hit_admission(Some("0"), Some(12), 32 << 30));
        assert!(!Store::new(&dir.0, 0).allows_keep(&key, 1, 0));
        assert!(!at_percent(u64::MAX / 2, u64::MAX, 60));
        assert!(at_percent(u64::MAX - 1, u64::MAX, 60));
    }

    #[test]
    fn compaction_failures_leave_an_intact_generation_at_every_checkpoint() {
        use CompactionStep::*;
        for (i, failure) in [Created, HeaderData, HeaderIndex, RecordData, RecordIndex,
            FlushedData, FlushedIndex, Validated, Published, Reopened].into_iter().enumerate() {
            let dir = TempDir::new(&format!("compact-{i}"));
            let cap = 10 << 20;
            let file = fake_file("G:/data/atomic.rpf");
            let store = Store::new(&dir.0, cap);
            let mut files = load(&store, &dir.0).unwrap();
            let mut buf = Vec::new();
            let mut keys = Vec::new();
            for i in 0..9u8 {
                let entry = make_entry(&file, u64::from(i) << 20, vec![i; 1 << 20]);
                assert!(matches!(append_entry(&store, &mut files, &entry, &mut buf).unwrap(), WriteOutcome::Stored));
                keys.push(entry.key);
            }
            let old_end = files.data_end;
            assert!(at_percent(old_end, cap, 85));
            let competing = Store::new(&dir.0, cap);
            assert!(load(&competing, &dir.0).is_err(), "second writer must be excluded");
            drop(files);

            let store = Store::new(&dir.0, cap);
            let files = load(&store, &dir.0).unwrap();
            let earlier = Wanted { file: &file, key: keys[0] };
            let latest = Wanted { file: &file, key: keys[8] };
            assert_eq!(earlier.get_from(&store).unwrap().bytes()[0], 0);
            let mut injected = false;
            let writing = AtomicBool::new(true);
            assert!(enqueue_entry(&store, &writing, make_entry(&file, 99, vec![0])));
            let files = maintain(&store, &dir.0, files, &writing, || 64 << 30, |step| {
                assert!(!writing.load(Acquire));
                assert!(!enqueue_entry(&store, &writing, make_entry(&file, 100, vec![1])));
                assert!(store.queue.lock().unwrap().is_empty());
                if step == failure {
                    // A read still uses the predecessor while any maintenance
                    // checkpoint is executing, including after publication.
                    assert_eq!(earlier.get_from(&store).unwrap().bytes()[0], 0);
                    injected = true;
                    return Err(std::io::Error::other("simulated interruption"));
                }
                Ok(())
            });
            assert!(injected, "{failure:?} checkpoint was not reached");
            assert!(files.writable);
            assert!(writing.load(Acquire));
            assert!(enqueue_entry(&store, &writing, make_entry(&file, 101, vec![2])));
            let committed = matches!(failure, Published | Reopened);
            assert_eq!(files.data_end < old_end, committed);
            assert_eq!(earlier.get_from(&store).is_none(), committed);
            assert_eq!(latest.get_from(&store).unwrap().bytes()[0], 8);
            drop(files);
            READER.with(|c| c.borrow_mut().open = None);

            // Model a crash that left the currently ignored staging directory.
            let abandoned = dir.0.join(COMPACTION_STAGING).join("unfinished");
            std::fs::create_dir_all(&abandoned).unwrap();
            std::fs::write(abandoned.join("partial"), b"torn").unwrap();
            let restart = Store::new(&dir.0, cap);
            let files = load(&restart, &dir.0).unwrap();
            let files = maintain(&restart, &dir.0, files, &writing, || 0, |_| Ok(()));
            assert!(!dir.0.join(COMPACTION_STAGING).exists());
            assert_eq!(earlier.get_from(&restart).is_none(), committed);
            assert_eq!(files.data_end < old_end, committed);
            assert_eq!(latest.get_from(&restart).unwrap().bytes(), vec![8; 1 << 20]);
            if committed {
                assert!(files.data_end <= cap / 2);
                assert!(!dir.0.join("data.bin").exists(), "GC must remove the legacy store");
                assert!(!dir.0.join("index.bin").exists());
            }
            READER.with(|c| c.borrow_mut().open = None);
        }
    }

    #[test]
    fn stale_generations_are_collected_under_the_writer_lock() {
        let dir = TempDir::new("stale-generations");
        let stale = dir.0.join(format!("{GEN_PREFIX}{:016x}", 17));
        std::fs::create_dir(&stale).unwrap();
        std::fs::write(stale.join("data.bin"), b"old decoder").unwrap();
        std::fs::write(stale.join("index.bin"), b"old decoder").unwrap();
        let store = Store::new(&dir.0, 10 << 20);
        let files = load(&store, &dir.0).unwrap();
        assert!(stale.exists(), "loading must not wait for GC");
        let writing = AtomicBool::new(true);
        let file = fake_file("G:/data/stale.rpf");
        assert!(enqueue_entry(&store, &writing, make_entry(&file, 0, vec![0])));
        let _files = maintain(&store, &dir.0, files, &writing, || 0, |_| Ok(()));
        assert!(writing.load(Acquire));
        assert_eq!(store.queue.lock().unwrap().len(), 1);
        assert!(!stale.exists());
        assert!(dir.0.join("data.bin").exists());
        assert!(dir.0.join("index.bin").exists());
    }

    #[test]
    fn compaction_cannot_publish_over_an_existing_generation() {
        let dir = TempDir::new("publication-conflict");
        let cap = 8 << 20;
        let store = Store::new(&dir.0, cap);
        let mut files = load(&store, &dir.0).unwrap();
        let file = fake_file("G:/data/conflict.rpf");
        let entry = make_entry(&file, 0, vec![0x7e; 64 << 10]);
        append_entry(&store, &mut files, &entry, &mut Vec::new()).unwrap();
        let collision = dir.0.join(format!("{GEN_PREFIX}{:016x}", 1));
        std::fs::create_dir(&collision).unwrap();
        let active = store.active.read().unwrap();
        let map = active.index.snapshot();
        assert!(compact(&dir.0, 1, &files, &map, Retention::KEEP_ALL, 64 << 30, |_| Ok(())).is_err());
        drop(active);
        assert!(collision.is_dir());
        assert!(!dir.0.join(COMPACTION_STAGING).exists());
        let wanted = Wanted { file: &file, key: entry.key };
        assert_eq!(wanted.get_from(&store).unwrap().bytes()[0], 0x7e);
        READER.with(|c| c.borrow_mut().open = None);
    }

    #[test]
    fn roundtrip_write_reload_and_read_small_and_large_entries() {
        let dir = TempDir::new("roundtrip");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).expect("load new store");
        let file = fake_file("G:\\data\\textures.rpf");

        let small: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
        let large: Vec<u8> = (0..(WRITE_MERGE_MAX + 8192))
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect();

        let e_small = make_entry(&file, 0x1000, small.clone());
        let e_large = make_entry(&file, 0x2000, large.clone());
        let mut write_buf = Vec::new();
        assert!(matches!(
            append_entry(&store, &mut files, &e_small, &mut write_buf).expect("write small"),
            WriteOutcome::Stored
        ));
        assert!(matches!(
            append_entry(&store, &mut files, &e_small, &mut write_buf).expect("dup small"),
            WriteOutcome::Duplicate
        ));
        assert!(matches!(
            append_entry(&store, &mut files, &e_large, &mut write_buf).expect("write large"),
            WriteOutcome::Stored
        ));

        let w_small = Wanted { key: e_small.key, file: &file };
        let w_large = Wanted { key: e_large.key, file: &file };
        assert_eq!(w_small.get_from(&store).expect("hit small").bytes(), small.as_slice());
        assert_eq!(w_large.get_from(&store).expect("hit large").bytes(), large.as_slice());

        // Append torn trailing bytes to both files and verify reload truncates cleanly.
        write_all_at(&files.index, &[0xAB; 13], files.index_end).expect("torn index");
        write_all_at(&files.data, &[0xCD; 77], files.data_end).expect("unindexed data");
        let expected_index_end = files.index_end;
        let expected_data_end = files.data_end;
        drop(files);
        READER.with(|c| c.borrow_mut().open = None);

        let reloaded = Store::new(&dir.0, 64 << 20);
        let reloaded_files = load(&reloaded, &dir.0).expect("reload store");
        assert_eq!(reloaded_files.index_end, expected_index_end);
        assert_eq!(reloaded_files.data_end, expected_data_end);
        assert_eq!(w_small.get_from(&reloaded).expect("reloaded small").bytes(), small.as_slice());
        assert_eq!(w_large.get_from(&reloaded).expect("reloaded large").bytes(), large.as_slice());
    }

    #[test]
    fn reader_scratch_buffer_reused_and_outlier_not_retained() {
        let dir = TempDir::new("scratch");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).expect("load store");
        let file = fake_file("G:\\data\\mips.rpf");

        let normal = vec![0x5Au8; 256 << 10];
        let scratch_cap = 1 << 20;
        assert_eq!(SCRATCH_RETAIN_CAP, scratch_cap);
        let outlier = vec![0xA5u8; scratch_cap + 4096];
        let e_normal = make_entry(&file, 0x100, normal.clone());
        let e_outlier = make_entry(&file, 0x200, outlier.clone());
        let mut write_buf = Vec::new();
        append_entry(&store, &mut files, &e_normal, &mut write_buf).expect("write normal");
        append_entry(&store, &mut files, &e_outlier, &mut write_buf).expect("write outlier");

        READER.with(|c| c.borrow_mut().scratch.clear());
        READER.with(|c| c.borrow_mut().scratch.shrink_to_fit());

        let w_normal = Wanted { key: e_normal.key, file: &file };
        let first_ptr = {
            let s = w_normal.get_from(&store).expect("first read");
            assert_eq!(s.bytes(), normal.as_slice());
            s.record.as_ptr() as usize
        };
        let second_ptr = {
            let s = w_normal.get_from(&store).expect("second read");
            assert_eq!(s.bytes(), normal.as_slice());
            s.record.as_ptr() as usize
        };
        assert_eq!(first_ptr, second_ptr, "steady-state cache hits must reuse the scratch buffer");

        let w_outlier = Wanted { key: e_outlier.key, file: &file };
        {
            let s = w_outlier.get_from(&store).expect("outlier read");
            assert_eq!(s.bytes(), outlier.as_slice());
            assert!(s.record.capacity() > SCRATCH_RETAIN_CAP);
        }
        let retained_cap = READER.with(|c| c.borrow().scratch.capacity());
        assert!(
            retained_cap <= SCRATCH_RETAIN_CAP,
            "oversized buffer ({retained_cap}) must not be retained in TLS"
        );
    }

    #[test]
    fn reader_recovers_after_transient_open_failure() {
        let dir = TempDir::new("recover");
        let store = Store::new(&dir.0, 16 << 20);
        let file = fake_file("G:\\data\\transient.rpf");
        let payload = vec![0x33u8; 4096];
        let entry = make_entry(&file, 0x400, payload.clone());
        let wanted = Wanted { key: entry.key, file: &file };

        // Before `data.bin` exists, `read` returns `NoReader` without permanently
        // poisoning the thread-local reader handle.
        let dummy_loc = Loc {
            offset: HEADER,
            path_len: file.path.len() as u32,
            len: payload.len() as u32,
            crc: zlib_rs::crc32::crc32(0, &payload),
        };
        assert!(matches!(wanted.read(&store.active.read().unwrap().data, dummy_loc), Err(Unread::NoReader)));

        // Once the store is created, the same thread immediately succeeds.
        let mut files = load(&store, &dir.0).expect("load store");
        let mut write_buf = Vec::new();
        append_entry(&store, &mut files, &entry, &mut write_buf).expect("write entry");
        let stored = wanted.get_from(&store).expect("reader must recover and hit");
        assert_eq!(stored.bytes(), payload.as_slice());
    }

    #[test]
    fn corrupt_record_evicted_without_affecting_other_keys() {
        let dir = TempDir::new("corrupt");
        let store = Store::new(&dir.0, 16 << 20);
        let mut files = load(&store, &dir.0).expect("load store");
        let file = fake_file("G:\\data\\crc.rpf");

        let a = vec![0x11u8; 1024];
        let b = vec![0x22u8; 1024];
        let e_a = make_entry(&file, 0x10, a);
        let e_b = make_entry(&file, 0x20, b.clone());
        let mut write_buf = Vec::new();
        append_entry(&store, &mut files, &e_a, &mut write_buf).expect("write a");
        append_entry(&store, &mut files, &e_b, &mut write_buf).expect("write b");

        // Flip one byte inside `a`'s payload.
        let loc_a = store.active.read().unwrap().index.get(&e_a.key).unwrap();
        let payload_at = loc_a.offset + (RECORD_HEAD + loc_a.path_len as usize) as u64;
        write_all_at(&files.data, &[0xFF], payload_at).expect("corrupt a");

        let w_a = Wanted { key: e_a.key, file: &file };
        let w_b = Wanted { key: e_b.key, file: &file };
        assert!(w_a.get_from(&store).is_none());
        assert!(!store.active.read().unwrap().index.contains_key(&e_a.key));
        assert_eq!(w_b.get_from(&store).expect("b intact").bytes(), b.as_slice());
    }

    #[test]
    fn streaming_index_load_spans_multiple_chunks() {
        let dir = TempDir::new("chunks");
        let count = INDEX_CHUNK_RECORDS + 37;
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).expect("load store");
        let file = fake_file("G:\\data\\many.rpf");
        let mut write_buf = Vec::new();
        let mut keys = Vec::with_capacity(count);
        for i in 0..count {
            let payload = vec![(i & 0xff) as u8; 64];
            let entry = make_entry(&file, (i as u64) * 64, payload);
            keys.push(entry.key);
            append_entry(&store, &mut files, &entry, &mut write_buf).expect("write");
        }
        drop(files);
        READER.with(|c| c.borrow_mut().open = None);

        let reloaded = Store::new(&dir.0, 64 << 20);
        let _files = load(&reloaded, &dir.0).expect("reload store");
        assert_eq!(reloaded.active.read().unwrap().index.len(), count);
        for &idx in &[0, INDEX_CHUNK_RECORDS - 1, INDEX_CHUNK_RECORDS, count - 1] {
            let w = Wanted { key: keys[idx], file: &file };
            let got = w.get_from(&reloaded).expect("entry present");
            assert_eq!(got.bytes(), vec![(idx & 0xff) as u8; 64].as_slice());
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_read_and_write_throughput() {
        use std::time::Instant;

        let dir = TempDir::new("bench");
        let store = Store::new(&dir.0, 256 << 20);
        let mut files = load(&store, &dir.0).expect("load store");
        let file = fake_file("G:\\data\\bench.rpf");

        // 1. Read benchmark: 512 KiB entry, 1,000 hits (512 MiB total).
        let payload_len = 512 << 10;
        let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 73 + 11) & 0xff) as u8).collect();
        let entry = make_entry(&file, 0x1000, payload);
        let mut write_buf = Vec::new();
        append_entry(&store, &mut files, &entry, &mut write_buf).expect("seed");
        let loc = store.active.read().unwrap().index.get(&entry.key).unwrap();
        let wanted = Wanted { key: entry.key, file: &file };
        let iters = 1000usize;

        // Baseline read (old implementation: fresh `vec![0u8; need]` every hit).
        let reader_file = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&*store.active.read().unwrap().data)
            .expect("open data");
        let start = RECORD_HEAD + loc.path_len as usize;
        let need = loc.record_len() as usize;
        let t0 = Instant::now();
        let mut sink = 0u64;
        for _ in 0..iters {
            let mut record = vec![0u8; need];
            read_all_at(&reader_file, &mut record, loc.offset).unwrap();
            assert_eq!(zlib_rs::crc32::crc32(0, &record[start..]), loc.crc);
            sink = sink.wrapping_add(u64::from(record[start]));
        }
        let old_read = t0.elapsed();

        // Optimized read (reused thread-local scratch buffer).
        let _ = wanted.get_from(&store).expect("warmup");
        let t1 = Instant::now();
        for _ in 0..iters {
            let s = wanted.get_from(&store).expect("hit");
            sink = sink.wrapping_add(u64::from(s.bytes()[0]));
        }
        let new_read = t1.elapsed();

        // 1b. Concurrent read benchmark: 8 worker threads x 250 hits x 512 KiB (1000 MiB total).
        let threads = 8usize;
        let per_thread = 250usize;
        let t_mt_old = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let f = OpenOptions::new()
                        .read(true)
                        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
                        .open(&*store.active.read().unwrap().data)
                        .expect("open data");
                    let mut local = 0u64;
                    for _ in 0..per_thread {
                        let mut record = vec![0u8; need];
                        read_all_at(&f, &mut record, loc.offset).unwrap();
                        assert_eq!(zlib_rs::crc32::crc32(0, &record[start..]), loc.crc);
                        local = local.wrapping_add(u64::from(record[start]));
                    }
                    std::hint::black_box(local);
                });
            }
        });
        let old_mt_read = t_mt_old.elapsed();

        let t_mt_new = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let w = Wanted { key: entry.key, file: &file };
                    let mut local = 0u64;
                    for _ in 0..per_thread {
                        let st = w.get_from(&store).expect("hit");
                        local = local.wrapping_add(u64::from(st.bytes()[0]));
                    }
                    std::hint::black_box(local);
                });
            }
        });
        let new_mt_read = t_mt_new.elapsed();

        // 2. Fair write benchmark (including index insert in both): 500 x 64 KiB + 1000 x 4 KiB.
        let run_write_bench = |label: &str, count: usize, bytes_len: usize| {
            let chunk = vec![0x42u8; bytes_len];
            let dir_old = TempDir::new(&format!("bench-old-{label}"));
            let store_old = Store::new(&dir_old.0, 256 << 20);
            let mut files_old = load(&store_old, &dir_old.0).expect("load old");
            let mut old_index: HashMap<u64, Loc> = HashMap::new();
            let t2 = Instant::now();
            for i in 0..count {
                let key = fake_key(&file, (i as u64 + 1) * 0x10000, chunk.len() as u32);
                let h = fnv(&key.0);
                let loc = Loc {
                    offset: files_old.data_end,
                    path_len: file.path.len() as u32,
                    len: chunk.len() as u32,
                    crc: zlib_rs::crc32::crc32(0, &chunk),
                };
                let mut head = Vec::with_capacity(RECORD_HEAD + file.path.len());
                head.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
                head.extend_from_slice(&loc.path_len.to_le_bytes());
                head.extend_from_slice(&key.0);
                head.extend_from_slice(file.path.as_bytes());
                let mut rec = Vec::with_capacity(INDEX_RECORD);
                rec.extend_from_slice(&key.0);
                rec.extend_from_slice(&loc.offset.to_le_bytes());
                for w in [loc.path_len, loc.len, loc.crc] {
                    rec.extend_from_slice(&w.to_le_bytes());
                }
                rec.extend_from_slice(&zlib_rs::crc32::crc32(0, &rec).to_le_bytes());
                write_all_at(&files_old.data, &head, loc.offset).unwrap();
                write_all_at(&files_old.data, &chunk, loc.offset + head.len() as u64).unwrap();
                write_all_at(&files_old.index, &rec, files_old.index_end).unwrap();
                files_old.data_end += loc.record_len();
                files_old.index_end += INDEX_RECORD as u64;
                old_index.insert(h, loc);
            }
            let old_write = t2.elapsed();

            let dir_new = TempDir::new(&format!("bench-new-{label}"));
            let store_new = Store::new(&dir_new.0, 256 << 20);
            let mut files_new = load(&store_new, &dir_new.0).expect("load new");
            let entries_new: Vec<Entry> = (0..count)
                .map(|i| make_entry(&file, (i as u64 + 1) * 0x10000, chunk.clone()))
                .collect();
            let mut wbuf = Vec::new();
            let t3 = Instant::now();
            for e in &entries_new {
                append_entry(&store_new, &mut files_new, e, &mut wbuf).unwrap();
            }
            let new_write = t3.elapsed();
            let mb = (count * bytes_len) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "write {label} ({mb:.1} MiB): old={:.2} ms ({:.0} MiB/s) -> new={:.2} ms ({:.0} MiB/s), speedup={:.2}x",
                old_write.as_secs_f64() * 1e3,
                mb / old_write.as_secs_f64(),
                new_write.as_secs_f64() * 1e3,
                mb / new_write.as_secs_f64(),
                old_write.as_secs_f64() / new_write.as_secs_f64(),
            );
        };

        let read_mb = (iters * payload_len) as f64 / (1024.0 * 1024.0);
        let mt_read_mb = (threads * per_thread * payload_len) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "sink={sink}\n\
             read 1T ({read_mb:.0} MiB): old={:.2} ms ({:.0} MiB/s) -> new={:.2} ms ({:.0} MiB/s), speedup={:.2}x\n\
             read 8T ({mt_read_mb:.0} MiB): old={:.2} ms ({:.0} MiB/s) -> new={:.2} ms ({:.0} MiB/s), speedup={:.2}x",
            old_read.as_secs_f64() * 1e3,
            read_mb / old_read.as_secs_f64(),
            new_read.as_secs_f64() * 1e3,
            read_mb / new_read.as_secs_f64(),
            old_read.as_secs_f64() / new_read.as_secs_f64(),
            old_mt_read.as_secs_f64() * 1e3,
            mt_read_mb / old_mt_read.as_secs_f64(),
            new_mt_read.as_secs_f64() * 1e3,
            mt_read_mb / new_mt_read.as_secs_f64(),
            old_mt_read.as_secs_f64() / new_mt_read.as_secs_f64(),
        );
        run_write_bench("4K", 1000, 4 << 10);
        run_write_bench("64K", 500, 64 << 10);
    }

    fn request_with(options: u64, offset: u64, destination_size: u32, intermediate_size: u32) -> Request {
        Request {
            options,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size,
            source: std::ptr::null(),
            offset,
            source_size: destination_size / 2,
            intermediate_size,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn zlib_entry(file: &FileId, offset: u64, payload: Vec<u8>) -> Entry {
        let key = Key::of(file, &request_with(ZLIB, offset, payload.len() as u32, 0));
        PENDING.fetch_add(payload.len() as u64, Relaxed);
        Entry { key, path: file.path.clone(), bytes: Kept(payload) }
    }

    fn legacy_files(batch: &[Entry]) -> (Vec<u8>, Vec<u8>) {
        let mut data = b"larp dstorage\0\0\0".to_vec();
        data.extend_from_slice(&identity());
        let mut index = data.clone();
        for entry in batch {
            let offset = data.len() as u64;
            let path_len = (entry.path.len() as u32).to_le_bytes();
            let bytes = &entry.bytes.0;
            data.extend_from_slice(b"LDSR");
            data.extend_from_slice(&path_len);
            data.extend_from_slice(&entry.key.0);
            data.extend_from_slice(entry.path.as_bytes());
            data.extend_from_slice(bytes);
            let mut record = entry.key.0.to_vec();
            record.extend_from_slice(&offset.to_le_bytes());
            record.extend_from_slice(&path_len);
            record.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            record.extend_from_slice(&zlib_rs::crc32::crc32(0, bytes).to_le_bytes());
            record.extend_from_slice(&zlib_rs::crc32::crc32(0, &record).to_le_bytes());
            index.extend_from_slice(&record);
        }
        (data, index)
    }

    #[test]
    fn bcpack_key_layout_is_pinned_and_plain_zlib_keys_drop_the_intermediate() {
        let file = fake_file("G:/data/Keys.rpf");
        let mut expected = Vec::new();
        for word in [fnv(b"g:/data/keys.rpf"), 123_456, 789_012, 0x1122_3344_5566u64] {
            expected.extend_from_slice(&word.to_le_bytes());
        }
        for word in [0x2000u32, 0x9000, 0x4000, 0x1f] {
            expected.extend_from_slice(&word.to_le_bytes());
        }
        let two_stage = Key::of(&file, &request_with(ZLIB | BCPACK | MEMORY_SOURCE, 0x1122_3344_5566, 0x4000, 0x9000));
        assert_eq!(two_stage.0.as_slice(), expected.as_slice());
        assert!(!two_stage.plain_zlib());
        let bc1 = Key::of(&file, &request_with(ZLIB | (1 << 1), 0x1122_3344_5566, 0x4000, 0x9000));
        assert_eq!(bc1.0[36..40], 0x9000u32.to_le_bytes());
        assert!(!bc1.plain_zlib());
        let bcpack_only = Key::of(&file, &request_with(BCPACK, 0, 0x4000, 0x9000));
        assert_eq!(bcpack_only.0[36..40], [0; 4]);
        assert!(!bcpack_only.plain_zlib());

        let plain = |intermediate| Key::of(&file, &request_with(ZLIB, 64 << 10, 0x4000, intermediate));
        assert!(plain(1) == plain(0x9000));
        assert_eq!(plain(7).0[36..40], [0; 4]);
        assert_eq!(plain(7).0[44..], 1u32.to_le_bytes());
        assert!(plain(7).plain_zlib());
        assert!(plain(7) != Key::of(&file, &request_with(ZLIB, 64 << 10, 0x4001, 7)));

        let shards: std::collections::HashSet<usize> =
            (0..256u64).map(|i| fake_key(&file, i << 16, 4096).shard()).collect();
        assert!(shards.iter().all(|&shard| shard < INDEX_SHARDS));
        assert!(shards.len() > INDEX_SHARDS / 2);
    }

    #[test]
    fn plain_zlib_is_eligible_only_when_persisting_and_at_least_16_kib() {
        let at = |options, size| request_with(options, 0, size, 0);
        for persist in [false, true] {
            assert!(eligible(&at(BCPACK, 4096), persist));
            assert!(eligible(&at(ZLIB | BCPACK, 4096), persist));
            assert!(!eligible(&at(0, 1 << 20), persist));
            assert_eq!(eligible(&at(ZLIB, 16 << 10), persist), persist);
            assert_eq!(eligible(&at(ZLIB, 4 << 20), persist), persist);
            assert!(!eligible(&at(ZLIB, (16 << 10) - 1), persist));
        }
        for (raw, on) in [
            (None, false), (Some(""), false), (Some("0"), false), (Some("off"), false), (Some("yes"), false),
            (Some("1"), true), (Some(" on "), true), (Some("TRUE"), true), (Some("true"), true),
        ] {
            assert_eq!(zlib_persist_setting(raw), on, "{raw:?}");
        }
        assert_eq!(parse_zlib_cap_bytes(None), 8192 << 20);
        assert_eq!(parse_zlib_cap_bytes(Some(" 64 ")), 64 << 20);
        assert_eq!(parse_zlib_cap_bytes(Some("x")), 8192 << 20);
        assert_eq!(parse_zlib_cap_bytes(Some("18446744073709551615")), u64::MAX);
        assert_eq!(retention_floor(None), 4 << 30);
        assert_eq!(retention_floor(Some("2048")), 2 << 30);
        assert_eq!(retention_floor(Some("2047")), 4 << 30);
        assert_eq!(retention_floor(Some("10240")), 10 << 30);
        assert_eq!(retention_floor(Some("18446744073709551615")), 4 << 30);
        assert_eq!(disk_budget(u64::MAX, 4 << 30), 0);
        assert_eq!(disk_budget(4 << 30, 4 << 30), 0);
        assert_eq!(disk_budget((5 << 30) + DISK_MARGIN, 4 << 30), 1 << 30);
    }

    #[test]
    fn grouped_records_match_single_v1_writes_across_flushes() {
        let dir = TempDir::new("grouped");
        let single_dir = TempDir::new("single");
        let store = Store::new(&dir.0, 64 << 20);
        let single = Store::new(&single_dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).unwrap();
        let mut single_files = load(&single, &single_dir.0).unwrap();
        let file = fake_file("batch.rpf");
        let head = RECORD_HEAD + file.path.len();
        let mut lens = vec![WRITE_MERGE_MAX; 20];
        lens.extend([WRITE_MERGE_MAX + 1, 17, 99]);
        let batch: Vec<_> =
            lens.iter().enumerate().map(|(i, &len)| make_entry(&file, i as u64, vec![i as u8; len])).collect();
        let writes = RefCell::new(Vec::new());
        let appended = append_batch_with(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new(),
            |_| panic!("free space is only sampled when plain zlib persists"),
            |f, bytes, at| {
                writes.borrow_mut().push((at, bytes.len()));
                write_all_at(f, bytes, at)
            }).unwrap();
        assert_eq!((appended.stored, appended.duplicates), (batch.len() as u64, 0));
        let merged = head + WRITE_MERGE_MAX;
        let fit = WRITE_GROUP_BYTES / merged;
        let mut at = HEADER;
        let mut expected = Vec::new();
        for len in [fit * merged, (20 - fit) * merged + head, WRITE_MERGE_MAX + 1, 2 * head + 17 + 99] {
            expected.push((at, len));
            at += len as u64;
        }
        expected.push((HEADER, batch.len() * INDEX_RECORD));
        assert_eq!(writes.into_inner(), expected);
        let mut buf = Vec::new();
        for entry in &batch {
            assert!(matches!(append_entry(&single, &mut single_files, entry, &mut buf).unwrap(), WriteOutcome::Stored));
        }
        assert_eq!(store.current().index.len(), batch.len());
        drop((files, single_files));
        let (data, index) = legacy_files(&batch);
        for (name, expected) in [("data.bin", data), ("index.bin", index)] {
            let grouped = std::fs::read(dir.0.join(name)).unwrap();
            assert!(grouped == expected, "{name} differs from v1");
            assert!(grouped == std::fs::read(single_dir.0.join(name)).unwrap(), "{name} differs");
        }
        let reopened = Store::new(&dir.0, 64 << 20);
        let _files = load(&reopened, &dir.0).unwrap();
        for entry in &batch {
            let hit = Wanted { key: entry.key, file: &file };
            assert_eq!(hit.get_from(&reopened).unwrap().bytes(), &entry.bytes.0[..]);
        }
        READER.with(|c| c.borrow_mut().open = None);
    }

    #[test]
    fn batches_deduplicate_within_and_against_the_index() {
        let dir = TempDir::new("dedupe");
        let store = Store::new(&dir.0, 64 << 20);
        let mut files = load(&store, &dir.0).unwrap();
        let file = fake_file("dedupe.rpf");
        let first = [make_entry(&file, 1, vec![1; 64]), make_entry(&file, 1, vec![2; 64])];
        let appended = append_batch(&store, &mut files, &first, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!((appended.stored, appended.duplicates), (1, 1));
        let again = [make_entry(&file, 1, vec![3; 64]), make_entry(&file, 2, vec![4; 64])];
        let appended = append_batch(&store, &mut files, &again, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!((appended.stored, appended.duplicates), (1, 1));
        let (data, index) = legacy_files(&[make_entry(&file, 1, vec![1; 64]), make_entry(&file, 2, vec![4; 64])]);
        drop(files);
        assert!(std::fs::read(dir.0.join("data.bin")).unwrap() == data);
        assert!(std::fs::read(dir.0.join("index.bin")).unwrap() == index);
    }

    #[test]
    fn partial_data_and_torn_index_writes_publish_nothing_and_reopen_only_complete_records() {
        let file = fake_file("failure.rpf");
        let merged = WRITE_MERGE_MAX;
        let mut lens = vec![merged; 20];
        lens.extend([merged + 1, 7]);
        let batch: Vec<_> =
            lens.iter().enumerate().map(|(i, &len)| make_entry(&file, i as u64, vec![i as u8; len])).collect();
        for fail_at in 0..5 {
            let dir = TempDir::new("torn");
            let store = Store::new(&dir.0, 64 << 20);
            let mut files = load(&store, &dir.0).unwrap();
            let calls = std::cell::Cell::new(0);
            let result = append_batch_with(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new(), |_| 0,
                |f, bytes, at| {
                    let i = calls.get();
                    calls.set(i + 1);
                    if i == fail_at {
                        let partial = if i == 4 { INDEX_RECORD + 5 } else { bytes.len() / 2 };
                        write_all_at(f, &bytes[..partial], at)?;
                        return Err(std::io::ErrorKind::WriteZero.into());
                    }
                    write_all_at(f, bytes, at)
                });
            assert!(result.is_err());
            assert_eq!(calls.get(), fail_at + 1);
            assert_eq!((files.data_end, files.index_end, files.zlib_bytes), (HEADER, HEADER, 0));
            assert!(store.current().index.is_empty());
            drop(files);

            let reopened = Store::new(&dir.0, 64 << 20);
            let files = load(&reopened, &dir.0).unwrap();
            let kept = usize::from(fail_at == 4);
            let (data, index) = legacy_files(&batch[..kept]);
            assert_eq!((files.data_end, files.index_end), (data.len() as u64, index.len() as u64));
            drop(files);
            assert!(std::fs::read(dir.0.join("data.bin")).unwrap() == data);
            assert!(std::fs::read(dir.0.join("index.bin")).unwrap() == index);
            for (i, entry) in batch.iter().enumerate() {
                assert_eq!(reopened.current().index.contains_key(&entry.key), i < kept);
            }
        }
    }

    #[test]
    fn plain_zlib_has_its_own_cap_that_survives_reload_and_leaves_bcpack_room() {
        let dir = TempDir::new("zlib-cap");
        let file = fake_file("G:/data/zlib.rpf");
        let head = (RECORD_HEAD + file.path.len()) as u64;
        let mut store = Store::new(&dir.0, 64 << 20);
        store.zlib_cap = 2 * (head + 1000);
        let mut files = load(&store, &dir.0).unwrap();
        let batch = [
            zlib_entry(&file, 0, vec![1; 1000]),
            zlib_entry(&file, 1 << 16, vec![2; 1000]),
            zlib_entry(&file, 2 << 16, vec![3; 1000]),
            make_entry(&file, 3 << 16, vec![4; 1000]),
            zlib_entry(&file, 4 << 16, vec![5; 1]),
        ];
        assert!(batch[..3].iter().chain(&batch[4..]).all(|entry| entry.key.plain_zlib()));
        let appended = append_batch(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!(
            appended,
            Appended { stored: 3, stored_bytes: 3000, over_cap: 2, ..Appended::default() }
        );
        assert_eq!(files.zlib_bytes, 2 * (head + 1000));
        assert_eq!(store.zlib_bytes.load(Relaxed), files.zlib_bytes);
        assert_eq!(store.bcpack_bytes(), HEADER + head + 1000);
        assert!(keep_in(&store, &batch[2].key, file.path.len(), &[0; 8]).is_none());
        assert!(keep_in(&store, &batch[3].key, file.path.len(), &[0; 8]).is_some());
        drop(files);

        let mut reopened = Store::new(&dir.0, 64 << 20);
        reopened.zlib_cap = store.zlib_cap;
        let files = load(&reopened, &dir.0).unwrap();
        assert_eq!(files.zlib_bytes, 2 * (head + 1000));
        assert_eq!(reopened.zlib_bytes.load(Relaxed), files.zlib_bytes);
        for (entry, stored) in batch.iter().zip([true, true, false, true, false]) {
            let hit = Wanted { key: entry.key, file: &file };
            assert_eq!(hit.get_from(&reopened).map(|s| s.bytes().to_vec()), stored.then(|| entry.bytes.0.clone()));
        }
        let map = reopened.current().index.snapshot();
        let (path, compacted, kept) = compact(&dir.0, 1, &files, &map, Retention::KEEP_ALL, 64 << 30, |_| Ok(())).unwrap();
        assert_eq!(kept.len(), 3);
        assert_eq!(compacted.zlib_bytes, 2 * (head + 1000));
        reopened.activate(&path, &compacted, kept);
        assert_eq!(reopened.zlib_bytes.load(Relaxed), 2 * (head + 1000));
        assert_eq!(reopened.bcpack_bytes(), HEADER + head + 1000);
        READER.with(|c| c.borrow_mut().open = None);
    }

    fn retained(store: &Store, batch: &[Entry]) -> Vec<bool> {
        let index = store.current().index.snapshot();
        assert_eq!(index.len(), batch.iter().filter(|entry| index.contains_key(&entry.key)).count());
        batch.iter().map(|entry| index.contains_key(&entry.key)).collect()
    }

    #[test]
    fn a_bcpack_compaction_keeps_newer_plain_zlib_out_of_the_bcpack_budget() {
        let dir = TempDir::new("bcpack-trim-zlib-isolated");
        let file = fake_file("G:/data/bcpack-trim.rpf");
        let cap = 1 << 20;
        let mut store = Store::new(&dir.0, cap);
        store.zlib_cap = 1 << 20;
        let mut files = load(&store, &dir.0).unwrap();
        let batch: Vec<Entry> = (0..5)
            .map(|i| make_entry(&file, i << 20, vec![i as u8; 180 << 10]))
            .chain((5..8).map(|i| zlib_entry(&file, i << 20, vec![i as u8; 100 << 10])))
            .collect();
        let appended = append_batch(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!(appended.stored, 8);
        assert!(at_percent(files.data_end - files.zlib_bytes, cap, AUTO_TRIM_TRIGGER_PCT));
        assert!(!at_percent(files.zlib_bytes, store.zlib_cap, AUTO_TRIM_TRIGGER_PCT));
        let writing = AtomicBool::new(true);
        let files = maintain(&store, &dir.0, files, &writing, || 64 << 30, |_| Ok(()));
        assert_eq!(retained(&store, &batch), [false, false, false, true, true, true, true, true]);
        let head = (RECORD_HEAD + file.path.len()) as u64;
        assert_eq!(files.zlib_bytes, 3 * (head + (100 << 10)));
        assert_eq!(files.data_end, HEADER + 2 * (head + (180 << 10)) + files.zlib_bytes);
        READER.with(|c| c.borrow_mut().open = None);
    }

    #[test]
    fn a_lowered_zlib_cap_alone_trims_only_plain_zlib() {
        let dir = TempDir::new("zlib-only-trim");
        let file = fake_file("G:/data/zlib-trim.rpf");
        let head = (RECORD_HEAD + file.path.len()) as u64;
        let cap = 64 << 20;
        let store = Store::new(&dir.0, cap);
        let mut files = load(&store, &dir.0).unwrap();
        let batch = [
            zlib_entry(&file, 0, vec![1; 1000]),
            make_entry(&file, 1 << 16, vec![2; 1000]),
            zlib_entry(&file, 2 << 16, vec![3; 1000]),
            zlib_entry(&file, 3 << 16, vec![4; 1000]),
            zlib_entry(&file, 4 << 16, vec![5; 1000]),
            make_entry(&file, 5 << 16, vec![6; 1000]),
        ];
        let appended = append_batch(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new()).unwrap();
        assert_eq!(appended.stored, 6);
        drop(files);

        let writing = AtomicBool::new(true);
        let unchanged = Store::new(&dir.0, cap);
        let files = load(&unchanged, &dir.0).unwrap();
        let files = maintain(&unchanged, &dir.0, files, &writing, || 64 << 30, |_| Ok(()));
        assert_eq!(retained(&unchanged, &batch), [true; 6]);
        drop(files);
        READER.with(|c| c.borrow_mut().open = None);

        let mut lowered = Store::new(&dir.0, cap);
        lowered.zlib_cap = 4 * (head + 1000);
        let files = load(&lowered, &dir.0).unwrap();
        let files = maintain(&lowered, &dir.0, files, &writing, || 64 << 30, |_| Ok(()));
        assert_eq!(retained(&lowered, &batch), [false, true, false, true, true, true]);
        assert_eq!(files.zlib_bytes, 2 * (head + 1000));
        assert_eq!(lowered.bcpack_bytes(), HEADER + 2 * (head + 1000));
        READER.with(|c| c.borrow_mut().open = None);
    }

    #[test]
    fn free_space_floor_skips_records_it_cannot_cover_and_is_never_sampled_without_it() {
        let dir = TempDir::new("floor");
        let file = fake_file("floor.rpf");
        let growth = (RECORD_HEAD + file.path.len() + 100 + INDEX_RECORD) as u64;
        let mut store = Store::new(&dir.0, 64 << 20);
        store.free_floor = Some(4 << 30);
        let mut files = load(&store, &dir.0).unwrap();
        let batch = [zlib_entry(&file, 0, vec![1; 100]), make_entry(&file, 1, vec![2; 100])];
        let writes = std::cell::Cell::new(0);
        let count_writes = |f: &std::fs::File, bytes: &[u8], at: u64| {
            writes.set(writes.get() + 1);
            write_all_at(f, bytes, at)
        };
        let unknown = append_batch_with(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new(),
            |_| u64::MAX, count_writes).unwrap();
        assert_eq!((unknown.stored, unknown.no_space), (0, 2));
        assert_eq!((writes.get(), files.data_end, files.index_end), (0, HEADER, HEADER));
        assert!(store.current().index.is_empty());

        let free = (4 << 30) + DISK_MARGIN + growth;
        let one = append_batch_with(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new(),
            |_| free, count_writes).unwrap();
        assert_eq!((one.stored, one.no_space), (1, 1));
        assert!(store.current().index.contains_key(&batch[0].key));
        assert!(!store.current().index.contains_key(&batch[1].key));

        store.free_floor = None;
        let rest = append_batch_with(&store, &mut files, &batch, &mut Vec::new(), &mut Vec::new(),
            |_| panic!("no floor, no sample"), count_writes).unwrap();
        assert_eq!((rest.stored, rest.duplicates, rest.no_space), (1, 1, 0));
    }

    #[test]
    fn batches_take_32_entries_and_stop_before_crossing_16_mib() {
        let file = fake_file("take.rpf");
        let mut queue: VecDeque<Entry> = (0..33).map(|i| make_entry(&file, i, vec![1])).collect();
        let mut batch = Vec::new();
        take_batch(&mut queue, &mut batch);
        assert_eq!((batch.len(), queue.len()), (32, 1));
        for (sizes, taken) in [
            (vec![17 << 20, 1], 1),
            (vec![8 << 20, 8 << 20, 1], 2),
            (vec![1, 16 << 20], 1),
        ] {
            let mut queue: VecDeque<Entry> =
                sizes.iter().enumerate().map(|(i, &n)| make_entry(&file, i as u64, vec![0; n])).collect();
            let mut batch = Vec::new();
            take_batch(&mut queue, &mut batch);
            assert_eq!((batch.len(), queue.len()), (taken, sizes.len() - taken));
        }
    }

    #[test]
    fn shard_writes_leave_other_shards_readable_and_stale_evictions_keep_replacements() {
        let file = fake_file("shards.rpf");
        let keys: Vec<Key> = (0..64).map(|i| fake_key(&file, i << 16, 4096)).collect();
        let b = keys.iter().find(|k| k.shard() != keys[0].shard()).copied().unwrap();
        let loc = |offset| Loc { offset, path_len: 1, len: 2, crc: 3 };
        let shards = Shards::new(IndexMap::default());
        let mut fresh = vec![(keys[0], loc(HEADER)), (b, loc(HEADER + 100))];
        assert_eq!(shards.publish(&mut fresh), 2);
        {
            let _held = shards.shard(&keys[0]).write().unwrap();
            assert!(shards.0[b.shard()].try_read().is_ok());
            assert_eq!(shards.0[b.shard()].try_read().unwrap().get(&b), Some(&loc(HEADER + 100)));
        }
        assert_eq!(shards.publish(&mut [(keys[0], loc(HEADER + 200))]), 0);
        shards.evict(&keys[0], loc(HEADER));
        assert_eq!(shards.get(&keys[0]), Some(loc(HEADER + 200)));
        shards.evict(&keys[0], loc(HEADER + 200));
        assert_eq!(shards.get(&keys[0]), None);
        assert_eq!(shards.len(), 1);
        let all: IndexMap = keys.iter().enumerate().map(|(i, &k)| (k, loc(i as u64))).collect();
        let rebuilt = Shards::new(all.clone());
        assert!(rebuilt.snapshot() == all);
        assert!(rebuilt.0.iter().filter(|s| !s.read().unwrap().is_empty()).count() > 1);
    }

    #[test]
    fn queue_reservations_never_wrap_or_overshoot_and_kept_bytes_return_their_room() {
        let pending = AtomicU64::new(u64::MAX - 1);
        assert!(!reserve_queue_bytes(&pending, 2));
        assert_eq!(pending.load(Relaxed), u64::MAX - 1);
        let pending = AtomicU64::new(0);
        let chunk = QUEUE_BYTES / 64;
        let granted = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..16 {
                        if reserve_queue_bytes(&pending, chunk) {
                            granted.fetch_add(1, Relaxed);
                        }
                        assert!(pending.load(Relaxed) <= QUEUE_BYTES);
                    }
                });
            }
        });
        assert_eq!(granted.load(Relaxed), 64);
        assert_eq!(pending.load(Relaxed), QUEUE_BYTES);
    }
}
