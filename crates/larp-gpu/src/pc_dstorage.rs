//! Optional DirectStorage 1.3 / 1.4 queues. Each marker owns its destinations until completion.
mod queue;
#[cfg(feature = "runtime-shader-compiler")]
pub(crate) use pack::probe as probe_unbuffered;
pub(crate) use pack::{read_unbuffered, stream_unbuffered};
#[cfg(test)]
use queue::IoGate;
use queue::{Budget, Stream, Transfer};
mod abi;
mod custom;
mod pack;
use abi::*;
use pack::{Entry, Index};
use std::{
    ffi::OsStr,
    marker::PhantomData,
    os::windows::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr::{null, null_mut},
    sync::{
        Arc, Mutex, OnceLock, RwLock, RwLockWriteGuard,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{AcqRel, Relaxed}},
    },
};
use windows::{
    Win32::Graphics::Direct3D12::{
        D3D12_FENCE_FLAG_NONE, ID3D12Device, ID3D12Fence,
        ID3D12Resource,
    },
    core::{IUnknown, Interface},
};
use windows_sys::Win32::{
    Foundation::{CloseHandle, WAIT_OBJECT_0},
    System::{
        LibraryLoader::{GetProcAddress, LoadLibraryW},
        Threading::{CreateEventW, WaitForSingleObject},
    },
};
const MAX: u32 = 128 << 20;
static MEM_REQUESTS: AtomicU64 = AtomicU64::new(0);
static GPU_REQUESTS: AtomicU64 = AtomicU64::new(0);
static GPU_BATCHES: AtomicU64 = AtomicU64::new(0);
static MEM_BATCHES: AtomicU64 = AtomicU64::new(0);
static SUBMIT_FAILS: AtomicU64 = AtomicU64::new(0);
static MEM_HITS: AtomicU64 = AtomicU64::new(0);
static MEM_BYTES: AtomicU64 = AtomicU64::new(0);
static BCPACK_MISSES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
static QUEUE1: AtomicBool = AtomicBool::new(false);
fn opted(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("1"))
}
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| opted(std::env::var_os("LARP_PC_DSTORAGE").as_deref()))
}
/// Whether the GPU queue came from `IDStorageFactory1::CreateQueue1` (DirectStorage 1.4).
pub(crate) fn gdeflate_queue1() -> bool {
    QUEUE1.load(Relaxed)
}
pub fn available() -> bool {
    enabled() && factory().is_some()
}

fn staging_mib(value: Option<&OsStr>) -> u32 {
    value
        .and_then(OsStr::to_str)
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(32, |mib| mib.clamp(8, 256) as u32)
}
fn staging_bytes() -> u32 {
    static BYTES: OnceLock<u32> = OnceLock::new();
    *BYTES.get_or_init(|| {
        staging_mib(std::env::var_os("LARP_PC_DSTORAGE_STAGING_MIB").as_deref()) << 20
    })
}
fn fits_staging(entry: &Entry, staging: u32) -> bool {
    entry.stored.max(entry.decoded) <= staging
}
/// Logs the DirectStorage and TTPF session counters once at exit.
pub fn report_exit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if enabled() {
        ONCE.call_once(summary);
    }
}
fn summary() {
    let m = MEM_HITS.load(Relaxed);
    let (mb, gb) = (MEM_BATCHES.load(Relaxed), GPU_BATCHES.load(Relaxed));
    // The retired texture fields stay zero for existing benchmark log readers.
    tracing::info!(
        "pc_dstorage: gpu_tex_hits=0 gpu_tex_bytes=0 mem_hits={m} mem_bytes={} fallbacks={} bcpack_misses={} errors={} pc_mem_batches={mb} pc_mem_hits={m} pc_gpu_batches={gb} pc_gpu_hits=0 mem_avg={:.2} gpu_avg={:.2} submit_fails={} gpu_queue1={}",
        MEM_BYTES.load(Relaxed),
        FALLBACKS.load(Relaxed),
        BCPACK_MISSES.load(Relaxed),
        ERRORS.load(Relaxed),
        MEM_REQUESTS.load(Relaxed) as f64 / mb.max(1) as f64,
        GPU_REQUESTS.load(Relaxed) as f64 / gb.max(1) as f64,
        SUBMIT_FAILS.load(Relaxed),
        gdeflate_queue1()
    );
    crate::ttpf_packs::summary();
}
fn wide(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain([0]).collect()
}

// Only the free-threaded DirectStorage interfaces below are constructed.
// All inherited IUnknown references are owned and released by windows-core.
struct Com<T>(IUnknown, PhantomData<T>);
unsafe impl<T> Send for Com<T> {}
unsafe impl<T> Sync for Com<T> {}
impl<T> Com<T> {
    // SAFETY: the caller must request T's IID and return one owned reference.
    unsafe fn get(call: impl FnOnce(*mut Ptr) -> i32) -> Option<Self> {
        let mut p = null_mut();
        if call(&mut p) < 0 || p.is_null() {
            return None;
        }
        Some(Self(unsafe { IUnknown::from_raw(p) }, PhantomData))
    }
    fn ptr(&self) -> Ptr {
        self.0.as_raw()
    }
    fn vt(&self) -> &T {
        // SAFETY: a live interface points at its immutable vtable.
        unsafe { &**self.ptr().cast::<*const T>() }
    }
}
// SAFETY: resolve must return matching SDK exports from the loaded DLL.
// A present but failing v2 export is a real configuration error. Never
// retry that case through v1 after the runtime has rejected configuration.
unsafe fn configure(
    buffered: bool,
    resolve: impl Fn(&std::ffi::CStr) -> windows_sys::Win32::Foundation::FARPROC,
) -> Option<i32> {
    let base = Configuration1 {
        decompress: 4, // SDK built-in formats, independent of the custom Zlib pool.
        disable_telemetry: 1,
        disable_bypass: i32::from(buffered),
        force_buffering: i32::from(buffered),
        ..Default::default()
    };
    unsafe {
        if let Some(proc) = resolve(c"DStorageSetConfiguration2") {
            let set: Configure2 = std::mem::transmute(proc);
            // GUID_NULL keeps the SDK default on devices without a creator ID.
            Some(set(&Configuration2 { base, ..Default::default() }))
        } else {
            let set: Configure = std::mem::transmute(resolve(c"DStorageSetConfiguration1")?);
            Some(set(&base))
        }
    }
}

fn load(path: &OsStr, buffered: bool) -> Option<Com<Factory>> {
    // SAFETY: Win64 DLL exports match dstorage.h. Keep the module loaded for
    // the process lifetime, including static queues and worker teardown.
    unsafe {
        let dll = LoadLibraryW(wide(path).as_ptr());
        if dll.is_null() {
            return None;
        }
        let factory: GetFactory =
            std::mem::transmute(GetProcAddress(dll, c"DStorageGetFactory".as_ptr().cast())?);
        if configure(buffered, |name| GetProcAddress(dll, name.as_ptr().cast()))? < 0 {
            return None;
        }
        let _quiesce = queue::IO_GATE.quiesce();
        let f = Com::<Factory>::get(|pp| factory(&FACTORY, pp))?;
        ((f.vt().staging)(f.ptr(), staging_bytes()) >= 0).then_some(f)
    }
}
fn factory() -> Option<&'static Com<Factory>> {
    factory_for(false)
}

fn file_buffering(value: Option<&OsStr>, detected: bool) -> bool {
    match value.and_then(OsStr::to_str) {
        Some("1") => true,
        Some("0") => false,
        _ => detected,
    }
}

fn factory_for(detected: bool) -> Option<&'static Com<Factory>> {
    static FACT: OnceLock<Option<Com<Factory>>> = OnceLock::new();
    FACT.get_or_init(|| {
        // Bind the local redistributable pair, never search the current directory.
        let dir = std::env::current_exe().ok()?.parent()?.to_owned();
        if !dir.join("dstoragecore.dll").is_file() {
            return None;
        }
        let buffered = file_buffering(std::env::var_os("LARP_PC_DSTORAGE_BUFFERED").as_deref(), detected);
        let f = load(dir.join("dstorage.dll").as_os_str(), buffered);
        if f.is_none() {
            ERRORS.fetch_add(1, Relaxed);
        } else {
            tracing::info!("pc_dstorage: staging_mib={} buffered={buffered} volume_prefers_buffering={detected}", staging_bytes() >> 20);
        }
        f
    })
    .as_ref()
}
struct Verified {
    path: PathBuf,
    index: Index,
}
static MEMORY_PACK: OnceLock<Option<Verified>> = OnceLock::new();

#[cfg(test)]
type PackQueue = (Arc<Stream>, Arc<Com<StorageFile>>);
static MEM_QUEUE: OnceLock<Option<Arc<Stream>>> = OnceLock::new();
static GPU_STREAM: OnceLock<Option<Arc<Stream>>> = OnceLock::new();
static MEMORY_PACK_FILE: OnceLock<Option<Arc<Com<StorageFile>>>> = OnceLock::new();
static CUSTOM_READY: OnceLock<bool> = OnceLock::new();

fn verify_memory_pack() -> Option<Verified> {
    let name = "LARP_NVDS_PACK";
    let path = std::env::var_os(name).filter(|p| !p.is_empty())?;
    let start = std::time::Instant::now();
    let verified = std::fs::canonicalize(path).ok().and_then(|path| {
        let index = Index::load(&path)?;
        Some(Verified { path, index })
    });
    if let Some(v) = &verified {
        tracing::info!(
            name,
            entries = v.index.entries.len(),
            us = start.elapsed().as_micros() as u64,
            "pc_dstorage: index ready"
        );
    } else {
        ERRORS.fetch_add(1, Relaxed);
        tracing::warn!(name, "pc_dstorage: invalid pack index");
    }
    verified
}
fn open_file(factory: &Com<Factory>, path: &Path) -> Result<Arc<Com<StorageFile>>, i32> {
    let path = wide(path.as_os_str());
    unsafe {
        let mut ptr = null_mut();
        let hr = (factory.vt().open)(factory.ptr(), path.as_ptr(), &FILE, &mut ptr);
        if hr < 0 {
            return Err(hr);
        }
        if ptr.is_null() {
            return Err(0x8000_4005_u32 as i32);
        }
        Ok(Arc::new(Com(IUnknown::from_raw(ptr), PhantomData)))
    }
}

fn init_packs() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        #[cfg(feature = "diagnostics")]
        crate::on_report(summary);
        let mem = MEMORY_PACK.get_or_init(verify_memory_pack);
        let memory = MEM_QUEUE.get_or_init(|| Stream::new(None));
        CUSTOM_READY.get_or_init(|| {
            let ready = memory.is_some() && factory().and_then(custom::start).is_some();
            if memory.is_some() && !ready {
                tracing::warn!("pc_dstorage: custom Zlib queue unavailable");
            }
            ready
        });
        MEMORY_PACK_FILE.get_or_init(|| {
            MEM_QUEUE.get()?.as_ref()?;
            open_file(factory()?, &mem.as_ref()?.path).ok()
        });
    });
}
pub fn warm_start_for_volume(buffered: bool) {
    if enabled() {
        factory_for(buffered);
        init_packs();
    }
}

pub fn warm_start() {
    if enabled() {
        init_packs();
    }
}
pub(crate) fn init_gpu(device: &ID3D12Device) {
    if enabled() {
        init_packs();
        let stream = GPU_STREAM.get_or_init(|| {
            crate::ttpf_packs::wanted().then(|| Stream::new(Some(device))).flatten()
        });
        crate::ttpf_packs::start(device, stream.is_some());
    } else if crate::ttpf_packs::wanted() {
        tracing::warn!("ttpf_packs: LARP_TTPF_PACKS is set without LARP_PC_DSTORAGE=1, packs stay off");
    }
}

pub struct Archive {
    file: Arc<Com<StorageFile>>,
    pub size: u64,
    pub last_write_time: u64,
}

pub fn open_archive(path: &Path) -> Option<Result<Archive, i32>> {
    warm_start();
    MEM_QUEUE.get()?.as_ref()?;
    let factory = factory()?;
    Some((|| {
        let file = open_file(factory, path)?;
        let mut info = Default::default();
        let hr = unsafe { (file.vt().info)(file.ptr(), &mut info) };
        if hr < 0 {
            return Err(hr);
        }
        let parts = |hi, lo| (u64::from(hi) << 32) | u64::from(lo);
        Ok(Archive {
            file,
            size: parts(info.nFileSizeHigh, info.nFileSizeLow),
            last_write_time: parts(info.ftLastWriteTime.dwHighDateTime, info.ftLastWriteTime.dwLowDateTime),
        })
    })())
}

pub struct Read {
    entry: Entry,
    file: Arc<Com<StorageFile>>,
}

impl Read {
    pub fn size(&self) -> u32 {
        self.entry.decoded
    }
}

impl Archive {
    pub fn read_request(&self, offset: u64, stored: u32, decoded: u32, zlib: bool) -> Option<Read> {
        let entry = Entry { offset, stored, decoded, codec: if zlib { CUSTOM_0 } else { NONE } };
        if stored == 0 || decoded == 0 || (!zlib && stored != decoded)
            || offset.checked_add(stored.into())? > self.size || !fits_staging(&entry, staging_bytes())
        {
            return None;
        }
        if zlib && CUSTOM_READY.get() != Some(&true) {
            return None;
        }
        Some(Read { entry, file: self.file.clone() })
    }

    /// Positioned raw reads for worker fallbacks, including BCPack inputs.
    pub fn read_into(&self, mut offset: u64, out: &mut [u8]) -> bool {
        for chunk in out.chunks_mut(staging_bytes() as usize) {
            let size = chunk.len() as u32;
            let Some(read) = self.read_request(offset, size, size, false) else { return false };
            let mut batch = MemoryBatch::default();
            let (tx, rx) = std::sync::mpsc::channel();
            // Wait for the callback before returning access to the borrowed output.
            assert!(unsafe { batch.push(&read, chunk.as_mut_ptr()) });
            batch.submit(move |ok| { let _ = tx.send(ok); });
            if rx.recv() != Ok(true) {
                return false;
            }
            offset += u64::from(size);
        }
        true
    }
}

pub fn lookup(key: &[u8; 48], size: u32) -> Option<Read> {
    let file = MEMORY_PACK_FILE.get()?.as_ref()?;
    let ready = MEMORY_PACK.get()?.as_ref()?;
    let servable = |e: &&Entry| e.decoded == size && fits_staging(e, staging_bytes());
    let &entry = ready.index.entries.get(key).filter(servable)?;
    Some(Read { entry, file: file.clone() })
}

#[derive(Default)]
pub struct MemoryBatch {
    budget: Budget,
    requests: Vec<Transfer>,
    bytes: u64,
}
impl MemoryBatch {
    /// # Safety
    /// Keep the decoded output range writable and exclusive through callback entry.
    pub unsafe fn push(&mut self, read: &Read, buffer: *mut u8) -> bool {
        let entry = read.entry;
        if !self.budget.add(entry, false) {
            return false;
        }
        self.bytes += u64::from(entry.decoded);
        self.requests.push(Transfer {
            entry,
            file: read.file.clone(),
            kind: MEMORY,
            destination: Destination {
                memory: Memory {
                    buffer: buffer.cast(),
                    size: entry.decoded,
                },
            },
        });
        true
    }
    pub fn submit(self, done: impl FnOnce(bool) + Send + 'static) {
        let n = self.requests.len() as u64;
        if n == 0 {
            return;
        }
        let stream = MEM_QUEUE.get().unwrap().as_ref().unwrap();
        let bytes = self.bytes;
        unsafe {
            stream.submit(
                self.requests,
                Box::new(move |ok| {
                    if ok {
                        MEM_HITS.fetch_add(n, Relaxed);
                        MEM_BYTES.fetch_add(bytes, Relaxed);
                    }
                    done(ok)
                }),
            );
        }
    }
}
pub fn record_bcpack_miss() {
    BCPACK_MISSES.fetch_add(1, Relaxed);
}
pub fn bcpack_misses() -> u64 {
    BCPACK_MISSES.load(Relaxed)
}
pub fn record_fallbacks(count: usize) {
    FALLBACKS.fetch_add(count as u64, Relaxed);
}

pub struct PackFile(Arc<Com<StorageFile>>);

pub(crate) fn open_pack_file(path: &Path) -> Result<PackFile, i32> {
    let factory = factory().ok_or(0x8000_4005_u32 as i32)?;
    open_file(factory, path).map(PackFile)
}

#[derive(Clone, Copy)]
pub(crate) struct Unit {
    pub at: u64,
    pub stored: u32,
    pub size: u32,
}

impl Unit {
    pub(crate) fn fits(&self) -> bool {
        self.stored != 0 && self.size != 0 && fits_staging(&self.entry(), staging_bytes())
    }
    fn entry(&self) -> Entry {
        Entry {
            offset: self.at,
            stored: self.stored,
            decoded: self.size,
            codec: GDEFLATE,
        }
    }
}

type Finish = Box<dyn FnOnce(bool) + Send>;
struct Join {
    left: AtomicUsize,
    ok: AtomicBool,
    done: Mutex<Option<Finish>>,
}
impl Join {
    fn new(parts: usize, done: Finish) -> Arc<Self> {
        Arc::new(Self {
            left: AtomicUsize::new(parts),
            ok: AtomicBool::new(true),
            done: Mutex::new(Some(done)),
        })
    }
    fn part(&self, ok: bool) {
        if !ok {
            self.ok.store(false, Relaxed);
        }
        if self.left.fetch_sub(1, AcqRel) == 1 {
            let done = self.done.lock().unwrap().take();
            if let Some(done) = done {
                done(self.ok.load(Relaxed));
            }
        }
    }
}

fn batched(transfers: Vec<Transfer>, gpu: bool) -> Vec<Vec<Transfer>> {
    let mut batches = Vec::new();
    let mut batch = Vec::new();
    let mut budget = Budget::default();
    for t in transfers {
        if !budget.add(t.entry, gpu) {
            batches.push(std::mem::take(&mut batch));
            budget = Budget::default();
            assert!(budget.add(t.entry, gpu));
        }
        batch.push(t);
    }
    batches.push(batch);
    batches
}

fn submit_joined(stream: &Arc<Stream>, transfers: Vec<Transfer>, gpu: bool, done: Finish) {
    let batches = batched(transfers, gpu);
    let join = Join::new(batches.len(), done);
    for batch in batches {
        let join = join.clone();
        unsafe { stream.submit(batch, Box::new(move |ok| join.part(ok))) };
    }
}

/// GDeflate units into subresource ranges of `resource`, each `(unit, first, count)`.
///
/// # Safety
/// `resource` lives and nothing else writes those subresources until `done` runs.
#[cfg(test)]
pub(crate) fn gpu_requests() -> u64 {
    GPU_REQUESTS.load(Relaxed)
}

pub(crate) unsafe fn submit_ranges(
    file: &PackFile,
    resource: &ID3D12Resource,
    ranges: &[(Unit, u32, u32)],
    done: impl FnOnce(bool) + Send + 'static,
) {
    let Some(stream) = GPU_STREAM.get().and_then(Option::as_ref) else {
        return done(false);
    };
    if ranges.is_empty() || ranges.iter().any(|(u, _, count)| !u.fits() || *count == 0) {
        return done(false);
    }
    let transfers = ranges
        .iter()
        .map(|&(unit, first, count)| Transfer {
            entry: unit.entry(),
            file: file.0.clone(),
            kind: MULTIPLE_SUBRESOURCES_RANGE,
            destination: Destination {
                range: Range {
                    resource: resource.as_raw(),
                    first,
                    count,
                },
            },
        })
        .collect();
    submit_joined(stream, transfers, true, Box::new(done));
}

/// GDeflate units decoded on the memory queue, in order; `None` if any fails.
pub(crate) fn unpack_units(
    file: &PackFile,
    units: &[Unit],
    done: impl FnOnce(Option<Vec<Vec<u8>>>) + Send + 'static,
) {
    let Some(stream) = MEM_QUEUE.get().and_then(Option::as_ref) else {
        return done(None);
    };
    if units.is_empty() || units.iter().any(|u| !u.fits()) {
        return done(None);
    }
    let mut out: Vec<Vec<u8>> = units.iter().map(|u| vec![0u8; u.size as usize]).collect();
    let transfers = units
        .iter()
        .zip(out.iter_mut())
        .map(|(unit, bytes)| Transfer {
            entry: unit.entry(),
            file: file.0.clone(),
            kind: MEMORY,
            destination: Destination {
                memory: Memory {
                    buffer: bytes.as_mut_ptr().cast(),
                    size: unit.size,
                },
            },
        })
        .collect();
    submit_joined(stream, transfers, false, Box::new(move |ok| done(ok.then_some(out))));
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn configuration_prefers_v2_and_falls_back_only_for_missing_exports() {
        unsafe extern "system" fn v1(ptr: *const Configuration1) -> i32 {
            let c = unsafe { &*ptr };
            if c.disable_bypass == 0 && c.force_buffering == 0 && c.disable_telemetry == 1 {
                1
            } else {
                -1
            }
        }
        unsafe extern "system" fn v2(ptr: *const Configuration2) -> i32 {
            let c = unsafe { &*ptr };
            if c.creator_id == Default::default() && unsafe { v1(&c.base) } == 1 {
                -2 // Simulate a v2 error and prove v1 isn't retried.
            } else {
                -1
            }
        }
        unsafe {
            let old = |name: &std::ffi::CStr| {
                (name == c"DStorageSetConfiguration1").then(|| std::mem::transmute(v1 as Configure))
            };
            assert_eq!(configure(false, |_| None), None);
            assert_eq!(configure(false, old), Some(1));
            assert_eq!(configure(false, |name| {
                if name == c"DStorageSetConfiguration2" {
                    Some(std::mem::transmute(v2 as Configure2))
                } else {
                    old(name)
                }
            }), Some(-2));
        }
    }

    #[test]
    fn volume_policy_can_be_compared_without_disabling_queues_or_packs() {
        for detected in [false, true] {
            assert_eq!(file_buffering(None, detected), detected);
            assert_eq!(file_buffering(Some(OsStr::new("auto")), detected), detected);
            assert!(file_buffering(Some(OsStr::new("1")), detected));
            assert!(!file_buffering(Some(OsStr::new("0")), detected));
        }
    }

    #[test]
    fn both_sdk_versions_require_bypass_disabled_for_file_buffering() {
        unsafe extern "system" fn v1(ptr: *const Configuration1) -> i32 {
            let c = unsafe { &*ptr };
            i32::from(c.force_buffering == 1 && c.disable_bypass == 1
                && c.disable_telemetry == 1 && c.decompress == 4)
        }
        unsafe extern "system" fn v2(ptr: *const Configuration2) -> i32 {
            let c = unsafe { &*ptr };
            2 * unsafe { v1(&c.base) }
        }
        for version in [1, 2] {
            let result = unsafe {
                configure(true, |name| match name.to_bytes() {
                    b"DStorageSetConfiguration2" if version == 2 => Some(std::mem::transmute(v2 as Configure2)),
                    b"DStorageSetConfiguration1" => Some(std::mem::transmute(v1 as Configure)),
                    _ => None,
                })
            };
            assert_eq!(result, Some(version));
        }
    }

    fn wait_for_index() -> &'static Verified {
        warm_start();
        MEMORY_PACK.get().unwrap().as_ref().expect("verified pack")
    }

    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut state = zlib_rs::Deflate::new(6, true, 15);
        let mut result = vec![0; data.len() + 64];
        assert_eq!(
            state.compress(data, &mut result, zlib_rs::DeflateFlush::Finish),
            Ok(zlib_rs::Status::StreamEnd),
        );
        result.truncate(state.total_out() as usize);
        result
    }

    #[test]
    #[ignore = "requires the DirectStorage 1.3.0 SDK"]
    fn sdk_direct_archive_raw_and_zlib() {
        let fixture = std::env::temp_dir().join(format!("pc-ds-direct-{}.rpf", std::process::id()));
        let zfixture = fixture.with_extension("compressed.rpf");
        let payload: Vec<u8> = (0..65_536).map(|i| (i % 251) as u8).collect();
        let compressed = zlib(&payload);
        std::fs::write(&fixture, &payload).unwrap();
        std::fs::write(&zfixture, &compressed).unwrap();
        let raw = open_archive(&fixture).unwrap().unwrap();
        let archive = open_archive(&zfixture).unwrap().unwrap();
        assert_eq!(archive.size, compressed.len() as u64);

        let read_raw = raw.read_request(7, 123, 123, false).unwrap();
        let read_zlib = archive.read_request(0, compressed.len() as u32, payload.len() as u32, true).unwrap();
        let truncated = archive.read_request(0, (compressed.len() - 4) as u32, payload.len() as u32, true).unwrap();
        assert!(raw.read_request(raw.size - 1, 2, 2, false).is_none());
        let submit = |reads: &[&Read]| {
            let mut batch = MemoryBatch::default();
            let mut outputs: Vec<_> = reads.iter().map(|r| vec![0; r.size() as usize]).collect();
            for (read, out) in reads.iter().zip(&mut outputs) {
                assert!(unsafe { batch.push(read, out.as_mut_ptr()) });
            }
            let (tx, rx) = std::sync::mpsc::channel();
            batch.submit(move |ok| tx.send((ok, outputs)).unwrap());
            rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap()
        };
        assert!(!submit(&[&truncated]).0);
        let (ok, mut outputs) = submit(&[&read_raw, &read_zlib, &read_zlib]);
        assert!(ok);
        assert_eq!(outputs.pop().unwrap(), payload);
        assert_eq!(outputs.pop().unwrap(), payload);
        assert_eq!(outputs.pop().unwrap(), payload[7..130]);
        drop((read_raw, read_zlib, truncated, raw, archive));
        std::fs::remove_file(fixture).unwrap();
        std::fs::remove_file(zfixture).unwrap();
    }

    #[test]
    #[ignore = "run alone with DirectStorage enabled and the SDK beside the test executable"]
    fn sdk_repeated_scattered_archive_batches() {
        const PAGE: usize = 64 << 10;
        const PAGES: usize = 1024;
        let path = std::env::temp_dir().join(format!("read-batches-{}.bin", std::process::id()));
        let mut payload = vec![0; PAGE * PAGES + 13];
        for (i, page) in payload[13..].chunks_exact_mut(PAGE).enumerate() {
            page.fill((i % 251) as u8);
            page[..8].copy_from_slice(&i.to_le_bytes());
        }
        std::fs::write(&path, &payload).unwrap();
        warm_start_for_volume(true);
        let archive = open_archive(&path).unwrap().unwrap();
        for pass in 0..3 {
            let mut output = vec![0u8; PAGE * PAGES];
            let start = std::time::Instant::now();
            for group in 0..PAGES / 32 {
                let mut batch = MemoryBatch::default();
                let base = output.as_mut_ptr();
                for i in group * 32..(group + 1) * 32 {
                    let at = ((i * 379) % PAGES) * PAGE;
                    let read = archive.read_request((at + 13) as u64, PAGE as u32, PAGE as u32, false).unwrap();
                    assert!(unsafe { batch.push(&read, base.add(at)) });
                }
                let (tx, rx) = std::sync::mpsc::channel();
                batch.submit(move |ok| { let _ = tx.send((ok, output)); });
                let (ok, bytes) = rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
                assert!(ok);
                output = bytes;
            }
            eprintln!("archive pass {pass} 64 MiB in {:?}", start.elapsed());
            assert!(output == payload[13..]);
        }
        drop(archive);
        std::fs::remove_file(path).unwrap();
    }

    // Run separately with the SDK DLLs and the baker's synthetic interop pair
    // beside this test executable. Exercise the actual vtables and concurrent
    // status/event ownership rather than a fake queue.
    #[test]
    #[ignore = "requires the SDK and interop.pack + interop.index"]
    fn sdk_memory_queue() {
        let pack = wait_for_index();
        let (key, entry) = pack.index.entries.iter().next().unwrap();
        assert_eq!(entry.decoded, 231673);
        assert_eq!(entry.codec, GDEFLATE);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let (tx, rx) = std::sync::mpsc::channel();
                    let mut outputs = vec![vec![0u8; entry.decoded as usize]; 8];
                    let mut batch = MemoryBatch::default();
                    for out in &mut outputs {
                        let read = lookup(key, entry.decoded).expect("SDK memory hit");
                        assert!(unsafe { batch.push(&read, out.as_mut_ptr()) });
                    }
                    batch.submit(move |ok| tx.send((ok, outputs)).unwrap());
                    let (ok, outputs) = rx.recv().unwrap();
                    assert!(ok);
                    for out in outputs {
                        assert!(out.iter().enumerate().all(|(i, b)| *b == (i % 251) as u8));
                    }
                });
            }
        });
    }

    #[test]
    fn staging_defaults_to_32_mib_and_clamps_the_override() {
        let mib = |v: &str| staging_mib(Some(OsStr::new(v)));
        assert_eq!(staging_mib(None), 32);
        for unset in ["", "auto", "-64", "32MiB", "18446744073709551616"] {
            assert_eq!(mib(unset), 32, "{unset:?}");
        }
        for (value, expected) in [
            ("0", 8),
            ("7", 8),
            ("8", 8),
            ("16", 16),
            (" 32 ", 32),
            ("128", 128),
            ("256", 256),
            ("257", 256),
            ("4294967296", 256),
        ] {
            assert_eq!(mib(value), expected, "{value:?}");
        }
    }

    #[test]
    fn staging_fit_checks_stored_and_decoded_sizes() {
        const STAGING: u32 = 32 << 20;
        let entry = |stored, decoded| Entry {
            offset: 0,
            stored,
            decoded,
            codec: 0,
        };
        assert!(fits_staging(&entry(STAGING, STAGING), STAGING));
        assert!(fits_staging(&entry(1, 1), STAGING));
        assert!(!fits_staging(&entry(STAGING + 1, 1), STAGING));
        assert!(!fits_staging(&entry(1, STAGING + 1), STAGING));
    }

    #[test]
    fn absent_dll_and_default_off() {
        assert!(!opted(None));
        assert!(!opted(Some(OsStr::new("0"))));
        assert!(opted(Some(OsStr::new("1"))));
        assert!(load(OsStr::new("Z:\\nonexistent-m5\\dstorage.dll"), false).is_none());
        assert!(lookup(&[0; 48], 32).is_none());
    }

    #[test]
    fn io_gate_quiesces_inflight_submits_during_queue_open() {
        use std::sync::{
            Barrier,
            atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        };
        let gate = IoGate::new();
        let active_io = AtomicUsize::new(0);
        let open_entered = AtomicBool::new(false);
        let open_done = AtomicBool::new(false);
        let overlap_seen = AtomicBool::new(false);
        let late_waited = AtomicBool::new(false);
        let entered_io = Barrier::new(5);
        let release_io = Barrier::new(5);

        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let guard = gate.enter_io();
                    active_io.fetch_add(1, SeqCst);
                    entered_io.wait();
                    release_io.wait();
                    if open_entered.load(SeqCst) {
                        overlap_seen.store(true, SeqCst);
                    }
                    active_io.fetch_sub(1, SeqCst);
                    drop(guard);
                });
            }

            entered_io.wait();

            let opener = scope.spawn(|| {
                let guard = gate.quiesce();
                assert_eq!(
                    active_io.load(SeqCst),
                    0,
                    "quiesce entered while I/O was still in flight"
                );
                open_entered.store(true, SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(25));
                assert_eq!(
                    active_io.load(SeqCst),
                    0,
                    "new I/O entered while quiesce was held"
                );
                open_done.store(true, SeqCst);
                drop(guard);
            });

            std::thread::sleep(std::time::Duration::from_millis(15));
            assert!(
                !open_entered.load(SeqCst),
                "quiesce acquired before in-flight I/O finished"
            );

            let late = scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(5));
                let guard = gate.enter_io();
                if open_done.load(SeqCst) {
                    late_waited.store(true, SeqCst);
                }
                active_io.fetch_add(1, SeqCst);
                active_io.fetch_sub(1, SeqCst);
                drop(guard);
            });

            release_io.wait();
            opener.join().unwrap();
            late.join().unwrap();
            assert!(!overlap_seen.load(SeqCst));
            assert!(open_done.load(SeqCst));
            assert!(late_waited.load(SeqCst));
        });
    }

    fn attempt((stream, file): &PackQueue, entry: Entry, out: &mut [u8]) -> bool {
        assert_eq!(out.len(), entry.decoded as usize);
        let (tx, rx) = std::sync::mpsc::channel();
        let destination = Destination {
            memory: Memory {
                buffer: out.as_mut_ptr().cast(),
                size: entry.decoded,
            },
        };
        unsafe {
            stream.submit(
                vec![Transfer {
                    entry,
                    file: file.clone(),
                    kind: MEMORY,
                    destination,
                }],
                Box::new(move |ok| tx.send(ok).unwrap()),
            );
        }
        rx.recv().unwrap()
    }
    fn check_one(stream: &PackQueue, entry: Entry, out: &mut [u8]) {
        assert!(attempt(stream, entry, out));
    }

    #[test]
    #[ignore = "requires the SDK and interop.pack + interop.index"]
    fn sdk_mixed_raw_fallback_and_concurrent_queue_open() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
        let pack = wait_for_index();
        let (comp_key, comp_entry) = pack.index.entries.iter().next().unwrap();
        let comp_bytes = pack::test_data(&pack.path);
        let comp_slice = &comp_bytes
            [comp_entry.offset as usize..(comp_entry.offset as usize + comp_entry.stored as usize)];

        let raw_len: u32 = 4096;
        let raw_payload: Vec<u8> = (0..raw_len).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
        let raw_key = [0x5Au8; 48];
        let off0 = 64u64;
        let off1 = off0 + u64::from(comp_entry.stored);
        let end = off1 + u64::from(raw_len);
        let mut rows = Vec::with_capacity(2 * 64);
        rows.extend_from_slice(comp_key);
        rows.extend_from_slice(&off0.to_le_bytes());
        rows.extend_from_slice(&comp_entry.stored.to_le_bytes());
        rows.extend_from_slice(&comp_entry.decoded.to_le_bytes());
        rows.extend_from_slice(&raw_key);
        rows.extend_from_slice(&off1.to_le_bytes());
        rows.extend_from_slice(&raw_len.to_le_bytes());
        rows.extend_from_slice(&raw_len.to_le_bytes());

        let mut hdr = [0u8; 64];
        hdr[..8].copy_from_slice(&pack::MEM);
        hdr[8..16].copy_from_slice(&2u64.to_le_bytes());
        hdr[16..24].copy_from_slice(&end.to_le_bytes());
        hdr[24..32].copy_from_slice(&(rows.len() as u64).to_le_bytes());
        let hash = blake3::Hasher::new()
            .update(comp_slice)
            .update(&raw_payload)
            .update(&rows)
            .update(&hdr[..32])
            .finalize();
        hdr[32..].copy_from_slice(hash.as_bytes());

        let mixed_path =
            std::env::temp_dir().join(format!("pc-ds-mixed-{}.pack", std::process::id()));
        let mut pack_data = Vec::with_capacity(end as usize);
        pack_data.extend_from_slice(&hdr);
        pack_data.extend_from_slice(comp_slice);
        pack_data.extend_from_slice(&raw_payload);
        std::fs::write(&mixed_path, &pack_data).expect("write mixed.pack");
        std::fs::write(
            mixed_path.with_extension("index"),
            [&hdr[..], &rows].concat(),
        )
        .expect("write mixed.index");

        let idx = Index::load(&mixed_path).expect("load mixed NVDS1");
        let e_comp = *idx.entries.get(comp_key).expect("compressed entry");
        let e_raw = *idx.entries.get(&raw_key).expect("raw_fallback entry");
        assert_eq!(e_comp.codec, GDEFLATE);
        assert_eq!(e_raw.codec, 0);
        assert!(fits_staging(&e_comp, staging_bytes()));
        assert!(fits_staging(&e_raw, staging_bytes()));
        let oversized = Entry {
            offset: 0,
            stored: staging_bytes() + 1,
            decoded: staging_bytes() + 1,
            codec: 0,
        };
        assert!(!fits_staging(&oversized, staging_bytes()));

        let mem_stream = Stream::open(&mixed_path, None).expect("open mixed memory stream");
        let stop = AtomicBool::new(false);
        let done_reads = AtomicUsize::new(0);

        let mem_stream_ref = &mem_stream;
        let raw_payload_ref = &raw_payload;
        let done_reads_ref = &done_reads;
        let stop_ref = &stop;
        std::thread::scope(|scope| {
            for t in 0..4usize {
                scope.spawn(move || {
                    let mut comp_out = vec![0u8; e_comp.decoded as usize];
                    let mut raw_out = vec![0u8; e_raw.decoded as usize];
                    for iter in 0..8usize {
                        if (iter + t) % 2 == 0 {
                            comp_out.fill(0);
                            check_one(mem_stream_ref, e_comp, &mut comp_out);
                            assert!(
                                comp_out
                                    .iter()
                                    .enumerate()
                                    .all(|(i, b)| *b == (i % 251) as u8)
                            );
                        } else {
                            raw_out.fill(0);
                            check_one(mem_stream_ref, e_raw, &mut raw_out);
                            assert_eq!(raw_out, *raw_payload_ref);
                        }
                        done_reads_ref.fetch_add(1, SeqCst);
                    }
                    stop_ref.store(true, SeqCst);
                });
            }

            let opener = scope.spawn(|| {
                while done_reads.load(SeqCst) == 0 && !stop.load(SeqCst) {
                    std::thread::yield_now();
                }
                let second = Stream::open(&mixed_path, None).expect("open second memory stream");
                let mut raw_out = vec![0u8; e_raw.decoded as usize];
                check_one(&second, e_raw, &mut raw_out);
                assert_eq!(raw_out, raw_payload);
            });
            opener.join().unwrap();
        });

        assert!(
            mem_stream.0.idle(),
            "concurrent slot reuse leaked a reservation"
        );
        let mut retry = vec![0; raw_len as usize];
        let fails = SUBMIT_FAILS.load(Relaxed);
        assert!(!attempt(
            &mem_stream,
            Entry {
                offset: end + 4096,
                ..e_raw
            },
            &mut retry
        ));
        assert!(SUBMIT_FAILS.load(Relaxed) > fails);
        check_one(&mem_stream, e_raw, &mut retry);
        assert_eq!(retry, raw_payload);
        assert!(mem_stream.0.idle());
        drop(mem_stream);
        drop(idx);
        let _ = std::fs::remove_file(&mixed_path);
        let _ = std::fs::remove_file(mixed_path.with_extension("index"));
    }
}
