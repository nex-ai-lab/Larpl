//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination, an address (a request whose destination is physical pages
//! fails, [`execute`]). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
//!
//! Diagnostics builds count the requests and their time ([`stats`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

#[cfg(feature = "bcpack")]
use larp_formats::bcpack::{self, Tables};
use larp_gpu::mips::Destination;
use windows_sys::Win32::Storage::FileSystem::{
    FILE_IO_PRIORITY_HINT_INFO, FileIoPriorityHintInfo, IoPriorityHintLow, SetFileInformationByHandle,
};

mod bridge;
mod destinations;
mod key;
mod stats;
mod volume;

use key::{FastMap, FileId, pc_key};
use stats::{Phase, Served, Stamp};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    use std::os::windows::ffi::OsStringExt;
    use larp_gpu::pc_dstorage;

    // SAFETY: the title passes a NUL-terminated path.
    let path_slice = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        std::slice::from_raw_parts(path, len)
    };
    let name = String::from_utf16_lossy(path_slice);
    let host_path = pc_dstorage::enabled().then(|| {
        let translated = super::files::translate(path_slice);
        let host = translated.as_deref().and_then(|s| s.strip_suffix(&[0])).unwrap_or(path_slice);
        std::path::PathBuf::from(std::ffi::OsString::from_wide(host))
    });
    // Choose the backend before opening any Win32 data handle. A live
    // DirectStorage queue owns both metadata and fallback reads. Even an
    // OpenFile error must not fall through to the cached reader pool.
    if let Some(host_path) = &host_path
        && let Some(result) = pc_dstorage::open_archive(host_path)
    {
        let archive = match result {
            Ok(archive) => archive,
            Err(hr) => {
                tracing::warn!(path = name, hr, "dstorage: DirectStorage open failed");
                return hr;
            }
        };
        let id = FileId::new(&name, archive.size, archive.last_write_time);
        let record_path = if pc_recording() { direct_record_path(host_path) } else { None };
        let txp = larp_gpu::ttpf_packs::bind(host_path, &archive);
        let file = Instance::create(
            Object::new("dstorage file", &FILE_VTABLE),
            File { source: FileSource::Direct(archive), id: Some(id), record_path, txp },
        );
        return put(out, file);
    }

    let handle = super::files::open_w_as_given(
        path, GENERIC_READ, FILE_SHARE_READ, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut(),
    );
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let seeks = seek_penalty(&file);
    tracing::debug!(path = name, iid = iid_text(iid), seek_penalty = ?seeks, "dstorage: file opened");
    let id = FileId::of(&name, &file);
    let mut state = File::new(file, seeks, id);
    if pc_recording() && state.id.is_some() {
        state.record_path = host_path.map(|host| host.to_string_lossy().into());
    }
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::debug!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", status_methods()),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::debug!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

fn staging_override() -> Option<u64> {
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("LARP_DSTORAGE_STAGING_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mb| mb.clamp(16, 512) << 20)
    })
}

fn staging_floor(ram_gib: Option<u64>) -> u64 {
    match ram_gib {
        Some(20..) => 96 << 20,
        Some(14..) => 64 << 20,
        _ => STAGING,
    }
}

fn effective_staging(requested: u64, explicit: Option<u64>, ram_gib: Option<u64>) -> u64 {
    explicit.unwrap_or_else(|| requested.max(staging_floor(ram_gib)))
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let effective = effective_staging(u64::from(size), staging_override(), total_ram_gib());
    tracing::debug!(requested = size, effective, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = effective;
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

fn on_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

fn low_io_priority(value: Option<&str>, wine: bool) -> bool {
    !wine && value.is_none_or(|v| {
        let v = v.trim();
        v != "0" && !v.eq_ignore_ascii_case("off")
    })
}

fn low_io_priority_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        low_io_priority(std::env::var("LARP_DSTORAGE_LOW_IO_PRIO").ok().as_deref(), on_wine())
    })
}

// Provide an eight-byte-aligned address while passing only the four-byte payload.
#[repr(C, align(8))]
struct AlignedHint(FILE_IO_PRIORITY_HINT_INFO);

static LOW_IO_PRIO_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static LOW_IO_PRIO_REJECTED: AtomicU64 = AtomicU64::new(0);

/// Totals for native pooled handles, sampled once when the title exits.
pub fn log_low_io_priority_summary() {
    let low_io_prio_accepted = LOW_IO_PRIO_ACCEPTED.load(Ordering::Relaxed);
    let low_io_prio_rejected = LOW_IO_PRIO_REJECTED.load(Ordering::Relaxed);
    tracing::info!(
        low_io_prio_accepted,
        low_io_prio_rejected,
        enabled = low_io_priority_enabled(),
        "dstorage: LARP_DSTORAGE_LOW_IO_PRIO session totals"
    );
}

/// Lower bulk reads relative to the title's synchronous reads. The original
/// handle keeps its default priority for serial reads and archive recovery.
fn hint_bulk_reader(reader: &std::fs::File) -> std::io::Result<()> {
    if !low_io_priority_enabled() {
        return Ok(());
    }
    let result = set_low_io_priority(reader);
    let accepted = result.is_ok();
    let count = if accepted { &LOW_IO_PRIO_ACCEPTED } else { &LOW_IO_PRIO_REJECTED };
    count.fetch_add(1, Ordering::Relaxed);
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(
            accepted,
            error = ?result.as_ref().err(),
            "dstorage: LARP_DSTORAGE_LOW_IO_PRIO first pooled handle"
        );
    });
    result
}

fn set_low_io_priority(reader: &std::fs::File) -> std::io::Result<()> {
    let hint = AlignedHint(FILE_IO_PRIORITY_HINT_INFO { PriorityHint: IoPriorityHintLow });
    // SAFETY: the reader and aligned input live through this synchronous call.
    let ok = unsafe {
        SetFileInformationByHandle(
            reader.as_raw_handle(),
            FileIoPriorityHintInfo,
            (&raw const hint.0).cast(),
            size_of::<FILE_IO_PRIORITY_HINT_INFO>() as u32,
        )
    };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

// A worker executes a single job synchronously, including nested inflate-cache reads.
// Keep the priority with that job without changing the title's request ABI.
thread_local! {
    static BULK_READ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct File {
    source: FileSource,
    id: Option<FileId>,
    record_path: Option<Box<str>>,
    txp: Option<std::sync::Arc<larp_gpu::ttpf_packs::Binding>>,
}

enum FileSource {
    Buffered(BufferedFile),
    Direct(larp_gpu::pc_dstorage::Archive),
}

impl File {
    fn new(file: std::fs::File, seeks: Option<bool>, id: Option<FileId>) -> Self {
        Self {
            source: FileSource::Buffered(BufferedFile {
                file,
                readers: Mutex::new(Vec::new()),
                bulk_readers: Mutex::new(Vec::new()),
                no_readers: AtomicBool::new(seeks != Some(false)),
                length: OnceLock::new(),
            }),
            id,
            record_path: None,
            txp: None,
        }
    }

    fn length(&self) -> std::io::Result<u64> {
        if let Some(id) = &self.id {
            return Ok(id.size());
        }
        match &self.source {
            FileSource::Buffered(file) => file.length(),
            FileSource::Direct(file) => Ok(file.size),
        }
    }

    fn archive(&self) -> Option<&larp_gpu::pc_dstorage::Archive> {
        match &self.source {
            FileSource::Direct(file) => Some(file),
            FileSource::Buffered(_) => None,
        }
    }

    #[cfg(test)]
    fn buffered(&self) -> &BufferedFile {
        match &self.source {
            FileSource::Buffered(file) => file,
            FileSource::Direct(_) => panic!("expected buffered file"),
        }
    }

    fn read(&self, out: &mut [u8], offset: u64, pooled: bool) -> Result<(), (usize, HRESULT)> {
        match &self.source {
            FileSource::Direct(file) => {
                check_file_range(offset, out.len(), file.size).map_err(|hr| (0, hr))?;
                file.read_into(offset, out).then_some(()).ok_or((0, INVALID_DATA))
            }
            FileSource::Buffered(file) => {
                let reader = if pooled { file.reader() } else { None };
                let result = read_exact_at(reader.as_ref().unwrap_or(&file.file), out, offset);
                if let Some(reader) = reader {
                    file.pool().lock().unwrap_or_else(|e| e.into_inner()).push(reader);
                }
                result
            }
        }
    }
}

struct BufferedFile {
    file: std::fs::File,
    readers: Mutex<Vec<std::fs::File>>,
    // Low-priority handles must never be reused by a title-memory read.
    bulk_readers: Mutex<Vec<std::fs::File>>,
    no_readers: AtomicBool,
    length: OnceLock<u64>,
}

impl BufferedFile {
    fn length(&self) -> std::io::Result<u64> {
        if let Some(length) = self.length.get() {
            return Ok(*length);
        }
        let length = self.file.metadata()?.len();
        Ok(*self.length.get_or_init(|| length))
    }

    fn pool(&self) -> &Mutex<Vec<std::fs::File>> {
        if BULK_READ.get() { &self.bulk_readers } else { &self.readers }
    }

    /// Only the buffered backend can reopen. Its callers pass arbitrary
    /// byte offsets, lengths and slices, incompatible with NO_BUFFERING.
    /// A handle of its own for one read: a returned one, else `file`
    /// reopened (`None` if the host refuses; read through `file` then).
    fn reader(&self) -> Option<std::fs::File> {
        if BULK_READ.get() {
            self.reader_with_hint(hint_bulk_reader)
        } else {
            self.reader_with_hint(|_| Ok(()))
        }
    }

    fn reader_with_hint(
        &self,
        hint: impl FnOnce(&std::fs::File) -> std::io::Result<()>,
    ) -> Option<std::fs::File> {
        if let Some(reader) = self.pool().lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Some(reader);
        }
        if self.no_readers.load(Ordering::Relaxed) {
            return None;
        }
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile};
        const GENERIC_READ: u32 = 0x8000_0000;
        // SAFETY: `file` is an open handle; the new one is ours alone.
        let handle = unsafe { ReOpenFile(self.file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, 0) };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            if !self.no_readers.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %std::io::Error::last_os_error(), "dstorage: reopening a file failed");
            }
            return None;
        }
        // SAFETY: a handle we just opened and nobody else owns.
        let reader = unsafe { std::fs::File::from_raw_handle(handle) };
        if let Err(error) = hint(&reader) {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(%error, "dstorage: low I/O priority rejected, using default priority");
            }
        }
        Some(reader)
    }
}

/// Whether the drive under `file` pays for seeks (a spinning disk), where
/// reads side by side could cost more seeks than they save. `None` if the
/// host can't tell.
fn seek_penalty(file: &std::fs::File) -> Option<bool> {
    volume_seek_penalty(&volume::open_backing_volume(file)?)
}

fn volume_seek_penalty(volume: &std::fs::File) -> Option<bool> {
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::{
        DEVICE_SEEK_PENALTY_DESCRIPTOR, IOCTL_STORAGE_QUERY_PROPERTY, PropertyStandardQuery, STORAGE_PROPERTY_QUERY,
        StorageDeviceSeekPenaltyProperty,
    };
    let query = STORAGE_PROPERTY_QUERY {
        PropertyId: StorageDeviceSeekPenaltyProperty,
        QueryType: PropertyStandardQuery,
        AdditionalParameters: [0],
    };
    let mut answer = [0u8; size_of::<DEVICE_SEEK_PENALTY_DESCRIPTOR>()];
    let mut size = 0u32;
    // SAFETY: both buffers are the sizes passed; the call is synchronous.
    let ok = unsafe {
        DeviceIoControl(
            volume.as_raw_handle(),
            IOCTL_STORAGE_QUERY_PROPERTY,
            (&raw const query).cast(),
            size_of_val(&query) as u32,
            (&raw mut answer).cast(),
            size_of_val(&answer) as u32,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    let at = std::mem::offset_of!(DEVICE_SEEK_PENALTY_DESCRIPTOR, IncursSeekPenalty);
    (ok != 0 && size as usize > at).then_some(answer[at] != 0)
}

pub(crate) static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_EPOCH: AtomicU32 = AtomicU32::new(0);
const POLLER: usize = 0x4fb0c27;
const DRAIN_POLLER: usize = 0x4f6584a;
static STATUS_WAIT: OnceLock<bool> = OnceLock::new();
static STATUS_DIAG: OnceLock<bool> = OnceLock::new();
static POLLS: Mutex<BTreeMap<usize, &'static [AtomicU64; 2]>> = Mutex::new(BTreeMap::new());

fn count_poll(rva: usize, ready: bool) {
    thread_local! {
        static LAST: std::cell::Cell<Option<(usize, &'static [AtomicU64; 2])>> = const { std::cell::Cell::new(None) };
    }
    LAST.with(|last| {
        let counters = match last.get() {
            Some((caller, counters)) if caller == rva => counters,
            _ => {
                let counters = *POLLS.lock().unwrap().entry(rva)
                    .or_insert_with(|| Box::leak(Box::default()));
                last.set(Some((rva, counters)));
                counters
            }
        };
        let n = counters[ready as usize].fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            let [pending, complete] = counters.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!("dstorage: IsComplete +{rva:#x} pending={pending} complete={complete}");
        }
    });
}

fn publish_status(entry: &AtomicI32, hr: HRESULT) {
    entry.store(hr, Ordering::Release);
    if status_wait_enabled() {
        STATUS_EPOCH.fetch_add(1, Ordering::Release);
        // SAFETY: STATUS_EPOCH is a process-lifetime, aligned atomic.
        unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(STATUS_EPOCH.as_ptr().cast()) };
    }
}

fn status_wait_enabled() -> bool {
    *STATUS_WAIT.get_or_init(|| {
        !std::env::var("LARP_DSTORAGE_STATUS_WAIT").ok().is_some_and(|value| {
            matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

fn status_methods() -> &'static Methods<5> {
    let wait = status_wait_enabled();
    let diag = *STATUS_DIAG.get_or_init(|| std::env::var_os("LARP_DSTORAGE_ISCOMPLETE_DIAG").as_deref() == Some("1".as_ref()));
    if wait || diag { &POLL_VTABLE } else { &STATUS_VTABLE }
}

#[unsafe(naked)]
extern "system" fn poll_status(_: Array, _: u32) -> bool {
    core::arch::naked_asm!("mov r8, [rsp]", "jmp {from}", from = sym poll_from)
}

#[derive(Default)]
struct Poll {
    pending: u32,
    observed: u32,
}
impl Poll {
    fn sample(&mut self, rva: usize, ready: bool, epoch: u32) -> Option<u32> {
        if ready || (rva != POLLER && rva != DRAIN_POLLER) {
            self.pending = 0;
            return None;
        }
        if self.pending == 0 { self.observed = epoch; }
        self.pending += 1;
        if self.pending < 16 { return None; }
        self.pending = 0;
        Some(self.observed)
    }
}
fn wait_epoch(observed: u32) {
    unsafe {
        windows_sys::Win32::System::Threading::WaitOnAddress(
            STATUS_EPOCH.as_ptr().cast(), (&raw const observed).cast(), 4, 1,
        );
    }
}
fn sleep_due(poll: &mut Poll, render_thread: bool, rva: usize, ready: bool, epoch: u32) -> Option<u32> {
    if render_thread {
        return None;
    }
    poll.sample(rva, ready, epoch)
}
extern "system" fn poll_from(this: Array, index: u32, caller: usize) -> bool {
    thread_local! { static STREAK: std::cell::RefCell<Poll> = Default::default(); }
    let rva = crate::runtime::main_image().and_then(|base| caller.checked_sub(base)).unwrap_or(0);
    let epoch = STATUS_EPOCH.load(Ordering::Acquire);
    let ready = is_complete(this, index);
    if STATUS_DIAG.get() == Some(&true) {
        count_poll(rva, ready);
    }
    if STATUS_WAIT.get() == Some(&true)
        && let Some(observed) = STREAK.with(|p| {
            sleep_due(&mut p.borrow_mut(), larp_core::phase::on_render_thread(), rva, ready, epoch)
        })
    {
        let began = larp_core::flight::qpc_now();
        wait_epoch(observed);
        larp_core::flight::add_ds_wait_since(began);
        return is_complete(this, index);
    }
    ready
}
static POLL_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    poll_status as *const (),
    status_result as *const (),
]);

pub(crate) static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    active_destinations: Arc<AtomicUsize>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const PRIORITY_CLASSES: usize = 4;
const COST: [u64; PRIORITY_CLASSES] = [1000, 100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;
/// Maximum smaller requests that may bypass a blocked minimum-virtual-time
/// winner before `Lanes::start` pauses bypasses so in-flight staging drains.
const MAX_HOL_BYPASS: usize = 4;

#[derive(Clone, Copy)]
struct BlockedWinner {
    lane: u64,
    seq: u64,
    bypasses: usize,
}

struct Lanes {
    workers: usize,
    running_buffers: usize,
    lanes: FastMap<Lane>,
    destinations: destinations::Destinations,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Blocked minimum-virtual-time winner and its bypass count for HoL fairness.
    blocked: Option<BlockedWinner>,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; PRIORITY_CLASSES],
    now: u64,
    lane_now: [u64; PRIORITY_CLASSES],
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Submitted, by sequence number: reads not started (with when they
    /// were submitted, and their destination: [`Command::Read`]), status
    /// entries not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, QueuedRequest, Stamp, Option<Destination>)>,
    pending_title: usize,
    statuses: VecDeque<(u64, Status)>,
    /// Reads running, each with its destination range if it names an
    /// address ([`Request::address_destination`]).
    running: BTreeMap<u64, Option<(usize, usize)>>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    #[cfg(windows)]
    class: usize,
    seq: u64,
    request: QueuedRequest,
    // Retained through finish, even after landed consumes the destination.
    buffer: bool,
    /// Its destination ([`Command::Read`]), taken when it has run.
    into: Option<Destination>,
    staging: u64,
    queued: Stamp,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

#[cfg(windows)]
fn total_ram_mib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `dwLength` is initialized to the struct size and Windows fills the buffer.
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0).then_some(mem.ullTotalPhys >> 20)
}

#[cfg(not(windows))]
fn total_ram_mib() -> Option<u64> {
    None
}

fn total_ram_gib() -> Option<u64> {
    total_ram_mib().map(|mib| mib >> 10)
}

#[inline(never)]
fn dstorage_workers_for(
    ram_mib: Option<u64>,
    parallelism: usize,
    workers: Option<&str>,
    legacy_workers: Option<&str>,
) -> usize {
    let cap = if parallelism >= 16 && ram_mib.is_some_and(|mib| mib >= 24 * 1024) { 6 } else { 4 };
    workers
        .or(legacy_workers)
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map_or_else(|| parallelism.clamp(1, cap), |n| n.clamp(1, 64))
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            let destinations = destinations::Destinations::default();
            Some(Scheduler {
                active_destinations: destinations.active.clone(),
                lanes: Mutex::new(Lanes {
                    workers: 1,
                    running_buffers: 0,
                    lanes: FastMap::default(),
                    destinations,
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: effective_staging(STAGING, staging_override(), total_ram_gib()),
                    starved: false,
                    blocked: None,
                    clock: [0; PRIORITY_CLASSES],
                    now: 0,
                    lane_now: [0; PRIORITY_CLASSES],
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        larp_gpu::pc_dstorage::warm_start();
        bridge::start(scheduler);
        let parallelism = std::thread::available_parallelism().map_or(4, |n| n.get());
        let workers = std::env::var("LARP_DSTORAGE_WORKERS").ok();
        let workers = dstorage_workers_for(total_ram_mib(), parallelism, workers.as_deref(), None);
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(|| work(scheduler))
                    .is_ok()
            })
            .count();
        scheduler.lock().workers = started.max(1);
        tracing::debug!(workers = started, "dstorage: workers");
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(stats::report);
    });
    Some(scheduler)
}

fn enabled(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

fn default_on(flag: &OnceLock<bool>, name: &str) -> bool {
    *flag.get_or_init(|| enabled(std::env::var(name).ok().as_deref()))
}

impl Scheduler {
    fn destination_in_flight(&self, at: usize, len: usize, fast: bool) -> bool {
        // Enqueue publishes under the lock before the address can be used.
        // A zero after the last removal also acquires the completed writes.
        if fast && self.active_destinations.load(Ordering::Acquire) == 0 {
            return false;
        }
        self.lock().destinations.meets(at, len)
    }

    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub fn warm_start(title_dir: &std::path::Path) {
    if larp_gpu::pc_dstorage::enabled() {
        let storage = volume::probe(title_dir);
        if let Some(reason) = storage.reason()
            && std::env::var_os("LARP_PC_DSTORAGE_BUFFERED").as_deref() != Some(std::ffi::OsStr::new("0"))
        {
            let message = volume::warning(reason);
            tracing::warn!(storage = reason, "{message}");
            eprintln!("{message}");
            larp_gpu::overlay::ingame::queue_storage_warning();
        }
        larp_gpu::pc_dstorage::warm_start_for_volume(storage.reason().is_some());
    }
}

/// Requests waiting for a worker and running, over every queue.
#[cfg(feature = "diagnostics")]
fn depth_now() -> (usize, usize) {
    let Some(scheduler) = scheduler() else {
        return (0, 0);
    };
    let lanes = scheduler.lock();
    lanes
        .lanes
        .values()
        .fold((0, 0), |(w, r), l| (w + l.reads.len(), r + l.running.len()))
}

#[cfg(windows)]
#[inline(never)]
fn set_worker_priority(foreground: bool) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let priority = if foreground { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
    unsafe { SetThreadPriority(GetCurrentThread(), priority) };
}

fn normal_priority(into: Option<&Destination>, class: usize, boost_mips: bool) -> bool {
    matches!(into, Some(Destination::Title))
        || (boost_mips && (class >= 2 || matches!(into, Some(Destination::Buffer(_)))))
}

/// A worker: runs the next read of the most deserving queue.
#[inline(never)]
fn work(scheduler: &'static Scheduler) {
    let _ = larp_core::thread_policy::apply_ring_e_thread("DirectStorage decompression");
    Scratch::keep_as_worker();
    #[cfg(windows)]
    set_worker_priority(false);
    #[cfg(windows)]
    static MIP_NORMAL_PRIO: OnceLock<bool> = OnceLock::new();
    #[cfg(windows)]
    let mip_normal_prio = default_on(&MIP_NORMAL_PRIO, "LARP_DSTORAGE_MIP_NORMAL_PRIO");
    let mut lanes = scheduler.lock();
    loop {
        let Some(mut job) = lanes.start() else {
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        stats::started(job.queued);
        #[cfg(windows)]
        let foreground = normal_priority(job.into.as_ref(), job.class, mip_normal_prio);
        BULK_READ.set(job.buffer);
        #[cfg(windows)]
        if foreground {
            set_worker_priority(true);
        }
        let result = execute(&job.request, job.into.as_ref());
        BULK_READ.set(false);
        // Release source staging budget before synchronous mip landing so another
        // queued read can enter staging without waiting on GPU upload scheduling.
        if matches!(job.into, Some(Destination::Buffer(_))) && job.staging > 0 {
            let mut lanes = scheduler.lock();
            lanes.release_staging(&mut job);
            if std::mem::take(&mut lanes.starved) {
                scheduler.work.notify_all();
            }
        }
        // A read into a mip handle's transient buffer: its bytes are in
        // (or failed), and the buffer it completes is detiled and its copy
        // queued here, before the status entry after it is written
        // (`Lanes::finish`): a view the title writes after the status never
        // names a level whose copy is not queued. Its hold on the buffer's
        // memory goes with it.
        if let Some(into) = job.into.take() {
            larp_gpu::mips::landed(into, result.is_ok());
        }
        #[cfg(windows)]
        if foreground {
            set_worker_priority(false);
        }
        stats::finished(&job.request, *result.as_ref().unwrap_or(&Served::Failed));
        // Release the file handle before taking the scheduler lock and before
        // `Lanes::finish` publishes status completion (larp #5461).
        job.request.release_file();
        lanes = scheduler.lock();
        lanes.finish(&job, result.map(drop));
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
    }
}

impl Lanes {
    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any). If the winning lane's
    /// front request exceeds remaining staging, allows up to `MAX_HOL_BYPASS`
    /// smaller front requests from other lanes to bypass, then pauses bypasses
    /// until in-flight staging drains enough for the blocked winner (or
    /// `staged == 0` for oversized requests).
    #[inline(never)]
    fn start(&mut self) -> Option<Job> {
        // Give the last available slot to title memory, even behind a flood
        // on the same lane. Status publication still waits on all earlier seqs.
        let reserve = self.running_buffers >= self.workers.saturating_sub(1)
            && self.lanes.values().any(|lane| lane.pending_title != 0);
        if let Some(blocked) = self.blocked {
            let still_front = self
                .lanes
                .get(&blocked.lane)
                .and_then(|l| l.reads.get(l.next_read(reserve)?))
                .is_some_and(|(seq, ..)| *seq == blocked.seq);
            if !still_front {
                self.blocked = None;
            }
        }

        let clock = self.clock;
        let staged = self.staged;
        let staging = self.staging;
        let key = |l: &Lane, seq: u64| (clock[l.class], l.class, l.clock, seq);
        let fits = |bytes: u64| staged == 0 || staged.saturating_add(bytes) <= staging;

        let (_, winner_id, winner_seq, winner_staging) = self
            .lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (seq, req, _, _) = l.reads.get(l.next_read(reserve)?)?;
                Some((key(l, *seq), id, *seq, staging_bytes(req)))
            })
            .min_by_key(|&(k, _, _, _)| k)?;

        let id = if fits(winner_staging) {
            if self.blocked.is_some_and(|b| b.seq == winner_seq) {
                self.blocked = None;
            }
            winner_id
        } else {
            // Preserve accumulated bypasses if another blocked leader takes
            // over while `staged > 0` so alternating leaders cannot starve.
            let bypasses = self.blocked.map_or(0, |b| b.bypasses);
            if self.blocked.is_none_or(|b| b.seq != winner_seq) {
                self.blocked = Some(BlockedWinner {
                    lane: winner_id,
                    seq: winner_seq,
                    bypasses,
                });
            }
            if bypasses >= MAX_HOL_BYPASS {
                self.starved = true;
                stats::refused();
                return None;
            }
            let Some(bypass_id) = self
                .lanes
                .iter()
                .filter_map(|(&id, l)| {
                    let (seq, req, _, _) = l.reads.get(l.next_read(reserve)?)?;
                    fits(staging_bytes(req)).then_some((key(l, *seq), id))
                })
                .min_by_key(|&(k, _)| k)
                .map(|(_, id)| id)
            else {
                self.starved = true;
                stats::refused();
                return None;
            };
            if let Some(blocked) = &mut self.blocked {
                blocked.bypasses += 1;
            }
            bypass_id
        };
        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        let (seq, request, queued, into) = lane.reads.remove(lane.next_read(reserve)?)?;
        let buffer = matches!(into, Some(Destination::Buffer(_)));
        self.running_buffers += usize::from(buffer);
        lane.pending_title -= usize::from(matches!(into, Some(Destination::Title)));
        let staging = staging_bytes(&request);
        lane.running.insert(seq, request.address_destination());
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            buffer,
            #[cfg(windows)]
            class,
            seq,
            request,
            into,
            staging,
            queued,
        })
    }

    fn release_staging(&mut self, job: &mut Job) {
        self.staged -= std::mem::take(&mut job.staging);
    }

    #[inline(never)]
    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        self.staged -= job.staging;
        self.running_buffers -= usize::from(job.buffer);
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            if let Some(dest) = lane.running.remove(&job.seq) { self.destinations.remove(dest); }
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            if job.request.remaining.as_ref().is_none_or(|n| n.fetch_sub(1, Ordering::AcqRel) == 1) {
                lane.flush();
            }
        }
    }

    /// Moves a queue's enqueued commands to the workers (on the title's
    /// Submit, or because the queue fills).
    fn submit(&mut self, id: u64) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let now = Stamp::now();
        let mut from = lane.reads.len();
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request, into) => {
                    lane.pending_title += usize::from(matches!(into, Some(Destination::Title)));
                    lane.reads.push_back((seq, request, now, into));
                }
                Command::Status(mut status) => {
                    bridge::reserve(lane, id, from);
                    from = lane.reads.len();
                    status.submitted = now;
                    lane.statuses.push_back((seq, status));
                }
            }
        }
        bridge::reserve(lane, id, from);
        lane.flush();
        stats::depth(self.lanes.values().map(|l| l.reads.len()).sum());
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 2).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            reads: VecDeque::new(),
            pending_title: 0,
            statuses: VecDeque::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
            closed: false,
        }
    }

    fn next_read(&self, reserve: bool) -> Option<usize> {
        if !reserve {
            Some(0)
        } else if self.pending_title == 0 {
            None
        } else {
            self.reads.iter().position(|r| matches!(r.3, Some(Destination::Title)))
        }
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len()
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first_key_value().map(|r| *r.0)).any(|s| s < seq) {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            publish_status(status.entry(), first.unwrap_or(S_OK));
            stats::status_written(status.submitted);
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Plain file reads have a bounce buffer too;
/// zlib before BCPack also holds the inflated source alongside the input.
fn staging_bytes(request: &Request) -> u64 {
    let file = request.options & MEMORY_SOURCE == 0;
    let two_stages = request.options & ZLIB != 0 && request.options & BCPACK != 0;
    u64::from(file) * u64::from(request.source_size)
        + u64::from(two_stages) * u64::from(request.intermediate_size)
}

/// Notifies `larp_gpu::mips` that an unrun read's transient mip buffer failed
/// so its buffer and open mip-change counter are released. Must be called
/// without holding the scheduler lock.
fn drop_unrun(command: Command) {
    if let Command::Read(_, Some(into)) = command {
        larp_gpu::mips::landed(into, false);
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut dropped = Vec::new();
    let mut dropped_requests = Vec::new();
    let mut lanes = scheduler.lock();
    let Lanes { lanes: queues, destinations, .. } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    for command in lane.unsubmitted.drain(..) {
        if let Command::Read(r, into) = command {
            destinations.remove(r.address_destination());
            dropped_requests.push(r);
            if let Some(into) = into {
                dropped.push(into);
            }
        }
    }
    for (_, r, _, into) in lane.reads.drain(..) {
        destinations.remove(r.address_destination());
        dropped_requests.push(r);
        if let Some(into) = into {
            dropped.push(into);
        }
    }
    lane.pending_title = 0;
    lane.statuses.clear(); // releases their arrays
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
    drop(lanes);
    drop(dropped_requests);
    for into in dropped {
        larp_gpu::mips::landed(into, false);
    }
}

/// A read request as the title builds it in guest memory (`DSTORAGE_REQUEST_X`, 0x48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawRequest {
    options: u64,
    destination: *mut c_void,
    _page_offset: u64,
    destination_size: u32,
    source: *const c_void,
    offset: u64,
    source_size: u32,
    intermediate_size: u32,
    tag: u64,
    name: *const c_char,
}

const _: () = {
    assert!(std::mem::size_of::<RawRequest>() == 0x48);
    assert!(std::mem::offset_of!(RawRequest, options) == 0x00);
    assert!(std::mem::offset_of!(RawRequest, destination) == 0x08);
    assert!(std::mem::offset_of!(RawRequest, _page_offset) == 0x10);
    assert!(std::mem::offset_of!(RawRequest, destination_size) == 0x18);
    assert!(std::mem::offset_of!(RawRequest, source) == 0x20);
    assert!(std::mem::offset_of!(RawRequest, offset) == 0x28);
    assert!(std::mem::offset_of!(RawRequest, source_size) == 0x30);
    assert!(std::mem::offset_of!(RawRequest, intermediate_size) == 0x34);
    assert!(std::mem::offset_of!(RawRequest, tag) == 0x38);
    assert!(std::mem::offset_of!(RawRequest, name) == 0x40);
};

/// Internal packed representation of a DirectStorage read request (64 bytes, 1 cache line).
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers (such a request fails, [`execute`]).
    destination: *mut c_void,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
    destination_size: u32,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// With `PAGE_DESTINATION`, where in the first page the destination starts.
    _page_offset: u16,
}

const _: () = assert!(std::mem::size_of::<Request>() == 64);

impl From<RawRequest> for Request {
    #[inline]
    fn from(raw: RawRequest) -> Self {
        Self {
            options: raw.options,
            destination: raw.destination,
            _page_offset: raw._page_offset as u16,
            source: raw.source,
            offset: raw.offset,
            tag: raw.tag,
            name: raw.name,
            destination_size: raw.destination_size,
            source_size: raw.source_size,
            intermediate_size: raw.intermediate_size,
        }
    }
}

impl Request {
    /// The range of title memory the read writes, if it names it by address
    /// (not with `PAGE_DESTINATION`).
    fn address_destination(&self) -> Option<(usize, usize)> {
        (self.options & PAGE_DESTINATION == 0).then_some((self.destination as usize, self.destination_size as usize))
    }

    /// Our file object for a file-backed request (`None` for memory sources,
    /// unsupported options that never dereference `source`, or null; larp #5461).
    fn file_source(&self) -> Option<*mut Instance<File>> {
        (self.options & !(ZLIB | BCPACK) == 0 && !self.source.is_null())
            .then(|| self.source.cast_mut().cast())
    }
}

/// A queued read request, holding a reference on its file source (if any) so
/// releasing an `IDStorageFile` after enqueueing cannot free it while the
/// request is still queued or running (larp #5461).
struct QueuedRequest {
    request: Request,
    remaining: Option<Arc<AtomicUsize>>,
}

impl QueuedRequest {
    fn new(request: Request) -> Self {
        if let Some(file) = request.file_source() {
            add_ref_instance(file);
        }
        Self { request, remaining: None }
    }

    /// Releases the held file reference early (outside the scheduler lock and
    /// before status completion is published).
    fn release_file(&mut self) {
        if let Some(file) = self.request.file_source() {
            self.request.source = std::ptr::null();
            release(file);
        }
    }
}

impl Drop for QueuedRequest {
    fn drop(&mut self) {
        self.release_file();
    }
}

impl std::ops::Deref for QueuedRequest {
    type Target = Request;

    fn deref(&self) -> &Request {
        &self.request
    }
}

/// Whether a read the layer serves, enqueued and not finished or dropped,
/// writes title memory in `[at, at + len)` by address: the streaming
/// allocator's question before it hands a released block out again
/// (`larp_gpu::pager` `install`).
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    let Some(scheduler) = scheduler() else {
        return false;
    };
    static FAST: OnceLock<bool> = OnceLock::new();
    scheduler.destination_in_flight(at, len, default_on(&FAST, "LARP_DSTORAGE_FAST_EMPTY_PROBE"))
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
/// The destination is physical pages: the title's streaming pager's pool
/// named its pages so, and it does not run (`larp_gpu::pager`), so every
/// read names its destination by address. A request with it fails, said
/// once ([`execute`]).
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

enum Command {
    /// A read, with where its address destination lies, asked at its
    /// enqueue (`larp_gpu::mips::destination`; none for page
    /// destinations): from then on the request names that memory, and one
    /// in a mip handle's transient buffer holds the buffer's memory until
    /// the request has run (`larp_gpu::mips::landed`) or is dropped
    /// unrun (a queue closed).
    Read(QueuedRequest, Option<Destination>),
    Status(Status),
}


/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// When the title submitted it.
    submitted: Stamp,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const RawRequest) {
    // SAFETY: the title passes its 0x48-byte `DSTORAGE_REQUEST_X` (null tolerated).
    let Some(&raw) = (unsafe { request.as_ref() }) else {
        return;
    };
    let request = Request::from(raw);
    let into = request
        .address_destination()
        .map(|(at, len)| larp_gpu::mips::destination(at, len));
    queue(this, Command::Read(QueuedRequest::new(request), into));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
            submitted: Stamp::now(),
        }),
    );
}

/// Adds a command to the queue; blocks while the queue is full. A queue's
/// requests start at the title's Submit and not before.
///
/// The title fills a batch of up to 4,095 requests into a queue of 4,159
/// (`g_xmem_stream_batch_request_limit` 4095, set by sub_1428CB7D0; the
/// queue line in the log says its capacity) and only at its own Submit
/// (`xmem_pager_submit_vfn` 0x1400E88F0) makes their destinations: first
/// `xmem_pager_flush` 0x140F2C470 maps the batch's pages in its CPU window
/// (`XMemMapPhysicalPagesScatter`) and its GPU window (the page-mapping
/// copies) and writes each mapped page's physical frame into
/// `g_xmem_pager_page_frames` (`xmem_pager_set_page_frame` 0x1455AA6A0,
/// called only there), the array a page-destination request names; then
/// it enqueues the status entry and submits. A request started before
/// that reads the page array of the last mapping of those pages (no code
/// clears an entry when a page is unmapped: `xmem_pager_take_page_frame`
/// 0x14221BA60 leaves it) or zeros (`filled`), and an address destination
/// in the CPU window is written before its pages are mapped there: the
/// bytes go to the pages of the range's previous owner, and the pages the
/// title's resource gets keep what they held. The title sees the request
/// complete all the same and places the resource.
///
/// A queue submits on its own only when it is full and the title could
/// otherwise wait for room forever (never with the title's batches, which
/// fit).
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        drop_unrun(command);
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            drop(lanes);
            drop_unrun(command);
            return; // closed: dropped (a status releases its array; mip reads land failed)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Full with commands the title has not submitted: nothing would
        // ever make room. They go now.
        if !lane.unsubmitted.is_empty() {
            lanes.submit(id);
            scheduler.work.notify_all();
            continue;
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    let Lanes { lanes: queues, destinations, .. } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        drop(lanes);
        drop_unrun(command);
        return;
    };
    if let Command::Read(r, _) = &command { destinations.add(r.address_destination()); }
    lane.unsubmitted.push(command);
}

fn wake_on_submit(pending: usize, skip_empty: bool) -> bool {
    pending != 0 || !skip_empty
}

extern "system" fn submit(this: QueueRef) {
    let _zone = larp_tracy::zone!("dstorage: the title submits");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    static SKIP_EMPTY: OnceLock<bool> = OnceLock::new();
    let skip_empty = default_on(&SKIP_EMPTY, "LARP_DSTORAGE_SKIP_EMPTY_WAKE");
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len());
    tracing::trace!(commands = pending, "dstorage: submit");
    lanes.submit(id);
    // Preserve flush, scheduling clocks and depth sampling even on empty
    // batches. Credit returns and worker finishes have their own wakes.
    if wake_on_submit(pending, skip_empty) {
        scheduler.work.notify_all();
    }
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Says why a request failed; its result.
fn fail(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    fail_with_read(request, hr, why, None)
}

fn fail_with_read(request: &Request, hr: HRESULT, why: &str, read: Option<usize>) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        source_size = request.source_size,
        ?read,
        archive = file_id(request).and_then(FileId::basename),
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = text(request.name),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}"
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served.
#[inline(never)]
fn execute(request: &Request, into: Option<&Destination>) -> Result<Served, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: request", "{} B", request.destination_size);
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| fail(request, hr, why);
    if options & PAGE_DESTINATION != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                options = format_args!("{options:#x}"),
                destination_size = request.destination_size,
                name = text(request.name),
                "dstorage: requests that name their destination by physical pages are not supported: they fail \
                 with their destinations unwritten"
            );
        });
        return Err(E_NOTIMPL);
    }
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        if !matches!(into, Some(Destination::Title | Destination::Buffer(_))) {
            return Err(fail(E_INVALIDARG, "copying"));
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        // Opening title pages before file I/O leaves them exposed throughout
        // the disk wait, and reports a write even if no bytes could be read.
        let bytes = if options & MEMORY_SOURCE == 0 {
            Some(read_file_source(request)?)
        } else { None };
        return stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                if let Some(data) = &bytes { out.copy_from_slice(data); }
                else { read_into(request, out)?; }
                Ok(size)
            })
        })
        .map(|()| Served::Plain)
        .map_err(|hr| fail(hr, "copying"));
    }
    #[cfg(feature = "bcpack")]
    {
        execute_compressed(request, into, bc, size, hard_fail_bcpack())
    }
    #[cfg(not(feature = "bcpack"))]
    {
        execute_compressed(request, into, bc, size)
    }
}

fn log_unbaked_bcpack_error(request: &Request, bc: u8, msg: &str) {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::error!(
            count = n,
            bc,
            options = format_args!("{:#x}", request.options),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            name = text(request.name),
            "dstorage: {msg}"
        );
    }
}

#[cfg(feature = "bcpack")]
fn hard_fail_bcpack_env(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

#[cfg(feature = "bcpack")]
fn hard_fail_bcpack() -> bool {
    static HARD_FAIL: OnceLock<bool> = OnceLock::new();
    *HARD_FAIL.get_or_init(|| {
        hard_fail_bcpack_env(std::env::var_os("LARP_PC_DSTORAGE_HARD_FAIL_BCPACK").as_deref())
    })
}

#[cfg(feature = "bcpack")]
fn execute_compressed(
    request: &Request,
    into: Option<&Destination>,
    bc: u8,
    size: usize,
    hard_fail: bool,
) -> Result<Served, HRESULT> {
    let options = request.options;
    let tables = if bc != 0 {
        if options & MEMORY_SOURCE == 0 || hard_fail {
            larp_gpu::pc_dstorage::record_bcpack_miss();
        }
        if hard_fail {
            log_unbaked_bcpack_error(
                request,
                bc,
                "unbaked BCPack block rejected by LARP_PC_DSTORAGE_HARD_FAIL_BCPACK=1; bake with ttpfbake/rds5-bcpack-bake",
            );
            return Err(E_NOTIMPL);
        }
        Some(bcpack_tables()?)
    } else {
        None
    };
    let source = unpacked_source(request, bc)?;
    stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| unpack(request, bc, tables, &source, out))
    })?;
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

#[cfg(not(feature = "bcpack"))]
fn execute_compressed(
    request: &Request,
    into: Option<&Destination>,
    bc: u8,
    size: usize,
) -> Result<Served, HRESULT> {
    let options = request.options;
    if bc != 0 {
        larp_gpu::pc_dstorage::record_bcpack_miss();
        log_unbaked_bcpack_error(
            request,
            bc,
            "unbaked BCPack block encountered in runtime built without bcpack feature; bake with ttpfbake/rds5-bcpack-bake",
        );
        return Err(E_NOTIMPL);
    }
    let source = read_source(request)?;
    stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| unpack_zlib(request, &source, out))
    })?;
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

#[cfg(test)]
fn pc_fill(request: &Request, into: Option<&Destination>, read: impl FnOnce(&mut [u8]) -> bool) -> bool {
    let Some(mut output) = bridge::Output::new(request.destination_size as usize, into) else { return false };
    let out = unsafe { std::slice::from_raw_parts_mut(output.ptr(request), request.destination_size as usize) };
    output.finish(request, into, read(out))
}

fn write_bytes(request: &Request, into: Option<&Destination>, data: &[u8]) -> Result<(), HRESULT> {
    stats::timed(Phase::Write, || {
        into_destination(request, into, data.len(), |out| {
            out.copy_from_slice(data);
            Ok(data.len())
        })
    })
}

fn pc_recording() -> bool {
    static RECORD: OnceLock<bool> = OnceLock::new();
    *RECORD.get_or_init(|| larp_gpu::pc_dstorage::enabled()
        && std::env::var_os("LARP_NVDS_RECORD").is_some_and(|s| !s.is_empty()))
}

// Preserve the NVDS recorder's path eligibility for native DirectStorage files.
fn direct_record_path(host_path: &std::path::Path) -> Option<Box<str>> {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use windows_sys::Win32::{
        Foundation::INVALID_HANDLE_VALUE,
        Storage::FileSystem::{FILE_ATTRIBUTE_REPARSE_POINT, FindClose, FindFirstFileW, WIN32_FIND_DATAW},
    };

    let parent = host_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let path = parent.canonicalize().ok()?.join(host_path.file_name()?);
    let wide: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut entry = WIN32_FIND_DATAW::default();
    let find = unsafe { FindFirstFileW(wide.as_ptr(), &mut entry) };
    if find == INVALID_HANDLE_VALUE {
        return None;
    }
    unsafe { FindClose(find) };
    (entry.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT == 0).then(|| host_path.to_string_lossy().into())
}

fn record_pc(key: &[u8; 48], path: &str) {
    use std::io::Write;
    type Recorder = Mutex<(std::fs::File, std::collections::HashSet<[u8; 48]>)>;
    static LOG: OnceLock<Option<Recorder>> = OnceLock::new();
    if path.contains(['\t', '\r', '\n']) { return; }
    if let Some(rec) = LOG.get_or_init(|| {
        let file = std::fs::OpenOptions::new().write(true).create_new(true)
            .open(std::env::var_os("LARP_NVDS_RECORD")?).ok()?;
        Some(Mutex::new((file, Default::default())))
    }) {
        let mut rec = rec.lock().unwrap_or_else(|e| e.into_inner());
        if rec.1.insert(*key) {
            let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
            let _ = writeln!(rec.0, "{hex}\t{path}");
        }
    }
}

/// The store's name for a request's file (none for a memory source).
fn file_id(request: &Request) -> Option<&FileId> {
    let file = request.file_source()?;
    // SAFETY: a file object we created; the title keeps it open until the
    // request completes.
    unsafe { &*file }.state.id.as_ref()
}

/// A compressed request's source as the last stage takes it: read, and
/// with zlib before BCPack (the console's order) inflated.
#[cfg(feature = "bcpack")]
fn unpacked_source(request: &Request, bc: u8) -> Result<Source, HRESULT> {
    if bc != 0 && request.options & ZLIB != 0 {
        let (source, mut packed) = with_intermediate(
            request.source_size as usize,
            request.intermediate_size as usize,
            || read_source(request),
            || fail(request, E_OUTOFMEMORY, "allocating intermediate scratch"),
        )?;
        let n = inflate(&source, &mut packed).map_err(|hr| fail(request, hr, "zlib"))?;
        packed.truncate(n);
        return Ok(Source::Read(packed));
    }
    read_source(request)
}

#[cfg(any(feature = "bcpack", test))]
fn with_intermediate<S>(
    source_size: usize,
    intermediate_size: usize,
    read: impl FnOnce() -> Result<S, HRESULT>,
    out_of_memory: impl FnOnce() -> HRESULT,
) -> Result<(S, Scratch), HRESULT> {
    let reserved = if intermediate_size > source_size { Scratch::take_kept(intermediate_size) } else { None };
    let source = read()?;
    let intermediate = match reserved {
        Some(kept) => kept,
        None => Scratch::try_take(intermediate_size).map_err(|_| out_of_memory())?,
    };
    Ok((source, intermediate))
}

fn unpack_zlib(request: &Request, source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    inflate(source, out).or_else(|hr| {
        if request.options == ZLIB {
            if let Some(file) = request.file_source() {
                // SAFETY: the queued request keeps the original handle live.
                let state = &unsafe { &*file }.state;
                let archive = state.id.as_ref().and_then(FileId::basename);
                match retry_archive(source, out, archive, request.offset, state.length().ok(), |bytes, offset| {
                    state.read(bytes, offset, false)
                }) {
                    Ok(n) => return Ok(n),
                    Err(RetryError::Read { read, hr: retry_hr }) => {
                        fail_with_read(request, retry_hr, "original-handle recovery read", Some(read));
                    }
                    Err(RetryError::Decode) => {}
                }
            }
        }
        Err(fail_with_read(request, hr, "zlib", Some(source.len())))
    })
}

/// The last stage into `out` (the destination's size): BCPack with
/// `tables`, else zlib. Returns the bytes it produced.
#[cfg(feature = "bcpack")]
fn unpack(request: &Request, bc: u8, tables: Option<&Tables>, source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    match tables {
        Some(tables) => stats::timed(Phase::Unpack, || bcpack::decode(bc, source, out, tables))
            .map(|()| out.len())
            .map_err(|e| fail(request, INVALID_DATA, &e.to_string())),
        None => unpack_zlib(request, source, out),
    }
}

const ARCHIVE_RETRY_BYTES: usize = 4 << 20;

#[derive(Debug, PartialEq, Eq)]
enum RetryError {
    Read { read: usize, hr: HRESULT },
    Decode,
}

#[cold]
fn retry_archive(
    source: &[u8],
    out: &mut [u8],
    archive: Option<&str>,
    offset: u64,
    length: Option<u64>,
    mut read: impl FnMut(&mut [u8], u64) -> Result<(), (usize, HRESULT)>,
) -> Result<usize, RetryError> {
    let len = source.len();
    if len == 0 || len > ARCHIVE_RETRY_BYTES || out.len() > ARCHIVE_RETRY_BYTES {
        return Err(RetryError::Decode);
    }
    let end = offset.checked_add(len as u64).ok_or(RetryError::Decode)?;
    // A 64 KiB chunk may need a short trailer its declared size leaves out.
    // Smaller pages can also be cut a few bytes short (a known body-mod case:
    // a 2400-byte page whose declared 418-byte stream needs 423): give such
    // reads a bounded window past the declared source, never past the file.
    let tail = if archive.is_some_and(|name| name.ends_with(".rpf")) {
        let want = if out.len() == 64 << 10 { 4 } else if out.len() <= 1 << 20 { 4096 } else { 0 };
        length.unwrap_or(end).saturating_sub(end).min(want) as usize
    } else {
        0
    };
    let tail = tail.min(ARCHIVE_RETRY_BYTES - len);
    let mut fresh = Scratch::try_take(len + tail).map_err(|_| RetryError::Decode)?;
    let mut decoded = Scratch::try_take(out.len()).map_err(|_| RetryError::Decode)?;
    let io_error = |(read, hr)| RetryError::Read { read, hr };
    read(&mut fresh[..len], offset).map_err(io_error)?;
    let written = match inflate_zlib(&fresh[..len], &mut decoded) {
        Ok(n) => n,
        Err(_) if tail > 0 => {
            read(&mut fresh[len..], end).map_err(io_error)?;
            inflate_zlib(&fresh, &mut decoded).map_err(|_| RetryError::Decode)?
        }
        Err(_) => return Err(RetryError::Decode),
    };
    // After a failed initial decode, publishing a short rerun would leave
    // bytes from the first failed attempt in the reported destination.
    if written != out.len() {
        return Err(RetryError::Decode);
    }
    out.copy_from_slice(&decoded);
    tracing::warn!(archive, offset, requested = len, written, "dstorage: recovered zlib using the original file handle");
    Ok(written)
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: inflate");
    stats::timed(Phase::Inflate, || inflate_into(source, out))
}

/// `LARP_INFLATE`: `libdeflate` / `1` / unset (default ON) uses libdeflate 1.27
/// whole-buffer SIMD inflate; `0` / `off` / `zlib` / `zlib_rs` uses `zlib_rs`;
/// `check` runs both and logs any byte mismatch.
fn inflate_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("LARP_INFLATE")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("1") | Some("on") | Some("libdeflate") => 1,
            Some("check") => 2,
            Some("0") | Some("off") | Some("zlib") | Some("zlib_rs") => 0,
            Some(other) => {
                tracing::warn!("dstorage: unknown LARP_INFLATE={other}; using libdeflate");
                1
            }
        };
        if m != 0 {
            tracing::info!(
                mode = if m == 1 { "libdeflate" } else { "check" },
                "dstorage: zlib streams inflated with libdeflate 1.27 (LARP_INFLATE)"
            );
        }
        m
    })
}

fn inflate_into(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    match inflate_mode() {
        0 => inflate_zlib(source, out),
        1 => inflate_libdeflate(source, out),
        _ => {
            let r = inflate_zlib(source, out);
            thread_local! {
                static OTHER: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            static DIFFS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            OTHER.with_borrow_mut(|other| {
                other.clear();
                other.resize(out.len(), 0);
                let s = inflate_libdeflate(source, other);
                let same = match (&r, &s) {
                    (Ok(n), Ok(m)) => n == m && out[..*n] == other[..*m],
                    (Err(_), Err(_)) => true,
                    _ => false,
                };
                if !same && DIFFS.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::error!(
                        source = source.len(),
                        room = out.len(),
                        zlib_rs = ?r,
                        libdeflate = ?s,
                        "dstorage (LARP_INFLATE=check): libdeflate and zlib_rs differ"
                    );
                }
            });
            r
        }
    }
}

fn inflate_libdeflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    with_libdeflate(|d| d.zlib(source, out))
}

fn with_libdeflate(
    run: impl FnOnce(&mut larp_deflate::Decompressor) -> Result<usize, larp_deflate::Error>,
) -> Result<usize, HRESULT> {
    thread_local! {
        static D: std::cell::RefCell<Option<larp_deflate::Decompressor>> = const { std::cell::RefCell::new(None) };
    }
    D.with_borrow_mut(|d| {
        if d.is_none() {
            *d = larp_deflate::Decompressor::new();
        }
        let Some(d) = d.as_mut() else {
            tracing::debug!("dstorage: libdeflate: no decompressor");
            return Err(INVALID_DATA);
        };
        run(d).map_err(|e| {
            tracing::debug!(result = e.0, "dstorage: zlib stream (libdeflate)");
            INVALID_DATA
        })
    })
}

fn inflate_zlib(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
#[cfg(feature = "bcpack")]
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why}");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::trace!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables larp ships with.
#[cfg(feature = "bcpack")]
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<Source, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read the source");
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Source::Title(bytes));
    }
    read_file_source(request).map(Source::Read)
}

enum Source {
    Title(&'static [u8]),
    Read(Scratch),
}

impl std::ops::Deref for Source {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Source::Title(bytes) => bytes,
            Source::Read(scratch) => scratch,
        }
    }
}

const SCRATCH_MOST: usize = 8 << 20;
const SCRATCH_SPARE_MOST: usize = 1 << 20;
const SCRATCH_KEPT: usize = 2;

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
    static SCRATCH_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn scratch_fit(kept: &[Vec<u8>], len: usize) -> Option<usize> {
    kept.iter()
        .enumerate()
        .filter(|(_, buf)| buf.capacity() >= len)
        .min_by_key(|(_, buf)| buf.capacity())
        .map(|(at, _)| at)
}

fn scratch_pick(kept: &[Vec<u8>], len: usize) -> Option<usize> {
    let largest = || kept.iter().enumerate().max_by_key(|(_, buf)| buf.capacity()).map(|(at, _)| at);
    scratch_fit(kept, len).or_else(largest)
}

fn scratch_keep(kept: &mut Vec<Vec<u8>>, buf: Vec<u8>, worker: bool) {
    let (first_most, room) = if worker { (SCRATCH_MOST, SCRATCH_KEPT) } else { (SCRATCH_SPARE_MOST, 1) };
    kept.push(buf);
    kept.sort_unstable_by_key(|buf| std::cmp::Reverse(buf.capacity()));
    let mut most = first_most;
    kept.retain(|buf| {
        let keep = buf.capacity() <= most;
        if keep {
            most = SCRATCH_SPARE_MOST;
        }
        keep
    });
    kept.truncate(room);
}

struct Scratch {
    buf: Vec<u8>,
    len: usize,
}

impl Scratch {
    #[cfg(test)]
    fn take(len: usize) -> Self {
        Self::try_take(len).expect("dstorage scratch allocation")
    }

    fn keep_as_worker() {
        SCRATCH_WORKER.with(|worker| worker.set(true));
    }

    #[cfg(any(feature = "bcpack", test))]
    fn take_kept(len: usize) -> Option<Self> {
        let mut buf = SCRATCH.with(|s| {
            let mut kept = s.borrow_mut();
            scratch_fit(&kept, len).map(|at| kept.swap_remove(at))
        })?;
        buf.resize(len, 0);
        Some(Scratch { buf, len })
    }

    fn try_take(len: usize) -> Result<Self, std::collections::TryReserveError> {
        let kept = if len <= SCRATCH_MOST {
            SCRATCH.with(|s| {
                let mut kept = s.borrow_mut();
                scratch_pick(&kept, len).map(|at| kept.swap_remove(at))
            })
        } else {
            None
        };
        let mut buf = kept.unwrap_or_default();
        if buf.len() < len {
            buf.try_reserve_exact(len - buf.len())?;
            buf.resize(len, 0);
        }
        Ok(Scratch { buf, len })
    }

    #[cfg(any(feature = "bcpack", test))]
    fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buf[..self.len]
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.buf.capacity() > SCRATCH_MOST {
            return;
        }
        let buf = std::mem::take(&mut self.buf);
        let worker = SCRATCH_WORKER.try_with(std::cell::Cell::get).unwrap_or(false);
        let _ = SCRATCH.try_with(|s| scratch_keep(&mut s.borrow_mut(), buf, worker));
    }
}

#[cfg(test)]
mod scratch_tests {
    use super::*;

    #[test]
    fn staging_floor_follows_installed_ram_tiers() {
        assert_eq!(staging_floor(None), STAGING);
        assert_eq!(staging_floor(Some(8)), STAGING);
        assert_eq!(staging_floor(Some(13)), STAGING);
        assert_eq!(staging_floor(Some(14)), 64 << 20);
        assert_eq!(staging_floor(Some(15)), 64 << 20);
        assert_eq!(staging_floor(Some(16)), 64 << 20);
        assert_eq!(staging_floor(Some(19)), 64 << 20);
        assert_eq!(staging_floor(Some(20)), 96 << 20);
        assert_eq!(staging_floor(Some(31)), 96 << 20);
        assert_eq!(staging_floor(Some(32)), 96 << 20);
        assert_eq!(staging_floor(Some(128)), 96 << 20);
    }

    #[test]
    fn effective_staging_raises_the_title_request_to_the_ram_floor() {
        let title = STAGING;
        assert_eq!(effective_staging(title, None, None), 32 << 20);
        assert_eq!(effective_staging(title, None, Some(8)), 32 << 20);
        assert_eq!(effective_staging(title, None, Some(15)), 64 << 20);
        assert_eq!(effective_staging(title, None, Some(16)), 64 << 20);
        assert_eq!(effective_staging(title, None, Some(31)), 96 << 20);
        assert_eq!(effective_staging(title, None, Some(32)), 96 << 20);
        assert_eq!(effective_staging(256 << 20, None, Some(32)), 256 << 20);
        assert_eq!(effective_staging(8 << 20, None, Some(8)), STAGING);
    }

    #[test]
    fn archive_pressure_reclaims_once_and_resumes_at_the_unread_suffix() {
        let released = std::cell::Cell::new(0);
        let mut out = [0; 4];
        let mut calls = 0;
        let result = read_exact_with(
            &mut out,
            17,
            |buf, at| {
                calls += 1;
                match calls {
                    1 => {
                        assert_eq!(at, 17);
                        buf[..2].copy_from_slice(b"ab");
                        Ok(2)
                    }
                    2 => Err(std::io::Error::from_raw_os_error(ERROR_NO_SYSTEM_RESOURCES)),
                    3 => {
                        assert_eq!(released.get(), 1);
                        assert_eq!(at, 19);
                        buf.copy_from_slice(b"cd");
                        Ok(2)
                    }
                    _ => unreachable!(),
                }
            },
            || released.set(released.get() + 1),
        );
        assert_eq!(result, Ok(()));
        assert_eq!(&out, b"abcd");
        assert_eq!((calls, released.get()), (3, 1));
    }

    #[test]
    fn archive_pressure_is_bounded_and_other_errors_pass_through() {
        let pressure = 0x8007_05aa_u32 as i32;
        let denied = 0x8007_0005_u32 as i32;
        for (first, last, expected, done, reclaims) in [
            (5, Ok(0), denied, 2, 0),
            (1450, Err(1450), pressure, 3, 1),
            (1450, Err(5), denied, 3, 1),
            (1450, Ok(0), END_OF_FILE, 3, 1),
        ] {
            let mut out = [0; 4];
            let mut steps = [Ok(2), Err(first), Ok(1), last].into_iter();
            let mut releases = 0;
            let result = read_exact_with(
                &mut out,
                17,
                |buf, at| {
                    assert_eq!(at + buf.len() as u64, 21);
                    match steps.next().unwrap() {
                        Ok(n) => {
                            buf[..n].fill(1);
                            Ok(n)
                        }
                        Err(code) => Err(std::io::Error::from_raw_os_error(code)),
                    }
                },
                || releases += 1,
            );
            assert_eq!(result, Err((done, expected)));
            assert_eq!(releases, reclaims);
            assert_eq!(out, if done == 2 { [1, 1, 0, 0] } else { [1, 1, 1, 0] });
        }
    }

    #[test]
    fn archive_reads_keep_retrying_interrupts_without_spending_the_reclaim() {
        let mut out = [0; 3];
        let mut steps = [
            Err(std::io::ErrorKind::Interrupted.into()),
            Ok(1),
            Err(std::io::Error::from_raw_os_error(ERROR_NO_SYSTEM_RESOURCES)),
            Err(std::io::ErrorKind::Interrupted.into()),
            Ok(2),
        ]
        .into_iter();
        let mut releases = 0;
        let result = read_exact_with(
            &mut out,
            0,
            |buf, _| {
                let step: std::io::Result<usize> = steps.next().unwrap();
                step.inspect(|&n| buf[..n].fill(4))
            },
            || releases += 1,
        );
        assert_eq!(result, Ok(()));
        assert_eq!(out, [4, 4, 4]);
        assert_eq!(releases, 1);
        assert_eq!(read_exact_with(&mut out, u64::MAX, |_, _| unreachable!(), || unreachable!()), Err((0, END_OF_FILE)));
    }

    #[test]
    fn explicit_staging_override_wins_over_the_ram_floor() {
        for ram in [None, Some(8), Some(16), Some(32)] {
            assert_eq!(effective_staging(STAGING, Some(16 << 20), ram), 16 << 20);
            assert_eq!(effective_staging(STAGING, Some(48 << 20), ram), 48 << 20);
            assert_eq!(effective_staging(STAGING, Some(512 << 20), ram), 512 << 20);
        }
    }

    /// A mip buffer's destination is written whole: what the request does
    /// not bring is zeros, whatever the buffer held before.

    #[test]
    fn scratch_is_reused_on_its_thread_up_to_the_cap() {
        SCRATCH.with(|s| s.borrow_mut().clear());
        Scratch::keep_as_worker();
        let first = Scratch::take(1000);
        assert_eq!(first.len(), 1000);
        let at = first.buf.as_ptr();
        drop(first);
        let mut again = Scratch::take(300);
        assert_eq!(again.len(), 300);
        assert_eq!(again.buf.as_ptr(), at);
        again.copy_from_slice(&[7; 300]);
        again.truncate(10);
        assert_eq!(&*again, &[7; 10]);
        let other = Scratch::take(50);
        assert_ne!(other.buf.as_ptr(), at);
        drop((again, other));
        assert_eq!(SCRATCH.with(|s| s.borrow().len()), 2);
        drop(Scratch::take(16));
        assert_eq!(SCRATCH.with(|s| s.borrow().len()), 2);
        let big = Scratch::take(SCRATCH_MOST + 1);
        assert_eq!(big.len(), SCRATCH_MOST + 1);
        drop(big);
        assert!(SCRATCH.with(|s| s.borrow().iter().all(|b| b.len() <= SCRATCH_MOST)));
    }

    #[test]
    fn growing_requests_near_the_cap_never_keep_more_than_it() {
        SCRATCH.with(|s| s.borrow_mut().clear());
        Scratch::keep_as_worker();
        for len in [SCRATCH_MOST / 2, SCRATCH_MOST * 3 / 4, SCRATCH_MOST - 1, SCRATCH_MOST] {
            drop(Scratch::take(len));
            assert!(SCRATCH.with(|s| s.borrow().iter().all(|b| b.capacity() <= SCRATCH_MOST)), "{len}");
        }
        assert_eq!(SCRATCH.with(|s| s.borrow().len()), 1);
    }

    fn kept_capacities() -> Vec<usize> {
        SCRATCH.with(|s| s.borrow().iter().map(Vec::capacity).collect())
    }

    fn kept_addresses() -> Vec<usize> {
        let mut at: Vec<usize> = SCRATCH.with(|s| s.borrow().iter().map(|b| b.as_ptr() as usize).collect());
        at.sort_unstable();
        at
    }

    #[test]
    fn a_worker_keeps_one_large_buffer_and_one_small_spare() {
        std::thread::spawn(|| {
            Scratch::keep_as_worker();
            let spike = (Scratch::take(SCRATCH_MOST), Scratch::take(SCRATCH_MOST / 2));
            drop(spike);
            assert_eq!(kept_capacities(), [SCRATCH_MOST]);

            let burst = (Scratch::take(512 << 10), Scratch::take(700 << 10));
            drop(burst);
            let caps = kept_capacities();
            assert_eq!(caps.len(), 2);
            assert_eq!(caps[0], SCRATCH_MOST);
            assert!(caps[1] <= SCRATCH_SPARE_MOST);
            let settled = kept_addresses();
            for _ in 0..16 {
                let burst = (Scratch::take(700 << 10), Scratch::take(SCRATCH_SPARE_MOST / 2));
                let mut used = vec![burst.0.buf.as_ptr() as usize, burst.1.buf.as_ptr() as usize];
                used.sort_unstable();
                assert_eq!(used, settled);
                drop(burst);
                assert_eq!(kept_addresses(), settled);
            }

            let spike = (Scratch::take(SCRATCH_MOST), Scratch::take(SCRATCH_MOST), Scratch::take(3 << 20));
            drop(spike);
            assert_eq!(kept_capacities(), [SCRATCH_MOST]);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_large_intermediate_keeps_the_large_buffer_and_a_small_source_settles_in_the_spare() {
        std::thread::spawn(|| {
            Scratch::keep_as_worker();
            drop(Scratch::take(4 << 20));
            let large = kept_addresses();
            assert_eq!(large.len(), 1);
            let mut small = None;
            for _ in 0..8 {
                let (source, intermediate) =
                    with_intermediate(512 << 10, 4 << 20, || Ok(Scratch::take(512 << 10)), || E_OUTOFMEMORY).unwrap();
                assert_eq!(intermediate.buf.as_ptr() as usize, large[0]);
                let at = source.buf.as_ptr() as usize;
                assert_eq!(*small.get_or_insert(at), at);
                drop((source, intermediate));
                assert_eq!(kept_capacities(), [4 << 20, 512 << 10]);
            }
        })
        .join()
        .unwrap();
    }

    fn truncated_read(size: usize) -> Result<Scratch, HRESULT> {
        check_file_range(0, size, size as u64 - 1).map(|()| Scratch::take(size))
    }

    #[test]
    fn a_truncated_source_with_a_cold_pool_fails_eof_before_any_intermediate_allocation() {
        std::thread::spawn(|| {
            Scratch::keep_as_worker();
            let truncated = with_intermediate(512 << 10, 4 << 20, || truncated_read(512 << 10), || E_OUTOFMEMORY);
            assert_eq!(truncated.err(), Some(END_OF_FILE));
            assert!(kept_capacities().is_empty());
            let unaddressable = with_intermediate(512 << 10, usize::MAX, || truncated_read(512 << 10), || E_OUTOFMEMORY);
            assert_eq!(unaddressable.err(), Some(END_OF_FILE));
            assert!(kept_capacities().is_empty());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn an_intermediate_refused_after_a_good_read_reports_out_of_memory() {
        std::thread::spawn(|| {
            Scratch::keep_as_worker();
            drop(Scratch::take(4 << 20));
            let refused = with_intermediate(512 << 10, usize::MAX, || Ok(Scratch::take(512 << 10)), || E_OUTOFMEMORY);
            assert_eq!(refused.err(), Some(E_OUTOFMEMORY));
            assert_eq!(kept_capacities(), [4 << 20]);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn another_thread_keeps_at_most_one_small_buffer() {
        std::thread::spawn(|| {
            drop((Scratch::take(512 << 10), Scratch::take(256 << 10)));
            assert_eq!(kept_capacities(), [512 << 10]);
            drop(Scratch::take(2 << 20));
            assert!(kept_capacities().is_empty());
            drop(Scratch::take(SCRATCH_MOST));
            assert!(kept_capacities().is_empty());
            drop(Scratch::take(100));
            let small = kept_addresses();
            assert_eq!(kept_capacities(), [100]);
            let again = Scratch::take(64);
            assert_eq!(again.buf.as_ptr() as usize, small[0]);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn file_range_and_short_reads_report_eof_before_publishing_source() {
        let path = std::env::temp_dir().join(format!("larp-dstorage-range-{}", std::process::id()));
        std::fs::write(&path, b"012345").unwrap();
        let handle = std::fs::File::open(&path).unwrap();
        let mut short = [0xa5; 6];
        assert_eq!(read_exact_at(&handle, &mut short, 3), Err((3, END_OF_FILE)));
        assert_eq!(&short, b"345\xa5\xa5\xa5");
        assert_eq!(read_exact_at(&handle, &mut short, u64::MAX), Err((0, END_OF_FILE)));
        assert_eq!(read_exact_at(&handle, &mut short, 6), Err((0, END_OF_FILE)));
        let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File::new(handle, None, None));
        let mut request = Request {
            options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: u32::MAX,
            source: file.cast_const(), offset: u64::MAX - 1, source_size: u32::MAX, intermediate_size: 0,
            tag: 0, name: std::ptr::null(),
        };
        assert!(matches!(read_file_source(&request), Err(END_OF_FILE)));
        request.offset = 0;
        assert!(matches!(read_file_source(&request), Err(END_OF_FILE)));
        request.offset = 2;
        request.source_size = 4;
        assert_eq!(&*read_file_source(&request).unwrap(), b"2345");
        request.offset = u64::MAX;
        request.source_size = 0;
        assert!(read_file_source(&request).unwrap().is_empty());
        release::<File>(file.cast());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn original_handle_recovers_only_a_valid_exact_64k_rpf_trailer() {
        let bytes = vec![0x33; 64 << 10];
        let mut compressed = vec![0; zlib_rs::compress_bound(bytes.len())];
        let (encoded, state) = zlib_rs::compress_slice(&mut compressed, &bytes, Default::default());
        assert_eq!(state, zlib_rs::ReturnCode::Ok);
        let mut data = encoded.to_vec();
        let n = data.len();
        let lost = &encoded[..n - 3];
        let try_retry = |archive: &str, disk: &[u8], out: &mut [u8]| {
            retry_archive(lost, out, Some(archive), 40, Some(40 + disk.len() as u64), |dest, at| {
                let start = (at - 40) as usize;
                let from = disk.get(start..start + dest.len()).ok_or((0, END_OF_FILE))?;
                dest.copy_from_slice(from);
                Ok(())
            })
        };
        let mut out = vec![0xa5; bytes.len()];
        assert!(inflate_zlib(lost, &mut out).is_err());
        assert_eq!(try_retry("world.rpf", &data, &mut out), Ok(bytes.len()));
        assert_eq!(out, bytes);
        assert_eq!(try_retry("other.bin", &data, &mut out), Err(RetryError::Decode));
        data[n - 1] ^= 0x20;
        out.fill(0xa5);
        assert_eq!(try_retry("world.rpf", &data, &mut out), Err(RetryError::Decode));
        assert!(out.iter().all(|&value| value == 0xa5));
        assert_eq!(
            retry_archive(lost, &mut out, Some("world.rpf"), 0, Some(n as u64), |_, _| Err((3, END_OF_FILE))),
            Err(RetryError::Read { read: 3, hr: END_OF_FILE }),
        );
        assert!(out.iter().all(|&value| value == 0xa5));
        assert_eq!(
            retry_archive(lost, &mut vec![0; ARCHIVE_RETRY_BYTES + 1], Some("world.rpf"), 0, None, |_, _| panic!("retry exceeded cap")),
            Err(RetryError::Decode),
        );
    }

    #[test]
    fn original_handle_recovers_a_short_stream_in_a_small_rpf_page() {
        // 2400 bytes of mixed data compressed to a stream whose declared length
        // is five bytes shorter than the stream actually needs: the body-mod
        // physics page case that used to fail with INVALID_DATA.
        let mut bytes = vec![0u8; 2400];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((i as u32).wrapping_mul(2654435761) >> 13) as u8;
        }
        let mut compressed = vec![0; zlib_rs::compress_bound(bytes.len())];
        let (encoded, state) = zlib_rs::compress_slice(&mut compressed, &bytes, Default::default());
        assert_eq!(state, zlib_rs::ReturnCode::Ok);
        let declared = encoded.len() - 5;
        let lost = &encoded[..declared];
        let disk = encoded.to_vec();
        let mut out = vec![0xa5; bytes.len()];
        assert!(inflate_zlib(lost, &mut out).is_err());
        let got = retry_archive(lost, &mut out, Some("packs.rpf"), 40, Some(40 + disk.len() as u64), |dest, at| {
            let start = (at - 40) as usize;
            let from = disk.get(start..start + dest.len()).ok_or((0, END_OF_FILE))?;
            dest.copy_from_slice(from);
            Ok(())
        });
        assert_eq!(got, Ok(bytes.len()));
        assert_eq!(out, bytes);
        // Non-rpf files keep the old behaviour: the declared window is read
        // once and no speculative tail read follows it.
        let mut other = vec![0xa5; bytes.len()];
        let mut reads = 0;
        assert_eq!(retry_archive(lost, &mut other, Some("other.bin"), 40, Some(40 + disk.len() as u64), |dest, at| {
            reads += 1;
            let start = (at - 40) as usize;
            let from = disk.get(start..start + dest.len()).ok_or((0, END_OF_FILE))?;
            dest.copy_from_slice(from);
            Ok(())
        }), Err(RetryError::Decode));
        assert_eq!(reads, 1);
        assert!(other.iter().all(|&v| v == 0xa5));
    }

    #[test]
    fn a_source_reads_through_to_its_bytes() {
        let title: &'static [u8] = &[1, 2, 3];
        assert_eq!(&*Source::Title(title), &[1, 2, 3]);
        let mut read = Scratch::take(4);
        read.copy_from_slice(&[9, 8, 7, 6]);
        read.truncate(2);
        assert_eq!(&*Source::Read(read), &[9, 8]);
    }
}

fn check_file_range(offset: u64, size: usize, length: u64) -> Result<(), HRESULT> {
    if size == 0 || offset.checked_add(size as u64).is_some_and(|end| end <= length) {
        Ok(())
    } else {
        Err(END_OF_FILE)
    }
}

fn read_file_source(request: &Request) -> Result<Scratch, HRESULT> {
    let size = request.source_size as usize;
    let file = request.file_source().ok_or(E_INVALIDARG)?;
    // SAFETY: a file object held by this request.
    let state = &unsafe { &*file }.state;
    if size != 0 {
        let length = state.length().map_err(|error| {
            fail_with_read(request, from_win32(&error), "querying file length", Some(0))
        })?;
        check_file_range(request.offset, size, length)
            .map_err(|hr| fail_with_read(request, hr, "source range past EOF", Some(0)))?;
    }
    let mut data = Scratch::try_take(size)
        .map_err(|_| fail_with_read(request, E_OUTOFMEMORY, "allocating source scratch", Some(0)))?;
    read_into(request, &mut data)?;
    Ok(data)
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read");
    stats::timed(Phase::Read, || read_from(request, out))
}

fn read_from(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if out.is_empty() {
        return Ok(());
    }
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    let file = request.file_source().ok_or(E_INVALIDARG)?;
    // SAFETY: a file object held by this request.
    let state = &unsafe { &*file }.state;
    state.read(out, request.offset, true)
        .map_err(|(done, hr)| fail_with_read(request, hr, "reading file source", Some(done)))
}

fn read_exact_at(file: &std::fs::File, out: &mut [u8], offset: u64) -> Result<(), (usize, HRESULT)> {
    read_exact_with(out, offset, |buf, at| file.seek_read(buf, at), release_decoded_under_pressure)
}

const ERROR_NO_SYSTEM_RESOURCES: i32 = 1450;

#[cold]
fn release_decoded_under_pressure() {
    let freed = SCRATCH.with(|scratch| {
        let mut cached = scratch.borrow_mut();
        let bytes = cached.iter().map(Vec::capacity).sum::<usize>();
        cached.clear();
        bytes
    });
    tracing::warn!(freed, "dstorage: archive read hit ERROR_NO_SYSTEM_RESOURCES; released local scratch buffers");
}

fn read_exact_with(
    out: &mut [u8],
    offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>,
    release: impl FnOnce(),
) -> Result<(), (usize, HRESULT)> {
    if offset.checked_add(out.len() as u64).is_none() {
        return Err((0, END_OF_FILE));
    }
    let mut done = 0;
    let mut reclaim = Some(release);
    while done < out.len() {
        match read(&mut out[done..], offset + done as u64) {
            Ok(0) => return Err((done, END_OF_FILE)),
            Ok(n) => done += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) if error.raw_os_error() == Some(ERROR_NO_SYSTEM_RESOURCES) => {
                let Some(release) = reclaim.take() else {
                    return Err((done, from_win32(&error)));
                };
                release();
            }
            Err(error) => return Err((done, from_win32(&error))),
        }
    }
    Ok(())
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so the address is written in place.
/// `into` is where the destination lies, asked at the request's enqueue
/// ([`Command::Read`]). One inside a mip handle's transient buffer
/// (`larp_gpu::mips::read_into`) is the layer's own memory: written
/// there, with nothing announced. One that is a handle, or that runs past
/// such a buffer, is no memory to write: the request fails.
fn into_destination(
    request: &Request,
    into: Option<&Destination>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: into the destination");
    match into {
        Some(Destination::Title) => {}
        Some(Destination::Buffer(_)) => {
            // SAFETY: the buffer holds the request's `destination_size`
            // bytes, at least `len`, and the request's hold keeps them until
            // it has run.
            let whole = request.destination_size as usize;
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), whole) };
            let written = fill(&mut out[..len])?;
            // Every byte of the destination is written: those the request
            // does not bring are zeros. Pooled mip buffers (`larp_gpu::mips`)
            // hold an earlier read's bytes, and detiling reads every byte.
            zero_rest(out, written);
            return Ok(());
        }
        // (None: a page destination, which `execute` fails before.)
        Some(Destination::Refused) | None => return Err(E_INVALIDARG),
    }
    // Opens the guarded blocks. `fill` writes from user mode (a file read is
    // read beside first, see `execute`), so a block guarded again meanwhile
    // faults into the guard instead of failing the write.
    larp_gpu::kernel_write_begins(request.destination as usize, len);
    // SAFETY: the title's destination holds `destination_size` bytes, at
    // least `len`, and nothing else writes it until completion.
    let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
    let done = fill(out);
    // The GPU side is told the bytes changed once they are in: `fill` reads
    // the file and decodes, and told before it a submission or a texture
    // drain that began meanwhile took the destination half written, with
    // nothing to tell it again. (After a failure too: part may be written.)
    larp_gpu::storage_wrote(request.destination as usize, len);
    done.map(drop)
}

/// Zeroes `out` from `written` on (nothing when the bytes written fill it).
fn zero_rest(out: &mut [u8], written: usize) {
    if let Some(rest) = out.get_mut(written..) {
        rest.fill(0);
    }
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
/// Spare slots follow, as on the factory: a method a newer interface adds
/// logs its offset instead of jumping into whatever lies past the table.
pub(crate) static QUEUE_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    /// A mip buffer's destination is written whole: what the request does
    /// not bring is zeros, whatever the buffer held before.
    #[test]
    fn the_rest_of_a_buffer_destination_is_zeroed() {
        let mut out = [0xA5u8; 16];
        zero_rest(&mut out, 10);
        assert_eq!(out[..10], [0xA5; 10]);
        assert_eq!(out[10..], [0; 6]);
        let mut full = [0xA5u8; 4];
        zero_rest(&mut full, 4);
        assert_eq!(full, [0xA5; 4]);
        zero_rest(&mut full, 9);
        assert_eq!(full, [0xA5; 4]);
    }

    /// The queue's table has spare slots past the 2020 ones, each its own
    /// logging stub, so a newer method never jumps past the table.
    #[test]
    fn the_queue_table_has_room_after_its_last_method() {
        let table = &QUEUE_VTABLE.0;
        assert!(table.len() >= 16, "{} slots", table.len());
        let spares = &table[12..];
        assert!(spares.iter().all(|f| !f.is_null()));
        for (i, f) in spares.iter().enumerate() {
            assert!(!spares[..i].contains(f), "spare slot {} repeats", 12 + i);
        }
    }

    #[test]
    fn the_staging_gate_charges_plain_files_and_the_overlapping_decode_buffers() {
        let base = Request {
            options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 64 << 20,
            source: std::ptr::null(), offset: 0, source_size: 8 << 20, intermediate_size: 24 << 20,
            tag: 0, name: std::ptr::null(),
        };
        let size = |options| staging_bytes(&Request { options, ..base });
        assert_eq!(size(0) * 4, STAGING);
        assert_eq!(size(MEMORY_SOURCE), 0);
        assert_eq!(size(ZLIB), 8 << 20);
        assert_eq!(size(ZLIB | 2), STAGING);
        assert_eq!(size(MEMORY_SOURCE | ZLIB | 2), 24 << 20);
    }

    #[test]
    fn bulk_priority_hint_has_an_aligned_four_byte_payload() {
        let hint = AlignedHint(FILE_IO_PRIORITY_HINT_INFO { PriorityHint: IoPriorityHintLow });
        assert_eq!(align_of::<AlignedHint>(), 8);
        assert_eq!(size_of::<AlignedHint>(), 8);
        assert_eq!((&raw const hint.0).addr() % 8, 0);
        assert_eq!(size_of::<FILE_IO_PRIORITY_HINT_INFO>(), 4);
    }

    #[test]
    fn bulk_priority_defaults_on_only_on_native_windows() {
        assert!(low_io_priority(None, false));
        assert!(low_io_priority(Some("1"), false));
        for off in ["0", "off", " OFF "] {
            assert!(!low_io_priority(Some(off), false));
        }
        assert!(!low_io_priority(None, true));
        assert!(!low_io_priority(Some("1"), true));
    }

    #[test]
    #[ignore = "run only under Wine"]
    fn wine_disables_bulk_priority() {
        assert!(on_wine());
        assert!(!low_io_priority_enabled());
    }

    #[test]
    fn native_windows_accepts_the_bulk_priority_hint() {
        if !low_io_priority_enabled() {
            return; // Wine or explicit opt-out
        }
        let path = std::env::temp_dir().join(format!("larp-dstorage-native-{}", std::process::id()));
        std::fs::write(&path, b"abcdef").unwrap();
        let state = File::new(std::fs::File::open(&path).unwrap(), Some(false), None);
        let reader = state.buffered()
            .reader_with_hint(|file| {
                // Production tolerates rejection. Exercise the real ABI here.
                set_low_io_priority(file).unwrap();
                Ok(())
            })
            .unwrap();
        let mut bytes = [0; 3];
        assert_eq!(read_exact_at(&reader, &mut bytes, 2), Ok(()));
        assert_eq!(&bytes, b"cde");
        drop(reader);
        drop(state);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejected_priority_still_pools_a_readable_handle() {
        let path = std::env::temp_dir().join(format!("larp-dstorage-priority-{}", std::process::id()));
        std::fs::write(&path, b"abcdef").unwrap();
        let state = File::new(std::fs::File::open(&path).unwrap(), Some(false), None);
        let mut hinted = None;
        let reader = state.buffered()
            .reader_with_hint(|file| {
                hinted = Some(file.as_raw_handle());
                Err(std::io::Error::from_raw_os_error(87)) // ERROR_INVALID_PARAMETER
            })
            .unwrap();
        assert_eq!(hinted, Some(reader.as_raw_handle()));
        assert_ne!(reader.as_raw_handle(), state.buffered().file.as_raw_handle());
        state.buffered().readers.lock().unwrap().push(reader);
        let reused = state.buffered()
            .reader_with_hint(|_| panic!("hinted a pooled reader twice"))
            .unwrap();
        assert_eq!(hinted, Some(reused.as_raw_handle()));
        let mut bytes = [0; 3];
        assert_eq!(read_exact_at(&reused, &mut bytes, 2), Ok(()));
        assert_eq!(&bytes, b"cde");
        assert_eq!(read_exact_at(&state.buffered().file, &mut bytes, 1), Ok(()));
        assert_eq!(&bytes, b"bcd");
        drop(reused);
        drop(state);
        std::fs::remove_file(path).unwrap();
    }

    /// Workers reading one file at once each read through a handle of
    /// their own, which is kept for the next read.
    #[test]
    fn concurrent_reads_of_a_file_take_handles_of_their_own() {
        let path = std::env::temp_dir().join(format!("larp-dstorage-readers-{}", std::process::id()));
        let bytes: Vec<u8> = (0..64u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let state = File::new(std::fs::File::open(&path).unwrap(), Some(false), None);
        let (mut a, mut b) = (state.buffered().reader().unwrap(), state.buffered().reader().unwrap());
        let handles = [state.buffered().file.as_raw_handle(), a.as_raw_handle(), b.as_raw_handle()];
        assert!(handles[0] != handles[1] && handles[0] != handles[2] && handles[1] != handles[2]);
        // Each its own file object (a duplicated handle would share one, and
        // its reads would still wait for each other): positions are apart.
        use std::io::Seek;
        a.seek(std::io::SeekFrom::Start(9)).unwrap();
        assert_eq!(b.stream_position().unwrap(), 0);
        state.buffered().readers.lock().unwrap().extend([a, b]);

        let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
        let request = Request {
            options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 16,
            source: file.cast_const(), offset: 40, source_size: 16, intermediate_size: 0, tag: 0,
            name: std::ptr::null(),
        };
        let mut out = [0u8; 16];
        assert_eq!(read_from(&request, &mut out), Ok(()));
        assert_eq!(out[..], bytes[40..56]);
        let mut past = [0u8; 32];
        assert_eq!(read_from(&request, &mut past), Err(END_OF_FILE));
        // SAFETY: created above and not shared.
        assert_eq!(unsafe { &*file.cast::<Instance<File>>() }.state.buffered().readers.lock().unwrap().len(), 2);
        release::<File>(file.cast());
        std::fs::remove_file(&path).unwrap();
    }

    /// Only a drive known not to seek reads side by side: one that seeks,
    /// or one the host can't tell, keeps reading through its one handle.
    #[test]
    fn only_a_drive_known_not_to_seek_reads_side_by_side() {
        let path = std::env::temp_dir().join(format!("larp-dstorage-seeks-{}", std::process::id()));
        let bytes: Vec<u8> = (0..64u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        for (seeks, side_by_side) in [(Some(false), true), (Some(true), false), (None, false)] {
            let state = File::new(std::fs::File::open(&path).unwrap(), seeks, None);
            assert_eq!(state.buffered().reader().is_some(), side_by_side, "{seeks:?}");
            let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
            let request = Request {
                options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 16,
                source: file.cast_const(), offset: 8, source_size: 16, intermediate_size: 0, tag: 0,
                name: std::ptr::null(),
            };
            let mut out = [0u8; 16];
            assert_eq!(read_from(&request, &mut out), Ok(()));
            assert_eq!(out[..], bytes[8..24]);
            // A reopened handle is kept for the next read; none is opened otherwise.
            // SAFETY: created above and not shared.
            let kept = unsafe { &*file.cast::<Instance<File>>() }.state.buffered().readers.lock().unwrap().len();
            assert_eq!(kept, usize::from(side_by_side), "{seeks:?}");
            release::<File>(file.cast());
        }

        // The real query, through `open_file`: the file starts the way
        // `File::new` says for whatever this drive answers.
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut raw = std::ptr::null_mut();
        assert_eq!(open_file(std::ptr::null(), wide.as_ptr(), std::ptr::null(), &mut raw), 0);
        // SAFETY: just created and not shared.
        let state = &unsafe { &*raw.cast::<Instance<File>>() }.state;
        assert_eq!(state.buffered().no_readers.load(Ordering::Relaxed), seek_penalty(&state.buffered().file) != Some(false));
        release::<File>(raw.cast());
        std::fs::remove_file(&path).unwrap();
    }

    /// A file the host refuses to reopen (here: held without sharing)
    /// stops trying and reads through its own handle, to the end and past.
    #[test]
    fn a_file_that_cannot_be_reopened_reads_through_its_own_handle() {
        use std::os::windows::fs::OpenOptionsExt;
        let path = std::env::temp_dir().join(format!("larp-dstorage-unshared-{}", std::process::id()));
        let bytes: Vec<u8> = (0..64u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let handle = std::fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
        let state = File::new(handle, Some(false), None);
        assert!(state.buffered().reader().is_none());
        assert!(state.buffered().no_readers.load(Ordering::Relaxed));

        let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
        let request = |offset| Request {
            options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 16,
            source: file.cast_const(), offset, source_size: 16, intermediate_size: 0, tag: 0,
            name: std::ptr::null(),
        };
        for _ in 0..2 {
            let mut out = [0u8; 16];
            assert_eq!(read_from(&request(48), &mut out), Ok(()));
            assert_eq!(out[..], bytes[48..64]);
            assert_eq!(read_from(&request(56), &mut out), Err(END_OF_FILE));
        }
        // SAFETY: created above and not shared.
        assert!(unsafe { &*file.cast::<Instance<File>>() }.state.buffered().readers.lock().unwrap().is_empty());
        release::<File>(file.cast());
        std::fs::remove_file(&path).unwrap();
    }

    fn queue_for_test() -> *mut Instance<Queue> {
        let desc = QueueDesc { source_type: 0, capacity: 8, priority: 0, name: std::ptr::null(), unknown: 1 };
        let mut raw = std::ptr::null_mut();
        assert_eq!(create_queue(std::ptr::null(), &desc, std::ptr::null(), &mut raw), S_OK);
        raw.cast()
    }

    #[test]
    fn empty_submit_wakes_only_with_the_optimization_disabled() {
        for (value, on) in [(None, true), (Some("1"), true), (Some("0"), false), (Some(" OFF "), false)] {
            assert_eq!(enabled(value), on);
            assert_eq!(wake_on_submit(0, on), !on);
            assert!(wake_on_submit(1, on));
        }
    }

    #[test]
    fn empty_probe_bypasses_lanes_only_after_the_last_destination_leaves() {
        let lanes = test_lanes(STAGING);
        let scheduler = Scheduler {
            active_destinations: lanes.destinations.active.clone(),
            lanes: Mutex::new(lanes),
            work: Condvar::new(),
            finished: Condvar::new(),
        };
        let dest = Some((0x1000, 32));
        let probe = || scheduler.destination_in_flight(0x101f, 1, true);
        {
            let mut lanes = scheduler.lock();
            lanes.destinations.add(None);
            assert!(!probe()); // would deadlock if the empty path locked lanes
            lanes.destinations.add(dest);
            lanes.destinations.add(dest);
        }
        std::thread::scope(|s| {
            s.spawn(|| {
                assert!(probe());
                assert!(!scheduler.destination_in_flight(0x1020, 1, true));
                scheduler.lock().destinations.remove(dest);
            });
        });
        assert!(probe());
        assert!(scheduler.destination_in_flight(0x101f, 1, false));
        let mut lanes = scheduler.lock();
        lanes.destinations.remove(dest);
        assert!(!probe());
    }

    #[test]
    fn cancelling_a_queue_leaves_an_overlapping_running_read_protected() {
        let (a, b) = (queue_for_test(), queue_for_test());
        let mut bytes = [0u8; 96];
        let source = [1u8; 32];
        let at = bytes.as_ptr() as usize;
        let r = RawRequest {
            options: MEMORY_SOURCE, destination: bytes.as_mut_ptr().cast(), _page_offset: 0, destination_size: 32,
            source: source.as_ptr().cast(), offset: 0, source_size: 32, intermediate_size: 0, tag: 0, name: std::ptr::null(),
        };
        enqueue_request(a, &r);
        enqueue_request(b, &r);
        enqueue_request(b, &RawRequest { destination: bytes[64..].as_mut_ptr().cast(), ..r });
        assert!(destination_in_flight(at + 64, 32));

        let scheduler = scheduler().unwrap();
        let job = {
            let mut lanes = scheduler.lock();
            // SAFETY: the test holds its newly created queue until `release`.
            let id = unsafe { (*a).state.id };
            lanes.submit(id);
            assert!(lanes.destinations.meets(at, 32));
            let job = lanes.start().expect("the submitted read");
            assert_eq!(job.lane, id);
            job
        };
        close(b);
        assert!(!destination_in_flight(at + 64, 32));
        assert!(destination_in_flight(at + 31, 1));
        scheduler.lock().finish(&job, Err(E_INVALIDARG));
        assert!(!destination_in_flight(at, 32));
        release(a);
        release(b);
    }

    #[test]
    #[inline(never)]
    fn dstorage_default_workers_require_both_cpu_and_ram_headroom() {
        assert_eq!(dstorage_workers_for(Some(24 * 1024), 16, None, None), 6);
        assert_eq!(dstorage_workers_for(Some(64 * 1024), 32, None, None), 6);
        assert_eq!(dstorage_workers_for(Some(24 * 1024), 15, None, None), 4);
        assert_eq!(dstorage_workers_for(Some(24 * 1024 - 1), 16, None, None), 4);
        assert_eq!(dstorage_workers_for(None, 32, None, None), 4);
        assert_eq!(dstorage_workers_for(Some(16 * 1024), 2, None, None), 2);
        assert_eq!(dstorage_workers_for(Some(16 * 1024), 0, None, None), 1);
    }

    #[test]
    #[inline(never)]
    fn dstorage_retained_scratch_is_bounded_at_both_default_worker_counts() {
        const MIB: usize = 1 << 20;
        let per_worker = SCRATCH_MOST + SCRATCH_SPARE_MOST * (SCRATCH_KEPT - 1);
        for (ram, processors, expected_workers, expected_mib) in [
            (24 * 1024 - 1, 16, 4, 36),
            (24 * 1024, 15, 4, 36),
            (24 * 1024, 16, 6, 54),
            (32 * 1024, 32, 6, 54),
        ] {
            let workers = dstorage_workers_for(Some(ram), processors, None, None);
            assert_eq!(workers, expected_workers);
            assert_eq!(workers * per_worker, expected_mib * MIB);
            assert!(workers * per_worker <= workers * 16 * MIB);
        }
    }

    #[test]
    #[inline(never)]
    fn dstorage_worker_override_keeps_precedence_and_clamping() {
        assert_eq!(dstorage_workers_for(Some(16 * 1024), 4, Some(" 12 "), Some("8")), 12);
        assert_eq!(dstorage_workers_for(Some(16 * 1024), 4, None, Some("8")), 8);
        assert_eq!(dstorage_workers_for(Some(24 * 1024), 16, Some("bad"), Some("8")), 6);
        assert_eq!(dstorage_workers_for(None, 1, Some("0"), None), 1);
        assert_eq!(dstorage_workers_for(None, 1, Some("256"), None), 64);
    }

    #[test]
    #[inline(never)]
    fn dstorage_mip_normal_priority_defaults_on_and_can_be_disabled() {
        assert!(enabled(None));
        assert!(enabled(Some("1")));
        assert!(!enabled(Some("0")));
        assert!(!enabled(Some(" OFF ")));
    }

    fn test_lanes(staging: u64) -> Lanes {
        Lanes {
            workers: 4,
            running_buffers: 0,
            lanes: FastMap::default(),
            destinations: Default::default(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            blocked: None,
            clock: [0; PRIORITY_CLASSES],
            now: 0,
            lane_now: [0; PRIORITY_CLASSES],
        }
    }

    fn test_req(source_size: u32, options: u64) -> Request {
        Request {
            options,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: source_size,
            source: std::ptr::null(),
            offset: 0,
            source_size,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn push_read(lanes: &mut Lanes, id: u64, source_size: u32) {
        lanes
            .lanes
            .get_mut(&id)
            .unwrap()
            .unsubmitted
            .push(Command::Read(QueuedRequest::new(test_req(source_size, 0)), None));
        lanes.submit(id);
    }

    #[test]
    fn title_reads_keep_normal_priority_and_do_not_share_mip_handles() {
        let (handle, ptr) = mip_handle_with_buffer(64);
        let buffer = larp_gpu::mips::destination(ptr as usize, 64);
        for boost in [false, true] {
            assert!(normal_priority(Some(&Destination::Title), 0, boost));
            assert_eq!(normal_priority(Some(&buffer), 0, boost), boost);
        }
        larp_gpu::mips::landed(buffer, false);
        larp_gpu::mips::release(handle);

        let file = File::new(std::fs::File::open(std::env::current_exe().unwrap()).unwrap(), Some(false), None);
        let file = file.buffered();
        BULK_READ.set(true);
        let bulk = file.reader().unwrap();
        let raw = bulk.as_raw_handle();
        file.pool().lock().unwrap().push(bulk);
        BULK_READ.set(false);
        assert_ne!(file.reader().unwrap().as_raw_handle(), raw);
    }

    #[test]
    fn title_memory_gets_the_last_worker_even_in_a_mixed_lane() {
        for workers in [1, 4, 6] {
            let mut lanes = test_lanes(1024);
            lanes.workers = workers;
            lanes.running_buffers = workers - 1;
            lanes.lanes.insert(1, Lane::new(0, 8));
            let (handle, ptr) = mip_handle_with_buffer(64);
            let buffer = larp_gpu::mips::destination(ptr as usize, 64);
            let lane = lanes.lanes.get_mut(&1).unwrap();
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(test_req(64, 0)), Some(buffer)));
            lane.unsubmitted.push(Command::Read(
                QueuedRequest::new(test_req(16, 0)), Some(Destination::Title),
            ));
            lanes.submit(1);
            let job = lanes.start().unwrap();
            assert!(matches!(job.into, Some(Destination::Title)));
            lanes.finish(&job, Ok(()));
            let mut mip = lanes.start().unwrap();
            assert_eq!(mip.seq, 0);
            assert_eq!(lanes.running_buffers, workers);
            larp_gpu::mips::landed(mip.into.take().unwrap(), false);
            lanes.finish(&mip, Ok(()));
            assert_eq!(lanes.running_buffers, workers - 1);
            larp_gpu::mips::release(handle);
        }
    }

    #[test]
    fn queue_priority_preserves_all_four_console_classes() {
        let classes = [-1, 0, 1, 2].map(|priority| Lane::new(priority, 8).class);
        assert_eq!(classes, [0, 1, 2, 3]);
        assert_eq!(Lane::new(i8::MIN, 8).class, 0);
        assert_eq!(Lane::new(i8::MAX, 8).class, 3);
    }

    #[test]
    fn realtime_lane_has_its_own_virtual_clock_after_high_starts() {
        let mut lanes = test_lanes(32 << 20);
        lanes.lanes.insert(1, Lane::new(1, 8));
        lanes.lanes.insert(2, Lane::new(1, 8));
        lanes.lanes.insert(3, Lane::new(2, 8));
        push_read(&mut lanes, 1, 1 << 20);
        push_read(&mut lanes, 2, 1 << 20);
        push_read(&mut lanes, 3, 1 << 20);

        let high = lanes.start().expect("high-priority request starts");
        assert_eq!(high.lane, 1);
        lanes.finish(&high, Ok(()));

        let realtime = lanes.start().expect("real-time request starts next");
        assert_eq!(realtime.lane, 3);
        lanes.finish(&realtime, Ok(()));
    }

    #[test]
    fn start_bypasses_head_of_line_blocking_across_lanes_and_allows_first_large_request() {
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 8));
        lanes.lanes.insert(2, Lane::new(0, 8));

        // First large request (> staging) is still allowed when staged == 0.
        push_read(&mut lanes, 1, 20 << 20);
        let mut large = lanes.start().expect("first large request allowed");
        assert_eq!(large.lane, 1);
        assert_eq!(lanes.staged, 20 << 20);
        lanes.release_staging(&mut large);
        assert_eq!(lanes.staged, 0);
        assert_eq!(large.staging, 0);
        lanes.finish(&large, Ok(()));
        assert_eq!(lanes.staged, 0);

        // Hold 10 MiB in flight; high-priority lane 1 wants 12 MiB (doesn't fit),
        // normal-priority lane 2 wants 4 MiB (fits) -> lane 2 starts instead of HoL blocking.
        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB request fits");
        assert_eq!(lanes.staged, 10 << 20);

        push_read(&mut lanes, 1, 12 << 20);
        push_read(&mut lanes, 2, 4 << 20);

        let small = lanes.start().expect("smaller lane 2 request bypasses HoL");
        assert_eq!(small.lane, 2);
        assert_eq!(lanes.staged, 14 << 20);
        assert!(!lanes.starved);

        // Now only lane 1's 12 MiB remains and doesn't fit -> starved.
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&hold, Ok(()));
        lanes.finish(&small, Ok(()));
        assert_eq!(lanes.staged, 0);
        let now_fits = lanes.start().expect("lane 1 fits once staging freed");
        assert_eq!(now_fits.lane, 1);
        lanes.finish(&now_fits, Ok(()));
    }

    #[test]
    fn start_prevents_hol_starvation_under_sustained_small_requests() {
        // 1. Sustained stream of small requests while a holding job keeps staging > 0.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32));
        lanes.lanes.insert(2, Lane::new(0, 64));

        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB hold starts");
        assert_eq!(lanes.staged, 10 << 20);

        push_read(&mut lanes, 1, 12 << 20);
        for _ in 0..8 {
            push_read(&mut lanes, 2, 2 << 20);
        }

        let mut bypasses = 0usize;
        for _ in 0..(MAX_HOL_BYPASS + 4) {
            if let Some(job) = lanes.start() {
                assert_eq!(job.lane, 2, "only small fitting requests may bypass hold");
                bypasses += 1;
                lanes.finish(&job, Ok(()));
                push_read(&mut lanes, 2, 2 << 20);
            } else {
                assert!(lanes.starved);
                break;
            }
        }
        assert_eq!(bypasses, MAX_HOL_BYPASS);

        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 0);
        let large = lanes
            .start()
            .expect("blocked large winner starts immediately after drain");
        assert_eq!(large.lane, 1);
        assert_eq!(large.staging, 12 << 20);
        lanes.finish(&large, Ok(()));

        // 2. Partial drain where hold finishes while a 6 MiB bypass stays in flight:
        //    subsequent 6 MiB requests cannot keep staged >= 6 MiB forever.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32));
        lanes.lanes.insert(2, Lane::new(0, 64));

        push_read(&mut lanes, 2, 8 << 20);
        let hold = lanes.start().expect("8 MiB hold starts");
        push_read(&mut lanes, 1, 12 << 20);
        push_read(&mut lanes, 2, 6 << 20);
        push_read(&mut lanes, 2, 6 << 20);

        let mut in_flight = lanes.start().expect("first 6 MiB bypasses hold");
        assert_eq!(in_flight.lane, 2);
        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 6 << 20);

        let mut total_bypasses = 1usize;
        for _ in 0..MAX_HOL_BYPASS {
            push_read(&mut lanes, 2, 6 << 20);
            if let Some(next) = lanes.start() {
                assert_eq!(next.lane, 2);
                total_bypasses += 1;
                lanes.finish(&in_flight, Ok(()));
                in_flight = next;
            } else {
                assert!(lanes.starved);
                break;
            }
        }
        assert_eq!(total_bypasses, MAX_HOL_BYPASS);
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&in_flight, Ok(()));
        assert_eq!(lanes.staged, 0);
        let large = lanes
            .start()
            .expect("12 MiB winner starts once remaining bypass drains");
        assert_eq!(large.lane, 1);
        lanes.finish(&large, Ok(()));

        // 3. Oversized winner (> staging) still starts at staged == 0 even with small stream.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32));
        lanes.lanes.insert(2, Lane::new(0, 64));

        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB hold starts");
        push_read(&mut lanes, 1, 20 << 20);
        for _ in 0..8 {
            push_read(&mut lanes, 2, 2 << 20);
        }

        for _ in 0..MAX_HOL_BYPASS {
            let job = lanes.start().expect("bypass within budget");
            assert_eq!(job.lane, 2);
            lanes.finish(&job, Ok(()));
            push_read(&mut lanes, 2, 2 << 20);
        }
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 0);
        let oversized = lanes
            .start()
            .expect("oversized request starts when staged == 0");
        assert_eq!(oversized.lane, 1);
        assert_eq!(lanes.staged, 20 << 20);
        lanes.finish(&oversized, Ok(()));

        let resumed = lanes
            .start()
            .expect("small stream resumes once oversized finishes");
        assert_eq!(resumed.lane, 2);
        lanes.finish(&resumed, Ok(()));
    }

    fn mip_handle_with_buffer(len: u64) -> (u64, *mut u8) {
        let handle = larp_gpu::mips::hand_out(&larp_gpu::mips::Range {
            kind: larp_gpu::mips::Kind::Whole,
            texinfo: 0x1000,
            class: 0,
            desc: [0; 14],
            first: 0,
            size: len,
            cpu_read: true,
            shifted: false,
            content: None,
        });
        let ptr = larp_gpu::mips::read_into(handle, 0, len);
        larp_gpu::mips::issued(handle);
        assert!(larp_gpu::mips::reads_pending(handle));
        assert!(matches!(
            larp_gpu::mips::destination(ptr as usize, len as usize),
            Destination::Buffer(_)
        ));
        (handle, ptr)
    }

    #[test]
    fn a_short_read_into_a_used_mip_buffer_leaves_none_of_its_old_bytes() {
        const LEN: usize = 5000;
        let (handle, ptr) = mip_handle_with_buffer(LEN as u64);
        unsafe { std::ptr::write_bytes(ptr, 0xEE, LEN) };
        let into = larp_gpu::mips::destination(ptr as usize, LEN);
        let request = test_req(LEN as u32, 0);
        let request = Request { destination: ptr.cast(), destination_size: LEN as u32, ..request };
        assert_eq!(into_destination(&request, Some(&into), 3000, |out| {
            assert_eq!(out.len(), 3000);
            out[..1234].fill(0x11);
            Ok(1234)
        }), Ok(()));
        let mut expected = vec![0u8; LEN];
        expected[..1234].fill(0x11);
        assert_eq!(unsafe { std::slice::from_raw_parts(ptr, LEN) }, expected);
        larp_gpu::mips::landed(into, false);
        larp_gpu::mips::release(handle);
    }

    #[test]
    fn close_lane_releases_unsubmitted_mip_destinations() {
        let q = queue_for_test();
        let (handle, ptr) = mip_handle_with_buffer(64);
        let req = RawRequest {
            options: MEMORY_SOURCE,
            destination: ptr.cast(),
            _page_offset: 0,
            destination_size: 64,
            source: std::ptr::null(),
            offset: 0,
            source_size: 64,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        enqueue_request(q, &req);
        close(q);

        assert!(
            !larp_gpu::mips::reads_pending(handle),
            "closing a queue with an unsubmitted mip read must land it failed"
        );
        assert!(
            matches!(larp_gpu::mips::destination(ptr as usize, 64), Destination::Title),
            "transient mip buffer must be removed after unsubmitted read is dropped"
        );
        larp_gpu::mips::release(handle);
        release(q);
    }

    #[test]
    fn close_lane_releases_submitted_unstarted_mip_destinations() {
        let q = queue_for_test();
        let (handle, ptr) = mip_handle_with_buffer(64);
        let scheduler = scheduler().unwrap();

        // Reserve 1 byte of staging while submitting a read whose staging size
        // equals `lanes.staging`, so workers cannot start it before `close(q)`
        // drains `lane.reads` (without blocking other tests' 0-staging reads).
        let source_size = {
            let mut lanes = scheduler.lock();
            lanes.staged += 1;
            u32::try_from(lanes.staging.max(1)).unwrap_or(u32::MAX)
        };

        let req = RawRequest {
            options: 0,
            destination: ptr.cast(),
            _page_offset: 0,
            destination_size: 64,
            source: std::ptr::null(),
            offset: 0,
            source_size,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        enqueue_request(q, &req);
        {
            let mut lanes = scheduler.lock();
            // SAFETY: test holds `q` until `release(q)`.
            let q_id = unsafe { (*q).state.id };
            lanes.submit(q_id);
            assert_eq!(lanes.lanes[&q_id].reads.len(), 1);
        }

        close(q);
        {
            let mut lanes = scheduler.lock();
            lanes.staged -= 1;
            scheduler.work.notify_all();
        }

        assert!(
            !larp_gpu::mips::reads_pending(handle),
            "closing a queue with a submitted unstarted mip read must land it failed"
        );
        assert!(
            matches!(larp_gpu::mips::destination(ptr as usize, 64), Destination::Title),
            "transient mip buffer must be removed after queued read is dropped"
        );
        larp_gpu::mips::release(handle);
        release(q);
    }

    #[test]
    fn enqueue_on_closed_queue_releases_mip_destination() {
        let q = queue_for_test();
        close(q);

        let (handle, ptr) = mip_handle_with_buffer(64);
        let req = RawRequest {
            options: MEMORY_SOURCE,
            destination: ptr.cast(),
            _page_offset: 0,
            destination_size: 64,
            source: std::ptr::null(),
            offset: 0,
            source_size: 64,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        enqueue_request(q, &req);

        assert!(
            !larp_gpu::mips::reads_pending(handle),
            "enqueueing onto an already-closed queue must land the mip destination failed"
        );
        assert!(
            matches!(larp_gpu::mips::destination(ptr as usize, 64), Destination::Title),
            "transient mip buffer must be removed when enqueue drops a read on a closed queue"
        );
        larp_gpu::mips::release(handle);
        release(q);
    }

    #[test]
    fn status_epoch_wait_covers_the_streampager_drain_poller() {
        let mut poll = Poll::default();
        for _ in 0..32 { assert_eq!(poll.sample(DRAIN_POLLER + 1, false, 3), None); }
        for _ in 0..15 { assert_eq!(poll.sample(DRAIN_POLLER, false, 3), None); }
        assert_eq!(poll.sample(DRAIN_POLLER, false, 4), Some(3));
        for _ in 0..15 { assert_eq!(poll.sample(DRAIN_POLLER, false, 5), None); }
        assert_eq!(poll.sample(DRAIN_POLLER, true, 6), None);
        for _ in 0..15 { assert_eq!(poll.sample(DRAIN_POLLER, false, 7), None); }
        assert_eq!(poll.sample(DRAIN_POLLER, false, 8), Some(7));
    }

    #[test]
    fn the_render_thread_never_sleeps_on_a_pending_status() {
        for poller in [POLLER, DRAIN_POLLER] {
            let sleeps = |render_thread| {
                let mut poll = Poll::default();
                (0..64).filter(|_| sleep_due(&mut poll, render_thread, poller, false, 3).is_some()).count()
            };
            assert_eq!((sleeps(false), sleeps(true)), (4, 0));
        }
    }

    #[test]
    fn status_epoch_wait_is_limited_to_a_pending_scan_at_the_poller() {
        let mut poll = Poll::default();
        for _ in 0..32 { assert_eq!(poll.sample(POLLER + 1, false, 7), None); }
        for _ in 0..15 { assert_eq!(poll.sample(POLLER, false, 7), None); }
        assert_eq!(poll.sample(POLLER, true, 8), None);
        for _ in 0..15 { assert_eq!(poll.sample(POLLER, false, 9), None); }
        assert_eq!(poll.sample(POLLER, false, 10), Some(9));
    }

    #[test]
    fn status_wait_defaults_on_and_gates_completion_wake() {
        const EXPECTED: &str = "LARP_TEST_DSTORAGE_STATUS_WAIT_EXPECTED";
        if let Ok(expected) = std::env::var(EXPECTED) {
            let enabled = expected == "on";
            assert_eq!(status_wait_enabled(), enabled);
            assert!(std::ptr::eq(status_methods(), if enabled { &POLL_VTABLE } else { &STATUS_VTABLE }));
            let before = STATUS_EPOCH.load(Ordering::Acquire);
            let entry = AtomicI32::new(E_PENDING);
            if enabled {
                check_drain_poller_wake(&entry, before);
            } else {
                publish_status(&entry, E_INVALIDARG);
                assert_eq!(STATUS_EPOCH.load(Ordering::Acquire), before);
            }
            assert_eq!(entry.load(Ordering::Acquire), E_INVALIDARG);
            return;
        }
        for setting in [None, Some("0"), Some("oFf"), Some(" false "), Some("no")] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "modules::dstorage::queue_tests::status_wait_defaults_on_and_gates_completion_wake"]);
            child.env_remove("LARP_DSTORAGE_ISCOMPLETE_DIAG");
            if let Some(setting) = setting {
                child.env("LARP_DSTORAGE_STATUS_WAIT", setting).env(EXPECTED, "off");
            } else {
                child.env_remove("LARP_DSTORAGE_STATUS_WAIT").env(EXPECTED, "on");
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "status wait {setting:?}: {}", String::from_utf8_lossy(&output.stdout));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
    }

    fn check_drain_poller_wake(entry: &AtomicI32, before: u32) {
        let mut poll = Poll::default();
        for _ in 0..15 {
            assert_eq!(poll.sample(0x4f6584a, false, before), None);
        }
        let observed = poll.sample(0x4f6584a, false, before).unwrap();
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let waiter = scope.spawn(move || {
                tx.send(()).unwrap();
                unsafe {
                    windows_sys::Win32::System::Threading::WaitOnAddress(
                        STATUS_EPOCH.as_ptr().cast(), (&raw const observed).cast(), 4, 1000,
                    )
                }
            });
            rx.recv().unwrap();
            publish_status(entry, E_INVALIDARG);
            assert_ne!(waiter.join().unwrap(), 0);
        });
        assert_eq!(STATUS_EPOCH.load(Ordering::Acquire), before.wrapping_add(1));
    }


    const A_ZLIB: [u8; 28] = [
        120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 108, 239, 95, 202, 30, 14, 40, 0, 0, 0,
        160, 115, 3, 255, 173, 16, 61,
    ];

    #[test]
    fn memory_zlib_rereads_mutated_input_and_preserves_the_tail() {
        let mut source = A_ZLIB;
        let mut out = [0xa5u8; 8192];
        let mut r = test_req(source.len() as u32, ZLIB | MEMORY_SOURCE);
        r.destination_size = out.len() as u32;
        r.destination = out.as_mut_ptr().cast();
        for expected in [0x41, 0x42] {
            r.source = source.as_ptr().cast();
            assert!(matches!(execute(&r, Some(&Destination::Title)), Ok(Served::Decoded)));
            assert_eq!(out[..4096], [expected; 4096]);
            assert_eq!(out[4096..], [0xa5; 4096]);
            source.copy_from_slice(&[
                120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 110, 239, 31, 202, 30, 14, 40, 0, 0, 0,
                160, 115, 3, 15, 60, 32, 61,
            ]);
        }
        r.source_size -= 4;
        assert!(matches!(execute(&r, Some(&Destination::Title)), Err(INVALID_DATA)));
        source = A_ZLIB;
        r.source = source.as_ptr().cast();
        r.source_size += 4;
        assert!(matches!(execute(&r, Some(&Destination::Title)), Ok(Served::Decoded)));
        assert_eq!(out[..4096], [0x41; 4096]);
    }

    #[test]
    #[ignore = "isolated process with LARP_PC_DSTORAGE enabled or unset, with or without the SDK"]
    fn archive_dispatch_raw_zlib_and_worker_fallback() {
        warm_start(&std::env::temp_dir());
        use std::os::windows::ffi::OsStrExt;
        let path = std::env::temp_dir().join(format!("larp-direct-hle-{}.rpf", std::process::id()));
        let wide: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
        let fixture = [&[0x37; 32][..], &A_ZLIB].concat();
        std::fs::write(&path, fixture).unwrap();
        let mut ptr = std::ptr::null_mut();
        assert_eq!(open_file(std::ptr::null(), wide.as_ptr(), std::ptr::null(), &mut ptr), S_OK);
        let file: *mut Instance<File> = ptr.cast();
        let direct = unsafe { &*file }.state.archive().is_some();
        assert_eq!(direct, std::env::var_os("LARP_TEST_DIRECT_ARCHIVE").is_some());
        eprintln!("verified archive backing is {}", if direct { "DirectStorage" } else { "buffered" });

        let q = queue_for_test();
        assert_eq!(create_status_array(std::ptr::null(), 1, std::ptr::null(), std::ptr::null(), &mut ptr), S_OK);
        let array: Array = ptr.cast();
        let mut raw = [0xa5u8; 64];
        let mut decoded = [0xa5u8; 4096];
        let mut short = [0xa5u8; 8192];
        for (options, offset, size, out) in [
            (0, 3, 19, &mut raw[..]),
            (ZLIB, 32, A_ZLIB.len() as u32, &mut decoded[..]),
            (ZLIB, 32, A_ZLIB.len() as u32, &mut short[..]),
        ] {
            enqueue_request(q, &RawRequest {
                options, destination: out.as_mut_ptr().cast(), _page_offset: 0, destination_size: out.len() as u32,
                source: file.cast(), offset, source_size: size, intermediate_size: 0, tag: 0, name: std::ptr::null(),
            });
            enqueue_status(q, array, 0);
            submit(q);
            while !is_complete(array, 0) { wait_epoch(STATUS_EPOCH.load(Ordering::Acquire)); }
            assert_eq!(status_result(array, 0), S_OK);
        }
        assert_eq!(raw[..19], [0x37; 19]);
        assert_eq!(raw[19..], [0xa5; 45]);
        assert_eq!(decoded, [0x41; 4096]);
        assert_eq!(short[..4096], [0x41; 4096]);
        assert_eq!(short[4096..], [0xa5; 4096]);
        close(q);
        release(q);
        release(file);
        release(array);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pc_key_preserves_packed_identity_and_compression_fields() {
        let file = FileId::new("G:/data/Keys.rpf", 123_456, 789_012);
        let mut request = test_req(0x2000, ZLIB | BCPACK | MEMORY_SOURCE);
        request.offset = 0x1122_3344_5566;
        request.destination_size = 0x4000;
        request.intermediate_size = 0x9000;
        let hash = b"g:/data/keys.rpf".iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        let expected = [
            hash.to_le_bytes(), 123_456u64.to_le_bytes(), 789_012u64.to_le_bytes(),
            request.offset.to_le_bytes(), 0x0000_9000_0000_2000u64.to_le_bytes(),
            0x0000_001f_0000_4000u64.to_le_bytes(),
        ].concat();
        assert_eq!(pc_key(&file, &request), expected.as_slice());
        request.options = ZLIB;
        let plain = pc_key(&file, &request);
        request.intermediate_size = 7;
        assert_eq!(pc_key(&file, &request), plain);
        assert_eq!(plain[36..40], [0; 4]);
        assert_eq!(plain[44..], 1u32.to_le_bytes());
    }

    #[test]
    #[ignore = "run alone with DirectStorage 1.3 DLLs and an empty temporary LARP_NVDS_PACK path"]
    fn sdk_title_batch_4095_reads_joins_fallback() {
        use std::io::Write;
        let pack = std::path::PathBuf::from(std::env::var_os("LARP_NVDS_PACK").unwrap());
        assert!(larp_gpu::pc_dstorage::enabled());
        assert_eq!(pack.file_name().unwrap(), "bridge-test.pack");
        let write = |path: &std::path::Path, data: &[u8]| {
            std::fs::File::create_new(path).unwrap().write_all(data).unwrap();
        };
        let raw = pack.with_extension("raw");
        write(&raw, &[0x11; 128]);
        let f = std::fs::File::open(&raw).unwrap();
        let id = FileId::of("bridge-test.raw", &f).unwrap();
        let mut row = pc_key(&id, &test_req(64, 0)).to_vec();
        row.extend(64u64.to_le_bytes());
        row.extend(64u32.to_le_bytes());
        row.extend(64u32.to_le_bytes());
        let mut header = b"NVDS1\0\0\0".to_vec();
        header.extend(1u64.to_le_bytes());
        header.extend(128u64.to_le_bytes());
        header.extend(64u64.to_le_bytes());
        let hash = blake3::Hasher::new().update(&[0xa5; 64]).update(&row).update(&header).finalize();
        header.extend(hash.as_bytes());
        write(&pack, &[&header[..], &[0xa5; 64]].concat());
        write(&pack.with_extension("index"), &[header, row].concat());
        let file: *mut Instance<File> = Instance::create(Object::new("dstorage file", &FILE_VTABLE),
            File::new(f, Some(false), Some(id))).cast();
        let desc = QueueDesc { source_type: 0, capacity: 4159, priority: 0, name: std::ptr::null(), unknown: 1 };
        let mut ptr = std::ptr::null_mut();
        assert_eq!(create_queue(std::ptr::null(), &desc, std::ptr::null(), &mut ptr), S_OK);
        let q: *mut Instance<Queue> = ptr.cast();
        assert_eq!(create_status_array(std::ptr::null(), 1, std::ptr::null(), std::ptr::null(), &mut ptr), S_OK);
        let array: Array = ptr.cast();
        let mut out = vec![[0u8; 64]; 4095];
        for (i, dest) in out.iter_mut().enumerate() {
            enqueue_request(q, &RawRequest {
                options: 0, destination: dest.as_mut_ptr().cast(), _page_offset: 0, destination_size: 64,
                source: file.cast(), offset: if i == 3 { 64 } else { 0 }, source_size: 64,
                intermediate_size: 0, tag: 0, name: std::ptr::null(),
            });
        }
        enqueue_status(q, array, 0);
        assert!(!is_complete(array, 0));
        release(file);
        submit(q);
        while !is_complete(array, 0) { wait_epoch(STATUS_EPOCH.load(Ordering::Acquire)); }
        assert_eq!(status_result(array, 0), S_OK);
        for (i, bytes) in out.iter().enumerate() {
            assert_eq!(*bytes, [if i == 3 { 0x11 } else { 0xa5 }; 64], "read {i}");
        }
        close(q);
        release(q);
        release(array);
        std::fs::remove_file(&raw).unwrap();
    }

    #[test]
    fn pc_async_join_retries_once_and_preserves_status_order() {
        let mut lanes = test_lanes(STAGING);
        let mut lane = Lane::new(0, 16);
        let array: Array = Instance::create(Object::new("dstorage status array", &STATUS_VTABLE),
            StatusArray { entries: vec![AtomicI32::new(E_PENDING), AtomicI32::new(E_PENDING)].into() }).cast();
        for seq in [0, 1, 2, 4] {
            let mut r = test_req(64, 0);
            r.destination = (0x1000 + seq * 64) as usize as *mut _;
            lanes.destinations.add(r.address_destination());
            lane.reads.push_back((seq, QueuedRequest::new(r), Stamp::now(), Some(Destination::Title)));
        }
        lane.pending_title = 4;
        for (seq, index) in [(3, 0), (5, 1)] {
            add_ref_instance(array);
            lane.statuses.push_back((seq, Status { array, index, submitted: Stamp::now() }));
        }
        let later = bridge::reserve_jobs(&mut lane, 7, 3).pop().unwrap();
        let mut jobs = bridge::reserve_jobs(&mut lane, 7, 0);
        assert_eq!(lane.pending_title, 0);
        lanes.lanes.insert(7, lane);
        let scheduler = Scheduler {
            active_destinations: lanes.destinations.active.clone(),
            lanes: Mutex::new(lanes), work: Condvar::new(), finished: Condvar::new(),
        };
        scheduler.lock().finish(&later, Err(E_INVALIDARG));
        scheduler.lock().finish(&jobs.pop().unwrap(), Ok(()));
        bridge::retry(&scheduler, vec![jobs.pop().unwrap()]);
        let mut lanes = scheduler.lock();
        assert_eq!(lanes.lanes[&7].pending_title, 1);
        let retried = lanes.start().unwrap();
        assert_eq!(retried.seq, 1);
        assert_eq!(lanes.lanes[&7].pending_title, 0);
        lanes.finish(&retried, Err(INVALID_DATA));
        assert!(!is_complete(array, 0));
        assert!(!is_complete(array, 1));
        assert_eq!(scheduler.active_destinations.load(Ordering::Acquire), 1);
        lanes.finish(&jobs.pop().unwrap(), Ok(()));
        assert_eq!(status_result(array, 0), INVALID_DATA);
        assert_eq!(status_result(array, 1), E_INVALIDARG);
        assert_eq!(scheduler.active_destinations.load(Ordering::Acquire), 0);
        assert_eq!(lanes.lanes[&7].entries(), 0);
        assert_eq!(release(array), 0);
    }

    #[test]
    fn bridged_mip_reads_never_count_as_a_busy_worker() {
        let mut lanes = test_lanes(STAGING);
        let mut lane = Lane::new(0, 16);
        let (handle, ptr) = mip_handle_with_buffer(64);
        let into = larp_gpu::mips::destination(ptr as usize, 64);
        lane.reads.push_back((0, QueuedRequest::new(test_req(64, 0)), Stamp::now(), Some(into)));
        let mut job = bridge::reserve_jobs(&mut lane, 7, 0).pop().unwrap();
        lanes.lanes.insert(7, lane);
        larp_gpu::mips::landed(job.into.take().unwrap(), false);
        lanes.finish(&job, Ok(()));
        assert_eq!(lanes.running_buffers, 0);
        larp_gpu::mips::release(handle);
    }

    #[test]
    fn pc_title_scratch_is_disjoint_and_failed_reads_leave_title_untouched() {
        let mut bytes = [0xabu8; 64];
        let req = Request {
            options: 0, destination: bytes.as_mut_ptr().cast(), _page_offset: 0, destination_size: 64,
            source: std::ptr::null(), offset: 0, source_size: 64, intermediate_size: 0, tag: 0,
            name: std::ptr::null(),
        };
        assert!(!pc_fill(&req, Some(&Destination::Title), |out| {
            assert_ne!(out.as_mut_ptr().cast(), req.destination);
            out[..32].fill(0xcd);
            false
        }));
        assert_eq!(bytes, [0xab; 64]);
        assert!(pc_fill(&req, Some(&Destination::Title), |out| {
            assert_ne!(out.as_mut_ptr().cast(), req.destination);
            out.fill(0xef);
            true
        }));
        assert_eq!(bytes, [0xef; 64]);
        assert!(!pc_fill(&req, Some(&Destination::Refused), |_| panic!("refused destination")));
    }

    #[test]
    fn pc_buffer_still_reads_in_place() {
        let (handle, ptr) = mip_handle_with_buffer(64);
        let into = larp_gpu::mips::destination(ptr as usize, 64);
        let req = Request {
            options: 0, destination: ptr.cast(), _page_offset: 0, destination_size: 64,
            source: std::ptr::null(), offset: 0, source_size: 64, intermediate_size: 0, tag: 0,
            name: std::ptr::null(),
        };
        assert!(pc_fill(&req, Some(&into), |out| {
            assert_eq!(out.as_mut_ptr(), ptr);
            out.fill(0x90);
            true
        }));
        larp_gpu::mips::landed(into, false);
        larp_gpu::mips::release(handle);
    }

    #[cfg(feature = "bcpack")]
    #[test]
    fn bcpack_hard_fail_env_and_execute_reject_unbaked_request() {
        use std::ffi::OsStr;

        assert!(!hard_fail_bcpack_env(None));
        assert!(!hard_fail_bcpack_env(Some(OsStr::new(""))));
        assert!(!hard_fail_bcpack_env(Some(OsStr::new("0"))));
        assert!(!hard_fail_bcpack_env(Some(OsStr::new("true"))));
        assert!(hard_fail_bcpack_env(Some(OsStr::new("1"))));

        let source = [0x11u8; 64];
        let mut out = [0xa5u8; 256];
        let before = larp_gpu::pc_dstorage::bcpack_misses();

        let mut req = test_req(source.len() as u32, (4 << 1) | MEMORY_SOURCE);
        req.source = source.as_ptr().cast();
        req.destination = out.as_mut_ptr().cast();
        req.destination_size = out.len() as u32;
        assert!(matches!(
            execute_compressed(&req, Some(&Destination::Title), 4, out.len(), true),
            Err(E_NOTIMPL)
        ));
        assert_eq!(larp_gpu::pc_dstorage::bcpack_misses(), before + 1);
        assert_eq!(out, [0xa5u8; 256]);

        req.options = ZLIB | (7 << 1) | MEMORY_SOURCE;
        req.intermediate_size = 128;
        assert!(matches!(
            execute_compressed(&req, Some(&Destination::Title), 7, out.len(), true),
            Err(E_NOTIMPL)
        ));
        assert_eq!(larp_gpu::pc_dstorage::bcpack_misses(), before + 2);
        assert_eq!(out, [0xa5u8; 256]);
    }

    #[cfg(feature = "bcpack")]
    #[test]
    #[ignore = "isolated process with LARP_PC_DSTORAGE_HARD_FAIL_BCPACK=1"]
    fn bcpack_hard_fail_env_var_rejects_in_execute() {
        assert!(hard_fail_bcpack());
        let source = [0x22u8; 64];
        let mut out = [0xa5u8; 256];
        let before = larp_gpu::pc_dstorage::bcpack_misses();

        let mut req = test_req(source.len() as u32, (4 << 1) | MEMORY_SOURCE);
        req.source = source.as_ptr().cast();
        req.destination = out.as_mut_ptr().cast();
        req.destination_size = out.len() as u32;
        assert!(matches!(execute(&req, Some(&Destination::Title)), Err(E_NOTIMPL)));
        assert_eq!(larp_gpu::pc_dstorage::bcpack_misses(), before + 1);
        assert_eq!(out, [0xa5u8; 256]);
    }

    #[cfg(not(feature = "bcpack"))]
    #[test]
    fn bcpack_disabled_fails_closed_with_e_notimpl_and_records_miss() {
        let source = [0x11u8; 64];
        let mut out = [0xa5u8; 256];
        let before = larp_gpu::pc_dstorage::bcpack_misses();

        let mut req = test_req(source.len() as u32, (4 << 1) | MEMORY_SOURCE);
        req.source = source.as_ptr().cast();
        req.destination = out.as_mut_ptr().cast();
        req.destination_size = out.len() as u32;
        assert!(matches!(execute(&req, Some(&Destination::Title)), Err(E_NOTIMPL)));
        assert_eq!(larp_gpu::pc_dstorage::bcpack_misses(), before + 1);
        assert_eq!(out, [0xa5u8; 256]);

        req.options = ZLIB | (7 << 1) | MEMORY_SOURCE;
        req.intermediate_size = 128;
        assert!(matches!(execute(&req, Some(&Destination::Title)), Err(E_NOTIMPL)));
        assert_eq!(larp_gpu::pc_dstorage::bcpack_misses(), before + 2);
        assert_eq!(out, [0xa5u8; 256]);

        // Plain zlib requests still decode cleanly without bumping bcpack_misses.
        let mut zout = [0xa5u8; 8192];
        let mut zreq = test_req(A_ZLIB.len() as u32, ZLIB | MEMORY_SOURCE);
        zreq.source = A_ZLIB.as_ptr().cast();
        zreq.destination = zout.as_mut_ptr().cast();
        zreq.destination_size = zout.len() as u32;
        assert!(matches!(execute(&zreq, Some(&Destination::Title)), Ok(Served::Decoded)));
        assert_eq!(zout[..4096], [0x41u8; 4096]);
        assert_eq!(zout[4096..], [0xa5u8; 4096]);
        assert_eq!(larp_gpu::pc_dstorage::bcpack_misses(), before + 2);
    }
}
