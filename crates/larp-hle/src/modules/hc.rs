//! Offline libHttpClient implementation for the direct Native-VI HAL route.
#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use super::xasync::{self, AsyncBlock, DeferredCall, E_ABORT, E_INVALIDARG};
use super::xgameruntime::{HRESULT, S_OK};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_HC_NOT_INITIALISED: HRESULT = 0x8923_5001_u32 as i32;
const E_HC_PERFORM_ALREADY_CALLED: HRESULT = 0x8923_5003_u32 as i32;
const E_HC_NO_NETWORK: HRESULT = 0x8923_5006_u32 as i32;
const E_HC_INTERNAL_STILLINUSE: HRESULT = 0x8923_5008_u32 as i32;
const PLATFORM_OFFLINE: u32 = 0x8007_2efd;

type Handle = *mut c_void;
type StringOut = *mut *const c_char;

pub const IAT_START: u32 = 0x0679_3ff0;
pub const IMPORTS: [&str; 38] = [
    "HCCleanupAsync",
    "HCHttpCallCloseHandle",
    "HCHttpCallCreate",
    "HCHttpCallDuplicateHandle",
    "HCHttpCallGetRequestUrl",
    "HCHttpCallPerformAsync",
    "HCHttpCallRequestGetHeaderAtIndex",
    "HCHttpCallRequestGetNumHeaders",
    "HCHttpCallRequestGetRequestBodyBytes",
    "HCHttpCallRequestGetRetryAllowed",
    "HCHttpCallRequestGetRetryCacheId",
    "HCHttpCallRequestGetRetryDelay",
    "HCHttpCallRequestGetTimeout",
    "HCHttpCallRequestGetTimeoutWindow",
    "HCHttpCallRequestGetUrl",
    "HCHttpCallRequestSetHeader",
    "HCHttpCallRequestSetRequestBodyBytes",
    "HCHttpCallRequestSetRequestBodyString",
    "HCHttpCallRequestSetRetryAllowed",
    "HCHttpCallRequestSetRetryCacheId",
    "HCHttpCallRequestSetRetryDelay",
    "HCHttpCallRequestSetTimeout",
    "HCHttpCallRequestSetTimeoutWindow",
    "HCHttpCallRequestSetUrl",
    "HCHttpCallResponseGetHeader",
    "HCHttpCallResponseGetHeaderAtIndex",
    "HCHttpCallResponseGetNetworkErrorCode",
    "HCHttpCallResponseGetNumHeaders",
    "HCHttpCallResponseGetPlatformNetworkErrorMessage",
    "HCHttpCallResponseGetResponseBodyBytes",
    "HCHttpCallResponseGetResponseBodyBytesSize",
    "HCHttpCallResponseGetResponseString",
    "HCHttpCallResponseGetStatusCode",
    "HCHttpCallSetTracing",
    "HCInitialize",
    "HCSettingsGetTraceLevel",
    "HCTraceImplMessage",
    "HCTraceSetEtwEnabled",
];

/// Function addresses in IAT order, with the variadic trace slot supplied by HAL.
pub fn hal_table() -> [usize; 37] {
    [
        HCCleanupAsync as *const () as usize,
        HCHttpCallCloseHandle as *const () as usize,
        HCHttpCallCreate as *const () as usize,
        HCHttpCallDuplicateHandle as *const () as usize,
        HCHttpCallGetRequestUrl as *const () as usize,
        HCHttpCallPerformAsync as *const () as usize,
        HCHttpCallRequestGetHeaderAtIndex as *const () as usize,
        HCHttpCallRequestGetNumHeaders as *const () as usize,
        HCHttpCallRequestGetRequestBodyBytes as *const () as usize,
        HCHttpCallRequestGetRetryAllowed as *const () as usize,
        HCHttpCallRequestGetRetryCacheId as *const () as usize,
        HCHttpCallRequestGetRetryDelay as *const () as usize,
        HCHttpCallRequestGetTimeout as *const () as usize,
        HCHttpCallRequestGetTimeoutWindow as *const () as usize,
        HCHttpCallRequestGetUrl as *const () as usize,
        HCHttpCallRequestSetHeader as *const () as usize,
        HCHttpCallRequestSetRequestBodyBytes as *const () as usize,
        HCHttpCallRequestSetRequestBodyString as *const () as usize,
        HCHttpCallRequestSetRetryAllowed as *const () as usize,
        HCHttpCallRequestSetRetryCacheId as *const () as usize,
        HCHttpCallRequestSetRetryDelay as *const () as usize,
        HCHttpCallRequestSetTimeout as *const () as usize,
        HCHttpCallRequestSetTimeoutWindow as *const () as usize,
        HCHttpCallRequestSetUrl as *const () as usize,
        HCHttpCallResponseGetHeader as *const () as usize,
        HCHttpCallResponseGetHeaderAtIndex as *const () as usize,
        HCHttpCallResponseGetNetworkErrorCode as *const () as usize,
        HCHttpCallResponseGetNumHeaders as *const () as usize,
        HCHttpCallResponseGetPlatformNetworkErrorMessage as *const () as usize,
        HCHttpCallResponseGetResponseBodyBytes as *const () as usize,
        HCHttpCallResponseGetResponseBodyBytesSize as *const () as usize,
        HCHttpCallResponseGetResponseString as *const () as usize,
        HCHttpCallResponseGetStatusCode as *const () as usize,
        HCHttpCallSetTracing as *const () as usize,
        HCInitialize as *const () as usize,
        HCSettingsGetTraceLevel as *const () as usize,
        HCTraceSetEtwEnabled as *const () as usize,
    ]
}

#[derive(Clone, Copy)]
struct Options {
    retry_allowed: bool,
    retry_cache_id: u32,
    retry_delay: u32,
    timeout: u32,
    timeout_window: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            retry_allowed: true,
            retry_cache_id: 0,
            retry_delay: 2,
            timeout: 30,
            timeout_window: 20,
        }
    }
}

/// Getter pointers remain valid for the handle's lifetime, including after a replacement.
#[derive(Default)]
struct Storage<T> {
    current: T,
    retired: Vec<T>,
}

impl<T> Storage<T> {
    fn set(&mut self, value: T) {
        self.retired
            .push(std::mem::replace(&mut self.current, value));
    }
}

struct Header {
    name: CString,
    value: Storage<CString>,
}

#[derive(Default)]
struct Request {
    generation: usize,
    method: Storage<CString>,
    url: Storage<CString>,
    headers: Vec<Header>,
    body: Storage<Vec<u8>>,
    options: Options,
    performed: bool,
    offline: bool,
}

#[derive(Default)]
struct Client {
    init_refs: usize,
    generation: usize,
    closing: bool,
    defaults: Options,
    pending: HashMap<usize, DeferredCall>,
}

#[derive(Default)]
struct HandleTable {
    next: usize,
    calls: HashMap<usize, HandleEntry>,
}

struct HandleEntry {
    title_refs: usize,
    in_flight: bool,
    request: Arc<Mutex<Request>>,
}

impl HandleTable {
    fn remove_if_unused(&mut self, key: usize) {
        if self
            .calls
            .get(&key)
            .is_some_and(|call| call.title_refs == 0 && !call.in_flight)
        {
            self.calls.remove(&key);
        }
    }
}

/// Keeps the call handle visible to the completion routine even if the title
/// releases its last reference while the call is in flight.
struct Flight {
    key: usize,
    request: Arc<Mutex<Request>>,
}

impl Flight {
    fn pin(key: usize) -> Option<Self> {
        let mut handles = lock(&HANDLES);
        let entry = handles.calls.get_mut(&key)?;
        if entry.in_flight {
            return None;
        }
        entry.in_flight = true;
        Some(Self {
            key,
            request: Arc::clone(&entry.request),
        })
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        let mut handles = lock(&HANDLES);
        if let Some(entry) = handles.calls.get_mut(&self.key) {
            entry.in_flight = false;
        }
        handles.remove_if_unused(self.key);
    }
}

static CLIENT: LazyLock<Mutex<Client>> = LazyLock::new(Default::default);
static HANDLES: LazyLock<Mutex<HandleTable>> = LazyLock::new(Default::default);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn request(handle: Handle) -> Option<Arc<Mutex<Request>>> {
    lock(&HANDLES)
        .calls
        .get(&handle.addr())
        .map(|entry| Arc::clone(&entry.request))
}

fn read_call(handle: Handle, read: impl FnOnce(&Request) -> HRESULT) -> HRESULT {
    let Some(request) = request(handle) else {
        return E_INVALIDARG;
    };
    read(&lock(&request))
}

fn write_call(handle: Handle, write: impl FnOnce(&mut Request)) -> HRESULT {
    let Some(request) = request(handle) else {
        return E_INVALIDARG;
    };
    let mut request = lock(&request);
    if request.performed {
        return E_HC_PERFORM_ALREADY_CALLED;
    }
    write(&mut request);
    S_OK
}

unsafe fn output<T>(out: *mut T, value: T) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a non-null out pointer is writable according to the HC ABI.
    unsafe { out.write(value) };
    S_OK
}

unsafe extern "system" fn HCInitialize(_args: *mut c_void) -> HRESULT {
    let mut client = lock(&CLIENT);
    if client.closing {
        return E_HC_INTERNAL_STILLINUSE;
    }
    let Some(refs) = client.init_refs.checked_add(1) else {
        return E_FAIL;
    };
    if client.init_refs == 0 {
        let Some(generation) = client.generation.checked_add(1) else {
            return E_FAIL;
        };
        client.generation = generation;
    }
    client.init_refs = refs;
    S_OK
}

unsafe extern "system" fn HCCleanupAsync(block: *mut AsyncBlock) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let mut client = lock(&CLIENT);
    if client.init_refs == 0 {
        return E_HC_NOT_INITIALISED;
    }
    let final_ref = client.init_refs == 1;
    match xasync::begin_http(block, move |canceled| {
        if final_ref {
            let pending = std::mem::take(&mut lock(&CLIENT).pending);
            for call in pending.into_values() {
                call.cancel();
            }
            let mut client = lock(&CLIENT);
            client.defaults = Options::default();
            client.closing = false;
        }
        if canceled {
            E_ABORT
        } else if final_ref {
            S_OK
        } else {
            E_HC_INTERNAL_STILLINUSE
        }
    }) {
        Ok(_) => {
            client.init_refs -= 1;
            client.closing = final_ref;
            S_OK
        }
        Err(error) => error,
    }
}

unsafe extern "system" fn HCHttpCallCreate(out: *mut Handle) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { out.write(ptr::null_mut()) };
    let client = lock(&CLIENT);
    if client.init_refs == 0 {
        return E_HC_NOT_INITIALISED;
    }
    let mut handles = lock(&HANDLES);
    let Some(key) = handles.next.checked_add(1) else {
        return E_FAIL;
    };
    handles.next = key;
    handles.calls.insert(
        key,
        HandleEntry {
            title_refs: 1,
            in_flight: false,
            request: Arc::new(Mutex::new(Request {
                generation: client.generation,
                options: client.defaults,
                ..Request::default()
            })),
        },
    );
    unsafe { out.write(ptr::without_provenance_mut(key)) };
    S_OK
}

unsafe extern "system" fn HCHttpCallDuplicateHandle(handle: Handle) -> Handle {
    let mut handles = lock(&HANDLES);
    let Some(entry) = handles.calls.get_mut(&handle.addr()) else {
        return ptr::null_mut();
    };
    let Some(refs) = entry.title_refs.checked_add(1) else {
        return ptr::null_mut();
    };
    entry.title_refs = refs;
    handle
}

unsafe extern "system" fn HCHttpCallCloseHandle(handle: Handle) -> HRESULT {
    let mut handles = lock(&HANDLES);
    let key = handle.addr();
    let Some(entry) = handles.calls.get_mut(&key) else {
        return E_INVALIDARG;
    };
    if entry.title_refs == 0 {
        return E_INVALIDARG;
    }
    entry.title_refs -= 1;
    handles.remove_if_unused(key);
    S_OK
}

unsafe extern "system" fn HCHttpCallPerformAsync(
    handle: Handle,
    block: *mut AsyncBlock,
) -> HRESULT {
    if handle.is_null() || block.is_null() {
        return E_INVALIDARG;
    }
    let mut client = lock(&CLIENT);
    if client.init_refs == 0 {
        return E_HC_NOT_INITIALISED;
    }
    let Some(request) = request(handle) else {
        return E_INVALIDARG;
    };
    let mut request = lock(&request);
    if request.generation != client.generation {
        return E_INVALIDARG;
    }
    if request.performed {
        return E_HC_PERFORM_ALREADY_CALLED;
    }
    let key = handle.addr();
    let Some(flight) = Flight::pin(key) else {
        return E_INVALIDARG;
    };
    match xasync::begin_http(block, move |canceled| {
        let mut client = lock(&CLIENT);
        // Final cleanup can detach all remaining calls before it cancels them.
        // Every completion, including queue termination, retires its pending key.
        let registered = client.pending.remove(&flight.key).is_some();
        if canceled || !registered {
            return E_ABORT;
        }
        lock(&flight.request).offline = true;
        S_OK
    }) {
        Ok(task) => {
            request.performed = true;
            client.pending.insert(key, task);
            S_OK
        }
        Err(error) => error,
    }
}

unsafe extern "system" fn HCHttpCallGetRequestUrl(handle: Handle, url: StringOut) -> HRESULT {
    read_call(handle, |call| unsafe {
        output(url, call.url.current.as_ptr())
    })
}

unsafe extern "system" fn HCHttpCallRequestGetUrl(
    handle: Handle,
    method: StringOut,
    url: StringOut,
) -> HRESULT {
    if method.is_null() || url.is_null() {
        return E_INVALIDARG;
    }
    read_call(handle, |call| {
        unsafe {
            method.write(call.method.current.as_ptr());
            url.write(call.url.current.as_ptr());
        }
        S_OK
    })
}

unsafe extern "system" fn HCHttpCallRequestSetUrl(
    handle: Handle,
    method: *const c_char,
    url: *const c_char,
) -> HRESULT {
    if method.is_null() || url.is_null() {
        return E_INVALIDARG;
    }
    write_call(handle, |call| {
        let (method, url) = unsafe {
            (
                CStr::from_ptr(method).to_owned(),
                CStr::from_ptr(url).to_owned(),
            )
        };
        call.method.set(method);
        call.url.set(url);
    })
}

unsafe extern "system" fn HCHttpCallRequestGetHeaderAtIndex(
    handle: Handle,
    index: u32,
    name: StringOut,
    value: StringOut,
) -> HRESULT {
    if name.is_null() || value.is_null() {
        return E_INVALIDARG;
    }
    unsafe {
        name.write(ptr::null());
        value.write(ptr::null());
    }
    read_call(handle, |call| {
        let Some(header) = call.headers.get(index as usize) else {
            return E_INVALIDARG;
        };
        unsafe {
            name.write(header.name.as_ptr());
            value.write(header.value.current.as_ptr());
        }
        S_OK
    })
}

unsafe extern "system" fn HCHttpCallRequestGetNumHeaders(handle: Handle, out: *mut u32) -> HRESULT {
    read_call(handle, |call| unsafe {
        output(out, call.headers.len() as u32)
    })
}

unsafe extern "system" fn HCHttpCallRequestSetHeader(
    handle: Handle,
    name: *const c_char,
    value: *const c_char,
    _allow_tracing: bool,
) -> HRESULT {
    if name.is_null() || value.is_null() {
        return E_INVALIDARG;
    }
    write_call(handle, |call| {
        let (name, value) = unsafe { (CStr::from_ptr(name), CStr::from_ptr(value).to_owned()) };
        if let Some(header) = call
            .headers
            .iter_mut()
            .find(|header| header.name.to_bytes().eq_ignore_ascii_case(name.to_bytes()))
        {
            header.value.set(value);
        } else {
            call.headers.push(Header {
                name: name.to_owned(),
                value: Storage {
                    current: value,
                    retired: Vec::new(),
                },
            });
        }
    })
}

unsafe extern "system" fn HCHttpCallRequestGetRequestBodyBytes(
    handle: Handle,
    bytes: *mut *const u8,
    size: *mut u32,
) -> HRESULT {
    if bytes.is_null() || size.is_null() {
        return E_INVALIDARG;
    }
    read_call(handle, |call| {
        let body = &call.body.current;
        let address = if body.is_empty() {
            ptr::null()
        } else {
            body.as_ptr()
        };
        unsafe {
            bytes.write(address);
            size.write(body.len() as u32);
        }
        S_OK
    })
}

unsafe extern "system" fn HCHttpCallRequestSetRequestBodyBytes(
    handle: Handle,
    bytes: *const u8,
    size: u32,
) -> HRESULT {
    if bytes.is_null() && size != 0 {
        return E_INVALIDARG;
    }
    write_call(handle, |call| {
        let data = if size == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(bytes, size as usize).to_vec() }
        };
        call.body.set(data);
    })
}

unsafe extern "system" fn HCHttpCallRequestSetRequestBodyString(
    handle: Handle,
    body: *const c_char,
) -> HRESULT {
    if body.is_null() {
        return E_INVALIDARG;
    }
    let body = unsafe { CStr::from_ptr(body) }.to_bytes();
    let Ok(size) = u32::try_from(body.len()) else {
        return E_INVALIDARG;
    };
    unsafe { HCHttpCallRequestSetRequestBodyBytes(handle, body.as_ptr(), size) }
}

macro_rules! request_options {
    ($($get:ident, $set:ident, $field:ident: $ty:ty, $global:literal;)*) => {$(
        unsafe extern "system" fn $get(handle: Handle, out: *mut $ty) -> HRESULT {
            if $global && handle.is_null() {
                let value = lock(&CLIENT).defaults.$field;
                return unsafe { output(out, value) };
            }
            read_call(handle, |call| unsafe { output(out, call.options.$field) })
        }

        unsafe extern "system" fn $set(handle: Handle, value: $ty) -> HRESULT {
            if $global && handle.is_null() {
                lock(&CLIENT).defaults.$field = value;
                return S_OK;
            }
            write_call(handle, |call| call.options.$field = value)
        }
    )*};
}

request_options! {
    HCHttpCallRequestGetRetryAllowed, HCHttpCallRequestSetRetryAllowed, retry_allowed: bool, true;
    HCHttpCallRequestGetRetryCacheId, HCHttpCallRequestSetRetryCacheId, retry_cache_id: u32, false;
    HCHttpCallRequestGetRetryDelay, HCHttpCallRequestSetRetryDelay, retry_delay: u32, true;
    HCHttpCallRequestGetTimeout, HCHttpCallRequestSetTimeout, timeout: u32, true;
    HCHttpCallRequestGetTimeoutWindow, HCHttpCallRequestSetTimeoutWindow, timeout_window: u32, true;
}

unsafe extern "system" fn HCHttpCallResponseGetHeader(
    handle: Handle,
    name: *const c_char,
    value: StringOut,
) -> HRESULT {
    if name.is_null() {
        return E_INVALIDARG;
    }
    read_call(handle, |_| unsafe { output(value, ptr::null()) })
}

unsafe extern "system" fn HCHttpCallResponseGetHeaderAtIndex(
    _handle: Handle,
    _index: u32,
    name: StringOut,
    value: StringOut,
) -> HRESULT {
    unsafe {
        output(name, ptr::null());
        output(value, ptr::null());
    }
    E_INVALIDARG
}

unsafe extern "system" fn HCHttpCallResponseGetNetworkErrorCode(
    handle: Handle,
    network: *mut HRESULT,
    platform: *mut u32,
) -> HRESULT {
    if network.is_null() || platform.is_null() {
        return E_INVALIDARG;
    }
    read_call(handle, |call| {
        let (error, platform_error) = if call.offline {
            (E_HC_NO_NETWORK, PLATFORM_OFFLINE)
        } else {
            (S_OK, 0)
        };
        unsafe {
            network.write(error);
            platform.write(platform_error);
        }
        S_OK
    })
}

unsafe extern "system" fn HCHttpCallResponseGetNumHeaders(
    handle: Handle,
    out: *mut u32,
) -> HRESULT {
    read_call(handle, |_| unsafe { output(out, 0) })
}

unsafe extern "system" fn HCHttpCallResponseGetPlatformNetworkErrorMessage(
    handle: Handle,
    out: StringOut,
) -> HRESULT {
    read_call(handle, |call| {
        let message = if call.offline {
            c"Network unavailable (offline mode)"
        } else {
            c""
        };
        unsafe { output(out, message.as_ptr()) }
    })
}

unsafe extern "system" fn HCHttpCallResponseGetResponseBodyBytes(
    handle: Handle,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    if size != 0 && buffer.is_null() {
        return E_INVALIDARG;
    }
    read_call(handle, |_| {
        if !used.is_null() {
            unsafe { used.write(0) };
        }
        S_OK
    })
}

unsafe extern "system" fn HCHttpCallResponseGetResponseBodyBytesSize(
    handle: Handle,
    out: *mut usize,
) -> HRESULT {
    read_call(handle, |_| unsafe { output(out, 0) })
}

unsafe extern "system" fn HCHttpCallResponseGetResponseString(
    handle: Handle,
    out: StringOut,
) -> HRESULT {
    read_call(handle, |_| unsafe { output(out, c"".as_ptr()) })
}

unsafe extern "system" fn HCHttpCallResponseGetStatusCode(
    handle: Handle,
    out: *mut u32,
) -> HRESULT {
    read_call(handle, |_| unsafe { output(out, 0) })
}

unsafe extern "system" fn HCHttpCallSetTracing(handle: Handle, _enabled: bool) -> HRESULT {
    read_call(handle, |_| S_OK)
}

unsafe extern "system" fn HCSettingsGetTraceLevel(out: *mut u32) -> HRESULT {
    unsafe { output(out, 0) }
}

unsafe extern "system" fn HCTraceSetEtwEnabled(_enabled: bool) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
    use xasync::{
        E_PENDING, Queue, XAsyncCancel, XAsyncGetResultSize, XAsyncGetStatus,
        XTaskQueueCloseHandle, XTaskQueueCreate, XTaskQueueDispatch, XTaskQueueTerminate,
    };

    static SERIAL: Mutex<()> = Mutex::new(());
    const MANUAL: u32 = 0;
    const IMMEDIATE: u32 = 3;
    const COMPLETION: u32 = 1;

    struct TestQueue(*const Queue);

    impl TestQueue {
        fn new(work: u32, completion: u32) -> Self {
            let mut queue = ptr::null();
            assert_eq!(XTaskQueueCreate(work, completion, &mut queue), S_OK);
            Self(queue)
        }

        fn dispatch(&self) {
            assert!(XTaskQueueDispatch(self.0, COMPLETION, 1000));
        }

        fn block(&self, probe: &Probe) -> AsyncBlock {
            AsyncBlock {
                queue: self.0,
                context: ptr::from_ref(probe).cast_mut().cast(),
                callback: Some(completed),
                internal: [0; 4],
            }
        }
    }

    impl Drop for TestQueue {
        fn drop(&mut self) {
            assert_eq!(
                XTaskQueueTerminate(self.0, true, ptr::null_mut(), None),
                S_OK
            );
            XTaskQueueCloseHandle(self.0);
        }
    }

    #[derive(Default)]
    struct Probe {
        callbacks: AtomicUsize,
        refs: AtomicUsize,
        network: AtomicI32,
        platform: AtomicU32,
        status: AtomicI32,
        handle: usize,
    }

    extern "system" fn completed(block: *mut AsyncBlock) {
        let probe: &Probe = unsafe { &*(*block).context.cast() };
        probe
            .status
            .store(XAsyncGetStatus(block, false), Ordering::Relaxed);
        if probe.handle != 0 {
            let handle = ptr::without_provenance_mut(probe.handle);
            let mut network = 0;
            let mut platform = 0;
            let hr = unsafe {
                HCHttpCallResponseGetNetworkErrorCode(handle, &mut network, &mut platform)
            };
            probe
                .network
                .store(if hr == S_OK { network } else { hr }, Ordering::Relaxed);
            probe.platform.store(platform, Ordering::Relaxed);
            probe.refs.fetch_sub(1, Ordering::Relaxed);
        }
        probe.callbacks.fetch_add(1, Ordering::Release);
    }

    fn cleanup(queue: &TestQueue, expected: HRESULT) {
        let probe = Probe::default();
        let mut block = queue.block(&probe);
        assert_eq!(unsafe { HCCleanupAsync(&mut block) }, S_OK);
        assert_eq!(probe.callbacks.load(Ordering::Acquire), 0);
        assert_eq!(XAsyncGetStatus(&mut block, true), expected);
        assert_eq!(probe.callbacks.load(Ordering::Acquire), 0);
        queue.dispatch();
        assert_eq!(probe.callbacks.load(Ordering::Acquire), 1);
        assert_eq!(probe.status.load(Ordering::Relaxed), expected);
    }

    #[test]
    fn cleanup_balances_references_and_resets_defaults_on_reinit() {
        let _guard = lock(&SERIAL);
        let queue = TestQueue::new(IMMEDIATE, MANUAL);
        let pre_init = Probe::default();
        let mut block = queue.block(&pre_init);
        unsafe {
            assert_eq!(HCCleanupAsync(ptr::null_mut()), E_INVALIDARG);
            assert_eq!(HCCleanupAsync(&mut block), E_HC_NOT_INITIALISED);
            assert_eq!(HCInitialize(ptr::null_mut()), S_OK);
            assert_eq!(HCInitialize(ptr::null_mut()), S_OK);
            assert_eq!(HCHttpCallRequestSetTimeout(ptr::null_mut(), 50), S_OK);
        }
        cleanup(&queue, E_HC_INTERNAL_STILLINUSE);
        unsafe {
            let mut call = ptr::null_mut();
            assert_eq!(HCHttpCallCreate(&mut call), S_OK);
            assert_eq!(HCHttpCallCloseHandle(call), S_OK);
        }
        cleanup(&queue, S_OK);
        unsafe {
            let mut call = ptr::dangling_mut();
            assert_eq!(HCHttpCallCreate(&mut call), E_HC_NOT_INITIALISED);
            assert!(call.is_null());
            assert_eq!(HCCleanupAsync(&mut block), E_HC_NOT_INITIALISED);
            assert_eq!(HCInitialize(ptr::null_mut()), S_OK);
            let mut timeout = 0;
            assert_eq!(
                HCHttpCallRequestGetTimeout(ptr::null_mut(), &mut timeout),
                S_OK
            );
            assert_eq!(timeout, 30);
        }
        cleanup(&queue, S_OK);
    }

    #[test]
    fn clone_round_trips_fields_and_preserves_owned_addresses() {
        let _guard = lock(&SERIAL);
        let queue = TestQueue::new(IMMEDIATE, MANUAL);
        let global = ptr::null_mut();
        unsafe {
            assert_eq!(HCInitialize(ptr::null_mut()), S_OK);
            let mut call = ptr::null_mut();
            let mut clone = ptr::null_mut();
            let mut retry = false;
            assert_eq!(HCHttpCallRequestGetRetryAllowed(global, &mut retry), S_OK);
            assert!(retry);
            let mut trace = u32::MAX;
            assert_eq!(HCSettingsGetTraceLevel(&mut trace), S_OK);
            assert_eq!(trace, 0);
            HCTraceSetEtwEnabled(true);
            assert_eq!(HCHttpCallRequestSetRetryAllowed(global, false), S_OK);
            assert_eq!(HCHttpCallCreate(&mut call), S_OK);
            assert_eq!(HCHttpCallGetRequestUrl(call, ptr::null_mut()), E_INVALIDARG);
            assert_eq!(HCHttpCallSetTracing(call, true), S_OK);
            assert_eq!(HCHttpCallRequestGetRetryAllowed(call, &mut retry), S_OK);
            assert!(!retry);
            assert_eq!(HCHttpCallRequestSetRetryAllowed(call, true), S_OK);
            assert_eq!(HCHttpCallRequestGetRetryAllowed(global, &mut retry), S_OK);
            assert!(!retry);

            assert_eq!(
                HCHttpCallRequestSetUrl(call, c"GET".as_ptr(), c"http://first.invalid".as_ptr()),
                S_OK
            );
            let mut old_url = ptr::null();
            assert_eq!(HCHttpCallGetRequestUrl(call, &mut old_url), S_OK);
            assert_eq!(
                HCHttpCallRequestSetUrl(call, c"POST".as_ptr(), c"http://second.invalid".as_ptr()),
                S_OK
            );
            assert_eq!(CStr::from_ptr(old_url), c"http://first.invalid");

            assert_eq!(
                HCHttpCallRequestSetHeader(call, c"X-First".as_ptr(), c"old".as_ptr(), true),
                S_OK
            );
            assert_eq!(
                HCHttpCallRequestSetHeader(call, c"Accept".as_ptr(), c"text/plain".as_ptr(), false),
                S_OK
            );
            let (mut name, mut old_value) = (ptr::null(), ptr::null());
            assert_eq!(
                HCHttpCallRequestGetHeaderAtIndex(call, 0, &mut name, &mut old_value),
                S_OK
            );
            assert_eq!(
                HCHttpCallRequestSetHeader(call, c"x-first".as_ptr(), c"new".as_ptr(), false),
                S_OK
            );
            assert_eq!(CStr::from_ptr(old_value), c"old");
            assert_eq!(CStr::from_ptr(name), c"X-First");

            assert_eq!(
                HCHttpCallRequestSetRequestBodyString(call, c"text body".as_ptr()),
                S_OK
            );
            let (mut old_body, mut old_size) = (ptr::null(), 0);
            assert_eq!(
                HCHttpCallRequestGetRequestBodyBytes(call, &mut old_body, &mut old_size),
                S_OK
            );
            let body = [0, 10, 0, 255];
            assert_eq!(
                HCHttpCallRequestSetRequestBodyBytes(call, body.as_ptr(), body.len() as u32),
                S_OK
            );
            assert_eq!(
                std::slice::from_raw_parts(old_body, old_size as usize),
                b"text body"
            );
            assert_eq!(
                HCHttpCallRequestSetRequestBodyBytes(call, ptr::null(), 1),
                E_INVALIDARG
            );

            assert_eq!(HCHttpCallCreate(&mut clone), S_OK);
            let (mut method, mut url) = (ptr::null(), ptr::null());
            assert_eq!(HCHttpCallRequestGetUrl(call, &mut method, &mut url), S_OK);
            assert_eq!(HCHttpCallRequestSetUrl(clone, method, url), S_OK);

            assert_eq!(HCHttpCallRequestGetRetryAllowed(call, &mut retry), S_OK);
            assert_eq!(HCHttpCallRequestSetRetryAllowed(clone, retry), S_OK);
            assert_eq!(HCHttpCallRequestGetRetryAllowed(clone, &mut retry), S_OK);
            assert!(retry);
            for (get, set, default, value) in [
                (
                    HCHttpCallRequestGetRetryDelay
                        as unsafe extern "system" fn(Handle, *mut u32) -> HRESULT,
                    HCHttpCallRequestSetRetryDelay
                        as unsafe extern "system" fn(Handle, u32) -> HRESULT,
                    2,
                    5,
                ),
                (
                    HCHttpCallRequestGetTimeout,
                    HCHttpCallRequestSetTimeout,
                    30,
                    60,
                ),
                (
                    HCHttpCallRequestGetTimeoutWindow,
                    HCHttpCallRequestSetTimeoutWindow,
                    20,
                    25,
                ),
            ] {
                let mut current = 0;
                assert_eq!(get(global, &mut current), S_OK);
                assert_eq!(current, default);
                assert_eq!(set(global, value), S_OK);
                assert_eq!(get(call, &mut current), S_OK);
                assert_eq!(current, default);
                assert_eq!(get(global, &mut current), S_OK);
                assert_eq!(current, value);
                assert_eq!(set(call, value + 1), S_OK);
                assert_eq!(get(call, &mut current), S_OK);
                assert_eq!(set(clone, current), S_OK);
                assert_eq!(get(clone, &mut current), S_OK);
                assert_eq!(current, value + 1);
            }
            let mut cache_id = u32::MAX;
            assert_eq!(
                HCHttpCallRequestGetRetryCacheId(global, &mut cache_id),
                E_INVALIDARG
            );
            assert_eq!(HCHttpCallRequestSetRetryCacheId(global, 5), E_INVALIDARG);
            assert_eq!(HCHttpCallRequestGetRetryCacheId(call, &mut cache_id), S_OK);
            assert_eq!(cache_id, 0);
            assert_eq!(HCHttpCallRequestSetRetryCacheId(clone, cache_id), S_OK);

            let mut count = 0;
            assert_eq!(HCHttpCallRequestGetNumHeaders(call, &mut count), S_OK);
            assert_eq!(count, 2);
            for i in 0..count {
                let mut value = ptr::null();
                assert_eq!(
                    HCHttpCallRequestGetHeaderAtIndex(call, i, &mut name, &mut value),
                    S_OK
                );
                assert_eq!(HCHttpCallRequestSetHeader(clone, name, value, true), S_OK);
            }
            let (mut bytes, mut size) = (ptr::null(), 0);
            assert_eq!(
                HCHttpCallRequestGetRequestBodyBytes(call, &mut bytes, &mut size),
                S_OK
            );
            assert_eq!(
                HCHttpCallRequestSetRequestBodyBytes(clone, bytes, size),
                S_OK
            );

            assert_eq!(HCHttpCallDuplicateHandle(clone), clone);
            assert_eq!(HCHttpCallCloseHandle(clone), S_OK);
            assert_eq!(HCHttpCallCloseHandle(call), S_OK);
            assert_eq!(HCHttpCallRequestGetUrl(clone, &mut method, &mut url), S_OK);
            assert_eq!(CStr::from_ptr(method), c"POST");
            assert_eq!(CStr::from_ptr(url), c"http://second.invalid");
            assert_eq!(HCHttpCallRequestGetRetryCacheId(clone, &mut cache_id), S_OK);
            assert_eq!(cache_id, 0);
            let mut value = ptr::null();
            assert_eq!(
                HCHttpCallRequestGetHeaderAtIndex(clone, 0, &mut name, &mut value),
                S_OK
            );
            assert_eq!(CStr::from_ptr(name), c"X-First");
            assert_eq!(CStr::from_ptr(value), c"new");
            assert_eq!(
                HCHttpCallRequestGetHeaderAtIndex(clone, 1, &mut name, &mut value),
                S_OK
            );
            assert_eq!(CStr::from_ptr(name), c"Accept");
            assert_eq!(CStr::from_ptr(value), c"text/plain");
            assert_eq!(
                HCHttpCallRequestGetHeaderAtIndex(clone, 2, &mut name, &mut value),
                E_INVALIDARG
            );
            assert!(name.is_null() && value.is_null());
            assert_eq!(
                HCHttpCallRequestGetRequestBodyBytes(clone, &mut bytes, &mut size),
                S_OK
            );
            assert_eq!(std::slice::from_raw_parts(bytes, size as usize), body);
            assert_eq!(
                HCHttpCallRequestSetRequestBodyBytes(clone, ptr::null(), 0),
                S_OK
            );
            assert_eq!(
                HCHttpCallRequestGetRequestBodyBytes(clone, &mut bytes, &mut size),
                S_OK
            );
            assert!(bytes.is_null());
            assert_eq!(size, 0);
            assert_eq!(HCHttpCallCloseHandle(clone), S_OK);
            assert_eq!(HCHttpCallCloseHandle(clone), E_INVALIDARG);
            assert!(HCHttpCallDuplicateHandle(clone).is_null());
        }
        cleanup(&queue, S_OK);
    }

    #[test]
    fn perform_queues_title_callback_after_caller_retains_owner() {
        let _guard = lock(&SERIAL);
        let queue = TestQueue::new(IMMEDIATE, MANUAL);
        let mut probe = Probe::default();
        let mut call = ptr::null_mut();
        unsafe {
            let mut block = queue.block(&probe);
            assert_eq!(
                HCHttpCallPerformAsync(ptr::null_mut(), &mut block),
                E_INVALIDARG
            );
            assert_eq!(
                HCHttpCallPerformAsync(ptr::dangling_mut(), &mut block),
                E_HC_NOT_INITIALISED
            );
            assert_eq!(HCInitialize(ptr::null_mut()), S_OK);
            assert_eq!(
                HCHttpCallPerformAsync(ptr::dangling_mut(), &mut block),
                E_INVALIDARG
            );
            assert_eq!(HCHttpCallCreate(&mut call), S_OK);
            assert_eq!(HCHttpCallPerformAsync(call, ptr::null_mut()), E_INVALIDARG);
            probe.handle = call.addr();
            probe.refs.store(1, Ordering::Relaxed);
            let mut block = queue.block(&probe);
            assert_eq!(HCHttpCallPerformAsync(call, &mut block), S_OK); // 562fbda
            probe.refs.fetch_add(1, Ordering::Relaxed); // 562fbe8
            assert_eq!(
                HCHttpCallPerformAsync(call, &mut block),
                E_HC_PERFORM_ALREADY_CALLED
            );
            assert_eq!(
                HCHttpCallRequestSetTimeout(call, 1),
                E_HC_PERFORM_ALREADY_CALLED
            );
            assert_eq!(HCHttpCallCloseHandle(call), S_OK);
            assert_eq!(XAsyncGetStatus(&mut block, true), S_OK);
            let mut result_bytes = usize::MAX;
            assert_eq!(XAsyncGetResultSize(&mut block, &mut result_bytes), S_OK);
            assert_eq!(result_bytes, 0);
            assert_eq!(probe.callbacks.load(Ordering::Acquire), 0);
            assert_eq!(probe.refs.load(Ordering::Relaxed), 2);

            let mut status = u32::MAX;
            let mut count = u32::MAX;
            let mut used = usize::MAX;
            let mut size = usize::MAX;
            let mut text = ptr::null();
            let mut message = ptr::null();
            assert_eq!(HCHttpCallResponseGetStatusCode(call, &mut status), S_OK);
            assert_eq!(HCHttpCallResponseGetNumHeaders(call, &mut count), S_OK);
            assert_eq!(
                HCHttpCallResponseGetResponseBodyBytesSize(call, &mut size),
                S_OK
            );
            assert_eq!(
                HCHttpCallResponseGetResponseBodyBytes(call, 0, ptr::null_mut(), &mut used),
                S_OK
            );
            assert_eq!((status, count, size, used), (0, 0, 0, 0));
            assert_eq!(HCHttpCallResponseGetResponseString(call, &mut text), S_OK);
            assert_eq!(CStr::from_ptr(text), c"");
            assert_eq!(
                HCHttpCallResponseGetPlatformNetworkErrorMessage(call, &mut message),
                S_OK
            );
            assert_eq!(
                CStr::from_ptr(message),
                c"Network unavailable (offline mode)"
            );
            assert_eq!(
                HCHttpCallResponseGetHeader(call, c"missing".as_ptr(), &mut text),
                S_OK
            );
            assert!(text.is_null());
            assert_eq!(
                HCHttpCallResponseGetHeaderAtIndex(call, 0, &mut message, &mut text),
                E_INVALIDARG
            );
            assert!(message.is_null() && text.is_null());
            queue.dispatch(); // callback at 5630770, owner Release at 56307d7
            assert_eq!(probe.callbacks.load(Ordering::Acquire), 1);
            assert_eq!(probe.refs.load(Ordering::Relaxed), 1);
            assert_eq!(probe.network.load(Ordering::Relaxed), E_HC_NO_NETWORK);
            assert_eq!(probe.platform.load(Ordering::Relaxed), PLATFORM_OFFLINE);
            assert!(!XTaskQueueDispatch(queue.0, COMPLETION, 0));
            assert!(HCHttpCallDuplicateHandle(call).is_null());
        }
        // An Immediate completion port must also stay off the initiating
        // stack. The manual-port sequence above separately pins AddRef/Release.
        extern "system" fn report_thread(block: *mut AsyncBlock) {
            type Sender = std::sync::mpsc::Sender<(std::thread::ThreadId, HRESULT)>;
            let sender = unsafe { &*(*block).context.cast::<Sender>() };
            let _ = sender.send((std::thread::current().id(), XAsyncGetStatus(block, false)));
        }
        let immediate = TestQueue::new(IMMEDIATE, IMMEDIATE);
        let (send, receive) = std::sync::mpsc::channel::<(std::thread::ThreadId, HRESULT)>();
        let mut block = AsyncBlock {
            queue: immediate.0,
            context: ptr::from_ref(&send).cast_mut().cast(),
            callback: Some(report_thread),
            internal: [0; 4],
        };
        assert_eq!(unsafe { HCHttpCallCreate(&mut call) }, S_OK);
        assert_eq!(unsafe { HCHttpCallPerformAsync(call, &mut block) }, S_OK);
        let (thread, status) = receive
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        assert_ne!(thread, std::thread::current().id());
        assert_eq!(status, S_OK);
        assert_eq!(
            XTaskQueueTerminate(immediate.0, true, ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(unsafe { HCHttpCallCloseHandle(call) }, S_OK);
        cleanup(&queue, S_OK);
    }

    #[test]
    fn cancel_block_reuse_teardown_and_final_cleanup_complete_once() {
        let _guard = lock(&SERIAL);
        let manual = TestQueue::new(MANUAL, MANUAL);
        let cleanup_queue = TestQueue::new(IMMEDIATE, MANUAL);
        let probe = Probe::default();
        let mut block = manual.block(&probe);
        unsafe {
            assert_eq!(HCInitialize(ptr::null_mut()), S_OK);
            let (mut first, mut second) = (ptr::null_mut(), ptr::null_mut());
            assert_eq!(HCHttpCallCreate(&mut first), S_OK);
            assert_eq!(HCHttpCallCreate(&mut second), S_OK);
            assert_eq!(HCHttpCallPerformAsync(first, &mut block), S_OK);
            assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
            assert_eq!(HCHttpCallPerformAsync(second, &mut block), E_INVALIDARG);
            assert_eq!(HCCleanupAsync(&mut block), E_INVALIDARG);
            XAsyncCancel(&mut block);
            assert_eq!(XAsyncGetStatus(&mut block, true), E_ABORT);
            manual.dispatch();
            assert_eq!(probe.callbacks.load(Ordering::Acquire), 1);
            assert_eq!(probe.status.load(Ordering::Relaxed), E_ABORT);

            assert_eq!(HCHttpCallPerformAsync(second, &mut block), S_OK);
            cleanup(&cleanup_queue, S_OK);
            manual.dispatch();
            assert_eq!(probe.callbacks.load(Ordering::Acquire), 2);
            assert_eq!(probe.status.load(Ordering::Relaxed), E_ABORT);
            assert_eq!(
                XTaskQueueTerminate(manual.0, true, ptr::null_mut(), None),
                S_OK
            );
            assert_eq!(probe.callbacks.load(Ordering::Acquire), 2);
            assert_eq!(HCHttpCallCloseHandle(first), S_OK);
            assert_eq!(HCHttpCallCloseHandle(second), S_OK);

            assert_eq!(HCInitialize(ptr::null_mut()), S_OK);
            assert_eq!(HCHttpCallCreate(&mut first), S_OK);
            assert_eq!(HCHttpCallPerformAsync(first, &mut block), E_ABORT);
            let terminating = TestQueue::new(MANUAL, MANUAL);
            let mut terminated = terminating.block(&probe);
            assert_eq!(HCHttpCallPerformAsync(first, &mut terminated), S_OK);
            assert_eq!(
                XTaskQueueTerminate(terminating.0, true, ptr::null_mut(), None),
                S_OK
            );
            assert_eq!(XAsyncGetStatus(&mut terminated, true), E_ABORT);
            assert_eq!(probe.callbacks.load(Ordering::Acquire), 3);
            assert_eq!(HCHttpCallCloseHandle(first), S_OK);
        }
        cleanup(&cleanup_queue, S_OK);
    }
}
