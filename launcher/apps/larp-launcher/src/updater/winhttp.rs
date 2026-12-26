use super::{CancelToken, ResponseHead, ResponseSink, STREAM_CHUNK_BYTES};
use anyhow::{Context, Result, bail, ensure};
use std::{
    ffi::c_void,
    ptr::{null, null_mut},
    sync::{
        OnceLock,
        mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    },
    time::{Duration, Instant},
};
use windows::{
    Win32::{
        Foundation::{GetLastError, HMODULE},
        System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW},
    },
    core::{PCSTR, w},
};

type HInternet = *mut c_void;
type StatusCallback = unsafe extern "system" fn(HInternet, usize, u32, *mut c_void, u32);

const ACCESS_TYPE_AUTOMATIC_PROXY: u32 = 4;
const FLAG_ASYNC: u32 = 0x1000_0000;
const FLAG_SECURE: u32 = 0x0080_0000;
const OPTION_CONTEXT_VALUE: u32 = 45;
const QUERY_CONTENT_LENGTH: u32 = 5;
const QUERY_STATUS_CODE: u32 = 19;
const QUERY_CONTENT_RANGE: u32 = 53;
const STATUS_HANDLE_CLOSING: u32 = 0x0000_0800;
const STATUS_HEADERS_AVAILABLE: u32 = 0x0002_0000;
const STATUS_DATA_AVAILABLE: u32 = 0x0004_0000;
const STATUS_READ_COMPLETE: u32 = 0x0008_0000;
const STATUS_REQUEST_ERROR: u32 = 0x0020_0000;
const STATUS_SEND_COMPLETE: u32 = 0x0040_0000;
const WATCHED_STATUSES: u32 = STATUS_HANDLE_CLOSING
    | STATUS_HEADERS_AVAILABLE
    | STATUS_DATA_AVAILABLE
    | STATUS_READ_COMPLETE
    | STATUS_REQUEST_ERROR
    | STATUS_SEND_COMPLETE;
const INVALID_CALLBACK: usize = usize::MAX;
const CANCEL_POLL: Duration = Duration::from_millis(50);
const CLOSE_WAIT: Duration = Duration::from_secs(1);

#[repr(C)]
struct UrlComponents {
    size: u32,
    scheme: *mut u16,
    scheme_length: u32,
    scheme_id: i32,
    host: *mut u16,
    host_length: u32,
    port: u16,
    user: *mut u16,
    user_length: u32,
    password: *mut u16,
    password_length: u32,
    path: *mut u16,
    path_length: u32,
    extra: *mut u16,
    extra_length: u32,
}

#[repr(C)]
struct AsyncResult {
    call: usize,
    error: u32,
}

macro_rules! winhttp_api {
    ($($field:ident = $symbol:literal: fn($($arg:ty),*) -> $ret:ty;)*) => {
        struct Api {
            $($field: unsafe extern "system" fn($($arg),*) -> $ret,)*
        }

        impl Api {
            unsafe fn load(module: HMODULE) -> Result<Self> {
                Ok(Self {
                    $($field: unsafe {
                        std::mem::transmute::<
                            unsafe extern "system" fn() -> isize,
                            unsafe extern "system" fn($($arg),*) -> $ret,
                        >(
                            GetProcAddress(module, PCSTR(concat!($symbol, "\0").as_ptr()))
                                .context(concat!("Missing WinHTTP symbol ", $symbol))?,
                        )
                    },)*
                })
            }
        }
    };
}

winhttp_api! {
    open = "WinHttpOpen": fn(*const u16, u32, *const u16, *const u16, u32) -> HInternet;
    set_timeouts = "WinHttpSetTimeouts": fn(HInternet, i32, i32, i32, i32) -> i32;
    set_option = "WinHttpSetOption": fn(HInternet, u32, *const c_void, u32) -> i32;
    set_callback = "WinHttpSetStatusCallback": fn(HInternet, StatusCallback, u32, usize) -> usize;
    connect = "WinHttpConnect": fn(HInternet, *const u16, u16, u32) -> HInternet;
    open_request = "WinHttpOpenRequest": fn(
        HInternet, *const u16, *const u16, *const u16, *const u16, *const *const u16, u32
    ) -> HInternet;
    send = "WinHttpSendRequest": fn(
        HInternet, *const u16, u32, *const c_void, u32, u32, usize
    ) -> i32;
    receive = "WinHttpReceiveResponse": fn(HInternet, *mut c_void) -> i32;
    query_headers = "WinHttpQueryHeaders": fn(
        HInternet, u32, *const u16, *mut c_void, *mut u32, *mut u32
    ) -> i32;
    query_data = "WinHttpQueryDataAvailable": fn(HInternet, *mut u32) -> i32;
    read_data = "WinHttpReadData": fn(HInternet, *mut c_void, u32, *mut u32) -> i32;
    close = "WinHttpCloseHandle": fn(HInternet) -> i32;
    crack_url = "WinHttpCrackUrl": fn(*const u16, u32, u32, *mut UrlComponents) -> i32;
}

fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let load = || unsafe {
            let module = LoadLibraryExW(w!("winhttp.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
                .context("Failed to load winhttp.dll")?;
            Api::load(module)
        };
        load().map_err(|error| format!("{error:#}"))
    })
    .as_ref()
    .map_err(|error| anyhow::anyhow!("{error}"))
}

fn succeeded(result: i32, step: &str) -> Result<()> {
    let error = unsafe { GetLastError() }.0;
    ensure!(result != 0, "{step} failed (error {error})");
    Ok(())
}

pub(super) struct Target {
    host: Vec<u16>,
    path: Vec<u16>,
    port: u16,
    secure: bool,
    name: String,
}

impl Target {
    pub(super) fn parse(url: &str) -> Result<Self> {
        let api = api()?;
        let secure = url.starts_with("https://");
        let url: Vec<u16> = url.encode_utf16().chain(Some(0)).collect();
        let (mut host, mut path, mut extra) = (vec![0; 512], vec![0; 4096], vec![0; 4096]);
        let mut parts = UrlComponents {
            size: size_of::<UrlComponents>() as u32,
            scheme: null_mut(),
            scheme_length: 0,
            scheme_id: 0,
            host: host.as_mut_ptr(),
            host_length: host.len() as u32,
            port: 0,
            user: null_mut(),
            user_length: 0,
            password: null_mut(),
            password_length: 0,
            path: path.as_mut_ptr(),
            path_length: path.len() as u32,
            extra: extra.as_mut_ptr(),
            extra_length: extra.len() as u32,
        };
        succeeded(
            unsafe { (api.crack_url)(url.as_ptr(), 0, 0, &mut parts) },
            "WinHttpCrackUrl",
        )?;
        host.truncate(parts.host_length as usize);
        path.truncate(parts.path_length as usize);
        path.extend_from_slice(&extra[..parts.extra_length as usize]);
        if path.is_empty() {
            path.push(b'/'.into());
        }
        let name = String::from_utf16_lossy(&host);
        host.push(0);
        path.push(0);
        let port = match parts.port {
            0 if secure => 443,
            0 => 80,
            port => port,
        };
        Ok(Self {
            host,
            path,
            port,
            secure,
            name,
        })
    }
}

pub(super) struct Timeouts {
    pub(super) resolve_ms: i32,
    pub(super) connect_ms: i32,
    pub(super) send_ms: i32,
    pub(super) receive_ms: i32,
}

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Sent,
    Headers,
    Available(u32),
    Read(u32),
    Failed(u32),
    Closed,
}

unsafe extern "system" fn on_status(
    _handle: HInternet,
    context: usize,
    status: u32,
    info: *mut c_void,
    info_length: u32,
) {
    if context == 0 {
        return;
    }
    let event = match status {
        STATUS_SEND_COMPLETE => Event::Sent,
        STATUS_HEADERS_AVAILABLE => Event::Headers,
        STATUS_DATA_AVAILABLE => Event::Available(unsafe { info.cast::<u32>().read_unaligned() }),
        STATUS_READ_COMPLETE => Event::Read(info_length),
        STATUS_REQUEST_ERROR => {
            Event::Failed(unsafe { info.cast::<AsyncResult>().read_unaligned() }.error)
        }
        STATUS_HANDLE_CLOSING => Event::Closed,
        _ => return,
    };
    let events = unsafe { &*(context as *const Sender<Event>) };
    let _ = events.send(event);
}

struct Handle(HInternet, &'static Api);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { (self.1.close)(self.0) };
    }
}

struct Shared {
    events: *mut Sender<Event>,
    chunk: *mut [u8],
    headers: *mut [u16],
}

unsafe impl Send for Shared {}

impl Shared {
    fn new(events: Sender<Event>, headers: Vec<u16>) -> Self {
        Self {
            events: Box::into_raw(Box::new(events)),
            chunk: Box::into_raw(vec![0; STREAM_CHUNK_BYTES].into_boxed_slice()),
            headers: Box::into_raw(headers.into_boxed_slice()),
        }
    }

    unsafe fn free(self) {
        unsafe {
            drop(Box::from_raw(self.events));
            drop(Box::from_raw(self.chunk));
            drop(Box::from_raw(self.headers));
        }
    }
}

struct Closing {
    shared: Shared,
    received: Receiver<Event>,
}

impl Closing {
    fn finish(self, limit: Duration) -> Option<Self> {
        let deadline = Instant::now() + limit;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.received.recv_timeout(left) {
                Ok(Event::Closed) => {
                    unsafe { self.shared.free() };
                    return None;
                }
                Ok(_) => {}
                Err(_) => return Some(self),
            }
        }
    }

    fn finish_in_background(self) {
        let mut closing = Some(self);
        let _ = std::thread::Builder::new().spawn(move || {
            while let Some(waiting) = closing.take() {
                closing = waiting.finish(Duration::from_secs(60));
            }
        });
    }
}

struct Request {
    handle: HInternet,
    api: &'static Api,
    closing: Option<Closing>,
}

impl Request {
    fn open(connection: &Handle, target: &Target, headers: &[(&str, &str)]) -> Result<Self> {
        let api = connection.1;
        let verb: Vec<u16> = "GET\0".encode_utf16().collect();
        let handle = unsafe {
            (api.open_request)(
                connection.0,
                verb.as_ptr(),
                target.path.as_ptr(),
                null(),
                null(),
                null(),
                if target.secure { FLAG_SECURE } else { 0 },
            )
        };
        succeeded(i32::from(!handle.is_null()), "WinHttpOpenRequest")?;
        let unwatched = Handle(handle, api);
        let headers: String = headers
            .iter()
            .map(|(name, value)| format!("{name}: {value}\r\n"))
            .collect();
        let (events, received) = channel();
        let shared = Shared::new(events, headers.encode_utf16().collect());
        let context = shared.events as usize;
        let watched = unsafe {
            succeeded(
                (api.set_option)(
                    handle,
                    OPTION_CONTEXT_VALUE,
                    (&raw const context).cast(),
                    size_of::<usize>() as u32,
                ),
                "WinHttpSetOption",
            )
            .and_then(|()| {
                let previous = (api.set_callback)(handle, on_status, WATCHED_STATUSES, 0);
                succeeded(
                    i32::from(previous != INVALID_CALLBACK),
                    "WinHttpSetStatusCallback",
                )
            })
        };
        if let Err(error) = watched {
            drop(unwatched);
            unsafe { shared.free() };
            return Err(error);
        }
        std::mem::forget(unwatched);
        Ok(Self {
            handle,
            api,
            closing: Some(Closing { shared, received }),
        })
    }

    fn exchange(&self) -> &Closing {
        self.closing.as_ref().expect("the request is open")
    }

    fn wait(&self, step: &str, cancel: &CancelToken) -> Result<Event> {
        loop {
            cancel.check()?;
            match self.exchange().received.recv_timeout(CANCEL_POLL) {
                Ok(Event::Failed(error)) => bail!("{step} failed (error {error})"),
                Ok(Event::Closed) | Err(RecvTimeoutError::Disconnected) => {
                    bail!("{step} was interrupted")
                }
                Ok(event) => return Ok(event),
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }

    fn send(&self, cancel: &CancelToken) -> Result<()> {
        let shared = &self.exchange().shared;
        let headers = shared.headers;
        let length = headers.len() as u32;
        let start = if length == 0 {
            null()
        } else {
            headers.cast::<u16>().cast_const()
        };
        let context = shared.events as usize;
        succeeded(
            unsafe { (self.api.send)(self.handle, start, length, null(), 0, 0, context) },
            "WinHttpSendRequest",
        )?;
        let event = self.wait("WinHttpSendRequest", cancel)?;
        ensure!(event == Event::Sent, "Unexpected WinHTTP event {event:?}");
        succeeded(
            unsafe { (self.api.receive)(self.handle, null_mut()) },
            "WinHttpReceiveResponse",
        )?;
        let event = self.wait("WinHttpReceiveResponse", cancel)?;
        ensure!(
            event == Event::Headers,
            "Unexpected WinHTTP event {event:?}"
        );
        Ok(())
    }

    fn header(&self, query: u32) -> Option<String> {
        let mut text = [0u16; 128];
        let mut bytes = size_of_val(&text) as u32;
        let found = unsafe {
            (self.api.query_headers)(
                self.handle,
                query,
                null(),
                text.as_mut_ptr().cast(),
                &mut bytes,
                null_mut(),
            )
        } != 0;
        found.then(|| {
            let units = bytes as usize / size_of::<u16>();
            String::from_utf16_lossy(&text[..units]).trim().to_owned()
        })
    }

    fn head(&self) -> Result<ResponseHead> {
        Ok(ResponseHead {
            status: self
                .header(QUERY_STATUS_CODE)
                .and_then(|status| status.parse().ok())
                .context("The response has no status")?,
            content_length: self
                .header(QUERY_CONTENT_LENGTH)
                .and_then(|length| length.parse().ok()),
            content_range: self.header(QUERY_CONTENT_RANGE),
        })
    }

    fn body(&self, sink: &mut dyn ResponseSink, cancel: &CancelToken) -> Result<()> {
        loop {
            succeeded(
                unsafe { (self.api.query_data)(self.handle, null_mut()) },
                "WinHttpQueryDataAvailable",
            )?;
            let available = match self.wait("WinHttpQueryDataAvailable", cancel)? {
                Event::Available(0) => return Ok(()),
                Event::Available(available) => available,
                event => bail!("Unexpected WinHTTP event {event:?}"),
            };
            let chunk = self.exchange().shared.chunk;
            let wanted = available.min(chunk.len() as u32);
            succeeded(
                unsafe {
                    (self.api.read_data)(self.handle, chunk.cast::<c_void>(), wanted, null_mut())
                },
                "WinHttpReadData",
            )?;
            match self.wait("WinHttpReadData", cancel)? {
                Event::Read(0) => return Ok(()),
                Event::Read(got) => {
                    ensure!(got <= wanted, "WinHttpReadData returned too much data");
                    let bytes =
                        unsafe { std::slice::from_raw_parts(chunk.cast::<u8>(), got as usize) };
                    sink.chunk(bytes)?;
                }
                event => bail!("Unexpected WinHTTP event {event:?}"),
            }
        }
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        let closed = unsafe { (self.api.close)(self.handle) } != 0;
        if closed
            && let Some(still_open) = self
                .closing
                .take()
                .and_then(|closing| closing.finish(CLOSE_WAIT))
        {
            still_open.finish_in_background();
        }
    }
}

pub(super) fn stream(
    target: &Target,
    timeouts: &Timeouts,
    headers: &[(&str, &str)],
    sink: &mut dyn ResponseSink,
    cancel: &CancelToken,
) -> Result<()> {
    cancel.check()?;
    let api = api()?;
    let agent = format!("LMB-Launcher/{}\0", env!("CARGO_PKG_VERSION"));
    let agent: Vec<u16> = agent.encode_utf16().collect();
    let session = unsafe {
        (api.open)(
            agent.as_ptr(),
            ACCESS_TYPE_AUTOMATIC_PROXY,
            null(),
            null(),
            FLAG_ASYNC,
        )
    };
    succeeded(i32::from(!session.is_null()), "WinHttpOpen")?;
    let session = Handle(session, api);
    let _ = unsafe {
        (api.set_timeouts)(
            session.0,
            timeouts.resolve_ms,
            timeouts.connect_ms,
            timeouts.send_ms,
            timeouts.receive_ms,
        )
    };
    let connection = unsafe { (api.connect)(session.0, target.host.as_ptr(), target.port, 0) };
    succeeded(i32::from(!connection.is_null()), "WinHttpConnect")
        .with_context(|| format!("Cannot reach {}", target.name))?;
    let connection = Handle(connection, api);
    let request = Request::open(&connection, target, headers)?;
    request
        .send(cancel)
        .with_context(|| format!("No response from {}", target.name))?;
    sink.head(&request.head()?)
        .with_context(|| format!("Unexpected response from {}", target.name))?;
    request.body(sink, cancel)
}

#[cfg(test)]
#[path = "winhttp_tests.rs"]
mod tests;
