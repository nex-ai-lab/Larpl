//! Virtual drives over host folders: on the console, title storage is a
//! drive of its own, and titles build paths on that assumption.
//!
//! Every title import that takes a path is bound here. A path on a virtual
//! drive (`X:\..`, `X:/..`, `X:`, `\\?\X:\..`) is rewritten to the host
//! folder behind it and handed to the host's own function; any other path
//! goes to the host unchanged. A rewritten narrow path goes to the host's
//! wide twin, so host folders outside the ANSI code page work; never to our
//! wide wrapper, which would rewrite the host path a second time when its
//! drive letter is mounted too. Letters are chosen among those the host
//! does not use, so no host drive is hidden.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::{CStr, c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use windows_sys::Win32::Globalization::{CP_ACP, MultiByteToWideChar};
use windows_sys::Win32::Storage::FileSystem::GetLogicalDrives;

use crate::{HleExport, HleModule, hle_export};

mod opens;

/// The host's own function: what the import would have been bound to.
macro_rules! host {
    ($dll:literal, $name:literal: $ty:ty) => {{
        static ADDRESS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let address = *ADDRESS.get_or_init(|| {
            crate::host::function($dll, $name)
                .unwrap_or_else(|| panic!("the host lacks {}!{}", $dll, $name))
        });
        // SAFETY: the host exports this function with this signature.
        unsafe { std::mem::transmute::<usize, $ty>(address) }
    }};
}
pub(crate) use host;

/// Mounted drives: upper-case letter and host root (UTF-16, no trailing
/// separator, no NUL).
static DRIVES: Mutex<Vec<(u16, Vec<u16>)>> = Mutex::new(Vec::new());

fn drives() -> MutexGuard<'static, Vec<(u16, Vec<u16>)>> {
    DRIVES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Gives the host folder `root` a drive letter (the same one if it already
/// has one): the highest letter neither the host nor another mount uses.
pub fn mount(root: &Path) -> Option<char> {
    let wide = root_wide(root);
    let mut drives = drives();
    if let Some(&(letter, _)) = drives.iter().find(|(_, r)| *r == wide) {
        return char::from_u32(letter.into());
    }
    // SAFETY: no arguments.
    let host = unsafe { GetLogicalDrives() };
    let letter = (b'D'..=b'Z').rev().find(|&l| {
        host >> (l - b'A') & 1 == 0 && !drives.iter().any(|(m, _)| *m == u16::from(l))
    })?;
    tracing::debug!(drive = %char::from(letter), root = %root.display(), "virtual drive: mounted");
    drives.push((letter.into(), wide));
    Some(letter.into())
}

/// Gives the host folder `root` a drive letter the console fixes (titles
/// open their package as `G:\..` and temporary files as `T:\..`). A host
/// drive of that letter is hidden from the title.
pub fn mount_at(letter: char, root: &Path) {
    let letter = letter.to_ascii_uppercase();
    let Some(index) = u32::from(letter)
        .checked_sub(u32::from('A'))
        .filter(|i| *i < 26)
    else {
        return;
    };
    // SAFETY: no arguments.
    let hides_host_drive = unsafe { GetLogicalDrives() } >> index & 1 != 0;
    tracing::debug!(drive = %letter, root = %root.display(), hides_host_drive, "virtual drive: mounted");
    let mut drives = drives();
    drives.retain(|(l, _)| u32::from(*l) != u32::from(letter));
    drives.push((letter as u16, root_wide(root)));
}

/// `root` as UTF-16, absolute, without trailing separators (a drive root
/// keeps its own).
fn root_wide(root: &Path) -> Vec<u16> {
    let root = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
    let mut wide: Vec<u16> = root.as_os_str().encode_wide().collect();
    while wide.len() > 3 && wide.last().is_some_and(|c| SEPARATORS.contains(c)) {
        wide.pop();
    }
    wide
}

const SEPARATORS: [u16; 2] = [b'\\' as u16, b'/' as u16];
const VERBATIM: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];

/// Host paths from this length on take the `\\?\` form, which lifts the
/// host's MAX_PATH limit (248 characters for a directory, 260 for a file).
const LONG: usize = 248;

/// `root` and the title's `tail` as a `\\?\` path. That form turns off the
/// host's own clean-up, so `/` becomes `\` and `.` and `..` are resolved
/// here (`..` stops at the root).
fn verbatim(root: &[u16], tail: &[u16]) -> Vec<u16> {
    let backslash = u16::from(b'\\');
    let mut out = if root.starts_with(&VERBATIM) {
        root.to_vec()
    } else if let Some(unc) = root.strip_prefix(&[backslash; 2][..]) {
        let mut out = VERBATIM.to_vec();
        out.extend("UNC\\".encode_utf16());
        out.extend_from_slice(unc);
        out
    } else {
        [&VERBATIM[..], root].concat()
    };
    while out.last() == Some(&backslash) {
        out.pop();
    }
    push_tail(&mut out, tail);
    out
}

fn push_tail(out: &mut Vec<u16>, tail: &[u16]) {
    let backslash = u16::from(b'\\');
    let dot = u16::from(b'.');
    let mut parts: Vec<&[u16]> = Vec::new();
    for part in tail.split(|c| SEPARATORS.contains(c)) {
        match part {
            [] => {}
            [d] if *d == dot => {}
            [d, e] if [*d, *e] == [dot; 2] => drop(parts.pop()),
            _ => parts.push(part),
        }
    }
    for part in parts {
        out.push(backslash);
        out.extend_from_slice(part);
    }
}

/// The host path, NUL-terminated, for `path` (without its NUL) if it is on
/// a virtual drive.
pub(crate) fn translate(path: &[u16]) -> Option<Vec<u16>> {
    let (prefix, rest) = match path.strip_prefix(&VERBATIM[..]) {
        Some(rest) => (&VERBATIM[..], rest),
        None => (&[][..], path),
    };
    let &[letter, colon, ..] = rest else {
        return None;
    };
    if colon != u16::from(b':') {
        return None;
    }
    let letter = u8::try_from(letter).ok().filter(u8::is_ascii_alphabetic)?;
    let letter = u16::from(letter.to_ascii_uppercase());
    let drives = drives();
    let (_, root) = drives.iter().find(|(l, _)| *l == letter)?;
    let tail = &rest[2..];
    if prefix.is_empty() && root.len() + tail.len() >= LONG {
        let mut out = verbatim(root, tail);
        out.push(0);
        return Some(out);
    }
    let mut out = prefix.to_vec();
    out.extend_from_slice(root);
    push_tail(&mut out, tail);
    out.push(0);
    Some(out)
}

/// A title's wide path: the host path when it is on a virtual drive, else
/// the title's own pointer.
struct Wide(*const u16, Option<Vec<u16>>);

impl Wide {
    fn ptr(&self) -> *const u16 {
        self.1.as_ref().map_or(self.0, |p| p.as_ptr())
    }
}

fn wide(path: *const u16) -> Wide {
    if path.is_null() {
        return Wide(path, None);
    }
    const PATH_CAP: usize = 32_768;
    // SAFETY: the title passes a NUL-terminated path.
    let path_slice = unsafe {
        let len = (0..PATH_CAP).take_while(|&i| *path.add(i) != 0).count();
        if len == PATH_CAP {
            return Wide(path, None);
        }
        std::slice::from_raw_parts(path, len)
    };
    let host = translate(path_slice);
    trace(path_slice, host.as_deref());
    Wide(path, host)
}

/// Every title path at trace level, with the host path if rewritten.
fn trace(path: &[u16], host: Option<&[u16]>) {
    tracing::trace!(
        path = %String::from_utf16_lossy(path),
        host = host.map(|h| String::from_utf16_lossy(&h[..h.len() - 1])),
        "title path: passed to the host"
    );
}

/// A narrow path (ANSI code page, as the host decodes it) on a virtual
/// drive, as a wide host path.
fn narrow(path: *const c_char) -> Option<Vec<u16>> {
    if path.is_null() {
        return None;
    }
    // SAFETY: the title passes a NUL-terminated path.
    let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
    // The drive part is ASCII in every code page; decode only candidates.
    match bytes.strip_prefix(br"\\?\").unwrap_or(bytes) {
        [letter, b':', ..] if letter.is_ascii_alphabetic() => {}
        _ => {
            tracing::trace!(path = %String::from_utf8_lossy(bytes), "title path: passed to the host");
            return None;
        }
    }
    let len = i32::try_from(bytes.len()).ok()?;
    // SAFETY: sizing call, then a call with room for `n` units.
    let wide = unsafe {
        let n = MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), len, std::ptr::null_mut(), 0);
        let mut wide = vec![0u16; usize::try_from(n).ok()?];
        MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), len, wide.as_mut_ptr(), n);
        wide
    };
    let host = translate(&wide);
    trace(&wide, host.as_deref());
    host
}

/// An ASCII mode string (`"rb"`, `"w, ccs=UTF-8"`) for a wide CRT call.
fn widen(mode: *const c_char) -> Vec<u16> {
    if mode.is_null() {
        return vec![0];
    }
    // SAFETY: a NUL-terminated mode string.
    let bytes = unsafe { CStr::from_ptr(mode) }.to_bytes();
    bytes.iter().map(|&b| u16::from(b)).chain([0]).collect()
}

type Handle = *mut c_void;
type File = *mut c_void;

// kernel32 and its file API sets.

// The title's opens take their flags from `opens::flags_for`
// (`LARP_FILES_BUFFERED`); the `buffered` argument of the inner functions is
// that switch, kept apart so tests can open both ways in one process.

pub extern "system" fn CreateFileW(
    path: *const u16,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    create_file_w(
        path,
        access,
        share,
        security,
        disposition,
        flags,
        template,
        opens::buffered(),
    )
}

fn create_file_w(
    path: *const u16,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
    buffered: bool,
) -> Handle {
    let given = opens::flags_for(access, flags, buffered);
    opens::note(access, flags, given);
    let native = || open_w_as_given(path, access, share, security, disposition, given, template);
    extents::open(
        native,
        access,
        share,
        disposition,
        given,
        security.is_null() && template.is_null(),
    )
}

/// `CreateFileW` with the flags as given, never rewritten: for our own
/// opens (DirectStorage's), which are not the title's to buffer.
pub(crate) fn open_w_as_given(
    path: *const u16,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    let p = wide(path);
    host!("kernel32.dll", "CreateFileW": extern "system" fn(*const u16, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
        p.ptr(),
        access,
        share,
        security,
        disposition,
        flags,
        template,
    )
}

pub extern "system" fn CreateFileA(
    path: *const c_char,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    create_file_a(
        path,
        access,
        share,
        security,
        disposition,
        flags,
        template,
        opens::buffered(),
    )
}

fn create_file_a(
    path: *const c_char,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
    buffered: bool,
) -> Handle {
    let given = opens::flags_for(access, flags, buffered);
    opens::note(access, flags, given);
    let flags = given;
    let native = || match narrow(path) {
        Some(p) => {
            host!("kernel32.dll", "CreateFileW": extern "system" fn(*const u16, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
                p.as_ptr(),
                access,
                share,
                security,
                disposition,
                flags,
                template,
            )
        }
        None => {
            host!("kernel32.dll", "CreateFileA": extern "system" fn(*const c_char, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
                path,
                access,
                share,
                security,
                disposition,
                flags,
                template,
            )
        }
    };
    extents::open(
        native,
        access,
        share,
        disposition,
        given,
        security.is_null() && template.is_null(),
    )
}

/// Used by Bink.
pub extern "system" fn CreateFile2(
    path: *const u16,
    access: u32,
    share: u32,
    disposition: u32,
    params: *const c_void,
) -> Handle {
    create_file2(path, access, share, disposition, params, opens::buffered())
}

/// The flags are the params' `dwFileFlags` (none without params). Other
/// flags go in a copy of the params; the title's are left as they were.
fn create_file2(
    path: *const u16,
    access: u32,
    share: u32,
    disposition: u32,
    params: *const c_void,
    buffered: bool,
) -> Handle {
    use windows_sys::Win32::Storage::FileSystem::CREATEFILE2_EXTENDED_PARAMETERS;
    const SIZE: usize = size_of::<CREATEFILE2_EXTENDED_PARAMETERS>();
    // SAFETY: the title's params begin with their size. Only params of the
    // size we know are copied (a copy of others would lose or invent bytes).
    let whole =
        !params.is_null() && unsafe { params.cast::<u32>().read_unaligned() } as usize == SIZE;
    let mut own = None;
    let mut ordinary = params.is_null();
    let mut effective = 0;
    if whole {
        // SAFETY: the title's params, a struct of this layout and size.
        let mut copy = unsafe {
            params
                .cast::<CREATEFILE2_EXTENDED_PARAMETERS>()
                .read_unaligned()
        };
        let flags = copy.dwFileFlags;
        let given = opens::flags_for(access, flags, buffered);
        opens::note(access, flags, given);
        effective = given | copy.dwFileAttributes;
        ordinary = copy.lpSecurityAttributes.is_null()
            && copy.hTemplateFile.is_null()
            && copy.dwSecurityQosFlags == 0;
        if given != flags {
            copy.dwFileFlags = given;
            own = Some(copy);
        }
    }
    let params = own
        .as_ref()
        .map_or(params, |c| std::ptr::from_ref(c).cast());
    let p = wide(path);
    let native = || {
        host!("kernel32.dll", "CreateFile2": extern "system" fn(*const u16, u32, u32, u32, *const c_void) -> Handle)(
            p.ptr(),
            access,
            share,
            disposition,
            params,
        )
    };
    extents::open(native, access, share, disposition, effective, ordinary)
}

pub extern "system" fn DeleteFileA(path: *const c_char) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("kernel32.dll", "DeleteFileW": extern "system" fn(*const u16) -> i32)(p.as_ptr())
        }
        None => {
            host!("kernel32.dll", "DeleteFileA": extern "system" fn(*const c_char) -> i32)(path)
        }
    }
}

pub extern "system" fn DeleteFileW(path: *const u16) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "DeleteFileW": extern "system" fn(*const u16) -> i32)(p.ptr())
}

pub extern "system" fn RemoveDirectoryW(path: *const u16) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "RemoveDirectoryW": extern "system" fn(*const u16) -> i32)(p.ptr())
}

pub extern "system" fn SetFileAttributesW(path: *const u16, attributes: u32) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "SetFileAttributesW": extern "system" fn(*const u16, u32) -> i32)(
        p.ptr(),
        attributes,
    )
}

pub extern "system" fn GetFileAttributesA(path: *const c_char) -> u32 {
    match narrow(path) {
        Some(p) => {
            host!("kernel32.dll", "GetFileAttributesW": extern "system" fn(*const u16) -> u32)(
                p.as_ptr(),
            )
        }
        None => {
            host!("kernel32.dll", "GetFileAttributesA": extern "system" fn(*const c_char) -> u32)(
                path,
            )
        }
    }
}

pub extern "system" fn CreateDirectoryW(path: *const u16, security: *const c_void) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "CreateDirectoryW": extern "system" fn(*const u16, *const c_void) -> i32)(
        p.ptr(),
        security,
    )
}

pub extern "system" fn GetFileAttributesExW(
    path: *const u16,
    level: i32,
    info: *mut c_void,
) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "GetFileAttributesExW": extern "system" fn(*const u16, i32, *mut c_void) -> i32)(
        p.ptr(),
        level,
        info,
    )
}

pub extern "system" fn GetFileAttributesW(path: *const u16) -> u32 {
    let p = wide(path);
    host!("kernel32.dll", "GetFileAttributesW": extern "system" fn(*const u16) -> u32)(p.ptr())
}

pub extern "system" fn GetDiskFreeSpaceExW(
    path: *const u16,
    available: *mut u64,
    total: *mut u64,
    free: *mut u64,
) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "GetDiskFreeSpaceExW": extern "system" fn(*const u16, *mut u64, *mut u64, *mut u64) -> i32)(
        p.ptr(),
        available,
        total,
        free,
    )
}

/// Wants a volume root: a virtual drive answers for the host volume its
/// folder is on.
pub extern "system" fn GetDiskFreeSpaceW(
    root: *const u16,
    sectors_per_cluster: *mut u32,
    bytes_per_sector: *mut u32,
    free_clusters: *mut u32,
    clusters: *mut u32,
) -> i32 {
    let mut p = wide(root);
    if let Some(host) = &mut p.1
        && let [letter, colon, sep, ..] = host[..]
        && colon == u16::from(b':')
        && SEPARATORS.contains(&sep)
    {
        *host = vec![letter, colon, sep, 0];
    }
    host!("kernel32.dll", "GetDiskFreeSpaceW": extern "system" fn(*const u16, *mut u32, *mut u32, *mut u32, *mut u32) -> i32)(
        p.ptr(),
        sectors_per_cluster,
        bytes_per_sector,
        free_clusters,
        clusters,
    )
}

pub extern "system" fn FindFirstFileW(path: *const u16, data: *mut c_void) -> Handle {
    let p = wide(path);
    host!("kernel32.dll", "FindFirstFileW": extern "system" fn(*const u16, *mut c_void) -> Handle)(
        p.ptr(),
        data,
    )
}

pub extern "system" fn FindFirstFileExW(
    path: *const u16,
    level: i32,
    data: *mut c_void,
    search: i32,
    filter: *mut c_void,
    flags: u32,
) -> Handle {
    let p = wide(path);
    host!("kernel32.dll", "FindFirstFileExW": extern "system" fn(*const u16, i32, *mut c_void, i32, *mut c_void, u32) -> Handle)(
        p.ptr(),
        level,
        data,
        search,
        filter,
        flags,
    )
}

pub extern "system" fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32 {
    let (from, to) = (wide(from), wide(to));
    host!("kernel32.dll", "MoveFileExW": extern "system" fn(*const u16, *const u16, u32) -> i32)(
        from.ptr(),
        to.ptr(),
        flags,
    )
}

pub extern "system" fn SetCurrentDirectoryA(path: *const c_char) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("kernel32.dll", "SetCurrentDirectoryW": extern "system" fn(*const u16) -> i32)(
                p.as_ptr(),
            )
        }
        None => {
            host!("kernel32.dll", "SetCurrentDirectoryA": extern "system" fn(*const c_char) -> i32)(
                path,
            )
        }
    }
}

// The C runtime (ucrtbase, which the title's CRT imports bind to).

pub extern "C" fn _wfopen(path: *const u16, mode: *const u16) -> File {
    let p = wide(path);
    host!("ucrtbase.dll", "_wfopen": extern "C" fn(*const u16, *const u16) -> File)(p.ptr(), mode)
}

pub extern "C" fn _wfopen_s(out: *mut File, path: *const u16, mode: *const u16) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wfopen_s": extern "C" fn(*mut File, *const u16, *const u16) -> i32)(
        out,
        p.ptr(),
        mode,
    )
}

pub extern "C" fn _wfsopen(path: *const u16, mode: *const u16, share: i32) -> File {
    let p = wide(path);
    host!("ucrtbase.dll", "_wfsopen": extern "C" fn(*const u16, *const u16, i32) -> File)(
        p.ptr(),
        mode,
        share,
    )
}

// A synchronous file object has one cursor. Keep an open generation private
// to its creator and serialize reads (including fallbacks) and seeks there.
// A duplicate escapes that protocol, so retire the cache before duplicating.
// ReadFileEx requires an asynchronous handle. WriteFile and SetEndOfFile
// require rights these opens do not have. All three stay host imports.
mod extents {
    use super::Handle;
    use std::collections::{HashMap, VecDeque};
    use std::fs::File;
    use std::os::windows::fs::FileExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::ptr::null_mut;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, LazyLock, Mutex, OnceLock};
    use windows_sys::Win32::Foundation::{
        self as win, GENERIC_READ, GetLastError, INVALID_HANDLE_VALUE, SetLastError,
    };
    use windows_sys::Win32::Storage::FileSystem as fs;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    use windows_sys::Win32::System::{
        IO::{self, OVERLAPPED},
        Threading::WaitForSingleObject,
    };

    pub(super) fn enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| {
            let saved = unsafe { GetLastError() };
            let value = std::env::var("LARP_READONLY_EXTENT_CACHE").ok();
            unsafe { SetLastError(saved) };
            parse_enabled(value.as_deref())
        })
    }

    fn parse_enabled(value: Option<&str>) -> bool {
        value.is_some_and(|value| {
            let value = value.trim();
            ["1", "on", "true", "yes"]
                .iter()
                .any(|enabled| value.eq_ignore_ascii_case(enabled))
        })
    }

    #[test]
    fn extent_cache_switch_requires_explicit_opt_in() {
        assert!(!parse_enabled(None));
        for value in ["", " ", "0", "  OfF ", "false", "no", "unexpected"] {
            assert!(!parse_enabled(Some(value)), "{value:?}");
        }
        for value in ["1", "on", "true", "yes", "  TrUe "] {
            assert!(parse_enabled(Some(value)), "{value:?}");
        }
    }

    pub(super) const BLOCK: usize = 128 * 1024;
    const SHARDS: usize = 16;
    const PER_SHARD: usize = (32 * 1024 * 1024) / BLOCK / SHARDS;

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Identity {
        volume: u32,
        index: u64,
        size: u64,
    }

    fn identify(h: Handle) -> Option<Identity> {
        let mut info = fs::BY_HANDLE_FILE_INFORMATION::default();
        let mut size = 0;
        // SAFETY: the output structures are local and fully sized.
        unsafe {
            if fs::GetFileType(h) != fs::FILE_TYPE_DISK
                || fs::GetFileSizeEx(h, &mut size) == 0
                || size <= 0
                || fs::GetFileInformationByHandle(h, &mut info) == 0
                || info.dwFileAttributes
                    & (fs::FILE_ATTRIBUTE_DIRECTORY
                        | fs::FILE_ATTRIBUTE_DEVICE
                        | fs::FILE_ATTRIBUTE_REPARSE_POINT
                        | fs::FILE_ATTRIBUTE_OFFLINE)
                    != 0
            {
                return None;
            }
        }
        let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
        (index != 0).then_some(Identity {
            volume: info.dwVolumeSerialNumber,
            index,
            size: size as u64,
        })
    }

    // Shared readers can take exclusive byte-range locks, even beyond EOF.
    // A lock/unlock probe would interfere with their own locking. Instead
    // require a level-2 oplock on a private open. It can't be granted over
    // a byte-range lock and breaks without acknowledgement on any lock.
    // The guest handle is always synchronous. Only the break notification
    // is asynchronous, and never touches guest storage.
    struct ReadLease {
        file: File,
        event: std::os::windows::io::OwnedHandle,
        request: Box<std::cell::UnsafeCell<OVERLAPPED>>,
    }

    // SAFETY: the request stays at a stable address, is only written by
    // the kernel, and is drained before the private handles are dropped.
    unsafe impl Send for ReadLease {}

    impl ReadLease {
        fn acquire(h: Handle, id: Identity) -> Option<Self> {
            use windows_sys::Win32::System::{
                Ioctl::FSCTL_REQUEST_OPLOCK_LEVEL_2, Threading::CreateEventW,
            };
            unsafe {
                let other = fs::ReOpenFile(
                    h,
                    GENERIC_READ,
                    fs::FILE_SHARE_READ,
                    fs::FILE_FLAG_OVERLAPPED,
                );
                if other == INVALID_HANDLE_VALUE {
                    return None;
                }
                let file = File::from_raw_handle(other);
                if identify(other)? != id {
                    return None;
                }
                let raw = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
                if raw.is_null() {
                    return None;
                }
                let event = std::os::windows::io::OwnedHandle::from_raw_handle(raw);
                let request = Box::new(std::cell::UnsafeCell::new(OVERLAPPED {
                    hEvent: raw,
                    ..Default::default()
                }));
                if IO::DeviceIoControl(
                    other,
                    FSCTL_REQUEST_OPLOCK_LEVEL_2,
                    std::ptr::null(),
                    0,
                    null_mut(),
                    0,
                    null_mut(),
                    request.get(),
                ) != 0
                    || GetLastError() != win::ERROR_IO_PENDING
                {
                    return None;
                }
                Some(Self {
                    file,
                    event,
                    request,
                })
            }
        }

        fn valid(&self) -> bool {
            unsafe { WaitForSingleObject(self.event.as_raw_handle(), 0) == win::WAIT_TIMEOUT }
        }
    }

    impl Drop for ReadLease {
        fn drop(&mut self) {
            // A cancellation can race a normal break. Either completion
            // signals this private manual-reset event.
            unsafe {
                IO::CancelIoEx(self.file.as_raw_handle(), self.request.get());
                WaitForSingleObject(self.event.as_raw_handle(), u32::MAX);
            }
        }
    }

    struct Open {
        // A private duplicate keeps this particular file object alive for
        // CompareObjectHandles, even across a close outside our imports.
        pin: File,
        id: Identity,
        generation: u64,
        lease: Option<ReadLease>,
        #[cfg(test)]
        fills: std::cell::Cell<usize>,
        #[cfg(test)]
        served: std::cell::Cell<usize>,
    }

    struct Block {
        id: Identity,
        generation: u64,
        start: u64,
        bytes: Arc<Vec<u8>>,
    }

    static CACHE: [Mutex<VecDeque<Block>>; SHARDS] =
        [const { Mutex::new(VecDeque::new()) }; SHARDS];
    type Slot = Arc<Mutex<Option<Open>>>;
    static FILES: LazyLock<Mutex<HashMap<usize, Slot>>> = LazyLock::new(Default::default);

    fn slot(h: Handle) -> Option<Slot> {
        FILES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(h as usize))
            .cloned()
    }

    // Finish any cached operation before closing the last pinned handle
    // or handing a duplicate out that can use the cursor without our lock.
    fn retire(h: Handle) {
        if let Some(slot) = slot(h) {
            unlink(
                h,
                &slot,
                &mut slot.lock().unwrap_or_else(|e| e.into_inner()),
            );
        }
    }

    // The table lock never nests a cursor or shard lock.
    fn detach(h: Handle, slot: &Slot) {
        let mut files = FILES.lock().unwrap_or_else(|e| e.into_inner());
        if files
            .get(&(h as usize))
            .is_some_and(|s| Arc::ptr_eq(s, slot))
        {
            files.remove(&(h as usize));
        }
    }

    fn unlink(h: Handle, slot: &Slot, state: &mut Option<Open>) {
        detach(h, slot);
        *state = None;
    }

    // A close outside the file imports can strand a private duplicate.
    // Only on a sharing violation, discard proven stale pins and retry
    // once. Neither the table nor other files wait on an active reader.
    fn clear_stale() -> bool {
        let slots: Vec<_> = FILES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(&h, s)| (h as Handle, s.clone()))
            .collect();
        let mut removed = false;
        for (h, slot) in slots {
            if let Ok(mut state) = slot.try_lock()
                && let Some(file) = state.as_ref()
                && unsafe { win::CompareObjectHandles(h, file.pin.as_raw_handle()) } == 0
            {
                unlink(h, &slot, &mut state);
                removed = true;
            }
        }
        removed
    }

    pub(super) fn open(
        native: impl Fn() -> Handle,
        access: u32,
        share: u32,
        disposition: u32,
        flags: u32,
        ordinary: bool,
    ) -> Handle {
        if !enabled() {
            return native();
        }
        let before = unsafe { GetLastError() };
        let mut h = native();
        if h == INVALID_HANDLE_VALUE && unsafe { GetLastError() } == win::ERROR_SHARING_VIOLATION {
            if clear_stale() {
                unsafe { SetLastError(before) };
                h = native();
            } else {
                unsafe { SetLastError(win::ERROR_SHARING_VIOLATION) };
            }
        }
        if h == INVALID_HANDLE_VALUE || h.is_null() {
            return h;
        }
        let saved = unsafe { GetLastError() };
        // A successful open owns a new generation, even if Windows reused
        // the integer while an older read still holds its slot.
        if let Some(old) = slot(h) {
            detach(h, &old);
        }
        if ordinary
            && disposition == fs::OPEN_EXISTING
            && access & (GENERIC_READ | fs::FILE_READ_DATA) != 0
            && access & !(GENERIC_READ | fs::FILE_GENERIC_READ) == 0
            && share & !fs::FILE_SHARE_READ == 0
            && flags
                & !(fs::FILE_FLAG_SEQUENTIAL_SCAN
                    | fs::FILE_FLAG_RANDOM_ACCESS
                    | fs::FILE_ATTRIBUTE_NORMAL)
                == 0
            && let Some(file) = Open::new(h, share)
        {
            let slot = Arc::new(Mutex::new(Some(file)));
            let old = FILES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(h as usize, slot);
            drop(old);
        }
        unsafe { SetLastError(saved) };
        h
    }

    impl Open {
        fn new(h: Handle, share: u32) -> Option<Self> {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            let id = identify(h)?;
            // SAFETY: a successful duplicate/reopen transfers one owned handle.
            unsafe {
                let p = GetCurrentProcess();
                let mut copy = null_mut();
                if win::DuplicateHandle(p, h, p, &mut copy, 0, 0, win::DUPLICATE_SAME_ACCESS) == 0 {
                    return None;
                }
                let pin = File::from_raw_handle(copy);
                let lease = if share == fs::FILE_SHARE_READ {
                    Some(ReadLease::acquire(h, id)?)
                } else {
                    None
                };
                Some(Self {
                    pin,
                    id,
                    generation: NEXT.fetch_add(1, Ordering::Relaxed),
                    lease,
                    #[cfg(test)]
                    fills: Default::default(),
                    #[cfg(test)]
                    served: Default::default(),
                })
            }
        }

        fn block(&self, start: u64) -> Option<Arc<Vec<u8>>> {
            let shard = &CACHE[((self.id.index ^ (start / BLOCK as u64)) as usize) % SHARDS];
            {
                let mut lru = shard.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(i) = lru.iter().position(|b| {
                    b.generation == self.generation && b.id == self.id && b.start == start
                }) {
                    let b = lru.remove(i)?;
                    let bytes = b.bytes.clone();
                    lru.push_front(b);
                    return Some(bytes);
                }
            }
            // Same-open misses coalesce under the cursor lock. Never do disk
            // I/O or touch title memory while holding a shard.
            let count = (self.id.size - start).min(BLOCK as u64) as usize;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(count).ok()?;
            bytes.resize(count, 0);
            if self.pin.seek_read(&mut bytes, start).ok()? != count {
                return None;
            }
            #[cfg(test)]
            self.fills.set(self.fills.get() + 1);
            let bytes = Arc::new(bytes);
            let mut lru = shard.lock().unwrap_or_else(|e| e.into_inner());
            if lru.len() == PER_SHARD {
                lru.pop_back();
            }
            lru.push_front(Block {
                id: self.id,
                generation: self.generation,
                start,
                bytes: bytes.clone(),
            });
            Some(bytes)
        }
    }

    #[cfg(test)]
    pub(super) fn stats(h: Handle) -> Option<(usize, usize)> {
        let slot = slot(h)?;
        let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        let open = guard.as_ref()?;
        Some((open.fills.get(), open.served.get()))
    }

    impl Drop for Open {
        fn drop(&mut self) {
            for shard in &CACHE {
                shard
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retain(|b| b.generation != self.generation);
            }
        }
    }

    fn attempt(
        file: &Open,
        buffer: *mut u8,
        len: u32,
        read: *mut u32,
        ov: *mut OVERLAPPED,
    ) -> Option<()> {
        if !(1..=256 * 1024).contains(&len) || buffer.is_null() || (read.is_null() && ov.is_null())
        {
            return None;
        }
        let h = file.pin.as_raw_handle();
        let mut before = 0;
        if unsafe { fs::SetFilePointerEx(h, 0, &mut before, fs::FILE_CURRENT) } == 0 {
            return None;
        }
        let offset = if ov.is_null() {
            before as u64
        } else {
            // Leave event reset/signaling, tagged handles and invalid events
            // entirely to ReadFile. The title supplies a live OVERLAPPED.
            unsafe {
                if !ov.is_aligned() || !(*ov).hEvent.is_null() {
                    return None;
                }
                let pos = (*ov).Anonymous.Anonymous;
                (u64::from(pos.OffsetHigh) << 32) | u64::from(pos.Offset)
            }
        };
        // Keep host EOF errors, sentinel offsets and zero byte reads native.
        if offset >= file.id.size {
            return None;
        }
        let count = (file.id.size - offset).min(u64::from(len)) as usize;
        let end = offset + count as u64;
        let first = offset / BLOCK as u64 * BLOCK as u64;
        let fill = || {
            let mut blocks = Vec::with_capacity(3);
            for start in (first..end).step_by(BLOCK) {
                blocks.push(file.block(start)?);
            }
            if file.lease.as_ref().is_some_and(|lease| !lease.valid()) {
                return None;
            }
            // The surrounding watch lease covers the entire requested range.
            // Ask the kernel to copy, so a newly protected page fails the
            // operation instead of faulting in an ordinary user-mode memcpy.
            let mut copied = 0;
            for block in blocks {
                let skip = (offset as usize + copied) % BLOCK;
                let n = (block.len() - skip).min(count - copied);
                if unsafe {
                    windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                        GetCurrentProcess(),
                        block[skip..].as_ptr().cast(),
                        buffer.wrapping_add(copied).cast(),
                        n,
                        null_mut(),
                    )
                } == 0
                {
                    return None;
                }
                copied += n;
            }
            if unsafe { fs::SetFilePointerEx(h, end as i64, null_mut(), fs::FILE_BEGIN) } == 0 {
                return None;
            }
            Some(())
        };
        if fill().is_none() {
            // Positioned fills can move the shared cursor. Undo that
            // before retrying the exact original call.
            unsafe {
                fs::SetFilePointerEx(h, before, null_mut(), fs::FILE_BEGIN);
            }
            return None;
        }
        // SAFETY: standard ReadFile output arguments, synchronous completion.
        unsafe {
            if !ov.is_null() {
                (*ov).InternalHigh = count;
                (*ov).Internal = 0;
            }
            if !read.is_null() {
                read.write_unaligned(count as u32);
            }
        }
        Some(())
    }

    pub(super) fn read_file(
        h: Handle,
        buffer: *mut u8,
        len: u32,
        read: *mut u32,
        ov: *mut OVERLAPPED,
        native: impl FnOnce() -> (i32, u32),
    ) -> (i32, u32) {
        let saved = unsafe { GetLastError() };
        if let Some(slot) = slot(h) {
            let mut state = slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(file) = state.as_ref() {
                if unsafe { win::CompareObjectHandles(h, file.pin.as_raw_handle()) } == 0
                    || file.lease.as_ref().is_some_and(|lease| !lease.valid())
                {
                    unlink(h, &slot, &mut state);
                } else if attempt(file, buffer, len, read, ov).is_some() {
                    #[cfg(test)]
                    file.served.set(file.served.get() + 1);
                    return (1, saved);
                }
                unsafe { SetLastError(saved) };
                return native();
            }
        }
        unsafe { SetLastError(saved) };
        native()
    }

    pub(super) extern "system" fn CloseHandle(h: Handle) -> i32 {
        let saved = unsafe { GetLastError() };
        retire(h);
        unsafe {
            SetLastError(saved);
            win::CloseHandle(h)
        }
    }

    pub(super) extern "system" fn DuplicateHandle(
        src: Handle,
        h: Handle,
        dst: Handle,
        out: *mut Handle,
        access: u32,
        inherit: i32,
        options: u32,
    ) -> i32 {
        // Includes DUPLICATE_CLOSE_SOURCE, even when duplication fails.
        let saved = unsafe { GetLastError() };
        retire(h);
        unsafe {
            SetLastError(saved);
            win::DuplicateHandle(src, h, dst, out, access, inherit, options)
        }
    }

    fn seek<T>(h: Handle, f: impl FnOnce() -> T) -> T {
        let saved = unsafe { GetLastError() };
        let slot = slot(h);
        let held = slot
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        unsafe { SetLastError(saved) };
        let result = f();
        let error = unsafe { GetLastError() };
        drop(held);
        drop(slot);
        unsafe { SetLastError(error) };
        result
    }

    pub(super) extern "system" fn SetFilePointer(
        h: Handle,
        low: i32,
        high: *mut i32,
        mode: u32,
    ) -> u32 {
        seek(h, || unsafe { fs::SetFilePointer(h, low, high, mode) })
    }
    pub(super) extern "system" fn SetFilePointerEx(
        h: Handle,
        by: i64,
        pos: *mut i64,
        mode: u32,
    ) -> i32 {
        seek(h, || unsafe { fs::SetFilePointerEx(h, by, pos, mode) })
    }
}

// Kernel reads into title memory. The GPU side leaves blocks of title GPU
// buffers read-only to see the title's next write, and the kernel's writes
// fail there instead of faulting into its handler; the title's
// synchronous reads (title+0x313fc0) read straight into 4 KiB-aligned
// destinations and retry a failed `ReadFile` forever. So the destination
// is opened first. A block guarded again before the kernel writes it (the
// guard over all the views of a page protects other views from other
// threads) fails that `ReadFile`, and the title's retry opens it again;
// `fread` has no such retry and reads beside instead (see there).

pub extern "system" fn ReadFile(
    file: *mut c_void,
    buffer: *mut u8,
    len: u32,
    read: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, GetLastError, SetLastError};
    // Opened before the read; the consumers of the bytes are told once they
    // are in, whether the read succeeded or failed (part may be written).
    larp_gpu::kernel_write_begins(buffer as usize, len as usize);
    let (done, error) = {
        // The kernel's write into a page that is not mapped fails the read
        // with no fault a handler could wait out: no change of the runtime's
        // takes a view under these bytes away meanwhile (a view is taken
        // away whole and mapped again to change one page of it, `xmem.rs`).
        // A read that completes later (overlapped) is not held.
        let _held = larp_gpu::title_memory_reading(buffer as usize, len as usize);
        let native = host!("kernel32.dll", "ReadFile": extern "system" fn(*mut c_void, *mut u8, u32, *mut u32, *mut c_void) -> i32);
        let original = || {
            let done = native(file, buffer, len, read, overlapped);
            (done, unsafe { GetLastError() })
        };
        if extents::enabled() {
            extents::read_file(file, buffer, len, read, overlapped.cast(), original)
        } else {
            original()
        }
    };
    // An overlapped read still under way gets its bytes later, and nothing
    // here sees it end: its consumers are told now, before the bytes are in.
    // The title's callers read synchronously, so any such read says that
    // premise is wrong (said with their count, at each power of two).
    if done == 0 && error == ERROR_IO_PENDING {
        static PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = PENDING.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                n,
                len,
                buffer = format_args!("{:#x}", buffer as usize),
                "ReadFile: an overlapped read into title memory completes later; its consumers are told before its bytes are in"
            );
        }
    }
    larp_gpu::kernel_wrote(buffer as usize, len as usize);
    // The title reads the read's own error, not one of the telling's.
    // SAFETY: plain call.
    unsafe { SetLastError(error) };
    done
}

/// The host CRT reads large requests straight into the caller's buffer
/// through the kernel, whose write fails on a guarded block instead of
/// faulting into the guard. So the bytes are read beside, a chunk at a time
/// (a caller may ask for far more than the file holds), and copied in from
/// user mode, where a guarded block faults into the guard like the title's
/// own writes. Returns the items read, as the CRT does; the bytes of a
/// partial last item are copied too, as the CRT leaves them.
pub extern "C" fn fread(buffer: *mut u8, size: usize, count: usize, stream: File) -> usize {
    let read = host!("ucrtbase.dll", "fread": extern "C" fn(*mut u8, usize, usize, File) -> usize);
    let total = size.saturating_mul(count);
    if buffer.is_null() || total == 0 {
        // The CRT's own checks and answer (EINVAL, or nothing to read).
        return read(buffer, size, count, stream);
    }
    const CHUNK: usize = 1 << 20;
    thread_local! {
        static BESIDE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let cap = total.min(CHUNK);
    let read_into = |beside: &mut Vec<u8>| {
        if beside.len() < cap {
            if beside.capacity() < cap {
                let extra = cap - beside.len();
                beside.reserve_exact(extra);
            }
            beside.resize(cap, 0);
        }
        let mut done = 0;
        while done < total {
            let want = (total - done).min(CHUNK);
            let n = read(beside.as_mut_ptr(), 1, want, stream);
            if n > 0 {
                // Opened before the copy; the consumers are told once the bytes
                // are in.
                larp_gpu::kernel_write_begins(buffer as usize + done, n);
                // SAFETY: the caller's buffer holds `size * count` bytes, and
                // `done + n` is at most that.
                unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), buffer.add(done), n) };
                larp_gpu::kernel_wrote(buffer as usize + done, n);
                done += n;
            }
            if n < want {
                break;
            }
        }
        if beside.capacity() > CHUNK {
            beside.clear();
            beside.shrink_to(CHUNK);
        }
        done / size
    };
    BESIDE
        .try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut beside) => read_into(&mut beside),
            Err(_) => read_into(&mut vec![0u8; cap]),
        })
        .unwrap_or_else(|_| read_into(&mut vec![0u8; cap]))
}

pub extern "C" fn fopen(path: *const c_char, mode: *const c_char) -> File {
    match narrow(path) {
        Some(p) => host!("ucrtbase.dll", "_wfopen": extern "C" fn(*const u16, *const u16) -> File)(
            p.as_ptr(),
            widen(mode).as_ptr(),
        ),
        None => {
            host!("ucrtbase.dll", "fopen": extern "C" fn(*const c_char, *const c_char) -> File)(
                path, mode,
            )
        }
    }
}

pub extern "C" fn fopen_s(out: *mut File, path: *const c_char, mode: *const c_char) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("ucrtbase.dll", "_wfopen_s": extern "C" fn(*mut File, *const u16, *const u16) -> i32)(
                out,
                p.as_ptr(),
                widen(mode).as_ptr(),
            )
        }
        None => {
            host!("ucrtbase.dll", "fopen_s": extern "C" fn(*mut File, *const c_char, *const c_char) -> i32)(
                out, path, mode,
            )
        }
    }
}

/// `_open(path, flags[, mode])` is variadic; on x64 the optional integer
/// travels in the same register either way, so it is passed on as is.
pub extern "C" fn _open(path: *const c_char, flags: i32, mode: i32) -> i32 {
    match narrow(path) {
        Some(p) => host!("ucrtbase.dll", "_wopen": extern "C" fn(*const u16, i32, i32) -> i32)(
            p.as_ptr(),
            flags,
            mode,
        ),
        None => host!("ucrtbase.dll", "_open": extern "C" fn(*const c_char, i32, i32) -> i32)(
            path, flags, mode,
        ),
    }
}

/// See [`_open`]; used by libHttpClient.
pub extern "C" fn _wopen(path: *const u16, flags: i32, mode: i32) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wopen": extern "C" fn(*const u16, i32, i32) -> i32)(
        p.ptr(),
        flags,
        mode,
    )
}

pub extern "C" fn _wstat64(path: *const u16, stat: *mut c_void) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wstat64": extern "C" fn(*const u16, *mut c_void) -> i32)(p.ptr(), stat)
}

pub extern "C" fn _stat64i32(path: *const c_char, stat: *mut c_void) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("ucrtbase.dll", "_wstat64i32": extern "C" fn(*const u16, *mut c_void) -> i32)(
                p.as_ptr(),
                stat,
            )
        }
        None => {
            host!("ucrtbase.dll", "_stat64i32": extern "C" fn(*const c_char, *mut c_void) -> i32)(
                path, stat,
            )
        }
    }
}

pub extern "C" fn remove(path: *const c_char) -> i32 {
    match narrow(path) {
        Some(p) => host!("ucrtbase.dll", "_wremove": extern "C" fn(*const u16) -> i32)(p.as_ptr()),
        None => host!("ucrtbase.dll", "remove": extern "C" fn(*const c_char) -> i32)(path),
    }
}

pub extern "C" fn _wchmod(path: *const u16, mode: i32) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wchmod": extern "C" fn(*const u16, i32) -> i32)(p.ptr(), mode)
}

pub extern "C" fn _wutime64(path: *const u16, times: *mut c_void) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wutime64": extern "C" fn(*const u16, *mut c_void) -> i32)(
        p.ptr(),
        times,
    )
}

// The C++ library: `std::basic_filebuf::open` goes through `_Fiopen`.

const FIOPEN: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z";
const FIOPEN_WIDE: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z";

/// `_Fiopen(const wchar_t* path, ios_base::openmode, int protection)`.
extern "C" fn fiopen_wide(path: *const u16, mode: i32, protection: i32) -> File {
    let p = wide(path);
    host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> File)(
        p.ptr(),
        mode,
        protection,
    )
}

/// `_Fiopen(const char* path, ios_base::openmode, int protection)`.
extern "C" fn fiopen(path: *const c_char, mode: i32, protection: i32) -> File {
    match narrow(path) {
        Some(p) => {
            host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> File)(
                p.as_ptr(),
                mode,
                protection,
            )
        }
        None => {
            host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z": extern "C" fn(*const c_char, i32, i32) -> File)(
                path, mode, protection,
            )
        }
    }
}

pub(crate) fn module() -> HleModule {
    let mut module = HleModule {
        name: "files",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-file-*",
            "api-ms-win-core-handle-*",
            "api-ms-win-core-processenvironment-*",
            "ucrtbase.dll",
            "api-ms-win-crt-stdio-*",
            "api-ms-win-crt-filesystem-*",
            "api-ms-win-crt-time-*",
            "msvcp140.dll",
        ],
        exports: vec![
            hle_export!(ReadFile),
            hle_export!(fread),
            hle_export!(CreateFileW),
            hle_export!(CreateFileA),
            hle_export!(CreateFile2),
            hle_export!(DeleteFileA),
            hle_export!(DeleteFileW),
            hle_export!(RemoveDirectoryW),
            hle_export!(SetFileAttributesW),
            hle_export!(GetFileAttributesA),
            hle_export!(CreateDirectoryW),
            hle_export!(GetFileAttributesW),
            hle_export!(GetFileAttributesExW),
            hle_export!(GetDiskFreeSpaceExW),
            hle_export!(GetDiskFreeSpaceW),
            hle_export!(FindFirstFileW),
            hle_export!(FindFirstFileExW),
            hle_export!(MoveFileExW),
            hle_export!(SetCurrentDirectoryA),
            hle_export!(_wfopen),
            hle_export!(_wfopen_s),
            hle_export!(_wfsopen),
            hle_export!(fopen),
            hle_export!(fopen_s),
            hle_export!(_open),
            hle_export!(_wopen),
            hle_export!(_wstat64),
            hle_export!(_stat64i32),
            hle_export!(remove),
            hle_export!(_wchmod),
            hle_export!(_wutime64),
            HleExport {
                name: FIOPEN,
                address: fiopen as *const () as usize,
            },
            HleExport {
                name: FIOPEN_WIDE,
                address: fiopen_wide as *const () as usize,
            },
        ],
    };
    if extents::enabled() {
        use extents::{CloseHandle, DuplicateHandle, SetFilePointer, SetFilePointerEx};
        module.exports.extend([
            hle_export!(CloseHandle),
            hle_export!(DuplicateHandle),
            hle_export!(SetFilePointer),
            hle_export!(SetFilePointerEx),
        ]);
    }
    module
}

#[cfg(test)]
mod extent_tests {
    use super::extents::{self, BLOCK, CloseHandle, DuplicateHandle};
    use super::{CreateFileW, ReadFile};
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::*;
    use windows_sys::Win32::Storage::FileSystem as fs;
    use windows_sys::Win32::System::IO::OVERLAPPED;
    use windows_sys::Win32::System::Threading::*;

    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new(bytes: &[u8]) -> Self {
            static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("extent-{}-{id}.bin", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
        fn wide(&self) -> Vec<u16> {
            self.0.as_os_str().encode_wide().chain([0]).collect()
        }
        fn open(&self, access: u32, share: u32, flags: u32) -> HANDLE {
            let h = CreateFileW(
                self.wide().as_ptr(),
                access,
                share,
                null(),
                fs::OPEN_EXISTING,
                flags,
                null_mut(),
            );
            assert_ne!(h, INVALID_HANDLE_VALUE);
            h
        }
        fn reader(&self) -> HANDLE {
            self.open(GENERIC_READ, 0, fs::FILE_ATTRIBUTE_NORMAL)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn cursor(h: HANDLE) -> i64 {
        let mut pos = -1;
        assert_ne!(
            unsafe { fs::SetFilePointerEx(h, 0, &mut pos, fs::FILE_CURRENT) },
            0
        );
        pos
    }

    fn close(h: HANDLE) {
        assert_ne!(CloseHandle(h), 0);
    }

    fn positioned(h: HANDLE, offset: u64, dst: &mut [u8]) -> usize {
        let mut ov = OVERLAPPED {
            Internal: 0x103,
            InternalHigh: usize::MAX,
            ..Default::default()
        };
        ov.Anonymous.Anonymous.Offset = offset as u32;
        ov.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        let mut n = u32::MAX;
        assert_ne!(
            ReadFile(
                h,
                dst.as_mut_ptr(),
                dst.len() as u32,
                &mut n,
                (&raw mut ov).cast()
            ),
            0
        );
        assert_eq!((ov.Internal, ov.InternalHigh), (0, n as usize));
        assert_eq!(cursor(h), (offset + n as u64) as i64);
        n as usize
    }

    fn plain(h: HANDLE, dst: &mut [u8]) -> usize {
        let mut n = u32::MAX;
        assert_ne!(
            ReadFile(h, dst.as_mut_ptr(), dst.len() as u32, &mut n, null_mut()),
            0
        );
        n as usize
    }

    #[test]
    fn synchronous_positioned_then_plain_and_native() {
        let tmp = Temp::new(b"0123456789ABCDEF");
        for share in [fs::FILE_SHARE_READ, 0] {
            let h = tmp.open(GENERIC_READ, share, 0);
            let cached = extents::stats(h).is_some();
            if share == 0 {
                assert_eq!(cached, extents::enabled());
            }
            eprintln!("share={share}, cached={cached}");
            let mut buf = [0; 3];
            assert_eq!(positioned(h, 2, &mut buf), 3);
            assert_eq!(&buf, b"234");
            assert_eq!(plain(h, &mut buf), 3);
            assert_eq!(&buf, b"567");
            assert_eq!(cursor(h), 8);
            if cached {
                assert_eq!(extents::stats(h), Some((1, 2)));
            }
            let mut n = 0;
            assert_ne!(
                unsafe { fs::ReadFile(h, buf.as_mut_ptr(), 3, &mut n, null_mut()) },
                0
            );
            assert_eq!(&buf, b"89A");
            assert_eq!(
                extents::SetFilePointer(h, -6, null_mut(), fs::FILE_CURRENT),
                5
            );
            let mut p = 0;
            assert_ne!(extents::SetFilePointerEx(h, 5, &mut p, fs::FILE_CURRENT), 0);
            assert_eq!(p, 10);
            assert_eq!(plain(h, &mut buf), 3);
            assert_eq!(&buf, b"ABC");
            close(h);
        }
    }

    #[test]
    fn unaligned_scratch_body_tail_and_short_reads() {
        let data: Vec<_> = (0..3 * BLOCK + 19)
            .map(|i| ((i * 31 + i / 251) % 256) as u8)
            .collect();
        let tmp = Temp::new(&data);
        let h = tmp.reader();
        for (start, len) in [
            (BLOCK - 33, 4096),
            (BLOCK, 65536),
            (BLOCK + 123, 2 * BLOCK),
            (3 * BLOCK - 47, 4096),
            (3 * BLOCK, 4096),
        ] {
            let mut buf = vec![0xed; len];
            let expected = (data.len() - start).min(len);
            assert_eq!(positioned(h, start as u64, &mut buf), expected);
            assert_eq!(&buf[..expected], &data[start..start + expected]);
            assert!(buf[expected..].iter().all(|v| *v == 0xed));
        }
        if extents::enabled() {
            assert_eq!(extents::stats(h), Some((4, 5)));
        }
        assert_eq!(plain(h, &mut [1; 10]), 0);
        assert_eq!(cursor(h), data.len() as i64);
        extents::SetFilePointerEx(h, 0, null_mut(), fs::FILE_BEGIN);
        let mut large = vec![0; 2 * BLOCK + 1];
        assert_eq!(plain(h, &mut large), large.len());
        assert_eq!(&data[..large.len()], large);
        if extents::enabled() {
            assert_eq!(extents::stats(h), Some((4, 5)));
        }
        close(h);
    }

    #[test]
    fn event_and_eof_match_the_host() {
        let tmp = Temp::new(b"abcdef");
        let h = tmp.reader();
        let control = Temp::new(b"abcdef");
        let reference = control.reader();
        unsafe {
            let event = CreateEventW(null(), 1, 0, null());
            assert!(!event.is_null());
            for start in [1, 4, 6, 17] {
                for ev in [event, null_mut()] {
                    let run = |file, hle| {
                        ResetEvent(event);
                        let mut ov = OVERLAPPED {
                            hEvent: ev,
                            ..Default::default()
                        };
                        ov.Anonymous.Anonymous.Offset = start;
                        let mut got = u32::MAX;
                        let mut buf = [0xab; 4];
                        SetLastError(0);
                        let ok = if hle {
                            ReadFile(file, buf.as_mut_ptr(), 4, &mut got, (&raw mut ov).cast())
                        } else {
                            fs::ReadFile(file, buf.as_mut_ptr(), 4, &mut got, &mut ov)
                        };
                        let err = if ok == 0 { GetLastError() } else { 0 };
                        (
                            ok,
                            err,
                            got,
                            buf,
                            ov.Internal,
                            ov.InternalHigh,
                            ov.Anonymous.Anonymous.Offset,
                            cursor(file),
                            WaitForSingleObject(event, 0),
                        )
                    };
                    assert_eq!(run(h, true), run(reference, false));
                }
            }
            close(event);
        }
        close(reference);
        close(h);
    }

    #[test]
    fn only_ordinary_immutable_synchronous_reads() {
        let tmp = Temp::new(b"data");
        for (access, share, flags) in [
            (GENERIC_READ, fs::FILE_SHARE_WRITE, 0),
            (GENERIC_READ, fs::FILE_SHARE_DELETE, 0),
            (GENERIC_READ | GENERIC_WRITE, 0, 0),
            (GENERIC_READ | fs::FILE_APPEND_DATA, 0, 0),
            (GENERIC_READ, 0, fs::FILE_FLAG_OVERLAPPED),
            (GENERIC_READ, 0, fs::FILE_FLAG_BACKUP_SEMANTICS),
        ] {
            let h = tmp.open(access, share, flags);
            assert_eq!(extents::stats(h), None);
            close(h);
        }
        let empty = Temp::new(b"");
        let h = empty.reader();
        assert_eq!(extents::stats(h), None);
        close(h);
    }

    #[test]
    fn duplicate_retires_both_sides_of_shared_cursor() {
        let tmp = Temp::new(b"12345");
        let h = tmp.reader();
        assert_eq!(plain(h, &mut [0; 2]), 2);
        let mut alias = null_mut();
        let p = unsafe { GetCurrentProcess() };
        assert_ne!(
            DuplicateHandle(p, h, p, &mut alias, 0, 0, DUPLICATE_SAME_ACCESS),
            0
        );
        assert_eq!(extents::stats(h), None);
        assert_eq!(extents::stats(alias), None);
        let mut b = [0; 1];
        assert_eq!(plain(alias, &mut b), 1);
        assert_eq!(&b, b"3");
        assert_eq!(cursor(h), 3);
        close(alias);
        close(h);
    }

    #[test]
    fn recycled_handle_cannot_reuse_data() {
        let a = Temp::new(b"old!");
        let b = Temp::new(b"new!");
        let mut buf = [0; 4];
        let old = a.reader();
        assert_eq!(plain(old, &mut buf), 4);
        assert_eq!(&buf, b"old!");
        close(old);
        let new = b.reader();
        assert_eq!(plain(new, &mut buf), 4);
        assert_eq!(&buf, b"new!");
        close(new);

        // Bypass both hooks. Windows may delay reuse of the integer,
        // so also exercise sharing-violation recovery when it does.
        let path = b.wide();
        let old = a.reader();
        assert_eq!(plain(old, &mut buf), 4);
        assert_ne!(
            unsafe { windows_sys::Win32::Foundation::CloseHandle(old) },
            0
        );
        let new = unsafe {
            fs::CreateFileW(
                path.as_ptr(),
                GENERIC_READ,
                0,
                null(),
                fs::OPEN_EXISTING,
                0,
                null_mut(),
            )
        };
        assert_ne!(new, INVALID_HANDLE_VALUE);
        eprintln!("raw handle reused={}", old == new);
        assert_eq!(plain(new, &mut buf), 4);
        assert_eq!(&buf, b"new!");
        if old == new {
            assert_eq!(extents::stats(new), None);
        }
        close(new);
        let reopened = a.reader();
        close(reopened);
    }

    #[test]
    fn switch_controls_registration_and_lifetime_hooks() {
        let expected = matches!(
            std::env::var("LARP_READONLY_EXTENT_CACHE")
                .unwrap_or_default()
                .trim()
                .to_lowercase()
                .as_str(),
            "1" | "on" | "true" | "yes"
        );
        assert_eq!(extents::enabled(), expected);
        let module = super::module();
        for name in [
            "CloseHandle",
            "DuplicateHandle",
            "SetFilePointer",
            "SetFilePointerEx",
        ] {
            assert_eq!(module.exports.iter().any(|e| e.name == name), expected);
        }
        let tmp = Temp::new(b"abcde");
        let h = tmp.reader();
        assert_eq!(extents::stats(h).is_some(), expected);
        let mut buf = [0; 2];
        assert_eq!(positioned(h, 1, &mut buf), 2);
        assert_eq!(&buf, b"bc");
        assert_eq!(plain(h, &mut buf), 2);
        assert_eq!(&buf, b"de");
        assert_eq!(extents::stats(h), expected.then_some((1, 2)));
        close(h);
    }

    #[test]
    fn positioned_without_count_pointer() {
        let tmp = Temp::new(b"012abc");
        let h = tmp.reader();
        let mut ov = OVERLAPPED::default();
        ov.Anonymous.Anonymous.Offset = 3;
        let mut bytes = [0; 3];
        assert_ne!(
            ReadFile(h, bytes.as_mut_ptr(), 3, null_mut(), (&raw mut ov).cast()),
            0
        );
        assert_eq!(&bytes, b"abc");
        assert_eq!((ov.Internal, ov.InternalHigh), (0, 3));
        assert_eq!(cursor(h), 6);
        close(h);
    }

    #[test]
    fn shared_cursor_advances_once_per_thread() {
        let tmp = Temp::new(&(0..64).collect::<Vec<u8>>());
        let h = tmp.reader() as usize;
        let mut results = std::thread::scope(|s| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(move || {
                        let mut bytes = [0; 16];
                        for b in &mut bytes {
                            assert_eq!(plain(h as HANDLE, std::slice::from_mut(b)), 1);
                        }
                        bytes
                    })
                })
                .collect();
            threads
                .into_iter()
                .flat_map(|t| t.join().unwrap())
                .collect::<Vec<_>>()
        });
        results.sort_unstable();
        assert_eq!(results, (0..64).collect::<Vec<_>>());
        assert_eq!(cursor(h as HANDLE), 64);
        if extents::enabled() {
            assert_eq!(extents::stats(h as HANDLE), Some((1, 64)));
        }
        close(h as HANDLE);
    }

    #[test]
    fn ansi_and_extended_opens_use_effective_flags() {
        let tmp = Temp::new(b"abcdefgh");
        if let Some(path) = tmp.0.to_str().filter(|s| s.is_ascii()) {
            let c = std::ffi::CString::new(path).unwrap();
            let h = super::CreateFileA(
                c.as_ptr(),
                GENERIC_READ,
                0,
                null(),
                fs::OPEN_EXISTING,
                fs::FILE_ATTRIBUTE_NORMAL,
                null_mut(),
            );
            assert_ne!(h, INVALID_HANDLE_VALUE);
            assert_eq!(extents::stats(h).is_some(), extents::enabled());
            close(h);
        }
        let h = super::CreateFile2(
            tmp.wide().as_ptr(),
            GENERIC_READ,
            0,
            fs::OPEN_EXISTING,
            null(),
        );
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_eq!(extents::stats(h).is_some(), extents::enabled());
        close(h);
        for flags in [fs::FILE_FLAG_RANDOM_ACCESS, fs::FILE_FLAG_OVERLAPPED] {
            let params = fs::CREATEFILE2_EXTENDED_PARAMETERS {
                dwSize: size_of::<fs::CREATEFILE2_EXTENDED_PARAMETERS>() as u32,
                dwFileAttributes: fs::FILE_ATTRIBUTE_NORMAL,
                dwFileFlags: flags,
                ..Default::default()
            };
            let h = super::CreateFile2(
                tmp.wide().as_ptr(),
                GENERIC_READ,
                0,
                fs::OPEN_EXISTING,
                (&raw const params).cast(),
            );
            assert_ne!(h, INVALID_HANDLE_VALUE);
            assert_eq!(
                extents::stats(h).is_some(),
                extents::enabled() && flags != fs::FILE_FLAG_OVERLAPPED
            );
            close(h);
        }
    }

    #[test]
    fn fallback_preserves_cursor_if_guarded_copy_fails() {
        use windows_sys::Win32::System::Memory::*;
        let tmp = Temp::new(b"12345678");
        let h = tmp.reader();
        assert_ne!(
            extents::SetFilePointerEx(h, 2, null_mut(), fs::FILE_BEGIN),
            0
        );
        let dst = unsafe { VirtualAlloc(null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READONLY) };
        assert!(!dst.is_null());
        let mut n = 0;
        // Observe the exact cursor at entry to the native fallback.
        let result = extents::read_file(h, dst.cast(), 3, &mut n, null_mut(), || {
            assert_eq!(cursor(h), 2);
            (0, ERROR_NOACCESS)
        });
        unsafe {
            VirtualFree(dst, 0, MEM_RELEASE);
        }
        assert_eq!(result, (0, ERROR_NOACCESS));
        assert_eq!(cursor(h), 2);
        close(h);
    }

    #[test]
    fn shared_byte_range_locks_always_defer_to_native() {
        let tmp = Temp::new(b"12345678");
        let h = tmp.open(GENERIC_READ, fs::FILE_SHARE_READ, 0);
        let locker = tmp.open(GENERIC_READ, fs::FILE_SHARE_READ, 0);
        let reference = tmp.open(GENERIC_READ, fs::FILE_SHARE_READ, 0);
        let mut warm = [0; 4];
        assert_eq!(plain(h, &mut warm), 4);
        for at in [5, 9] {
            unsafe {
                let mut range = OVERLAPPED::default();
                range.Anonymous.Anonymous.Offset = at;
                assert_ne!(
                    fs::LockFileEx(
                        locker,
                        fs::LOCKFILE_EXCLUSIVE_LOCK | fs::LOCKFILE_FAIL_IMMEDIATELY,
                        0,
                        1,
                        0,
                        &mut range
                    ),
                    0
                );
                let run = |handle, hle| {
                    fs::SetFilePointerEx(handle, 4, null_mut(), fs::FILE_BEGIN);
                    let mut bytes = [0x55; 8];
                    let mut n = 999;
                    let ok = if hle {
                        ReadFile(handle, bytes.as_mut_ptr(), 8, &mut n, null_mut())
                    } else {
                        fs::ReadFile(handle, bytes.as_mut_ptr(), 8, &mut n, null_mut())
                    };
                    let err = if ok == 0 { GetLastError() } else { 0 };
                    (ok, err, n, bytes, cursor(handle))
                };
                assert_eq!(run(h, true), run(reference, false));
                assert_eq!(extents::stats(h), None);
                assert_ne!(fs::UnlockFileEx(locker, 0, 1, 0, &mut range), 0);
            }
        }
        close(reference);
        close(locker);
        close(h);
    }

    #[test]
    fn seek_and_read_keep_the_native_last_error() {
        let tmp = Temp::new(b"abc");
        let h = tmp.reader();
        let run = |hle: bool| unsafe {
            SetLastError(123);
            let pos = if hle {
                extents::SetFilePointer(h, 1, null_mut(), fs::FILE_BEGIN)
            } else {
                fs::SetFilePointer(h, 1, null_mut(), fs::FILE_BEGIN)
            };
            let seek_error = GetLastError();
            let mut n = 0;
            let mut b = 0u8;
            SetLastError(123);
            let ok = if hle {
                ReadFile(h, &mut b, 1, &mut n, null_mut())
            } else {
                fs::ReadFile(h, &mut b, 1, &mut n, null_mut())
            };
            (pos, seek_error, ok, GetLastError(), n, b)
        };
        assert_eq!(run(true), run(false));
        close(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    fn host(path: &str) -> String {
        let mut out = translate(&wide(path)).expect("translates");
        assert_eq!(out.pop(), Some(0), "NUL-terminated");
        String::from_utf16(&out).expect("UTF-16")
    }

    #[test]
    fn a_tail_never_climbs_above_the_mount_root() {
        let letter = b'X';
        let root = root_wide(Path::new("C:\\mount\\root"));
        let root_text = String::from_utf16(&root).expect("UTF-16");
        drives().push((u16::from(letter), root.clone()));
        assert_eq!(host("X:\\a\\b"), format!("{root_text}\\a\\b"));
        assert_eq!(host("X:\\a\\..\\..\\..\\b"), format!("{root_text}\\b"));
        assert_eq!(host("X:..\\..\\b"), format!("{root_text}\\b"));
        assert_eq!(host("X:\\..\\.."), root_text);
        assert_eq!(host("X:\\a\\..\\"), root_text);
        assert_eq!(host("X:/a/./b"), format!("{root_text}\\a\\b"));
        assert_eq!(host("X:"), root_text, "bare X: is the root");
        let long = format!("X:\\{}", vec!["d"; 200].join("\\"));
        assert!(host(&long).ends_with("\\d"));
        drives().retain(|(l, _)| *l != u16::from(letter));
    }
}
