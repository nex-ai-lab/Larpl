//! Opt-in 2 MiB OS large-page support (`LARP_LARGE_PAGES=0|auto|1`, default `0`,
//! and `W7-MIMALLOC-LARGEPAGES`).
//!
//! On Zen 5 9850X3D (64-entry L1 dTLB: 256 KiB reach at 4 KiB pages vs 128 MiB
//! reach at 2 MiB pages), backing `mimalloc` v3 arenas and non-write-watched
//! multi-MiB host/catalog/decode buffers with 2 MiB `MEM_LARGE_PAGES` slashes
//! random-walk dTLB misses.
//!
//! Win32 constraints enforced mechanically:
//! - `MEM_LARGE_PAGES` requires `MEM_RESERVE | MEM_COMMIT` in a single
//!   `VirtualAlloc` call, rounded to a multiple of `GetLargePageMinimum()`
//!   (2 MiB on x86_64).
//! - `MEM_LARGE_PAGES` **cannot** be combined with `MEM_WRITE_WATCH`,
//!   `MEM_RESERVE_PLACEHOLDER`, or partial 64 KiB `MEM_DECOMMIT` (guest
//!   write-watched arenas in `pager.rs` and `xmem.rs` `XMemVirtualAlloc`
//!   must remain 4 KiB).
//! - Enabling `SeLockMemoryPrivilege` via `AdjustTokenPrivileges` returns
//!   `TRUE` even when the token lacks the privilege, setting `GetLastError()`
//!   to `ERROR_NOT_ALL_ASSIGNED` (`1300`). Both `ok != 0` and `last_err == 0`
//!   are checked, and every allocation falls back seamlessly to 4 KiB pages
//!   when the privilege is absent (unprivileged Windows users, Wine) or
//!   contiguous physical 2 MiB frames are exhausted.

use std::ffi::OsStr;
use std::io;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Environment variable controlling 2 MiB large pages (`0|auto|1`, default `0`).
pub const ENV: &str = "LARP_LARGE_PAGES";

/// `LARP_OPT_ACTIVE` toggle alias (`W7-MIMALLOC-LARGEPAGES=1` -> `Auto` when `LARP_LARGE_PAGES` is unset).
pub const OPT_ID: &str = "W7-MIMALLOC-LARGEPAGES";

/// Standard x86_64 Windows large-page size (`2 MiB`).
pub const DEFAULT_LARGE_PAGE_BYTES: usize = 2 << 20;

/// Standard 4 KiB page size for normal `VirtualAlloc` fallback.
pub const NORMAL_PAGE_BYTES: usize = 4096;

/// Win32 `MEM_COMMIT`.
pub const MEM_COMMIT_FLAG: u32 = 0x0000_1000;
/// Win32 `MEM_RESERVE`.
pub const MEM_RESERVE_FLAG: u32 = 0x0000_2000;
/// Win32 `MEM_RESERVE_PLACEHOLDER`.
pub const MEM_RESERVE_PLACEHOLDER_FLAG: u32 = 0x0004_0000;
/// Win32 `MEM_WRITE_WATCH` (incompatible with `MEM_LARGE_PAGES`).
pub const MEM_WRITE_WATCH_FLAG: u32 = 0x0020_0000;
/// Win32 `MEM_LARGE_PAGES`.
pub const MEM_LARGE_PAGES_FLAG: u32 = 0x2000_0000;
/// Win32 `ERROR_NOT_ALL_ASSIGNED`.
pub const ERROR_NOT_ALL_ASSIGNED_CODE: u32 = 1300;

const WORDS: [&str; 9] = ["0", "off", "false", "no", "auto", "1", "on", "true", "yes"];

/// Requested large-page policy (`LARP_LARGE_PAGES`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LargePageMode {
    /// Default (`0`): never request `SeLockMemoryPrivilege` or `MEM_LARGE_PAGES`.
    #[default]
    Off,
    /// `auto`: attempt `SeLockMemoryPrivilege` + 2 MiB pages, quietly falling back to 4 KiB.
    Auto,
    /// `1`: attempt `SeLockMemoryPrivilege` + 2 MiB pages, warning once on fallback to 4 KiB.
    On,
}

/// Parses `LARP_LARGE_PAGES` (`0|auto|1`) with `W7-MIMALLOC-LARGEPAGES` fallback when unset.
/// Unknown words log a warning via [`crate::switch::word_in`] and fail closed to [`LargePageMode::Off`].
pub fn parse_mode(env_val: Option<&OsStr>, opt_enabled: bool) -> LargePageMode {
    let has_non_empty = env_val.is_some_and(|v| !v.to_string_lossy().trim().is_empty());
    if !has_non_empty {
        return if opt_enabled {
            LargePageMode::Auto
        } else {
            LargePageMode::Off
        };
    }
    match crate::switch::word_in(ENV, env_val, &WORDS) {
        Some("auto") => LargePageMode::Auto,
        Some("1" | "on" | "true" | "yes") => LargePageMode::On,
        Some("0" | "off" | "false" | "no") | None => LargePageMode::Off,
        Some(_) => LargePageMode::Off,
    }
}

/// Result of probing `GetLargePageMinimum()` and enabling `SeLockMemoryPrivilege`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivilegeProbe {
    pub large_page_min_bytes: usize,
    pub privilege_granted: bool,
    pub last_error: u32,
}

/// Classifies the raw outcome of `AdjustTokenPrivileges` + `GetLastError()` + `GetLargePageMinimum()`.
///
/// `AdjustTokenPrivileges` returns `TRUE` even when `SeLockMemoryPrivilege` is missing from the
/// token, setting `last_err = ERROR_NOT_ALL_ASSIGNED` (`1300`), which must be treated as ungranted.
#[inline]
pub const fn classify_privilege_outcome(
    adjust_ok: bool,
    last_err: u32,
    large_page_min_bytes: usize,
) -> PrivilegeProbe {
    let valid_page_size = large_page_min_bytes >= DEFAULT_LARGE_PAGE_BYTES
        && large_page_min_bytes.is_power_of_two();
    let privilege_granted = adjust_ok && last_err == 0 && valid_page_size;
    PrivilegeProbe {
        large_page_min_bytes,
        privilege_granted,
        last_error: last_err,
    }
}

/// Rounds `bytes` up to a multiple of `large_page_min_bytes`, returning `None` if `bytes == 0`,
/// `large_page_min_bytes` is smaller than 2 MiB or not a power of two, or rounding overflows `usize`.
#[inline]
pub const fn round_up_large_page(bytes: usize, large_page_min_bytes: usize) -> Option<usize> {
    if bytes == 0
        || large_page_min_bytes < DEFAULT_LARGE_PAGE_BYTES
        || !large_page_min_bytes.is_power_of_two()
    {
        return None;
    }
    bytes.checked_next_multiple_of(large_page_min_bytes)
}

/// Hard Win32 guardrail: whether a `VirtualAlloc` reservation/commit with `alloc_type`
/// and `partial_decommit` semantics is legally eligible for `MEM_LARGE_PAGES`.
///
/// Refuses:
/// - `MEM_WRITE_WATCH` (`pager.rs` / `xmem.rs` guest write-watched arenas),
/// - `MEM_RESERVE_PLACEHOLDER` (64 KiB physical-page placeholder views),
/// - `partial_decommit == true` (arenas that later call `VirtualFree(..., MEM_DECOMMIT)` on sub-ranges),
/// - Any call not passing both `MEM_RESERVE | MEM_COMMIT` together.
#[inline]
pub const fn can_use_large_pages_for_virtual_alloc(
    alloc_type: u32,
    partial_decommit: bool,
) -> bool {
    if partial_decommit {
        return false;
    }
    if alloc_type & (MEM_WRITE_WATCH_FLAG | MEM_RESERVE_PLACEHOLDER_FLAG) != 0 {
        return false;
    }
    const NEED: u32 = MEM_RESERVE_FLAG | MEM_COMMIT_FLAG;
    (alloc_type & NEED) == NEED
}

/// Process-wide large-page status initialized once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LargePagesStatus {
    pub mode: LargePageMode,
    pub large_page_min_bytes: usize,
    pub privilege_granted: bool,
    pub last_error: u32,
    pub mimalloc_enabled: bool,
}

impl LargePagesStatus {
    /// Whether 2 MiB `MEM_LARGE_PAGES` allocations are enabled and supported in this process.
    #[inline]
    pub const fn active(&self) -> bool {
        !matches!(self.mode, LargePageMode::Off)
            && self.privilege_granted
            && self.large_page_min_bytes >= DEFAULT_LARGE_PAGE_BYTES
    }
}

/// Telemetry counters for direct `MEM_LARGE_PAGES` allocations and 4 KiB fallbacks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LargePageStats {
    pub large_alloc_ok: u64,
    pub large_alloc_bytes: u64,
    pub fallback_4k_count: u64,
}

static LARGE_ALLOC_OK: AtomicU64 = AtomicU64::new(0);
static LARGE_ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static FALLBACK_4K_COUNT: AtomicU64 = AtomicU64::new(0);

// Raw pre-main CRT probe cache (`0` = unprobed, `1` = probed off/ungranted, `2` = probed granted).
static PREINIT_STATE: AtomicU8 = AtomicU8::new(0);
static PREINIT_PAGE_MIN: AtomicUsize = AtomicUsize::new(0);
static PREINIT_LAST_ERR: AtomicU32 = AtomicU32::new(0);
static MIMALLOC_LARGE_ARMED: AtomicBool = AtomicBool::new(false);

static STATUS: OnceLock<LargePagesStatus> = OnceLock::new();

/// Current direct large-page allocation telemetry counters.
pub fn stats() -> LargePageStats {
    LargePageStats {
        large_alloc_ok: LARGE_ALLOC_OK.load(Ordering::Relaxed),
        large_alloc_bytes: LARGE_ALLOC_BYTES.load(Ordering::Relaxed),
        fallback_4k_count: FALLBACK_4K_COUNT.load(Ordering::Relaxed),
    }
}

/// Records whether `mimalloc` `mi_option_allow_large_os_pages` was armed before heap init.
pub fn record_mimalloc_armed(armed: bool) {
    if armed {
        MIMALLOC_LARGE_ARMED.store(true, Ordering::Release);
    }
}

/// Attempts to enable `SeLockMemoryPrivilege` on the current process token and query
/// `GetLargePageMinimum()` without panicking or crashing when unprivileged (e.g. Wine).
pub fn enable_lock_memory_privilege() -> PrivilegeProbe {
    let cached = PREINIT_STATE.load(Ordering::Acquire);
    if cached != 0 {
        return PrivilegeProbe {
            large_page_min_bytes: PREINIT_PAGE_MIN.load(Ordering::Relaxed),
            privilege_granted: cached == 2,
            last_error: PREINIT_LAST_ERR.load(Ordering::Relaxed),
        };
    }
    let probe = probe_lock_memory_privilege_os();
    PREINIT_PAGE_MIN.store(probe.large_page_min_bytes, Ordering::Relaxed);
    PREINIT_LAST_ERR.store(probe.last_error, Ordering::Relaxed);
    PREINIT_STATE.store(if probe.privilege_granted { 2 } else { 1 }, Ordering::Release);
    probe
}

#[cfg(windows)]
fn probe_lock_memory_privilege_os() -> PrivilegeProbe {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, LUID, SetLastError};
    use windows_sys::Win32::Security::{
        AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED,
        TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Memory::GetLargePageMinimum;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    struct OwnedToken(HANDLE);
    impl Drop for OwnedToken {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was opened by `OpenProcessToken` and is closed once.
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    // UTF-16 NUL-terminated `"SeLockMemoryPrivilege\0"`.
    const SE_LOCK_MEMORY_WIDE: [u16; 22] = [
        b'S' as u16, b'e' as u16, b'L' as u16, b'o' as u16, b'c' as u16, b'k' as u16,
        b'M' as u16, b'e' as u16, b'm' as u16, b'o' as u16, b'r' as u16, b'y' as u16,
        b'P' as u16, b'r' as u16, b'i' as u16, b'v' as u16, b'i' as u16, b'l' as u16,
        b'e' as u16, b'g' as u16, b'e' as u16, 0,
    ];

    // SAFETY: `GetLargePageMinimum` takes no arguments and returns 0 if unsupported.
    let min_bytes = unsafe { GetLargePageMinimum() };
    if min_bytes < DEFAULT_LARGE_PAGE_BYTES || !min_bytes.is_power_of_two() {
        return classify_privilege_outcome(false, 0, min_bytes);
    }

    let mut raw_token: HANDLE = std::ptr::null_mut();
    // SAFETY: queries current process pseudo-handle for an adjustable token handle.
    let opened = unsafe {
        OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
            &mut raw_token,
        )
    };
    if opened == 0 || raw_token.is_null() {
        // SAFETY: reads thread-local Win32 last-error code immediately after failure.
        let err = unsafe { GetLastError() };
        return classify_privilege_outcome(false, if err == 0 { 1 } else { err }, min_bytes);
    }
    let token = OwnedToken(raw_token);

    let mut luid = LUID { LowPart: 0, HighPart: 0 };
    // SAFETY: `SE_LOCK_MEMORY_WIDE` is NUL-terminated UTF-16 and `luid` is writable.
    let looked_up = unsafe {
        LookupPrivilegeValueW(std::ptr::null(), SE_LOCK_MEMORY_WIDE.as_ptr(), &mut luid)
    };
    if looked_up == 0 {
        // SAFETY: reads thread-local Win32 last-error code immediately after failure.
        let err = unsafe { GetLastError() };
        return classify_privilege_outcome(false, if err == 0 { 1 } else { err }, min_bytes);
    }

    let tp = TOKEN_PRIVILEGES {
        PrivilegeCount: 1,
        Privileges: [LUID_AND_ATTRIBUTES {
            Luid: luid,
            Attributes: SE_PRIVILEGE_ENABLED,
        }],
    };
    // SAFETY: clears thread-local error before `AdjustTokenPrivileges` so
    // `ERROR_NOT_ALL_ASSIGNED` is unambiguously detected afterwards.
    let (adjust_ok, last_err) = unsafe {
        SetLastError(0);
        let ok = AdjustTokenPrivileges(
            token.0,
            0,
            &tp,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ) != 0;
        let err = GetLastError();
        (ok, err)
    };
    classify_privilege_outcome(adjust_ok, last_err, min_bytes)
}

#[cfg(not(windows))]
fn probe_lock_memory_privilege_os() -> PrivilegeProbe {
    PrivilegeProbe {
        large_page_min_bytes: 0,
        privilege_granted: false,
        last_error: 0,
    }
}

/// Zero-heap-allocation pre-`main` probe called from `.CRT$XIM` (before `mimalloc`'s
/// `.CRT$XIU` initializer) so `mi_option_allow_large_os_pages` is enabled **only**
/// when `LARP_LARGE_PAGES=auto|1` (or `W7-MIMALLOC-LARGEPAGES=1`) AND
/// `SeLockMemoryPrivilege` + `GetLargePageMinimum()` succeed.
#[cfg(windows)]
pub fn preinit_probe_raw() -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetEnvironmentVariableW(lpName: *const u16, lpBuffer: *mut u16, nSize: u32) -> u32;
    }

    // "LARP_LARGE_PAGES\0"
    const ENV_WIDE: [u16; 17] = [
        b'L' as u16, b'A' as u16, b'R' as u16, b'P' as u16, b'_' as u16,
        b'L' as u16, b'A' as u16, b'R' as u16, b'G' as u16, b'E' as u16, b'_' as u16,
        b'P' as u16, b'A' as u16, b'G' as u16, b'E' as u16, b'S' as u16, 0,
    ];
    // "LARP_OPT_ACTIVE\0"
    const OPT_ENV_WIDE: [u16; 16] = [
        b'L' as u16, b'A' as u16, b'R' as u16, b'P' as u16, b'_' as u16,
        b'O' as u16, b'P' as u16, b'T' as u16, b'_' as u16,
        b'A' as u16, b'C' as u16, b'T' as u16, b'I' as u16, b'V' as u16, b'E' as u16, 0,
    ];

    fn trim_wide(mut s: &[u16]) -> &[u16] {
        while let Some(&c) = s.first() {
            if matches!(c, 0x09 | 0x0A | 0x0D | 0x20) {
                s = &s[1..];
            } else {
                break;
            }
        }
        while let Some(&c) = s.last() {
            if matches!(c, 0x09 | 0x0A | 0x0D | 0x20) {
                s = &s[..s.len() - 1];
            } else {
                break;
            }
        }
        s
    }

    fn eq_ascii_icase(wide: &[u16], ascii: &[u8]) -> bool {
        if wide.len() != ascii.len() {
            return false;
        }
        for (&w, &a) in wide.iter().zip(ascii) {
            if w > 0x7F || !(w as u8).eq_ignore_ascii_case(&a) {
                return false;
            }
        }
        true
    }

    let mut buf = [0u16; 64];
    // SAFETY: `ENV_WIDE` is NUL-terminated and `buf` has capacity 64 u16s.
    let len = unsafe { GetEnvironmentVariableW(ENV_WIDE.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    let want = if len > 0 && len < buf.len() {
        let trimmed = trim_wide(&buf[..len]);
        if trimmed.is_empty() {
            None
        } else if eq_ascii_icase(trimmed, b"auto")
            || eq_ascii_icase(trimmed, b"1")
            || eq_ascii_icase(trimmed, b"on")
            || eq_ascii_icase(trimmed, b"true")
            || eq_ascii_icase(trimmed, b"yes")
        {
            Some(true)
        } else {
            Some(false)
        }
    } else if len >= buf.len() {
        Some(false)
    } else {
        None
    };

    let should_probe = match want {
        Some(v) => v,
        None => {
            let mut obuf = [0u16; 512];
            // SAFETY: `OPT_ENV_WIDE` is NUL-terminated and `obuf` has capacity 512 u16s.
            let olen = unsafe {
                GetEnvironmentVariableW(OPT_ENV_WIDE.as_ptr(), obuf.as_mut_ptr(), obuf.len() as u32)
            } as usize;
            if olen > 0 && olen < obuf.len() {
                obuf[..olen]
                    .split(|&c| c == b',' as u16)
                    .map(trim_wide)
                    .any(|entry| eq_ascii_icase(entry, b"W7-MIMALLOC-LARGEPAGES=1"))
            } else {
                false
            }
        }
    };

    if !should_probe {
        return false;
    }
    enable_lock_memory_privilege().privilege_granted
}

#[cfg(not(windows))]
pub fn preinit_probe_raw() -> bool {
    false
}

/// Parses `LARP_OPT_ACTIVE` comma-separated tokens for `W7-MIMALLOC-LARGEPAGES[=1]`.
fn opt_active_enables_large_pages(raw: Option<&str>) -> bool {
    raw.is_some_and(|list| {
        list.split(',').any(|tok| {
            let t = tok.trim();
            t == OPT_ID
                || t.strip_prefix(OPT_ID)
                    .and_then(|rest| rest.strip_prefix('='))
                    .is_some_and(|val| {
                        matches!(
                            val.trim().to_ascii_lowercase().as_str(),
                            "1" | "on" | "true" | "yes"
                        )
                    })
        })
    })
}

/// Computes and caches the process-wide [`LargePagesStatus`], logging the result once.
pub fn status() -> LargePagesStatus {
    *STATUS.get_or_init(|| {
        let opt_on = opt_active_enables_large_pages(std::env::var("LARP_OPT_ACTIVE").ok().as_deref())
            || std::env::var(OPT_ID)
                .ok()
                .as_deref()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
        let mode = parse_mode(std::env::var_os(ENV).as_deref(), opt_on);
        if mode == LargePageMode::Off {
            tracing::info!(
                mode = "off",
                "large pages: disabled (LARP_LARGE_PAGES=0 default)"
            );
            return LargePagesStatus {
                mode,
                large_page_min_bytes: 0,
                privilege_granted: false,
                last_error: 0,
                mimalloc_enabled: false,
            };
        }
        let probe = enable_lock_memory_privilege();
        let mimalloc_enabled = MIMALLOC_LARGE_ARMED.load(Ordering::Acquire) && probe.privilege_granted;
        let resolved = LargePagesStatus {
            mode,
            large_page_min_bytes: probe.large_page_min_bytes,
            privilege_granted: probe.privilege_granted,
            last_error: probe.last_error,
            mimalloc_enabled,
        };
        if resolved.active() {
            tracing::info!(
                ?mode,
                large_page_kib = resolved.large_page_min_bytes >> 10,
                mimalloc_large_os_pages = resolved.mimalloc_enabled,
                "large pages: 2 MiB MEM_LARGE_PAGES active (SeLockMemoryPrivilege enabled)"
            );
        } else if mode == LargePageMode::On {
            tracing::warn!(
                ?mode,
                large_page_min_bytes = resolved.large_page_min_bytes,
                last_error = resolved.last_error,
                "large pages: SeLockMemoryPrivilege or 2 MiB support unavailable; falling back cleanly to 4 KiB pages"
            );
        } else {
            tracing::info!(
                ?mode,
                large_page_min_bytes = resolved.large_page_min_bytes,
                last_error = resolved.last_error,
                "large pages: auto probe found no SeLockMemoryPrivilege; using normal 4 KiB pages"
            );
        }
        resolved
    })
}

/// Initializes and logs large-page status right after `logging::init()`.
pub fn init() -> LargePagesStatus {
    status()
}

/// Fast check whether 2 MiB large pages are active in this process.
#[inline]
pub fn is_active() -> bool {
    status().active()
}

/// Attempts a direct `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE)`
/// rounded up to `GetLargePageMinimum()` when `min_bytes >= 2 MiB` and large pages are active.
///
/// Returns `Some((ptr, rounded_bytes))` on success, or `None` (never panicking or leaking) so the
/// caller falls back to its normal 4 KiB allocator.
pub fn try_virtual_alloc_large(min_bytes: usize) -> Option<(NonNull<u8>, usize)> {
    let st = status();
    if !st.active() || min_bytes < st.large_page_min_bytes {
        return None;
    }
    try_virtual_alloc_large_raw(min_bytes, st.large_page_min_bytes)
}

#[cfg(windows)]
fn try_virtual_alloc_large_raw(min_bytes: usize, page_min: usize) -> Option<(NonNull<u8>, usize)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    let rounded = round_up_large_page(min_bytes, page_min)?;
    // SAFETY: anonymous fresh reservation+commit in an exact multiple of `GetLargePageMinimum()`;
    // returns null on privilege/contiguity failure with zero side effects.
    let ptr = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            rounded,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
            PAGE_READWRITE,
        )
    };
    let ptr = NonNull::new(ptr.cast::<u8>())?;
    LARGE_ALLOC_OK.fetch_add(1, Ordering::Relaxed);
    LARGE_ALLOC_BYTES.fetch_add(rounded as u64, Ordering::Relaxed);
    Some((ptr, rounded))
}

#[cfg(not(windows))]
fn try_virtual_alloc_large_raw(_min_bytes: usize, _page_min: usize) -> Option<(NonNull<u8>, usize)> {
    None
}

#[cfg(windows)]
const GUEST_ENV: &str = "LARP_GUEST_LARGE_PAGES";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuestPageFallback {
    Disabled,
    IneligibleSize,
    UnsupportedPageSize,
    PrivilegeUnavailable(u32),
    AllocationFailed(u32),
}

#[cfg(any(windows, test))]
fn guest_mode(mode: Option<&OsStr>) -> LargePageMode {
    let Some(mode) = mode else {
        return LargePageMode::Auto;
    };
    match mode.to_str().map(|word| word.trim().to_ascii_lowercase()).as_deref() {
        Some("auto") => LargePageMode::Auto,
        Some("1" | "on" | "true" | "yes") => LargePageMode::On,
        _ => LargePageMode::Off,
    }
}

#[cfg(windows)]
fn guest_enabled() -> bool {
    static MODE: OnceLock<LargePageMode> = OnceLock::new();
    *MODE.get_or_init(|| guest_mode(std::env::var_os(GUEST_ENV).as_deref())) != LargePageMode::Off
}

/// Attempts a whole-release guest RAM slab. The caller must own the entire
/// allocation and must never subcommit, decommit, protect, or write-watch it.
#[cfg(windows)]
pub fn try_guest_slab(bytes: usize) -> Result<(NonNull<u8>, usize), GuestPageFallback> {
    use windows_sys::Win32::Foundation::{ERROR_GEN_FAILURE, GetLastError};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };

    // The guest switch is independent of LARP_LARGE_PAGES, which controls
    // the host allocator and explicit host buffers.
    if !guest_enabled() {
        return Err(GuestPageFallback::Disabled);
    }
    let size = round_up_large_page(bytes, DEFAULT_LARGE_PAGE_BYTES)
        .filter(|_| bytes >= DEFAULT_LARGE_PAGE_BYTES)
        .ok_or(GuestPageFallback::IneligibleSize)?;
    // A fragmented machine can be slow to reject a locked-page request.
    // Once Windows refuses one, keep subsequent guest allocations on the fast fallback.
    static ALLOCATION_ERROR: AtomicU32 = AtomicU32::new(0);
    let error = ALLOCATION_ERROR.load(Ordering::Relaxed);
    if error != 0 {
        return Err(GuestPageFallback::AllocationFailed(error));
    }
    let probe = enable_lock_memory_privilege();
    if probe.large_page_min_bytes != DEFAULT_LARGE_PAGE_BYTES {
        return Err(GuestPageFallback::UnsupportedPageSize);
    }
    if !probe.privilege_granted {
        return Err(GuestPageFallback::PrivilegeUnavailable(probe.last_error));
    }
    // SAFETY: allocates a fresh, aligned slab in one reserve+commit operation.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            size,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
            PAGE_READWRITE,
        )
    };
    match NonNull::new(at.cast()) {
        Some(at) => Ok((at, size)),
        None => {
            // SAFETY: captures the error of the immediately preceding allocation.
            let error = unsafe { GetLastError() };
            let error = if error == 0 { ERROR_GEN_FAILURE } else { error };
            ALLOCATION_ERROR.store(error, Ordering::Relaxed);
            Err(GuestPageFallback::AllocationFailed(error))
        }
    }
}

#[cfg(windows)]
struct GuestStartup {
    large_bytes: usize,
    standard_bytes: usize,
    fallback: Option<GuestPageFallback>,
    logged: bool,
}

#[cfg(windows)]
static GUEST_STARTUP: std::sync::Mutex<GuestStartup> = std::sync::Mutex::new(GuestStartup {
    large_bytes: 0,
    standard_bytes: 0,
    fallback: None,
    logged: false,
});

/// Records the guest slab and aperture commits made before first present.
#[cfg(windows)]
pub fn record_guest_commit(standard_bytes: usize, large_bytes: usize, fallback: Option<GuestPageFallback>) {
    let mut startup = GUEST_STARTUP.lock().unwrap_or_else(|e| e.into_inner());
    if startup.logged {
        return;
    }
    startup.standard_bytes = startup.standard_bytes.saturating_add(standard_bytes);
    startup.large_bytes = startup.large_bytes.saturating_add(large_bytes);
    if startup.fallback.is_none() {
        startup.fallback = fallback;
    }
}

/// Logs the guest allocation totals once at first present.
#[cfg(windows)]
#[inline(never)]
pub fn log_guest_startup() {
    use windows_sys::Win32::Foundation::{ERROR_NO_SYSTEM_RESOURCES, ERROR_PRIVILEGE_NOT_HELD};

    let mut startup = GUEST_STARTUP.lock().unwrap_or_else(|e| e.into_inner());
    if startup.logged {
        return;
    }
    startup.logged = true;
    let (large, standard, fallback) = (startup.large_bytes, startup.standard_bytes, startup.fallback);
    drop(startup);
    let reason = match fallback {
        Some(GuestPageFallback::AllocationFailed(ERROR_NO_SYSTEM_RESOURCES)) => "insufficient_system_resources",
        Some(GuestPageFallback::AllocationFailed(ERROR_PRIVILEGE_NOT_HELD) | GuestPageFallback::PrivilegeUnavailable(_)) => "privilege_unavailable",
        Some(GuestPageFallback::AllocationFailed(_)) => "allocation_failed",
        Some(GuestPageFallback::UnsupportedPageSize) => "unsupported_page_size",
        Some(GuestPageFallback::Disabled) => "disabled",
        Some(GuestPageFallback::IneligibleSize) => "ineligible_size",
        None if !guest_enabled() => "disabled",
        None if large == 0 => "no_eligible_slabs",
        None => "none",
    };
    tracing::info!(
        large_page_mib = large as f64 / (1 << 20) as f64,
        standard_4k_mib = standard as f64 / (1 << 20) as f64,
        fallback_reason = reason,
        "guest RAM startup page allocation bytes"
    );
}

/// Frees a block previously returned by [`try_virtual_alloc_large`].
///
/// # Safety
/// `ptr` must be the base address returned by [`try_virtual_alloc_large`] and not yet freed.
#[cfg(windows)]
pub unsafe fn free_virtual_alloc_large(ptr: NonNull<u8>) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: caller guarantees `ptr` is a live `VirtualAlloc` base address; `dwSize` is 0 for `MEM_RELEASE`.
    unsafe {
        VirtualFree(ptr.as_ptr().cast(), 0, MEM_RELEASE);
    }
}

#[cfg(not(windows))]
pub unsafe fn free_virtual_alloc_large(_ptr: NonNull<u8>) {}

/// RAII non-write-watched virtual memory buffer that uses 2 MiB `MEM_LARGE_PAGES`
/// when permitted and falls back cleanly to 4 KiB `VirtualAlloc` pages otherwise.
pub struct VirtualBuffer {
    ptr: NonNull<u8>,
    len: usize,
    allocated_len: usize,
    is_large_page: bool,
}

// SAFETY: `VirtualBuffer` exclusively owns its `VirtualAlloc` region of `u8` bytes.
unsafe impl Send for VirtualBuffer {}
// SAFETY: Shared `&VirtualBuffer` access only hands out `&[u8]`.
unsafe impl Sync for VirtualBuffer {}

impl VirtualBuffer {
    /// Allocates `len` zero-initialized bytes, using 2 MiB `MEM_LARGE_PAGES` if
    /// `LARP_LARGE_PAGES=auto|1` is active and `len >= 2 MiB`, otherwise 4 KiB pages.
    pub fn alloc(len: usize) -> io::Result<Self> {
        let try_large = is_active() && len >= DEFAULT_LARGE_PAGE_BYTES;
        Self::alloc_with_options(len, try_large, MEM_RESERVE_FLAG | MEM_COMMIT_FLAG, false)
    }

    /// Allocates `len` zero-initialized bytes, explicitly attempting 2 MiB `MEM_LARGE_PAGES`
    /// (subject to non-`MEM_WRITE_WATCH` / non-partial-decommit guardrails) and falling back
    /// cleanly to 4 KiB pages whenever `SeLockMemoryPrivilege` or contiguous 2 MiB frames are unavailable.
    pub fn alloc_with_options(
        len: usize,
        try_large: bool,
        alloc_type: u32,
        partial_decommit: bool,
    ) -> io::Result<Self> {
        let raw_len = len.max(1);
        let eligible = try_large && can_use_large_pages_for_virtual_alloc(alloc_type, partial_decommit);
        if eligible {
            let probe = enable_lock_memory_privilege();
            let page_min = if probe.large_page_min_bytes >= DEFAULT_LARGE_PAGE_BYTES
                && probe.large_page_min_bytes.is_power_of_two()
            {
                probe.large_page_min_bytes
            } else {
                DEFAULT_LARGE_PAGE_BYTES
            };
            if probe.privilege_granted
                && let Some((ptr, allocated_len)) = try_virtual_alloc_large_raw(raw_len, page_min)
            {
                return Ok(Self {
                    ptr,
                    len,
                    allocated_len,
                    is_large_page: true,
                });
            }
            FALLBACK_4K_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        Self::alloc_normal_4k(len, raw_len)
    }

    #[cfg(windows)]
    fn alloc_normal_4k(len: usize, raw_len: usize) -> io::Result<Self> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let allocated_len = raw_len
            .checked_next_multiple_of(NORMAL_PAGE_BYTES)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "VirtualBuffer size overflow"))?;
        // SAFETY: anonymous fresh 4 KiB `MEM_RESERVE | MEM_COMMIT` allocation.
        let raw = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                allocated_len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
        Ok(Self {
            ptr,
            len,
            allocated_len,
            is_large_page: false,
        })
    }

    #[cfg(not(windows))]
    fn alloc_normal_4k(len: usize, raw_len: usize) -> io::Result<Self> {
        let allocated_len = raw_len
            .checked_next_multiple_of(NORMAL_PAGE_BYTES)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "VirtualBuffer size overflow"))?;
        let layout = std::alloc::Layout::from_size_align(allocated_len, NORMAL_PAGE_BYTES)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid layout"))?;
        // SAFETY: `allocated_len >= NORMAL_PAGE_BYTES > 0`.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "alloc_zeroed failed"))?;
        Ok(Self {
            ptr,
            len,
            allocated_len,
            is_large_page: false,
        })
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn allocated_len(&self) -> usize {
        self.allocated_len
    }

    #[inline]
    pub const fn is_large_page(&self) -> bool {
        self.is_large_page
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.allocated_len >= self.len` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `self.len` initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl std::ops::Deref for VirtualBuffer {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for VirtualBuffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for VirtualBuffer {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: `self.ptr` is the base address returned by `VirtualAlloc` and owned exclusively by `self`.
            unsafe {
                VirtualFree(self.ptr.as_ptr().cast(), 0, MEM_RELEASE);
            }
        }
        #[cfg(not(windows))]
        {
            if let Ok(layout) = std::alloc::Layout::from_size_align(self.allocated_len, NORMAL_PAGE_BYTES) {
                // SAFETY: allocated with `alloc_zeroed(layout)` in `alloc_normal_4k`.
                unsafe {
                    std::alloc::dealloc(self.ptr.as_ptr(), layout);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_active_token_parser_matches_w7_entry() {
        assert!(!opt_active_enables_large_pages(None));
        assert!(!opt_active_enables_large_pages(Some("W5-LOCK-SHARD=1,W7-MIMALLOC-LARGEPAGES=0")));
        assert!(opt_active_enables_large_pages(Some("W5-LOCK-SHARD=1, W7-MIMALLOC-LARGEPAGES=1")));
        assert!(opt_active_enables_large_pages(Some("W7-MIMALLOC-LARGEPAGES")));
    }

    #[test]
    fn guest_mode_defaults_to_auto_and_accepts_explicit_overrides() {
        assert_eq!(guest_mode(None), LargePageMode::Auto);
        assert_eq!(guest_mode(Some(OsStr::new(" Auto "))), LargePageMode::Auto);
        assert_eq!(guest_mode(Some(OsStr::new("1"))), LargePageMode::On);
        for off in ["0", "false", "", "unknown"] {
            assert_eq!(guest_mode(Some(OsStr::new(off))), LargePageMode::Off);
        }
    }

    #[test]
    fn mode_parser_handles_off_auto_on_opt_and_unknown_words() {
        assert_eq!(parse_mode(None, false), LargePageMode::Off);
        assert_eq!(parse_mode(None, true), LargePageMode::Auto);
        assert_eq!(parse_mode(Some(OsStr::new("   ")), true), LargePageMode::Auto);
        for off in ["0", "off", "OFF", "false", "No", " 0\r"] {
            assert_eq!(parse_mode(Some(OsStr::new(off)), true), LargePageMode::Off, "{off:?}");
        }
        for auto in ["auto", "AUTO", " Auto "] {
            assert_eq!(parse_mode(Some(OsStr::new(auto)), false), LargePageMode::Auto, "{auto:?}");
        }
        for on in ["1", "on", "TRUE", "yes", " 1 "] {
            assert_eq!(parse_mode(Some(OsStr::new(on)), false), LargePageMode::On, "{on:?}");
        }
        for bad in ["2", "huge", "disabled", "1g"] {
            assert_eq!(parse_mode(Some(OsStr::new(bad)), true), LargePageMode::Off, "{bad:?}");
        }
    }

    #[test]
    fn privilege_classifier_rejects_not_all_assigned_and_bad_page_sizes() {
        // Win32 AdjustTokenPrivileges returns TRUE with ERROR_NOT_ALL_ASSIGNED (1300) when unprivileged!
        let unpriv = classify_privilege_outcome(
            true,
            ERROR_NOT_ALL_ASSIGNED_CODE,
            DEFAULT_LARGE_PAGE_BYTES,
        );
        assert!(!unpriv.privilege_granted);
        assert_eq!(unpriv.last_error, ERROR_NOT_ALL_ASSIGNED_CODE);

        let zero_page = classify_privilege_outcome(true, 0, 0);
        assert!(!zero_page.privilege_granted);

        let small_page = classify_privilege_outcome(true, 0, 4096);
        assert!(!small_page.privilege_granted);

        let non_pow2 = classify_privilege_outcome(true, 0, 3 << 20);
        assert!(!non_pow2.privilege_granted);

        let granted = classify_privilege_outcome(true, 0, DEFAULT_LARGE_PAGE_BYTES);
        assert!(granted.privilege_granted);
        assert_eq!(granted.large_page_min_bytes, DEFAULT_LARGE_PAGE_BYTES);
    }

    #[test]
    fn live_token_privilege_probe_never_panics_and_is_idempotent() {
        let first = enable_lock_memory_privilege();
        let second = enable_lock_memory_privilege();
        assert_eq!(first, second);
        if first.privilege_granted {
            assert!(first.large_page_min_bytes >= DEFAULT_LARGE_PAGE_BYTES);
            assert!(first.large_page_min_bytes.is_power_of_two());
            assert_eq!(first.last_error, 0);
        }
    }

    #[test]
    fn round_up_large_page_aligns_to_2mib_and_guards_overflow() {
        let two_mib = DEFAULT_LARGE_PAGE_BYTES;
        assert_eq!(round_up_large_page(0, two_mib), None);
        assert_eq!(round_up_large_page(1, two_mib), Some(two_mib));
        assert_eq!(round_up_large_page(two_mib, two_mib), Some(two_mib));
        assert_eq!(round_up_large_page(two_mib + 1, two_mib), Some(2 * two_mib));
        assert_eq!(round_up_large_page(63 << 20, two_mib), Some(64 << 20));
        assert_eq!(round_up_large_page(1, 4096), None);
        assert_eq!(round_up_large_page(1, 3 << 20), None);
        assert_eq!(round_up_large_page(usize::MAX, two_mib), None);
    }

    #[test]
    fn virtual_alloc_guardrail_rejects_write_watch_placeholder_and_partial_decommit() {
        let rw = MEM_RESERVE_FLAG | MEM_COMMIT_FLAG;
        assert!(can_use_large_pages_for_virtual_alloc(rw, false));
        // pager.rs / xmem.rs MEM_WRITE_WATCH arenas MUST be rejected:
        assert!(!can_use_large_pages_for_virtual_alloc(rw | MEM_WRITE_WATCH_FLAG, false));
        assert!(!can_use_large_pages_for_virtual_alloc(MEM_RESERVE_FLAG | MEM_WRITE_WATCH_FLAG, false));
        // 64 KiB physical-page placeholders MUST be rejected:
        assert!(!can_use_large_pages_for_virtual_alloc(rw | MEM_RESERVE_PLACEHOLDER_FLAG, false));
        // Partial 64 KiB MEM_DECOMMIT arenas MUST be rejected:
        assert!(!can_use_large_pages_for_virtual_alloc(rw, true));
        // Reserve-only or commit-only calls MUST be rejected:
        assert!(!can_use_large_pages_for_virtual_alloc(MEM_RESERVE_FLAG, false));
        assert!(!can_use_large_pages_for_virtual_alloc(MEM_COMMIT_FLAG, false));
    }

    #[test]
    fn virtual_buffer_enforces_guardrails_and_falls_back_cleanly_to_4k() {
        // 1. Even with try_large = true, MEM_WRITE_WATCH must force normal 4 KiB pages.
        let mut watched_guard = VirtualBuffer::alloc_with_options(
            4 << 20,
            true,
            MEM_RESERVE_FLAG | MEM_COMMIT_FLAG | MEM_WRITE_WATCH_FLAG,
            false,
        )
        .expect("fallback 4K alloc succeeds");
        assert!(!watched_guard.is_large_page(), "MEM_WRITE_WATCH must never take MEM_LARGE_PAGES");
        assert_eq!(watched_guard.len(), 4 << 20);
        watched_guard.as_mut_slice()[0] = 0x5A;
        watched_guard.as_mut_slice()[(4 << 20) - 1] = 0xA5;
        assert_eq!(watched_guard[0], 0x5A);
        assert_eq!(watched_guard[(4 << 20) - 1], 0xA5);

        // 2. Partial decommit must also force normal 4 KiB pages.
        let partial_guard = VirtualBuffer::alloc_with_options(
            2 << 20,
            true,
            MEM_RESERVE_FLAG | MEM_COMMIT_FLAG,
            true,
        )
        .expect("partial-decommit fallback 4K alloc succeeds");
        assert!(!partial_guard.is_large_page());

        // 3. Valid non-write-watched 3 MiB request with try_large = true must succeed
        // (either 4 MiB large-page if privileged, or 3 MiB normal 4 KiB fallback if unprivileged/Wine).
        let mut buf = VirtualBuffer::alloc_with_options(
            3 << 20,
            true,
            MEM_RESERVE_FLAG | MEM_COMMIT_FLAG,
            false,
        )
        .expect("3 MiB VirtualBuffer succeeds via large pages or 4K fallback");
        assert_eq!(buf.len(), 3 << 20);
        if buf.is_large_page() {
            assert_eq!(buf.allocated_len(), 4 << 20);
        } else {
            assert_eq!(buf.allocated_len(), 3 << 20);
        }
        // Verify zero-initialization and full-span touch across page boundaries.
        assert!(buf.iter().step_by(4096).all(|&b| b == 0));
        for idx in (0..buf.len()).step_by(65_536) {
            buf[idx] = (idx >> 16) as u8;
        }
        for idx in (0..buf.len()).step_by(65_536) {
            assert_eq!(buf[idx], (idx >> 16) as u8);
        }
    }
}
