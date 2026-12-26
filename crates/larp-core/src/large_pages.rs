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

/// Environment variable read by `mimalloc` during MSVC `.CRT$XLB` init to enable 2 MiB OS large pages.
pub const MIMALLOC_ENV: &str = "MIMALLOC_ALLOW_LARGE_OS_PAGES";

/// Legacy `mimalloc` environment alias for 2 MiB OS large pages.
pub const MIMALLOC_LEGACY_ENV: &str = "MIMALLOC_LARGE_OS_PAGES";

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

/// `LARP_LARGE_PAGES` value that turns off every large-page path: host buffers, guest slabs,
/// guest arenas and the automatic mimalloc large OS pages.
pub const OFF_ALL: &str = "off-all";

const WORDS: [&str; 10] = ["0", "off", "false", "no", "auto", "1", "on", "true", "yes", OFF_ALL];

/// Whether a `LARP_LARGE_PAGES` value is the [`OFF_ALL`] global kill switch.
pub fn is_off_all(env_val: Option<&OsStr>) -> bool {
    env_val.is_some_and(|v| v.to_string_lossy().trim().eq_ignore_ascii_case(OFF_ALL))
}

#[cfg(windows)]
fn off_all() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| is_off_all(std::env::var_os(ENV).as_deref()))
}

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
        Some("0" | "off" | "false" | "no" | OFF_ALL) | None => LargePageMode::Off,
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
static MIMALLOC_LARGE_OPTION: AtomicBool = AtomicBool::new(false);

static STATUS: OnceLock<LargePagesStatus> = OnceLock::new();

/// Current direct large-page allocation telemetry counters.
pub fn stats() -> LargePageStats {
    LargePageStats {
        large_alloc_ok: LARGE_ALLOC_OK.load(Ordering::Relaxed),
        large_alloc_bytes: LARGE_ALLOC_BYTES.load(Ordering::Relaxed),
        fallback_4k_count: FALLBACK_4K_COUNT.load(Ordering::Relaxed),
    }
}

/// Records the option read back from mimalloc after its Windows TLS callback.
pub fn record_mimalloc_option(enabled: bool) {
    MIMALLOC_LARGE_OPTION.store(enabled, Ordering::Release);
}

/// Attempts to enable `SeLockMemoryPrivilege` on the current process token and query
/// `GetLargePageMinimum()` without panicking or crashing when unprivileged (e.g. Wine).
pub fn enable_lock_memory_privilege() -> PrivilegeProbe {
    if let Some(cached) = cached_privilege_probe() {
        return cached;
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

/// Least physical RAM, in MiB as Windows reports it, for automatic mimalloc large OS pages:
/// a 24 GiB host less what firmware and the kernel hold back.
pub const MIMALLOC_LARGE_MIN_RAM_MIB: u64 = 23 * 1024;

/// Least available commit for automatic mimalloc large OS pages: 4 GiB plus one capped arena.
pub const MIMALLOC_LARGE_MIN_COMMIT_BYTES: u64 = (4 << 30) + MIMALLOC_AUTO_ARENA_BYTES as u64;

/// The one large-page region the automatic mode hands mimalloc; later growth stays pageable.
pub const MIMALLOC_AUTO_ARENA_BYTES: usize = 256 << 20;

/// Why automatic mimalloc large OS pages stayed off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MimallocOffReason {
    OffAll,
    Switch,
    Privilege,
    Ram,
    Commit,
    Alloc,
    Register,
}

/// The pre-CRT decision on mimalloc's `allow_large_os_pages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MimallocLarge {
    Undecided,
    AutoPending,
    AutoOn,
    AutoOff(MimallocOffReason),
    EnvOn,
    EnvOff,
}

impl MimallocLarge {
    /// Whether the decision sets the `allow_large_os_pages` default to 1.
    pub const fn sets_large_pages(self) -> bool {
        matches!(self, Self::EnvOn)
    }

    /// The decision as logged: `auto-on`, `auto-off(<reason>)`, `env-on` or `env-off`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Undecided => "undecided",
            Self::AutoPending => "auto-pending",
            Self::AutoOn => "auto-on",
            Self::AutoOff(MimallocOffReason::OffAll) => "auto-off(off-all)",
            Self::AutoOff(MimallocOffReason::Switch) => "auto-off(switch)",
            Self::AutoOff(MimallocOffReason::Privilege) => "auto-off(privilege)",
            Self::AutoOff(MimallocOffReason::Ram) => "auto-off(ram)",
            Self::AutoOff(MimallocOffReason::Commit) => "auto-off(commit)",
            Self::AutoOff(MimallocOffReason::Alloc) => "auto-off(alloc_failed)",
            Self::AutoOff(MimallocOffReason::Register) => "auto-off(register_failed)",
            Self::EnvOn => "env-on",
            Self::EnvOff => "env-off",
        }
    }

    const fn code(self) -> u8 {
        match self {
            Self::Undecided => 0,
            Self::AutoOn => 1,
            Self::AutoOff(MimallocOffReason::OffAll) => 2,
            Self::AutoOff(MimallocOffReason::Switch) => 3,
            Self::AutoOff(MimallocOffReason::Privilege) => 4,
            Self::AutoOff(MimallocOffReason::Ram) => 5,
            Self::AutoOff(MimallocOffReason::Commit) => 6,
            Self::EnvOn => 7,
            Self::EnvOff => 8,
            Self::AutoPending => 9,
            Self::AutoOff(MimallocOffReason::Alloc) => 10,
            Self::AutoOff(MimallocOffReason::Register) => 11,
        }
    }

    const fn from_code(code: u8) -> Self {
        match code {
            1 => Self::AutoOn,
            2 => Self::AutoOff(MimallocOffReason::OffAll),
            3 => Self::AutoOff(MimallocOffReason::Switch),
            4 => Self::AutoOff(MimallocOffReason::Privilege),
            5 => Self::AutoOff(MimallocOffReason::Ram),
            6 => Self::AutoOff(MimallocOffReason::Commit),
            7 => Self::EnvOn,
            8 => Self::EnvOff,
            9 => Self::AutoPending,
            10 => Self::AutoOff(MimallocOffReason::Alloc),
            11 => Self::AutoOff(MimallocOffReason::Register),
            _ => Self::Undecided,
        }
    }
}

/// What `LARP_LARGE_PAGES` says about mimalloc large OS pages before the CRT runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LarpLargeSwitch {
    Auto,
    On,
    Off,
    OffAll,
}

/// Reads a `LARP_LARGE_PAGES` value: unset, empty or `auto` is [`LarpLargeSwitch::Auto`].
pub fn larp_large_switch(value: Option<&[u8]>) -> LarpLargeSwitch {
    let Some(value) = value.map(<[u8]>::trim_ascii).filter(|v| !v.is_empty()) else {
        return LarpLargeSwitch::Auto;
    };
    if value.eq_ignore_ascii_case(OFF_ALL.as_bytes()) {
        LarpLargeSwitch::OffAll
    } else if value.eq_ignore_ascii_case(b"auto") {
        LarpLargeSwitch::Auto
    } else if [&b"1"[..], b"on", b"true", b"yes"].iter().any(|word| value.eq_ignore_ascii_case(word)) {
        LarpLargeSwitch::On
    } else {
        LarpLargeSwitch::Off
    }
}

/// Decides mimalloc large OS pages from the environment alone: an explicit mimalloc variable,
/// then `off-all` and `LARP_LARGE_PAGES` (or the W7 opt token), else [`MimallocLarge::AutoPending`].
pub const fn decide_mimalloc_switch(mimalloc_env: Option<bool>, switch: LarpLargeSwitch, opt_forced: bool) -> MimallocLarge {
    match (mimalloc_env, switch) {
        (Some(true), _) => MimallocLarge::EnvOn,
        (Some(false), _) => MimallocLarge::EnvOff,
        (None, LarpLargeSwitch::OffAll) => MimallocLarge::AutoOff(MimallocOffReason::OffAll),
        (None, LarpLargeSwitch::Off) => MimallocLarge::AutoOff(MimallocOffReason::Switch),
        (None, LarpLargeSwitch::On) => MimallocLarge::EnvOn,
        (None, LarpLargeSwitch::Auto) if opt_forced => MimallocLarge::EnvOn,
        (None, LarpLargeSwitch::Auto) => MimallocLarge::AutoPending,
    }
}

/// The automatic gates for the mimalloc arena: `probe` grants 2 MiB pages, then `memory`
/// reports (total RAM MiB, available commit bytes) of at least [`MIMALLOC_LARGE_MIN_RAM_MIB`]
/// and [`MIMALLOC_LARGE_MIN_COMMIT_BYTES`].
pub fn decide_mimalloc_auto(
    probe: impl FnOnce() -> PrivilegeProbe,
    memory: impl FnOnce() -> Option<(u64, u64)>,
) -> MimallocLarge {
    let probe = probe();
    if !probe.privilege_granted || probe.large_page_min_bytes != DEFAULT_LARGE_PAGE_BYTES {
        return MimallocLarge::AutoOff(MimallocOffReason::Privilege);
    }
    let (ram_mib, commit_bytes) = memory().unwrap_or((0, 0));
    if ram_mib < MIMALLOC_LARGE_MIN_RAM_MIB {
        MimallocLarge::AutoOff(MimallocOffReason::Ram)
    } else if commit_bytes < MIMALLOC_LARGE_MIN_COMMIT_BYTES {
        MimallocLarge::AutoOff(MimallocOffReason::Commit)
    } else {
        MimallocLarge::AutoOn
    }
}

static MIMALLOC_DECISION: AtomicU8 = AtomicU8::new(0);
#[cfg(windows)]
static MIMALLOC_ARMING: AtomicBool = AtomicBool::new(false);
static MIMALLOC_ARENA_BASE: AtomicUsize = AtomicUsize::new(0);
static MIMALLOC_ARENA_LEN: AtomicUsize = AtomicUsize::new(0);
static CRT_PROBED: AtomicBool = AtomicBool::new(false);

/// The decision [`decide_mimalloc_before_crt`] made, [`MimallocLarge::Undecided`] before it ran.
pub fn mimalloc_large_decision() -> MimallocLarge {
    MimallocLarge::from_code(MIMALLOC_DECISION.load(Ordering::Acquire))
}

/// Whether the privilege probe had run by the end of the pre-CRT decision.
pub fn privilege_probed_before_crt() -> bool {
    CRT_PROBED.load(Ordering::Acquire)
}

/// The large-page region registered with mimalloc as its bounded automatic arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MimallocArena {
    pub base: usize,
    pub len: usize,
}

/// The registered automatic arena, if [`arm_mimalloc_arena`] registered one.
pub fn mimalloc_arena() -> Option<MimallocArena> {
    let len = MIMALLOC_ARENA_LEN.load(Ordering::Acquire);
    (len != 0).then(|| MimallocArena { base: MIMALLOC_ARENA_BASE.load(Ordering::Relaxed), len })
}

/// Settles an [`MimallocLarge::AutoPending`] decision: runs the gates, allocates one
/// [`MIMALLOC_AUTO_ARENA_BYTES`] region with `alloc` and hands it to `register`, releasing it
/// with `free` when registration fails. Any other decision is returned unchanged.
pub fn arm_mimalloc_arena_with(
    decision: MimallocLarge,
    probe: impl FnOnce() -> PrivilegeProbe,
    memory: impl FnOnce() -> Option<(u64, u64)>,
    alloc: impl FnOnce(usize) -> Option<NonNull<u8>>,
    register: impl FnOnce(NonNull<u8>, usize) -> bool,
    free: impl FnOnce(NonNull<u8>),
) -> (MimallocLarge, Option<MimallocArena>) {
    if decision != MimallocLarge::AutoPending {
        return (decision, None);
    }
    let gated = decide_mimalloc_auto(probe, memory);
    if gated != MimallocLarge::AutoOn {
        return (gated, None);
    }
    let Some(ptr) = alloc(MIMALLOC_AUTO_ARENA_BYTES) else {
        return (MimallocLarge::AutoOff(MimallocOffReason::Alloc), None);
    };
    if !register(ptr, MIMALLOC_AUTO_ARENA_BYTES) {
        free(ptr);
        return (MimallocLarge::AutoOff(MimallocOffReason::Register), None);
    }
    (MimallocLarge::AutoOn, Some(MimallocArena { base: ptr.as_ptr() as usize, len: MIMALLOC_AUTO_ARENA_BYTES }))
}

/// Settles the pre-CRT decision once, after loader initialization and before worker threads:
/// probes `SeLockMemoryPrivilege`, checks RAM and commit with `GlobalMemoryStatusEx`, and
/// registers one exact large-page region through `register`.
#[cfg(windows)]
pub fn arm_mimalloc_arena(register: impl FnOnce(NonNull<u8>, usize) -> bool) -> MimallocLarge {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_LARGE_PAGES, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    if MIMALLOC_ARMING.swap(true, Ordering::AcqRel) {
        return mimalloc_large_decision();
    }
    let (decision, arena) = arm_mimalloc_arena_with(
        mimalloc_large_decision(),
        enable_lock_memory_privilege,
        || {
            let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
            (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some((status.ullTotalPhys >> 20, status.ullAvailPageFile))
        },
        |bytes| {
            NonNull::new(
                unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE) }
                    .cast::<u8>(),
            )
        },
        register,
        |ptr| unsafe {
            VirtualFree(ptr.as_ptr().cast(), 0, MEM_RELEASE);
        },
    );
    if let Some(arena) = arena {
        MIMALLOC_ARENA_BASE.store(arena.base, Ordering::Relaxed);
        MIMALLOC_ARENA_LEN.store(arena.len, Ordering::Release);
    }
    MIMALLOC_DECISION.store(decision.code(), Ordering::Release);
    decision
}

#[cfg(windows)]
const fn wide<const N: usize>(name: &str) -> [u16; N] {
    let bytes = name.as_bytes();
    let mut out = [0u16; N];
    let mut i = 0;
    while i < bytes.len() {
        out[i] = bytes[i] as u16;
        i += 1;
    }
    out
}

#[cfg(windows)]
enum WideEnv {
    Unset,
    Value(usize),
    TooLong,
}

#[cfg(windows)]
fn read_env_wide(name: &[u16], buf: &mut [u16]) -> WideEnv {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetEnvironmentVariableW(lpName: *const u16, lpBuffer: *mut u16, nSize: u32) -> u32;
    }
    let len = unsafe { GetEnvironmentVariableW(name.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    match len {
        0 => WideEnv::Unset,
        n if n < buf.len() => WideEnv::Value(n),
        _ => WideEnv::TooLong,
    }
}

#[cfg(windows)]
fn narrow_ascii<'a>(wide: &[u16], out: &'a mut [u8; 64]) -> &'a [u8] {
    let n = wide.len().min(out.len());
    for (o, &w) in out.iter_mut().zip(&wide[..n]) {
        *o = if w > 0x7f { b'?' } else { w as u8 };
    }
    &out[..n]
}

#[cfg(windows)]
pub fn decide_mimalloc_before_crt() -> MimallocLarge {
    const LARP_ENV_WIDE: [u16; 17] = wide("LARP_LARGE_PAGES");
    const OPT_ENV_WIDE: [u16; 16] = wide("LARP_OPT_ACTIVE");
    const MIMALLOC_ENV_WIDE: [u16; 30] = wide("MIMALLOC_ALLOW_LARGE_OS_PAGES");
    const MIMALLOC_LEGACY_ENV_WIDE: [u16; 24] = wide("MIMALLOC_LARGE_OS_PAGES");

    let mut buf = [0u16; 64];
    let mut ascii = [0u8; 64];
    let mut mimalloc_env = None;
    for name in [&MIMALLOC_ENV_WIDE[..], &MIMALLOC_LEGACY_ENV_WIDE[..]] {
        mimalloc_env = match read_env_wide(name, &mut buf) {
            WideEnv::Unset => continue,
            WideEnv::Value(n) => {
                let value = narrow_ascii(&buf[..n], &mut ascii).trim_ascii();
                if value.is_empty() {
                    continue;
                }
                Some([&b"1"[..], b"on", b"true", b"yes"].iter().any(|word| value.eq_ignore_ascii_case(word)))
            }
            WideEnv::TooLong => Some(false),
        };
        break;
    }
    let switch = match read_env_wide(&LARP_ENV_WIDE, &mut buf) {
        WideEnv::Unset => LarpLargeSwitch::Auto,
        WideEnv::Value(n) => larp_large_switch(Some(narrow_ascii(&buf[..n], &mut ascii))),
        WideEnv::TooLong => LarpLargeSwitch::Off,
    };
    let mut opt = [0u16; 512];
    let opt_forced = match read_env_wide(&OPT_ENV_WIDE, &mut opt) {
        WideEnv::Value(n) => opt[..n].split(|&c| c == u16::from(b',')).any(|entry| {
            narrow_ascii(entry, &mut ascii).trim_ascii().eq_ignore_ascii_case(b"W7-MIMALLOC-LARGEPAGES=1")
        }),
        WideEnv::Unset | WideEnv::TooLong => false,
    };
    let decision = decide_mimalloc_switch(mimalloc_env, switch, opt_forced);
    MIMALLOC_DECISION.store(decision.code(), Ordering::Release);
    CRT_PROBED.store(PREINIT_STATE.load(Ordering::Acquire) != 0, Ordering::Release);
    decision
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

/// Parses `MIMALLOC_ALLOW_LARGE_OS_PAGES` / `MIMALLOC_LARGE_OS_PAGES` values matching mimalloc.
pub fn parse_mimalloc_env(env_val: Option<&OsStr>) -> bool {
    env_val.is_some_and(|v| {
        matches!(
            v.to_string_lossy().trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

/// Returns whether the process environment requested 2 MiB OS large pages for `mimalloc`.
pub fn mimalloc_env_enabled() -> bool {
    parse_mimalloc_env(std::env::var_os(MIMALLOC_ENV).as_deref())
        || parse_mimalloc_env(std::env::var_os(MIMALLOC_LEGACY_ENV).as_deref())
}

/// Requires both mimalloc opting in and Windows granting the privilege.
const fn effective_mimalloc_enabled(option_enabled: bool, privilege_granted: bool) -> bool {
    option_enabled && privilege_granted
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
        let mimalloc_env_set = mimalloc_env_enabled();
        let mimalloc_large = mimalloc_large_decision().label();
        let mimalloc_arena_mib = mimalloc_arena().map_or(0, |arena| arena.len >> 20);
        if mode == LargePageMode::Off {
            tracing::info!(
                mode = "off",
                mimalloc_large,
                mimalloc_arena_mib,
                mimalloc_large_os_pages_env = mimalloc_env_set,
                "large pages: host buffers off (LARP_LARGE_PAGES unset or 0); guest slabs and the mimalloc arena are decided separately"
            );
            return LargePagesStatus {
                mode,
                large_page_min_bytes: 0,
                privilege_granted: false,
                last_error: 0,
                mimalloc_enabled: mimalloc_arena().is_some(),
            };
        }
        let probe = enable_lock_memory_privilege();
        let mimalloc_enabled = effective_mimalloc_enabled(
            MIMALLOC_LARGE_OPTION.load(Ordering::Acquire),
            probe.privilege_granted,
        ) || mimalloc_arena().is_some();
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
                mimalloc_large,
                mimalloc_arena_mib,
                mimalloc_large_os_pages_env = mimalloc_env_set,
                "large pages: host buffers use 2 MiB MEM_LARGE_PAGES (SeLockMemoryPrivilege enabled)"
            );
            if !resolved.mimalloc_enabled {
                tracing::info!(
                    mimalloc_large,
                    env_required = MIMALLOC_ENV,
                    "large pages: host buffers are on; mimalloc has neither its large OS page option nor a large-page arena"
                );
            }
        } else if mode == LargePageMode::On {
            tracing::warn!(
                ?mode,
                large_page_min_bytes = resolved.large_page_min_bytes,
                last_error = resolved.last_error,
                mimalloc_large,
                "large pages: SeLockMemoryPrivilege or 2 MiB support unavailable; host buffers fall back cleanly to 4 KiB pages"
            );
        } else {
            tracing::info!(
                ?mode,
                large_page_min_bytes = resolved.large_page_min_bytes,
                last_error = resolved.last_error,
                mimalloc_large,
                "large pages: auto probe found no SeLockMemoryPrivilege; host buffers use normal 4 KiB pages"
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
    CapacityLimit,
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
    !off_all() && *MODE.get_or_init(|| guest_mode(std::env::var_os(GUEST_ENV).as_deref())) != LargePageMode::Off
}

/// Decides whether a guest block of `bytes` may become a 2 MiB slab, independent of the host
/// `LARP_LARGE_PAGES` mode: only the guest switch, the `off-all` kill switch and the probed
/// privilege count. Returns the slab size rounded to 2 MiB.
pub fn guest_slab_gate(enabled: bool, probe: PrivilegeProbe, bytes: usize) -> Result<usize, GuestPageFallback> {
    if !enabled {
        return Err(GuestPageFallback::Disabled);
    }
    let size = round_up_large_page(bytes, DEFAULT_LARGE_PAGE_BYTES)
        .filter(|_| bytes >= DEFAULT_LARGE_PAGE_BYTES)
        .ok_or(GuestPageFallback::IneligibleSize)?;
    if !probe.privilege_granted {
        return Err(GuestPageFallback::PrivilegeUnavailable(probe.last_error));
    }
    if probe.large_page_min_bytes != DEFAULT_LARGE_PAGE_BYTES {
        return Err(GuestPageFallback::UnsupportedPageSize);
    }
    Ok(size)
}

/// How the `SeLockMemoryPrivilege` probe ended, for logs: `granted`, `1300` when the token
/// lacks the right (`ERROR_NOT_ALL_ASSIGNED`), else `missing`.
pub const fn privilege_probe_label(probe: PrivilegeProbe) -> &'static str {
    if probe.privilege_granted {
        "granted"
    } else if probe.last_error == ERROR_NOT_ALL_ASSIGNED_CODE {
        "1300"
    } else {
        "missing"
    }
}

#[cfg(windows)]
static FAILED_BYTES: AtomicUsize = AtomicUsize::new(usize::MAX);

#[cfg(windows)]
type GuestSlabs = std::sync::RwLock<std::collections::BTreeMap<usize, usize>>;

#[cfg(windows)]
static GUEST_SLABS: OnceLock<GuestSlabs> = OnceLock::new();

/// Marks a whole-release slab before its address is published to the title.
///
/// # Safety
/// `base..base+len` must be the entire live private allocation, owned by
/// the caller and released only through [`release_guest_slab`].
#[cfg(windows)]
pub unsafe fn track_guest_slab(base: usize, len: usize) {
    let mut slabs = GUEST_SLABS.get_or_init(GuestSlabs::default).write().unwrap_or_else(|e| e.into_inner());
    drop_overlapping(&mut slabs, base, base + len);
    slabs.insert(base, base + len);
}

#[cfg(windows)]
fn drop_overlapping(slabs: &mut std::collections::BTreeMap<usize, usize>, start: usize, end: usize) -> usize {
    let stale: Vec<usize> = slabs.range(..end).rev().take_while(|&(_, &past)| past > start).map(|(&at, _)| at).collect();
    for at in &stale {
        slabs.remove(at);
    }
    stale.len()
}

/// Forgets tracked slabs overlapping `[start, end)`: a fresh allocation there proves the title
/// already released them itself. Returns how many were forgotten.
#[cfg(windows)]
pub fn forget_guest_slabs_in(start: usize, end: usize) -> usize {
    if start >= end {
        return 0;
    }
    GUEST_SLABS.get().map_or(0, |slabs| drop_overlapping(&mut slabs.write().unwrap_or_else(|e| e.into_inner()), start, end))
}

/// Forgets tracked slabs whose base no longer starts a live allocation of the same extent.
/// Returns how many were forgotten.
#[cfg(windows)]
pub fn prune_released_guest_slabs() -> usize {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let Some(slabs) = GUEST_SLABS.get() else { return 0 };
    let mut slabs = slabs.write().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<usize> = slabs
        .iter()
        .filter(|&(&base, &end)| {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            let got = unsafe { VirtualQuery(base as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            got == 0
                || info.State == MEM_FREE
                || info.AllocationBase as usize != base
                || (info.BaseAddress as usize).saturating_add(info.RegionSize) < end
        })
        .map(|(&base, _)| base)
        .collect();
    for base in &gone {
        slabs.remove(base);
    }
    gone.len()
}

/// Whether a tracked slab overlaps the half-open span `[start, end)`.
#[cfg(windows)]
pub fn overlaps_guest_slab(start: usize, end: usize) -> bool {
    start < end && GUEST_SLABS.get().is_some_and(|slabs| {
        let slabs = slabs.read().unwrap_or_else(|e| e.into_inner());
        slabs.range(..end).next_back().is_some_and(|(_, &past)| past > start)
    })
}

/// Releases a tracked slab by its exact base. Reports whether the address
/// belonged to this allocator, even if Windows refused the release.
///
/// # Safety
/// The caller must own the live allocation at `base` if it is tracked.
#[cfg(windows)]
pub unsafe fn release_guest_slab(base: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    let Some(slabs) = GUEST_SLABS.get() else { return false };
    let mut slabs = slabs.write().unwrap_or_else(|e| e.into_inner());
    if !slabs.contains_key(&base) {
        return false;
    }
    // SAFETY: the registry contains only whole VirtualAlloc reservation bases.
    if unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) } != 0 {
        slabs.remove(&base);
    } else {
        let error = io::Error::last_os_error();
        drop(slabs);
        tracing::warn!(base, %error, "guest large pages: whole release failed");
    }
    true
}

/// Attempts a whole-release guest RAM slab. The caller must own the entire
/// allocation and must never subcommit, decommit, protect, or write-watch it.
#[cfg(windows)]
pub fn try_guest_slab(bytes: usize) -> Result<(NonNull<u8>, usize), GuestPageFallback> {
    use windows_sys::Win32::Foundation::{ERROR_GEN_FAILURE, GetLastError};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };

    let enabled = guest_enabled();
    let probe = if enabled {
        enable_lock_memory_privilege()
    } else {
        classify_privilege_outcome(false, 0, 0)
    };
    let size = guest_slab_gate(enabled, probe, bytes)?;
    if size >= FAILED_BYTES.load(Ordering::Relaxed) {
        return Err(GuestPageFallback::CapacityLimit);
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
            FAILED_BYTES.fetch_min(size, Ordering::Relaxed);
            Err(GuestPageFallback::AllocationFailed(error))
        }
    }
}

/// Whether a tracked whole-commit 2 MiB guest arena of `bytes` could be tried now: the guest
/// switches allow it, the privilege is granted with 2 MiB pages, and no earlier large-page
/// allocation of this size or smaller was refused.
#[cfg(windows)]
pub fn can_auto_promote_arena(bytes: usize) -> bool {
    guest_enabled()
        && guest_slab_gate(true, enable_lock_memory_privilege(), bytes)
            .is_ok_and(|size| size < FAILED_BYTES.load(Ordering::Relaxed))
}

/// Reserves and commits a whole-release 2 MiB-page arena of at least `bytes` inside
/// `[lowest, highest]`, tracked like a guest slab so page eviction and guards skip it. The
/// caller must never write-watch, decommit or protect part of it.
#[cfg(windows)]
pub fn try_guest_arena(bytes: usize, lowest: usize, highest: usize) -> Result<(NonNull<u8>, usize), GuestPageFallback> {
    use windows_sys::Win32::Foundation::{ERROR_GEN_FAILURE, GetLastError};
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_LARGE_PAGES, MEM_RESERVE,
        MemExtendedParameterAddressRequirements, PAGE_READWRITE, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let enabled = guest_enabled();
    let probe = if enabled {
        enable_lock_memory_privilege()
    } else {
        classify_privilege_outcome(false, 0, 0)
    };
    let size = guest_slab_gate(enabled, probe, bytes)?;
    if size >= FAILED_BYTES.load(Ordering::Relaxed) {
        return Err(GuestPageFallback::CapacityLimit);
    }
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut _,
        HighestEndingAddress: highest as *mut _,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            size,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    };
    match NonNull::new(at.cast::<u8>()) {
        Some(at) => {
            unsafe { track_guest_slab(at.as_ptr() as usize, size) };
            record_guest_commit(0, size, None);
            Ok((at, size))
        }
        None => {
            let error = unsafe { GetLastError() };
            let error = if error == 0 { ERROR_GEN_FAILURE } else { error };
            FAILED_BYTES.fetch_min(size, Ordering::Relaxed);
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
        Some(GuestPageFallback::CapacityLimit) => "at_or_above_failed_size",
        Some(GuestPageFallback::UnsupportedPageSize) => "unsupported_page_size",
        Some(GuestPageFallback::Disabled) => "disabled",
        Some(GuestPageFallback::IneligibleSize) => "ineligible_size",
        None if !guest_enabled() => "disabled",
        None if large == 0 => "no_eligible_slabs",
        None => "none",
    };
    let slabs = guest_slab_ranges();
    let slab_proof = slabs.iter().fold(LargePageProof::default(), |proof, &(base, end)| {
        proof.plus(verify_large_page_va(base as *const u8, end - base))
    });
    let heap_proof = global_heap_proof();
    let arena = mimalloc_arena();
    let arena_proof = arena.map_or_else(LargePageProof::default, |a| verify_large_page_va(a.base as *const u8, a.len));
    tracing::info!(
        large_page_mib = large as f64 / (1 << 20) as f64,
        standard_4k_mib = standard as f64 / (1 << 20) as f64,
        fallback_reason = reason,
        privilege_probe = cached_privilege_probe().map_or("not_probed", privilege_probe_label),
        slab_count = slabs.len(),
        slab_large_slots = slab_proof.large_slots,
        slab_small_slots = slab_proof.small_slots,
        slab_unknown_slots = slab_proof.unknown_slots,
        slab_sampled_slots = slab_proof.total_4k_slots,
        heap_large_slots = heap_proof.large_slots,
        heap_small_slots = heap_proof.small_slots,
        heap_unknown_slots = heap_proof.unknown_slots,
        heap_sampled_slots = heap_proof.total_4k_slots,
        mimalloc_large = mimalloc_large_decision().label(),
        mimalloc_arena_mib = arena.map_or(0, |a| a.len >> 20),
        mimalloc_arena_large_slots = arena_proof.large_slots,
        mimalloc_arena_small_slots = arena_proof.small_slots,
        mimalloc_arena_sampled_slots = arena_proof.total_4k_slots,
        "guest RAM startup page allocation bytes"
    );
}

#[cfg(windows)]
fn guest_slab_ranges() -> Vec<(usize, usize)> {
    GUEST_SLABS.get().map_or_else(Vec::new, |slabs| {
        let slabs = slabs.read().unwrap_or_else(|e| e.into_inner());
        slabs.iter().map(|(&base, &end)| (base, end)).collect()
    })
}

#[cfg(windows)]
fn global_heap_proof() -> LargePageProof {
    const HEAP_SAMPLE_BYTES: usize = 4 << 20;
    let mut sample = vec![0u8; HEAP_SAMPLE_BYTES];
    for page in sample.chunks_mut(NORMAL_PAGE_BYTES) {
        page[0] = 1;
    }
    let proof = verify_large_page_va(sample.as_ptr(), sample.len());
    std::hint::black_box(&sample);
    proof
}

/// The privilege probe result if one already ran in this process.
pub fn cached_privilege_probe() -> Option<PrivilegeProbe> {
    let cached = PREINIT_STATE.load(Ordering::Acquire);
    (cached != 0).then(|| PrivilegeProbe {
        large_page_min_bytes: PREINIT_PAGE_MIN.load(Ordering::Relaxed),
        privilege_granted: cached == 2,
        last_error: PREINIT_LAST_ERR.load(Ordering::Relaxed),
    })
}

/// Bit 0 (`Valid`) of a `PSAPI_WORKING_SET_EX_BLOCK`.
pub const WORKING_SET_VALID_BIT: u32 = 0;
/// Bit 23 (`LargePage`) of a valid `PSAPI_WORKING_SET_EX_BLOCK`.
pub const WORKING_SET_LARGE_PAGE_BIT: u32 = 23;
/// Most 4 KiB slots [`verify_large_page_va`] samples per range.
pub const PROOF_SAMPLES_PER_RANGE: usize = 64;

/// OS-reported page backing of sampled 4 KiB slots: `total_4k_slots` sampled, split into
/// resident large-page slots, resident 4 KiB slots and slots the OS could not report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LargePageProof {
    pub total_4k_slots: u64,
    pub large_slots: u64,
    pub small_slots: u64,
    pub unknown_slots: u64,
}

impl LargePageProof {
    /// Counts one sampled slot from its working-set attributes, `None` when the query failed.
    pub fn tally(&mut self, attributes: Option<usize>) {
        self.total_4k_slots += 1;
        match attributes {
            Some(a) if a >> WORKING_SET_VALID_BIT & 1 == 0 => self.unknown_slots += 1,
            Some(a) if a >> WORKING_SET_LARGE_PAGE_BIT & 1 == 1 => self.large_slots += 1,
            Some(_) => self.small_slots += 1,
            None => self.unknown_slots += 1,
        }
    }

    /// The slot-wise sum of two proofs.
    pub const fn plus(self, other: Self) -> Self {
        Self {
            total_4k_slots: self.total_4k_slots + other.total_4k_slots,
            large_slots: self.large_slots + other.large_slots,
            small_slots: self.small_slots + other.small_slots,
            unknown_slots: self.unknown_slots + other.unknown_slots,
        }
    }
}

/// The 4 KiB slot addresses [`verify_large_page_va`] samples in `[ptr, ptr + len)`: at most
/// [`PROOF_SAMPLES_PER_RANGE`], evenly spaced from the first page.
pub fn proof_sample_addresses(ptr: usize, len: usize) -> impl Iterator<Item = usize> {
    let first = ptr & !(NORMAL_PAGE_BYTES - 1);
    let end = ptr.saturating_add(len);
    let slots = end.saturating_sub(first).div_ceil(NORMAL_PAGE_BYTES);
    let stride = (slots / PROOF_SAMPLES_PER_RANGE).max(1) * NORMAL_PAGE_BYTES;
    (0..PROOF_SAMPLES_PER_RANGE)
        .map(move |i| first.saturating_add(i * stride))
        .take_while(move |&at| at < end)
}

/// Asks `QueryWorkingSetEx` whether sampled 4 KiB slots of `[ptr, ptr + len)` are backed by
/// large pages (`LargePage`, bit 23 of a valid entry).
#[cfg(windows)]
pub fn verify_large_page_va(ptr: *const u8, len: usize) -> LargePageProof {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WorkingSetEx {
        virtual_address: *mut std::ffi::c_void,
        attributes: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32QueryWorkingSetEx(process: HANDLE, entries: *mut WorkingSetEx, cb: u32) -> i32;
    }

    let mut entries = [WorkingSetEx { virtual_address: std::ptr::null_mut(), attributes: 0 }; PROOF_SAMPLES_PER_RANGE];
    let mut n = 0;
    for at in proof_sample_addresses(ptr as usize, len) {
        entries[n].virtual_address = at as *mut _;
        n += 1;
    }
    let mut proof = LargePageProof::default();
    if n == 0 {
        return proof;
    }
    let ok = unsafe {
        K32QueryWorkingSetEx(GetCurrentProcess(), entries.as_mut_ptr(), (n * size_of::<WorkingSetEx>()) as u32)
    } != 0;
    for entry in &entries[..n] {
        proof.tally(ok.then_some(entry.attributes));
    }
    proof
}

#[cfg(not(windows))]
pub fn verify_large_page_va(ptr: *const u8, len: usize) -> LargePageProof {
    let mut proof = LargePageProof::default();
    for _ in proof_sample_addresses(ptr as usize, len) {
        proof.tally(None);
    }
    proof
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

/// What `VirtualQuery` reports now over `[base, base + len)`: whether an allocation still starts
/// at `base`, the bytes committed and the regions walked (at most `most_regions`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocationState {
    pub alive: bool,
    pub committed: usize,
    pub regions: usize,
    pub truncated: bool,
}

/// Walks the regions of `[base, base + len)` with `VirtualQuery`, stopping at free memory, the
/// end of the range or `most_regions` regions.
#[cfg(windows)]
pub fn allocation_state(base: usize, len: usize, most_regions: usize) -> AllocationState {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let end = base.saturating_add(len);
    let mut state = AllocationState::default();
    let mut cursor = base;
    while cursor < end {
        if state.regions == most_regions {
            state.truncated = true;
            break;
        }
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let got = unsafe { VirtualQuery(cursor as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.RegionSize == 0 || info.State == MEM_FREE {
            break;
        }
        if state.regions == 0 {
            state.alive = info.AllocationBase as usize == base;
        }
        state.regions += 1;
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if info.State == MEM_COMMIT {
            state.committed += next.min(end) - cursor;
        }
        cursor = next;
    }
    state
}

#[cfg(not(windows))]
pub fn allocation_state(_base: usize, _len: usize, _most_regions: usize) -> AllocationState {
    AllocationState::default()
}

impl MimallocArena {
    /// Whether `at` lies inside the arena.
    pub const fn contains(&self, at: usize) -> bool {
        at >= self.base && at - self.base < self.len
    }
}

/// Where fresh global-allocator blocks of 64 KiB, 1 MiB and 8 MiB land against the automatic
/// mimalloc arena: `Some(false)` with an arena means mimalloc served them from other memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MimallocArenaProbe {
    pub arena_len: usize,
    pub inside: [Option<bool>; 3],
}

/// Allocates and frees one fresh block of each probe size and reports whether each landed in
/// the registered arena; all `None` when no arena is registered.
pub fn mimalloc_arena_fresh_probe() -> MimallocArenaProbe {
    let Some(arena) = mimalloc_arena() else {
        return MimallocArenaProbe::default();
    };
    MimallocArenaProbe { arena_len: arena.len, inside: [64 << 10, 1 << 20, 8 << 20].map(|bytes| fresh_block_inside(arena, bytes)) }
}

fn fresh_block_inside(arena: MimallocArena, bytes: usize) -> Option<bool> {
    let layout = std::alloc::Layout::from_size_align(bytes, 16).ok()?;
    let block = unsafe { std::alloc::alloc(layout) };
    if block.is_null() {
        return None;
    }
    let inside = arena.contains(block as usize);
    unsafe { std::alloc::dealloc(block, layout) };
    Some(inside)
}

/// How one 2 MiB large-page shape the placeholder probe tried ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeOutcome {
    Skipped,
    Refused(u32),
    Granted { large_slots: u64, small_slots: u64 },
}

impl ProbeOutcome {
    /// `skipped`, `refused(<error>)` or `granted(large=<n>,small=<n>)`.
    pub fn label(self) -> String {
        match self {
            Self::Skipped => "skipped".to_owned(),
            Self::Refused(error) => format!("refused({error})"),
            Self::Granted { large_slots, small_slots } => format!("granted(large={large_slots},small={small_slots})"),
        }
    }
}

/// Whether Windows grants 2 MiB pages to the shapes a title reservation could be served by:
/// with write watch, committed after a plain reserve, a private allocation replacing a split
/// placeholder, a large-page section view replacing one, and a plain large-page section view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaceholderProbe {
    pub write_watch: ProbeOutcome,
    pub commit_after_reserve: ProbeOutcome,
    pub replace_private: ProbeOutcome,
    pub replace_section_view: ProbeOutcome,
    pub section_view: ProbeOutcome,
}

impl PlaceholderProbe {
    const SKIPPED: Self = Self {
        write_watch: ProbeOutcome::Skipped,
        commit_after_reserve: ProbeOutcome::Skipped,
        replace_private: ProbeOutcome::Skipped,
        replace_section_view: ProbeOutcome::Skipped,
        section_view: ProbeOutcome::Skipped,
    };
}

static PLACEHOLDER_PROBED: AtomicBool = AtomicBool::new(false);

/// Runs [`probe_placeholder_large_pages`] the first time it is called, `None` afterwards.
pub fn placeholder_probe_once() -> Option<PlaceholderProbe> {
    (!PLACEHOLDER_PROBED.swap(true, Ordering::AcqRel)).then(probe_placeholder_large_pages)
}

/// Tries each [`PlaceholderProbe`] shape once on 2 MiB and releases it at once; every shape is
/// skipped when guest large pages are off (`off-all` included) or the privilege is not granted.
#[cfg(windows)]
pub fn probe_placeholder_large_pages() -> PlaceholderProbe {
    let probe = if guest_enabled() { enable_lock_memory_privilege() } else { classify_privilege_outcome(false, 0, 0) };
    if !probe.privilege_granted || probe.large_page_min_bytes != DEFAULT_LARGE_PAGE_BYTES {
        return PlaceholderProbe::SKIPPED;
    }
    PlaceholderProbe {
        write_watch: placeholder_probe::write_watch(),
        commit_after_reserve: placeholder_probe::commit_after_reserve(),
        replace_private: placeholder_probe::replace_private(),
        replace_section_view: placeholder_probe::section_view(true),
        section_view: placeholder_probe::section_view(false),
    }
}

#[cfg(not(windows))]
pub fn probe_placeholder_large_pages() -> PlaceholderProbe {
    PlaceholderProbe::SKIPPED
}

#[cfg(windows)]
mod placeholder_probe {
    use super::{DEFAULT_LARGE_PAGE_BYTES, MEM_WRITE_WATCH_FLAG, ProbeOutcome, verify_large_page_va};
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_LARGE_PAGES,
        MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, MemExtendedParameterAddressRequirements, PAGE_NOACCESS,
        PAGE_READWRITE, SEC_COMMIT, SEC_LARGE_PAGES, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const CHUNK: usize = DEFAULT_LARGE_PAGE_BYTES;

    fn outcome(at: *mut c_void) -> ProbeOutcome {
        if at.is_null() {
            return ProbeOutcome::Refused(unsafe { GetLastError() });
        }
        unsafe { at.cast::<u8>().write_volatile(1) };
        let proof = verify_large_page_va(at.cast(), CHUNK);
        ProbeOutcome::Granted { large_slots: proof.large_slots, small_slots: proof.small_slots }
    }

    fn release(at: *mut c_void) {
        if !at.is_null() {
            unsafe { VirtualFree(at, 0, MEM_RELEASE) };
        }
    }

    fn reserve_aligned(len: usize, kind: u32) -> *mut c_void {
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: std::ptr::null_mut(),
            HighestEndingAddress: std::ptr::null_mut(),
            Alignment: CHUNK,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        unsafe { VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), len, kind, PAGE_NOACCESS, &mut parameter, 1) }
    }

    fn split_placeholder() -> Option<*mut c_void> {
        let at = reserve_aligned(2 * CHUNK, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER);
        if at.is_null() {
            return None;
        }
        if unsafe { VirtualFree(at, CHUNK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
            release(at);
            return None;
        }
        Some(at)
    }

    fn release_split(at: *mut c_void) {
        release(at);
        release(at.wrapping_byte_add(CHUNK));
    }

    pub(super) fn write_watch() -> ProbeOutcome {
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), CHUNK, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES | MEM_WRITE_WATCH_FLAG, PAGE_READWRITE)
        };
        let result = outcome(at);
        release(at);
        result
    }

    pub(super) fn commit_after_reserve() -> ProbeOutcome {
        let reserved = reserve_aligned(CHUNK, MEM_RESERVE);
        if reserved.is_null() {
            return outcome(reserved);
        }
        let at = unsafe { VirtualAlloc(reserved, CHUNK, MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE) };
        let result = outcome(at);
        release(reserved);
        result
    }

    pub(super) fn replace_private() -> ProbeOutcome {
        let Some(placeholder) = split_placeholder() else {
            return outcome(std::ptr::null_mut());
        };
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                placeholder,
                CHUNK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER | MEM_LARGE_PAGES,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        let result = outcome(at);
        release_split(placeholder);
        result
    }

    pub(super) fn section_view(replace: bool) -> ProbeOutcome {
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT | SEC_LARGE_PAGES,
                0,
                CHUNK as u32,
                std::ptr::null(),
            )
        };
        if section.is_null() {
            return outcome(std::ptr::null_mut());
        }
        let placeholder = if replace { split_placeholder() } else { Some(std::ptr::null_mut()) };
        let result = match placeholder {
            None => outcome(std::ptr::null_mut()),
            Some(base) => {
                let kind = if replace { MEM_REPLACE_PLACEHOLDER | MEM_LARGE_PAGES } else { MEM_LARGE_PAGES };
                let view = unsafe {
                    MapViewOfFile3(section, GetCurrentProcess(), base, 0, CHUNK, kind, PAGE_READWRITE, std::ptr::null_mut(), 0)
                };
                let result = outcome(view.Value);
                if !view.Value.is_null() {
                    unsafe { UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: view.Value }, 0) };
                }
                if replace {
                    if view.Value.is_null() {
                        release(base);
                    }
                    release(base.wrapping_byte_add(CHUNK));
                }
                result
            }
        };
        unsafe { CloseHandle(section) };
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mimalloc_arena_contains_only_its_own_bytes() {
        let arena = MimallocArena { base: 0x1000_0000, len: 0x20_0000 };
        assert!(!arena.contains(0x0fff_ffff));
        assert!(arena.contains(0x1000_0000));
        assert!(arena.contains(0x101f_ffff));
        assert!(!arena.contains(0x1020_0000));
        assert!(!MimallocArena { base: usize::MAX - 1, len: 1 }.contains(usize::MAX));
    }

    #[test]
    fn fresh_probe_reports_nothing_without_an_arena_and_finds_blocks_inside_a_covering_one() {
        if mimalloc_arena().is_none() {
            assert_eq!(mimalloc_arena_fresh_probe(), MimallocArenaProbe::default());
        }
        assert_eq!(fresh_block_inside(MimallocArena { base: 0, len: usize::MAX }, 64 << 10), Some(true));
        assert_eq!(fresh_block_inside(MimallocArena { base: 0, len: 1 }, 1 << 20), Some(false));
    }

    #[test]
    fn probe_outcome_labels_are_stable() {
        assert_eq!(ProbeOutcome::Skipped.label(), "skipped");
        assert_eq!(ProbeOutcome::Refused(87).label(), "refused(87)");
        assert_eq!(ProbeOutcome::Granted { large_slots: 1, small_slots: 0 }.label(), "granted(large=1,small=0)");
    }

    #[test]
    fn placeholder_probe_runs_once_and_never_grants_without_the_privilege() {
        let first = placeholder_probe_once().expect("first call probes");
        assert!(placeholder_probe_once().is_none());
        let shapes = [first.write_watch, first.commit_after_reserve, first.replace_private, first.replace_section_view, first.section_view];
        let granted = cached_privilege_probe().is_some_and(|p| p.privilege_granted && p.large_page_min_bytes == DEFAULT_LARGE_PAGE_BYTES);
        if !granted {
            assert!(shapes.iter().all(|&shape| shape == ProbeOutcome::Skipped), "{first:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn allocation_state_counts_committed_bytes_regions_and_liveness() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let len = 4 * NORMAL_PAGE_BYTES * 16;
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        assert_eq!(allocation_state(base, len, 64), AllocationState { alive: true, committed: 0, regions: 1, truncated: false });
        let page = 16 * NORMAL_PAGE_BYTES;
        assert!(!unsafe { VirtualAlloc((base + page) as *const _, page, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        assert_eq!(allocation_state(base, len, 64), AllocationState { alive: true, committed: page, regions: 3, truncated: false });
        assert_eq!(allocation_state(base, len, 2), AllocationState { alive: true, committed: page, regions: 2, truncated: true });
        assert_eq!(allocation_state(base + page, page / 2, 64).committed, page / 2);
        assert!(!allocation_state(base + page, page, 64).alive);
        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
        assert_eq!(allocation_state(base, len, 64), AllocationState::default());
    }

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

    #[test]
    fn mimalloc_env_parser_and_effective_status_match_crt_xlb_contract() {
        assert!(!parse_mimalloc_env(None));
        assert!(!parse_mimalloc_env(Some(OsStr::new(""))));
        assert!(!parse_mimalloc_env(Some(OsStr::new("0"))));
        assert!(!parse_mimalloc_env(Some(OsStr::new("false"))));
        assert!(!parse_mimalloc_env(Some(OsStr::new("off"))));
        for yes in ["1", " 1 ", "true", "TRUE", "yes", "on"] {
            assert!(parse_mimalloc_env(Some(OsStr::new(yes))), "{yes:?}");
        }
        // Privilege alone does not enable the allocator option.
        assert!(!effective_mimalloc_enabled(false, true));
        // Env var without SeLockMemoryPrivilege cannot enable 2 MiB pages.
        assert!(!effective_mimalloc_enabled(true, false));
        // Both the allocator option and the privilege are required.
        assert!(effective_mimalloc_enabled(true, true));
    }

    #[test]
    fn larp_large_switch_reads_auto_on_off_and_off_all() {
        for (value, switch) in [
            (None, LarpLargeSwitch::Auto),
            (Some(&b""[..]), LarpLargeSwitch::Auto),
            (Some(b"  "), LarpLargeSwitch::Auto),
            (Some(b" Auto "), LarpLargeSwitch::Auto),
            (Some(b"1"), LarpLargeSwitch::On),
            (Some(b"ON"), LarpLargeSwitch::On),
            (Some(b"yes"), LarpLargeSwitch::On),
            (Some(b"0"), LarpLargeSwitch::Off),
            (Some(b"off"), LarpLargeSwitch::Off),
            (Some(b"opt"), LarpLargeSwitch::Off),
            (Some(b"off-all"), LarpLargeSwitch::OffAll),
            (Some(b" OFF-ALL "), LarpLargeSwitch::OffAll),
        ] {
            assert_eq!(larp_large_switch(value), switch, "{value:?}");
        }
    }

    #[test]
    fn mimalloc_large_gates_follow_env_then_switch_then_privilege_ram_and_commit() {
        let granted = || classify_privilege_outcome(true, 0, DEFAULT_LARGE_PAGE_BYTES);
        let missing = || classify_privilege_outcome(true, ERROR_NOT_ALL_ASSIGNED_CODE, DEFAULT_LARGE_PAGE_BYTES);
        let huge = || classify_privilege_outcome(true, 0, 1 << 30);
        let roomy = || Some((32 * 1024, 16 << 30));
        let unreachable_memory = || -> Option<(u64, u64)> { panic!("memory must not be read") };
        let auto = LarpLargeSwitch::Auto;
        use MimallocLarge::*;
        use MimallocOffReason::*;
        assert_eq!(decide_mimalloc_switch(Some(true), LarpLargeSwitch::OffAll, false), EnvOn);
        assert_eq!(decide_mimalloc_switch(Some(false), LarpLargeSwitch::On, true), EnvOff);
        assert_eq!(decide_mimalloc_switch(None, LarpLargeSwitch::OffAll, true), AutoOff(OffAll));
        assert_eq!(decide_mimalloc_switch(None, LarpLargeSwitch::Off, true), AutoOff(Switch));
        assert_eq!(decide_mimalloc_switch(None, LarpLargeSwitch::On, false), EnvOn);
        assert_eq!(decide_mimalloc_switch(None, auto, true), EnvOn);
        assert_eq!(decide_mimalloc_switch(None, auto, false), AutoPending);
        assert!(!AutoPending.sets_large_pages());
        assert_eq!(decide_mimalloc_auto(missing, unreachable_memory), AutoOff(Privilege));
        assert_eq!(decide_mimalloc_auto(huge, unreachable_memory), AutoOff(Privilege));
        assert_eq!(decide_mimalloc_auto(granted, roomy), AutoOn);
        assert_eq!(decide_mimalloc_auto(granted, || None), AutoOff(Ram));
        let floor = MIMALLOC_LARGE_MIN_COMMIT_BYTES;
        for (ram_mib, commit, expected) in [
            (MIMALLOC_LARGE_MIN_RAM_MIB - 1, floor, AutoOff(Ram)),
            (MIMALLOC_LARGE_MIN_RAM_MIB, floor - 1, AutoOff(Commit)),
            (MIMALLOC_LARGE_MIN_RAM_MIB, floor, AutoOn),
            (16 * 1024, 64 << 30, AutoOff(Ram)),
            (24 * 1024 - 200, floor, AutoOn),
        ] {
            assert_eq!(decide_mimalloc_auto(granted, || Some((ram_mib, commit))), expected, "{ram_mib} {commit}");
        }
        assert_eq!(MIMALLOC_LARGE_MIN_COMMIT_BYTES, (4 << 30) + (256 << 20));
        assert_eq!(MIMALLOC_AUTO_ARENA_BYTES, 256 << 20);
    }

    #[test]
    fn mimalloc_large_decisions_round_trip_their_codes_and_say_what_they_arm() {
        use MimallocLarge::*;
        use MimallocOffReason::*;
        let all = [Undecided, AutoPending, AutoOn, AutoOff(OffAll), AutoOff(Switch), AutoOff(Privilege), AutoOff(Ram),
            AutoOff(Commit), AutoOff(Alloc), AutoOff(Register), EnvOn, EnvOff];
        for decision in all {
            assert_eq!(MimallocLarge::from_code(decision.code()), decision);
        }
        let labels: Vec<_> = all.iter().map(|d| d.label()).collect();
        assert_eq!(labels, ["undecided", "auto-pending", "auto-on", "auto-off(off-all)", "auto-off(switch)",
            "auto-off(privilege)", "auto-off(ram)", "auto-off(commit)", "auto-off(alloc_failed)",
            "auto-off(register_failed)", "env-on", "env-off"]);
        assert!(all.iter().filter(|d| d.sets_large_pages()).eq([EnvOn].iter()));
    }

    fn fake_region() -> NonNull<u8> {
        NonNull::new(0x7f00_0000_0000usize as *mut u8).unwrap()
    }

    #[test]
    fn mimalloc_arena_registers_one_exact_region_only_for_a_pending_auto_decision() {
        use MimallocLarge::*;
        let granted = || classify_privilege_outcome(true, 0, DEFAULT_LARGE_PAGE_BYTES);
        let roomy = || Some((32 * 1024, 16 << 30));
        let asked = std::cell::Cell::new(0usize);
        let registered = std::cell::Cell::new((0usize, 0usize));
        let (decision, arena) = arm_mimalloc_arena_with(
            AutoPending,
            granted,
            roomy,
            |bytes| {
                asked.set(bytes);
                Some(fake_region())
            },
            |ptr, len| {
                registered.set((ptr.as_ptr() as usize, len));
                true
            },
            |_| panic!("a registered arena must not be freed"),
        );
        assert_eq!(decision, AutoOn);
        assert_eq!(asked.get(), MIMALLOC_AUTO_ARENA_BYTES);
        assert_eq!(registered.get(), (fake_region().as_ptr() as usize, MIMALLOC_AUTO_ARENA_BYTES));
        assert_eq!(arena, Some(MimallocArena { base: fake_region().as_ptr() as usize, len: 256 << 20 }));

        let never_probe = || -> PrivilegeProbe { panic!("probe must not run") };
        let never_memory = || -> Option<(u64, u64)> { panic!("memory must not be read") };
        for settled in [Undecided, EnvOn, EnvOff, AutoOff(MimallocOffReason::OffAll), AutoOff(MimallocOffReason::Switch)] {
            let out = arm_mimalloc_arena_with(settled, never_probe, never_memory, |_| unreachable!(), |_, _| unreachable!(), |_| unreachable!());
            assert_eq!(out, (settled, None), "{settled:?}");
        }
        let missing = || classify_privilege_outcome(true, ERROR_NOT_ALL_ASSIGNED_CODE, DEFAULT_LARGE_PAGE_BYTES);
        let out = arm_mimalloc_arena_with(AutoPending, missing, never_memory, |_| unreachable!(), |_, _| unreachable!(), |_| unreachable!());
        assert_eq!(out, (AutoOff(MimallocOffReason::Privilege), None));
        let tight = || Some((32 * 1024, MIMALLOC_LARGE_MIN_COMMIT_BYTES - 1));
        let out = arm_mimalloc_arena_with(AutoPending, granted, tight, |_| unreachable!(), |_, _| unreachable!(), |_| unreachable!());
        assert_eq!(out, (AutoOff(MimallocOffReason::Commit), None));
        let out = arm_mimalloc_arena_with(AutoPending, granted, roomy, |_| None, |_, _| unreachable!(), |_| unreachable!());
        assert_eq!(out, (AutoOff(MimallocOffReason::Alloc), None));
    }

    #[test]
    fn a_failed_mimalloc_registration_frees_the_region_and_records_no_arena() {
        let granted = || classify_privilege_outcome(true, 0, DEFAULT_LARGE_PAGE_BYTES);
        let roomy = || Some((32 * 1024, 16 << 30));
        let freed = std::cell::Cell::new(None);
        let out = arm_mimalloc_arena_with(
            MimallocLarge::AutoPending,
            granted,
            roomy,
            |_| Some(fake_region()),
            |_, _| false,
            |ptr| freed.set(Some(ptr.as_ptr() as usize)),
        );
        assert_eq!(out, (MimallocLarge::AutoOff(MimallocOffReason::Register), None));
        assert_eq!(freed.get(), Some(fake_region().as_ptr() as usize));
    }

    #[test]
    fn off_all_is_a_known_word_that_turns_the_host_mode_off() {
        for word in ["off-all", " OFF-ALL ", "Off-All"] {
            assert!(is_off_all(Some(OsStr::new(word))), "{word:?}");
            assert_eq!(parse_mode(Some(OsStr::new(word)), true), LargePageMode::Off, "{word:?}");
        }
        for word in ["0", "off", "1", "auto", "offall", ""] {
            assert!(!is_off_all(Some(OsStr::new(word))), "{word:?}");
        }
        assert!(!is_off_all(None));
        assert!(WORDS.contains(&OFF_ALL));
    }

    #[test]
    fn guest_slab_gate_ignores_the_host_mode_and_follows_the_probe() {
        let two = DEFAULT_LARGE_PAGE_BYTES;
        let granted = classify_privilege_outcome(true, 0, two);
        let missing = classify_privilege_outcome(true, ERROR_NOT_ALL_ASSIGNED_CODE, two);
        let odd_page = PrivilegeProbe { large_page_min_bytes: 4 << 20, privilege_granted: true, last_error: 0 };
        assert_eq!(guest_slab_gate(false, granted, two), Err(GuestPageFallback::Disabled));
        assert_eq!(guest_slab_gate(true, granted, two - 1), Err(GuestPageFallback::IneligibleSize));
        assert_eq!(guest_slab_gate(true, granted, 0), Err(GuestPageFallback::IneligibleSize));
        assert_eq!(
            guest_slab_gate(true, missing, two),
            Err(GuestPageFallback::PrivilegeUnavailable(ERROR_NOT_ALL_ASSIGNED_CODE))
        );
        assert_eq!(guest_slab_gate(true, odd_page, two), Err(GuestPageFallback::UnsupportedPageSize));
        assert_eq!(guest_slab_gate(true, granted, two), Ok(two));
        assert_eq!(guest_slab_gate(true, granted, two + 1), Ok(2 * two));
        assert_eq!(guest_slab_gate(true, granted, 37 << 20), Ok(38 << 20));
    }

    #[test]
    fn privilege_probe_labels_tell_granted_from_not_all_assigned() {
        let two = DEFAULT_LARGE_PAGE_BYTES;
        assert_eq!(privilege_probe_label(classify_privilege_outcome(true, 0, two)), "granted");
        assert_eq!(privilege_probe_label(classify_privilege_outcome(true, ERROR_NOT_ALL_ASSIGNED_CODE, two)), "1300");
        assert_eq!(privilege_probe_label(classify_privilege_outcome(false, 5, two)), "missing");
        assert_eq!(privilege_probe_label(classify_privilege_outcome(true, 0, 0)), "missing");
    }

    #[test]
    fn working_set_tally_reads_valid_and_large_page_bits() {
        let valid = 1usize << WORKING_SET_VALID_BIT;
        let large = 1usize << WORKING_SET_LARGE_PAGE_BIT;
        let mut proof = LargePageProof::default();
        proof.tally(Some(valid | large));
        proof.tally(Some(valid | large | 0x7ff0));
        proof.tally(Some(valid));
        proof.tally(Some(large));
        proof.tally(Some(0));
        proof.tally(None);
        assert_eq!(proof, LargePageProof { total_4k_slots: 6, large_slots: 2, small_slots: 1, unknown_slots: 3 });
        assert_eq!(
            proof.plus(proof),
            LargePageProof { total_4k_slots: 12, large_slots: 4, small_slots: 2, unknown_slots: 6 }
        );
    }

    #[test]
    fn proof_samples_are_page_aligned_bounded_and_spread_over_the_range() {
        let page = NORMAL_PAGE_BYTES;
        let base = 0x7000_0000usize;
        assert_eq!(proof_sample_addresses(base, 0).count(), 0);
        assert_eq!(proof_sample_addresses(base, 1).collect::<Vec<_>>(), vec![base]);
        assert_eq!(proof_sample_addresses(base + 10, page).collect::<Vec<_>>(), vec![base, base + page]);
        let two_mib: Vec<_> = proof_sample_addresses(base, DEFAULT_LARGE_PAGE_BYTES).collect();
        assert_eq!(two_mib.len(), PROOF_SAMPLES_PER_RANGE);
        assert_eq!(two_mib[1] - two_mib[0], DEFAULT_LARGE_PAGE_BYTES / PROOF_SAMPLES_PER_RANGE);
        let big: Vec<_> = proof_sample_addresses(base, 256 << 20).collect();
        assert_eq!(big.len(), PROOF_SAMPLES_PER_RANGE);
        assert!(big.iter().all(|&at| at % page == 0 && at >= base && at < base + (256 << 20)));
        assert!(*big.last().unwrap() >= base + (252 << 20));
    }

    #[test]
    fn live_working_set_proof_accounts_for_every_sampled_slot() {
        let mut buf = vec![0u8; 1 << 20];
        for page in buf.chunks_mut(NORMAL_PAGE_BYTES) {
            page[0] = 7;
        }
        let proof = verify_large_page_va(buf.as_ptr(), buf.len());
        assert_eq!(proof.total_4k_slots, PROOF_SAMPLES_PER_RANGE as u64);
        assert_eq!(proof.total_4k_slots, proof.large_slots + proof.small_slots + proof.unknown_slots);
        if cfg!(windows) {
            assert_eq!(proof.unknown_slots, 0, "{proof:?}");
        } else {
            assert_eq!(proof.unknown_slots, proof.total_4k_slots);
        }
    }

    #[cfg(windows)]
    #[test]
    fn unset_switches_probe_the_guest_slab_privilege_instead_of_disabling_it() {
        if std::env::var_os(ENV).is_some() || std::env::var_os(GUEST_ENV).is_some() {
            return;
        }
        assert_eq!(status().mode, LargePageMode::Off);
        match try_guest_slab(DEFAULT_LARGE_PAGE_BYTES) {
            Ok((ptr, len)) => {
                assert_eq!(len, DEFAULT_LARGE_PAGE_BYTES);
                let proof = verify_large_page_va(ptr.as_ptr(), len);
                assert_eq!(proof.large_slots, proof.total_4k_slots, "{proof:?}");
                unsafe { track_guest_slab(ptr.as_ptr() as usize, len) };
                assert!(unsafe { release_guest_slab(ptr.as_ptr() as usize) });
            }
            Err(reason) => {
                assert!(matches!(reason, GuestPageFallback::PrivilegeUnavailable(_)), "{reason:?}");
                assert!(!enable_lock_memory_privilege().privilege_granted);
            }
        }
        assert!(cached_privilege_probe().is_some());
    }
}
