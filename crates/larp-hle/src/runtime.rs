//! Process-wide state the implementations need.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records where the title's main image is mapped. The title expects
/// `GetModuleHandle(NULL)` and friends to return this, not our own exe.
pub fn set_main_image(base: usize) {
    MAIN_IMAGE_BASE.store(base, Ordering::Release);
}

pub fn main_image() -> Option<usize> {
    match MAIN_IMAGE_BASE.load(Ordering::Acquire) {
        0 => None,
        base => Some(base),
    }
}

/// The `SizeOfImage` of the image mapped at `base`.
pub(crate) fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers: `e_lfanew` at 0x3c, and the
    // 64-bit optional header's `SizeOfImage` at NT headers + 0x50.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

/// Original file of each title image we mapped, by base address.
static IMAGE_PATHS: Mutex<Vec<(usize, PathBuf)>> = Mutex::new(Vec::new());

/// Records the file a title image was mapped from: the title asks for its
/// own path (`GetModuleFileName`) to find its data, and must not get our
/// cache copy.
pub fn set_image_path(base: usize, path: &Path) {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
    paths.push((base, path));
}

/// Forgets a title image that was unmapped again.
pub fn forget_image(base: usize) {
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
}

pub fn image_path(base: usize) -> Option<PathBuf> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(b, _)| *b == base)
        .map(|(_, p)| p.clone())
}

/// The title image whose original file is called `file` (any case).
pub fn image_named(file: &str) -> Option<usize> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(_, p)| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(file)))
        .map(|(b, _)| *b)
}

/// Maps a title DLL the title loads itself (`LoadLibrary`) and returns its
/// base; `Ok(None)` if `file` is not one of the title's DLLs.
pub type TitleDllLoader = Box<dyn Fn(&str) -> Result<Option<usize>, String> + Send + Sync>;

static TITLE_DLL_LOADER: std::sync::OnceLock<TitleDllLoader> = std::sync::OnceLock::new();

/// Set once, by whoever mapped the title (it knows the folders and the
/// resolver); later calls are ignored.
pub fn set_title_dll_loader(loader: TitleDllLoader) {
    let _ = TITLE_DLL_LOADER.set(loader);
}

pub fn load_title_dll(file: &str) -> Result<Option<usize>, String> {
    TITLE_DLL_LOADER.get().map_or(Ok(None), |load| load(file))
}

/// What the title's manifest (`MicrosoftGame.config` beside its executable)
/// says about it, and where its persistent local storage lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Title {
    pub id: u32,
    /// The store's product id (empty if the manifest has none).
    pub store_id: String,
    /// Persistent local storage: our folder for it and the title's quota.
    /// Game saves live beside it ([`Title::saves`]).
    pub storage: PathBuf,
    pub storage_bytes: u64,
}

impl Title {
    /// Id, store id and storage quota from the manifest (zero or empty
    /// where it has none); the storage folder is left for the caller.
    pub fn from_manifest(text: &str) -> Title {
        let elements = elements(text);
        let get = |path: &str| {
            elements
                .iter()
                .find(|(p, _)| p == path)
                .map(|(_, text)| text.as_str())
        };
        let id = get("Game/TitleId").and_then(|v| u32::from_str_radix(v, 16).ok());
        let storage_mb = get("Game/PersistentLocalStorage/SizeMB").and_then(|v| v.parse().ok());
        Title {
            id: id.unwrap_or(0),
            store_id: get("Game/StoreId").unwrap_or_default().to_owned(),
            storage: PathBuf::new(),
            storage_bytes: storage_mb.unwrap_or(0) << 20,
        }
    }

    /// Where game saves live: next to persistent local storage, under the
    /// data directory, never the cache.
    pub fn saves(&self) -> PathBuf {
        self.storage.with_file_name("saves")
    }

    /// The layer's settings file for the title (`crate::settings`): beside
    /// the saves.
    pub fn settings_file(&self) -> PathBuf {
        self.storage.with_file_name("settings.ini")
    }

    /// Per-title achievements store (`crate::achievements`): beside `settings.ini`
    /// and `saves/`.
    pub fn achievements_file(&self) -> PathBuf {
        self.storage.with_file_name("achievements.json")
    }
}

/// Each element of an XML text as its path from the root (`Game/TitleId`)
/// and its trimmed text up to the first child, the predefined entities
/// decoded; comments, CDATA sections, declarations and attributes are
/// skipped.
fn elements(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut path: Vec<&str> = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        rest = &rest[open..];
        let end = if rest.starts_with("<!--") {
            rest.find("-->").map(|e| e + 3)
        } else if rest.starts_with("<![CDATA[") {
            rest.find("]]>").map(|e| e + 3)
        } else {
            rest.find('>').map(|e| e + 1)
        };
        let Some(end) = end else { break };
        let tag = &rest[1..end - 1];
        rest = &rest[end..];
        if tag.starts_with(['!', '?']) {
            continue;
        }
        if let Some(name) = tag.strip_prefix('/') {
            if let Some(at) = path.iter().rposition(|n| *n == name.trim()) {
                path.truncate(at);
            }
            continue;
        }
        let closed = tag.ends_with('/');
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        path.push(name);
        let body = rest[..rest.find('<').unwrap_or(rest.len())].trim();
        let body = [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"), ("&amp;", "&")]
            .iter()
            .fold(body.to_owned(), |b, (entity, c)| b.replace(entity, c));
        out.push((path.join("/"), body));
        if closed {
            path.pop();
        }
    }
    out
}

static TITLE: Mutex<Option<Title>> = Mutex::new(None);

pub fn set_title(title: Title) {
    crate::achievements::bind_title(&title);
    *TITLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(title);
}

/// The running title; the default (id 0, no storage) until set.
pub fn title() -> Title {
    TITLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

fn console_power_policy(eco_qos: Option<&str>) -> windows_sys::Win32::System::Threading::PROCESS_POWER_THROTTLING_STATE {
    use windows_sys::Win32::System::Threading::{
        PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
    };

    let mut control = PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    if !eco_qos.is_some_and(|v| v.trim() == "0") {
        control |= PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    }
    PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: control,
        StateMask: 0,
    }
}

fn power_policy_fallback(
    policy: windows_sys::Win32::System::Threading::PROCESS_POWER_THROTTLING_STATE,
) -> Option<windows_sys::Win32::System::Threading::PROCESS_POWER_THROTTLING_STATE> {
    use windows_sys::Win32::System::Threading::{
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        PROCESS_POWER_THROTTLING_STATE,
    };
    let both = PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION | PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    if (policy.ControlMask & both) == both {
        Some(PROCESS_POWER_THROTTLING_STATE {
            Version: policy.Version,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        })
    } else {
        None
    }
}

/// Applies `policy` via `set_info`, retrying once without
/// `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION` (unsupported on Windows 10)
/// when both timer-resolution and execution-speed flags were requested.
/// Returns `(applied, used_fallback)`.
fn apply_power_policy_with(
    policy: windows_sys::Win32::System::Threading::PROCESS_POWER_THROTTLING_STATE,
    mut set_info: impl FnMut(&windows_sys::Win32::System::Threading::PROCESS_POWER_THROTTLING_STATE) -> bool,
) -> (bool, bool) {
    if set_info(&policy) {
        return (true, false);
    }
    if let Some(fallback) = power_policy_fallback(policy) {
        return (set_info(&fallback), true);
    }
    (false, false)
}

/// Gives the process the console's millisecond timers and keeps EcoQoS
/// execution-speed throttling disabled so audio/XMA/mix threads stay
/// completely unthrottled even when `LARP_UNFOCUSED_FPS` caps background
/// frame pacing. Titles pace themselves with short waits (the title's audio
/// mixer sleeps about 4 ms per 5.3 ms block) and cannot tune the timer on
/// the console; Windows 11 drops both timer resolution and execution speed
/// while the window is unfocused unless the process opts out. On Windows 10,
/// where `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION` is rejected, we
/// retry with execution-speed throttling disabled alone.
pub fn use_console_timers() {
    use windows_sys::Win32::Media::timeBeginPeriod;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, ProcessPowerThrottling, SetProcessInformation};
    let eco_qos = std::env::var("LARP_DISABLE_ECOQOS").ok();
    let keep = console_power_policy(eco_qos.as_deref());
    let (applied, used_fallback) = apply_power_policy_with(keep, |state| {
        // SAFETY: plain process settings; `state` outlives the call.
        unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                std::ptr::from_ref(state).cast(),
                size_of_val(state) as u32,
            ) != 0
        }
    });
    if used_fallback {
        if applied {
            tracing::info!(
                "power throttling: IGNORE_TIMER_RESOLUTION unsupported; disabled execution-speed throttling only"
            );
        } else {
            tracing::warn!("power throttling: fallback execution-speed opt-out failed");
        }
    } else if !applied {
        tracing::warn!("power throttling: SetProcessInformation failed");
    }
    // SAFETY: plain timer resolution request for the current process.
    unsafe {
        timeBeginPeriod(1);
    }
}

#[cfg(test)]
mod power_policy_tests {
    use super::*;

    #[test]
    fn console_timing_and_execution_speed_opt_out() {
        let default = console_power_policy(None);
        assert_eq!(default.ControlMask, 0x4 | 0x1);
        assert_eq!(default.StateMask, 0);
        let explicit_disable = console_power_policy(Some("1"));
        assert_eq!(explicit_disable.ControlMask, 0x4 | 0x1);
        assert_eq!(explicit_disable.StateMask, 0);
        let allow_eco_qos = console_power_policy(Some("0"));
        assert_eq!(allow_eco_qos.ControlMask, 0x4);
        assert_eq!(allow_eco_qos.StateMask, 0);
    }

    #[test]
    fn primary_power_policy_succeeds_without_fallback() {
        let policy = console_power_policy(None);
        let mut seen = Vec::new();
        let result = apply_power_policy_with(policy, |state| {
            seen.push((state.ControlMask, state.StateMask));
            true
        });
        assert_eq!(result, (true, false));
        assert_eq!(seen, vec![(0x4 | 0x1, 0)]);
    }

    #[test]
    fn win10_rejection_falls_back_to_execution_speed_only() {
        let policy = console_power_policy(None);
        let mut seen = Vec::new();
        let result = apply_power_policy_with(policy, |state| {
            seen.push((state.ControlMask, state.StateMask));
            state.ControlMask == 0x1
        });
        assert_eq!(result, (true, true));
        assert_eq!(seen, vec![(0x4 | 0x1, 0), (0x1, 0)]);

        let mut failed_seen = Vec::new();
        let failed = apply_power_policy_with(policy, |state| {
            failed_seen.push((state.ControlMask, state.StateMask));
            false
        });
        assert_eq!(failed, (false, true));
        assert_eq!(failed_seen, vec![(0x4 | 0x1, 0), (0x1, 0)]);
    }

    #[test]
    fn eco_qos_zero_does_not_retry_execution_speed_fallback() {
        let policy = console_power_policy(Some("0"));
        let mut seen = Vec::new();
        let result = apply_power_policy_with(policy, |state| {
            seen.push((state.ControlMask, state.StateMask));
            false
        });
        assert_eq!(result, (false, false));
        assert_eq!(seen, vec![(0x4, 0)]);
    }
}
