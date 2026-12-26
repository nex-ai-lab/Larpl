#![cfg_attr(not(windows), allow(dead_code))]
use anyhow::{Context, Result, bail, ensure};
use larp_launcher::{
    self as core, achievements, discover, frontier, large_pages, launch, mfg_unlocker, migrate,
    mods, nv_heap, pagefile, preflight, preset_library, report, saves, sm86_fg,
    steam_shortcut as steam, store, updater,
};
use larp_settings::{legacy, lmb_config::LmbConfig};
use larp_settings_core::{
    pipeline::EffectivePipeline,
    presets::{self, BUILTIN_PRESETS, Preset},
    registry::{SearchHit, SurfaceFilter, search_settings},
    toml::{LmbDoc, LmbValue},
};
use larp_ui::{
    hits::{HitMap, Part},
    motion::Spring,
    primitives::{FramePacket, OutputSpec, Rect, SLOT_MIDDLE, Shape},
    raster::Image,
    text::TextSystem,
    theme::*,
    views::Painter,
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};
mod achievements_view;
mod design;
#[cfg(windows)]
mod desktop;
mod feedback;
mod launching;
mod legacy_cache;
mod mod_slots;
mod mods_view;
mod native_setup_backend;
pub(crate) mod native_setup_view;
mod paint;
mod rows;
pub mod smoke;
#[cfg(test)]
mod tests;
use achievements_view::AchievementFilter;
pub(crate) use feedback::Banner;
use feedback::{BannerRank, ConfigError, Destructive, PendingConfirm};
pub(crate) use launching::GameProcess;
use launching::{Fix, Launch, Outcome};
use mod_slots::ModSlots;
use mods_view::ModFilter;
#[allow(unused_imports)]
pub(crate) use native_setup_view::{
    CapabilityBadge, NATIVE_SETUP_BROWSE_SOURCE, NATIVE_SETUP_CHOOSE_INSTALL,
    NATIVE_SETUP_CHOOSE_SOURCE, NATIVE_SETUP_MOVE_INSTALL, NATIVE_SETUP_PLAY, NATIVE_SETUP_RESUME,
    NATIVE_SETUP_RETRY, NATIVE_SETUP_START, NativeSetupViewState,
    SetupStageStatus, SetupUiAction,
};
use rows::{Kind, ROWS, Section};

fn clear_cache_dir_override(cfg: &mut LmbConfig) {
    cfg.overrides
        .retain(|key, _| !key.trim().eq_ignore_ascii_case("LARP_CACHE_DIR"));
}

const TABS: [&str; 9] = [
    "Home",
    "Graphics",
    "Display",
    "Controls",
    "Overlay",
    "Experimental",
    "Launch",
    "Mods",
    "Tools",
];
const PAGES: [Page; TABS.len()] = [
    Page::Home,
    Page::Graphics,
    Page::Display,
    Page::Controls,
    Page::Overlay,
    Page::Experimental,
    Page::PreLaunch,
    Page::Mods,
    Page::Tools,
];
const PLAY: u32 = 1;
const NEXT: u32 = 2;
const BROWSE: u32 = 3;
const BACK: u32 = 4;
const DONE: u32 = 5;
const STEAM: u32 = 7;
const REPORT: u32 = 8;
const HEAP: u32 = 9;
const PRESET: u32 = 10;
const NAV: u32 = 20;
const UNDO: u32 = 35;
const GAME: u32 = 39;
const PREV: u32 = 41;
const MORE: u32 = 42;
const ACCOUNT: u32 = 43;
const CONSENT: u32 = 46;
const CLEAN: u32 = 47;
const DEVELOPER: u32 = 49;
const DESKTOP: u32 = 53;
const INCLUDE_SAVE: u32 = 54;
const SHADER_ROWS: [&str; 2] = ["prewarm_tier", "compile_speed"];
const CACHE_PICK: u32 = 55;
const CACHE_RESET: u32 = 56;
const RAW_TOGGLE: u32 = 57;
const EXT_RELOAD: u32 = 60;
const EXT_KEEP: u32 = 61;
const MIG_DISMISS: u32 = 62;
const TREE_FIX: u32 = 63;
const QUAR_RESTORE: u32 = 64;
const UPDATE_APPLY: u32 = 65;
const UPDATE_OPEN: u32 = 66;
const CANCEL: u32 = 67;
const CACHE_OPEN: u32 = 68;
const CACHE_CLEAR: u32 = 69;
const LOGS: u32 = 70;
const LMB_FILE: u32 = 71;
const SAVES: u32 = 73;
const HISTORY: u32 = 74;
const SAVE_BACKUP: u32 = 76;
const SAVE_PICK: u32 = 77;
const SHADERS: u32 = 78;
const LAUNCH_DISMISS: u32 = 79;
const REPORT_REVEAL: u32 = 80;
const UPDATE_DISMISS: u32 = 81;
const OLD_CACHE: u32 = 82;
const BUG_REPORTS: u32 = 83;
const HOME_MODS_PILL: u32 = 84;
const MOD_VISE_INSTALL: u32 = 85;
const MOD_VISE_ROLLBACK: u32 = 86;
const MOD_VISE_MASTER: u32 = 87;
const MOD_VISE_MENU: u32 = 88;
const MOD_VISE_ZIP: u32 = 89;
const MOD_ADD: u32 = 90;
const MOD_OPEN_ROOT: u32 = 91;
const MOD_CLEAN_LAUNCH: u32 = 92;
const MOD_FILTER_BASE: u32 = 93;
const ROW: u32 = 100;
const TITLE: u32 = 300;
const RESTORE: u32 = 500;
const PAGE_SIZE: usize = 7;
const LIST_PAGE: usize = 5;
const KEY_TAB: u32 = 9;
const KEY_BACK_TAB: u32 = 0x109;
const KEY_PAGE_UP: u32 = 33;
const KEY_PAGE_DOWN: u32 = 34;
const KEY_END: u32 = 35;
const KEY_HOME: u32 = 36;
const GUARD: u32 = 600;
const CRASH: u32 = 700;
const SAVE_SOURCE: u32 = 800;
const BACKUP: u32 = 850;
const MOD_ITEM_BASE: u32 = 0x0100_0000;
const MOD_ITEM_END: u32 = 0x0200_0000;
const MOD_CONFLICT_FIX: u32 = 0x0200_0000;
const MOD_CONFLICT_END: u32 = 0x0300_0000;
const MOD_DIR_SCRIPTS: u32 = 1900;
const MOD_DIR_PLUGINS: u32 = 1901;
const MOD_DIR_STREAM: u32 = 1902;
const MOD_DIR_ROOT: u32 = 1903;
const HOME_ACHIEVEMENTS_PILL: u32 = 2000;
const TOOLS_ACHIEVEMENTS: u32 = 2001;
const ACH_FILTER_BASE: u32 = 2010;
const ACH_SET_ENABLED: u32 = 2020;
const ACH_SET_TOASTS: u32 = 2021;
const ACH_SET_SOUND: u32 = 2022;
const ACH_SET_VOLUME: u32 = 2023;
const ACH_SET_POSITION: u32 = 2024;
const ACH_SET_HIDE_SECRETS: u32 = 2025;
const ACH_SET_PROGRESS_TOASTS: u32 = 2026;
const ACH_IMPORT: u32 = 2030;
const ACH_RESET: u32 = 2031;
const UPDATE_CHECK: u32 = 2040;
const UPDATE_LATER: u32 = 2041;
const UPDATE_SKIP: u32 = 2042;
const UPDATE_ROLLBACK: u32 = 2043;
const SETTINGS_SEARCH: u32 = 2044;
const SETTINGS_SEARCH_CLEAR: u32 = 2045;
const PRESET_IMPORT: u32 = 2046;
const PRESET_EXPORT: u32 = 2047;
const ALLOW_CUSTOM_EXE: u32 = 2048;
const CACHE_PORTABLE: u32 = 2049;
const LARGE_PAGES: u32 = 2052;
const POWER_SETTINGS: u32 = 2054;
const PAGEFILE: u32 = 2056;
const PAGEFILE_SETTINGS: u32 = 2057;
const MFG_INSTALL: u32 = 2058;
const MFG_REMOVE: u32 = 2059;
const HEALTH_ROW: u32 = 2060;
const SM86_DOWNLOAD: u32 = 2061;
const SM86_INSTALL: u32 = 2062;
const SM86_REMOVE: u32 = 2063;
const SM86_TOGGLE: u32 = 2064;
const SM86_ENGINE: u32 = 2065;
const SM86_HUD: u32 = 2066;
const MFG_DOWNLOAD: u32 = 2080;
const USE_SMART: u32 = 2081;
const KEEP_FULL: u32 = 2082;
const OPEN_NATIVE_SETUP: u32 = 2083;
const TOAST: u32 = 2084;
const UPDATE_CANCEL: u32 = 2085;
const CONFIG_RESTORE: u32 = 2086;
const SAVE_ERROR_DISMISS: u32 = 2087;
const BANNER_MORE: u32 = 2088;
const MIG_SHADER_DISMISS: u32 = 2089;
const MIG_ENV_DISMISS: u32 = 2090;
const MIG_TREE_DISMISS: u32 = 2091;
const QUAR_DISMISS: u32 = 2092;
const ADVANCED_TOGGLE: u32 = 2093;
const PRESET_UNDO: u32 = 2094;
const PRESET_KEEP: u32 = 2095;
const ACH_ITEM_BASE: u32 = 2100;
const CHOICE: u32 = 2700;
const TEMPLATE: u32 = 3000;
const RELEASES: &str = "https://github.com/larp-more-better/larp-more-better/releases";

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Page {
    Setup(u8),
    NativeSetup,
    Home,
    Graphics,
    Display,
    Controls,
    Mods,
    Tools,
    Achievements,
    Shader,
    Saves,
    Snapshots,
    Overlay,
    Experimental,
    PreLaunch,
    Launching,
    Crash,
}
impl Page {
    fn tab(self) -> Option<usize> {
        match self {
            Self::Achievements => Self::Home.tab(),
            Self::Shader | Self::Saves | Self::Snapshots => Self::Tools.tab(),
            page => PAGES.iter().position(|candidate| *candidate == page),
        }
    }
    fn section(self) -> Option<Section> {
        Some(match self {
            Self::Graphics => Section::Core,
            Self::Display => Section::Display,
            Self::Controls => Section::Controls,
            Self::Overlay => Section::Overlay,
            Self::Experimental => Section::Advanced,
            Self::PreLaunch => Section::PreLaunch,
            _ => return None,
        })
    }
    fn list(self) -> bool {
        self.section().is_some()
    }
}
fn select_streamline(doc: &mut LmbDoc) {
    doc.set("graphics", "fg_backend", "dlss_streamline");
    if doc
        .get("graphics", "fg_multiplier")
        .is_none_or(|value| value.as_str() == Some("off"))
    {
        doc.set("graphics", "fg_multiplier", "2x");
    }
}
fn enable_sm86(doc: &mut LmbDoc) {
    select_streamline(doc);
    doc.set("graphics", "sm86_fg", "on");
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Item {
    Head(Section),
    Row(usize),
    Preset(usize),
    Choice(usize, usize),
    Guard(usize),
    MfgUnlocker,
    Sm86Fg,
}
#[derive(Debug, PartialEq)]
pub enum Action {
    None,
    Play,
    Pick,
    PickNativeSource,
    PickNativeInstall,
    PickCache,
    PickSave,
    PickModFiles,
    PickViseZip,
    PickPresetImport,
    PickMfgUnlocker,
    PickSm86Fg,
    Reveal(PathBuf),
    Open(PathBuf),
    Draft(String),
    Copy(String),
    DeveloperMode,
    PagefileSettings,
    PowerSettings,
    Hide,
    Restore,
    Restart(PathBuf),
    Quit,
}
#[derive(Clone, Debug)]
pub enum Input {
    Move(f32, f32),
    Down(f32, f32),
    Up(f32, f32),
    Wheel(f32),
    Key(u32),
    BackTab,
    Char(char),
    Search,
    Pad(u16),
    DropFiles(Vec<PathBuf>),
}
/// The pointer shape the window shows over whatever sits under the mouse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cursor {
    #[default]
    Arrow,
    Hand,
    Text,
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum LargePageNotice {
    EnabledNeedsSignOut,
    GrantedRebootAndRunAsAdmin,
    Canceled,
    Error(String),
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum InputMode {
    Pointer,
    Keyboard,
    Gamepad,
}
#[derive(Debug)]
enum Job {
    Cleaned(u64),
    Steam,
    Report(PathBuf),
    Heap(nv_heap::Record, Option<String>),
    LargePages(Result<large_pages::EnableOutcome, String>),
    Pagefile(Result<pagefile::FixOutcome, String>),
    Updated(updater::UpdateApplyReport),
    Cache(u64),
    CacheMoved { dst: PathBuf, bytes: u64 },
    OldCache(u64),
    Imported(saves::ImportResult),
    SavesRestored(saves::ImportResult),
    Backup(Option<PathBuf>),
    ViseInstalled(mods::ViseInstallResult),
    ViseChecked(mods::ViseReleaseInfo),
    ViseRolledBack(String),
    ModsImported(mods::ImportSummary),
    MfgDownloaded(mfg_unlocker::DownloadedUnlocker),
    Sm86Staged(sm86_fg::StagedSm86),
    AchievementsImported(achievements::ImportResult),
    InstallMoved(PathBuf),
}
struct Task {
    worker: std::thread::JoinHandle<Result<Job>>,
    label: &'static str,
    progress: Arc<AtomicUsize>,
    update_progress: Option<Arc<std::sync::Mutex<updater::UpdateProgress>>>,
    cancel: Option<updater::CancelToken>,
}

impl Task {
    fn canceling(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(updater::CancelToken::is_canceled)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum UpdateCheckState {
    #[default]
    Idle,
    Checking,
    UpToDate(String),
    Available(String),
    Skipped(String),
    Failed(String),
}
#[derive(Clone, Copy, Debug)]
struct SettingsChangedOutside;
impl std::fmt::Display for SettingsChangedOutside {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("lmb.toml changed outside the launcher")
    }
}
impl std::error::Error for SettingsChangedOutside {}
struct HeapReading {
    dir: PathBuf,
    gpu: String,
    driver: String,
    leaf: String,
    target: u32,
    value: Option<u32>,
}
impl HeapReading {
    fn record(self) -> Result<nv_heap::Record> {
        nv_heap::Record::observe(
            &self.dir,
            &self.gpu,
            &self.driver,
            &self.leaf,
            Some(self.target),
            self.value,
        )
    }
}
pub(crate) type Http = Arc<dyn updater::HttpClient + Send + Sync>;
const GAME_PROBE_INTERVAL: Duration = Duration::from_millis(1750);
type Stamp = Option<(SystemTime, u64)>;
pub struct AppState {
    root: PathBuf,
    art: PathBuf,
    smoke: bool,
    pub game: Option<PathBuf>,
    titles: Vec<PathBuf>,
    release: Option<discover::Release>,
    version: String,
    pub(crate) hw: discover::Hardware,
    banner: Option<String>,
    cfg: LmbConfig,
    settings: LmbDoc,
    preset_stamp: preset_library::PresetStamp,
    pipeline: EffectivePipeline,
    presets: Vec<Preset>,
    preset_open: bool,
    open_choice: Option<usize>,
    preset_notice: Option<String>,
    recommendation: Option<(Box<LmbConfig>, Stamp)>,
    game_running: bool,
    next_game_probe: Instant,
    game_probe: Option<std::thread::JoinHandle<bool>>,
    process_running: bool,
    saved: LmbConfig,
    stamp: Stamp,
    pending: Option<Instant>,
    note: String,
    save_error: Option<String>,
    config_error: Option<ConfigError>,
    external: bool,
    guardrails: Vec<frontier::Guardrail>,
    migration: Option<migrate::MigrationReport>,
    quarantine: Option<migrate::ShaderQuarantineNotice>,
    local_app_data: Option<PathBuf>,
    inherited_cache_dir: Option<PathBuf>,
    update_notice: Option<String>,
    health: Option<preflight::HealthReport>,
    health_job: Option<std::thread::JoinHandle<Result<preflight::HealthReport>>>,
    carry_job: Option<frontier::CarryJob>,
    update: Option<updater::ReleaseInfo>,
    update_job: Option<std::thread::JoinHandle<Result<updater::UpdateStatus>>>,
    update_check_state: UpdateCheckState,
    update_check_manual: bool,
    update_dismissed: bool,
    rollback: Option<updater::RollbackInfo>,
    http: Http,
    update_fallback_api: Option<&'static str>,
    page: Page,
    focus: u32,
    down: Option<(u32, Part)>,
    slider_drag: Option<(u32, f32, f32)>,
    hover: Option<u32>,
    pointer: Option<(f32, f32)>,
    mode: InputMode,
    scroll: f32,
    scroll_max: f32,
    show_advanced: bool,
    raw_tweaks: bool,
    reveal: bool,
    typing: Option<(usize, String)>,
    settings_search: String,
    search_focused: bool,
    cache_bytes: u64,
    smart_offer: bool,
    smart_prewarm_answered: bool,
    offset: usize,
    libraries: Vec<PathBuf>,
    steam: Vec<(PathBuf, u32)>,
    account: usize,
    installed: bool,
    first_steam: bool,
    close_steam: bool,
    include_save: bool,
    heap: Option<nv_heap::Record>,
    heap_status: String,
    large_pages: large_pages::LargePageStatus,
    large_pages_note: Option<LargePageNotice>,
    probe: Option<std::thread::JoinHandle<Result<HeapReading>>>,
    snapshots: Vec<store::SnapshotInfo>,
    save_sources: Vec<saves::SaveSource>,
    backups: Vec<PathBuf>,
    last_report: Option<PathBuf>,
    mod_inv: mods::ModInventory,
    mod_filter: ModFilter,
    mod_selected: usize,
    mod_slots: ModSlots,
    conflict_slots: ModSlots,
    vise_latest: Option<mods::ViseReleaseInfo>,
    achievements: achievements::AchievementsSnapshot,
    ach_filter: AchievementFilter,
    ach_selected: usize,
    developer_mode: Option<bool>,
    confirm: Option<PendingConfirm>,
    banner_page: usize,
    undo: Option<String>,
    message: String,
    until: f64,
    task: Option<Task>,
    cleanup: legacy_cache::Cleanup,
    after: Option<u32>,
    launch: Option<Launch>,
    launch_error: Option<String>,
    crash: Option<preflight::CrashDiagnosis>,
    native_setup: NativeSetupViewState,
    native_backend: Option<native_setup_backend::NativeSetupBackend>,
    native_shader_mode: Option<core::native_setup::ShaderMode>,
    native_setup_actions: Vec<SetupUiAction>,
    pub hits: HitMap,
    displayed: larp_ui::primitives::Stamp,
    mask: u32,
    clock: Instant,
    pub packet: FramePacket,
    pub text: Option<TextSystem>,
    seq: u64,
    pub backdrop: Image,
    alternate: Option<Image>,
    pub home_bg: bool,
    pub bg_revision: u64,
    sources: Option<(Option<image::DynamicImage>, Option<image::DynamicImage>)>,
    custom_art: bool,
    logo_art: bool,
    pub live_resize: bool,
    resampled: bool,
    springs: std::collections::HashMap<u32, Spring>,
    pub animate: bool,
    pub os_reduce: bool,
}

#[cfg(not(windows))]
fn developer_mode() -> Option<bool> {
    None
}

#[cfg(windows)]
fn developer_mode() -> Option<bool> {
    use windows::{
        Win32::{
            Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS},
            System::Registry::*,
        },
        core::{PCWSTR, w},
    };
    let mut key = HKEY::default();
    let mut value = 0u32;
    let mut bytes = size_of::<u32>() as u32;
    unsafe {
        match RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            w!("SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\AppModelUnlock"),
            None,
            KEY_QUERY_VALUE,
            &mut key,
        ) {
            ERROR_SUCCESS => {}
            ERROR_FILE_NOT_FOUND => return Some(false),
            _ => return None,
        }
        let status = RegGetValueW(
            key,
            PCWSTR::null(),
            w!("AllowDevelopmentWithoutDevLicense"),
            RRF_RT_REG_DWORD,
            None,
            Some((&raw mut value).cast()),
            Some(&mut bytes),
        );
        let _ = RegCloseKey(key);
        match status {
            ERROR_FILE_NOT_FOUND => Some(false),
            ERROR_SUCCESS if bytes == 4 && value <= 1 => Some(value == 1),
            _ => None,
        }
    }
}

fn file_stamp(root: &Path) -> Stamp {
    let meta = fs::metadata(root.join("lmb.toml")).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

impl AppState {
    pub fn refresh_developer_mode(&mut self) {
        self.developer_mode = developer_mode();
    }

    // Construct all installation-dependent state off the window thread. The
    // caller keeps pumping messages until the complete state can be adopted.
    pub fn start_gui(
        root: PathBuf,
        art: impl FnOnce() -> Result<PathBuf> + Send + 'static,
    ) -> Result<std::thread::JoinHandle<Result<Self>>> {
        Ok(std::thread::Builder::new()
            .name("launcher-startup".into())
            .spawn(move || Self::open(&root, art()?, false))?)
    }

    pub fn open(root: &Path, art: PathBuf, smoke: bool) -> Result<Self> {
        Self::open_with(root, art, smoke, Arc::new(updater::WinHttpClient))
    }

    pub(crate) fn open_with(root: &Path, art: PathBuf, smoke: bool, http: Http) -> Result<Self> {
        let real_root = legacy_cache::real_directory(root);
        let root = core::resolved_root(root)?;
        let native_install = discover::launch_target(&root) == discover::LaunchTarget::NativeDirect;
        let verify = || match discover::verify(&root) {
            Ok(release) => Ok(Some(release)),
            Err(_) if native_install => Ok(None),
            Err(e) => Err(e),
        };
        #[cfg(windows)]
        let (verified, probe) = if smoke {
            (verify(), None)
        } else {
            match nv_heap::open(&root) {
                Ok((release, probe)) => (Ok(Some(release)), probe),
                Err(_) if native_install => (Ok(None), None),
                Err(e) => (Err(e), None),
            }
        };
        #[cfg(not(windows))]
        let verified = verify();
        let (release, banner) = match verified {
            Ok(r) => (r, None),
            Err(e) => (None, Some(format!("Read only · {e:#}"))),
        };
        let version = updater::installed_version(&root);
        let (libraries, xbox) = if smoke {
            (vec![root.join("fake-steam")], Vec::new())
        } else {
            (discover::steam_roots(), discover::xbox_roots())
        };
        let titles = discover::auto_discover_titles(&root, &libraries, &xbox);
        let game = discover::game(&root, &libraries, &xbox);
        let steam = libraries
            .iter()
            .flat_map(|p| {
                steam::accounts(p)
                    .unwrap_or_default()
                    .into_iter()
                    .map(move |a| (p.clone(), a))
            })
            .collect();
        let hw = if smoke {
            discover::Hardware {
                gpu: Some("NVIDIA GeForce RTX 5090".into()),
                vendor: Some(0x10de),
                dedicated_mib: Some(32 * 1024),
                vram_budget_mib: Some(32 * 1024),
                ..Default::default()
            }
        } else {
            discover::hardware()
        };
        let rollback = updater::available_rollback(&root);
        let presets = preset_library::discover(&root);
        let cfg = LmbConfig::default();
        let pipeline = frontier::effective_pipeline(&root, &cfg, &hw);
        let release_running = release.is_some() && launch::check_game_processes(&root).is_err();
        let mut s = Self {
            local_app_data: if smoke {
                Some(root.join("fixture-local"))
            } else {
                std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
            },
            inherited_cache_dir: if smoke {
                None
            } else {
                frontier::inherited_env_cache_dir()
            },
            root: root.clone(),
            art,
            smoke,
            game,
            titles,
            release,
            version,
            heap_status: if nv_heap::is_running_under_wine() {
                nv_heap::WINE_SKIP_STATUS
            } else if hw.vendor == Some(0x10de) {
                "NVIDIA driver profile unavailable for this build"
            } else {
                "Requires a supported NVIDIA graphics card"
            }
            .into(),
            hw,
            banner,
            cfg,
            settings: LmbDoc::new(),
            preset_stamp: preset_library::PresetStamp::Missing,
            pipeline,
            presets,
            preset_open: false,
            open_choice: None,
            preset_notice: None,
            recommendation: None,
            game_running: false,
            next_game_probe: Instant::now() + GAME_PROBE_INTERVAL,
            game_probe: None,
            process_running: release_running,
            saved: LmbConfig::default(),
            stamp: None,
            pending: None,
            note: String::new(),
            save_error: None,
            config_error: None,
            external: false,
            guardrails: vec![],
            migration: None,
            quarantine: None,
            update_notice: None,
            health: None,
            health_job: None,
            carry_job: None,
            update: None,
            update_job: None,
            update_check_state: UpdateCheckState::Idle,
            update_check_manual: false,
            update_dismissed: false,
            rollback,
            http,
            update_fallback_api: updater::DEFAULT_FALLBACK_RELEASE_API,
            page: Page::Home,
            focus: PLAY,
            down: None,
            slider_drag: None,
            hover: None,
            pointer: None,
            mode: InputMode::Pointer,
            scroll: 0.,
            scroll_max: 0.,
            show_advanced: false,
            raw_tweaks: false,
            reveal: false,
            typing: None,
            settings_search: String::new(),
            search_focused: false,
            cache_bytes: 0,
            smart_offer: false,
            smart_prewarm_answered: false,
            offset: 0,
            libraries,
            steam,
            account: 0,
            installed: false,
            first_steam: false,
            close_steam: false,
            include_save: false,
            heap: None,
            large_pages: large_pages::detect_status(),
            large_pages_note: None,
            probe: None,
            snapshots: vec![],
            save_sources: vec![],
            backups: vec![],
            last_report: None,
            mod_inv: mods::ModInventory::default(),
            mod_filter: ModFilter::All,
            mod_selected: 0,
            mod_slots: ModSlots::default(),
            conflict_slots: ModSlots::default(),
            vise_latest: None,
            achievements: achievements::AchievementsSnapshot::default(),
            ach_filter: AchievementFilter::All,
            ach_selected: 0,
            developer_mode: developer_mode(),
            confirm: None,
            banner_page: 0,
            undo: None,
            message: String::new(),
            until: 0.,
            task: None,
            cleanup: Default::default(),
            after: None,
            launch: None,
            launch_error: None,
            crash: None,
            native_setup: NativeSetupViewState::new(Some(root.to_path_buf())),
            native_backend: (native_install || discover::has_native_setup_payload(&root))
                .then(Default::default),
            native_shader_mode: None,
            native_setup_actions: Vec::new(),
            hits: HitMap::default(),
            displayed: Default::default(),
            mask: 0,
            clock: Instant::now(),
            packet: FramePacket::with_capacity(),
            text: Some(TextSystem::new()),
            seq: 0,
            backdrop: Image::new(0, 0),
            alternate: None,
            home_bg: false,
            bg_revision: 0,
            sources: None,
            custom_art: false,
            logo_art: false,
            live_resize: false,
            resampled: true,
            springs: Default::default(),
            animate: false,
            os_reduce: false,
        };
        s.game_running =
            s.live() && launch::ensure_settings_idle(&s.root, s.process_running).is_err();
        s.load_config();
        if s.writable() {
            if let Ok(restored) = mods::inventory::restore_stashed_proxies(&s.root)
                && !restored.is_empty()
            {
                s.log(&format!(
                    "Restored clean-session proxies on startup: {}",
                    restored.join(", ")
                ));
            }
            let _ = mods::ensure_mods_dirs(&s.root);
        }
        s.refresh_mods();
        s.refresh_achievements();
        if real_root
            && s.writable()
            && !smoke
            && let Some(r) = &s.release
        {
            s.cleanup.scan(s.root.clone(), r);
        }
        s.check_steam();
        s.passive_update_check(std::env::var_os(updater::EXTERNAL_UPDATER_VAR).as_deref());
        #[cfg(windows)]
        if !smoke
            && let Some(r) = &s.release
            && s.banner.is_none()
            && nv_heap::should_probe_drs(
                s.hw.vendor,
                s.hw.dedicated_mib,
                nv_heap::is_running_under_wine(),
            )
            && let Some(target) = nv_heap::target(s.hw.vendor, s.hw.dedicated_mib)
            && let Some(leaf) = r.exe.file_name().and_then(|n| n.to_str())
        {
            let leaf = leaf.to_owned();
            let gpu = s.hw.gpu.clone().unwrap_or("NVIDIA".into());
            let driver =
                s.hw.driver_version
                    .clone()
                    .unwrap_or_else(|| "unknown".into());
            match std::thread::Builder::new().spawn(move || {
                let dir = nv_heap::profile_dir().context("Cannot access NVIDIA profile folder")?;
                let heap = probe.context("NVIDIA profile unavailable")?.query()?;
                Ok(HeapReading {
                    dir,
                    gpu,
                    driver,
                    leaf,
                    target: heap.wanted(target),
                    value: heap.configured,
                })
            }) {
                Ok(p) => s.probe = Some(p),
                Err(e) => s.heap_status = format!("Cannot start NVIDIA profile check · {e}"),
            }
        }
        if native_install {
            s.native_setup.texture_packs_total = 0;
            s.native_setup.shader_baker_available = core::native_setup::has_shader_baker(&root);
            s.native_setup.ready_to_play = s.recorded_setup_is_ready();
            if s.native_setup.ready_to_play {
                s.game = core::native_setup::recorded_source(&root)
                    .and_then(|source| discover::resolve_executable(&source));
            } else {
                s.goto(Page::NativeSetup);
            }
            s.start_native_scan()?;
        } else if !smoke && s.probe.is_none() {
            s.start_health();
        }
        Ok(s)
    }

    pub(crate) fn load_config(&mut self) {
        self.migration = None;
        self.quarantine = None;
        self.update_notice = None;
        self.config_error = None;
        let loaded = if self.writable() && self.release.as_ref().is_some_and(|r| r.is_v07) {
            migrate::migrate_if_needed_with_hardware(&self.root, Some(&self.hw)).map(
                |(cfg, report)| {
                    if report.migrated
                        || report.tree_tess_carryover
                        || report.ignored_env_ini
                        || report.shader_replace_normalized
                    {
                        self.migration = Some(report);
                    }
                    cfg
                },
            )
        } else {
            store::load_lmb(&self.root)
        };
        match loaded {
            Ok(cfg) => {
                self.saved = cfg.clone();
                self.cfg = cfg;
                self.remember_last_good();
            }
            Err(e) => self.set_config_error(&e),
        }
        self.stamp = file_stamp(&self.root);
        if self.writable()
            && let Some(r) = self.release.as_ref().filter(|r| r.is_v07)
        {
            match migrate::check_and_quarantine_shader_replace(&self.root, &r.version) {
                Ok(notice) => self.quarantine = notice,
                Err(e) => self.log(&format!("Shader check failed: {e:#}")),
            }
            if let Some(msg) = migrate::normalize_missing_shader_replace(&self.root, &mut self.cfg) {
                self.log(&msg);
                self.save_quietly("Shader Replace switched to Auto");
                let report = self.migration.get_or_insert_with(Default::default);
                report.shader_replace_normalized = true;
                report.warnings.push(msg);
            }
        }
        self.reconcile_shader_cache();
        self.adopt_game_dir();
        self.recheck();
        let playable = self
            .game
            .as_deref()
            .is_some_and(discover::is_in_game_folder);
        let setup = self.writable()
            && !self.native_install()
            && (!self.cfg.meta.setup_done || !playable);
        self.goto(if setup { Page::Setup(1) } else { Page::Home });
    }

    fn adopt_game_dir(&mut self) {
        let dir = PathBuf::from(self.cfg.meta.game_dir.trim());
        if dir.is_absolute()
            && let Some(exe) = discover::resolve_executable(&dir)
        {
            self.game = Some(exe);
        }
    }

    fn remember_last_good(&self) {
        if self.settings_unlocked()
            && let Err(e) = store::remember_last_good(&self.root)
        {
            self.log(&format!("Could not keep a good copy of lmb.toml: {e:#}"));
        }
    }

    fn reconcile_shader_cache(&mut self) {
        if !self.writable() || self.cfg != self.saved {
            return;
        }
        let Some(release) = self.release.as_ref().filter(|r| r.is_v07) else {
            return;
        };
        let outcome = frontier::reconcile_cache_epoch_with_inherited(
            &self.root,
            &mut self.cfg,
            frontier::ReleaseShaders::of(release),
            self.local_app_data.as_deref(),
            self.inherited_cache_dir.as_deref(),
        );
        self.update_notice = outcome.notice;
        if let Some(carry) = outcome.carry {
            self.start_catalog_carry(carry);
        }
        if outcome.changed {
            self.save_quietly("Shader cache version recorded");
        }
    }

    fn start_catalog_carry(&mut self, carry: frontier::CatalogCarry) {
        if self.carry_job.is_some() {
            return;
        }
        match carry.start() {
            Ok(job) => self.carry_job = Some(job),
            Err(e) => self.log(&format!("Pipeline catalog not carried: {e:#}")),
        }
    }

    fn stop_catalog_carry(&mut self) {
        if let Some(job) = self.carry_job.take() {
            let outcome = job.stop();
            self.settle_catalog_carry(outcome);
        }
    }

    fn poll_catalog_carry(&mut self) {
        if let Some(job) = self.carry_job.take() {
            let outcome = job.poll();
            self.settle_catalog_carry(outcome);
        }
    }

    fn settle_catalog_carry(
        &mut self,
        outcome: std::result::Result<Result<frontier::LaunchClaim>, frontier::CarryJob>,
    ) {
        match outcome {
            Err(running) => self.carry_job = Some(running),
            Ok(claim) => {
                if let Err(e) = claim.and_then(|claim| claim.carried) {
                    self.log(&format!("Pipeline catalog not carried: {e:#}"));
                }
            }
        }
    }

    fn carry_settled(&self) -> Result<()> {
        ensure!(
            self.carry_job.is_none(),
            "Wait for the shader cache carry-over to finish"
        );
        Ok(())
    }

    pub(crate) fn carry_status(&self) -> Option<String> {
        let job = self.carry_job.as_ref()?;
        Some(match job.percent() {
            Some(percent) => {
                format!("Carrying compiled pipelines into the new shader cache… {percent}%")
            }
            None => "Carrying compiled pipelines into the new shader cache…".into(),
        })
    }

    fn save_quietly(&mut self, summary: &str) {
        match store::save_lmb(&self.root, &self.cfg, summary) {
            Ok(_) => {
                self.saved = self.cfg.clone();
                self.stamp = file_stamp(&self.root);
                self.remember_last_good();
            }
            Err(e) => {
                self.log(&format!("Could not save lmb.toml: {e:#}"));
                self.cfg = self.saved.clone();
            }
        }
    }

    fn acknowledge_update(&mut self) -> Result<()> {
        ensure!(self.writable(), "Read only");
        if let Some(release) = self.release.as_ref() {
            frontier::ReleaseShaders::of(release).acknowledge(&mut self.cfg);
            self.save_quietly("Update acknowledged");
        }
        self.update_notice = None;
        Ok(())
    }

    pub(crate) fn old_cache(&self) -> Option<PathBuf> {
        frontier::old_cache_dir_with_inherited(
            &self.root,
            &self.cfg,
            self.local_app_data.as_deref(),
            self.inherited_cache_dir.as_deref(),
        )
        .filter(|dir| dir.is_dir())
    }

    fn start_health(&mut self) {
        if self.smoke || self.health_job.is_some() {
            return;
        }
        let root = self.root.clone();
        let cfg = self.cfg.clone();
        let hw = self.hw.clone();
        let under_wine = nv_heap::is_running_under_wine();
        let heap = nv_heap::effective_health_heap_mib(self.heap.as_ref(), under_wine);
        let game_dir = self
            .game
            .as_ref()
            .and_then(|g| g.parent())
            .map(Path::to_path_buf);
        if let Ok(job) = std::thread::Builder::new().spawn(move || {
            preflight::run_health_checks_with_wine(
                &root,
                &cfg,
                &hw,
                heap,
                game_dir.as_deref(),
                under_wine,
            )
        }) {
            self.health_job = Some(job);
        }
    }

    fn passive_update_check(&mut self, external_updater: Option<&std::ffi::OsStr>) {
        if !self.smoke
            && self.cfg.updates.check_on_startup
            && self.cfg.ui.check_updates
            && (self.live() || self.native_backend.is_some())
            && updater::startup_check_allowed(external_updater)
        {
            self.start_update_check(false);
        }
    }

    fn start_update_check(&mut self, manual: bool) {
        if self.update_job.is_some() {
            if manual {
                self.update_check_manual = true;
            }
            return;
        }
        let http = self.http.clone();
        let fallback_api = self.update_fallback_api;
        let version = if self.version.trim().is_empty() {
            updater::installed_version(&self.root)
        } else {
            self.version.clone()
        };
        let channel = updater::UpdateChannel::parse(&self.cfg.updates.channel);
        let skipped = self.cfg.updates.skipped_version.clone();
        self.update_check_manual = manual;
        self.update_check_state = UpdateCheckState::Checking;
        if manual {
            self.update_dismissed = false;
        }
        if let Ok(job) = std::thread::Builder::new().spawn(move || {
            let opts = updater::UpdateCheckOptions {
                channel,
                skipped_version: (!skipped.trim().is_empty()).then_some(skipped.as_str()),
                ignore_skipped: manual,
            };
            updater::check_for_updates_with_options(
                &version,
                updater::DEFAULT_RELEASE_API,
                fallback_api,
                &opts,
                &*http,
            )
        }) {
            self.update_job = Some(job);
        } else {
            self.update_check_state =
                UpdateCheckState::Failed("Could not start update check".into());
        }
    }

    pub(crate) fn update_status_line(&self) -> String {
        match &self.update_check_state {
            UpdateCheckState::Idle => "Not checked yet".into(),
            UpdateCheckState::Checking => "Checking for updates…".into(),
            UpdateCheckState::UpToDate(_) => "Up to date".into(),
            UpdateCheckState::Available(tag) => format!("Update available ({tag})"),
            UpdateCheckState::Skipped(msg) => msg.clone(),
            UpdateCheckState::Failed(_) => "Offline · update check unavailable".into(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn log(&self, message: &str) {
        launch::launcher_log(&self.root, message);
    }
    pub fn refresh_display(&mut self, hw: discover::Hardware) -> Result<()> {
        self.hw = hw;
        self.recheck();
        Ok(())
    }
    fn check_steam(&mut self) {
        self.installed = self.steam.get(self.account).is_some_and(|(p, a)| {
            steam::installed(p, *a, &core::current_launcher_exe(&self.root)).unwrap_or(false)
        })
    }
    fn recheck(&mut self) {
        self.settings = self.cfg.document();
        self.preset_stamp = preset_library::preset_stamp(&self.settings);
        self.pipeline = frontier::effective_pipeline(&self.root, &self.cfg, &self.hw);
        self.guardrails =
            frontier::guardrails_for_pipeline(&self.root, &self.cfg, &self.hw, &self.pipeline);
    }
    fn has_hosted_release(&self) -> bool {
        self.release
            .as_ref()
            .is_some_and(|release| release.launch_target() == discover::LaunchTarget::Hosted)
    }

    fn native_install(&self) -> bool {
        discover::launch_target(&self.root) == discover::LaunchTarget::NativeDirect
    }

    pub fn live(&self) -> bool {
        self.release.is_some()
    }
    fn ensure_update_allowed(&self) -> Result<()> {
        ensure!(
            !self.canceling_update(),
            "The last update is still canceling. Try again in a moment"
        );
        ensure!(
            !self.busy() && !self.native_polling(),
            "Wait for the current operation"
        );
        ensure!(
            !self.game_running && self.launch.is_none(),
            "Close the game first"
        );
        tempfile::Builder::new()
            .prefix(".update-check-")
            .tempfile_in(&self.root)
            .context("The install folder is not writable")?;
        updater::ensure_idle_for_update(&self.root)
    }
    fn settings_unlocked(&self) -> bool {
        self.live() && self.banner.is_none() && !self.game_running && self.launch.is_none()
    }
    fn writable(&self) -> bool {
        self.settings_unlocked() && self.config_error.is_none()
    }
    fn saves_paused(&self) -> bool {
        self.external || self.config_error.is_some()
    }
    fn title_id(&self) -> String {
        discover::title_id(&self.root, self.game.as_ref().and_then(|g| g.parent()))
    }
    /// If `lmb.toml` changed on disk (e.g., user edited `[overrides]` in Notepad or F10 flushed
    /// an update) while the launcher has no unsaved in-memory edits, reload disk state first so
    /// subsequent launcher changes never fail on stale stamps or wipe `[overrides]`.
    fn sync_external_if_clean(&mut self) -> Result<()> {
        if self.writable()
            && self.launch.is_none()
            && self.pending.is_none()
            && self.cfg == self.saved
            && self.typing.is_none()
            && file_stamp(&self.root) != self.stamp
        {
            self.reload_cfg();
        }
        self.ensure_config_readable()
    }
    fn require_settings_writer(&self) -> Result<()> {
        ensure!(
            !self.game_running && self.launch.is_none(),
            "Close the game first"
        );
        self.ensure_config_readable()?;
        ensure!(self.writable(), "Read only");
        launch::ensure_settings_idle(&self.root, self.process_running)
    }
    fn edit(&mut self, note: &str, change: impl FnOnce(&mut LmbConfig)) -> Result<()> {
        self.require_settings_writer()?;
        self.sync_external_if_clean()?;
        change(&mut self.cfg);
        self.pending = Some(Instant::now() + Duration::from_millis(250));
        self.note = note.into();
        self.recheck();
        Ok(())
    }
    fn save_now(
        &mut self,
        note: &str,
        change: impl FnOnce(&mut LmbConfig) -> Result<()>,
    ) -> Result<()> {
        self.require_settings_writer()?;
        self.sync_external_if_clean()?;
        change(&mut self.cfg)?;
        self.pending = None;
        self.note = note.into();
        self.recheck();
        self.commit()
    }
    pub fn flush(&mut self) -> Result<()> {
        if self.pending.take().is_some() {
            self.commit()?;
        }
        Ok(())
    }
    fn commit(&mut self) -> Result<()> {
        self.commit_with(|| Ok(()))
    }
    fn commit_with(&mut self, before_save: impl FnOnce() -> Result<()>) -> Result<()> {
        let result = (|| -> Result<Option<String>> {
            self.require_settings_writer()?;
            let summary = self.cfg.diff_summary(&self.saved);
            let summary = if self.cfg == self.saved {
                summary.as_str()
            } else {
                self.note.as_str()
            };
            store::save_lmb_checked(
                &self.root,
                &self.cfg,
                summary,
                Some(self.process_running),
                || {
                    ensure!(file_stamp(&self.root) == self.stamp, SettingsChangedOutside);
                    before_save()
                },
            )
        })();
        match result {
            Ok(id) => {
                self.saved = self.cfg.clone();
                self.stamp = file_stamp(&self.root);
                if self.cfg == self.saved && self.pending.is_none() {
                    self.save_error = None;
                }
                if id.is_some() {
                    self.remember_last_good();
                    let note = std::mem::take(&mut self.note);
                    self.toast(note, id);
                }
                Ok(())
            }
            Err(e) => {
                let reason = format!("{e:#}");
                self.log(&format!("Could not save changes: {reason}"));
                if e.is::<SettingsChangedOutside>() {
                    self.external = true;
                }
                self.save_error = Some(if e.is::<launch::GameRunning>() {
                    "Could not save · close the game first".into()
                } else if self.external {
                    format!("Could not save · {SettingsChangedOutside}")
                } else {
                    format!("Could not save lmb.toml · {reason}")
                });
                Err(e.context("Could not save changes"))
            }
        }
    }
    fn reload_cfg(&mut self) -> bool {
        let loaded = store::load_lmb(&self.root);
        self.accept_reloaded_config(loaded)
    }
    fn reload_after_game(&mut self) -> bool {
        let loaded = store::reload_after_game(&self.root).or_else(|_| store::load_lmb(&self.root));
        self.accept_reloaded_config(loaded)
    }
    fn accept_reloaded_config(&mut self, loaded: Result<LmbConfig>) -> bool {
        let reloaded = match loaded {
            Ok(cfg) => {
                self.saved = cfg.clone();
                self.cfg = cfg;
                self.save_error = None;
                if self.config_error.take().is_some() {
                    self.adopt_game_dir();
                }
                self.remember_last_good();
                true
            }
            Err(e) => {
                self.cfg = self.saved.clone();
                self.set_config_error(&e);
                false
            }
        };
        self.pending = None;
        self.external = false;
        self.typing = None;
        self.slider_drag = None;
        self.stamp = file_stamp(&self.root);
        self.recheck();
        reloaded
    }
    fn game_closed_message(reloaded: bool) -> String {
        if reloaded {
            "Game closed · Settings reloaded".into()
        } else {
            "Game closed".into()
        }
    }
    pub(crate) fn activated(&mut self) {
        self.refresh_developer_mode();
        self.check_external();
        if matches!(self.page, Page::Mods | Page::Home | Page::Achievements) {
            self.refresh_mods();
            self.recheck();
        }
        if matches!(self.page, Page::Home | Page::Tools | Page::Achievements) {
            self.refresh_achievements();
        }
    }
    pub fn check_game_owner(&mut self) -> bool {
        self.refresh_game_owner(launch::check_game_processes)
    }

    fn refresh_game_owner(
        &mut self,
        probe: impl FnOnce(&Path) -> Result<()> + Send + 'static,
    ) -> bool {
        if !self.live() || self.launch.is_some() {
            return false;
        }
        if self
            .game_probe
            .as_ref()
            .is_some_and(std::thread::JoinHandle::is_finished)
        {
            self.process_running = self.game_probe.take().unwrap().join().unwrap_or(true);
            self.next_game_probe = Instant::now() + GAME_PROBE_INTERVAL;
        } else if Instant::now() >= self.next_game_probe {
            self.next_game_probe = Instant::now() + GAME_PROBE_INTERVAL;
            if self.game_probe.is_none() {
                let root = self.root.clone();
                self.game_probe = std::thread::Builder::new()
                    .spawn(move || probe(&root).is_err())
                    .ok();
                if self.game_probe.is_none() {
                    self.process_running = true;
                }
            }
        } else {
            return false;
        }
        let running = launch::ensure_settings_idle(&self.root, self.process_running).is_err();
        if running == self.game_running {
            return false;
        }
        self.preset_open = false;
        self.open_choice = None;
        if running {
            let had_unsaved =
                self.pending.is_some() || self.cfg != self.saved || self.typing.is_some();
            if had_unsaved {
                let _ = self.commit_edits(false);
                if self.commit().is_err() {
                    self.cfg = self.saved.clone();
                    self.save_error = Some(
                        "Game started before unsaved edits could be written · edit in F10".into(),
                    );
                    self.toast(
                        "Game started · unsaved launcher edits couldn't be written (use F10)"
                            .into(),
                        None,
                    );
                }
            }
            self.game_running = true;
            self.pending = None;
            self.typing = None;
            self.external = false;
            self.recheck();
        } else {
            self.game_running = false;
            let reloaded = self.reload_after_game();
            self.toast(Self::game_closed_message(reloaded), None);
        }
        true
    }
    pub fn check_external(&mut self) {
        self.check_game_owner();
        if !self.settings_unlocked() || file_stamp(&self.root) == self.stamp {
            return;
        }
        if self.pending.is_none() && self.cfg == self.saved && self.typing.is_none() {
            if self.reload_cfg() {
                self.toast("Reloaded lmb.toml changes".into(), None);
            }
            return;
        }
        match store::load_lmb(&self.root) {
            Ok(disk)
                if self.typing.is_none() && !self.cfg.has_rebase_conflict(&self.saved, &disk) =>
            {
                self.cfg.rebase_document(&self.saved, &disk);
                self.saved = disk;
                self.stamp = file_stamp(&self.root);
                self.config_error = None;
                self.external = false;
                self.remember_last_good();
                self.recheck();
                self.toast("Merged external lmb.toml changes".into(), None);
            }
            Ok(_) => {
                self.config_error = None;
                self.external = true;
            }
            Err(e) => {
                self.set_config_error(&e);
                self.external = false;
                self.stamp = file_stamp(&self.root);
            }
        }
    }
    fn active_preset(&self) -> &str {
        let preferred = self
            .settings
            .get("meta", "launcher_preset")
            .and_then(|v| v.as_str());
        if self.preset_stamp == preset_library::PresetStamp::Modified {
            return "Custom";
        }
        if let Some(preset) =
            preferred.and_then(|name| self.presets.iter().find(|p| p.name == name))
        {
            if self.preset_stamp != preset_library::PresetStamp::Missing {
                return &preset.name;
            }
            return presets::detect_active_preset(&self.settings, std::slice::from_ref(preset));
        }
        presets::detect_active_preset(&self.settings, &self.presets)
    }
    fn preset_base(&self) -> Option<&str> {
        let preferred = self
            .settings
            .get("meta", "launcher_preset")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("custom"));
        if preferred.is_some() {
            return preferred;
        }
        self.settings
            .get("meta", "profile")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| {
                !s.is_empty()
                    && !matches!(
                        s.to_ascii_lowercase().as_str(),
                        "custom" | "auto" | "default"
                    )
            })
    }
    pub(crate) fn preset_label(&self) -> String {
        let active = self.active_preset();
        if active != "Custom" {
            return preset_library::display_name(active).to_owned();
        }
        match self.preset_base() {
            Some(base) => format!("{} (modified)", preset_library::display_name(base)),
            None => "Custom".to_owned(),
        }
    }
    fn modified_base_index(&self) -> Option<usize> {
        if self.selected().is_some() {
            return None;
        }
        let base = self.preset_base()?;
        let found = preset_library::find(&BUILTIN_PRESETS[..], base)?;
        BUILTIN_PRESETS.iter().position(|p| p.name == found.name)
    }
    fn selected(&self) -> Option<usize> {
        let name = self.active_preset();
        self.presets.iter().position(|preset| preset.name == name)
    }
    fn recommendation_label(&self) -> String {
        let name = preset_library::display_name(&BUILTIN_PRESETS[self.recommended()].name);
        match self.hw.dedicated_mib.filter(|n| *n >= 512) {
            Some(mib) => format!(
                "Recommended for your {} GPU: {name}",
                paint::readable_mib(mib)
            ),
            None => format!("Recommended preset: {name}"),
        }
    }
    fn recommended(&self) -> usize {
        let key = preflight::recommended_profile_for_vram(self.hw.dedicated_mib);
        match key {
            "ps5-pro" => 0,
            "series-s" => 2,
            "low-spec" | "low-end" => 3,
            "high-end" => 4,
            _ => 1,
        }
    }
    fn apply_native_recommendation(&mut self) -> Result<()> {
        self.sync_external_if_clean()?;
        if !self.writable()
            || self.cfg != self.saved
            || !matches!(
                self.cfg.meta.profile.trim().to_ascii_lowercase().as_str(),
                "" | "auto" | "default"
            )
            || self.settings.get("meta", "launcher_preset").is_some()
            || self.preset_stamp != preset_library::PresetStamp::Missing
            || !self.cfg.overrides.is_empty()
            || self.settings.section("raw_block").next().is_some()
            || preset_library::settings_fingerprint(&self.settings)
                != preset_library::settings_fingerprint(&LmbConfig::default().document())
        {
            return Ok(());
        }
        let preset = &BUILTIN_PRESETS[self.recommended()];
        let mut prior = self.cfg.clone();
        let note = format!(
            "Applied recommended preset: {}",
            preset_library::display_name(&preset.name)
        );
        if let Err(e) = self.save_now(&note, |cfg| {
            ensure!(*cfg == prior, "Settings changed during setup");
            preset_library::apply(cfg, preset);
            cfg.meta.setup_done = true;
            Ok(())
        }) {
            self.cfg = self.saved.clone();
            self.recheck();
            return Err(e);
        }
        // Undo restores quality choices without reopening first-run setup.
        prior.meta.setup_done = true;
        self.recommendation = Some((Box::new(prior), self.stamp));
        self.toast(note, None);
        Ok(())
    }
    fn apply_template(&mut self, preset: &Preset) -> Result<()> {
        let name = preset_library::display_name(&preset.name);
        self.save_now(&format!("{name} applied"), |cfg| {
            preset_library::apply(cfg, preset);
            Ok(())
        })
    }
    fn preset(&mut self, i: usize) -> Result<()> {
        let preset = self.presets.get(i).context("Preset unavailable")?.clone();
        self.apply_template(&preset)
    }
    fn dropdown(&self, i: usize) -> bool {
        matches!(ROWS[i].key, "fg_backend" | "fg_multiplier" | "latency_mode")
    }
    fn guard_for_row(key: &str) -> &[&str] {
        match key {
            "fg_backend" => &["fg"],
            "latency_mode" => &["latency_mode", "frame_warp"],
            "movies" => &["movies.off"],
            "shader_replace" => &["shader_replace.missing"],
            "tree_tessellation" => &["graphics.tree_tessellation"],
            "rt_gi_ultra" => &["rt_gi_ultra"],
            "upscaler" => &["upscaler"],
            "ray_reconstruction" => &["ray_reconstruction"],
            "mfg_unlocker" => &["mfg_unlocker"],
            "sm86_fg" => &["sm86_fg"],
            "dlss_nr" => &["dlss_nr"],
            "hdr" => &["hdr"],
            _ => &[],
        }
    }
    fn visible(&self, i: usize) -> bool {
        (self.show_advanced || ROWS[i].common())
            && (self.raw_tweaks || ROWS[i].section != Section::Raw)
    }
    fn overridden(&self, i: usize) -> bool {
        match ROWS[i].source {
            SearchHit::Setting(def) => frontier::override_for(def, &self.cfg.overrides).is_some(),
            SearchHit::RawBlock(_) => false,
        }
    }
    fn enabled(&self, i: usize) -> bool {
        self.writable() && !self.overridden(i)
    }
    fn row_badge(&self, i: usize) -> Option<&'static str> {
        match (
            self.overridden(i),
            !ROWS[i].common() && !self.settings_search.trim().is_empty(),
        ) {
            (true, true) => Some("Advanced · Overridden by [overrides]"),
            (true, false) => Some("Overridden by [overrides]"),
            (false, true) => Some("Advanced"),
            _ => None,
        }
    }
    fn pagefile_done(&mut self, outcome: Result<pagefile::FixOutcome, String>) -> Result<()> {
        match outcome.map_err(|reason| anyhow::anyhow!(reason))? {
            pagefile::FixOutcome::Applied(done) => {
                if let (Some(report), Some(commit_mib)) = (&mut self.health, self.hw.pagefile_mib) {
                    let pending =
                        preflight::pagefile_check(commit_mib, self.hw.ram_mib, Some(done));
                    for check in &mut report.checks {
                        if check.id == pending.id {
                            *check = pending.clone();
                        }
                    }
                }
                self.toast(done.summary(), None);
                self.start_health();
            }
            pagefile::FixOutcome::LowDisk(low_disk) => bail!("{}", low_disk.summary()),
            pagefile::FixOutcome::Canceled => {
                self.toast("Canceled. No system changes made.".into(), None)
            }
        }
        Ok(())
    }
    pub(crate) fn items(&self) -> Vec<Item> {
        if self.page == Page::Shader {
            return SHADER_ROWS.map(|key| Item::Row(rows::index(key))).into();
        }
        let Some(current) = self.page.section() else {
            return vec![];
        };
        let query = self.settings_search.trim();
        let matches = if query.is_empty() {
            Vec::new()
        } else {
            search_settings(query, true, SurfaceFilter::Launcher)
        };
        let mut out = Vec::new();
        for section in Section::ALL {
            if query.is_empty()
                && section != current
                && !(current == Section::Advanced && section == Section::Raw)
            {
                continue;
            }
            let matched = ROWS
                .iter()
                .enumerate()
                .filter(|(i, row)| {
                    if row.section != section {
                        return false;
                    }
                    if query.is_empty() {
                        return self.visible(*i);
                    }
                    matches.iter().any(|hit| match (*hit, row.source) {
                        (SearchHit::Setting(a), SearchHit::Setting(b)) => a.id == b.id,
                        (SearchHit::RawBlock(a), SearchHit::RawBlock(b)) => a.key == b.key,
                        _ => false,
                    })
                })
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            if (!query.is_empty() && !matched.is_empty())
                || (query.is_empty() && self.show_advanced && section == Section::Raw)
            {
                out.push(Item::Head(section));
            }
            for i in matched {
                if self.page == Page::Graphics
                    && ROWS[i].key == "fg_backend"
                    && self.mfg_controls_visible()
                {
                    out.push(Item::MfgUnlocker);
                }
                if self.page == Page::Graphics
                    && ROWS[i].key == "fg_backend"
                    && self.sm86_controls_visible()
                {
                    out.push(Item::Sm86Fg);
                    out.extend(
                        self.guardrails
                            .iter()
                            .position(|guard| guard.id == "sm86_fg")
                            .map(Item::Guard),
                    );
                }
                out.push(Item::Row(i));
                if self.preset_open && matches!(ROWS[i].kind, Kind::Preset) {
                    out.extend((0..self.presets.len()).map(Item::Preset));
                }
                if self.open_choice == Some(i) {
                    out.extend((0..self.choices(i).len()).map(|j| Item::Choice(i, j)));
                }
                out.extend(
                    self.guardrails
                        .iter()
                        .enumerate()
                        .filter(|(_, guard)| {
                            Self::guard_for_row(ROWS[i].key).contains(&guard.id.as_str())
                        })
                        .map(|(index, _)| Item::Guard(index)),
                );
            }
        }
        out
    }
    pub(crate) fn choices(&self, i: usize) -> Vec<(String, String)> {
        if matches!(ROWS[i].kind, Kind::Monitor) {
            return std::iter::once(("primary".into(), "Primary display".into()))
                .chain(
                    self.hw
                        .monitors
                        .iter()
                        .map(|m| (m.index.to_string(), m.display_label())),
                )
                .collect();
        }
        ROWS[i].choices()
    }
    pub(crate) fn value_label(&self, i: usize) -> String {
        let row = ROWS[i];
        if matches!(row.kind, Kind::Preset) {
            return self.preset_label();
        }
        let raw = row.value(&self.settings);
        if matches!(row.kind, Kind::Monitor) {
            return self
                .choices(i)
                .into_iter()
                .find(|(v, _)| v.eq_ignore_ascii_case(&raw))
                .map_or(raw, |(_, label)| label);
        }
        row.label(&raw)
    }
    fn set_row(&mut self, i: usize, v: &str) -> Result<()> {
        let row = ROWS[i];
        ensure!(self.enabled(i) && row.accepts(v), "Setting unavailable");
        let note = format!("{} · {}", row.title, row.label(v));
        self.edit(&note, |cfg| {
            row.set(cfg, v);
            if row.key == "prewarm_tier" {
                cfg.meta.smart_prewarm_offered = true;
            }
        })
    }
    fn row_activate(&mut self, i: usize, dir: i32, fraction: Option<f32>) -> Result<()> {
        ensure!(
            self.items().contains(&Item::Row(i)) && self.enabled(i),
            "Setting unavailable"
        );
        let row = ROWS[i];
        let current = row.value(&self.settings);
        match row.kind {
            Kind::Toggle => self.set_row(i, if current == "on" { "off" } else { "on" }),
            Kind::Slider { min, max, step, .. } => {
                let current = current.parse::<i64>().unwrap_or(min).clamp(min, max);
                let value = match fraction {
                    Some(f) => {
                        min + ((max - min) as f64 * f64::from(f) / step as f64).round() as i64
                            * step
                    }
                    None => current + i64::from(dir) * step,
                }
                .clamp(min, max);
                let value = if row.key == "first_person_fov" && value == min {
                    0
                } else {
                    value
                };
                let next = value.to_string();
                if next == row.value(&self.settings) {
                    return Ok(());
                }
                self.set_row(i, &next)
            }
            Kind::Text => {
                self.typing = Some((i, current));
                self.focus = ROW + i as u32;
                Ok(())
            }
            Kind::Preset => {
                self.preset_open = !self.preset_open;
                if self.preset_open {
                    self.presets = preset_library::discover(&self.root);
                }
                Ok(())
            }
            _ if self.dropdown(i) => {
                self.open_choice = (self.open_choice != Some(i)).then_some(i);
                Ok(())
            }
            _ => {
                let choices = self.choices(i);
                ensure!(!choices.is_empty(), "Setting unavailable");
                let count = choices.len() as i32;
                let next = match choices
                    .iter()
                    .position(|(v, _)| v.eq_ignore_ascii_case(&current))
                {
                    Some(at) => (at as i32 + dir).rem_euclid(count),
                    None if dir > 0 => 0,
                    None => count - 1,
                } as usize;
                self.set_row(i, &choices[next].0)
            }
        }
    }
    fn commit_edits(&mut self, strict: bool) -> Result<()> {
        let Some((i, typed)) = self.typing.take() else {
            return Ok(());
        };
        if !ROWS[i].accepts(&typed) {
            if strict {
                self.typing = Some((i, typed));
                bail!("Enter a valid value for {}", ROWS[i].title);
            }
            return Ok(());
        }
        if typed != ROWS[i].value(&self.settings) {
            self.set_row(i, &typed)?;
        }
        Ok(())
    }
    fn reset_focus(&mut self) {
        for i in 920..924 {
            self.springs.remove(&i);
        }
    }
    fn highlighted(&self, id: u32) -> bool {
        id != 0
            && if self.mode == InputMode::Pointer {
                self.hover == Some(id) && self.available(id)
            } else {
                self.focus == id
            }
    }
    /// Whether activating `id` can do its job now. Unavailable controls look disabled but still
    /// answer a click with the reason.
    fn available(&self, id: u32) -> bool {
        let idle = self.task.is_none();
        match id {
            0 => false,
            ROW..TITLE => {
                let row = (id - ROW) as usize;
                row < ROWS.len() && self.enabled(row)
            }
            PLAY => {
                !self.game_running
                    && (!self.native_install()
                        || (self.native_setup.ready_to_play && !self.native_setup.scanning))
            }
            NEXT => self.page != Page::Setup(1) || self.game.is_some(),
            UPDATE_CHECK => self.update_job.is_none(),
            STEAM if self.page == Page::Setup(3) => true,
            STEAM => self.writable() && idle && !self.steam.is_empty(),
            HOME_MODS_PILL => {
                self.writable()
                    || !(self.cfg.mods.clean_launch || self.mod_inv.mods_active(false))
            }
            MFG_INSTALL | MFG_DOWNLOAD | MFG_REMOVE | SM86_DOWNLOAD | SM86_INSTALL | SM86_REMOVE => {
                self.writable() && !self.busy()
            }
            SM86_TOGGLE => self.enabled(rows::index("sm86_fg")) && !self.busy(),
            SM86_ENGINE => self.enabled(rows::index("sm86_fg_engine")) && !self.busy(),
            SM86_HUD => self.enabled(rows::index("sm86_fg_hud")) && !self.busy(),
            REPORT | PAGEFILE | LARGE_PAGES | NATIVE_SETUP_MOVE_INSTALL => idle,
            HEAP | CACHE_CLEAR | OLD_CACHE | SAVE_BACKUP | SAVE_PICK | ACH_IMPORT
            | MOD_VISE_INSTALL | MOD_VISE_ROLLBACK => self.writable() && idle,
            SAVE_SOURCE..900 => self.writable() && idle,
            DESKTOP | UNDO | PRESET_IMPORT | CACHE_PICK | CACHE_PORTABLE | CACHE_RESET
            | MOD_VISE_MASTER | MOD_VISE_MENU | MOD_VISE_ZIP | MOD_ADD | MOD_CLEAN_LAUNCH
            | ACH_RESET => self.writable(),
            ACH_SET_ENABLED..=ACH_SET_PROGRESS_TOASTS => self.writable(),
            PRESET..=14 | RESTORE..CRASH | CHOICE..NATIVE_SETUP_BROWSE_SOURCE => self.writable(),
            MOD_CONFLICT_FIX..MOD_CONFLICT_END => self.writable(),
            MOD_ITEM_BASE..MOD_ITEM_END => {
                self.writable() || !matches!((id - MOD_ITEM_BASE) % 4, 1 | 3)
            }
            _ => true,
        }
    }
    pub fn pointer_inside(&self) -> bool {
        self.pointer.is_some()
    }
    pub fn cursor(&self) -> Cursor {
        if self.slider_drag.is_some() {
            return Cursor::Hand;
        }
        let hit = self
            .pointer
            .and_then(|(x, y)| self.hits.test(x, y, self.displayed, self.mask));
        match hit {
            Some(h) if h.part == Part::Label || !self.available(h.node) => Cursor::Arrow,
            Some(h) if h.part == Part::Value && self.is_text_field(h.node) => Cursor::Text,
            Some(_) => Cursor::Hand,
            None => Cursor::Arrow,
        }
    }
    fn is_text_field(&self, id: u32) -> bool {
        id == SETTINGS_SEARCH
            || (ROW..TITLE).contains(&id)
                && ROWS
                    .get((id - ROW) as usize)
                    .is_some_and(|row| matches!(row.kind, Kind::Text))
    }
    fn first_row(&self) -> u32 {
        self.items()
            .iter()
            .find_map(|item| match item {
                Item::Row(i) => Some(ROW + *i as u32),
                _ => None,
            })
            .unwrap_or(ADVANCED_TOGGLE)
    }
    fn goto(&mut self, page: Page) {
        if let Err(e) = self.commit_edits(false) {
            self.log(&format!("Could not keep typed value: {e:#}"));
        }
        self.reset_focus();
        self.confirm = None;
        self.banner_page = 0;
        self.page = page;
        self.smart_offer = false;
        self.typing = None;
        self.settings_search.clear();
        self.preset_open = false;
        self.open_choice = None;
        self.search_focused = false;
        self.close_steam = false;
        self.hover = None;
        self.offset = 0;
        self.scroll = 0.;
        self.springs.remove(&902);
        self.down = None;
        self.slider_drag = None;
        self.mask = 0;
        self.focus = match page {
            Page::Home | Page::Setup(3) => PLAY,
            Page::Setup(1) => NEXT,
            Page::NativeSetup => self.native_setup_initial_focus(),
            Page::Setup(_) => {
                PRESET
                    + self
                        .selected()
                        .filter(|&i| i < BUILTIN_PRESETS.len())
                        .unwrap_or_else(|| self.recommended()) as u32
            }
            Page::Graphics
            | Page::Display
            | Page::Controls
            | Page::Overlay
            | Page::Experimental
            | Page::PreLaunch => self.first_row(),
            Page::Mods => {
                self.refresh_mods();
                MOD_VISE_INSTALL
            }
            Page::Tools => {
                self.refresh_cache_size();
                SHADERS
            }
            Page::Achievements => {
                self.refresh_mods();
                self.refresh_achievements();
                ACH_FILTER_BASE
            }
            Page::Shader => {
                self.refresh_cache_size();
                CACHE_PICK
            }
            Page::Saves => SAVE_BACKUP,
            Page::Launching => CANCEL,
            Page::Crash => CRASH,
            Page::Snapshots => BACK,
        };
        self.springs.remove(&900);
        self.until = 0.;
    }
    fn now(&self) -> f64 {
        self.clock.elapsed().as_secs_f64()
    }
    pub fn toast(&mut self, m: String, id: Option<String>) {
        self.message = m;
        self.undo = id;
        self.until = self.now() + 5.;
        self.springs.remove(&901);
    }
    pub fn tick(&self) -> bool {
        self.animate || self.polling() || self.until > 0. || !self.resampled
    }
    fn start(
        &mut self,
        label: &'static str,
        work: impl FnOnce(Arc<AtomicUsize>) -> Result<Job> + Send + 'static,
    ) -> Result<()> {
        ensure!(self.task.is_none(), "Wait for the current operation");
        let progress = Arc::new(AtomicUsize::new(0));
        let p = progress.clone();
        self.task = Some(Task {
            label,
            progress,
            update_progress: None,
            cancel: None,
            worker: std::thread::Builder::new().spawn(move || work(p))?,
        });
        Ok(())
    }
    fn start_update(
        &mut self,
        label: &'static str,
        cancel: Option<updater::CancelToken>,
        work: impl FnOnce(Arc<std::sync::Mutex<updater::UpdateProgress>>) -> Result<Job>
        + Send
        + 'static,
    ) -> Result<()> {
        ensure!(self.task.is_none(), "Wait for the current operation");
        let progress = Arc::new(AtomicUsize::new(0));
        let upd_prog = Arc::new(std::sync::Mutex::new(updater::UpdateProgress {
            stage: updater::UpdateStage::Checking,
            bytes_done: 0,
            bytes_total: None,
            detail: "Preparing update…".into(),
        }));
        let p = upd_prog.clone();
        self.task = Some(Task {
            label,
            progress,
            update_progress: Some(upd_prog),
            cancel,
            worker: std::thread::Builder::new().spawn(move || work(p))?,
        });
        Ok(())
    }
    fn background_jobs(&mut self) {
        if self.probe.as_ref().is_some_and(|p| p.is_finished()) {
            match self
                .probe
                .take()
                .unwrap()
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("NVIDIA profile check stopped")))
                .and_then(HeapReading::record)
            {
                Ok(r) => self.heap = Some(r),
                Err(e) => {
                    self.log(&format!("NVIDIA profile check failed: {e:#}"));
                    self.heap_status = format!("Profile check failed · {e:#}")
                }
            }
            self.start_health();
        }
        self.poll_catalog_carry();
        if self.health_job.as_ref().is_some_and(|j| j.is_finished()) {
            match self.health_job.take().unwrap().join() {
                Ok(Ok(report)) => self.health = Some(report),
                Ok(Err(e)) => self.log(&format!("Health checks failed: {e:#}")),
                Err(_) => self.log("Health checks stopped"),
            }
        }
        if self.update_job.as_ref().is_some_and(|j| j.is_finished()) {
            let manual = std::mem::take(&mut self.update_check_manual);
            match self.update_job.take().unwrap().join() {
                Ok(Ok(updater::UpdateStatus::UpdateAvailable(info))) => {
                    let tag = info.tag.clone();
                    self.update = Some(info);
                    self.update_dismissed = false;
                    self.update_check_state = UpdateCheckState::Available(tag.clone());
                    if manual {
                        self.toast(format!("Update available: {tag}"), None);
                    }
                }
                Ok(Ok(updater::UpdateStatus::UpToDate(ver))) => {
                    self.update = None;
                    self.discard_partial_update();
                    let disp = updater::format_display_version(&ver);
                    self.update_check_state = UpdateCheckState::UpToDate(disp.clone());
                    if manual {
                        self.toast(format!("Up to date ({disp})"), None);
                    }
                }
                Ok(Ok(updater::UpdateStatus::Skipped(msg))) => {
                    self.update = None;
                    self.update_check_state = UpdateCheckState::Skipped(msg.clone());
                    if manual {
                        self.toast(msg, None);
                    }
                }
                Ok(Err(e)) => {
                    let err_text = format!("{e:#}");
                    self.log(&format!("Update check failed: {err_text}"));
                    self.update_check_state = UpdateCheckState::Failed(err_text.clone());
                    if manual {
                        self.toast(format!("Update check failed · {err_text}"), None);
                    }
                }
                Err(_) => {
                    self.log("Update check stopped");
                    self.update_check_state = UpdateCheckState::Failed("Check stopped".into());
                    if manual {
                        self.toast("Update check stopped".into(), None);
                    }
                }
            }
        }
    }
    pub fn poll(&mut self) -> Result<Action> {
        self.check_game_owner();
        self.cleanup.poll();
        self.expire_confirm();
        self.background_jobs();
        if self.poll_native_setup() {
            return self.request_play();
        }
        if !self.saves_paused() && self.pending.is_some_and(|due| Instant::now() >= due) {
            self.flush()?;
        }
        if let Some(action) = self.poll_launch()? {
            return Ok(action);
        }
        if self.task.as_ref().is_none_or(|t| !t.worker.is_finished()) {
            return Ok(Action::None);
        }
        let task = self.task.take().unwrap();
        let canceled = task.canceling();
        let after = self.after.take();
        let job = task
            .worker
            .join()
            .map_err(|_| anyhow::anyhow!("Tool stopped"))
            .and_then(|r| r);
        let job = match job {
            Err(e) if after.is_some() => {
                self.optional_failed(e);
                return Ok(Action::None);
            }
            Err(_) if canceled => {
                self.toast(
                    "Update canceled · the next try picks up where it stopped".into(),
                    None,
                );
                return Ok(Action::None);
            }
            other => other?,
        };
        match job {
            Job::Cleaned(bytes) => self.toast(
                format!(
                    "Freed {} from old v0.5 shader cache",
                    legacy_cache::readable(bytes)
                ),
                None,
            ),
            Job::InstallMoved(exe) => return Ok(Action::Restart(exe)),
            Job::Steam => {
                self.check_steam();
                self.first_steam = false;
                self.toast("Added to Steam · Start Steam again".into(), None)
            }
            Job::Report(p) => {
                self.toast(format!("Report saved · {}", p.display()), None);
                self.last_report = Some(p.clone());
                return Ok(Action::Reveal(p));
            }
            Job::Heap(r, err) => {
                let msg = match r.state {
                    nv_heap::State::Verified | nv_heap::State::Adequate => format!(
                        "NVIDIA shader heap set to {} MB",
                        r.last_read.unwrap_or(r.target)
                    ),
                    state => format!("NVIDIA shader heap · {state:?}"),
                };
                self.heap = Some(r);
                if let Some(reason) = err {
                    if after.is_some() {
                        self.optional_failed(anyhow::anyhow!(reason));
                        return Ok(Action::None);
                    }
                    return Err(anyhow::anyhow!(reason));
                }
                self.toast(msg, None);
                self.start_health();
            }
            Job::LargePages(outcome) => match outcome {
                Ok(large_pages::EnableOutcome::AlreadyAvailable) => {
                    self.large_pages = large_pages::LargePageStatus::Available;
                    self.large_pages_note = None;
                    self.toast("2 MB Large Pages: Active".into(), None);
                }
                Ok(large_pages::EnableOutcome::EnabledNeedsSignOut) => {
                    self.large_pages_note = Some(LargePageNotice::EnabledNeedsSignOut);
                    self.toast(
                        "Enabled. Sign out or reboot Windows once to activate.".into(),
                        None,
                    );
                }
                Ok(large_pages::EnableOutcome::GrantedRebootAndRunAsAdmin) => {
                    self.large_pages_note = Some(LargePageNotice::GrantedRebootAndRunAsAdmin);
                    self.toast(
                        "Granted. Reboot once, then launch as Administrator (or use a standard user account)."
                            .into(),
                        None,
                    );
                }
                Ok(large_pages::EnableOutcome::Canceled) => {
                    self.large_pages_note = Some(LargePageNotice::Canceled);
                    self.toast("Canceled. No system changes made.".into(), None);
                }
                Err(reason) => {
                    self.large_pages_note = Some(LargePageNotice::Error(reason.clone()));
                    return Err(anyhow::anyhow!(reason));
                }
            },
            Job::Pagefile(outcome) => self.pagefile_done(outcome)?,
            Job::Updated(r) => {
                self.update = None;
                self.update_dismissed = false;
                self.rollback = updater::available_rollback(&self.root);
                self.version = updater::installed_version(&self.root);
                self.update_check_state =
                    UpdateCheckState::UpToDate(updater::format_display_version(&self.version));
                if r.rolled_back {
                    self.reload_cfg();
                }
                if let Some(exe) = r.relaunch_exe {
                    return Ok(Action::Restart(exe));
                }
                if r.awaiting_exit {
                    return Ok(Action::Quit);
                }
                if discover::launch_target(&self.root) == discover::LaunchTarget::NativeDirect {
                    self.native_backend.get_or_insert_with(Default::default);
                    if !r.plan.post_update_actions.is_empty() {
                        self.goto(Page::NativeSetup);
                    }
                    self.native_setup.ready_to_play = false;
                    self.start_native_scan()?;
                } else {
                    if discover::has_native_setup_payload(&self.root) {
                        self.native_backend.get_or_insert_with(Default::default);
                    } else {
                        self.native_backend = None;
                        if self.page == Page::NativeSetup {
                            self.goto(Page::Home);
                        }
                    }
                    if let discover::Inventory::Verified(rel) = discover::discover(&self.root) {
                        self.release = Some(*rel);
                    }
                }
                if r.rolled_back {
                    self.toast(
                        format!(
                            "Rolled back {} files · previous version & lmb.toml restored",
                            r.files_updated
                        ),
                        None,
                    );
                } else {
                    self.toast(
                        format!(
                            "Updated {} files · saves and lmb.toml kept · Restart the launcher",
                            r.files_updated
                        ),
                        None,
                    );
                }
            }
            Job::Cache(bytes) => {
                if self.old_cache().is_none() && !self.cfg.meta.old_cache_dir.is_empty() {
                    let _ = self.save_now("Shader cache cleared", |c| {
                        c.meta.old_cache_dir.clear();
                        Ok(())
                    });
                }
                self.refresh_cache_size();
                self.toast(
                    format!("Shader cache cleared · {}", legacy_cache::readable(bytes)),
                    None,
                );
            }
            Job::CacheMoved { dst, bytes } => {
                let note = format!("Moved shader cache · {}", legacy_cache::readable(bytes));
                self.save_cache_dir(&dst, &note)?;
            }
            Job::OldCache(bytes) => {
                self.cfg.meta.old_cache_dir.clear();
                self.save_quietly("Old shader cache deleted");
                self.toast(
                    format!(
                        "Old shader cache deleted · {}",
                        legacy_cache::readable(bytes)
                    ),
                    None,
                )
            }
            Job::Imported(r) => {
                self.refresh_saves();
                self.toast(
                    format!(
                        "Copied {} save files · {} kept",
                        r.copied_files, r.skipped_existing
                    ),
                    None,
                )
            }
            Job::SavesRestored(r) => {
                self.refresh_saves();
                let safety = match &r.backup_dir {
                    Some(dir) => format!(" · previous saves in {}", dir.display()),
                    None => String::new(),
                };
                self.toast(
                    format!("Restored {} save files{safety}", r.copied_files),
                    None,
                )
            }
            Job::Backup(dir) => {
                self.refresh_saves();
                self.toast(
                    match dir {
                        Some(d) => format!("Saves backed up · {}", d.display()),
                        None => "No saves to back up yet".into(),
                    },
                    None,
                )
            }
            Job::ViseInstalled(res) => {
                self.refresh_mods();
                self.recheck();
                let mut msg = format!(
                    "VISE v{} installed ({} files)",
                    res.version, res.files_installed
                );
                if res.disabled_mnk {
                    msg.push_str(" · vise-mnk.asi paused for LMB KB&M");
                }
                if res.backed_up_foreign_xinput.is_some() {
                    msg.push_str(" · old xinput backed up");
                }
                self.toast(msg, None);
            }
            Job::ViseChecked(info) => {
                let current = self.mod_inv.vise.version().map(str::to_owned);
                let newer = current.as_deref() != Some(info.version.as_str());
                self.cfg.mods.last_vise_check_epoch = unix_now().max(0) as u64;
                self.save_quietly("Checked VISE release");
                let msg = if newer {
                    format!("VISE v{} available · Select Update to install", info.version)
                } else {
                    format!("VISE is up to date (v{})", info.version)
                };
                self.vise_latest = Some(info);
                self.toast(msg, None);
            }
            Job::ViseRolledBack(ver) => {
                self.refresh_mods();
                self.recheck();
                self.toast(format!("Rolled back VISE to v{ver}"), None);
            }
            Job::MfgDownloaded(dll) => self.finish_mfg_install(|root| dll.install(root))?,
            Job::Sm86Staged(staged) => self.finish_sm86_install(staged)?,
            Job::ModsImported(sum) => {
                self.refresh_mods();
                self.recheck();
                let msg = if let Some(ver) = &sum.vise_installed_version {
                    format!("Installed VISE v{ver} from archive")
                } else if sum.installed.len() == 1 {
                    let item = &sum.installed[0];
                    if sum.needs_vise_hint {
                        format!(
                            "Installed {} -> {} · Click Install VISE above",
                            item.name, item.dest_rel
                        )
                    } else {
                        format!("Installed {} -> {}", item.name, item.dest_rel)
                    }
                } else if !sum.installed.is_empty() {
                    format!("Installed {} mod items", sum.installed.len())
                } else if let Some(w) = sum.warnings.first() {
                    w.clone()
                } else {
                    "Import finished".into()
                };
                self.toast(msg, None);
            }
            Job::AchievementsImported(res) => {
                self.refresh_achievements();
                self.toast(res.summary_line(), None);
            }
        }
        if let Some(id) = after {
            return self.activate(id, 1, None);
        }
        Ok(Action::None)
    }
    fn poll_launch(&mut self) -> Result<Option<Action>> {
        let root = self.root.clone();
        let Some(l) = &mut self.launch else {
            return Ok(None);
        };
        let now = Instant::now();
        if now >= l.next_read {
            l.next_read = now + Duration::from_millis(125);
            if let Some(p) = launch::read_prewarm_progress(&root) {
                let ready = p.phase == "window_ready";
                l.progress = Some(p);
                if ready && !l.hidden {
                    l.hidden = true;
                    return Ok(Some(Action::Hide));
                }
            }
        }
        let Some(code) = l.process.try_wait()? else {
            return Ok(None);
        };
        let l = self.launch.take().unwrap();
        self.finish_launch(code, l.started, l.canceled);
        Ok(Some(Action::Restore))
    }
    pub(crate) fn begin_launch(&mut self, process: Box<dyn GameProcess>) {
        self.launch_error = None;
        self.crash = None;
        self.goto(Page::Launching);
        self.game_probe = None;
        self.process_running = true;
        self.launch = Some(Launch::new(process, unix_now()));
    }
    fn finish_launch(&mut self, code: i32, started: i64, canceled: bool) {
        self.game_running = false;
        self.process_running = false;
        self.next_game_probe = Instant::now();
        let reloaded = self.reload_after_game();
        self.refresh_achievements();
        let vendor = self.hw.vendor_name();
        match launching::outcome(&self.root, code, started, canceled, vendor) {
            Outcome::Success => {
                self.goto(Page::Home);
                self.toast(Self::game_closed_message(reloaded), None);
            }
            Outcome::Canceled => {
                self.goto(Page::Home);
                self.toast("Launch canceled".into(), None);
            }
            Outcome::Failed(reason) => {
                self.goto(Page::Home);
                self.launch_error = Some(reason);
            }
            Outcome::Crash(diag) => {
                self.crash = Some(diag);
                self.goto(Page::Crash);
            }
        }
    }
    fn optional_failed(&mut self, e: anyhow::Error) {
        self.first_steam = false;
        self.close_steam = false;
        self.toast(format!("Play now · Retry in Tools · {e:#}"), None);
    }
    pub fn closing(&mut self) {
        self.confirm = None;
        self.cancel_update();
        self.cancel_native_worker();
        self.stop_catalog_carry();
        self.cleanup.cancel();
        self.after = None;
    }
    fn game_hint(exe: &Path) -> &Path {
        exe.parent()
            .filter(|dir| discover::resolve_executable(dir).as_deref() == Some(exe))
            .unwrap_or(exe)
    }
    pub fn choose(&mut self, target: PathBuf) -> Result<()> {
        let resolved = if target.is_file() {
            let parent = core::resolved_root(target.parent().context("Select the game folder")?)?;
            let name = target.file_name().context("Select the game folder")?;
            core::inside(&parent, Path::new(name))?
        } else {
            core::resolved_root(&target)?
        };
        let exe = discover::resolve_executable(&resolved)
            .context("No game found in that folder. Select the folder that holds the game.")?;
        let hint = Self::game_hint(&exe)
            .to_str()
            .context("Path encoding")?
            .to_owned();
        self.save_now("Game folder saved", |c| {
            c.meta.game_dir = hint;
            Ok(())
        })?;
        self.game = Some(exe);
        self.refresh_achievements();
        Ok(())
    }
    pub fn choose_cache_dir(&mut self, dir: PathBuf) -> Result<()> {
        let raw = dir.to_str().context("Path encoding")?.trim();
        ensure!(
            !raw.contains(['"', '\'', '\r', '\n', '\0']),
            "Select a folder without quotes"
        );
        let path = Path::new(raw);
        ensure!(
            path.is_absolute() && path.is_dir(),
            "Select an existing folder"
        );
        self.switch_cache_dir(path.to_owned())
    }
    pub(crate) fn refresh_cache_size(&mut self) {
        self.cache_bytes = frontier::cache_size_bytes(&self.cache_dir());
    }
    pub(crate) fn is_portable_cache(&self) -> bool {
        let port = frontier::portable_cache_dir(&self.root, &self.cfg);
        !self.cfg.meta.cache_dir.trim().is_empty() && self.cache_dir() == port
    }
    pub fn use_portable_cache(&mut self) -> Result<()> {
        self.switch_cache_dir(frontier::portable_cache_dir(&self.root, &self.cfg))
    }
    fn switch_cache_dir(&mut self, dst: PathBuf) -> Result<()> {
        self.require_settings_writer()?;
        self.sync_external_if_clean()?;
        self.carry_settled()?;
        let src = self.cache_dir();
        fs::create_dir_all(&dst)?;
        let saved = "Shader cache folder saved";
        if src == dst || !src.exists() {
            return self.save_cache_dir(&dst, saved);
        }
        match frontier::CacheMove::plan(&self.root, self.local_app_data.as_deref(), &src, &dst) {
            Ok(plan) if plan.has_data() => {
                let root = self.root.clone();
                self.start("Moving shader cache", move |_| {
                    launch::ensure_idle(&root)?;
                    let bytes = plan.run()?;
                    Ok(Job::CacheMoved { dst, bytes })
                })
            }
            Ok(_) => self.save_cache_dir(&dst, saved),
            Err(_) => self.save_cache_dir(&dst, "Folder saved · old cache left in place"),
        }
    }
    fn save_cache_dir(&mut self, dst: &Path, note: &str) -> Result<()> {
        let raw = dst.to_str().context("Path encoding")?.to_owned();
        self.save_now(note, |c| {
            clear_cache_dir_override(c);
            c.meta.cache_dir = raw;
            Ok(())
        })?;
        self.refresh_cache_size();
        Ok(())
    }
    fn mfg_controls_visible(&self) -> bool {
        self.live()
            && self.hw.vendor == Some(0x10de)
            && match self.hw.arch_name() {
                "turing" | "ampere" => true,
                "ada" => {
                    self.page == Page::Tools
                        || mfg_unlocker::installed_mfg_unlockers(&self.root)
                            .next()
                            .is_some()
                }
                _ => false,
            }
    }

    fn sm86_controls_visible(&self) -> bool {
        self.live()
            && self.hw.vendor == Some(0x10de)
            && matches!(self.hw.arch_name(), "turing" | "ampere" | "ada" | "blackwell")
    }

    fn ensure_sm86_allowed(&self) -> Result<()> {
        ensure!(!self.busy(), "Wait for the current operation");
        ensure!(
            self.sm86_controls_visible(),
            "SM86 frame generation requires an NVIDIA RTX GPU"
        );
        self.require_settings_writer()
    }

    fn stage_sm86(
        &mut self,
        stage: impl FnOnce(
            &Path,
            &updater::CancelToken,
            &mut dyn FnMut(updater::UpdateProgress),
        ) -> Result<sm86_fg::StagedSm86>
        + Send
        + 'static,
    ) -> Result<()> {
        self.ensure_sm86_allowed()?;
        let root = self.root.clone();
        let cancel = updater::CancelToken::default();
        self.start_update("Installing SM86 frame generation", Some(cancel.clone()), move |progress| {
            let staged = stage(&root, &cancel, &mut |update| {
                if let Ok(mut current) = progress.lock() {
                    *current = update;
                }
            })?;
            cancel.commit()?;
            Ok(Job::Sm86Staged(staged))
        })
    }

    pub fn install_sm86_file(&mut self, path: PathBuf) -> Result<()> {
        self.stage_sm86(move |root, cancel, progress| {
            sm86_fg::RELEASE.stage_zip(root, &path, cancel, progress)
        })
    }

    fn finish_sm86_install(&mut self, staged: sm86_fg::StagedSm86) -> Result<()> {
        self.update_installed(
            "Configured SM86 frame generation",
            "Could not install SM86 frame generation",
            enable_sm86,
            |root| staged.install(root),
        )?;
        self.toast("Installed SM86 frame generation · bin\\sm86".into(), None);
        Ok(())
    }

    fn remove_sm86(&mut self) -> Result<()> {
        self.ensure_sm86_allowed()?;
        let removed = self.update_installed(
            "Turned off SM86 frame generation",
            "Could not remove SM86 frame generation",
            |doc| doc.set("graphics", "sm86_fg", "off"),
            sm86_fg::remove,
        )?;
        self.toast(
            if removed { "Removed bin\\sm86" } else { "SM86 frame generation is not installed" }.into(),
            None,
        );
        Ok(())
    }

    fn change_sm86(&mut self, id: u32) -> Result<()> {
        self.ensure_sm86_allowed()?;
        let (key, choices) = match id {
            SM86_ENGINE => ("sm86_fg_engine", ["xess", "dlss"]),
            SM86_HUD => ("sm86_fg_hud", ["off", "on"]),
            _ => ("sm86_fg", ["off", "on"]),
        };
        let row = rows::index(key);
        ensure!(self.enabled(row), "Setting unavailable");
        let next = choices[usize::from(ROWS[row].value(&self.settings) == choices[0])];
        if id == SM86_TOGGLE && next == "on" {
            return self.save_now("SM86 frame generation · On", |cfg| {
                cfg.edit_document(enable_sm86);
                Ok(())
            });
        }
        self.set_row(row, next)
    }

    fn update_installed<T>(
        &mut self,
        note: &str,
        failure: &'static str,
        configure: impl FnOnce(&mut LmbDoc),
        update: impl FnOnce(&Path) -> Result<T>,
    ) -> Result<T> {
        self.require_settings_writer()?;
        self.sync_external_if_clean()?;
        let prior_cfg = self.cfg.clone();
        let prior_note = std::mem::replace(&mut self.note, note.into());
        let prior_pending = self.pending.take();
        self.cfg.edit_document(configure);
        let root = self.root.clone();
        let mut updated = None;
        let previous_error = self.save_error.clone();
        let mut update_error = None;
        let saved = self.commit_with(|| match update(&root) {
            Ok(result) => {
                updated = Some(result);
                Ok(())
            }
            Err(e) => {
                update_error = Some(e);
                bail!(failure)
            }
        });
        if updated.is_none() {
            self.cfg = prior_cfg;
            self.note = prior_note;
            self.pending = prior_pending;
        }
        self.recheck();
        if let Some(e) = update_error {
            self.save_error = previous_error;
            return Err(e);
        }
        saved?;
        updated.context(failure)
    }

    pub fn install_mfg_unlocker_file(&mut self, path: PathBuf) -> Result<()> {
        ensure!(
            self.mfg_controls_visible(),
            "MFG Unlocker setup is unavailable"
        );
        ensure!(!self.busy(), "Wait for the current operation");
        self.finish_mfg_install(|root| mfg_unlocker::install_mfg_unlocker(root, &path))
    }

    fn download_mfg_unlocker(
        &mut self,
        download: impl FnOnce() -> Result<mfg_unlocker::DownloadedUnlocker> + Send + 'static,
    ) -> Result<()> {
        ensure!(
            self.mfg_controls_visible(),
            "MFG Unlocker setup is unavailable"
        );
        self.require_settings_writer()?;
        self.start("Downloading MFG-Unlocker 1.7.3", move |_| {
            Ok(Job::MfgDownloaded(download()?))
        })
    }

    fn finish_mfg_install(
        &mut self,
        install: impl FnOnce(&Path) -> Result<&'static str>,
    ) -> Result<()> {
        let replaces_sm86 = self.settings.get("graphics", "sm86_fg").and_then(LmbValue::as_str) == Some("on");
        let name = self.update_installed(
            "Configured Streamline frame generation",
            "Could not update the MFG Unlocker",
            |doc| {
                select_streamline(doc);
                if doc
                    .get("graphics", "mfg_unlocker")
                    .and_then(LmbValue::as_str)
                    == Some("off")
                {
                    doc.set("graphics", "mfg_unlocker", "auto");
                }
                if replaces_sm86 {
                    doc.set("graphics", "sm86_fg", "off");
                }
            },
            install,
        )?;
        let suffix = if replaces_sm86 { " · SM86 frame generation turned off" } else { "" };
        self.toast(format!("Installed MFG Unlocker · bin\\mfg\\{name}{suffix}"), None);
        Ok(())
    }

    fn remove_mfg_unlocker_file(&mut self) -> Result<()> {
        ensure!(
            self.mfg_controls_visible(),
            "MFG Unlocker setup is unavailable"
        );
        let forced = self.cfg.graphics.mfg_unlocker == "on";
        let removed = self.update_installed(
            "Reset MFG Unlocker to Auto",
            "Could not update the MFG Unlocker",
            |doc| {
                if forced {
                    doc.set("graphics", "mfg_unlocker", "auto");
                }
            },
            mfg_unlocker::remove_mfg_unlocker,
        )?;
        let message = if removed.is_empty() {
            "No MFG Unlocker DLL found in bin\\mfg".into()
        } else {
            format!("Removed {}", removed.join(" and "))
        };
        self.toast(message, None);
        Ok(())
    }

    pub fn import_preset_file(&mut self, path: PathBuf) -> Result<()> {
        self.require_settings_writer()?;
        let (imported, target) = preset_library::stage_import(&self.root, &path, &self.presets)?;
        if let Err(err) = self.apply_template(&imported.preset) {
            let _ = fs::remove_file(target);
            self.reload_cfg();
            return Err(err);
        }
        let message = if imported.stripped_keys.is_empty() {
            format!("Imported {}", imported.preset.name)
        } else {
            format!("Removed {} from preset", imported.stripped_keys.join(", "))
        };
        self.preset_notice = (!imported.stripped_keys.is_empty()).then(|| message.clone());
        if self.preset_notice.is_some() {
            self.log(&message);
        }
        self.presets.push(imported.preset);
        self.toast(message, self.undo.clone());
        Ok(())
    }
    pub fn export_preset_file(&mut self, path: PathBuf) -> Result<()> {
        let toml_text = larp_settings::preset_io::export_preset_document(
            &self.settings,
            preset_library::display_name(self.active_preset()),
        );
        core::atomic(&path, toml_text.as_bytes()).context("Cannot write preset file")?;
        self.toast(format!("Preset exported to {}", path.display()), None);
        Ok(())
    }
    pub fn toggle_allow_custom_binary(&mut self) -> Result<()> {
        ensure!(
            !self.native_install(),
            "Custom larp.exe applies only to hosted installs"
        );
        ensure!(self.launch.is_none(), "Close the game first");
        self.ensure_config_readable()?;
        let next = !self.cfg.launcher.allow_custom_binary;
        self.cfg.launcher.allow_custom_binary = next;
        if self.writable() {
            self.save_now(
                if next {
                    "Custom larp.exe hash bypass enabled"
                } else {
                    "Custom larp.exe hash bypass disabled"
                },
                |c| {
                    c.launcher.allow_custom_binary = next;
                    Ok(())
                },
            )?;
        } else {
            let edit = store::preview_lmb(&self.root, &self.cfg)?;
            if let Some(edit) = edit {
                store::save(&self.root, &[edit])?;
            }
            self.saved = self.cfg.clone();
            self.stamp = file_stamp(&self.root);
        }
        match discover::discover(&self.root) {
            discover::Inventory::Verified(rel) => {
                self.version = updater::installed_version(&self.root);
                self.release = Some(*rel);
                self.banner = None;
            }
            discover::Inventory::ReadOnly(reason) => {
                self.release = None;
                self.banner = Some(reason);
            }
        }
        self.recheck();
        self.toast(
            if next {
                "Custom larp.exe bypass ON (SHA-256 verification skipped)"
            } else {
                "Custom larp.exe bypass OFF (strict verification active)"
            }
            .into(),
            None,
        );
        Ok(())
    }
    pub fn import_saves_from(&mut self, dir: PathBuf) -> Result<()> {
        ensure!(self.writable(), "Read only");
        let root = self.root.clone();
        let tid = saves::import_title_id(&self.title_id(), &dir)?;
        self.start("Importing saves", move |_| {
            Ok(Job::Imported(saves::import_saves(
                &root, &tid, &dir, false,
            )?))
        })
    }
    fn refresh_saves(&mut self) {
        let tid = self.title_id();
        self.save_sources = saves::discover_save_sources(&self.root, &tid, &[]).unwrap_or_default();
        self.backups = saves::list_backups(&self.root, &tid).unwrap_or_default();
    }
    pub(crate) fn refresh_mods(&mut self) {
        let inventory =
            mods::inventory::scan(&self.root, &self.cfg, self.local_app_data.as_deref());
        self.replace_mod_inventory(inventory);
    }
    pub(crate) fn refresh_achievements(&mut self) {
        let tid = self.title_id();
        self.achievements = achievements::load_snapshot(&self.root, &tid);
        if self.ach_selected >= self.achievements.items.len() {
            self.ach_selected = self.achievements.items.len().saturating_sub(1);
        }
    }
    pub fn import_mods(&mut self, paths: Vec<PathBuf>) -> Result<()> {
        ensure!(self.writable(), "Read only");
        ensure!(!paths.is_empty(), "No files selected");
        let root = self.root.clone();
        let cfg = self.cfg.clone();
        self.start("Importing mods", move |_| {
            Ok(Job::ModsImported(mods::router::import_paths(
                &root, &paths, &cfg,
            )?))
        })
    }
    pub fn install_vise_zip(&mut self, path: PathBuf) -> Result<()> {
        ensure!(self.writable(), "Read only");
        let root = self.root.clone();
        let cfg = self.cfg.clone();
        self.start("Installing VISE", move |_| {
            Ok(Job::ViseInstalled(mods::vise::install_vise_from_zip(
                &root, &path, &cfg,
            )?))
        })
    }
    pub(crate) fn cache_dir_source(&self) -> frontier::CacheDirSource {
        frontier::resolve_cache_dir(
            &self.root,
            &self.cfg,
            self.local_app_data.as_deref(),
            self.inherited_cache_dir.as_deref(),
        )
    }
    pub(crate) fn cache_dir(&self) -> PathBuf {
        self.cache_dir_source().display_path().to_path_buf()
    }
    fn should_offer_smart(&self) -> bool {
        if self.smoke
            || !self.writable()
            || !self.release.as_ref().is_some_and(|r| r.is_v07)
            || self.external
            || self.cfg != self.saved
            || self.smart_prewarm_answered
            || self.cfg.meta.smart_prewarm_offered
            || self.cfg.graphics.prewarm_tier != "full"
            || self.overridden(rows::index("prewarm_tier"))
            || self.carry_job.is_some()
            || self.cache_bytes != 0
        {
            return false;
        }
        // Home starts with a zero counter even on a warm install. Confirm an
        // empty or missing cache without walking a populated shader tree.
        match fs::read_dir(self.cache_dir()) {
            Ok(mut entries) => entries.next().is_none(),
            Err(e) => e.kind() == std::io::ErrorKind::NotFound,
        }
    }
    fn set_smart_offer(&mut self, open: bool) {
        self.smart_offer = open;
        self.reset_focus();
        self.focus = match self.page {
            _ if open => KEEP_FULL,
            Page::NativeSetup => self.native_setup_initial_focus(),
            _ => PLAY,
        };
        self.hover = None;
        self.down = None;
        self.mask = 0;
        self.until = 0.;
    }
    fn request_play(&mut self) -> Result<Action> {
        if self.native_setup.play_pending || self.launch.is_some() {
            return Ok(Action::None);
        }
        ensure!(self.task.is_none(), "Wait for the current operation");
        if self.native_install() {
            if self.native_setup.scanning || !self.native_setup.ready_to_play {
                self.show_native_setup(false)?;
                return Ok(Action::None);
            }
        } else {
            ensure!(!self.native_busy(), "Wait for the current operation");
            if self.game.is_none() && self.writable() {
                self.goto(Page::Setup(1));
                return Ok(Action::None);
            }
        }
        if let Some(reason) = &self.banner {
            bail!("{reason}");
        }
        self.ensure_config_readable()?;
        self.commit_edits(false)?;
        self.flush()?;
        self.sync_external_if_clean()?;
        if self.should_offer_smart() {
            self.set_smart_offer(true);
            return Ok(Action::None);
        }
        if self.defer_play_for_shader_bake() {
            return Ok(Action::None);
        }
        Ok(Action::Play)
    }
    fn finish_setup(&mut self) -> Result<()> {
        if !self.cfg.meta.setup_done {
            self.save_now("Setup complete", |c| {
                c.meta.setup_done = true;
                Ok(())
            })?;
        }
        if !self.smoke {
            let exes = preflight::runtime_exe_paths(&self.root);
            if let Err(e) = preflight::ensure_gpu_preference(&exes) {
                self.log(&format!("GPU preference: {e:#}"));
            }
            if let Err(e) = preflight::ensure_game_bar_registration(&exes) {
                self.log(&format!("Game Bar registration: {e:#}"));
            }
        }
        Ok(())
    }
    pub(crate) fn bug_reports_dir(&self) -> PathBuf {
        self.root.join("bug-reports")
    }

    pub(crate) fn nv_heap_supported(&self) -> bool {
        self.hw.vendor_name() == "nvidia"
            && !nv_heap::is_running_under_wine()
            && self.release.as_ref().is_some_and(|rel| {
                (rel.legacy
                    || rel.is_v07
                    || rel.launch_target() == discover::LaunchTarget::NativeDirect)
                    && rel
                        .exe
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(nv_heap::is_valid_leaf)
            })
    }

    fn start_report(&mut self, launch_id: Option<String>) -> Result<()> {
        let root = self.root.clone();
        let include_save = std::mem::take(&mut self.include_save);
        let version = self.version.clone();
        let libraries = self.libraries.clone();
        let hw = self.hw.clone();
        self.start("Creating report", move |_| {
            let canaries = report::runtime_canaries(&root, &libraries);
            Ok(Job::Report(report::build_for_launch(
                report::ReportPlan {
                    root: &root,
                    include_save,
                    version: &version,
                    canaries: &canaries.iter().map(String::as_str).collect::<Vec<_>>(),
                    hardware: Some(&hw),
                },
                launch_id.as_deref(),
            )?))
        })
    }

    pub(crate) fn crash_fixes(&self) -> Vec<Fix> {
        self.crash
            .as_ref()
            .map(|d| launching::fixes(d, self.nv_heap_supported()))
            .unwrap_or_default()
    }
    fn clear_shader_cache(&mut self) -> Result<()> {
        let root = self.root.clone();
        let dir = self.cache_dir();
        self.start("Clearing shader cache", move |_| {
            launch::ensure_idle(&root)?;
            Ok(Job::Cache(frontier::clear_cache(&dir)?))
        })
    }
    fn discard_partial_update(&self) {
        if self.task.is_none() {
            updater::discard_partial_downloads(&self.root);
        }
    }
    fn crash_fix(&mut self, fix: Fix) -> Result<Action> {
        let root = self.root.clone();
        match fix {
            Fix::CleanLaunch => {
                self.save_now("Clean Session enabled", |c| {
                    c.mods.clean_launch = true;
                    Ok(())
                })?;
                self.crash = None;
                self.goto(Page::Home);
                return self.request_play();
            }
            Fix::Heap => return self.activate(HEAP, 1, None),
            Fix::Skip(hashes) => {
                let merged = preflight::apply_skip_pipelines(&root, &hashes)?;
                self.reload_cfg();
                self.toast(
                    format!("{} shader pipeline(s) skipped next launch", merged.len()),
                    None,
                );
            }
            Fix::V3 => {
                preflight::apply_force_v3(&root)?;
                self.reload_cfg();
                self.toast("Next launch uses the x86-64-v3 build".into(), None);
            }
            Fix::ClearCache => self.clear_shader_cache()?,
            Fix::Restore => {
                let last = store::list_snapshots(&root)?
                    .into_iter()
                    .next()
                    .context("No saved settings to restore yet")?;
                let id = store::restore(&root, &last.id, false)?;
                self.reload_cfg();
                self.toast(format!("Restored settings from {}", last.display_time), id);
            }
            Fix::Report => {
                let launch_id = self.crash.as_ref().and_then(|d| d.launch_id.clone());
                self.start_report(launch_id)?;
                return Ok(Action::None);
            }
            Fix::Dismiss => {
                self.crash = None;
                self.goto(Page::Home);
            }
        }
        Ok(Action::None)
    }
    pub(crate) fn banners(&self) -> Vec<Banner> {
        use BannerRank::*;
        let mut out = vec![];
        if let Some(reason) = &self.launch_error {
            out.push(Banner::new(
                Blocker,
                format!("Could not start the game · {reason}"),
                &[(LOGS, "Open Logs"), (LAUNCH_DISMISS, "Dismiss")],
            ));
        }
        let critical = self
            .health
            .iter()
            .flat_map(|report| &report.checks)
            .find(|check| check.severity == preflight::HealthSeverity::Critical);
        if let Some(check) = critical {
            out.push(Banner::new(
                Blocker,
                format!("{} · {}", check.title, check.detail),
                &[],
            ));
        }
        if self.native_setup_needs_attention() {
            let reason = self
                .native_setup
                .error_message()
                .map(str::to_owned)
                .or_else(|| self.native_setup.blocked_summary())
                .unwrap_or_else(|| "Finish setup to play".into());
            out.push(Banner::new(
                Blocker,
                format!("Native Setup needs attention · {reason}"),
                &[(OPEN_NATIVE_SETUP, "Open Native Setup")],
            ));
        }
        if let Some(reason) = &self.banner {
            out.push(Banner::new(Blocker, reason, &[]));
        }
        if let Some((_, stamp)) = &self.recommendation
            && *stamp == self.stamp
            && self.cfg == self.saved
            && self.writable()
        {
            out.push(Banner::new(
                Tip,
                format!("Applied recommended preset: {}", self.preset_label()),
                &[(PRESET_UNDO, "Undo"), (PRESET_KEEP, "Keep")],
            ));
        }
        if let Some(u) = &self.update
            && !self.update_dismissed
        {
            let cur = updater::format_display_version(&self.version);
            let preview = u.notes_preview(84);
            let text = if preview.is_empty() {
                format!("{cur} → {} available", u.tag)
            } else {
                format!("{cur} → {} available · {preview}", u.tag)
            };
            let mut buttons = Vec::new();
            if u.has_download() {
                buttons.push((UPDATE_APPLY, "Update & Restart"));
            }
            buttons.push((UPDATE_OPEN, "Release Notes"));
            buttons.push((UPDATE_LATER, "Later"));
            out.push(Banner::new(Update, text, &buttons));
        }
        let bypassed = self.cfg.launcher.allow_custom_binary
            || self
                .release
                .as_ref()
                .is_some_and(|r| r.custom_binary_bypass);
        if bypassed && !self.native_install() {
            out.push(Banner::new(
                Warning,
                "Custom larp.exe bypass active · Binary SHA-256 verification is skipped",
                &[(ALLOW_CUSTOM_EXE, "Disable Bypass")],
            ));
        }
        if let Some(q) = &self.quarantine {
            out.push(Banner::new(
                Warning,
                format!(
                    "{} old shader file(s) moved to {}",
                    q.dxil_count,
                    q.quarantined_to.display()
                ),
                &[(QUAR_RESTORE, "Restore Shaders"), (QUAR_DISMISS, "Dismiss")],
            ));
        }
        let notices = self.migration.as_ref();
        if self.cfg.graphics.tree_tessellation_enabled
            && notices.is_some_and(|m| m.tree_tess_carryover)
        {
            out.push(Banner::new(
                Warning,
                "Tree tessellation is on",
                &[(TREE_FIX, "Turn Off"), (MIG_TREE_DISMISS, "Keep On")],
            ));
        }
        if let Some(text) = &self.update_notice {
            out.push(Banner::new(Tip, text, &[(UPDATE_DISMISS, "Dismiss")]));
        }
        if let Some(text) = self.carry_status() {
            out.push(Banner::new(Tip, text, &[]));
        }
        if let Some(m) = notices {
            if m.shader_replace_normalized {
                out.push(Banner::new(
                    Tip,
                    "Shader Replace switched from On to Auto (bin/shader-replace has no .dxil files)",
                    &[(MIG_SHADER_DISMISS, "Dismiss")],
                ));
            }
            if m.ignored_env_ini {
                out.push(Banner::new(
                    Tip,
                    migrate::IGNORED_ENV_INI_WARNING,
                    &[(MIG_ENV_DISMISS, "Dismiss")],
                ));
            }
            if m.migrated {
                out.push(Banner::new(
                    Tip,
                    format!(
                        "Settings moved to lmb.toml · {} kept",
                        m.migrated_keys.len()
                    ),
                    &[(MIG_DISMISS, "Dismiss")],
                ));
            }
        }
        out.sort_by_key(|banner| banner.rank);
        out
    }
    fn activate(&mut self, id: u32, dir: i32, fraction: Option<f32>) -> Result<Action> {
        use Page::*;
        if id == TOAST {
            self.dismiss_toast();
            return Ok(Action::None);
        }
        if id == UPDATE_CANCEL {
            self.cancel_update();
            return Ok(Action::None);
        }
        let root = self.root.clone();
        let destructive = self.destructive_action(id);
        self.disarm_other(destructive.as_ref());
        if !(ROW..TITLE).contains(&id) && !self.saves_paused() {
            self.flush()?;
        }
        if self.launch.is_some() && id != CANCEL {
            return Ok(Action::None);
        }
        if self.smart_offer {
            let tier = match id {
                USE_SMART => "smart",
                KEEP_FULL => "full",
                _ => return Ok(Action::None),
            };
            self.smart_prewarm_answered = true;
            self.set_smart_offer(false);
            if let Err(error) = self.save_now("Shader prewarm saved", |cfg| {
                ROWS[rows::index("prewarm_tier")].set(cfg, tier);
                cfg.meta.smart_prewarm_offered = true;
                Ok(())
            }) {
                // The next Play uses the saved tier without repeating this session’s offer.
                self.cfg = self.saved.clone();
                self.recheck();
                return Err(error);
            }
            return self.request_play();
        }
        let approved_deletion = destructive.as_ref().and_then(Destructive::deleted_mod_path);
        if let Some(action) = destructive {
            if let Some(index) = self.mod_index(id) {
                self.mod_selected = index;
            }
            if let Err(e) = self.ensure_allowed(&action) {
                self.confirm = None;
                return Err(e);
            }
            if !self.confirmed(action) {
                return Ok(Action::None);
            }
        }
        match id {
            NAV..=28 => self.goto(PAGES[(id - NAV) as usize]),
            HOME_ACHIEVEMENTS_PILL | TOOLS_ACHIEVEMENTS => self.goto(Achievements),
            ACH_FILTER_BASE..=2012 => {
                let idx = (id - ACH_FILTER_BASE) as usize;
                if let Some(&filter) = AchievementFilter::ALL.get(idx) {
                    self.ach_filter = filter;
                    self.scroll = 0.;
                    self.springs.remove(&902);
                }
            }
            ACH_SET_ENABLED => {
                let next = !self.cfg.achievements.enabled;
                self.save_now(
                    if next {
                        "Achievements enabled"
                    } else {
                        "Achievements disabled"
                    },
                    |c| {
                        c.achievements.enabled = next;
                        Ok(())
                    },
                )?;
            }
            ACH_SET_TOASTS => {
                const MODES: [&str; 3] = ["auto", "on", "off"];
                let cur = MODES
                    .iter()
                    .position(|&m| m == self.cfg.achievements.toasts)
                    .unwrap_or(0);
                let step = if dir < 0 { -1isize } else { 1isize };
                let next = MODES[(cur as isize + step).rem_euclid(MODES.len() as isize) as usize];
                let note = format!(
                    "Achievement toasts · {}",
                    achievements_view::toasts_label(next)
                );
                self.save_now(&note, |c| {
                    c.achievements.toasts = next.into();
                    Ok(())
                })?;
            }
            ACH_SET_SOUND => {
                let next = !self.cfg.achievements.sound;
                self.save_now(
                    if next {
                        "Achievement sound on"
                    } else {
                        "Achievement sound muted"
                    },
                    |c| {
                        c.achievements.sound = next;
                        Ok(())
                    },
                )?;
            }
            ACH_SET_VOLUME => {
                let step = if dir < 0 { -10i32 } else { 10i32 };
                let next = (i32::from(self.cfg.achievements.volume) + step).clamp(0, 100) as u8;
                let note = format!("Achievement volume · {next}%");
                self.save_now(&note, |c| {
                    c.achievements.volume = next;
                    Ok(())
                })?;
            }
            ACH_SET_POSITION => {
                const POS: [&str; 4] = ["top_center", "bottom_center", "top_right", "bottom_right"];
                let cur = POS
                    .iter()
                    .position(|&m| m == self.cfg.achievements.position)
                    .unwrap_or(0);
                let step = if dir < 0 { -1isize } else { 1isize };
                let next = POS[(cur as isize + step).rem_euclid(POS.len() as isize) as usize];
                let note = format!(
                    "Achievement position · {}",
                    achievements_view::position_label(next)
                );
                self.save_now(&note, |c| {
                    c.achievements.position = next.into();
                    Ok(())
                })?;
            }
            ACH_SET_HIDE_SECRETS => {
                let next = !self.cfg.achievements.hide_secrets;
                self.save_now(
                    if next {
                        "Secret achievements hidden"
                    } else {
                        "Secret achievements revealed"
                    },
                    |c| {
                        c.achievements.hide_secrets = next;
                        Ok(())
                    },
                )?;
            }
            ACH_SET_PROGRESS_TOASTS => {
                let next = !self.cfg.achievements.progress_toasts;
                self.save_now(
                    if next {
                        "Progress toasts on"
                    } else {
                        "Progress toasts off"
                    },
                    |c| {
                        c.achievements.progress_toasts = next;
                        Ok(())
                    },
                )?;
            }
            ACH_IMPORT => {
                ensure!(self.writable(), "Read only");
                launch::ensure_idle(&root)?;
                let tid = self.title_id();
                let local = self.local_app_data.clone();
                self.start("Importing achievements", move |_| {
                    launch::ensure_idle(&root)?;
                    Ok(Job::AchievementsImported(
                        achievements::import_external_progress(&root, &tid, local.as_deref())?,
                    ))
                })?;
            }
            ACH_RESET => {
                let tid = self.title_id();
                let res = achievements::reset_progress_with_backup(&root, &tid)?;
                self.refresh_achievements();
                let msg = match res
                    .backup_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                {
                    Some(name) => format!("Progress reset · backup saved ({name})"),
                    None => "Achievement progress cleared".into(),
                };
                self.toast(msg, None);
            }
            ACH_ITEM_BASE..=2355 => {
                let idx = (id - ACH_ITEM_BASE) as usize;
                if idx < self.achievements.items.len() {
                    self.ach_selected = idx;
                }
            }
            HOME_MODS_PILL => {
                if self.cfg.mods.clean_launch || self.mod_inv.mods_active(false) {
                    let next = !self.cfg.mods.clean_launch;
                    self.save_now(
                        if next {
                            "Clean Session ON · Mods bypassed"
                        } else {
                            "Clean Session OFF · Mods enabled"
                        },
                        |c| {
                            c.mods.clean_launch = next;
                            Ok(())
                        },
                    )?;
                } else {
                    self.goto(Mods);
                }
            }
            MOD_CLEAN_LAUNCH => {
                let next = !self.cfg.mods.clean_launch;
                self.save_now(
                    if next {
                        "Clean Session ON · Mods bypassed"
                    } else {
                        "Clean Session OFF · Mods enabled"
                    },
                    |c| {
                        c.mods.clean_launch = next;
                        Ok(())
                    },
                )?;
            }
            MOD_VISE_INSTALL => {
                ensure!(self.writable(), "Read only");
                let http = self.http.clone();
                let cfg = self.cfg.clone();
                let cur_ver = self.mod_inv.vise.version().map(str::to_owned);
                let has_newer = self
                    .vise_latest
                    .as_ref()
                    .is_some_and(|rel| cur_ver.as_deref() != Some(rel.version.as_str()));
                if !self.mod_inv.vise_installed() || has_newer {
                    launch::ensure_idle(&root)?;
                    self.start("Installing VISE", move |p| {
                        launch::ensure_idle(&root)?;
                        Ok(Job::ViseInstalled(mods::vise::install_vise_online(
                            &root,
                            &cfg,
                            &*http,
                            Some(&p),
                        )?))
                    })?;
                } else {
                    self.start("Checking VISE release", move |_| {
                        Ok(Job::ViseChecked(mods::vise::check_latest_vise(
                            &cfg.mods.vise_release_url,
                            &*http,
                        )?))
                    })?;
                }
            }
            MOD_VISE_ROLLBACK => {
                ensure!(self.writable(), "Read only");
                launch::ensure_idle(&root)?;
                let cfg = self.cfg.clone();
                self.start("Rolling back VISE", move |_| {
                    launch::ensure_idle(&root)?;
                    Ok(Job::ViseRolledBack(mods::vise::rollback_vise(&root, &cfg)?))
                })?;
            }
            MOD_VISE_MASTER => {
                ensure!(self.writable(), "Read only");
                let enable = !self.mod_inv.vise_active();
                let on = mods::vise::toggle_vise_master(&root, enable)?;
                self.refresh_mods();
                self.recheck();
                self.toast(
                    if on {
                        "VISE Mod Loader enabled".into()
                    } else {
                        "VISE Mod Loader paused".into()
                    },
                    None,
                );
            }
            MOD_VISE_MENU => {
                ensure!(self.writable(), "Read only");
                let enable = self.mod_inv.vise_menu_enabled != Some(true);
                let on = mods::vise::toggle_vise_menu(&root, enable)?;
                self.refresh_mods();
                self.recheck();
                self.toast(
                    if on {
                        "VISE Trainer Menu (F4) enabled".into()
                    } else {
                        "VISE Trainer Menu (F4) disabled".into()
                    },
                    None,
                );
            }
            MOD_VISE_ZIP => {
                ensure!(self.writable(), "Read only");
                return Ok(Action::PickViseZip);
            }
            MOD_ADD => {
                ensure!(self.writable(), "Read only");
                return Ok(Action::PickModFiles);
            }
            MOD_OPEN_ROOT => {
                let dir = mods::ensure_mods_dirs(&root)?;
                return Ok(Action::Open(dir));
            }
            MOD_FILTER_BASE..=98 => {
                let idx = (id - MOD_FILTER_BASE) as usize;
                if let Some(&f) = ModFilter::ALL.get(idx) {
                    self.mod_filter = f;
                    self.scroll = 0.;
                }
            }
            MOD_ITEM_BASE..MOD_ITEM_END => {
                let mod_idx = self.mod_index(id).context("Mod no longer present")?;
                let slot = (id - MOD_ITEM_BASE) % 4;
                let entry = self.mod_inv.mods[mod_idx].clone();
                self.mod_selected = mod_idx;
                match slot {
                    0 => {
                        // Pointer click selects row; Keyboard/Gamepad Enter/A toggles it directly
                        if self.mode != InputMode::Pointer {
                            ensure!(self.writable(), "Read only");
                            let on = mods::inventory::toggle_mod(&root, &entry)?;
                            self.refresh_mods();
                            self.recheck();
                            self.toast(
                                format!(
                                    "{} {}",
                                    entry.name,
                                    if on { "enabled" } else { "disabled" }
                                ),
                                None,
                            );
                        }
                    }
                    1 => {
                        ensure!(self.writable(), "Read only");
                        let on = mods::inventory::toggle_mod(&root, &entry)?;
                        self.refresh_mods();
                        self.recheck();
                        self.toast(
                            format!("{} {}", entry.name, if on { "enabled" } else { "disabled" }),
                            None,
                        );
                    }
                    2 => return Ok(Action::Reveal(entry.path)),
                    3 => {
                        mods::inventory::remove_mod(&root, &entry)?;
                        self.refresh_mods();
                        self.recheck();
                        self.toast(format!("Removed {}", entry.name), None);
                    }
                    _ => {}
                }
            }
            MOD_CONFLICT_FIX..MOD_CONFLICT_END => {
                ensure!(self.writable(), "Read only");
                self.refresh_mods();
                let conflict = self
                    .conflict_for(id)
                    .context("Conflict no longer present")?
                    .clone();
                let note = mods::inventory::resolve_conflict(
                    &root,
                    &conflict,
                    approved_deletion.as_deref(),
                )?;
                self.toast(note, None);
                self.refresh_mods();
                self.recheck();
            }
            MOD_DIR_SCRIPTS..=MOD_DIR_ROOT => {
                let rel = match id {
                    MOD_DIR_SCRIPTS => "bin/scripts",
                    MOD_DIR_PLUGINS => "bin/plugins",
                    MOD_DIR_STREAM => "bin/mods/stream",
                    _ => "mods",
                };
                let dir = core::inside(&root, Path::new(rel))?;
                fs::create_dir_all(&dir)?;
                return Ok(Action::Open(dir));
            }
            GAME if self.native_install() => self.show_native_setup(true)?,
            GAME if !self.writable() => bail!("Read only"),
            GAME => self.goto(Setup(1)),
            DEVELOPER => return Ok(Action::DeveloperMode),
            PAGEFILE_SETTINGS => return Ok(Action::PagefileSettings),
            POWER_SETTINGS => return Ok(Action::PowerSettings),
            CLEAN => self.clean_old()?,
            BROWSE => return Ok(Action::Pick),
            TITLE..RESTORE => {
                let dir = self
                    .titles
                    .get((id - TITLE) as usize)
                    .context("Game not found")?
                    .clone();
                self.choose(dir)?;
            }
            NEXT => match self.page {
                Setup(1) => {
                    ensure!(self.game.is_some(), "Choose your game folder first");
                    self.goto(Setup(2));
                }
                Setup(2) => {
                    let profile = self.cfg.meta.profile.trim().to_ascii_lowercase();
                    let unset = matches!(profile.as_str(), "" | "auto" | "default");
                    if !self.cfg.meta.setup_done
                        && unset
                        && self.settings.get("meta", "launcher_preset").is_none()
                        && self.selected().is_none()
                        && self.cfg.graphics == Default::default()
                        && self.cfg.display == Default::default()
                    {
                        self.preset(self.recommended())?
                    }
                    self.goto(Setup(3))
                }
                _ => {}
            },
            OPEN_NATIVE_SETUP => self.show_native_setup(false)?,
            NATIVE_SETUP_BROWSE_SOURCE..=NATIVE_SETUP_MOVE_INSTALL => {
                return self.activate_native_setup(id);
            }
            BACK if self.page == NativeSetup => self.leave_native_setup()?,
            BACK if self.page == Setup(1) && !self.cfg.meta.setup_done => {
                return Ok(Action::Quit);
            }
            BACK => self.goto(match self.page {
                Setup(n) if n > 1 => Setup(n - 1),
                Shader | Saves | Snapshots => Tools,
                _ => Home,
            }),
            PLAY | DONE => {
                if self.page == Setup(3) {
                    ensure!(!self.busy(), "Wait for the current operation");
                    self.finish_setup()?;
                }
                if self.page == Setup(3) && self.first_steam {
                    if let Err(e) = self.tool() {
                        self.optional_failed(e)
                    } else {
                        self.after = Some(id);
                    }
                } else if id == DONE {
                    self.goto(Home)
                } else {
                    return self.request_play();
                }
            }
            CANCEL => {
                if let Some(l) = &mut self.launch {
                    l.canceled = true;
                    if let Err(e) = l.process.kill() {
                        self.log(&format!("Cancel: {e:#}"));
                    }
                    self.toast("Stopping the game…".into(), None);
                }
            }
            PRESET..=14 => self.preset((id - PRESET) as usize)?,
            PRESET_KEEP => self.recommendation = None,
            PRESET_UNDO => {
                self.sync_external_if_clean()?;
                let (prior, stamp) = self
                    .recommendation
                    .as_ref()
                    .context("Preset already handled")?;
                ensure!(
                    *stamp == self.stamp && self.cfg == self.saved,
                    "Settings changed since setup"
                );
                let prior = prior.as_ref().clone();
                let applied = self.cfg.clone();
                self.save_now("Previous settings restored", |cfg| {
                    ensure!(*cfg == applied, "Settings changed since setup");
                    *cfg = prior;
                    Ok(())
                })?;
                self.recommendation = None;
            }
            ADVANCED_TOGGLE => {
                self.show_advanced = !self.show_advanced;
                self.open_choice = None;
                self.preset_open = false;
                self.scroll = 0.;
                self.springs.remove(&902);
                self.focus = self.first_row();
            }
            RAW_TOGGLE => {
                self.raw_tweaks = !self.raw_tweaks;
                self.focus = RAW_TOGGLE;
            }
            CHOICE..TEMPLATE => {
                let row = self.open_choice.context("Setting unavailable")?;
                let value = self
                    .choices(row)
                    .get((id - CHOICE) as usize)
                    .context("Setting unavailable")?
                    .0
                    .clone();
                self.set_row(row, &value)?;
                self.open_choice = None;
                self.focus = ROW + row as u32;
                self.reveal = true;
            }
            TEMPLATE.. => {
                let i = (id - TEMPLATE) as usize;
                ensure!(
                    self.preset_open && self.items().contains(&Item::Preset(i)),
                    "Preset unavailable"
                );
                self.preset(i)?;
                self.preset_open = false;
                self.focus = self.first_row();
                self.reveal = true;
            }
            EXT_RELOAD => {
                if self.reload_cfg() {
                    self.toast("Reloaded lmb.toml".into(), None);
                }
            }
            CONFIG_RESTORE => self.restore_last_good()?,
            SAVE_ERROR_DISMISS => self.save_error = None,
            BANNER_MORE => {
                self.banner_page = (self.banner_page + 1) % self.banner_pages().len().max(1)
            }
            EXT_KEEP => {
                let disk = store::load_lmb(&root)?;
                self.cfg.rebase_document(&self.saved, &disk);
                self.saved = disk;
                self.recheck();
                self.external = false;
                self.pending = None;
                self.stamp = file_stamp(&root);
                self.note = "Kept launcher settings".into();
                self.commit()?;
            }
            MIG_DISMISS => {
                if let Some(m) = &mut self.migration {
                    m.migrated = false;
                }
            }
            MIG_SHADER_DISMISS => {
                if let Some(m) = &mut self.migration {
                    m.shader_replace_normalized = false;
                }
            }
            MIG_ENV_DISMISS => {
                if let Some(m) = &mut self.migration {
                    m.ignored_env_ini = false;
                }
            }
            MIG_TREE_DISMISS => {
                if let Some(m) = &mut self.migration {
                    m.tree_tess_carryover = false;
                }
            }
            QUAR_DISMISS => self.quarantine = None,
            TREE_FIX => self.save_now("Tree tessellation off", |c| {
                c.graphics.tree_tessellation_enabled = false;
                Ok(())
            })?,
            QUAR_RESTORE => {
                let notice = self.quarantine.clone().context("Nothing to restore")?;
                migrate::restore_quarantined_shader_replace(&root, &notice.quarantined_to)?;
                self.quarantine = None;
                self.toast("Shader files restored".into(), None);
            }
            LAUNCH_DISMISS => self.launch_error = None,
            UPDATE_DISMISS => self.acknowledge_update()?,
            OLD_CACHE => {
                let old = self.old_cache().context("No old shader cache found")?;
                self.start("Deleting old shader cache", move |_| {
                    launch::ensure_idle(&root)?;
                    Ok(Job::OldCache(frontier::remove_old_cache(&old)?))
                })?;
            }
            UPDATE_CHECK => {
                self.start_update_check(true);
            }
            UPDATE_LATER => {
                self.update_dismissed = true;
            }
            UPDATE_SKIP => {
                let tag = self
                    .update
                    .as_ref()
                    .map(|u| u.tag.clone())
                    .context("No update to skip")?;
                let tag_copy = tag.clone();
                self.save_now("Skipped release version", move |c| {
                    c.updates.skipped_version = tag_copy;
                    Ok(())
                })?;
                self.update_dismissed = true;
                self.update = None;
                self.discard_partial_update();
                self.update_check_state = UpdateCheckState::Skipped(format!("Skipped {tag}"));
                self.toast(
                    format!("Skipped {tag} · Newer releases will still notify"),
                    None,
                );
            }
            UPDATE_OPEN => {
                let url = self
                    .update
                    .as_ref()
                    .map(updater::ReleaseInfo::release_page_url)
                    .unwrap_or_else(|| RELEASES.into());
                return Ok(Action::Draft(url));
            }
            UPDATE_APPLY => {
                self.ensure_update_allowed()?;
                let info = self.update.clone().context("No update available")?;
                ensure!(info.has_download(), "No update package");
                let http = self.http.clone();
                let token = updater::CancelToken::default();
                let cancel = token.clone();
                self.start_update("Updating launcher", Some(token), move |prog| {
                    Ok(Job::Updated(updater::download_and_apply_update(
                        &root,
                        &info,
                        &*http,
                        Some(&prog),
                        &cancel,
                    )?))
                })?;
            }
            UPDATE_ROLLBACK => {
                self.start_update("Rolling back previous update", None, move |_prog| {
                    Ok(Job::Updated(updater::rollback_previous_update(
                        &root, true,
                    )?))
                })?;
            }
            GUARD..CRASH => {
                if approved_deletion.is_some() {
                    self.recheck();
                }
                let (g, f) = (((id - GUARD) / 4) as usize, ((id - GUARD) % 4) as usize);
                let fix = self
                    .guardrails
                    .get(g)
                    .and_then(|r| r.fixes.get(f))
                    .context("Fix unavailable")?
                    .clone();
                let mut note_override = None;
                self.save_now(&fix.label, |c| {
                    note_override = frontier::apply_guardrail_fix_with_root(
                        &root,
                        c,
                        &fix.action,
                        approved_deletion.as_deref(),
                    )?;
                    Ok(())
                })?;
                self.refresh_mods();
                self.recheck();
                if let Some(msg) = note_override {
                    self.toast(msg, None);
                }
            }
            CRASH..SAVE_SOURCE => {
                let fix = self
                    .crash_fixes()
                    .get((id - CRASH) as usize)
                    .context("Action unavailable")?
                    .clone();
                return self.crash_fix(fix);
            }
            SHADERS => self.goto(Shader),
            SAVES => {
                self.refresh_saves();
                self.goto(Saves)
            }
            HISTORY => {
                self.snapshots = store::list_snapshots(&root)?;
                self.goto(Snapshots)
            }
            MFG_DOWNLOAD => self.download_mfg_unlocker(|| {
                mfg_unlocker::RELEASE.download(&updater::WinHttpClient)
            })?,
            MFG_INSTALL => {
                ensure!(!self.busy(), "Wait for the current operation");
                ensure!(
                    self.mfg_controls_visible(),
                    "MFG Unlocker setup is unavailable"
                );
                self.require_settings_writer()?;
                return Ok(Action::PickMfgUnlocker);
            }
            MFG_REMOVE => self.remove_mfg_unlocker_file()?,
            SM86_DOWNLOAD => self.stage_sm86(|root, cancel, progress| {
                sm86_fg::RELEASE.download_and_stage(&updater::WinHttpClient, cancel, root, progress)
            })?,
            SM86_INSTALL => {
                self.ensure_sm86_allowed()?;
                return Ok(Action::PickSm86Fg);
            }
            SM86_REMOVE => self.remove_sm86()?,
            SM86_TOGGLE | SM86_ENGINE | SM86_HUD => self.change_sm86(id)?,
            PRESET_IMPORT if self.writable() => return Ok(Action::PickPresetImport),
            PRESET_EXPORT => {
                let file = format!("lmb-preset-{}.toml", core::nonce());
                self.export_preset_file(root.join(file))?;
            }
            ALLOW_CUSTOM_EXE => self.toggle_allow_custom_binary()?,
            CACHE_PICK => {
                self.require_settings_writer()?;
                return Ok(Action::PickCache);
            }
            CACHE_PORTABLE => self.use_portable_cache()?,
            CACHE_RESET => {
                let inherited = self.inherited_cache_dir.is_some();
                let local = self.local_app_data.clone();
                self.save_now("Shader cache reset to default", |c| {
                    clear_cache_dir_override(c);
                    c.meta.cache_dir.clear();
                    if inherited {
                        // Export the same managed path the UI shows instead of unsetting
                        // the variable and letting the engine choose a different default.
                        let managed = frontier::resolved_cache_dir(&root, c, local.as_deref());
                        c.meta.cache_dir = managed.to_str().context("Path encoding")?.to_owned();
                    }
                    Ok(())
                })?;
                self.refresh_cache_size();
            }
            CACHE_OPEN => {
                let dir = self.cache_dir();
                fs::create_dir_all(&dir)
                    .with_context(|| format!("Cannot open {}", dir.display()))?;
                return Ok(Action::Open(dir));
            }
            CACHE_CLEAR => self.clear_shader_cache()?,
            SAVE_BACKUP => {
                ensure!(self.writable(), "Read only");
                let tid = self.title_id();
                self.start("Backing up saves", move |_| {
                    Ok(Job::Backup(saves::backup_saves_now(&root, &tid)?))
                })?;
            }
            SAVE_PICK if self.writable() => return Ok(Action::PickSave),
            SAVE_SOURCE..BACKUP => {
                let source = self
                    .save_sources
                    .get((id - SAVE_SOURCE) as usize)
                    .context("Save folder not found")?
                    .path
                    .clone();
                self.import_saves_from(source)?;
            }
            BACKUP..900 => {
                let dir = self
                    .backups
                    .get((id - BACKUP) as usize)
                    .context("Backup not found")?
                    .clone();
                let tid = self.title_id();
                self.start("Restoring saves", move |_| {
                    Ok(Job::SavesRestored(saves::restore_backup(
                        &root, &tid, &dir,
                    )?))
                })?;
            }
            LOGS => {
                let dir = core::inside(&root, Path::new("logs"))?;
                fs::create_dir_all(&dir)?;
                let setup_log = dir.join(core::native_setup::SETUP_LOG);
                let on_setup = self.page == NativeSetup && setup_log.is_file();
                return Ok(Action::Open(if on_setup { setup_log } else { dir }));
            }
            LMB_FILE => {
                let path = core::inside(&root, Path::new("lmb.toml"))?;
                if !path.try_exists()? {
                    self.save_now("Created lmb.toml", |_| Ok(()))?;
                    if !path.try_exists()? {
                        store::save_lmb(&root, &self.cfg, "Created lmb.toml")?;
                        self.stamp = file_stamp(&root);
                    }
                }
                ensure!(
                    fs::symlink_metadata(&path)?.file_type().is_file(),
                    "Cannot open lmb.toml"
                );
                return Ok(Action::Open(path));
            }
            REPORT_REVEAL => {
                return Ok(Action::Reveal(
                    self.last_report.clone().context("Create a report first")?,
                ));
            }
            BUG_REPORTS => {
                let dir = core::inside(&root, Path::new("bug-reports"))?;
                if self.writable() {
                    fs::create_dir_all(&dir)?;
                } else {
                    ensure!(dir.is_dir(), "No Ctrl+F12 bug-reports folder yet");
                }
                return Ok(Action::Open(dir));
            }
            MORE => self.offset += PAGE_SIZE,
            PREV => self.offset = self.offset.saturating_sub(PAGE_SIZE),
            UNDO | RESTORE..GUARD => {
                ensure!(self.writable(), "Read only");
                let name = if id == UNDO {
                    self.undo.clone()
                } else {
                    self.snapshots
                        .get(self.offset + (id - RESTORE) as usize)
                        .map(|s| s.id.clone())
                }
                .context("Snapshot not found")?;
                let restored = store::restore(&root, &name, id == UNDO)?;
                self.reload_cfg();
                if id != UNDO {
                    self.snapshots = store::list_snapshots(&root)?;
                }
                self.toast("Settings restored".into(), restored)
            }
            ROW..TITLE => self.row_activate((id - ROW) as usize, dir, fraction)?,
            STEAM if self.page == Setup(3) => self.first_steam = !self.first_steam,
            CONSENT => self.close_steam = !self.close_steam,
            STEAM => self.tool()?,
            ACCOUNT => {
                if !self.steam.is_empty() {
                    self.account = (self.account + 1) % self.steam.len();
                    self.check_steam();
                }
            }
            INCLUDE_SAVE => self.include_save = !self.include_save,
            #[cfg(windows)]
            DESKTOP => {
                ensure!(self.writable(), "Read only");
                ensure!(
                    !self.smoke,
                    "Desktop shortcuts unavailable during smoke tests"
                );
                desktop::create(&root, &desktop::folder()?)?;
                self.toast("Desktop shortcut created".into(), None);
            }
            REPORT => self.start_report(None)?,
            HEAP if nv_heap::is_running_under_wine() => {
                self.heap_status = nv_heap::WINE_SKIP_STATUS.into();
                self.toast(nv_heap::WINE_SKIP_STATUS.into(), None);
                return Ok(Action::None);
            }
            #[cfg(windows)]
            HEAP => {
                ensure!(self.writable(), "Read only");
                let target = nv_heap::target(self.hw.vendor, self.hw.dedicated_mib)
                    .or_else(|| (self.hw.vendor == Some(0x10de)).then_some(2048));
                let gpu = self.hw.gpu.clone().unwrap_or_else(|| "NVIDIA".into());
                let driver = self
                    .hw
                    .driver_version
                    .clone()
                    .unwrap_or_else(|| "unknown".into());
                let leaf = self
                    .release
                    .as_ref()
                    .and_then(|rel| rel.exe.file_name().and_then(|n| n.to_str()))
                    .unwrap_or("larp.exe")
                    .to_owned();
                let existing = self.heap.clone();
                self.start("Updating NVIDIA profile", move |_| {
                    let dir = nv_heap::profile_dir()?;
                    let mut r = match existing {
                        Some(mut rec) => {
                            rec.reload_from_disk(&dir)?;
                            if let Some(t) = target {
                                rec.repair_target(&dir, t)?;
                            }
                            rec
                        }
                        None => {
                            let t = target.context("NVIDIA GPU required for shader heap fix")?;
                            nv_heap::Record::observe(&dir, &gpu, &driver, &leaf, Some(t), None)?
                        }
                    };
                    let err = r
                        .fix_once(&root, &dir, true)
                        .err()
                        .map(|e| format!("{e:#}"));
                    Ok(Job::Heap(r, err))
                })?
            }
            #[cfg(not(windows))]
            HEAP => bail!("NVIDIA profile tools need Windows"),
            #[cfg(windows)]
            LARGE_PAGES => {
                if self.large_pages == large_pages::LargePageStatus::Available
                    || matches!(
                        self.large_pages_note,
                        Some(
                            LargePageNotice::EnabledNeedsSignOut
                                | LargePageNotice::GrantedRebootAndRunAsAdmin
                        )
                    )
                {
                    return Ok(Action::None);
                }
                self.start("Enabling 2 MB Large Pages", move |_| {
                    Ok(Job::LargePages(
                        large_pages::enable_for_current_user().map_err(|e| format!("{e:#}")),
                    ))
                })?
            }
            #[cfg(not(windows))]
            LARGE_PAGES => bail!("2 MB Large Pages setup requires Windows"),
            #[cfg(windows)]
            PAGEFILE => self.start("Setting the Windows pagefile", move |_| {
                Ok(Job::Pagefile(
                    pagefile::fix_for_this_pc().map_err(|e| format!("{e:#}")),
                ))
            })?,
            #[cfg(not(windows))]
            PAGEFILE => bail!("The pagefile fix requires Windows"),
            _ => {}
        }
        Ok(Action::None)
    }
    fn tool(&mut self) -> Result<()> {
        ensure!(self.writable(), "Read only");
        let (steam, account) = self
            .steam
            .get(self.account)
            .context("No Steam account found. Sign into Steam once and restart the launcher.")?
            .clone();
        let exe = core::current_launcher_exe(&self.root);
        let art = core::art::search_dirs(
            &self.root,
            self.game.as_ref().and_then(|g| g.parent()),
            Some(&self.art),
        );
        let smoke = self.smoke;
        let consent = std::mem::take(&mut self.close_steam);
        self.start("Adding Steam shortcut", move |_| {
            ensure!(exe.is_file(), "Cannot locate launcher executable");
            let plan = steam::Install {
                steam: &steam,
                account,
                exe: &exe,
                art: &art,
                proton: false,
            };
            if smoke {
                steam::smoke_install(plan)?;
            } else {
                steam::apply_with_consent(plan, consent)?;
            }
            Ok(Job::Steam)
        })
    }
    pub fn publish(&mut self, h: &HitMap, mask: u32) {
        self.displayed = self.packet.stamp();
        self.hits.copy_display(h);
        self.mask = mask;
    }
    pub fn soft_publish(&mut self) {
        self.displayed = self.packet.stamp();
        self.hits.copy_display(self.packet.hits());
        self.mask = self.packet.slot_mask();
    }
    pub fn busy(&self) -> bool {
        self.task.is_some() || self.native_busy()
    }
    pub fn finishing(&self) -> bool {
        let working = self.task.as_ref().is_some_and(|task| !task.canceling());
        working || self.native_busy() || self.carry_job.is_some()
    }
    fn canceling_update(&self) -> bool {
        self.task.as_ref().is_some_and(Task::canceling)
    }
    pub fn polling(&self) -> bool {
        self.busy()
            || self.native_polling()
            || self.game_probe.is_some()
            || self.carry_job.is_some()
            || self.probe.is_some()
            || self.pending.is_some()
            || self.health_job.is_some()
            || self.update_job.is_some()
            || self.launch.is_some()
            || self.cleanup.pending()
            || self.confirm.is_some()
    }
    pub fn clear_pointer(&mut self, leave: bool) {
        self.slider_drag = None;
        if leave {
            self.pointer = None;
            if self.hover == Some(self.focus) {
                self.focus = 0;
            }
            self.hover = None
        } else {
            self.down = None
        }
    }
    pub fn prepare_close(&mut self) {
        if let Err(e) = self.commit_edits(false).and_then(|_| self.flush()) {
            self.log(&format!("Close: unsaved changes dropped: {e:#}"));
        }
        self.closing();
    }
    pub fn preflight(&mut self) -> Result<()> {
        self.commit_edits(false)?;
        self.flush()?;
        ensure!(self.launch.is_none(), "The game is already starting");
        if let Some(reason) = &self.banner {
            bail!("{reason}")
        }
        self.ensure_config_readable()?;
        if discover::launch_target(&self.root) == discover::LaunchTarget::NativeDirect {
            // The play process verifies the converted files and prepares the launch.
            ensure!(
                self.native_setup.ready_to_play && !self.native_setup.scanning,
                "Complete Native Setup before playing"
            );
            let result = core::native_setup::recorded_source(&self.root)
                .context("Select the source folder in Native Setup")
                .and_then(|source| core::native_setup::require_texture_bake(&self.root, &source));
            if result.is_err() {
                self.native_setup.ready_to_play = false;
                self.show_native_setup(false)?;
            }
            result?;
        } else if let Err(e) = launch::preflight(&self.root, &self.hw) {
            self.show_page_to_fix(&e);
            return Err(e);
        }
        let progress = self.root.join("logs/prewarm-progress.json");
        if progress.is_file() {
            fs::remove_file(&progress).context("Cannot reset launch progress")?;
        }
        Ok(())
    }
    fn show_page_to_fix(&mut self, error: &anyhow::Error) {
        if error.is::<discover::GameFolderMissing>() {
            self.game = None;
            if self.native_backend.is_some() {
                self.goto(Page::NativeSetup);
                let _ = self.start_native_scan();
            } else {
                self.goto(Page::Setup(1));
            }
            return;
        }
        match error.downcast_ref::<launch::LaunchBlocked>() {
            Some(launch::LaunchBlocked::Conflicts(_)) => self.goto(Page::Graphics),
            Some(launch::LaunchBlocked::RefreshUnknown | launch::LaunchBlocked::DisplayRate) => {
                self.goto(Page::Display)
            }
            None => {}
        }
    }
    pub(crate) fn wheel(&mut self, notches: f32) {
        if self.page.list() || matches!(self.page, Page::Mods | Page::Achievements) {
            self.scroll = (self.scroll - notches * 132.).clamp(0., self.scroll_max);
        } else if self.page == Page::Snapshots {
            if notches < 0. && self.offset + PAGE_SIZE < self.snapshots.len() {
                self.offset += PAGE_SIZE;
            } else if notches > 0. {
                self.offset = self.offset.saturating_sub(PAGE_SIZE);
            }
        }
    }
    fn list_ids(&self) -> Vec<u32> {
        match self.page {
            Page::Achievements => self
                .filtered_achievement_indices()
                .into_iter()
                .take(256)
                .map(|idx| ACH_ITEM_BASE + idx as u32)
                .collect(),
            Page::Mods => {
                let slot = if (MOD_ITEM_BASE..MOD_ITEM_END).contains(&self.focus) {
                    (self.focus - MOD_ITEM_BASE) % 4
                } else {
                    0
                };
                self.filtered_mod_indices()
                    .into_iter()
                    .filter_map(|idx| Some(self.mod_hit(&self.mod_inv.mods[idx].id)? + slot))
                    .collect()
            }
            _ if self.page.list() => self
                .items()
                .iter()
                .filter_map(|item| self.item_focus(*item))
                .collect(),
            _ => Vec::new(),
        }
    }
    fn item_focus(&self, item: Item) -> Option<u32> {
        match item {
            Item::Row(i) => Some(ROW + i as u32),
            Item::Head(Section::Raw) if self.settings_search.trim().is_empty() => Some(RAW_TOGGLE),
            Item::Preset(i) => Some(TEMPLATE + i as u32),
            Item::Choice(_, j) => Some(CHOICE + j as u32),
            Item::Guard(i) if self.writable() && !self.guardrails[i].fixes.is_empty() => {
                Some(GUARD + i as u32 * 4)
            }
            Item::MfgUnlocker if self.writable() && !self.busy() => {
                let installed = mfg_unlocker::installed_mfg_unlockers(&self.root)
                    .next()
                    .is_some();
                Some(if installed { MFG_INSTALL } else { MFG_DOWNLOAD })
            }
            Item::Sm86Fg if self.writable() && !self.busy() => {
                Some(if sm86_fg::is_installed(&self.root) { SM86_TOGGLE } else { SM86_DOWNLOAD })
            }
            Item::Guard(_) | Item::Head(_) | Item::MfgUnlocker | Item::Sm86Fg => None,
        }
    }
    fn focus_list_item(&mut self, id: u32) {
        match id {
            ACH_ITEM_BASE..CHOICE => self.ach_selected = (id - ACH_ITEM_BASE) as usize,
            MOD_ITEM_BASE..MOD_ITEM_END => {
                if let Some(index) = self.mod_index(id) {
                    self.mod_selected = index;
                }
            }
            _ => {}
        }
        self.focus = id;
        self.reveal = true;
    }
    fn list_step(&mut self, key: u32) -> bool {
        let ids = self.list_ids();
        let Some(at) = ids.iter().position(|id| *id == self.focus) else {
            return false;
        };
        let next = if key == 38 {
            at.checked_sub(1)
        } else {
            Some(at + 1)
        };
        let Some(id) = next.and_then(|n| ids.get(n)) else {
            return false;
        };
        self.focus_list_item(*id);
        true
    }
    fn jump(&mut self, key: u32) {
        if self.page == Page::Snapshots {
            let last = self.snapshots.len().saturating_sub(1) / PAGE_SIZE * PAGE_SIZE;
            self.offset = match key {
                KEY_PAGE_UP => self.offset.saturating_sub(PAGE_SIZE),
                KEY_PAGE_DOWN => (self.offset + PAGE_SIZE).min(last),
                KEY_HOME => 0,
                _ => last,
            };
            return;
        }
        let ids = self.list_ids();
        let Some(last) = ids.len().checked_sub(1) else {
            return;
        };
        let at = ids.iter().position(|id| *id == self.focus);
        let next = match key {
            KEY_PAGE_UP => at.unwrap_or(0).saturating_sub(LIST_PAGE),
            KEY_PAGE_DOWN => at.map_or(0, |at| (at + LIST_PAGE).min(last)),
            KEY_HOME => 0,
            _ => last,
        };
        self.focus_list_item(ids[next]);
    }
    pub fn input(&mut self, input: Input) -> Result<Action> {
        if self.smart_offer {
            match input {
                Input::Key(27) | Input::Pad(8192) => return self.activate(KEEP_FULL, 1, None),
                Input::Search
                | Input::Char(_)
                | Input::DropFiles(_)
                | Input::Wheel(_)
                | Input::Pad(256 | 512) => return Ok(Action::None),
                _ => {}
            }
        }
        if matches!(input, Input::Key(27) | Input::Pad(8192)) && self.cancel_confirm() {
            return Ok(Action::None);
        }
        if let Input::DropFiles(paths) = input {
            let (presets, paths): (Vec<_>, Vec<_>) = paths
                .into_iter()
                .partition(|path| preset_library::is_toml(path));
            for path in presets {
                self.import_preset_file(path)?;
            }
            if self.launch.is_none() && !paths.is_empty() {
                if self.page != Page::Mods {
                    self.goto(Page::Mods);
                }
                self.import_mods(paths)?;
            }
            return Ok(Action::None);
        }
        if let Input::Wheel(notches) = input {
            self.wheel(notches);
            return Ok(Action::None);
        }
        if let Input::Move(x, y) | Input::Down(x, y) | Input::Up(x, y) = input {
            let prev = self.pointer.replace((x, y));
            if matches!(input, Input::Move(..))
                && (prev == Some((x, y)) || (prev.is_none() && self.mode != InputMode::Pointer))
            {
                return Ok(Action::None);
            }
        }
        let mode = match input {
            Input::Move(..) | Input::Down(..) | Input::Up(..) => InputMode::Pointer,
            Input::Pad(_) => InputMode::Gamepad,
            _ => InputMode::Keyboard,
        };
        if mode != self.mode {
            self.reset_focus();
            self.hover = None;
            self.slider_drag = None;
            self.mode = mode;
        }
        let hit = |x, y| self.hits.test(x, y, self.displayed, self.mask);
        if let Input::Down(x, y) | Input::Up(x, y) = input {
            self.hover = hit(x, y).map(|h| h.node);
        }
        let typing_id = self.typing.as_ref().map(|(i, _)| ROW + *i as u32);
        let key = match input {
            Input::Wheel(_) | Input::DropFiles(_) => return Ok(Action::None),
            Input::Move(x, y) => {
                if let Some((node, tx, tw)) = self.slider_drag {
                    self.focus = node;
                    self.hover = Some(node);
                    let fraction = ((x - tx) / tw).clamp(0., 1.);
                    self.activate(node, 1, Some(fraction))?;
                    return Ok(Action::None);
                }
                self.hover = hit(x, y).map(|h| h.node);
                if let Some(h) = hit(x, y).filter(|h| h.node != TOAST) {
                    self.focus = h.node;
                }
                return Ok(Action::None);
            }
            Input::Down(x, y) => {
                let h = hit(x, y);
                self.down = h.map(|h| (h.node, h.part));
                if let Some(h) = h
                    && matches!(h.part, Part::SliderTrack | Part::SliderKnob)
                    && (ROW..TITLE).contains(&h.node)
                    && self.enabled((h.node - ROW) as usize)
                {
                    if typing_id.is_some() && Some(h.node) != typing_id {
                        self.commit_edits(false)?;
                    }
                    if self.search_focused {
                        self.search_focused = false;
                    }
                    if let Some((tx, tw)) = if h.part == Part::SliderTrack {
                        Some((h.rect.x, h.rect.w))
                    } else {
                        self.hits
                            .iter()
                            .filter(|entry| entry.node == h.node && entry.part == Part::SliderTrack)
                            .last()
                            .map(|entry| (entry.rect.x, entry.rect.w))
                    } {
                        self.focus = h.node;
                        self.hover = Some(h.node);
                        let fraction = ((x - tx) / tw).clamp(0., 1.);
                        self.activate(h.node, 1, Some(fraction))?;
                        self.slider_drag = Some((h.node, tx, tw));
                    }
                }
                return Ok(Action::None);
            }
            Input::Up(x, y) => {
                if let Some((node, tx, tw)) = self.slider_drag.take() {
                    self.down = None;
                    self.focus = node;
                    self.hover = hit(x, y).map(|h| h.node);
                    let fraction = ((x - tx) / tw).clamp(0., 1.);
                    self.activate(node, 1, Some(fraction))?;
                    return Ok(Action::None);
                }
                let h = hit(x, y);
                let down = self.down.take();
                let pressed = h.filter(|h| Some((h.node, h.part)) == down);
                if typing_id.is_some() && pressed.is_none_or(|h| Some(h.node) != typing_id) {
                    self.commit_edits(false)?;
                }
                if self.search_focused && pressed.is_none_or(|h| h.node != SETTINGS_SEARCH) {
                    self.search_focused = false;
                }
                let Some(h) = pressed else {
                    return Ok(Action::None);
                };
                if h.node != TOAST {
                    self.focus = h.node;
                }
                if h.part == Part::Label {
                    return Ok(Action::None);
                }
                if h.node == SETTINGS_SEARCH {
                    self.search_focused = true;
                    return Ok(Action::None);
                }
                if h.node == SETTINGS_SEARCH_CLEAR {
                    self.settings_search.clear();
                    self.search_focused = false;
                    self.scroll = 0.;
                    self.focus = self.first_row();
                    return Ok(Action::None);
                }
                if Some(h.node) == typing_id {
                    if h.part == Part::Value {
                        return Ok(Action::None);
                    }
                    return self.input(Input::Key(if h.part == Part::StepLeft { 37 } else { 39 }));
                }
                return self.activate(
                    h.node,
                    if h.part == Part::StepLeft { -1 } else { 1 },
                    (h.part == Part::SliderTrack)
                        .then(|| ((x - h.rect.x) / h.rect.w).clamp(0., 1.)),
                );
            }
            Input::Search => {
                if self.launch.is_none()
                    && !matches!(
                        self.page,
                        Page::Setup(_) | Page::NativeSetup | Page::Launching | Page::Crash
                    )
                {
                    if !self.page.list() {
                        self.goto(Page::Graphics);
                    }
                    self.commit_edits(false)?;
                    self.search_focused = true;
                    self.focus = SETTINGS_SEARCH;
                }
                return Ok(Action::None);
            }
            Input::Char(c) => {
                if c == '/' && self.typing.is_none() && !self.search_focused {
                    return self.input(Input::Search);
                }
                if let Some((_, s)) = &mut self.typing {
                    if c.is_ascii_digit() && s.len() < 10 {
                        s.push(c);
                    }
                } else if self.page.list() && self.launch.is_none() {
                    if self.search_focused {
                        if !c.is_control() && self.settings_search.chars().count() < 64 {
                            self.settings_search.push(c);
                            self.scroll = 0.;
                        }
                    } else if c == '/' {
                        self.search_focused = true;
                        self.focus = SETTINGS_SEARCH;
                    } else if c.is_ascii_alphanumeric() {
                        self.search_focused = true;
                        self.focus = SETTINGS_SEARCH;
                        self.settings_search.push(c);
                        self.scroll = 0.;
                    }
                }
                return Ok(Action::None);
            }
            Input::Pad(b) => match b {
                1 => 38,
                2 => 40,
                4 => 37,
                8 => 39,
                4096 => 13,
                8192 if self.page == Page::Setup(1) && !self.cfg.meta.setup_done => {
                    self.toast("Press Esc to quit".into(), None);
                    return Ok(Action::None);
                }
                8192 => 27,
                256 | 512 => {
                    if self.launch.is_none()
                        && let Some(i) = self.page.tab()
                    {
                        if !self.saves_paused() {
                            self.flush()?;
                        }
                        self.goto(
                            PAGES[(i + if b == 256 { PAGES.len() - 1 } else { 1 }) % PAGES.len()],
                        );
                    }
                    return Ok(Action::None);
                }
                32768 if self.page == Page::Mods && self.launch.is_none() => {
                    return self.activate(MOD_ADD, 1, None);
                }
                32768 if self.page == Page::Achievements && self.launch.is_none() => {
                    return self.activate(ACH_IMPORT, 1, None);
                }
                16384 if self.page == Page::Mods && self.launch.is_none() => {
                    if (MOD_ITEM_BASE..MOD_ITEM_END).contains(&self.focus) {
                        let row = (self.focus - MOD_ITEM_BASE) / 4;
                        return self.activate(MOD_ITEM_BASE + row * 4 + 3, 1, None);
                    }
                    return self.activate(MOD_OPEN_ROOT, 1, None);
                }
                _ => 0,
            },
            Input::Key(k) => k,
            Input::BackTab => KEY_BACK_TAB,
        };
        let tab = matches!(key, KEY_TAB | KEY_BACK_TAB);
        if tab {
            self.commit_edits(true)?;
            self.search_focused = false;
        }
        if let Some((_, s)) = &mut self.typing {
            match key {
                8 => {
                    s.pop();
                }
                27 => self.typing = None,
                13 => self.commit_edits(true)?,
                _ => {}
            }
            return Ok(Action::None);
        }
        if self.search_focused {
            match key {
                8 => {
                    self.settings_search.pop();
                    self.scroll = 0.;
                }
                27 => {
                    self.settings_search.clear();
                    self.search_focused = false;
                    self.scroll = 0.;
                    self.focus = self.first_row();
                }
                13 | 40 | KEY_PAGE_DOWN => {
                    self.search_focused = false;
                    self.focus = self.first_row();
                    self.reveal = true;
                }
                _ => {}
            }
            return Ok(Action::None);
        }
        self.hover = None;
        if key == 27 {
            if let Some(row) = self.open_choice.take() {
                self.focus = ROW + row as u32;
                self.reveal = true;
                return Ok(Action::None);
            }
            if std::mem::take(&mut self.preset_open) {
                self.focus = ROW + rows::index("profile") as u32;
                self.reveal = true;
                return Ok(Action::None);
            }
            if self.page.list() && !self.settings_search.is_empty() {
                self.settings_search.clear();
                self.scroll = 0.;
                self.focus = self.first_row();
                return Ok(Action::None);
            }
            return match self.page {
                Page::Home | Page::Launching => Ok(Action::None),
                Page::Crash => self.crash_fix(Fix::Dismiss),
                _ => self.activate(BACK, 1, None),
            };
        }
        let mut ids: Vec<_> = self
            .hits
            .iter()
            .filter(|h| h.slot & self.mask != 0 && h.node != TOAST)
            .map(|h| h.node)
            .collect();
        ids.dedup();
        if ids.is_empty() {
            return Ok(Action::None);
        }
        let i = ids.iter().position(|v| *v == self.focus);
        if i.is_some()
            && (key == 13
                || key == 32
                || matches!(key, 37 | 39)
                    && ((ROW..TITLE).contains(&self.focus)
                        || matches!(
                            self.focus,
                            ACH_SET_TOASTS | ACH_SET_VOLUME | ACH_SET_POSITION
                        )))
        {
            return self.activate(self.focus, if key == 37 { -1 } else { 1 }, None);
        }
        if matches!(key, 38 | 40) && self.list_step(key) {
            return Ok(Action::None);
        }
        if matches!(key, KEY_PAGE_UP..=KEY_HOME) {
            self.jump(key);
            return Ok(Action::None);
        }
        if tab || matches!(key, 37..=40) {
            let step = if matches!(key, 37 | 38 | KEY_BACK_TAB) {
                ids.len() - 1
            } else {
                1
            };
            self.focus = ids[i.map_or(0, |i| (i + step) % ids.len())];
            self.reveal = true;
        }
        Ok(Action::None)
    }
}

#[derive(Debug, Default)]
pub struct CloseGate {
    closing: bool,
    relaunch: Option<PathBuf>,
}

impl CloseGate {
    pub fn closing(&self) -> bool {
        self.closing
    }

    pub fn request(
        &mut self,
        a: &mut AppState,
        act: Action,
        relaunch: impl FnOnce(&Path) -> Result<()>,
    ) -> bool {
        a.prepare_close();
        if let Action::Restart(exe) = act {
            self.relaunch = Some(exe);
        }
        self.closing = true;
        if a.finishing() {
            a.toast("Finishing operation…".into(), None);
        }
        self.settle(a, relaunch)
    }

    pub fn settle(&mut self, a: &mut AppState, relaunch: impl FnOnce(&Path) -> Result<()>) -> bool {
        if !self.closing || a.finishing() {
            return false;
        }
        match self.relaunch.take().map_or(Ok(()), |exe| relaunch(&exe)) {
            Ok(()) => true,
            Err(e) => {
                self.closing = false;
                a.log(&format!("Action failed: {e:#}"));
                a.toast(format!("{e:#}"), None);
                false
            }
        }
    }
}

impl AppState {
    pub fn software(&self) -> Image {
        larp_ui::raster::render(
            &self.packet,
            &self.backdrop,
            self.text.as_ref().unwrap().atlas().pixels(),
            larp_ui::text::ATLAS_SIZE,
            Default::default(),
        )
    }
}
