//! The new look's rows for what the layer reads at its start from
//! elsewhere than the settings file: the start options kept in the menu's
//! own file (read by `larp run` before the title starts, the environment
//! and the command line going first), the mouse and camera lines of
//! `controls.ini` (read by `crate::modules::gameinput`), and NVIDIA's
//! shader heap (read at the start, set by `larp nv-profile` as
//! Administrator).

use std::path::PathBuf;
use std::sync::Mutex;

use larp_ingame_ui::host::LockReason;

use super::State;
use super::store;

/// Where a start option is kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Store {
    /// The menu's own file, by its key.
    Menu,
    /// `controls.ini`, by its key.
    Controls,
}

/// A row the layer takes at its next start.
pub(super) struct Start {
    pub(super) key: &'static str,
    pub(super) store: Store,
    /// Its values as kept and the message key of each one's name (or the
    /// name itself when it has no key); the first is the default.
    pub(super) values: &'static [(&'static str, &'static str)],
    /// The variable or option of the command line that goes first.
    pub(super) first: Option<&'static str>,
}

const OFF_ON: &[(&str, &str)] = &[("0", "menu.choice.off"), ("1", "menu.choice.on")];
const ON_OFF: &[(&str, &str)] = &[("1", "menu.choice.on"), ("0", "menu.choice.off")];

/// Every start option, by its key in `LAYOUT` (`+key`).
pub(super) const STARTS: &[Start] = &[
    Start {
        key: "vehicle_auto_center",
        store: Store::Controls,
        values: &[("1", "menu.choice.on"), ("auto", "menu.choice.auto"), ("0", "menu.choice.off")],
        first: Some("LARP_VEHICLE_AUTO_CENTER"),
    },
    Start {
        key: "sensitivity",
        store: Store::Controls,
        values: &[("1", "1"), ("0.25", "0.25"), ("0.5", "0.5"), ("0.75", "0.75"), ("1.25", "1.25"), ("1.5", "1.5"), ("2", "2"), ("3", "3")],
        first: Some("LARP_MOUSE_SENS"),
    },
    Start { key: "invert_y", store: Store::Controls, values: OFF_ON, first: Some("LARP_MOUSE_INVERT_Y") },
    Start { key: "wheel_invert", store: Store::Controls, values: OFF_ON, first: Some("LARP_WHEEL_SCROLL_INVERT") },
    Start {
        key: "controls",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("mnk", "look.controls.mnk"), ("pad", "look.controls.pad")],
        first: Some("LARP_CONTROLS"),
    },
    Start {
        key: "prompts",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("xbox", "Xbox"), ("playstation", "PlayStation"), ("keys", "look.prompts.keys")],
        first: Some("LARP_PROMPTS"),
    },
    Start {
        key: "ds_triggers",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("1", "menu.choice.on"), ("0", "menu.choice.off")],
        first: Some("LARP_DS_TRIGGERS"),
    },
    Start {
        key: "mfg_unlocker",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("1", "menu.choice.on"), ("0", "menu.choice.off")],
        first: Some("LARP_MFG_UNLOCKER"),
    },
    Start {
        key: "fg_backend",
        store: Store::Menu,
        values: &[("ngx", "look.fg_backend.larp"), ("streamline", "Streamline")],
        first: Some("LARP_FG_BACKEND"),
    },
    Start {
        key: "perf_overlay",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("mini", "look.perf.small"), ("1", "look.perf.medium")],
        first: Some("LARP_PERF_OVERLAY"),
    },
    Start { key: "advisor", store: Store::Menu, values: ON_OFF, first: Some("LARP_NO_ADVISOR") },
    Start {
        key: "panel_shown",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("mini", "look.perf.small"), ("1", "look.perf.medium")],
        first: None,
    },
    Start {
        key: "panel_scale",
        store: Store::Menu,
        values: &[("50", "50%"), ("60", "60%"), ("70", "70%"), ("80", "80%"), ("90", "90%"), ("100", "100%"), ("110", "110%"), ("120", "120%"), ("130", "130%"), ("140", "140%"), ("150", "150%")],
        first: Some("LARP_PANEL_SCALE"),
    },
    Start {
        key: "perf_overlay_style",
        store: Store::Menu,
        values: &[
            ("modern", "look.perf_style.modern"),
            ("classic", "look.perf_style.classic"),
        ],
        first: Some("LARP_PERF_OVERLAY_STYLE"),
    },
    Start {
        key: "panel_corner",
        store: Store::Menu,
        values: &[
            ("top-right", "look.corner.top_right"),
            ("top-center", "look.corner.top_center"),
            ("top-left", "look.corner.top_left"),
            ("bottom-right", "look.corner.bottom_right"),
            ("bottom-left", "look.corner.bottom_left"),
        ],
        first: Some("LARP_PANEL_CORNER"),
    },
    Start {
        key: "shader_toast",
        store: Store::Menu,
        values: ON_OFF,
        first: Some("LARP_SHADER_TOAST"),
    },
    Start {
        key: "panel_opacity",
        store: Store::Menu,
        values: &[("50", "50%"), ("0", "0%"), ("25", "25%"), ("75", "75%"), ("100", "100%")],
        first: Some("LARP_PANEL_OPACITY"),
    },
    Start {
        key: "panel_color",
        store: Store::Menu,
        values: &[("black", "look.color.black"), ("plum", "look.color.plum"), ("graphite", "look.color.graphite"), ("navy", "look.color.navy"), ("petrol", "look.color.petrol"), ("forest", "look.color.forest"), ("wine", "look.color.wine"), ("violet", "look.color.violet"), ("brown", "look.color.brown"), ("midnight", "look.color.midnight")],
        first: Some("LARP_PANEL_COLOR"),
    },
    Start { key: "panel_small_detail", store: Store::Menu, values: ON_OFF, first: Some("LARP_PANEL_SMALL_DETAIL") },
    Start {
        key: "display_mode",
        store: Store::Menu,
        values: &[("windowed", "look.display.windowed"), ("borderless", "look.display.borderless")],
        first: Some("LARP_DISPLAY_MODE"),
    },
    Start { key: "stretch", store: Store::Menu, values: OFF_ON, first: Some("LARP_STRETCH") },
    Start {
        key: "stream_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("2000", "2000 MB"), ("3000", "3000 MB"), ("4000", "4000 MB"), ("5000", "5000 MB"), ("6000", "6000 MB")],
        first: Some("--stream-budget"),
    },
    Start {
        key: "card_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("4096", "4096 MB"), ("6144", "6144 MB"), ("8192", "8192 MB"), ("10240", "10240 MB"), ("12288", "12288 MB")],
        first: Some("--card-budget"),
    },
    Start {
        key: "mixed_input",
        store: Store::Menu,
        values: &[("on", "menu.choice.on"), ("off", "menu.choice.off")],
        first: Some("LARP_MIXED_INPUT"),
    },
    Start {
        key: "depth_of_field",
        store: Store::Menu,
        values: &[("on", "menu.choice.on"), ("off", "menu.choice.off")],
        first: None,
    },
    Start {
        key: "aim_vignette",
        store: Store::Menu,
        values: &[("on", "menu.choice.on"), ("off", "menu.choice.off")],
        first: Some("LARP_AIM_VIGNETTE"),
    },
    Start {
        key: "weather_fix",
        store: Store::Menu,
        values: ON_OFF,
        first: Some("LARP_WEATHER_FIX"),
    },
    Start {
        key: "rain_fix",
        store: Store::Menu,
        values: ON_OFF,
        first: None,
    },
];

pub(super) fn start(key: &str) -> Option<usize> {
    STARTS.iter().position(|s| s.key == key)
}

/// A value's name as shown.
pub(super) fn name(text: &'static str) -> &'static str {
    larp_core::i18n::lookup(text).unwrap_or(text)
}

/// The `controls.ini` the layer reads: the first of its places that is
/// there (as `crate::modules::gameinput` looks), else one beside larp.exe.
fn controls_path() -> PathBuf {
    let mut places = Vec::new();
    if let Ok(p) = std::env::var("LARP_CONTROLS_INI")
        && !p.trim().is_empty()
    {
        places.push(PathBuf::from(p.trim()));
    }
    let exe = std::env::current_exe().ok();
    if let Some(root) = exe.as_deref().and_then(|e| e.parent()).and_then(|p| p.parent()) {
        places.push(root.join("controls.ini"));
        if let Ok(entries) = std::fs::read_dir(root.join("data")) {
            let mut dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|s| s.len() == 8 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                })
                .collect();
            dirs.sort();
            for d in dirs {
                places.push(d.join("controls.ini"));
            }
        }
    }
    let beside = exe.as_deref().and_then(|e| e.parent()).map(|b| b.join("controls.ini"));
    places.extend(beside.clone());
    if let Ok(cwd) = std::env::current_dir() {
        places.push(cwd.join("controls.ini"));
    }
    places.into_iter().find(|p| p.is_file()).or(beside).unwrap_or_else(|| PathBuf::from("controls.ini"))
}

fn controls_value(key: &str) -> Option<String> {
    let text = std::fs::read_to_string(controls_path()).ok()?;
    text.lines().find_map(|l| {
        let t = l.split([';', '#']).next()?.trim();
        let (k, v) = t.split_once('=')?;
        k.trim().eq_ignore_ascii_case(key).then(|| v.trim().to_owned())
    })
}

/// `key = to` in `controls.ini`, its other lines kept.
fn set_controls_value(key: &str, to: &str) -> std::io::Result<()> {
    set_controls_value_at(&controls_path(), key, to)
}

/// `key = to` in the `controls.ini` at `path`, decoded as the game reads it
/// (UTF-16 or a code page too). A file that is there but cannot be read is
/// left as it is: written from nothing, it would lose every other line.
fn set_controls_value_at(path: &std::path::Path, key: &str, to: &str) -> std::io::Result<()> {
    let text = match std::fs::read(path) {
        Ok(bytes) => crate::modules::gameinput::mouse::decode_controls(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "controls.ini not read, so not written");
            return Err(e);
        }
    };
    let mut found = false;
    let mut out: Vec<String> = text
        .lines()
        .map(|l| {
            let k = l.split([';', '#']).next().unwrap_or("").split_once('=').map(|(k, _)| k.trim().to_owned());
            if k.is_some_and(|k| k.eq_ignore_ascii_case(key)) {
                found = true;
                format!("{key} = {to}")
            } else {
                l.to_owned()
            }
        })
        .collect();
    if !found {
        out.push(format!("{key} = {to}"));
    }
    std::fs::write(path, out.join("\r\n") + "\r\n")
}

/// The index of a start option's value as kept (0, the default, when not kept).
pub(super) fn current(s: &State, i: usize) -> usize {
    let o = &STARTS[i];
    if o.key == "panel_shown" {
        // (What shows now: F9 changes it too.)
        return larp_gpu::overlay::perf::size() as usize;
    }
    if o.key == "mixed_input" {
        if let Some(saved) = store::value(s, o.key)
            && let Some(idx) = o.values.iter().position(|(v, _)| v.eq_ignore_ascii_case(&saved))
        {
            return idx;
        }
        return usize::from(!crate::modules::gameinput::mixed_input_enabled());
    }
    if o.key == "depth_of_field" {
        return usize::from(!super::dof_enabled());
    }
    if o.key == "rain_fix" {
        return usize::from(!super::rain_fix_enabled());
    }
    if o.store == Store::Controls {
        use crate::modules::gameinput::mouse;
        return match o.key {
            "vehicle_auto_center" => {
                let want = mouse::vehicle_auto_center_mode().ini_value();
                o.values.iter().position(|(v, _)| *v == want).unwrap_or(0)
            }
            "sensitivity" => {
                let cur = mouse::look_sensitivity();
                o.values
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, (v, _))| v.parse::<f32>().ok().map(|n| (idx, (n - cur).abs())))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map_or(0, |(idx, _)| idx)
            }
            "invert_y" => usize::from(mouse::look_invert_y()),
            "wheel_invert" => usize::from(mouse::wheel_invert()),
            _ => controls_value(o.key)
                .and_then(|k| o.values.iter().position(|(v, _)| *v == k))
                .unwrap_or_else(|| default_of(o)),
        };
    }
    let kept = store::value(s, o.key);
    kept.and_then(|k| o.values.iter().position(|(v, _)| *v == k)).unwrap_or_else(|| default_of(o))
}

/// The value an option has when the file has none: the first, but for the panels' size, whose
/// default (100 %) is in the middle so that smaller sizes come before it.
fn default_of(o: &Start) -> usize {
    if o.key == "panel_scale" { o.values.iter().position(|(v, _)| *v == "100").unwrap_or(0) } else { 0 }
}

pub(super) fn wire_default(o: &Start) -> Option<&'static str> {
    if matches!(o.key, "mixed_input" | "panel_shown") {
        return None;
    }
    Some(o.values[default_of(o)].0).filter(|v| !v.is_empty())
}

pub(super) fn variable(o: &Start) -> Option<&'static str> {
    match o.first {
        _ if o.key == "depth_of_field" => Some("LARP_DOF"),
        _ if o.key == "rain_fix" => Some("LARP_RAIN_FIX"),
        Some(first) if !first.starts_with("--") => Some(first),
        _ => None,
    }
}

pub(super) fn live(o: &Start) -> bool {
    o.store == Store::Controls
        || o.key.starts_with("panel_")
        || matches!(o.key, "mixed_input" | "depth_of_field" | "rain_fix" | "display_mode")
}

pub(super) fn kept(o: &Start) -> bool {
    o.key != "panel_shown"
}

/// Whether what goes first (the environment, the command line) fixes the option.
pub(super) fn fixed(i: usize) -> bool {
    match STARTS[i].first {
        Some(first) if first.starts_with("--") => std::env::args().any(|a| a == first || a.starts_with(&format!("{first}="))),
        Some(var) => fixed_by_user(var),
        None => false,
    }
}

pub(super) fn is_set_by_menu(var: &str) -> bool {
    SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).contains(&var)
}

/// Only keys applied from the raw TOML override table are permanent configuration locks.
static OVERRIDES: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub fn record_override(var: &str) {
    let mut keys = OVERRIDES.lock().unwrap_or_else(|e| e.into_inner());
    if !keys.iter().any(|key| key.eq_ignore_ascii_case(var)) {
        keys.push(var.to_owned());
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct LockPolicy {
    pub(super) benchmark: bool,
    pub(super) launch: bool,
}

impl LockPolicy {
    pub(super) fn startup() -> Self {
        Self {
            benchmark: std::env::var_os("LARP_BENCH_PROFILE").is_some(),
            launch: std::env::var("LARP_LOCK_ENV").is_ok_and(|s| s.trim() == "1"),
        }
    }

    pub(super) fn reason(self, var: &str, seeded: bool) -> Option<LockReason> {
        if explicit_override(var) {
            Some(LockReason::Override)
        } else if seeded && self.benchmark {
            Some(LockReason::Benchmark)
        } else if seeded && self.launch {
            Some(LockReason::Launch)
        } else {
            None
        }
    }
}

pub(super) fn explicit_override(var: &str) -> bool {
    OVERRIDES.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|k| k.eq_ignore_ascii_case(var))
}

pub(super) fn fixed_by_user(var: &str) -> bool {
    LockPolicy::startup().reason(var, launch_seed(var)).is_some()
}

pub(super) fn launch_seed(var: &str) -> bool {
    std::env::var_os(var).is_some_and(|v| !v.is_empty()) && !is_set_by_menu(var)
}

/// The variables `larp run` set from the menu's file (not fixed by the user).
static SET_BY_MENU: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Notes that `var` was set from the menu's file at the start.
pub fn set_by_menu(var: &'static str) {
    let mut list = SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner());
    if !list.contains(&var) {
        list.push(var);
    }
}

/// A start option set to its value `to` and kept.
pub(super) fn set(s: &mut State, i: usize, to: usize) -> std::io::Result<()> {
    let o = &STARTS[i];
    if fixed(i) {
        return Ok(());
    }
    let value = o.values[to].0;
    s.store.edited.insert(o.key);
    if o.key == "panel_shown" {
        // At once and not kept: the panel at the start is `perf_overlay`'s.
        larp_gpu::overlay::perf::set_size(larp_gpu::overlay::perf::Size::of(to as u32));
        println!("settings       menu: panel_shown -> {}", name(o.values[to].1));
        return Ok(());
    }
    if o.key == "mixed_input" {
        let on = value == "on";
        let persisted = store::persisted_mixed_input_value(on, crate::modules::gameinput::mouse::controls_mode());
        store::write_value(s, o.key, persisted)?;
        crate::modules::gameinput::set_mixed_input_enabled(on);
        println!("settings       menu: mixed_input -> {}", name(o.values[to].1));
        return Ok(());
    }
    if o.key == "depth_of_field" {
        let on = value == "on";
        store::set_value(s, o.key, (to != default_of(o)).then_some(value));
        super::set_dof_enabled(on);
        println!("settings       menu: depth_of_field -> {}", name(o.values[to].1));
        return Ok(());
    }
    if o.key == "rain_fix" {
        let on = value == "1";
        store::set_value(s, o.key, (to != default_of(o)).then_some(value));
        super::set_rain_fix_enabled(on);
        println!("settings       menu: rain_fix -> {}", name(o.values[to].1));
        return Ok(());
    }
    match o.store {
        Store::Menu => store::write_value(s, o.key, (to != default_of(o) && !value.is_empty()).then_some(value))?,
        Store::Controls => {
            use crate::modules::gameinput::mouse;
            let live_res = match o.key {
                "vehicle_auto_center" => mouse::AutoCenterMode::parse(value)
                    .map(mouse::set_vehicle_auto_center_mode)
                    .unwrap_or_else(|| Err(format!("invalid mode: {value}"))),
                "sensitivity" => value
                    .parse::<f32>()
                    .map_err(|e| e.to_string())
                    .and_then(mouse::set_sensitivity),
                "invert_y" => mouse::set_invert_y(value == "1"),
                "wheel_invert" => mouse::set_wheel_invert(value == "1"),
                _ => set_controls_value(o.key, value)
                    .map(|()| controls_path())
                    .map_err(|e| e.to_string()),
            };
            match live_res {
                Ok(_) => {
                    println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
                    return Ok(());
                }
                Err(e) => {
                    println!("settings       menu: controls.ini not written ({e})");
                    return Err(std::io::Error::other(e));
                }
            }
        }
    }
    if o.key.starts_with("panel_") {
        // At once: the panels read it at their next painting.
        larp_gpu::overlay::panels::set(o.key, value);
        println!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return Ok(());
    }
    if o.key == "perf_overlay_style" {
        larp_gpu::overlay::perf::set_style(larp_gpu::overlay::perf::Style::from_setting(value));
        println!("settings       menu: perf_overlay_style -> {}", name(o.values[to].1));
        return Ok(());
    }
    if o.key == "shader_toast" {
        larp_gpu::overlay::perf::set_shader_toast(value != "0");
        println!("settings       menu: shader_toast -> {}", name(o.values[to].1));
        return Ok(());
    }
    if o.key == "display_mode" {
        // Also at once, as Alt+Enter does.
        let now = larp_gpu::set_borderless(matches!(value, "borderless" | "fullscreen"));
        println!("settings       menu: display_mode -> {}{}", name(o.values[to].1), if now { "" } else { " at the next start" });
        return Ok(());
    }
    println!("settings       menu: {} at the next start -> {}", o.key, name(o.values[to].1));
    Ok(())
}

/// Alt+Enter switched the window (`larp_gpu::on_alt_enter`): the display
/// mode is kept as the menu's row keeps it, so the row shows what is on the
/// screen and the next start opens in it. Nothing is kept while the
/// environment or the command line fixes the option, as it goes first at the
/// next start anyway.
pub(super) fn alt_enter_switched(s: &mut State, borderless: bool) {
    let Some(i) = STARTS.iter().position(|o| o.key == "display_mode") else {
        return;
    };
    if fixed(i) {
        return;
    }
    let o = &STARTS[i];
    let wanted = if borderless { "borderless" } else { "windowed" };
    let to = o.values.iter().position(|(v, _)| *v == wanted).unwrap_or(0);
    if current(s, i) == to {
        return;
    }
    store::set_value(s, o.key, (to != 0).then_some(o.values[to].0));
    println!("settings       Alt+Enter: display_mode -> {} (kept for the next start)", name(o.values[to].1));
}

// ---------------------------------------------------------------- restart

/// Starts larp again with the same command line and ends this run. The
/// variables `larp run` set from the menu's file are left out, so the new
/// run reads that file again. False if the new run could not be started.
/// Removes environment variables seeded from the menu/config file so a
/// relaunched child re-reads the file cleanly without locking F10 controls.
pub fn remove_menu_env_on(cmd: &mut std::process::Command) {
    for var in SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        cmd.env_remove(var);
    }
}

pub(super) fn restart() -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(std::env::args_os().skip(1));
    remove_menu_env_on(&mut cmd);
    match cmd.spawn() {
        Ok(_) => {
            println!("settings       menu: restarting");
            crate::modules::gameinput::shutdown();
            larp_core::logging::flush(larp_core::logging::FLUSH_LIMIT);
            std::process::exit(0);
        }
        Err(e) => {
            println!("settings       menu: restart not started ({e})");
            false
        }
    }
}


// ------------------------------------------------------------ shader heap

/// The driver profile's heap size, or the driver default if no size is set.
type HeapStatus = Option<Option<u32>>;
static HEAP: Mutex<HeapStatus> = Mutex::new(None);
static READ_HEAP: std::sync::OnceLock<fn() -> HeapStatus> = std::sync::OnceLock::new();

/// The startup profile read and the query to use after an elevated write.
pub fn shader_heap_is(status: HeapStatus, read: fn() -> HeapStatus) {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner()) = status;
    let _ = READ_HEAP.set(read);
}

pub(super) fn heap() -> HeapStatus {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sizes `larp nv-profile` sets.
pub(super) const HEAPS: [u32; 2] = [1024, 2048];

/// The heap's size asked of `larp nv-profile` in this run, if any.
static ASKED: Mutex<Option<u32>> = Mutex::new(None);

pub(super) fn asked() -> Option<u32> {
    *ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

// Keep this binding local so enabling a new Windows feature does not change
// the graphics crate's symbol names and invalidate the release profiles.
#[repr(C)]
struct ShellExecuteInfo {
    size: u32,
    mask: u32,
    window: windows_sys::Win32::Foundation::HWND,
    verb: *const u16,
    file: *const u16,
    parameters: *const u16,
    directory: *const u16,
    show: i32,
    instance: windows_sys::Win32::Foundation::HINSTANCE,
    id_list: *mut std::ffi::c_void,
    class: *const u16,
    class_key: *mut std::ffi::c_void,
    hot_key: u32,
    icon_or_monitor: windows_sys::Win32::Foundation::HANDLE,
    process: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<ShellExecuteInfo>() == 112);

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteExW(info: *mut ShellExecuteInfo) -> i32;
}

/// Starts the running executable's profile command with elevation and refreshes the menu after it exits.
pub(super) fn set_heap(mb: u32) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, INFINITE, WaitForSingleObject};
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    const SEE_MASK_NOCLOSEPROCESS: u32 = 0x40;
    const SEE_MASK_NOASYNC: u32 = 0x100;

    let Ok(exe) = std::env::current_exe() else { return false };
    let Some(leaf) = exe.file_name().and_then(|name| name.to_str()) else { return false };
    let mut pending = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_some() {
        return false;
    }
    let command: Vec<u16> = format!("nv-profile --mb {mb} --exe \"{leaf}\"").encode_utf16().chain([0]).collect();
    let file: Vec<u16> = exe.as_os_str().encode_wide().chain([0]).collect();
    let verb: Vec<u16> = "runas".encode_utf16().chain([0]).collect();
    let mut shell = ShellExecuteInfo {
        size: size_of::<ShellExecuteInfo>() as u32,
        mask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC,
        verb: verb.as_ptr(),
        file: file.as_ptr(),
        parameters: command.as_ptr(),
        show: SW_SHOWNORMAL,
        // SAFETY: the remaining fields are unused optional pointers or integers.
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: the structure and its strings live through the call.
    if unsafe { ShellExecuteExW(&mut shell) } == 0 || shell.process.is_null() {
        return false;
    }
    *pending = Some(mb);
    drop(pending);
    // SAFETY: SEE_MASK_NOCLOSEPROCESS transferred this process handle to us.
    let process = unsafe { OwnedHandle::from_raw_handle(shell.process) };
    std::thread::spawn(move || {
        use std::os::windows::io::AsRawHandle;
        let mut exit = 1;
        // SAFETY: the worker owns the handle until after the wait and exit query.
        let completed = unsafe {
            WaitForSingleObject(process.as_raw_handle(), INFINITE) == WAIT_OBJECT_0
                && GetExitCodeProcess(process.as_raw_handle(), &mut exit) != 0
        };
        if completed && exit == 0 && let Some(read) = READ_HEAP.get() {
            *HEAP.lock().unwrap_or_else(|e| e.into_inner()) = read();
        }
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = None;
        println!("settings       menu: shader heap {mb} MiB profile command exited with {exit}");
    });
    true
}


#[cfg(test)]
mod tests {
    use super::*;

    /// A start option toggled in a UTF-16 controls.ini (PowerShell 5's `>`)
    /// changes its line and keeps the others, instead of writing a file of
    /// that one line.
    #[test]
    fn a_toggle_in_a_utf16_controls_ini_keeps_its_other_lines() {
        let dir = std::env::temp_dir().join(format!("larp-extra-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let path = dir.join("controls.ini");
        let text = "jump = E\r\nkeyboard_driving = 0\r\nsensitivity = 2\r\n";
        let mut bytes = vec![0xFF, 0xFE];
        bytes.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        std::fs::write(&path, bytes).expect("the file written");
        set_controls_value_at(&path, "keyboard_driving", "1").expect("written");
        let after = std::fs::read_to_string(&path).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            after,
            "jump = E\r\nkeyboard_driving = 1\r\nsensitivity = 2\r\n"
        );
    }

    /// A missing controls.ini is made with the one line; one that is there
    /// but cannot be read (here a folder by that name) is not written over.
    #[test]
    fn a_controls_ini_that_cannot_be_read_is_not_written_over() {
        let dir = std::env::temp_dir().join(format!("larp-extra-unread-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("folder.ini")).expect("a scratch folder");
        let missing = dir.join("missing.ini");
        set_controls_value_at(&missing, "keyboard_driving", "1").expect("made");
        let made = std::fs::read_to_string(&missing).unwrap_or_default();
        let refused = set_controls_value_at(&dir.join("folder.ini"), "keyboard_driving", "1");
        let still_a_folder = dir.join("folder.ini").is_dir();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(made, "keyboard_driving = 1\r\n");
        assert!(refused.is_err());
        assert!(still_a_folder);
    }

    /// Alt+Enter keeps the mode it switched to in the menu's file, the way
    /// the menu's row does: borderless written, windowed (the default) taken
    /// out, and a switch to what is already kept writes nothing.
    #[test]
    fn alt_enter_keeps_the_display_mode_for_the_next_start() {
        if fixed(STARTS.iter().position(|o| o.key == "display_mode").expect("display_mode")) {
            return; // LARP_DISPLAY_MODE set where the tests run: the option is fixed
        }
        let dir = std::env::temp_dir().join(format!("larp-extra-alt-enter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let mut s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(),
            store: super::super::store::Store::default(),
            manager: None,
            live: false,
            applied: false,
        };
        let kept = |s: &State| store::value(s, "display_mode");
        alt_enter_switched(&mut s, true);
        let after_on = kept(&s);
        let file_on = std::fs::read_to_string(dir.join("menu_style.ini")).unwrap_or_default();
        alt_enter_switched(&mut s, true);
        let after_again = kept(&s);
        alt_enter_switched(&mut s, false);
        let after_off = kept(&s);
        let file_off = std::fs::read_to_string(dir.join("menu_style.ini")).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(after_on.as_deref(), Some("borderless"));
        assert!(file_on.contains("display_mode = borderless"), "{file_on:?}");
        assert_eq!(after_again.as_deref(), Some("borderless"));
        assert_eq!(after_off, None);
        assert!(!file_off.contains("display_mode"), "{file_off:?}");
    }

    #[test]
    fn every_start_option_has_a_default_first_and_distinct_values() {
        for o in STARTS {
            let mut seen: Vec<&str> = Vec::new();
            for (v, _) in o.values {
                assert!(!seen.contains(v), "{}: {v} twice", o.key);
                seen.push(v);
            }
        }
    }
}
