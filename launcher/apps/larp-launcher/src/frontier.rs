//! Pure Frontier & v0.7.0 `lmb.toml` environment projection, smart guardrails,
//! resolution clamping, and dynamic cache path management. Never mutates owner files.
mod pipeline;
mod v06;
use super::*;
use larp_settings::{
    Value,
    conflicts::solve_mode,
    legacy::{self, Legacy},
    lmb_config::LmbConfig,
    resolve::{Layers, resolve},
    store::Ini,
};
pub use pipeline::{
    effective_pipeline, override_for, pipeline_features, pipeline_intent, system_caps,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

pub const RESOLUTION_WHITELIST: &[&str] = &[
    "1280x720",
    "1664x936",
    "1920x1080",
    "1920x1200",
    "2560x1080",
    "2560x1440",
    "2560x1600",
    "3440x1440",
    "3840x1600",
    "3840x2160",
    "5120x1440",
    "5120x2160",
];

pub const HEATWAVE_PIPELINES: [&str; 3] =
    ["0ae87df57872cddb", "a9f81cb27f8acf70", "731a39171b568298"];

#[derive(Default)]
pub struct Host {
    pub logical: usize,
    pub intel_hybrid: bool,
    pub p_cores: usize,
    pub p_lps: usize,
    pub lpe_cores: usize,
    pub ram: u64,
    pub free: Option<u64>,
    pub gpu: discover::Hardware,
    pub inherited: Map<String>,
    pub local: Option<PathBuf>,
    pub series_s: bool,
    pub unlocked: bool,
}
impl Host {
    fn environment() -> Self {
        Self {
            local: std::env::var_os("LOCALAPPDATA").map(PathBuf::from),
            inherited: std::env::vars_os()
                .filter_map(|(k, v)| {
                    let k = k.to_str()?.to_ascii_uppercase();
                    if !k.starts_with("LARP_")
                        && k != "MIMALLOC_PURGE_DELAY"
                        && k != crate::large_pages::ENV_MIMALLOC_LARGE_PAGES
                    {
                        return None;
                    }
                    Some((k, v.into_string().ok()?))
                })
                .collect(),
            ..Default::default()
        }
    }
    pub fn probe(root: &Path, series_s: bool, gpu: discover::Hardware) -> Self {
        let topo = hybrid_topology_probe();
        Self {
            logical: std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(0),
            intel_hybrid: topo.intel_hybrid,
            p_cores: topo.p_cores,
            p_lps: topo.p_lps,
            lpe_cores: topo.lpe_cores,
            ram: gpu.ram_mib,
            free: fs2::available_space(root).ok().map(|b| b >> 30),
            gpu,
            series_s,
            unlocked: root.join("bin/dlss-unlocked").is_dir(),
            ..Self::environment()
        }
    }
}

fn intel_identifier(id: &str) -> bool {
    static INTEL: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?i)\bGenuineIntel$").unwrap());
    INTEL.is_match(id)
}

fn mixed_classes(classes: &[u8]) -> bool {
    classes.windows(2).any(|pair| pair[0] != pair[1])
}

pub(crate) fn intel_hybrid() -> bool {
    std::env::var("PROCESSOR_IDENTIFIER").is_ok_and(|id| intel_identifier(&id))
        && mixed_classes(&efficiency_classes())
}

#[cfg(any(windows, test))]
fn parse_classes(mut bytes: &[u8]) -> Vec<u8> {
    let mut classes = Vec::new();
    while !bytes.is_empty() {
        if bytes.len() <= 9 || bytes[..4] != [0; 4] {
            return Vec::new();
        }
        let size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        if size <= 9 || size > bytes.len() {
            return Vec::new();
        }
        classes.push(bytes[9]);
        bytes = &bytes[size..];
    }
    classes
}

#[cfg(not(windows))]
fn efficiency_classes() -> Vec<u8> {
    Vec::new()
}
#[cfg(windows)]
fn efficiency_classes() -> Vec<u8> {
    use windows::Win32::System::SystemInformation::*;
    unsafe {
        let mut n = 0;
        let _ = GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut n);
        if n == 0 || n > 1 << 20 {
            return Vec::new();
        }
        let mut data = vec![0u64; (n as usize).div_ceil(8)];
        if GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            Some(data.as_mut_ptr().cast()),
            &mut n,
        )
        .is_err()
            || n as usize > size_of_val(data.as_slice())
        {
            return Vec::new();
        }
        parse_classes(std::slice::from_raw_parts(
            data.as_ptr().cast::<u8>(),
            n as usize,
        ))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HybridProbe {
    pub intel_hybrid: bool,
    pub p_cores: usize,
    pub p_lps: usize,
    pub lpe_cores: usize,
}

#[cfg(any(windows, test))]
fn classify_hybrid_cores(cores: &[(u8, u64)], l3_masks: &[u64]) -> HybridProbe {
    let classes: Vec<u8> = cores.iter().map(|&(c, _)| c).collect();
    if !mixed_classes(&classes) {
        return HybridProbe::default();
    }
    let max_class = classes.into_iter().max().unwrap_or(0);
    let mut p_cores = 0usize;
    let mut p_lps = 0usize;
    let mut p_mask = 0u64;
    for &(class, mask) in cores {
        if class == max_class {
            p_cores += 1;
            p_lps += mask.count_ones() as usize;
            p_mask |= mask;
        }
    }
    let p_l3_mask = l3_masks
        .iter()
        .copied()
        .filter(|&m| (m & p_mask) != 0)
        .fold(0u64, |acc, m| acc | m);
    let lpe_cores = if p_l3_mask == 0 {
        0
    } else {
        cores
            .iter()
            .filter(|&&(class, mask)| class < max_class && mask != 0 && (mask & p_l3_mask) == 0)
            .count()
    };
    HybridProbe {
        intel_hybrid: true,
        p_cores,
        p_lps,
        lpe_cores,
    }
}

#[cfg(not(windows))]
fn hybrid_topology_probe() -> HybridProbe {
    HybridProbe::default()
}

#[cfg(windows)]
fn hybrid_topology_probe() -> HybridProbe {
    use windows::Win32::System::SystemInformation::*;
    if !std::env::var("PROCESSOR_IDENTIFIER").is_ok_and(|id| intel_identifier(&id)) {
        return HybridProbe::default();
    }
    let query = |rel: LOGICAL_PROCESSOR_RELATIONSHIP| -> Vec<u8> {
        unsafe {
            let mut n = 0;
            let _ = GetLogicalProcessorInformationEx(rel, None, &mut n);
            if n == 0 || n > 1 << 20 {
                return Vec::new();
            }
            let mut data = vec![0u64; (n as usize).div_ceil(8)];
            if GetLogicalProcessorInformationEx(rel, Some(data.as_mut_ptr().cast()), &mut n)
                .is_err()
            {
                return Vec::new();
            }
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), n as usize).to_vec()
        }
    };
    let core_bytes = query(RelationProcessorCore);
    let mut cores = Vec::new();
    let mut b = core_bytes.as_slice();
    while b.len() >= 48 {
        let rel = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let size = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        if rel != 0 || size < 48 || size > b.len() {
            break;
        }
        let eff_class = b[9];
        let group_count = u16::from_le_bytes(b[30..32].try_into().unwrap()) as usize;
        let mut mask = 0u64;
        if group_count >= 1 && size >= 48 {
            let group = u16::from_le_bytes(b[40..42].try_into().unwrap());
            if group == 0 {
                mask = u64::from_le_bytes(b[32..40].try_into().unwrap());
            }
        }
        cores.push((eff_class, mask));
        b = &b[size..];
    }
    let cache_bytes = query(RelationCache);
    let mut l3_masks = Vec::new();
    let mut cb = cache_bytes.as_slice();
    while cb.len() >= 56 {
        let rel = u32::from_le_bytes(cb[0..4].try_into().unwrap());
        let size = u32::from_le_bytes(cb[4..8].try_into().unwrap()) as usize;
        if rel != 2 || size < 56 || size > cb.len() {
            break;
        }
        let level = cb[8];
        if level == 3 {
            let group = u16::from_le_bytes(cb[48..50].try_into().unwrap());
            if group == 0 {
                let mask = u64::from_le_bytes(cb[40..48].try_into().unwrap());
                if mask != 0 {
                    l3_masks.push(mask);
                }
            }
        }
        cb = &cb[size..];
    }
    let probe = classify_hybrid_cores(&cores, &l3_masks);
    if probe.intel_hybrid {
        probe
    } else {
        HybridProbe {
            intel_hybrid: intel_hybrid(),
            ..Default::default()
        }
    }
}

pub(crate) fn launch_options(ini: &Ini) -> Map<String> {
    let mut options = ini.values("");
    let mut effective = "fast";
    let mut declared = "";
    for line in ini.text().split(['\n', '\r']) {
        if let Some((key, value)) = line.split([';', '#']).next().unwrap().split_once('=')
            && key.trim().eq_ignore_ascii_case("cpu_cores")
        {
            declared = value.trim();
            if ["title", "free", "no-lpe", "fast"]
                .iter()
                .any(|v| declared.eq_ignore_ascii_case(v))
            {
                effective = declared;
            }
        }
    }
    let cores = if effective.eq_ignore_ascii_case("fast") {
        declared
    } else {
        effective
    };
    if !cores.is_empty() || options.contains_key("cpu_cores") {
        options.insert("cpu_cores".into(), cores.to_ascii_lowercase());
    }
    options
}

pub(crate) fn core_placement(
    opt: &Map<String>,
    env: &Map<String>,
    out: &mut Map<String>,
    hybrid: bool,
) {
    core_placement_with_lpe(opt, env, out, hybrid, 0);
}

pub(crate) fn core_placement_with_lpe(
    opt: &Map<String>,
    env: &Map<String>,
    out: &mut Map<String>,
    hybrid: bool,
    lpe_cores: usize,
) {
    const KEY: &str = "LARP_CORES";
    if env.contains_key(KEY) {
        return;
    }
    let raw = opt.get("cpu_cores").map_or("", |v| v.trim());
    match raw.to_ascii_lowercase().as_str() {
        value @ ("title" | "free" | "no-lpe") => {
            out.insert(KEY.into(), value.into());
        }
        "" | "default" | "fast" if hybrid && lpe_cores == 0 => {
            out.entry(KEY.into()).or_insert_with(|| "free".into());
        }
        _ => {}
    }
}

pub const LOW_RAM: [(&str, &str); 8] = [
    ("LARP_PREWARM_TIER", "essential"),
    ("LARP_KEEP_DRAWN_PIPELINES", "1"),
    ("LARP_KEEP_LASTING_PIPELINES", "0"),
    ("LARP_SHED_DXIL", "1"),
    ("LARP_INFLATE_CACHE_MB", "0"),
    ("LARP_TEX_UPLOAD_BOUND_MB", "64"),
    ("LARP_COPY_SLABS_MB", "64"),
    ("LARP_WC_KEEP", "16"),
];
pub const MEMORY_VARS: [&str; 9] = [
    "LARP_PREWARM_TIER",
    "LARP_KEEP_DRAWN_PIPELINES",
    "LARP_KEEP_LASTING_PIPELINES",
    "LARP_SHED_DXIL",
    "LARP_INFLATE_CACHE_MB",
    "LARP_TEX_UPLOAD_BOUND_MB",
    "LARP_COPY_SLABS_MB",
    "LARP_WC_KEEP",
    "MIMALLOC_PURGE_DELAY",
];
pub fn memory_summary(low_ram: bool, vars: &Map<String>) -> String {
    let values = MEMORY_VARS
        .iter()
        .map(|k| {
            let v = vars
                .get(*k)
                .filter(|v| !v.is_empty())
                .map_or("engine default", String::as_str);
            format!("{k}={v}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "memory mode: {} ({values})",
        if low_ram { "Low RAM" } else { "Auto" }
    )
}

/// Parse legacy `env.ini` stripping `#` and `;` comments outside quotes and outer quotes.
pub fn overrides(ini: &Ini) -> Map<String> {
    crate::migrate::parse_legacy_env_ini(ini.text())
}

pub fn env_file(root: &Path) -> Result<Map<String>> {
    let p = root.join("env.ini");
    clean(&p)?;
    if !p.try_exists()? {
        return Ok(Map::new());
    }
    Ok(overrides(&Ini::decode(&read(&p, 4 << 20)?)?))
}

fn workers(h: &Host, auto: &str) -> usize {
    if auto == "off" {
        8
    } else if h.intel_hybrid && h.p_cores > 0 {
        // Size from P-cores / P-LPs so 6P hybrids (12600K/13600K/14600KF/185H/285H)
        // and 8P no-HT Arrow Lake (265K/275HX/285K) avoid E-core / LP-E barrier stragglers.
        if h.p_cores <= 6 {
            5
        } else if h.p_cores >= 10 || (h.p_cores >= 8 && h.p_lps >= 16) {
            8
        } else {
            6
        }
    } else {
        match h.logical {
            0..=12 => 5,
            13..=15 => 6,
            _ => 8,
        }
    }
}

/// `rr_mode = default` follows `upscaler_mode` in the engine; never force `balanced` (#147).
pub fn needs_rr_default(_upscaler: &str, _game: &Map<String>) -> bool {
    false
}

pub fn parse_resolution(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.trim().split_once(['x', 'X'])?;
    let w = w.parse::<u32>().ok()?;
    let h = h.parse::<u32>().ok()?;
    (w > 0 && h > 0).then_some((w, h))
}

pub fn is_ultrawide(res: &str) -> bool {
    parse_resolution(res).is_some_and(|(w, h)| w * 9 > h * 16)
}

pub fn is_16_10(res: &str) -> bool {
    parse_resolution(res).is_some_and(|(w, h)| w * 10 == h * 16)
}

/// Clamp `match_monitor` (or explicit resolution on Series S) to a supported mode
/// matching engine `crates/larp-gpu/src/monitor.rs` (commit `81990ae`):
/// - On Series X (`!series_s`), native 16:10 outputs `1920x1200` and `2560x1600` pass through
///   unchanged; unsupported 16:10 sizes (`2880x1800 -> 2560x1440`, `3840x2400 -> 3840x2160`)
///   clamp to the largest inscribed 16:9 standard mode.
/// - On `series_s`, 16:10 and ultrawide (`w * 9 > h * 16`) clamp to the largest inscribed 16:9
///   standard mode at or below `2560x1440`.
/// - Panels a few pixels off 16:9 (`1366x768`, `1360x768`) clamp the same way on either console.
pub fn clamp_match_monitor(screen: &str, series_s: bool) -> String {
    let Some((w, h)) = parse_resolution(screen) else {
        return screen.trim().to_string();
    };
    const STANDARD_16_9: [(u32, u32, &str); 5] = [
        (3840, 2160, "3840x2160"),
        (2560, 1440, "2560x1440"),
        (1920, 1080, "1920x1080"),
        (1664, 936, "1664x936"),
        (1280, 720, "1280x720"),
    ];
    let is_16_10_mode = u64::from(w) * 10 == u64::from(h) * 16;
    let is_native_16_10 = matches!((w, h), (1920, 1200) | (2560, 1600));
    if !series_s && is_native_16_10 {
        return format!("{w}x{h}");
    }
    let (wide, tall) = (u64::from(w) * 9, u64::from(h) * 16);
    let is_uw = wide > tall;
    let nearly_16_9 = wide != tall && wide.abs_diff(tall) * 100 < tall;
    if is_16_10_mode || nearly_16_9 || (series_s && is_uw) {
        let cap_w = if series_s && is_uw { w.min(2560) } else { w };
        let cap_h = if series_s && is_uw { h.min(1440) } else { h };
        if let Some(&(_, _, mode)) = STANDARD_16_9
            .iter()
            .find(|&&(mw, mh, _)| mw <= cap_w && mh <= cap_h)
        {
            return mode.to_string();
        }
        return "1280x720".to_string();
    }
    format!("{w}x{h}")
}

/// The configured resolution after applying the monitor and console constraints.
pub fn effective_resolution(cfg: &LmbConfig, hw: &discover::Hardware) -> Option<String> {
    let screen = hw.selected_resolution(&cfg.display.monitor);
    display_resolution(
        &cfg.display.resolution,
        screen.as_deref(),
        cfg.effective_console() == "series-s",
    )
}

fn display_resolution(choice: &str, screen: Option<&str>, series_s: bool) -> Option<String> {
    match choice {
        "monitor" | "match_monitor" => screen.map(|s| clamp_match_monitor(s, series_s)),
        "default" | "" => None,
        res if series_s && (is_ultrawide(res) || is_16_10(res)) => {
            Some(clamp_match_monitor(res, true))
        }
        res => Some(res.into()),
    }
}

fn resolution(
    choice: &str,
    screen: Option<&str>,
    series_s: bool,
) -> (Option<String>, Option<String>) {
    let clamped = display_resolution(choice, screen, series_s);
    let listed = matches!(
        clamped.as_deref(),
        Some("3840x2160" | "2560x1440" | "1920x1080" | "1664x936" | "1280x720")
    );
    if listed {
        (None, clamped)
    } else if series_s {
        (None, None)
    } else {
        (clamped, None)
    }
}

pub(crate) fn game_seeds(
    choice: &str,
    screen: Option<&str>,
    game: &Map<String>,
    vars: &Map<String>,
) -> Map<String> {
    let mut seeds = Map::new();
    if let (_, Some(size)) = resolution(choice, screen, false)
        && game
            .get("resolution")
            .is_none_or(|v| v.trim().is_empty() || v.trim().eq_ignore_ascii_case("default"))
    {
        seeds.insert("resolution".into(), size);
    }
    let upscaler = vars
        .get("LARP_UPSCALER")
        .filter(|s| !s.trim().is_empty())
        .or_else(|| game.get("upscaler"));
    if upscaler.is_some_and(|v| needs_rr_default(v, game)) {
        seeds.insert("rr_mode".into(), "balanced".into());
    }
    seeds
}

pub fn xess_ready(root: &Path) -> bool {
    ["libxess_fg.dll", "libxell.dll"]
        .iter()
        .all(|name| root.join("bin/xess").join(name).is_file())
}

pub fn streamline_ready(root: &Path) -> bool {
    v06::streamline(root, &Map::new())
}

pub fn dlss_nr_ready(root: &Path, build: &str, hw: &discover::Hardware) -> bool {
    v06::find_dlss_nr_dir(root, build, hw).is_some()
}

pub fn custom_rate(v: &str) -> bool {
    v.bytes().all(|b| b.is_ascii_digit()) && v.parse::<u16>().is_ok_and(|n| (1..=1000).contains(&n))
}

pub(crate) fn legacy_nr_fraction(raw: &str) -> Option<f32> {
    let raw = raw.trim();
    let value: f32 = raw.trim_end_matches('%').parse().ok()?;
    if !(0.0..=100.0).contains(&value) {
        return None;
    }
    Some(if value > 1.0 || raw.ends_with('%') {
        value / 100.0
    } else {
        value
    })
}

pub fn validated(l: &Legacy, opt: &Map<String>) -> Result<Map<String>> {
    let mut o = Map::new();
    for (k, [default, pattern]) in &l.plan.options {
        let mut v = default.clone();
        if let Some(raw) = opt.get(k) {
            let mut raw = raw.to_ascii_lowercase();
            if matches!(
                k.as_str(),
                "dlss_nr_intensity" | "dlss_nr_structure" | "dlss_nr_tone" | "dlss_nr_skin"
            ) && let Some(fraction) = legacy_nr_fraction(&raw)
            {
                raw = fraction.to_string();
            }
            if regex::Regex::new(pattern)
                .with_context(|| format!("option {k}"))?
                .is_match(&raw)
            {
                v = raw
            }
        }
        o.insert(k.clone(), v);
    }
    Ok(o)
}

fn warp_backend<'a>(o: &'a Map<String>, opt: &Map<String>) -> &'a str {
    if o["frame_warp"] == "on" {
        "native"
    } else if opt.contains_key("frame_warp") {
        "off"
    } else if o["reflex2"] == "on" {
        "native"
    } else {
        &o["reflex2"]
    }
}

fn live_xess(xess: bool, warp: &str, env: &Map<String>) -> bool {
    xess && env.get("LARP_XESS_FG").map_or_else(
        || {
            !env.get("LARP_FRAME_WARP")
                .map_or_else(|| warp != "off", |v| v06::warp_enabled(v))
        },
        |v| matches!(v.trim(), "2" | "3" | "4"),
    )
}

/// Populate all hardware, install, display, and runtime facts for conflict solving & UI inspection.
pub fn build_facts(
    root: &Path,
    gpu: &discover::Hardware,
    monitor_sel: &str,
    xefg: bool,
    mfg_verified: bool,
    mfg_installed: bool,
) -> Map<Value> {
    let mut facts = Map::new();
    let is_rtx50 = v06::rtx50(gpu);
    let vendor = gpu.vendor_name();
    let arch = gpu.arch_name();
    let vram = gpu.dedicated_mib.unwrap_or(0) as u64;
    let sr_dir = root.join("bin/shader-replace");
    let sr_installed = holds_dxil(&sr_dir);
    let sl_installed = streamline_ready(root);
    let xess_installed = xess_ready(root);
    let dlss_nr_installed = dlss_nr_ready(root, "auto", gpu);
    let hdr_capable = gpu.selected_hdr_capable(monitor_sel).unwrap_or(false);

    facts.insert("rtx50".into(), is_rtx50.into());
    facts.insert("unlock_verified".into(), mfg_verified.into());
    facts.insert("xefg".into(), xefg.into());
    if let Some(hz) = gpu.selected_refresh(monitor_sel) {
        facts.insert("hz".into(), hz.into());
    }
    facts.insert("vram_mib".into(), vram.into());
    facts.insert("gpu_vendor".into(), vendor.into());
    facts.insert("gpu_arch".into(), arch.into());
    if let Some(drv) = &gpu.driver_version {
        facts.insert("driver_version".into(), drv.clone().into());
    }
    facts.insert("streamline_installed".into(), sl_installed.into());
    facts.insert("xess_installed".into(), xess_installed.into());
    facts.insert("dlss_nr_installed".into(), dlss_nr_installed.into());
    facts.insert("mfg_unlocker_installed".into(), mfg_installed.into());
    facts.insert("shader_replace_installed".into(), sr_installed.into());
    facts.insert("hdr_capable".into(), hdr_capable.into());
    facts.insert("ram_mib".into(), gpu.ram_mib.into());
    if let Some(pf) = gpu.pagefile_mib {
        facts.insert("pagefile_mib".into(), pf.into());
    }
    if let Some(hags) = gpu.hags_enabled {
        facts.insert("hags_enabled".into(), hags.into());
    }
    facts
}

fn facts(
    root: &Path,
    gpu: &discover::Hardware,
    monitor_sel: &str,
    xefg: bool,
    mfg: &v06::Mfg,
) -> Map<Value> {
    build_facts(root, gpu, monitor_sel, xefg, mfg.verified, mfg.installed)
}

fn is_skodar_selected(game: &Map<String>, env: &Map<String>) -> bool {
    env.get("LARP_FRAME_GENERATOR")
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .or_else(|| game.get("frame_generator").map(String::as_str))
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("skodar"))
}

pub fn preview(
    root: &Path,
    l: &Legacy,
    opt: &Map<String>,
    game: &Map<String>,
    env: &Map<String>,
    gpu: &discover::Hardware,
) -> Result<(larp_settings::conflicts::Preview, Option<&'static str>)> {
    let o = validated(l, opt)?;
    let skodar = is_skodar_selected(game, env);
    let warp_on = warp_backend(&o, opt) != "off"
        || env
            .get("LARP_FRAME_WARP")
            .is_some_and(|v| v06::warp_enabled(v));
    let mfg = v06::Mfg::detect_with_context(
        root,
        &o["mfg_unlocker"],
        env,
        &Host {
            gpu: gpu.clone(),
            ..Host::environment()
        },
        skodar,
        warp_on,
    );
    let xess = o["xess_fg"] != "off" && xess_ready(root);
    let monitor_sel = opt.get("monitor").map(String::as_str).unwrap_or("primary");
    let facts = facts(
        root,
        gpu,
        monitor_sel,
        live_xess(xess, warp_backend(&o, opt), env),
        &mfg,
    );
    let (preview, _) = solve(l, &o, game, env, &facts)?;
    let notice = if preview.findings.iter().any(|id| id == "fg.unlock") {
        Some(if facts["rtx50"] == true {
            "RTX 50 cards have built-in multi frame generation. Turn off MFG Unlocker."
        } else {
            "MFG Unlocker needs an installed DLL. Check the path or turn it off."
        })
    } else if mfg.dual {
        Some(v06::DUAL_WARNING)
    } else {
        None
    };
    Ok((preview, notice))
}

fn solve(
    l: &Legacy,
    o: &Map<String>,
    game: &Map<String>,
    env: &Map<String>,
    facts: &Map<Value>,
) -> Result<(larp_settings::conflicts::Preview, Vec<String>)> {
    let mut warnings = vec![];
    let mut layers = Layers::default();
    for s in &l.catalog.settings {
        let source = if s.owner == "game" { game } else { o };
        if let Some(v) = source.get(&s.key) {
            let v = Value::String(v.to_ascii_lowercase());
            if s.domain.accepts(&v) {
                layers.owner.insert(s.key.clone(), v);
            } else if s.key == "frame_rate" {
                ensure!(custom_rate(v.as_str().unwrap()), "invalid frame_rate")
            }
        }
        if let Some(v) = s.env.as_ref().and_then(|k| env.get(k)) {
            let saved = match (s.key.as_str(), v.as_str()) {
                ("streamline", "native") => "off",
                ("streamline", "streamline") => "on",
                (_, "1") if s.codec == "one_zero" => "on",
                (_, "0") if s.codec == "one_zero" => "off",
                _ => v,
            };
            let val = Value::String(saved.to_ascii_lowercase());
            if s.domain.accepts(&val) {
                layers.env_ini.insert(s.key.clone(), val);
            }
        }
    }
    // Filter extended v0.7 metadata facts to those declared in the catalog schema
    // before passing into the strict v0.6 conflict resolver.
    let catalog_facts: Map<Value> = facts
        .iter()
        .filter(|(k, _)| l.catalog.facts.contains_key(*k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    // Note: Do NOT suppress `fg.warp` by forcibly overwriting `streamline = off` before solve()!
    // Expose the real conflict whenever Frame Warp + Streamline/FG is active.
    let resolved = resolve(&l.catalog, &layers, &catalog_facts)?;
    let mut rules = l.rules.clone();
    if !catalog_facts.contains_key("supported") && !catalog_facts.contains_key("max_multiplier") {
        rules.rules.retain(|r| r.id != "fg.hardware");
        if matches!(
            resolved.effective["frame_generation"].as_str(),
            Some("2x" | "3x" | "4x" | "5x" | "6x")
        ) {
            warnings.push("fg.hardware unknown".into())
        }
    }
    let preview = solve_mode(
        &l.catalog,
        &rules,
        &resolved.effective,
        &catalog_facts,
        &resolved.pins,
        true,
    )?;
    Ok((preview, warnings))
}

pub(crate) const SHADER_REPLACE: &str = "LARP_SHADER_REPLACE";

pub(crate) fn shader_overrides(
    root: &Path,
    options: &Map<String>,
    env: &Map<String>,
    out: &mut Map<String>,
    warnings: &mut Vec<String>,
) -> Result<()> {
    if env.contains_key(SHADER_REPLACE) || out.contains_key(SHADER_REPLACE) {
        return Ok(());
    }
    let alt = options
        .get("shadow_forms")
        .is_some_and(|v| v.eq_ignore_ascii_case("alt"));
    let mode = options
        .get("shader_replace")
        .map(|v| v.trim().to_ascii_lowercase());
    let mut value = String::from("off");
    if alt {
        let candidate = inside(root, Path::new("bin/shader-replace-alt"))?;
        if candidate.is_dir() {
            value = candidate.to_string_lossy().into_owned();
        } else {
            warnings.push(format!(
                "shadow_forms = alt: no {}; translated shaders are used",
                candidate.display()
            ));
        }
    } else if mode.as_deref() != Some("off") {
        let candidate = inside(root, Path::new("bin/shader-replace"))?;
        let usable = if mode.as_deref() == Some("on") {
            candidate.is_dir()
        } else {
            holds_dxil(&candidate)
        };
        if usable {
            value = candidate.to_string_lossy().into_owned();
        }
    }
    out.insert(SHADER_REPLACE.into(), value);
    Ok(())
}

pub(crate) fn holds_dxil(folder: &Path) -> bool {
    fs::read_dir(folder).is_ok_and(|entries| {
        entries.flatten().any(|e| {
            e.file_type().is_ok_and(|t| t.is_file())
                && e.path()
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("dxil"))
        })
    })
}

// ---------------------------------------------------------------------------
// Smart Guardrails & Auto-Fix API (v0.7.0 `lmb.toml`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardrailSeverity {
    Info,
    Warning,
    Conflict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuardrailFixAction {
    Pipeline(larp_settings_core::pipeline::FixPatch),
    SetMovies(String),
    SetShaderReplace(String),
    DisableTreeTessellation,
    DisableRtGiUltra,
    ModConflictFix(crate::mods::ConflictFix),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardrailFix {
    pub label: String,
    pub action: GuardrailFixAction,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Guardrail {
    pub id: String,
    pub severity: GuardrailSeverity,
    pub title: String,
    pub detail: String,
    pub fixes: Vec<GuardrailFix>,
}

pub fn apply_guardrail_fix(cfg: &mut LmbConfig, action: &GuardrailFixAction) {
    match action {
        GuardrailFixAction::Pipeline(patch) => pipeline::apply_pipeline_fix(cfg, *patch),
        GuardrailFixAction::SetMovies(v) => {
            cfg.graphics.movies = v.clone();
        }
        GuardrailFixAction::SetShaderReplace(v) => {
            cfg.graphics.shader_replace = v.clone();
        }
        GuardrailFixAction::DisableTreeTessellation => {
            cfg.graphics.tree_tessellation_enabled = false;
        }
        GuardrailFixAction::DisableRtGiUltra => {
            cfg.graphics.rt_gi_ultra = false;
        }
        GuardrailFixAction::ModConflictFix(_) => {}
    }
}

/// Apply either a config guardrail fix or a filesystem-backed mod conflict auto-fix.
pub fn apply_guardrail_fix_with_root(
    root: &Path,
    cfg: &mut LmbConfig,
    action: &GuardrailFixAction,
    approved_deletion: Option<&Path>,
) -> Result<Option<String>> {
    match action {
        GuardrailFixAction::ModConflictFix(fix) => {
            let synthetic = crate::mods::ModConflict {
                id: String::new(),
                kind: crate::mods::ConflictKind::DualCopy,
                severity: crate::mods::ConflictSeverity::Warning,
                title: String::new(),
                detail: String::new(),
                fix_label: None,
                fix: Some(fix.clone()),
                related_mod_id: None,
            };
            let note = crate::mods::inventory::resolve_conflict(root, &synthetic, approved_deletion)?;
            Ok(Some(note))
        }
        other => {
            apply_guardrail_fix(cfg, other);
            Ok(None)
        }
    }
}

/// Check the shared engine pipeline and launcher-specific installation issues.
pub fn evaluate_guardrails(
    root: &Path,
    cfg: &LmbConfig,
    hw: &discover::Hardware,
) -> Vec<Guardrail> {
    guardrails_for_pipeline(root, cfg, hw, &effective_pipeline(root, cfg, hw))
}

pub fn guardrails_for_pipeline(
    root: &Path,
    cfg: &LmbConfig,
    hw: &discover::Hardware,
    effective: &larp_settings_core::pipeline::EffectivePipeline,
) -> Vec<Guardrail> {
    let mut out = pipeline::pipeline_guardrails(effective, cfg);

    if cfg.graphics.rt_gi_ultra
        && let Some(vram) = hw.dedicated_mib.filter(|vram| *vram < 12288)
    {
        out.push(Guardrail {
            id: "rt_gi_ultra".into(),
            severity: GuardrailSeverity::Warning,
            title: "Ultra RT GI may exceed GPU VRAM".into(),
            detail: format!("Detected {vram} MiB VRAM. Ultra RT GI can add significant VRAM use."),
            fixes: vec![GuardrailFix {
                label: "Turn off Ultra RT GI".into(),
                action: GuardrailFixAction::DisableRtGiUltra,
            }],
        });
    }

    // movies = off warning (breaks in-game TVs)
    if cfg.graphics.movies == "off" {
        out.push(Guardrail {
            id: "movies.off".into(),
            severity: GuardrailSeverity::Warning,
            title: "Movies = Off breaks in-game TVs".into(),
            detail: "Turning off all movies causes black or silent in-game television screens. Use 'intro' to skip only startup logos.".into(),
            fixes: vec![GuardrailFix {
                label: "Set Movies to Skip Intro Only".into(),
                action: GuardrailFixAction::SetMovies("intro".into()),
            }],
        });
    }

    // 6. shader_replace = on with missing/empty bin/shader-replace
    if cfg.graphics.shader_replace == "on" && !holds_dxil(&root.join("bin/shader-replace")) {
        out.push(Guardrail {
            id: "shader_replace.missing".into(),
            severity: GuardrailSeverity::Warning,
            title: "Shader Replace is On but bin/shader-replace is empty or missing".into(),
            detail: "No .dxil files were found in bin/shader-replace. Switch to Auto to use translated shaders cleanly.".into(),
            fixes: vec![GuardrailFix {
                label: "Set Shader Replace to Auto".into(),
                action: GuardrailFixAction::SetShaderReplace("auto".into()),
            }],
        });
    }

    // Stale overlay DLL warnings when mfg_unlocker = off
    if cfg.graphics.mfg_unlocker.trim().eq_ignore_ascii_case("off") {
        let stale_mfg = ["bin/mfg/MFGUnlocker.dll", "bin/mfg/winmm.dll"]
            .into_iter()
            .find(|rel| root.join(rel).is_file());
        if let Some(rel) = stale_mfg {
            out.push(Guardrail {
                id: "overlay.stale_mfg_unlocker".into(),
                severity: GuardrailSeverity::Warning,
                title: format!("Stale {rel} found while MFG Unlocker is Off"),
                detail: format!("{rel} is still present in the install folder and can still load even though mfg_unlocker = off. Remove or disable it if you extracted over an older release."),
                fixes: vec![],
            });
        }
        if root.join("bin/dxgi.dll").is_file() {
            out.push(Guardrail {
                id: "overlay.stale_dxgi_proxy".into(),
                severity: GuardrailSeverity::Warning,
                title: "Stale bin/dxgi.dll proxy found while MFG Unlocker is Off".into(),
                detail: "bin/dxgi.dll is still present in the install folder (possible leftover from an older overlay install). Remove it if you did not intentionally install a DXGI proxy.".into(),
                fixes: vec![],
            });
        }
    }

    // Warn when a fresh env.ini is dropped beside an existing lmb.toml
    if root.join("lmb.toml").is_file() && root.join("env.ini").is_file() {
        out.push(Guardrail {
            id: "config.ignored_env_ini".into(),
            severity: GuardrailSeverity::Warning,
            title: "env.ini is ignored once lmb.toml exists".into(),
            detail: crate::migrate::IGNORED_ENV_INI_WARNING.into(),
            fixes: vec![],
        });
    }

    // 8. tree_tessellation_enabled carryover warning
    if cfg.graphics.tree_tessellation_enabled {
        out.push(Guardrail {
            id: "graphics.tree_tessellation".into(),
            severity: GuardrailSeverity::Warning,
            title: "Tree Tessellation is enabled".into(),
            detail: "Tree Tessellation causes severe GPU overhead on foliage and is disabled by default in v0.7.0.".into(),
            fixes: vec![GuardrailFix {
                label: "Disable Tree Tessellation".into(),
                action: GuardrailFixAction::DisableTreeTessellation,
            }],
        });
    }

    // 10. Live mod & proxy conflict guardrails
    if !cfg.mods.clean_launch {
        let mod_inv = crate::mods::inventory::scan(root, cfg, None);
        for c in mod_inv.conflicts {
            if matches!(
                c.kind,
                crate::mods::ConflictKind::ViseMnkCollision
                    | crate::mods::ConflictKind::ExternalViceHook
                    | crate::mods::ConflictKind::DuplicatePlugin
                    | crate::mods::ConflictKind::ProxySlotConflict
                    | crate::mods::ConflictKind::ForeignXinput
                    | crate::mods::ConflictKind::DualCopy
            ) {
                let severity = match c.severity {
                    crate::mods::ConflictSeverity::Error => GuardrailSeverity::Conflict,
                    crate::mods::ConflictSeverity::Warning => GuardrailSeverity::Warning,
                    crate::mods::ConflictSeverity::Info => GuardrailSeverity::Info,
                };
                let fixes = match (c.fix_label, c.fix) {
                    (Some(label), Some(fix)) => vec![GuardrailFix {
                        label,
                        action: GuardrailFixAction::ModConflictFix(fix),
                    }],
                    _ => Vec::new(),
                };
                out.push(Guardrail {
                    id: c.id,
                    severity,
                    title: c.title,
                    detail: c.detail,
                    fixes,
                });
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Dynamic Cache Path Resolution, Migration, Clear & Move
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheDirSource {
    Override(PathBuf),
    Cleared(PathBuf),
    Metadata(PathBuf),
    Inherited(PathBuf),
    Managed(PathBuf),
}

impl CacheDirSource {
    pub fn display_path(&self) -> &Path {
        match self {
            Self::Override(p)
            | Self::Cleared(p)
            | Self::Metadata(p)
            | Self::Inherited(p)
            | Self::Managed(p) => p,
        }
    }

    pub fn child_env_path(&self) -> Option<&Path> {
        match self {
            Self::Cleared(_) => None,
            Self::Override(p) | Self::Metadata(p) | Self::Inherited(p) | Self::Managed(p) => {
                Some(p)
            }
        }
    }

    pub fn is_custom(&self) -> bool {
        !matches!(self, Self::Managed(_))
    }
}

pub fn inherited_env_cache_dir() -> Option<PathBuf> {
    std::env::var_os("LARP_CACHE_DIR")
        .and_then(|v| v.into_string().ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Resolve the shader cache directory once with consistent precedence for UI, slots, and child env:
/// 1. Explicit TOML `[overrides] LARP_CACHE_DIR` (case-insensitive, last entry wins; empty clears)
/// 2. `meta.cache_dir`
/// 3. Inherited parent process `LARP_CACHE_DIR`
/// 4. Managed slot / populated legacy discovery
pub fn resolve_cache_dir(
    root: &Path,
    cfg: &LmbConfig,
    local_app_data: Option<&Path>,
    inherited_cache_dir: Option<&Path>,
) -> CacheDirSource {
    if let Some((_, val)) = cfg
        .overrides
        .iter()
        .filter(|(k, _)| k.trim().eq_ignore_ascii_case("LARP_CACHE_DIR"))
        .last()
    {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return CacheDirSource::Cleared(managed_cache_dir(root, cfg, local_app_data));
        }
        return CacheDirSource::Override(PathBuf::from(trimmed));
    }
    if !cfg.meta.cache_dir.trim().is_empty() {
        return CacheDirSource::Metadata(PathBuf::from(cfg.meta.cache_dir.trim()));
    }
    if let Some(parent) = inherited_cache_dir
        .and_then(|p| p.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return CacheDirSource::Inherited(PathBuf::from(parent));
    }
    CacheDirSource::Managed(managed_cache_dir(root, cfg, local_app_data))
}

pub fn resolved_cache_dir_with_inherited(
    root: &Path,
    cfg: &LmbConfig,
    local_app_data: Option<&Path>,
    inherited_cache_dir: Option<&Path>,
) -> PathBuf {
    resolve_cache_dir(root, cfg, local_app_data, inherited_cache_dir)
        .display_path()
        .to_path_buf()
}

pub fn resolved_cache_dir(root: &Path, cfg: &LmbConfig, local_app_data: Option<&Path>) -> PathBuf {
    resolved_cache_dir_with_inherited(root, cfg, local_app_data, None)
}

fn managed_cache_dir(root: &Path, cfg: &LmbConfig, local_app_data: Option<&Path>) -> PathBuf {
    let slot = cfg.meta.cache_slot.trim();
    if valid_cache_epoch(slot) {
        let name = format!("cache-{slot}");
        return match local_app_data.filter(|p| p.is_absolute()) {
            Some(local) => local.join("larp-more-better").join(name),
            None => root.join(name),
        };
    }
    if let Some(local) = local_app_data.filter(|p| p.is_absolute()) {
        let v07 = local.join("larp-more-better/cache-v07");
        if v06::has_pack(&v07, true) {
            return v07;
        }
        // Automatic discovery/reuse of populated v06 cache packs when v07 is not yet populated
        for legacy_dir in [
            local.join("larp-more-better/cache-v06"),
            local.join("larp-epoch3-frontier/cache-v06"),
            root.join("cache-v07"),
            root.join("cache-v06"),
        ] {
            if v06::has_pack(&legacy_dir, true) {
                return legacy_dir;
            }
        }
        return v07;
    }
    let local_v07 = root.join("cache-v07");
    if v06::has_pack(&local_v07, true) {
        return local_v07;
    }
    let local_v06 = root.join("cache-v06");
    if v06::has_pack(&local_v06, true) {
        return local_v06;
    }
    local_v07
}

pub const DEFAULT_CACHE_EPOCH: &str = "v070";

pub fn valid_cache_epoch(epoch: &str) -> bool {
    (1..=32).contains(&epoch.len())
        && epoch.as_bytes()[0].is_ascii_alphanumeric()
        && !epoch.ends_with('.')
        && epoch
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

#[derive(Clone, Copy, Debug)]
pub struct ReleaseShaders<'a> {
    pub version: &'a str,
    pub cache_epoch: Option<&'a str>,
    pub shader_hash: Option<&'a str>,
}

impl<'a> ReleaseShaders<'a> {
    pub fn of(release: &'a discover::Release) -> Self {
        let info = release.version_info.as_ref();
        Self {
            version: &release.version,
            cache_epoch: info.and_then(|i| i.cache_epoch.as_deref()),
            shader_hash: info.and_then(|i| i.shader_hash.as_deref()),
        }
    }

    pub fn epoch(&self) -> &'a str {
        self.cache_epoch
            .map(str::trim)
            .filter(|e| valid_cache_epoch(e))
            .unwrap_or(DEFAULT_CACHE_EPOCH)
    }

    fn hash(&self) -> &'a str {
        self.shader_hash.map(str::trim).unwrap_or_default()
    }

    pub fn acknowledge(&self, cfg: &mut LmbConfig) {
        cfg.meta.cache_epoch = self.epoch().into();
        cfg.meta.shader_hash = self.hash().into();
        cfg.meta.last_version = self.version.into();
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct CacheReconcile {
    pub changed: bool,
    pub notice: Option<String>,
    pub carry: Option<CatalogCarry>,
}

fn cleanable_cache(root: &Path, local_app_data: Option<&Path>, dir: &Path) -> bool {
    let named = dir.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        n.strip_prefix("cache-")
            .is_some_and(|slot| valid_cache_epoch(slot) && !slot.eq_ignore_ascii_case("v06"))
    });
    let managed = local_app_data
        .filter(|p| p.is_absolute())
        .map(|local| local.join("larp-more-better"));
    named
        && dir
            .parent()
            .is_some_and(|parent| parent == root || managed.as_deref() == Some(parent))
}

fn legacy_cache(root: &Path, local_app_data: Option<&Path>, dir: &Path) -> bool {
    dir == root.join("cache-v06")
        || local_app_data
            .filter(|p| p.is_absolute())
            .is_some_and(|local| {
                [
                    "larp-more-better/cache-v06",
                    "larp-epoch3-frontier/cache-v06",
                ]
                .into_iter()
                .any(|legacy| dir == local.join(legacy))
            })
}

fn carry_source(root: &Path, local_app_data: Option<&Path>, dir: &Path) -> bool {
    dir.is_absolute()
        && (cleanable_cache(root, local_app_data, dir) || legacy_cache(root, local_app_data, dir))
}

pub fn old_cache_dir_with_inherited(
    root: &Path,
    cfg: &LmbConfig,
    local_app_data: Option<&Path>,
    inherited_cache_dir: Option<&Path>,
) -> Option<PathBuf> {
    let old = PathBuf::from(cfg.meta.old_cache_dir.trim());
    (old.is_absolute()
        && cleanable_cache(root, local_app_data, &old)
        && old != resolved_cache_dir_with_inherited(root, cfg, local_app_data, inherited_cache_dir))
    .then_some(old)
}

pub fn old_cache_dir(
    root: &Path,
    cfg: &LmbConfig,
    local_app_data: Option<&Path>,
) -> Option<PathBuf> {
    old_cache_dir_with_inherited(root, cfg, local_app_data, None)
}

pub fn remove_old_cache(old: &Path) -> Result<u64> {
    let bytes = clear_cache(old)?;
    if old.try_exists()? {
        fs::remove_dir(old)?;
    }
    Ok(bytes)
}

fn custom_cache_with_inherited(
    root: &Path,
    cfg: &LmbConfig,
    local_app_data: Option<&Path>,
    inherited_cache_dir: Option<&Path>,
) -> bool {
    resolve_cache_dir(root, cfg, local_app_data, inherited_cache_dir).is_custom()
}

pub fn reconcile_cache_epoch_with_inherited(
    root: &Path,
    cfg: &mut LmbConfig,
    release: ReleaseShaders,
    local_app_data: Option<&Path>,
    inherited_cache_dir: Option<&Path>,
) -> CacheReconcile {
    let mut outcome = rotate_cache_slot(root, cfg, release, local_app_data, inherited_cache_dir);
    outcome.carry = outcome
        .carry
        .or_else(|| CatalogCarry::pending_with_inherited(root, cfg, local_app_data, inherited_cache_dir));
    outcome
}

pub fn reconcile_cache_epoch(
    root: &Path,
    cfg: &mut LmbConfig,
    release: ReleaseShaders,
    local_app_data: Option<&Path>,
) -> CacheReconcile {
    reconcile_cache_epoch_with_inherited(root, cfg, release, local_app_data, None)
}

fn rotate_cache_slot(
    root: &Path,
    cfg: &mut LmbConfig,
    release: ReleaseShaders,
    local_app_data: Option<&Path>,
    inherited_cache_dir: Option<&Path>,
) -> CacheReconcile {
    let epoch = release.epoch();
    let recorded = cfg.meta.cache_epoch.trim().to_owned();
    if recorded.is_empty() || cfg.meta.last_version.trim().is_empty() {
        release.acknowledge(cfg);
        return CacheReconcile {
            changed: true,
            ..Default::default()
        };
    }
    let bumped = cfg.meta.last_version != release.version;
    let same_hash = !release.hash().is_empty()
        && release
            .hash()
            .eq_ignore_ascii_case(cfg.meta.shader_hash.trim());
    if recorded == epoch || same_hash {
        if bumped {
            return CacheReconcile {
                notice: Some(format!(
                    "Updated to {} — saves, settings, and shader cache kept (no recompile needed).",
                    release.version
                )),
                ..Default::default()
            };
        }
        let before = cfg.meta.clone();
        release.acknowledge(cfg);
        return CacheReconcile {
            changed: cfg.meta != before,
            ..Default::default()
        };
    }
    let custom = custom_cache_with_inherited(root, cfg, local_app_data, inherited_cache_dir);
    let mut changed = false;
    let mut carry = None;
    if cfg.meta.cache_slot != epoch {
        let old = managed_cache_dir(root, cfg, local_app_data);
        cfg.meta.cache_slot = epoch.into();
        if !custom {
            carry = CatalogCarry::between(&old, &managed_cache_dir(root, cfg, local_app_data));
        }
        if carry_source(root, local_app_data, &old)
            && old.is_dir()
            && let Some(old) = old.to_str()
        {
            cfg.meta.old_cache_dir = old.into();
        }
        changed = true;
    }
    let notice = if custom {
        format!(
            "New shader version ({epoch}) — custom shader cache folder kept; shaders recompile on next launch."
        )
    } else if old_cache_dir_with_inherited(root, cfg, local_app_data, inherited_cache_dir).is_some() {
        format!(
            "New shader version ({epoch}) — started a fresh shader cache; old cache can be cleaned up in Tools."
        )
    } else {
        format!("New shader version ({epoch}) — started a fresh shader cache.")
    };
    CacheReconcile {
        changed,
        notice: Some(notice),
        carry,
    }
}

const PIPELINE_CATALOG_DIR: &str = "pipelines";
const PIPELINE_CATALOG: [&str; 2] = ["created-pipelines.bin", "created-shaders.bin"];
const CARRY_SUFFIX: &str = ".carrying";
const SLOT_WAIT: Duration = Duration::from_secs(120);
const COPY_LIMIT: Duration = Duration::from_secs(60);
const STOP_WAIT: Duration = Duration::from_secs(2);
const RETRY_PAUSE: Duration = Duration::from_millis(20);
static CARRY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub struct SlotLock {
    _held: fs::File,
}

impl SlotLock {
    fn open(slot: &Path) -> Result<fs::File> {
        ensure_safe_managed_cache(slot)?;
        let path = slot_lock_path(slot)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        no_link(&path)?;
        Ok(fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?)
    }

    fn claim(slot: &Path, until: Instant, state: &CarryState) -> Result<Self> {
        let lock = Self::open(slot)?;
        loop {
            match lock.try_lock() {
                Ok(()) => {
                    state.live()?;
                    return Ok(Self { _held: lock });
                }
                Err(fs::TryLockError::Error(error)) => return Err(error.into()),
                Err(fs::TryLockError::WouldBlock)
                    if Instant::now() < until && state.live().is_ok() =>
                {
                    std::thread::sleep(RETRY_PAUSE)
                }
                Err(fs::TryLockError::WouldBlock) => {
                    anyhow::bail!("another launcher is using this shader cache")
                }
            }
        }
    }
}

fn slot_lock_path(slot: &Path) -> Result<PathBuf> {
    let name = slot
        .file_name()
        .and_then(|name| name.to_str())
        .context("Shader cache folder has no name")?;
    Ok(slot.with_file_name(format!(".{name}.catalog.lock")))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogCarry {
    from: PathBuf,
    into: PathBuf,
}

impl CatalogCarry {
    fn between(from: &Path, into: &Path) -> Option<Self> {
        (from != into).then(|| Self {
            from: from.into(),
            into: into.into(),
        })
    }

    pub fn pending_with_inherited(
        root: &Path,
        cfg: &LmbConfig,
        local_app_data: Option<&Path>,
        inherited_cache_dir: Option<&Path>,
    ) -> Option<Self> {
        let from = PathBuf::from(cfg.meta.old_cache_dir.trim());
        if custom_cache_with_inherited(root, cfg, local_app_data, inherited_cache_dir)
            || !carry_source(root, local_app_data, &from)
        {
            return None;
        }
        Self::between(&from, &managed_cache_dir(root, cfg, local_app_data))
    }

    pub fn pending(root: &Path, cfg: &LmbConfig, local_app_data: Option<&Path>) -> Option<Self> {
        Self::pending_with_inherited(root, cfg, local_app_data, None)
    }

    fn missing(&self) -> Vec<(&'static str, PathBuf, PathBuf)> {
        let from = self.from.join(PIPELINE_CATALOG_DIR);
        let into = self.into.join(PIPELINE_CATALOG_DIR);
        PIPELINE_CATALOG
            .into_iter()
            .map(|name| (name, from.join(name), into.join(name)))
            .filter(|(_, source, target)| {
                fs::symlink_metadata(source).is_ok_and(|found| found.is_file())
                    && fs::symlink_metadata(target).is_err()
            })
            .collect()
    }

    pub fn start(self) -> Result<CarryJob> {
        let slot = self.into.clone();
        let planned = self.clone();
        CarryJob::spawn(
            slot,
            Duration::ZERO,
            COPY_LIMIT,
            move || !planned.missing().is_empty(),
            move |state| self.copy_missing(state),
        )
    }

    fn copy_missing(&self, state: &CarryState) -> Result<()> {
        if self.missing().is_empty() {
            return Ok(());
        }
        let from = self.from.join(PIPELINE_CATALOG_DIR);
        let into = self.into.join(PIPELINE_CATALOG_DIR);
        ensure_safe_managed_cache(&self.from)?;
        ensure_safe_managed_cache(&self.into)?;
        no_link(&from)?;
        no_link(&into)?;
        for name in PIPELINE_CATALOG {
            no_link(&from.join(name))?;
        }
        state.live()?;
        remove_stale_partials(&into);
        let missing = self.missing();
        for (_, source, _) in &missing {
            state
                .total
                .fetch_add(fs::metadata(source)?.len(), Ordering::Relaxed);
        }
        for (name, source, target) in missing {
            fs::create_dir_all(&into)?;
            let partial = next_partial(&into, name);
            stage_catalog_file(&source, &partial, state)
                .and_then(|()| state.publish(&partial, &target))
                .with_context(|| format!("copying {name}"))?;
        }
        Ok(())
    }
}

#[derive(Debug)]
struct CarryState {
    done: AtomicU64,
    total: AtomicU64,
    cancelled: AtomicBool,
    deadline: Instant,
}

impl CarryState {
    fn until(deadline: Instant) -> Self {
        Self {
            done: AtomicU64::new(0),
            total: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            deadline,
        }
    }

    fn percent(&self) -> Option<u8> {
        let total = self.total.load(Ordering::Relaxed);
        let done = self.done.load(Ordering::Relaxed).min(total);
        (total > 0).then(|| (done.saturating_mul(100) / total) as u8)
    }

    fn live(&self) -> Result<()> {
        ensure!(
            !self.cancelled.load(Ordering::SeqCst),
            "the pipeline catalog copy was cancelled"
        );
        ensure!(
            Instant::now() < self.deadline,
            "the pipeline catalog copy did not finish in time"
        );
        Ok(())
    }

    fn publish(&self, partial: &Path, target: &Path) -> Result<bool> {
        let linked = self.live().map(|()| fs::hard_link(partial, target));
        let _ = fs::remove_file(partial);
        match linked? {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            Err(error) => Err(error.into()),
        }
    }
}

#[derive(Debug)]
pub struct CarryJob {
    state: Arc<CarryState>,
    worker: std::thread::JoinHandle<Result<LaunchClaim>>,
}

impl CarryJob {
    fn spawn(
        slot: PathBuf,
        lock_wait: Duration,
        limit: Duration,
        needs_slot: impl FnOnce() -> bool + Send + 'static,
        work: impl FnOnce(&CarryState) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        let start = Instant::now();
        let state = Arc::new(CarryState::until(start + limit));
        let shared = state.clone();
        let worker = std::thread::Builder::new().spawn(move || {
            if !needs_slot() || ensure_safe_managed_cache(&slot).is_err() {
                return Ok(LaunchClaim {
                    _slot: None,
                    carried: Ok(()),
                });
            }
            let held = SlotLock::claim(&slot, start + lock_wait, &shared)?;
            Ok(LaunchClaim {
                _slot: Some(held),
                carried: work(&shared),
            })
        })?;
        Ok(Self { state, worker })
    }

    fn hand_off(self, until: Instant) -> Result<LaunchClaim> {
        let state = self.state.clone();
        match self.wait_until(until) {
            Ok(Ok(late)) if state.live().is_err() => {
                drop(late);
                anyhow::bail!("the shader cache did not respond in time")
            }
            Ok(claim) => claim,
            Err(stalled) => {
                stalled.cancel();
                anyhow::bail!("the shader cache did not respond in time")
            }
        }
    }

    pub fn percent(&self) -> Option<u8> {
        self.state.percent()
    }

    fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn poll(self) -> Result<Result<LaunchClaim>, Self> {
        if !self.worker.is_finished() {
            return Err(self);
        }
        Ok(self.worker.join().unwrap_or_else(|_| {
            Err(anyhow::anyhow!(
                "the pipeline catalog copy stopped unexpectedly"
            ))
        }))
    }

    pub fn stop(self) -> Result<Result<LaunchClaim>, Self> {
        self.cancel();
        self.wait_until(Instant::now() + STOP_WAIT)
    }

    fn wait_until(self, until: Instant) -> Result<Result<LaunchClaim>, Self> {
        let mut job = self;
        loop {
            job = match job.poll() {
                Err(job) if Instant::now() < until => job,
                outcome => return outcome,
            };
            std::thread::sleep(RETRY_PAUSE);
        }
    }
}

#[cfg(any(test, debug_assertions))]
impl CarryJob {
    #[doc(hidden)]
    pub fn stalled(
        carry: CatalogCarry,
        limit: Duration,
    ) -> Result<(Self, std::sync::mpsc::Sender<()>)> {
        let (holding, held_slot) = std::sync::mpsc::channel();
        let (resume, stalled) = std::sync::mpsc::channel::<()>();
        let job = Self::spawn(
            carry.into.clone(),
            Duration::ZERO,
            limit,
            || true,
            move |state| {
                let _ = holding.send(());
                let _ = stalled.recv();
                carry.copy_missing(state)
            },
        )?;
        held_slot.recv_timeout(Duration::from_secs(30))?;
        Ok((job, resume))
    }
}

#[derive(Debug)]
pub struct LaunchSlot {
    dir: PathBuf,
    carry: Option<CatalogCarry>,
}

#[derive(Debug)]
pub struct LaunchClaim {
    _slot: Option<SlotLock>,
    pub carried: Result<()>,
}

impl LaunchSlot {
    pub fn of_with_inherited(
        root: &Path,
        cfg: &LmbConfig,
        local_app_data: Option<&Path>,
        inherited_cache_dir: Option<&Path>,
        carry: Option<CatalogCarry>,
    ) -> Option<Self> {
        (!custom_cache_with_inherited(root, cfg, local_app_data, inherited_cache_dir)).then(|| {
            Self {
                dir: managed_cache_dir(root, cfg, local_app_data),
                carry,
            }
        })
    }

    pub fn of(
        root: &Path,
        cfg: &LmbConfig,
        local_app_data: Option<&Path>,
        carry: Option<CatalogCarry>,
    ) -> Option<Self> {
        Self::of_with_inherited(root, cfg, local_app_data, None, carry)
    }

    pub fn claim(self) -> Result<LaunchClaim> {
        self.claim_within(SLOT_WAIT)
    }

    fn claim_within(self, wait: Duration) -> Result<LaunchClaim> {
        let carry = self.carry;
        CarryJob::spawn(
            self.dir,
            wait,
            wait,
            || true,
            move |state| carry.map_or(Ok(()), |carry| carry.copy_missing(state)),
        )?
        .hand_off(Instant::now() + wait + STOP_WAIT)
    }
}

fn partial_name(name: &str, process: u32, sequence: u64) -> String {
    format!("{name}.pid-{process}.seq-{sequence}{CARRY_SUFFIX}")
}

fn is_partial(file_name: &str) -> bool {
    let numbered = |text: &str, label: &str| {
        text.strip_prefix(label)
            .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
    };
    PIPELINE_CATALOG.iter().any(|name| {
        file_name
            .strip_prefix(name)
            .and_then(|rest| rest.strip_suffix(CARRY_SUFFIX))
            .and_then(|rest| rest.strip_prefix('.'))
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(process, sequence)| {
                numbered(process, "pid-") && numbered(sequence, "seq-")
            })
    })
}

fn remove_stale_partials(catalog: &Path) {
    let Ok(entries) = fs::read_dir(catalog) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.file_name().to_str().is_some_and(is_partial)
            && entry.file_type().is_ok_and(|kind| kind.is_file())
        {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn next_partial(into: &Path, name: &str) -> PathBuf {
    let sequence = CARRY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    into.join(partial_name(name, std::process::id(), sequence))
}

fn stage_catalog_file(source: &Path, partial: &Path, state: &CarryState) -> Result<()> {
    state.live()?;
    let mut reader = fs::File::open(source)?;
    let mut writer = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(partial)?;
    let copied = (|| -> Result<()> {
        let mut chunk = vec![0u8; 1 << 20];
        loop {
            state.live()?;
            let read = reader.read(&mut chunk)?;
            if read == 0 {
                break;
            }
            writer.write_all(&chunk[..read])?;
            state.done.fetch_add(read as u64, Ordering::Relaxed);
        }
        Ok(writer.sync_all()?)
    })();
    drop(writer);
    if copied.is_err() {
        let _ = fs::remove_file(partial);
    }
    copied
}

fn ensure_safe_managed_cache(path: &Path) -> Result<()> {
    // Never touch a bare "cache" directory or any symlink/reparse point.
    clean(path)?;
    ensure!(path.is_absolute(), "Cache path must be absolute");
    Ok(())
}

fn dir_size_and_clear(dir: &Path, delete: bool) -> Result<u64> {
    if !dir.try_exists()? {
        return Ok(0);
    }
    ensure_safe_managed_cache(dir)?;
    let mut total = 0u64;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        no_link(&p)?;
        let ft = entry.file_type()?;
        if ft.is_dir() {
            total = total.saturating_add(dir_size_and_clear(&p, delete)?);
            if delete {
                let _ = fs::remove_dir(&p);
            }
        } else if ft.is_file() {
            total = total.saturating_add(entry.metadata()?.len());
            if delete {
                fs::remove_file(&p)?;
            }
        }
    }
    Ok(total)
}

pub fn clear_cache(cache_dir: &Path) -> Result<u64> {
    ensure_safe_managed_cache(cache_dir)?;
    dir_size_and_clear(cache_dir, true)
}

/// Portable shader cache directory placed directly beside the launcher (`<root>/cache-<slot>`
/// or `<root>/cache-v07`, avoiding bare `cache` excluded by `no_cache`).
pub fn portable_cache_dir(root: &Path, cfg: &LmbConfig) -> PathBuf {
    let slot = cfg.meta.cache_slot.trim();
    if valid_cache_epoch(slot) {
        root.join(format!("cache-{slot}"))
    } else {
        root.join("cache-v07")
    }
}

/// Recursively sum regular file sizes inside `cache_dir` (read-only, skips symlinks).
pub fn cache_size_bytes(cache_dir: &Path) -> u64 {
    fn walk(dir: &Path, depth: usize) -> u64 {
        if depth > 16 {
            return 0;
        }
        let Ok(meta) = fs::symlink_metadata(dir) else {
            return 0;
        };
        if meta.is_symlink() || !meta.is_dir() {
            return 0;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return 0;
        };
        let mut total = 0u64;
        for entry in entries.flatten() {
            let p = entry.path();
            let Ok(m) = fs::symlink_metadata(&p) else {
                continue;
            };
            if m.is_symlink() {
                continue;
            }
            if m.is_dir() {
                total = total.saturating_add(walk(&p, depth + 1));
            } else if m.is_file() {
                total = total.saturating_add(m.len());
            }
        }
        total
    }
    walk(cache_dir, 0)
}

fn known_cache_entry(entry: &fs::DirEntry) -> Result<bool> {
    let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
    let kind = entry.file_type()?;
    Ok(if kind.is_dir() {
        matches!(
            name.as_str(),
            "shaders" | "pipelines" | "dxcache" | "blobs" | "dstorage" | "images"
        )
    } else {
        kind.is_file()
            && matches!(
                name.as_str(),
                "cache-status.json"
                    | "pack.data"
                    | "pack.index"
                    | "shaders.data"
                    | "shaders.index"
                    | "blobs.data"
                    | "blobs.index"
            )
    })
}

fn move_path(path: &Path) -> Result<PathBuf> {
    ensure_safe_managed_cache(path)?;
    for parent in path.ancestors().skip(1) {
        no_link(parent)?;
    }
    Ok(path.canonicalize()?)
}

// A drive root can allow new directories but deny new files. Lock the ownership
// marker inside the stage, and never create a marker in an existing directory.
struct CacheStage {
    path: PathBuf,
    lock: Option<fs::File>,
}

impl CacheStage {
    const MARKER: &str = ".larp-cache-move-v1";
    const TAG: &[u8] = b"larp-cache-move-v1";

    fn claim(path: PathBuf) -> Result<Self> {
        no_link(&path)?;
        let marker = path.join(Self::MARKER);
        let lock = match fs::create_dir(&path) {
            Ok(()) => {
                let opened = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&marker);
                if opened.is_err() {
                    let _ = fs::remove_dir(&path);
                }
                let mut file = opened?;
                if let Err(error) = file
                    .try_lock()
                    .map_err(std::io::Error::from)
                    .and_then(|_| file.write_all(Self::TAG))
                {
                    drop(file);
                    let _ = fs::remove_file(&marker);
                    let _ = fs::remove_dir(&path);
                    return Err(error.into());
                }
                file
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                no_link(&marker)?;
                let mut file = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&marker)?;
                file.try_lock()?;
                let mut tag = Vec::new();
                (&mut file)
                    .take(Self::TAG.len() as u64 + 1)
                    .read_to_end(&mut tag)?;
                ensure!(tag == Self::TAG, "Unrecognized staging folder");
                file
            }
            Err(e) => return Err(e.into()),
        };
        Ok(Self {
            path,
            lock: Some(lock),
        })
    }
}

impl Drop for CacheStage {
    fn drop(&mut self) {
        // A failed cleanup must keep its marker so a later retry can reclaim it.
        if matches!(self.path.join("data").try_exists(), Ok(false)) {
            let _ = fs::remove_file(self.path.join(Self::MARKER));
            // Windows completes deletion when the last file handle closes.
            drop(self.lock.take());
            let _ = fs::remove_dir(&self.path);
        }
    }
}

/// Plan only whole-cache transfers. Never treat a folder as empty just because
/// its entries have zero length or were skipped by the size display.
pub struct CacheMove {
    src: PathBuf,
    dst: PathBuf,
    stage: Option<CacheStage>,
    files: Vec<(PathBuf, u64)>,
    dirs: Vec<PathBuf>,
}

impl CacheMove {
    pub fn plan(root: &Path, local: Option<&Path>, src: &Path, dst: &Path) -> Result<Self> {
        Self::prepare(src, dst, carry_source(root, local, src))
    }

    fn prepare(src: &Path, dst: &Path, managed: bool) -> Result<Self> {
        let src = move_path(src)?;
        let dst = move_path(dst)?;
        ensure!(
            !dst.starts_with(&src) && !src.starts_with(&dst),
            "Overlapping cache folders"
        );
        ensure!(
            fs::read_dir(&dst)?.next().is_none(),
            "Destination is not empty"
        );
        let name = dst
            .file_name()
            .and_then(|n| n.to_str())
            .context("Cache folder name")?;
        let stage = dst.with_file_name(format!(".{name}.larp-moving"));
        ensure!(!src.starts_with(&stage), "Source overlaps staging folder");
        let mut plan = Self {
            src,
            dst,
            stage: None,
            files: Vec::new(),
            dirs: Vec::new(),
        };
        plan.collect(Path::new(""), managed)?;
        if plan.files.iter().any(|(_, size)| *size > 0) {
            // Setup failures use the picker's normal save-without-moving path.
            plan.stage = Some(CacheStage::claim(stage)?);
        }
        Ok(plan)
    }

    fn collect(&mut self, relative: &Path, managed: bool) -> Result<()> {
        for entry in fs::read_dir(self.src.join(relative))? {
            let entry = entry?;
            let path = entry.path();
            no_link(&path)?;
            no_cache(&path)?;
            ensure!(
                managed || known_cache_entry(&entry)?,
                "Unrecognized cache entry"
            );
            let child = relative.join(entry.file_name());
            let kind = entry.file_type()?;
            if kind.is_dir() {
                self.dirs.push(child.clone());
                self.collect(&child, true)?;
            } else {
                ensure!(kind.is_file(), "Unexpected cache entry");
                self.files.push((child, entry.metadata()?.len()));
            }
        }
        Ok(())
    }

    pub fn has_data(&self) -> bool {
        self.stage.is_some()
    }

    pub fn run(self) -> Result<u64> {
        self.copy_and_publish(|from, to| fs::copy(from, to))
    }

    fn copy_and_publish(
        self,
        mut copy: impl FnMut(&Path, &Path) -> std::io::Result<u64>,
    ) -> Result<u64> {
        let Some(stage) = &self.stage else {
            return Ok(0);
        };
        let data = stage.path.join("data");
        no_link(&data)?;
        if data.try_exists()? {
            fs::remove_dir_all(&data)?;
        }
        fs::create_dir(&data)?;
        let result = (|| -> Result<u64> {
            for dir in &self.dirs {
                fs::create_dir(data.join(dir))?;
            }
            let mut total = 0;
            for (file, size) in &self.files {
                let from = self.src.join(file);
                let to = data.join(file);
                ensure!(move_path(&from)? == from, "Cache source changed");
                let copied = copy(&from, &to)?;
                ensure!(
                    copied == *size && to.metadata()?.len() == *size,
                    "Incomplete cache copy"
                );
                total += copied;
            }
            // Windows cannot rename a directory over an existing empty folder.
            // remove_dir also refuses a destination populated during the copy.
            ensure!(
                move_path(&self.dst)? == self.dst,
                "Cache destination changed"
            );
            fs::remove_dir(&self.dst)?;
            if let Err(error) = fs::rename(&data, &self.dst) {
                let _ = fs::create_dir(&self.dst);
                return Err(error.into());
            }
            Ok(total)
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&data);
        }
        let total = result?;
        // Never sweep the source. Other files may have arrived during the copy.
        for (file, size) in &self.files {
            let from = self.src.join(file);
            if move_path(&from).is_ok_and(|p| p == from)
                && from.metadata().is_ok_and(|m| m.len() == *size)
            {
                let _ = fs::remove_file(from);
            }
        }
        for dir in self.dirs.iter().rev() {
            let _ = fs::remove_dir(self.src.join(dir));
        }
        Ok(total)
    }
}

/// Move a standalone cache with no launcher-owned slot information.
pub fn move_cache(src: &Path, dst: &Path) -> Result<u64> {
    if src == dst || !src.try_exists()? {
        return Ok(0);
    }
    ensure_safe_managed_cache(dst)?;
    ensure!(!dst.starts_with(src), "Overlapping cache folders");
    fs::create_dir_all(dst)?;
    CacheMove::prepare(src, dst, false)?.run()
}

// ---------------------------------------------------------------------------
// v0.7.0 Launch Environment Builder (Zero Two-Masters)
// ---------------------------------------------------------------------------

/// Build the minimal process bootstrap + explicit `[overrides]` environment for v0.7.0 `lmb.toml`
/// launches.
///
/// Provide bootstrap paths and explicit user overrides. Normal settings travel via --config.
pub fn v07_env(root: &Path, cfg: &LmbConfig, host: &Host) -> Result<(Map<String>, Vec<String>)> {
    let cache_source = resolve_cache_dir(
        root,
        cfg,
        host.local.as_deref(),
        host.inherited.get("LARP_CACHE_DIR").map(Path::new),
    );
    let mut out = Map::from([(
        "LARP_DATA_DIR".into(),
        root.join("data").to_string_lossy().into_owned(),
    )]);
    if let Some(cache_dir) = cache_source.child_env_path() {
        out.insert(
            "LARP_CACHE_DIR".into(),
            cache_dir.to_string_lossy().into_owned(),
        );
    }
    if let Some(inherited) = host
        .inherited
        .get(crate::large_pages::ENV_MIMALLOC_LARGE_PAGES)
        .map(|v| v.trim())
        .filter(|v| !v.is_empty())
    {
        out.insert(
            crate::large_pages::ENV_MIMALLOC_LARGE_PAGES.into(),
            inherited.into(),
        );
    }
    let effective = effective_pipeline(root, cfg, &host.gpu);
    if cfg.graphics.shader_replace.trim().eq_ignore_ascii_case("on")
        && !holds_dxil(&root.join("bin/shader-replace"))
        && !cfg
            .overrides
            .keys()
            .any(|k| k.trim().eq_ignore_ascii_case("LARP_SHADER_REPLACE"))
    {
        out.insert("LARP_SHADER_REPLACE".into(), "0".into());
    }
    if cfg.graphics.prewarm_tier == "smart" {
        out.insert("LARP_PREWARM_TIER".into(), "smart".into());
    }
    // Compile workers are a launcher preference. Auto leaves scheduling to the engine.
    if let speed @ ("max" | "high" | "low") = cfg.graphics.compile_speed.as_str() {
        out.insert("LARP_PIPELINE_WORKERS".into(), speed.into());
    }
    let sm86_warning = pipeline::bootstrap_sm86_fg(root, cfg, &host.gpu, &effective, &mut out);
    let sm86 = out.get("LARP_SM86_FG").is_some_and(|value| value == "1");
    pipeline::bootstrap_mfg_unlocker(root, cfg, &host.gpu, &effective, &mut out);
    for (key, value) in &cfg.overrides {
        let key = key.trim().to_ascii_uppercase();
        if key.is_empty()
            || key == "LARP_CACHE_DIR"
            || sm86 && key == "LARP_MFG_UNLOCKER"
            || larp_settings::lmb_config::is_retired_ownership_override(&key)
        {
            continue;
        }
        if value.is_empty() {
            out.remove(&key);
        } else {
            out.insert(key, value.clone());
        }
    }
    if cfg.mods.clean_launch {
        pipeline::enforce_clean_launch(&mut out);
    }
    let warnings = guardrails_for_pipeline(root, cfg, &host.gpu, &effective)
        .into_iter()
        .filter(|guard| guard.severity != GuardrailSeverity::Info)
        .map(|guard| format!("{}: {}", guard.title, guard.detail))
        .chain(sm86_warning)
        .collect();
    Ok((out, warnings))
}

// ---------------------------------------------------------------------------
// Legacy v0.6 scoped_env (preserved for v0.6 installs and existing test suite)
// ---------------------------------------------------------------------------

pub fn scoped_env(
    root: &Path,
    l: &Legacy,
    opt: &Map<String>,
    game: &Map<String>,
    env: &Map<String>,
    h: &Host,
) -> Result<(Map<String>, Vec<String>)> {
    let p = &l.plan;
    let o = validated(l, opt)?;
    let mut out = p.defaults.clone();
    let low_ram = o["low_memory"] == "on";
    if low_ram {
        for (k, v) in LOW_RAM {
            out.insert(k.into(), v.into());
        }
    } else {
        let reduced = (1..=32768).contains(&h.ram);
        if reduced || o["pipeline_hold"] == "drawn" {
            out.insert("LARP_KEEP_LASTING_PIPELINES".into(), "0".into());
        }
        if (22528..=32768).contains(&h.ram) {
            out.insert("LARP_INFLATE_CACHE_MB".into(), "192".into());
        }
    }
    v06::adapter_defaults(&h.gpu, &mut out);
    for key in &p.inherit {
        if let Some(v) = h.inherited.get(key).filter(|s| !s.is_empty()) {
            out.insert(key.clone(), v.clone());
        }
    }
    let path = |v: &str| root.join(v).to_string_lossy().into_owned();
    for (k, v) in &p.paths {
        if k != "LARP_CACHE_DIR" {
            inside(root, Path::new(v))?;
        }
        if k == "LARP_STREAMLINE_DIR" && !root.join(v).join("sl.interposer.dll").is_file() {
            continue;
        }
        if k == "LARP_SHADER_TUNE_JSON" && !root.join(v).is_file() {
            continue;
        }
        out.entry(k.clone()).or_insert_with(|| path(v));
    }
    let skodar = is_skodar_selected(game, env);
    let warp_on = warp_backend(&o, opt) != "off"
        || env
            .get("LARP_FRAME_WARP")
            .is_some_and(|v| v06::warp_enabled(v));
    let mfg = v06::Mfg::detect_with_context(root, &o["mfg_unlocker"], env, h, skodar, warp_on);
    let xess = o["xess_fg"] != "off" && xess_ready(root);
    let monitor_sel = opt.get("monitor").map(String::as_str).unwrap_or("primary");
    let facts = facts(
        root,
        &h.gpu,
        monitor_sel,
        live_xess(xess, warp_backend(&o, opt), env),
        &mfg,
    );
    let mut warnings = {
        let (preview, mut warnings) = solve(l, &o, game, env, &facts)?;
        warnings.extend(preview.findings);
        warnings.extend(preview.blockers);
        warnings
    };
    shader_overrides(root, &o, env, &mut out, &mut warnings)?;
    for row in &p.mapping {
        let raw = o.get(&row.key).context("unknown mapping")?;
        if *raw == row.skip {
            continue;
        }
        let mapped = if row.values.is_empty() {
            raw
        } else if let Some(v) = row.values.get(raw) {
            v
        } else {
            continue;
        };
        out.entry(row.env.clone()).or_insert_with(|| mapped.clone());
    }
    let g = |k: &str| {
        game.get(k)
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default()
    };
    let val = |k: &str| o.get(k).map(String::as_str).unwrap_or("");
    let mut set = |k: &str, v: &str| {
        out.insert(format!("LARP_{k}"), v.to_string());
    };
    let pool = val("stream_pool_12g");
    set(
        "STREAM_POOL_12G",
        if !h.series_s
            && (pool == "on" || pool != "off" && h.gpu.dedicated_mib.unwrap_or(0) >= 11000)
        {
            "1"
        } else {
            "0"
        },
    );
    if h.series_s && val("rt_experimental") == "default" {
        set("RT_EXPERIMENTAL", "off")
    }
    let ms = match val("audio_buffer") {
        "low" => 40,
        "medium" => 80,
        "high" => 120,
        v => v.parse::<u32>().unwrap_or(0).min(200),
    };
    if ms > 0 {
        set("AUDIO_DEVICE_MS", &ms.to_string())
    }
    match val("background_fps") {
        "default" | "" => {}
        "off" => set("UNFOCUSED_FPS", "0"),
        v => set("UNFOCUSED_FPS", v),
    }
    if val("frame_pacing") == "static"
        && val("pacing_fps") != "auto"
        && !h.inherited.contains_key("LARP_FRAME_PACING_FPS")
    {
        set("FRAME_PACING_FPS", val("pacing_fps"))
    }
    let selected_screen = h.gpu.selected_resolution(monitor_sel);
    if let (Some(size), _) = resolution(val("resolution"), selected_screen.as_deref(), h.series_s)
        && !h
            .inherited
            .get("LARP_RESOLUTION")
            .is_some_and(|v| !v.is_empty())
    {
        set("RESOLUTION", &size);
    }
    let mode = |s: &str| match s {
        "on" | "borderless" => Some("borderless"),
        "off" | "windowed" => Some("windowed"),
        _ => None,
    };
    if let Some(v) = mode(&g("borderless"))
        .or_else(|| match val("display_mode") {
            "fullscreen" => Some("fullscreen"),
            v => mode(v),
        })
        .or_else(|| mode(val("borderless")))
    {
        set("DISPLAY_MODE", v)
    }
    if g("upscaler") == "dlss-rr" {
        set("RR_HIT_DISTANCE", "1");
        if !matches!(val("rr_rt_blend"), "" | "auto" | "default") {
            set("RR_RT_BLEND", val("rr_rt_blend"))
        }
    }
    if xess {
        set("XESS_FG", val("xess_fg"));
        set("XESS_PATH", &path("bin/xess"))
    }
    let warp = warp_backend(&o, opt);
    if warp != "off" {
        set("FRAME_WARP", "on");
        set("FRAME_WARP_BACKEND", warp);
    }
    if let Some(free) = h.free.filter(|n| *n < 64) {
        set("DSTORAGE_CACHE_GB", &free.saturating_sub(10).to_string())
    }
    let purge = h.inherited.get("MIMALLOC_PURGE_DELAY");
    if let Some(v) = purge.map(|v| v.trim()).filter(|v| !v.is_empty()) {
        out.insert("MIMALLOC_PURGE_DELAY".into(), v.into());
    } else if low_ram || (1..=16384).contains(&h.ram) {
        out.insert("MIMALLOC_PURGE_DELAY".into(), "10".into());
    }
    if let Some(tier) = opt
        .get("launcher_prewarm_tier")
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "full" | "essential"))
    {
        out.insert("LARP_PREWARM_TIER".into(), tier);
    }
    // Earlier installations used named strengths and lightbar colors. Keep those
    // projections, and accept the percentage and boolean forms on explicit input.
    if let Some(gain) = opt
        .get("ds_haptics_gain")
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|v| (-12..=24).contains(v))
    {
        out.insert("LARP_HAPTICS_GAIN_DB".into(), gain.to_string());
    }
    if let Some(strength) = opt
        .get("ds_trigger_strength")
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| *v <= 100)
    {
        out.insert("LARP_DS_TRIGGER_STRENGTH".into(), strength.to_string());
    }
    for (option, key, disabled) in [
        ("ds_trigger_rumble", "LARP_DS_TRIGGER_RUMBLE", "0"),
        ("ds_lightbar", "LARP_DS_LIGHTBAR", "off"),
    ] {
        if opt.get(option).is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "false" | "0" | "off"
            )
        }) {
            out.insert(key.into(), disabled.into());
        }
    }
    v06::options(&o, &mut out, &mfg);
    v06::dlss_nr(root, &o, &h.gpu, &mut out);
    if opt
        .get("rt_gi_ultra")
        .is_some_and(|v| v.eq_ignore_ascii_case("on"))
    {
        out.entry("LARP_RT_GI_ULTRA".into())
            .or_insert_with(|| "1".into());
    }
    for (k, v) in env {
        if larp_settings::lmb_config::is_retired_ownership_override(k) {
            continue;
        }
        if !l.catalog.settings.iter().any(|s| s.env.as_ref() == Some(k)) {
            warnings.push(format!("uncatalogued override {k}"))
        }
        if v.is_empty() {
            out.remove(k);
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    if mfg.dual {
        warnings.push(v06::DUAL_WARNING.into());
    }
    core_placement_with_lpe(opt, env, &mut out, h.intel_hybrid, h.lpe_cores);
    v06::finish(root, h, (&o, &mfg), game, env, &mut out, xess);
    const SKIP: &str = "LARP_SKIP_PIPELINES";
    if opt
        .get("launcher_heatwave")
        .is_some_and(|v| v.eq_ignore_ascii_case("off"))
        && !env.get(SKIP).is_some_and(String::is_empty)
    {
        let mut hashes = Vec::new();
        for item in h
            .inherited
            .get(SKIP)
            .into_iter()
            .chain(out.get(SKIP))
            .flat_map(|v| v.split(','))
            .chain(HEATWAVE_PIPELINES)
        {
            let hash = item.trim().to_ascii_lowercase();
            if !hash.is_empty() && !hashes.contains(&hash) {
                hashes.push(hash);
            }
        }
        out.insert(SKIP.into(), hashes.join(","));
    }
    Ok((out, warnings))
}

pub fn matrix() -> Result<()> {
    let l = legacy::load()?;
    ensure!(l.plan.shipped["streamline"] == "on");
    for gen_name in ["default", "dlss", "skodar", "fsr", "mvfg", "ditto"] {
        for fg in ["off", "2x", "3x", "4x"] {
            let game = Map::from([
                ("frame_generator".into(), gen_name.into()),
                ("frame_generation".into(), fg.into()),
            ]);
            let (out, _) = scoped_env(
                Path::new("."),
                &l,
                &l.plan.shipped,
                &game,
                &Map::new(),
                &Host::default(),
            )?;
            ensure!(out.contains_key("LARP_FG_BACKEND") == (gen_name != "skodar"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_matrix() {
        matrix().unwrap()
    }
    #[test]
    fn custom_rate_and_workers() {
        assert!(
            custom_rate("75") && custom_rate("1000") && !custom_rate("0") && !custom_rate("1001")
        );
        assert_eq!(workers(&Host::default(), "on"), 5);
        // 6P+8E+2LP-E Core Ultra 9 285H (no-HT): 6 P-cores, 6 P-LPs -> 5 workers
        assert_eq!(
            workers(
                &Host {
                    logical: 16,
                    intel_hybrid: true,
                    p_cores: 6,
                    p_lps: 6,
                    lpe_cores: 2,
                    ..Default::default()
                },
                "on"
            ),
            5
        );
        // 6P+8E i5-14600KF (HT): 6 P-cores, 12 P-LPs -> 5 workers
        assert_eq!(
            workers(
                &Host {
                    logical: 20,
                    intel_hybrid: true,
                    p_cores: 6,
                    p_lps: 12,
                    lpe_cores: 0,
                    ..Default::default()
                },
                "on"
            ),
            5
        );
        // 8P+16E Core Ultra 9 285K / 275HX (no-HT): 8 P-cores, 8 P-LPs -> 6 workers
        assert_eq!(
            workers(
                &Host {
                    logical: 24,
                    intel_hybrid: true,
                    p_cores: 8,
                    p_lps: 8,
                    lpe_cores: 0,
                    ..Default::default()
                },
                "on"
            ),
            6
        );
        // 8P+16E i9-14900K (HT): 8 P-cores, 16 P-LPs -> 8 workers
        assert_eq!(
            workers(
                &Host {
                    logical: 32,
                    intel_hybrid: true,
                    p_cores: 8,
                    p_lps: 16,
                    lpe_cores: 0,
                    ..Default::default()
                },
                "on"
            ),
            8
        );
    }

    #[test]
    fn core_ultra_lpe_leaves_placement_to_the_engine_and_rr_mode_never_seeds_balanced() {
        for lpe_cores in [2, 4] {
            let mut out = Map::new();
            core_placement_with_lpe(&Map::new(), &Map::new(), &mut out, true, lpe_cores);
            assert_eq!(out.get("LARP_CORES"), None, "lpe_cores={lpe_cores}");

            let declared = Map::from([("cpu_cores".into(), "no-lpe".into())]);
            let mut asked = Map::new();
            core_placement_with_lpe(&declared, &Map::new(), &mut asked, true, lpe_cores);
            assert_eq!(asked.get("LARP_CORES").map(String::as_str), Some("no-lpe"));
        }

        let mut out_no_lpe = Map::new();
        core_placement_with_lpe(&Map::new(), &Map::new(), &mut out_no_lpe, true, 0);
        assert_eq!(
            out_no_lpe.get("LARP_CORES").map(String::as_str),
            Some("free")
        );

        // Hybrid core classification separates P-cores, Ring-E (shared L3), and LP-E (no L3 overlap)
        let cores = vec![
            (1, 0b0000_0001u64),
            (1, 0b0000_0010u64),
            (0, 0b0000_0100u64),
            (0, 0b0000_1000u64),
        ];
        let l3 = vec![0b0000_0111u64]; // LP 3 has no L3 overlap -> LP-E
        let probe = classify_hybrid_cores(&cores, &l3);
        assert_eq!(
            probe,
            HybridProbe {
                intel_hybrid: true,
                p_cores: 2,
                p_lps: 2,
                lpe_cores: 1
            }
        );

        // rr_mode = default must never be seeded to balanced when upscaler = dlss-rr
        let game = Map::from([
            ("upscaler".into(), "dlss-rr".into()),
            ("rr_mode".into(), "default".into()),
        ]);
        assert!(!needs_rr_default("dlss-rr", &game));
        let seeds = game_seeds("default", None, &game, &Map::new());
        assert!(!seeds.contains_key("rr_mode"));
    }

    #[test]
    fn match_monitor_16_10_clamp_2560x1080_and_series_s_guard() {
        assert!(RESOLUTION_WHITELIST.contains(&"1920x1200"));
        assert!(RESOLUTION_WHITELIST.contains(&"2560x1080"));
        assert!(RESOLUTION_WHITELIST.contains(&"2560x1600"));
        // Native 16:10 passes through on Series X and clamps to 16:9 on Series S (engine 81990ae).
        assert_eq!(clamp_match_monitor("1920x1200", false), "1920x1200");
        assert_eq!(clamp_match_monitor("2560x1600", false), "2560x1600");
        assert_eq!(clamp_match_monitor("1920x1200", true), "1920x1080");
        assert_eq!(clamp_match_monitor("2560x1600", true), "2560x1440");
        assert_eq!(clamp_match_monitor("2880x1800", false), "2560x1440");
        assert_eq!(clamp_match_monitor("3840x2400", false), "3840x2160");
        assert_eq!(clamp_match_monitor("2560x1080", false), "2560x1080");
        // Ultrawide must NEVER leak onto Series S!
        assert_eq!(clamp_match_monitor("3440x1440", true), "2560x1440");
        assert_eq!(clamp_match_monitor("2560x1080", true), "1920x1080");
        for series_s in [false, true] {
            assert_eq!(clamp_match_monitor("1366x768", series_s), "1280x720");
            assert_eq!(clamp_match_monitor("1360x768", series_s), "1280x720");
            assert_eq!(clamp_match_monitor("1600x900", series_s), "1600x900");
            assert_eq!(clamp_match_monitor("1400x1050", series_s), "1400x1050");
        }
    }

    #[test]
    fn mfg_detect_disables_unlocker_under_auto_for_skodar_and_frame_warp() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin/mfg"))?;
        fs::write(root.join("bin/mfg/MFGUnlocker.dll"), b"dll")?;
        let host = Host {
            gpu: discover::Hardware {
                vendor: Some(0x10de),
                gpu: Some("NVIDIA GeForce RTX 4090".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        // Normal DLSS -> auto enables when DLL present on non-RTX 50
        let normal = v06::Mfg::detect_with_context(root, "auto", &Map::new(), &host, false, false);
        assert_eq!(normal.flag.as_deref(), Some("1"));
        // Skodar -> MUST stay disabled even when DLL exists on disk!
        let skodar = v06::Mfg::detect_with_context(root, "auto", &Map::new(), &host, true, false);
        assert!(skodar.flag.is_none());
        // Frame Warp -> MUST stay disabled even when DLL exists on disk!
        let warp = v06::Mfg::detect_with_context(root, "auto", &Map::new(), &host, false, true);
        assert!(warp.flag.is_none());
        Ok(())
    }

    #[test]
    fn v07_menu_settings_and_pacing_have_one_owner() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut cfg = LmbConfig::default();
        cfg.display.vsync = true;
        cfg.display.set_hdr_brightness(1.5);
        cfg.graphics.sharpen_mode = "cas".into();
        cfg.display.frame_pacing = "auto_vrr".into();
        let mut host = Host::default();
        host.gpu.refresh = Some(144);
        let (vars, _) = v07_env(root.path(), &cfg, &host)?;
        for key in [
            "LARP_VSYNC",
            "LARP_SHARPEN_MODE",
            "LARP_SHARPENING",
            "LARP_HDR_BRIGHTNESS",
        ] {
            assert!(!vars.contains_key(key));
            cfg.overrides.insert(key.into(), "1".into());
        }
        assert!(!vars.contains_key("LARP_FRAME_RATE"));
        assert!(!vars.contains_key("LARP_FRAME_PACING"));
        cfg.overrides
            .insert("larp_frame_pacing".into(), "static".into());
        let (vars, _) = v07_env(root.path(), &cfg, &host)?;
        for key in [
            "LARP_VSYNC",
            "LARP_SHARPEN_MODE",
            "LARP_SHARPENING",
            "LARP_HDR_BRIGHTNESS",
        ] {
            assert_eq!(vars[key], "1");
        }
        assert_eq!(vars["LARP_FRAME_PACING"], "static");
        assert!(!vars.contains_key("LARP_FRAME_RATE"));
        Ok(())
    }

    #[test]
    fn v07_env_keeps_game_data_beside_the_launcher_unless_overridden() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let host = Host {
            local: Some(root.join("localapp")),
            ..Default::default()
        };
        let mut cfg = LmbConfig::default();
        let (vars, _) = v07_env(root, &cfg, &host)?;
        assert_eq!(Path::new(&vars["LARP_DATA_DIR"]), root.join("data"));
        assert!(!Path::new(&vars["LARP_DATA_DIR"]).starts_with(root.join("localapp")));

        cfg.overrides
            .insert("larp_data_dir".into(), "E:\\Saves\\larp".into());
        let (vars, _) = v07_env(root, &cfg, &host)?;
        assert_eq!(vars["LARP_DATA_DIR"], "E:\\Saves\\larp");

        cfg.overrides.insert("larp_data_dir".into(), String::new());
        let (vars, _) = v07_env(root, &cfg, &host)?;
        assert!(!vars.contains_key("LARP_DATA_DIR"));
        Ok(())
    }

    #[test]
    fn legacy_frame_warp_reports_its_conflict() -> Result<()> {
        let d = tempfile::tempdir()?;
        let legacy = legacy::load()?;
        let opt = Map::from([
            ("frame_warp".into(), "on".into()),
            ("streamline".into(), "on".into()),
        ]);
        let game = Map::from([("frame_generation".into(), "2x".into())]);
        let (preview, _) = preview(
            d.path(),
            &legacy,
            &opt,
            &game,
            &Map::new(),
            &Default::default(),
        )?;
        assert!(preview.findings.iter().any(|id| id == "fg.warp"));
        Ok(())
    }

    #[test]
    fn v07_leaves_display_overlay_and_dualsense_values_in_the_config() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let host = Host::default();
        let def = LmbConfig::default();
        let (base_vars, _) = v07_env(root, &def, &host)?;
        for menu_owned in [
            "LARP_SYNC_INTERVAL",
            "LARP_PERF_OVERLAY_STYLE",
            "LARP_PANEL_CORNER",
            "LARP_SHADER_TOAST",
        ] {
            assert!(
                !base_vars.contains_key(menu_owned),
                "default locked {menu_owned}"
            );
        }

        let mut cfg = def;
        cfg.display.sync_interval = 2;
        cfg.ui.perf_overlay_style = "classic".into();
        cfg.ui.panel_corner = "top-center".into();
        cfg.ui.shader_toast = false;
        cfg.controls.ds_speaker = false;
        cfg.controls.ds_speaker_gain = 12;
        let (vars, _) = v07_env(root, &cfg, &host)?;
        // Menu-owned settings travel via lmb.toml so live F10 controls remain unlocked.
        for menu_owned in [
            "LARP_SYNC_INTERVAL",
            "LARP_PERF_OVERLAY_STYLE",
            "LARP_PANEL_CORNER",
            "LARP_SHADER_TOAST",
        ] {
            assert!(
                !vars.contains_key(menu_owned),
                "normal setting locked {menu_owned}"
            );
        }
        assert!(!vars.contains_key("LARP_DS_SPEAKER"));
        assert!(!vars.contains_key("LARP_DS_SPEAKER_GAIN_DB"));
        Ok(())
    }

    #[test]
    fn v07_env_leaves_menu_owned_settings_to_lmb_toml() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let host = Host {
            local: Some(root.join("localapp")),
            ..Default::default()
        };
        let defaults = LmbConfig::default();
        let (baseline, _) = v07_env(root, &defaults, &host)?;

        let mut cfg = defaults.clone();
        cfg.ui.perf_overlay = "medium".into();
        cfg.ui.pad_chord = false;
        cfg.graphics.frame_generation = "2x".into();
        cfg.graphics.streamline = "on".into();
        cfg.graphics.upscaler = "dlss".into();
        cfg.graphics.upscaler_mode = "perf".into();
        cfg.graphics.reflex = "off".into();
        assert_ne!(cfg, defaults);
        let (vars, _) = v07_env(root, &cfg, &host)?;

        assert_eq!(vars, baseline);
        for locking in [
            "LARP_PERF_OVERLAY",
            "LARP_OVERLAY_PAD_CHORD",
            "LARP_FRAME_GENERATION",
            "LARP_FRAME_GENERATOR",
            "LARP_STREAMLINE",
            "LARP_UPSCALER",
            "LARP_UPSCALER_SCALE",
            "LARP_DLSS_RR_SCALE",
            "LARP_REFLEX",
        ] {
            assert!(!vars.contains_key(locking), "{locking}");
        }
        Ok(())
    }

    #[test]
    fn failed_cache_move_leaves_an_empty_destination_and_retry_publishes_every_file() -> Result<()>
    {
        let d = tempfile::tempdir()?;
        let src = d.path().join("original");
        let dst = d.path().join("chosen");
        slot_with_catalog_and_blobs(&src)?;
        for dir in ["dstorage", "images"] {
            fs::create_dir(src.join(dir))?;
            fs::write(src.join(dir).join("entry"), b"cached")?;
        }
        fs::create_dir(&dst)?;
        let before = files_under(&src)?;
        let plan = CacheMove::plan(d.path(), None, &src, &dst)?;
        let stage = plan.stage.as_ref().unwrap().path.clone();
        assert!(!slot_lock_path(&dst)?.exists());
        assert!(CacheMove::plan(d.path(), None, &src, &dst).is_err());
        let mut copies = 0;
        let failure = plan.copy_and_publish(|from, to| {
            assert!(fs::read_dir(&dst)?.next().is_none());
            copies += 1;
            if copies == 2 {
                fs::write(to, b"partial")?;
                return Err(std::io::Error::other("forced copy failure"));
            }
            fs::copy(from, to)
        });
        assert_eq!(failure.unwrap_err().to_string(), "forced copy failure");
        assert!(!stage.exists());
        assert!(fs::read_dir(&dst)?.next().is_none());
        assert_eq!(files_under(&src)?, before);

        // Simulate a crash before the previous staging folder was removed.
        fs::create_dir_all(stage.join("data"))?;
        fs::write(stage.join(".larp-cache-move-v1"), b"larp-cache-move-v1")?;
        fs::write(stage.join("data/partial"), b"partial")?;
        move_cache(&src, &dst)?;
        assert!(!stage.exists());
        assert_eq!(files_under(&dst)?, before);
        assert!(files_under(&src)?.is_empty());
        Ok(())
    }

    #[test]
    fn dynamic_cache_resolution_clear_and_move() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        let cfg = LmbConfig::default();

        // Default points to larp-more-better/cache-v07
        let def = resolved_cache_dir(root, &cfg, Some(&local));
        assert_eq!(def, local.join("larp-more-better/cache-v07"));

        // If v06 pack exists and v07 doesn't, automatically discovers & reuses v06
        let v06_pack = local.join("larp-epoch3-frontier/cache-v06");
        fs::create_dir_all(&v06_pack)?;
        fs::write(v06_pack.join("pack.data"), b"cached")?;
        assert_eq!(resolved_cache_dir(root, &cfg, Some(&local)), v06_pack);

        // Move cache to new dir and clear
        let moved_dst = root.join("moved-cache-v07");
        let copied = move_cache(&v06_pack, &moved_dst)?;
        assert_eq!(copied, 6);
        assert!(moved_dst.join("pack.data").is_file());
        assert_eq!(cache_size_bytes(&moved_dst), 6);
        assert!(move_cache(&moved_dst, &moved_dst.join("nested")).is_err());
        let port = portable_cache_dir(root, &cfg);
        assert_eq!(port, root.join("cache-v07"));
        let freed = clear_cache(&moved_dst)?;
        assert_eq!(freed, 6);
        assert_eq!(cache_size_bytes(&moved_dst), 0);
        assert!(!moved_dst.join("pack.data").exists());
        Ok(())
    }

    fn shaders<'a>(
        version: &'a str,
        cache_epoch: Option<&'a str>,
        shader_hash: Option<&'a str>,
    ) -> ReleaseShaders<'a> {
        ReleaseShaders {
            version,
            cache_epoch,
            shader_hash,
        }
    }

    #[test]
    fn cache_epoch_names_are_safe_folder_suffixes() {
        for good in ["v070", "v070-a", "v0.7.1_b", "9"] {
            assert!(valid_cache_epoch(good), "{good}");
        }
        for bad in [
            "",
            "-a",
            ".hidden",
            "v070.",
            "a/b",
            "a\\b",
            "..",
            "v070 a",
            "v070:a",
            "é",
            "abcdefghijklmnopqrstuvwxyz0123456",
        ] {
            assert!(!valid_cache_epoch(bad), "{bad}");
        }
        assert_eq!(shaders("v1", None, None).epoch(), "v070");
        assert_eq!(shaders("v1", Some("../cache"), None).epoch(), "v070");
        assert_eq!(shaders("v1", Some(" v070-a "), None).epoch(), "v070-a");
    }

    #[test]
    fn first_sight_of_a_cache_epoch_is_recorded_without_a_notice_or_a_new_cache() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        let reused = local.join("larp-epoch3-frontier/cache-v06");
        fs::create_dir_all(&reused)?;
        fs::write(reused.join("pack.data"), b"cached")?;
        let mut cfg = LmbConfig::default();
        let first = reconcile_cache_epoch(
            root,
            &mut cfg,
            shaders("v0.7.0", Some("v070-a"), Some("AA")),
            Some(&local),
        );
        assert_eq!(
            first,
            CacheReconcile {
                changed: true,
                notice: None,
                carry: None
            }
        );
        assert_eq!(cfg.meta.cache_epoch, "v070-a");
        assert_eq!(cfg.meta.shader_hash, "AA");
        assert_eq!(cfg.meta.last_version, "v0.7.0");
        assert!(cfg.meta.cache_slot.is_empty() && cfg.meta.old_cache_dir.is_empty());
        assert_eq!(resolved_cache_dir(root, &cfg, Some(&local)), reused);
        let again = reconcile_cache_epoch(
            root,
            &mut cfg,
            shaders("v0.7.0", Some("v070-a"), Some("AA")),
            Some(&local),
        );
        assert_eq!(again, CacheReconcile::default());
        let text = cfg.serialize();
        assert_eq!(LmbConfig::parse(&text)?, cfg);
        assert!(!LmbConfig::default().serialize().contains("cache_epoch"));
        assert!(!LmbConfig::default().serialize().contains("last_version"));
        Ok(())
    }

    #[test]
    fn changed_cache_epoch_rotates_only_the_managed_cache() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        let managed = local.join("larp-more-better");
        let v07 = managed.join("cache-v07");
        fs::create_dir_all(&v07)?;
        fs::write(v07.join("pack.data"), b"cached")?;
        let mut cfg = LmbConfig::default();
        reconcile_cache_epoch(
            root,
            &mut cfg,
            shaders("v0.7.0", None, Some("aa")),
            Some(&local),
        );
        assert_eq!(cfg.meta.cache_epoch, "v070");

        let same_hash = reconcile_cache_epoch(
            root,
            &mut cfg,
            shaders("v0.7.1", Some("v070-a"), Some("AA")),
            Some(&local),
        );
        assert!(!same_hash.changed);
        assert_eq!(
            same_hash.notice.as_deref(),
            Some(
                "Updated to v0.7.1 — saves, settings, and shader cache kept (no recompile needed)."
            )
        );
        assert_eq!(resolved_cache_dir(root, &cfg, Some(&local)), v07);
        shaders("v0.7.1", Some("v070-a"), Some("AA")).acknowledge(&mut cfg);

        let rotated = reconcile_cache_epoch(
            root,
            &mut cfg,
            shaders("v0.7.2", Some("v070-b"), Some("bb")),
            Some(&local),
        );
        assert!(rotated.changed);
        assert_eq!(
            rotated.notice.as_deref(),
            Some(
                "New shader version (v070-b) — started a fresh shader cache; old cache can be cleaned up in Tools."
            )
        );
        let fresh = managed.join("cache-v070-b");
        assert_eq!(resolved_cache_dir(root, &cfg, Some(&local)), fresh);
        assert_eq!(old_cache_dir(root, &cfg, Some(&local)), Some(v07.clone()));
        assert_eq!(cfg.meta.cache_epoch, "v070-a");
        let repeat = reconcile_cache_epoch(
            root,
            &mut cfg,
            shaders("v0.7.2", Some("v070-b"), Some("bb")),
            Some(&local),
        );
        assert!(!repeat.changed);
        assert_eq!(repeat.notice, rotated.notice);

        fs::create_dir_all(&fresh)?;
        fs::write(fresh.join("pack.data"), b"fresh")?;
        assert_eq!(remove_old_cache(&v07)?, 6);
        assert!(!v07.exists() && fresh.join("pack.data").is_file());

        for tampered in [
            fresh.clone(),
            local.join("larp-epoch3-frontier/cache-v06"),
            managed.join("cache-v06"),
            managed.clone(),
            root.join("saves"),
            root.join("nested/cache-v07"),
            PathBuf::from("cache-v07"),
        ] {
            cfg.meta.old_cache_dir = tampered.to_string_lossy().into_owned();
            assert_eq!(
                old_cache_dir(root, &cfg, Some(&local)),
                None,
                "{tampered:?}"
            );
        }

        let mut custom = LmbConfig::default();
        shaders("v0.7.0", Some("v070-a"), None).acknowledge(&mut custom);
        custom.meta.cache_dir = root.join("mine").to_string_lossy().into_owned();
        let kept = reconcile_cache_epoch(
            root,
            &mut custom,
            shaders("v0.7.1", Some("v070-b"), None),
            Some(&local),
        );
        assert_eq!(
            kept.notice.as_deref(),
            Some(
                "New shader version (v070-b) — custom shader cache folder kept; shaders recompile on next launch."
            )
        );
        assert_eq!(
            resolved_cache_dir(root, &custom, Some(&local)),
            root.join("mine")
        );
        let mut overridden = LmbConfig::default();
        shaders("v0.7.0", Some("v070-a"), None).acknowledge(&mut overridden);
        overridden
            .overrides
            .insert("LARP_CACHE_DIR".into(), "E:/pinned".into());
        reconcile_cache_epoch(
            root,
            &mut overridden,
            shaders("v0.7.1", Some("v070-b"), None),
            Some(&local),
        );
        assert_eq!(
            resolved_cache_dir(root, &overridden, Some(&local)),
            PathBuf::from("E:/pinned")
        );
        Ok(())
    }

    fn files_under(dir: &Path) -> Result<Vec<(String, Vec<u8>)>> {
        fn walk(base: &Path, dir: &Path, out: &mut Vec<(String, Vec<u8>)>) -> Result<()> {
            for entry in fs::read_dir(dir)? {
                let path = entry?.path();
                if path.is_dir() {
                    walk(base, &path, out)?;
                } else {
                    let name = path
                        .strip_prefix(base)?
                        .to_string_lossy()
                        .replace('\\', "/");
                    out.push((name, fs::read(&path)?));
                }
            }
            Ok(())
        }
        let mut out = Vec::new();
        if dir.is_dir() {
            walk(dir, dir, &mut out)?;
        }
        out.sort();
        Ok(out)
    }

    fn slot_with_catalog_and_blobs(dir: &Path) -> Result<()> {
        for (name, bytes) in [
            ("pack.data", &b"translated dxil pack"[..]),
            ("pack.index", b"pack index"),
            ("shaders/0a1b.dxil", b"translated shader"),
            ("pipelines/created-pipelines.bin", b"VICPSOS1 pipeline list"),
            ("pipelines/created-shaders.bin", b"shader container list"),
            ("pipelines/quad-pipelines.txt", b"quad keys"),
            ("pipelines/drawn-pipelines.txt", b"drawn keys"),
            ("pipelines/pipelines.pack", b"driver pipeline blobs"),
            ("dxcache/nv.bin", b"driver cache"),
        ] {
            let path = dir.join(name);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, bytes)?;
        }
        Ok(())
    }

    fn plan_rotation_from_v070_to_v080(
        root: &Path,
        local: &Path,
        cfg: &mut LmbConfig,
    ) -> CacheReconcile {
        shaders("v0.7.0", Some("v070-a"), Some("aa")).acknowledge(cfg);
        reconcile_cache_epoch(
            root,
            cfg,
            shaders("v0.8.0", Some("v080-a"), Some("bb")),
            Some(local),
        )
    }

    fn rotate_from_v070_to_v080(root: &Path, local: &Path, cfg: &mut LmbConfig) -> CacheReconcile {
        let rotated = plan_rotation_from_v070_to_v080(root, local, cfg);
        if let Some(carry) = rotated.carry.clone() {
            let _ = carry_now(carry);
        }
        rotated
    }

    fn finished(job: CarryJob) -> Result<LaunchClaim> {
        job.wait_until(Instant::now() + COPY_LIMIT)
            .map_err(|_| anyhow::anyhow!("the carry never finished"))?
    }

    fn carry_now(carry: CatalogCarry) -> Result<()> {
        finished(carry.start()?)?.carried
    }

    fn live_state() -> CarryState {
        CarryState::until(Instant::now() + COPY_LIMIT)
    }

    fn held(slot: &Path) -> Result<SlotLock> {
        SlotLock::claim(slot, Instant::now(), &live_state())
    }

    fn reload(cfg: &LmbConfig) -> LmbConfig {
        LmbConfig::from_document(larp_settings_core::toml::LmbDoc::parse(
            &cfg.document().to_toml(),
        ))
    }

    fn launch_into(slot: &Path, carry: Option<CatalogCarry>) -> LaunchSlot {
        LaunchSlot {
            dir: slot.into(),
            carry,
        }
    }

    fn catalog_of(dir: &Path, fill: u8, len: usize) -> Result<()> {
        fs::create_dir_all(dir.join(PIPELINE_CATALOG_DIR))?;
        for name in PIPELINE_CATALOG {
            fs::write(dir.join(PIPELINE_CATALOG_DIR).join(name), vec![fill; len])?;
        }
        Ok(())
    }

    #[test]
    fn a_planned_carry_copies_only_what_is_missing_and_then_skips_the_slot() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        let old = local.join("larp-more-better/cache-v07");
        slot_with_catalog_and_blobs(&old)?;
        let fresh = local.join("larp-more-better/cache-v080-a");
        let mut cfg = LmbConfig::default();

        let rotated = plan_rotation_from_v070_to_v080(root, &local, &mut cfg);
        let planned = CatalogCarry {
            from: old.clone(),
            into: fresh.clone(),
        };
        assert_eq!(rotated.carry, Some(planned.clone()));
        assert!(!fresh.exists());
        assert_eq!(
            fs::read_dir(local.join("larp-more-better"))?.count(),
            1,
            "planning must not create a lock or a slot"
        );

        let mut reopened = reload(&cfg);
        let retried = reconcile_cache_epoch(
            root,
            &mut reopened,
            shaders("v0.8.0", Some("v080-a"), Some("bb")),
            Some(&local),
        );
        assert!(!retried.changed);
        assert_eq!(retried.carry, Some(planned.clone()));

        fs::create_dir_all(fresh.join("pipelines"))?;
        fs::write(
            fresh.join("pipelines/created-shaders.bin"),
            b"written by a launch that got halfway",
        )?;
        assert_eq!(
            CatalogCarry::pending(root, &reopened, Some(&local)),
            Some(planned.clone())
        );

        let job = planned.start()?;
        while !job.worker.is_finished() {
            std::thread::sleep(RETRY_PAUSE);
        }
        assert_eq!(job.percent(), Some(100));
        finished(job)?.carried?;
        assert_eq!(
            files_under(&fresh)?,
            [
                (
                    "pipelines/created-pipelines.bin".to_owned(),
                    b"VICPSOS1 pipeline list".to_vec()
                ),
                (
                    "pipelines/created-shaders.bin".to_owned(),
                    b"written by a launch that got halfway".to_vec()
                ),
            ]
        );
        let copied = files_under(&fresh)?;
        let playing = held(&fresh)?;
        let again = finished(
            CatalogCarry::pending(root, &reopened, Some(&local))
                .context("carry still planned")?
                .start()?,
        )?;
        again.carried?;
        assert!(
            again._slot.is_none(),
            "a carry with nothing left to copy waited on the slot"
        );
        drop(playing);
        assert_eq!(files_under(&fresh)?, copied);

        reopened.meta.old_cache_dir = root.join("elsewhere").to_string_lossy().into_owned();
        fs::remove_dir_all(&fresh)?;
        assert_eq!(
            CatalogCarry::pending(root, &reopened, Some(&local)),
            None,
            "only a recorded managed slot is a carry source"
        );
        Ok(())
    }

    #[test]
    fn publish_never_replaces_a_catalog_written_while_the_copy_ran() -> Result<()> {
        let d = tempfile::tempdir()?;
        let slot = d.path().join("cache-v080-a");
        let into = slot.join("pipelines");
        fs::create_dir_all(&into)?;
        let source = d.path().join("old.bin");
        fs::write(&source, b"carried from the old slot")?;
        let target = into.join(PIPELINE_CATALOG[0]);
        let state = live_state();

        let partial = next_partial(&into, PIPELINE_CATALOG[0]);
        stage_catalog_file(&source, &partial, &state)?;
        assert_eq!(fs::read(&partial)?, b"carried from the old slot");
        fs::write(&target, b"written by the engine meanwhile")?;
        assert!(!state.publish(&partial, &target)?);
        assert_eq!(fs::read(&target)?, b"written by the engine meanwhile");
        assert_eq!(
            files_under(&into)?,
            [(
                PIPELINE_CATALOG[0].to_owned(),
                b"written by the engine meanwhile".to_vec()
            )]
        );

        fs::remove_file(&target)?;
        let partial = next_partial(&into, PIPELINE_CATALOG[0]);
        stage_catalog_file(&source, &partial, &state)?;
        assert!(state.publish(&partial, &target)?);
        assert_eq!(
            files_under(&into)?,
            [(
                PIPELINE_CATALOG[0].to_owned(),
                b"carried from the old slot".to_vec()
            )]
        );
        Ok(())
    }

    #[test]
    fn only_numbered_partials_of_the_two_catalogs_are_recognized() -> Result<()> {
        assert_eq!(
            partial_name("created-pipelines.bin", 4100, 7),
            "created-pipelines.bin.pid-4100.seq-7.carrying"
        );
        for partial in [
            partial_name("created-pipelines.bin", 4100, 0),
            partial_name("created-shaders.bin", 1, u64::MAX),
        ] {
            assert!(is_partial(&partial), "{partial}");
        }
        for kept in [
            "created-pipelines.bin",
            "created-shaders.bin",
            "pipelines.pack",
            "created-shaders.bin.carrying",
            "created-shaders.bin.4100.7.carrying",
            "created-shaders.bin.pid-.seq-7.carrying",
            "created-shaders.bin.pid-4100.seq-.carrying",
            "created-shaders.bin.pid-4100.seq-7x.carrying",
            "created-shaders.bin.pid-41 00.seq-7.carrying",
            "created-shaders.bin.pid-4100.seq-7.carrying.bak",
            "created-shaders.bin.backup.pid-4100.seq-7.carrying",
            "quad-pipelines.txt.pid-4100.seq-7.carrying",
        ] {
            assert!(!is_partial(kept), "{kept}");
        }

        let d = tempfile::tempdir()?;
        let slot = d.path().join("cache-v080-a");
        let into = slot.join("pipelines");
        fs::create_dir_all(&into)?;
        let name = PIPELINE_CATALOG[1];
        let target = into.join(name);
        let state = live_state();
        let (first_source, second_source) = (d.path().join("first"), d.path().join("second"));
        fs::write(&first_source, b"first launcher")?;
        fs::write(&second_source, b"second launcher")?;

        let (first, second) = (next_partial(&into, name), next_partial(&into, name));
        assert_ne!(first, second);
        stage_catalog_file(&first_source, &first, &state)?;
        stage_catalog_file(&second_source, &second, &state)?;
        assert_eq!(fs::read(&first)?, b"first launcher");
        assert_eq!(fs::read(&second)?, b"second launcher");

        assert!(state.publish(&first, &target)?);
        assert!(!state.publish(&second, &target)?);
        assert_eq!(
            files_under(&into)?,
            [(name.to_owned(), b"first launcher".to_vec())]
        );

        let taken = next_partial(&into, name);
        fs::write(&taken, b"left by an earlier process with this id")?;
        assert!(stage_catalog_file(&first_source, &taken, &state).is_err());
        assert_eq!(
            fs::read(&taken)?,
            b"left by an earlier process with this id",
            "a stage that never created its file must not delete one"
        );
        Ok(())
    }

    #[test]
    fn concurrent_carries_into_one_slot_leave_one_whole_catalog() -> Result<()> {
        let d = tempfile::tempdir()?;
        let managed = d.path().join("LocalAppData/larp-more-better");
        let fresh = managed.join("cache-v080-a");
        let carries: Vec<CatalogCarry> = (1..=8u8)
            .map(|launcher| {
                let old = managed.join(format!("cache-old{launcher}"));
                catalog_of(&old, launcher, 300_000)?;
                CatalogCarry::between(&old, &fresh).context("carry planned")
            })
            .collect::<Result<_>>()?;
        let start = std::sync::Barrier::new(carries.len());
        let outcomes: Vec<Result<()>> = std::thread::scope(|scope| {
            let runs: Vec<_> = carries
                .into_iter()
                .map(|carry| {
                    let start = &start;
                    scope.spawn(move || {
                        start.wait();
                        carry_now(carry)
                    })
                })
                .collect();
            runs.into_iter()
                .map(|run| run.join().expect("carry thread"))
                .collect()
        });
        assert!(outcomes.iter().any(Result::is_ok));
        for refused in outcomes.iter().filter_map(|outcome| outcome.as_ref().err()) {
            assert_eq!(
                refused.to_string(),
                "another launcher is using this shader cache"
            );
        }

        let carried = files_under(&fresh)?;
        assert_eq!(
            carried
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            [
                "pipelines/created-pipelines.bin",
                "pipelines/created-shaders.bin"
            ]
        );
        let launcher = carried[0].1[0];
        assert!((1..=8).contains(&launcher));
        for (name, bytes) in &carried {
            assert_eq!(bytes.len(), 300_000, "{name}");
            assert!(bytes.iter().all(|byte| *byte == launcher), "{name}");
        }
        Ok(())
    }

    #[test]
    fn a_launch_takes_the_slot_after_a_running_carry_and_keeps_later_carries_out() -> Result<()> {
        let d = tempfile::tempdir()?;
        let managed = d.path().join("LocalAppData/larp-more-better");
        let old = managed.join("cache-v07");
        let fresh = managed.join("cache-v080-a");
        catalog_of(&old, 7, 4096)?;
        let carry = CatalogCarry::between(&old, &fresh).context("carry planned")?;

        let (holding, held_slot) = std::sync::mpsc::channel();
        let (resume, stalled) = std::sync::mpsc::channel::<()>();
        let job = CarryJob::spawn(fresh.clone(), Duration::ZERO, COPY_LIMIT, || true, {
            let carry = carry.clone();
            move |state| {
                let _ = holding.send(());
                let _ = stalled.recv();
                carry.copy_missing(state)
            }
        })?;
        held_slot.recv_timeout(Duration::from_secs(30))?;
        let (launched, launch) = std::sync::mpsc::channel();
        let launcher = {
            let fresh = fresh.clone();
            std::thread::spawn(move || {
                let claim = launch_into(&fresh, None).claim_within(Duration::from_secs(30));
                let seen = files_under(&fresh).map(|files| files.len());
                let _ = launched.send(seen);
                claim
            })
        };
        assert!(
            launch.recv_timeout(Duration::from_millis(300)).is_err(),
            "the launch went ahead while the carry held the slot"
        );
        resume.send(())?;
        finished(job)?.carried?;
        assert_eq!(
            launch.recv_timeout(Duration::from_secs(30))??,
            2,
            "the launch started before both catalogs were published"
        );
        let running = launcher.join().expect("launch thread")?;

        fs::remove_file(fresh.join("pipelines/created-shaders.bin"))?;
        assert_eq!(
            carry_now(carry.clone()).unwrap_err().to_string(),
            "another launcher is using this shader cache"
        );
        assert_eq!(files_under(&fresh)?.len(), 1);
        assert_eq!(
            launch_into(&fresh, None)
                .claim_within(Duration::from_millis(100))
                .unwrap_err()
                .to_string(),
            "another launcher is using this shader cache"
        );

        drop(running);
        carry_now(carry)?;
        assert_eq!(files_under(&fresh)?.len(), 2);
        Ok(())
    }

    #[test]
    fn only_a_launch_that_carries_sweeps_what_a_crash_left() -> Result<()> {
        let d = tempfile::tempdir()?;
        let managed = d.path().join("LocalAppData/larp-more-better");
        let old = managed.join("cache-v07");
        let fresh = managed.join("cache-v080-a");
        catalog_of(&old, 7, 4096)?;
        fs::create_dir_all(fresh.join("pipelines"))?;
        let crashed = fresh
            .join("pipelines")
            .join(partial_name(PIPELINE_CATALOG[0], 1, 0));
        let foreign = fresh.join("pipelines/created-shaders.bin.carrying");
        fs::write(&crashed, b"half a copy from a killed launcher")?;
        fs::write(&foreign, b"not a file this launcher names")?;
        let leftovers = files_under(&fresh)?;

        let claim = launch_into(&fresh, None).claim()?;
        claim.carried?;
        assert!(claim._slot.is_some());
        assert_eq!(
            files_under(&fresh)?,
            leftovers,
            "a launch with nothing to carry touched the catalog folder"
        );
        drop(claim._slot);

        let claim = launch_into(&fresh, CatalogCarry::between(&old, &fresh)).claim()?;
        claim.carried?;
        assert!(!crashed.exists());
        assert_eq!(
            files_under(&fresh)?
                .into_iter()
                .map(|(name, bytes)| (name, bytes.len()))
                .collect::<Vec<_>>(),
            [
                ("pipelines/created-pipelines.bin".to_owned(), 4096),
                ("pipelines/created-shaders.bin".to_owned(), 4096),
                ("pipelines/created-shaders.bin.carrying".to_owned(), 30),
            ]
        );
        Ok(())
    }

    #[test]
    fn a_launch_refuses_when_the_slot_lock_cannot_be_taken() -> Result<()> {
        let d = tempfile::tempdir()?;
        let managed = d.path().join("LocalAppData/larp-more-better");
        let fresh = managed.join("cache-v080-a");
        fs::create_dir_all(slot_lock_path(&fresh)?)?;
        assert!(
            launch_into(&fresh, None)
                .claim_within(Duration::from_millis(100))
                .is_err(),
            "a lock that cannot be opened must not let the launch through"
        );
        fs::remove_dir(slot_lock_path(&fresh)?)?;

        let held = held(&fresh)?;
        assert_eq!(
            launch_into(&fresh, None)
                .claim_within(Duration::from_millis(100))
                .unwrap_err()
                .to_string(),
            "another launcher is using this shader cache"
        );
        drop(held);
        assert!(launch_into(&fresh, None).claim()?._slot.is_some());

        #[cfg(unix)]
        {
            let linked = managed.join("cache-v080-b");
            fs::create_dir_all(d.path().join("elsewhere"))?;
            std::os::unix::fs::symlink(d.path().join("elsewhere"), &linked)?;
            let claim = launch_into(&linked, None).claim()?;
            assert!(claim._slot.is_none() && claim.carried.is_ok());
            assert!(!slot_lock_path(&linked)?.exists());
        }
        Ok(())
    }

    #[test]
    fn a_stalled_carry_keeps_the_slot_through_stop_and_never_publishes_after_it() -> Result<()> {
        let d = tempfile::tempdir()?;
        let managed = d.path().join("LocalAppData/larp-more-better");
        let old = managed.join("cache-v07");
        let fresh = managed.join("cache-v080-a");
        catalog_of(&old, 7, 3 << 20)?;
        let carry = CatalogCarry::between(&old, &fresh).context("carry planned")?;

        let (job, resume) = CarryJob::stalled(carry.clone(), COPY_LIMIT)?;
        let asked = Instant::now();
        let job = job
            .stop()
            .expect_err("stop reported a stalled carry as finished");
        assert!(asked.elapsed() >= STOP_WAIT);
        assert_eq!(
            launch_into(&fresh, None)
                .claim_within(Duration::from_millis(100))
                .unwrap_err()
                .to_string(),
            "another launcher is using this shader cache",
            "the slot was handed over while the stopped carry still owned it"
        );

        resume.send(())?;
        let claim = finished(job)?;
        assert_eq!(
            claim.carried.unwrap_err().to_string(),
            "the pipeline catalog copy was cancelled"
        );
        assert_eq!(files_under(&fresh)?, [], "a stopped carry published");
        drop(claim._slot);
        assert!(launch_into(&fresh, None).claim()?._slot.is_some());
        carry_now(carry)?;
        assert_eq!(files_under(&fresh)?.len(), 2);
        Ok(())
    }

    #[test]
    fn a_carry_past_its_deadline_publishes_nothing_even_unpolled() -> Result<()> {
        let d = tempfile::tempdir()?;
        let managed = d.path().join("LocalAppData/larp-more-better");
        let old = managed.join("cache-v07");
        let fresh = managed.join("cache-v080-a");
        catalog_of(&old, 7, 4096)?;
        let carry = CatalogCarry::between(&old, &fresh).context("carry planned")?;

        let (job, resume) = CarryJob::stalled(carry, Duration::from_millis(50))?;
        std::thread::sleep(Duration::from_millis(100));
        resume.send(())?;
        let claim = finished(job)?;
        assert_eq!(
            claim.carried.unwrap_err().to_string(),
            "the pipeline catalog copy did not finish in time"
        );
        assert_eq!(files_under(&fresh)?, []);

        let into = fresh.join(PIPELINE_CATALOG_DIR);
        fs::create_dir_all(&into)?;
        let partial = next_partial(&into, PIPELINE_CATALOG[0]);
        let source = old.join(PIPELINE_CATALOG_DIR).join(PIPELINE_CATALOG[0]);
        stage_catalog_file(&source, &partial, &live_state())?;
        assert_eq!(
            CarryState::until(Instant::now())
                .publish(&partial, &into.join(PIPELINE_CATALOG[0]))
                .unwrap_err()
                .to_string(),
            "the pipeline catalog copy did not finish in time"
        );
        assert_eq!(
            files_under(&fresh)?,
            [],
            "a staged copy published past its deadline"
        );
        Ok(())
    }

    fn outlive(job: &CarryJob) {
        while job.state.live().is_ok() {
            std::thread::sleep(RETRY_PAUSE);
        }
    }

    #[test]
    fn a_claim_won_after_its_deadline_frees_the_slot_and_is_never_handed_off() -> Result<()> {
        let d = tempfile::tempdir()?;
        let fresh = d.path().join("LocalAppData/larp-more-better/cache-v080-a");
        let expired = CarryState::until(Instant::now());
        assert_eq!(
            SlotLock::claim(&fresh, Instant::now() + COPY_LIMIT, &expired)
                .unwrap_err()
                .to_string(),
            "the pipeline catalog copy did not finish in time"
        );
        drop(held(&fresh)?);

        let (holding, held_slot) = std::sync::mpsc::channel();
        let (resume, stalled) = std::sync::mpsc::channel::<()>();
        let job = CarryJob::spawn(
            fresh.clone(),
            Duration::ZERO,
            Duration::from_millis(50),
            || true,
            move |_| {
                let _ = holding.send(());
                let _ = stalled.recv();
                Ok(())
            },
        )?;
        held_slot.recv_timeout(Duration::from_secs(30))?;
        outlive(&job);
        resume.send(())?;
        assert_eq!(
            job.hand_off(Instant::now() + Duration::from_secs(30))
                .unwrap_err()
                .to_string(),
            "the shader cache did not respond in time"
        );
        drop(held(&fresh)?);
        Ok(())
    }

    #[test]
    fn catalog_discovery_runs_in_the_worker_under_its_deadline() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        let old = local.join("larp-more-better/cache-v07");
        let fresh = local.join("larp-more-better/cache-v080-a");
        fs::create_dir_all(&old)?;
        let mut cfg = LmbConfig::default();
        let planned = plan_rotation_from_v070_to_v080(root, &local, &mut cfg)
            .carry
            .context("the carry was not planned before any catalog existed")?;
        catalog_of(&old, 7, 4096)?;
        let claim = LaunchSlot::of(root, &cfg, Some(&local), Some(planned))
            .context("managed slot")?
            .claim()?;
        claim.carried?;
        assert_eq!(files_under(&fresh)?.len(), 2);
        drop(claim._slot);

        let caller = std::thread::current().id();
        let (seen, discovering) = std::sync::mpsc::channel();
        let (resume, stalled) = std::sync::mpsc::channel::<()>();
        let job = CarryJob::spawn(
            fresh.clone(),
            Duration::ZERO,
            Duration::from_millis(50),
            move || {
                let _ = seen.send(std::thread::current().id());
                let _ = stalled.recv();
                true
            },
            |_| Ok(()),
        )?;
        assert_ne!(discovering.recv_timeout(Duration::from_secs(30))?, caller);
        outlive(&job);
        resume.send(())?;
        assert_eq!(
            finished(job).unwrap_err().to_string(),
            "the pipeline catalog copy did not finish in time"
        );
        drop(held(&fresh)?);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn a_slot_that_fails_its_safety_check_never_runs_the_carry() -> Result<()> {
        let d = tempfile::tempdir()?;
        let managed = d.path().join("LocalAppData/larp-more-better");
        let old = managed.join("cache-v07");
        catalog_of(&old, 7, 4096)?;
        let elsewhere = d.path().join("elsewhere");
        fs::create_dir_all(&elsewhere)?;
        let linked = managed.join("cache-v080-b");
        std::os::unix::fs::symlink(&elsewhere, &linked)?;
        let run_on = |slot: &Path| -> Result<(LaunchClaim, bool)> {
            let ran = Arc::new(AtomicBool::new(false));
            let job = CarryJob::spawn(slot.into(), Duration::ZERO, COPY_LIMIT, || true, {
                let ran = ran.clone();
                move |_| {
                    ran.store(true, Ordering::SeqCst);
                    Ok(())
                }
            })?;
            let claim = finished(job)?;
            Ok((claim, ran.load(Ordering::SeqCst)))
        };

        let (claim, ran) = run_on(&linked)?;
        assert!(!ran, "carry work ran without the slot lock");
        assert!(claim._slot.is_none() && claim.carried.is_ok());
        assert!(!slot_lock_path(&linked)?.exists());
        launch_into(&linked, CatalogCarry::between(&old, &linked))
            .claim()?
            .carried?;
        assert_eq!(files_under(&elsewhere)?, []);

        let (claim, ran) = run_on(&managed.join("cache-v080-a"))?;
        assert!(ran && claim._slot.is_some());
        Ok(())
    }

    #[test]
    fn a_cancel_between_staging_and_publishing_drops_the_staged_copy() -> Result<()> {
        let d = tempfile::tempdir()?;
        let slot = d.path().join("cache-v080-a");
        let into = slot.join("pipelines");
        fs::create_dir_all(&into)?;
        let source = d.path().join("old.bin");
        fs::write(&source, b"carried from the old slot")?;
        let target = into.join(PIPELINE_CATALOG[0]);
        let state = live_state();

        let partial = next_partial(&into, PIPELINE_CATALOG[0]);
        stage_catalog_file(&source, &partial, &state)?;
        state.cancelled.store(true, Ordering::SeqCst);
        assert_eq!(
            state.publish(&partial, &target).unwrap_err().to_string(),
            "the pipeline catalog copy was cancelled"
        );
        assert_eq!(files_under(&slot)?, []);
        assert_eq!(
            stage_catalog_file(&source, &partial, &state)
                .unwrap_err()
                .to_string(),
            "the pipeline catalog copy was cancelled"
        );
        assert_eq!(files_under(&slot)?, []);
        Ok(())
    }

    #[test]
    fn a_legacy_cache_carry_survives_a_save_and_runs_on_the_retry() -> Result<()> {
        for prior in [
            "larp-more-better/cache-v06",
            "larp-epoch3-frontier/cache-v06",
        ] {
            let d = tempfile::tempdir()?;
            let root = d.path();
            let local = root.join("LocalAppData");
            let old = local.join(prior);
            slot_with_catalog_and_blobs(&old)?;
            let old_files = files_under(&old)?;
            let fresh = local.join("larp-more-better/cache-v080-a");
            let planned = CatalogCarry {
                from: old.clone(),
                into: fresh.clone(),
            };
            let mut cfg = LmbConfig::default();

            let rotated = plan_rotation_from_v070_to_v080(root, &local, &mut cfg);
            assert_eq!(rotated.carry, Some(planned.clone()), "{prior}");
            assert_eq!(old_cache_dir(root, &cfg, Some(&local)), None, "{prior}");

            let mut reopened = reload(&cfg);
            let retried = reconcile_cache_epoch(
                root,
                &mut reopened,
                shaders("v0.8.0", Some("v080-a"), Some("bb")),
                Some(&local),
            );
            assert!(!retried.changed, "{prior}");
            assert_eq!(
                retried.carry,
                Some(planned),
                "{prior}: the carry did not survive the save"
            );
            assert_eq!(
                old_cache_dir(root, &reopened, Some(&local)),
                None,
                "{prior}"
            );

            let claim = LaunchSlot::of(root, &reopened, Some(&local), retried.carry)
                .context("managed slot")?
                .claim()?;
            claim.carried?;
            assert_eq!(
                files_under(&fresh)?,
                [
                    (
                        "pipelines/created-pipelines.bin".to_owned(),
                        b"VICPSOS1 pipeline list".to_vec()
                    ),
                    (
                        "pipelines/created-shaders.bin".to_owned(),
                        b"shader container list".to_vec()
                    ),
                ],
                "{prior}"
            );
            assert_eq!(files_under(&old)?, old_files, "{prior}");
            drop(claim._slot);

            let mut settled = reload(&reopened);
            let again = reconcile_cache_epoch(
                root,
                &mut settled,
                shaders("v0.8.0", Some("v080-a"), Some("bb")),
                Some(&local),
            );
            let carried = files_under(&fresh)?;
            let claim = LaunchSlot::of(root, &settled, Some(&local), again.carry)
                .context("managed slot")?
                .claim()?;
            claim.carried?;
            assert_eq!(files_under(&fresh)?, carried, "{prior}");
        }
        Ok(())
    }

    #[test]
    fn rotation_carries_only_the_pipeline_catalog_into_the_fresh_slot() -> Result<()> {
        for prior in [
            "larp-more-better/cache-v07",
            "larp-more-better/cache-v06",
            "larp-epoch3-frontier/cache-v06",
        ] {
            let d = tempfile::tempdir()?;
            let root = d.path();
            let local = root.join("LocalAppData");
            let old = local.join(prior);
            slot_with_catalog_and_blobs(&old)?;
            let old_files = files_under(&old)?;
            let mut cfg = LmbConfig::default();

            let rotated = rotate_from_v070_to_v080(root, &local, &mut cfg);
            assert!(rotated.changed, "{prior}");
            let fresh = local.join("larp-more-better/cache-v080-a");
            assert_eq!(resolved_cache_dir(root, &cfg, Some(&local)), fresh);
            assert_eq!(cfg.meta.cache_slot, "v080-a");
            assert_eq!(cfg.meta.cache_epoch, "v070-a", "{prior}");
            assert_eq!(cfg.meta.shader_hash, "aa", "{prior}");
            assert_eq!(
                files_under(&fresh)?,
                [
                    (
                        "pipelines/created-pipelines.bin".to_owned(),
                        b"VICPSOS1 pipeline list".to_vec()
                    ),
                    (
                        "pipelines/created-shaders.bin".to_owned(),
                        b"shader container list".to_vec()
                    ),
                ],
                "{prior}"
            );
            assert_eq!(files_under(&old)?, old_files, "{prior}");
        }
        Ok(())
    }

    #[test]
    fn rotation_never_overwrites_a_catalog_file_the_fresh_slot_already_has() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        slot_with_catalog_and_blobs(&local.join("larp-more-better/cache-v07"))?;
        let fresh = local.join("larp-more-better/cache-v080-a");
        fs::create_dir_all(fresh.join("pipelines"))?;
        fs::write(
            fresh.join("pipelines/created-pipelines.bin"),
            b"written by v0.8.0",
        )?;
        fs::write(
            fresh
                .join("pipelines")
                .join(partial_name(PIPELINE_CATALOG[1], 1, 0)),
            b"half a copy from a crashed run",
        )?;
        let mut cfg = LmbConfig::default();

        assert!(rotate_from_v070_to_v080(root, &local, &mut cfg).changed);
        assert_eq!(
            files_under(&fresh)?,
            [
                (
                    "pipelines/created-pipelines.bin".to_owned(),
                    b"written by v0.8.0".to_vec()
                ),
                (
                    "pipelines/created-shaders.bin".to_owned(),
                    b"shader container list".to_vec()
                ),
            ]
        );
        Ok(())
    }

    #[test]
    fn rotation_without_a_usable_catalog_still_starts_the_fresh_slot() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        let old = local.join("larp-more-better/cache-v07");
        fs::create_dir_all(old.join("pipelines"))?;
        fs::write(old.join("pack.data"), b"cached")?;
        fs::write(
            old.join("pipelines/created-shaders.bin"),
            b"shader container list",
        )?;
        #[cfg(unix)]
        {
            fs::write(root.join("elsewhere.bin"), b"not a catalog")?;
            std::os::unix::fs::symlink(
                root.join("elsewhere.bin"),
                old.join("pipelines/created-pipelines.bin"),
            )?;
        }
        let mut cfg = LmbConfig::default();

        let rotated = rotate_from_v070_to_v080(root, &local, &mut cfg);
        assert!(rotated.changed);
        let fresh = local.join("larp-more-better/cache-v080-a");
        assert_eq!(resolved_cache_dir(root, &cfg, Some(&local)), fresh);
        assert_eq!(old_cache_dir(root, &cfg, Some(&local)), Some(old));
        let carried: Vec<String> = files_under(&fresh)?
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        #[cfg(unix)]
        assert_eq!(carried, [String::new(); 0]);
        #[cfg(not(unix))]
        assert_eq!(carried, ["pipelines/created-shaders.bin"]);

        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        let mut cfg = LmbConfig::default();
        assert!(rotate_from_v070_to_v080(root, &local, &mut cfg).changed);
        assert_eq!(cfg.meta.cache_slot, "v080-a");
        assert!(!local.join("larp-more-better/cache-v080-a").exists());
        Ok(())
    }

    #[test]
    fn a_custom_cache_folder_gets_no_catalog_copied_beside_it() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let local = root.join("LocalAppData");
        slot_with_catalog_and_blobs(&local.join("larp-more-better/cache-v07"))?;
        let mut cfg = LmbConfig::default();
        cfg.meta.cache_dir = root.join("mine").to_string_lossy().into_owned();
        let rotated = rotate_from_v070_to_v080(root, &local, &mut cfg);
        assert!(rotated.changed && rotated.carry.is_none());
        assert!(!local.join("larp-more-better/cache-v080-a").exists());
        assert!(LaunchSlot::of(root, &cfg, Some(&local), None).is_none());
        assert_eq!(
            fs::read_dir(local.join("larp-more-better"))?.count(),
            1,
            "a custom cache folder gets no slot lock"
        );
        Ok(())
    }
}

#[test]
fn option_domains_and_overrides() -> Result<()> {
    let l = legacy::load()?;
    for (k, [_default, pattern]) in &l.plan.options {
        regex::Regex::new(pattern).with_context(|| k.clone())?;
    }
    let d = tempfile::tempdir()?;
    let mut h = Host {
        logical: 12,
        ..Default::default()
    };
    h.gpu.vendor = Some(0x1002);
    h.inherited.insert("LARP_TABLE_MEMO".into(), "9".into());
    h.inherited.insert("LARP_OTHER".into(), "stray".into());
    let env = overrides(&Ini::decode(
        b"Other=x=y\rLARP_FRAME_RATE=165\nFOO=rm\nfoo=\n9bad=1\nLARP_UNKNOWN=works # note",
    )?);
    let (got, warnings) = scoped_env(d.path(), &l, &Map::new(), &Map::new(), &env, &h)?;
    assert_eq!(got["LARP_FRAME_RATE"], "165");
    assert_eq!(got["OTHER"], "x=y");
    assert_eq!(got["LARP_SUBRENDER_WORKERS"], "5");
    assert_eq!(got["LARP_UNKNOWN"], "works");
    assert_eq!(got["LARP_TABLE_MEMO"], "9");
    assert_eq!(got["LARP_RT_OWN_COMPACTION"], "0");
    assert!(
        !got.contains_key("FOO") && !got.contains_key("9BAD") && !got.contains_key("LARP_OTHER")
    );
    assert!(warnings.iter().any(|s| s.contains("LARP_UNKNOWN")));
    Ok(())
}

#[test]
fn legacy_rr_rt_blend_off_exports_explicit_off_and_auto_omits() -> Result<()> {
    let d = tempfile::tempdir()?;
    let l = legacy::load()?;
    let h = Host::default();
    let game = Map::from([("upscaler".into(), "dlss-rr".into())]);

    let mut opts_off = l.plan.shipped.clone();
    opts_off.insert("rr_rt_blend".into(), "off".into());
    let (got_off, _) = scoped_env(d.path(), &l, &opts_off, &game, &Map::new(), &h)?;
    assert_eq!(
        got_off.get("LARP_RR_RT_BLEND").map(String::as_str),
        Some("off")
    );
    assert_eq!(
        got_off.get("LARP_RR_HIT_DISTANCE").map(String::as_str),
        Some("1")
    );

    let mut opts_auto = l.plan.shipped.clone();
    opts_auto.insert("rr_rt_blend".into(), "auto".into());
    let (got_auto, _) = scoped_env(d.path(), &l, &opts_auto, &game, &Map::new(), &h)?;
    assert!(!got_auto.contains_key("LARP_RR_RT_BLEND"));
    Ok(())
}

#[test]
fn low_spec_preset_preserves_explicit_memory_overrides_only() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    let host = Host::default();

    let mut cfg = LmbConfig::default();
    cfg.apply_profile("low-spec")?;
    assert_eq!(cfg.graphics.stream_budget, 3600);
    assert_eq!(cfg.graphics.upscaler, "dlss");
    assert_eq!(cfg.graphics.upscaler_mode, "quality");
    assert_eq!(cfg.graphics.rr_rt_blend, "off");

    let (env, _) = v07_env(root, &cfg, &host)?;
    // MIMALLOC_PURGE_DELAY stays unset so the engine's <=16 GiB detector uses 10 ms.
    assert!(!env.contains_key("MIMALLOC_PURGE_DELAY"));
    assert!(!env.contains_key("LARP_LARGE_PAGES"));

    // User [overrides] always wins (empty value unsets cleanly)
    cfg.overrides
        .insert("MIMALLOC_PURGE_DELAY".into(), "10".into());
    cfg.overrides
        .insert("LARP_LARGE_PAGES".into(), String::new());
    let (overridden, _) = v07_env(root, &cfg, &host)?;
    assert_eq!(
        overridden.get("MIMALLOC_PURGE_DELAY").map(String::as_str),
        Some("10")
    );
    assert!(!overridden.contains_key("LARP_LARGE_PAGES"));

    // Switching away from low-spec stops exporting those vars
    cfg.overrides.clear();
    cfg.apply_profile("ps5-pro")?;
    let (ps5_env, _) = v07_env(root, &cfg, &host)?;
    assert!(!ps5_env.contains_key("MIMALLOC_PURGE_DELAY"));
    assert!(!ps5_env.contains_key("LARP_LARGE_PAGES"));
    Ok(())
}

#[test]
fn v07_keeps_xess_fg_and_dlss_nr_in_the_config() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    let host = Host::default();

    // Default config leaves LARP_DLSS_NR and LARP_XESS_FG unset.
    let base = LmbConfig::default();
    let (base_env, _) = v07_env(root, &base, &host)?;
    assert!(!base_env.contains_key("LARP_DLSS_NR"));
    assert!(!base_env.contains_key("LARP_XESS_FG"));

    // XeSS FG is menu-owned in lmb.toml; v07_env never exports locking LARP_XESS_FG.
    for fg in ["off", "2x", "3x", "4x", "6x"] {
        let mut cfg = LmbConfig::default();
        cfg.graphics.frame_generator = "xess".into();
        cfg.graphics.frame_generation = fg.into();
        cfg.graphics.xess_fg = "auto".into();
        let (env, _) = v07_env(root, &cfg, &host)?;
        assert!(
            !env.contains_key("LARP_XESS_FG"),
            "must not lock LARP_XESS_FG for {fg}"
        );
    }

    // Opt-in DLSS 5 and installed SDK binaries do not inject engine settings.
    let nr_dir = root.join("dlssnr");
    fs::create_dir_all(&nr_dir)?;
    fs::write(nr_dir.join("nvngx_dlssnr.dll"), b"signed")?;
    let mut cfg = LmbConfig::default();
    cfg.graphics.dlss_nr = true;
    cfg.graphics.dlss_nr_build = "fp8".into();
    let (env, _) = v07_env(root, &cfg, &host)?;
    assert!(!env.contains_key("LARP_DLSS_NR"));
    assert!(!env.contains_key("LARP_DLSS_NR_BUILD"));
    assert!(!env.contains_key("LARP_DLSS_NR_PATH"));
    Ok(())
}

#[test]
fn v07_env_exports_only_paths_shader_controls_guards_and_overrides() -> Result<()> {
    use larp_settings_core::{
        registry::{Kind, REGISTRY},
        toml::LmbDoc,
    };

    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut doc = LmbDoc::new();
    for def in REGISTRY {
        let value = match def.kind {
            Kind::Bool if def.default == "on" => "off",
            Kind::Bool => "on",
            Kind::Enum(choices) => choices
                .iter()
                .find(|choice| choice.text != def.default)
                .map_or(def.default, |choice| choice.text),
            _ => def.default,
        };
        doc.set(def.section, def.key, value);
    }
    doc.set("graphics", "prewarm_tier", "smart");
    doc.set("display", "monitor", "2");
    let mut cfg = LmbConfig::from_document(doc);
    let mut host = Host::default();
    host.gpu.refresh = Some(144);
    host.inherited.insert("LARP_HDR".into(), "1".into());
    let (vars, _) = v07_env(root, &cfg, &host)?;
    assert_eq!(
        vars.keys().map(String::as_str).collect::<Vec<_>>(),
        [
            "LARP_CACHE_DIR",
            "LARP_DATA_DIR",
            "LARP_PIPELINE_WORKERS",
            "LARP_PREWARM_TIER",
            "LARP_SHADER_REPLACE"
        ]
    );
    assert_eq!(vars["LARP_SHADER_REPLACE"], "0");
    assert_eq!(vars["LARP_PIPELINE_WORKERS"], "max");
    assert_eq!(vars["LARP_PREWARM_TIER"], "smart");
    cfg.edit_document(|doc| {
        doc.set("graphics", "prewarm_tier", "full");
        doc.set("graphics", "compile_speed", "auto");
        doc.set("graphics", "shader_replace", "auto");
    });
    let (vars, _) = v07_env(root, &cfg, &host)?;
    assert_eq!(
        vars.keys().map(String::as_str).collect::<Vec<_>>(),
        ["LARP_CACHE_DIR", "LARP_DATA_DIR"]
    );
    cfg.overrides.insert("LARP_HDR".into(), "1".into());
    cfg.overrides.insert("LARP_CACHE_DIR".into(), "".into());
    let (vars, _) = v07_env(root, &cfg, &host)?;
    assert_eq!(
        vars.keys().map(String::as_str).collect::<Vec<_>>(),
        ["LARP_DATA_DIR", "LARP_HDR"]
    );
    assert_eq!(vars["LARP_HDR"], "1");
    Ok(())
}

#[test]
fn v07_env_leaves_the_mvfg_choice_to_lmb_toml() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cfg = LmbConfig::from_document(larp_settings_core::toml::LmbDoc::parse(
        "[graphics]\nfg_backend = \"mvfg\"\nfg_multiplier = \"3x\"\n",
    ));
    assert_eq!(cfg.graphics.frame_generator, "mvfg");
    assert_eq!(cfg.graphics.frame_generation, "3x");
    let (vars, _) = v07_env(dir.path(), &cfg, &Host::default())?;
    for var in ["LARP_FG_BACKEND", "LARP_FRAME_GENERATOR"] {
        assert_eq!(vars.get(var), None, "{var}");
    }
    Ok(())
}

#[test]
fn v07_env_leaves_mimalloc_large_pages_to_runtime_by_default() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut host = Host {
        ram: 32768,
        ..Default::default()
    };
    let mut cfg = LmbConfig::default();
    let var = crate::large_pages::ENV_MIMALLOC_LARGE_PAGES;

    let (vars, _) = v07_env(root, &cfg, &host)?;
    assert!(!vars.contains_key(var));
    assert!(!vars.contains_key("LARP_GUEST_LARGE_PAGES"));

    host.inherited.insert(var.into(), "0".into());
    let (vars, _) = v07_env(root, &cfg, &host)?;
    assert_eq!(vars[var], "0");

    cfg = LmbConfig::from_document(larp_settings_core::toml::LmbDoc::parse(
        r#"
[graphics]
low_memory = "on"
[overrides]
MIMALLOC_ALLOW_LARGE_OS_PAGES = "1"
LARP_GUEST_LARGE_PAGES = "off"
"#,
    ));
    let (vars, _) = v07_env(root, &cfg, &host)?;
    assert_eq!(vars[var], "1");
    assert_eq!(vars["LARP_GUEST_LARGE_PAGES"], "off");

    cfg.overrides.insert(var.into(), String::new());
    let (vars, _) = v07_env(root, &cfg, &host)?;
    assert!(!vars.contains_key(var));
    Ok(())
}

#[cfg(test)]
#[test]
fn cache_dir_precedence_respects_override_metadata_inherited_and_clear() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let local = root.join("local");
    let parent_cache = root.join("parent-cache");
    let meta_cache = root.join("meta-cache");
    let ovr_cache = root.join("ovr-cache");

    let mut host = Host::default();
    host.local = Some(local.clone());
    host.inherited
        .insert("LARP_CACHE_DIR".into(), parent_cache.to_string_lossy().into_owned());
    host.inherited.insert("LARP_HDR".into(), "1".into());

    // 1. Parent-only LARP_CACHE_DIR wins over managed slot, keeps unrelated LARP_* stripped.
    let cfg = LmbConfig::default();
    let (vars, _) = v07_env(root, &cfg, &host)?;
    assert_eq!(
        vars.get("LARP_CACHE_DIR").map(String::as_str),
        Some(parent_cache.to_str().unwrap())
    );
    assert!(!vars.contains_key("LARP_HDR"));
    assert_eq!(
        resolve_cache_dir(root, &cfg, Some(&local), Some(&parent_cache)),
        CacheDirSource::Inherited(parent_cache.clone())
    );
    assert!(
        LaunchSlot::of_with_inherited(root, &cfg, Some(&local), Some(&parent_cache), None)
            .is_none()
    );

    // 2. meta.cache_dir beats inherited parent LARP_CACHE_DIR.
    let mut cfg_meta = cfg.clone();
    cfg_meta.meta.cache_dir = meta_cache.to_string_lossy().into_owned();
    let (vars, _) = v07_env(root, &cfg_meta, &host)?;
    assert_eq!(
        vars.get("LARP_CACHE_DIR").map(String::as_str),
        Some(meta_cache.to_str().unwrap())
    );
    assert_eq!(
        resolve_cache_dir(root, &cfg_meta, Some(&local), Some(&parent_cache)),
        CacheDirSource::Metadata(meta_cache.clone())
    );

    // 3. Case-varied TOML [overrides] LARP_CACHE_DIR beats both meta.cache_dir and parent env.
    let mut cfg_ovr = cfg_meta.clone();
    cfg_ovr
        .overrides
        .insert("larp_cache_dir".into(), ovr_cache.to_string_lossy().into_owned());
    let (vars, _) = v07_env(root, &cfg_ovr, &host)?;
    assert_eq!(
        vars.get("LARP_CACHE_DIR").map(String::as_str),
        Some(ovr_cache.to_str().unwrap())
    );
    assert_eq!(
        resolve_cache_dir(root, &cfg_ovr, Some(&local), Some(&parent_cache)),
        CacheDirSource::Override(ovr_cache.clone())
    );

    // 4. Explicit empty override clears LARP_CACHE_DIR from child env even with meta + parent set.
    let mut cfg_clear = cfg_meta.clone();
    cfg_clear
        .overrides
        .insert("LARP_CACHE_DIR".into(), "".into());
    let (vars, _) = v07_env(root, &cfg_clear, &host)?;
    assert!(!vars.contains_key("LARP_CACHE_DIR"));
    assert!(matches!(
        resolve_cache_dir(root, &cfg_clear, Some(&local), Some(&parent_cache)),
        CacheDirSource::Cleared(_)
    ));
    Ok(())
}

#[cfg(test)]
#[test]
fn stale_overlay_proxies_and_ignored_env_ini_emit_guardrails() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir_all(root.join("bin/mfg"))?;
    fs::write(root.join("lmb.toml"), "[graphics]\nmfg_unlocker = \"off\"\n")?;
    fs::write(root.join("env.ini"), "LARP_MOUSE_CAMERA=off\n")?;
    fs::write(root.join("bin/dxgi.dll"), b"stale")?;
    fs::write(root.join("bin/mfg/MFGUnlocker.dll"), b"stale")?;

    let hw = discover::Hardware::default();
    let mut cfg = LmbConfig::default();
    cfg.graphics.mfg_unlocker = "off".into();
    cfg.graphics.shader_replace = "on".into();

    let guards = evaluate_guardrails(root, &cfg, &hw);
    assert!(guards.iter().any(|g| g.id == "overlay.stale_mfg_unlocker"));
    assert!(guards.iter().any(|g| g.id == "overlay.stale_dxgi_proxy"));
    assert!(guards.iter().any(|g| g.id == "config.ignored_env_ini" && g.detail == crate::migrate::IGNORED_ENV_INI_WARNING));

    // Belt-and-suspenders: v07_env suppresses broken LARP_SHADER_REPLACE=1 when no .dxil files exist.
    let (vars, _) = v07_env(root, &cfg, &Host::default())?;
    assert_eq!(vars.get("LARP_SHADER_REPLACE").map(String::as_str), Some("0"));

    // Auto mfg_unlocker does not emit stale overlay warnings.
    cfg.graphics.mfg_unlocker = "auto".into();
    let guards_auto = evaluate_guardrails(root, &cfg, &hw);
    assert!(guards_auto.iter().all(|g| g.id != "overlay.stale_mfg_unlocker"));
    assert!(guards_auto.iter().all(|g| g.id != "overlay.stale_dxgi_proxy"));
    Ok(())
}
