use super::*;
use std::sync::LazyLock;

pub(super) fn rtx50(gpu: &discover::Hardware) -> bool {
    static RTX50: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?i)GeForce RTX\s*50\d\d").unwrap());
    gpu.arch_name() == "blackwell" || gpu.gpu.as_deref().is_some_and(|name| RTX50.is_match(name))
}

fn enabled(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true"
    )
}

pub(super) fn warp_enabled(s: &str) -> bool {
    enabled(s) || matches!(s.trim().to_ascii_lowercase().as_str(), "native" | "ngx")
}
pub(super) const DUAL_WARNING: &str =
    "Two MFG proxies installed. Keep one DLL to avoid loading both.";

pub(super) fn find_mfg(
    root: &Path,
    local: Option<&Path>,
    explicit: Option<&str>,
) -> Option<PathBuf> {
    if let Some(path) = explicit.filter(|p| !p.is_empty()) {
        let dll = root.join(path);
        return dll.is_file().then_some(dll);
    }
    let mut dirs = vec![root.join("bin/mfg"), root.join("mfg")];
    if let Some(local) = local.filter(|p| !p.as_os_str().is_empty()) {
        for dir in ["mfg", "mfg-unlocker"] {
            dirs.push(local.join("larp").join(dir));
        }
    }
    dirs.into_iter()
        .flat_map(|dir| ["winmm.dll", "MFGUnlocker.dll"].map(|name| dir.join(name)))
        .chain([root.join("bin/winmm.dll")])
        .find(|dll| dll.is_file())
}

fn menu_mfg(root: &Path) -> Option<bool> {
    let title = discover::title_id(root, None);
    let path = inside(root, Path::new(&format!("data/{title}/menu_style.ini"))).ok()?;
    let bytes = read(&path, 4 << 20).ok()?;
    let text = std::str::from_utf8(&bytes)
        .ok()?
        .trim_start_matches('\u{feff}');
    match text.lines().rev().find_map(|line| {
        let (key, value) = line.split_once('=')?;
        let value = value.trim();
        (key.trim() == "mfg_unlocker" && !value.is_empty()).then_some(value)
    })? {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct Mfg {
    menu: Option<bool>,
    pub installed: bool,
    pub verified: bool,
    pub dual: bool,
    pub flag: Option<String>,
}

impl Mfg {
    #[cfg(test)]
    pub(super) fn detect(root: &Path, mode: &str, env: &Map<String>, host: &Host) -> Self {
        Self::detect_with_context(root, mode, env, host, false, false)
    }

    /// Detect MFG Unlocker state. Under `mode == "auto"`, strictly disables `mfg_unlocker`
    /// whenever `skodar` OR `frame_warp` is active, even when `winmm.dll`/`MFGUnlocker.dll`
    /// exists on disk.
    pub(super) fn detect_with_context(
        root: &Path,
        mode: &str,
        env: &Map<String>,
        host: &Host,
        skodar: bool,
        frame_warp: bool,
    ) -> Self {
        let local = host.local.as_deref();
        let auto = find_mfg(root, local, None);
        let menu = menu_mfg(root);
        let installed = auto.is_some();
        let flag = match mode {
            "on" => Some("1".into()),
            "off" => Some("0".into()),
            _ => host
                .inherited
                .get("LARP_MFG_UNLOCKER")
                .filter(|s| !s.is_empty())
                .cloned()
                .or_else(|| {
                    (installed && menu.is_none() && !rtx50(&host.gpu) && !skodar && !frame_warp)
                        .then(|| "1".into())
                }),
        };
        let explicit = env
            .get("LARP_MFG_UNLOCKER_DLL")
            .or_else(|| host.inherited.get("LARP_MFG_UNLOCKER_DLL"))
            .filter(|v| !v.is_empty());
        let selected = match explicit {
            Some(path) => find_mfg(root, local, Some(path)),
            None => auto,
        };
        let requested = explicit.is_some()
            || env
                .get("LARP_MFG_UNLOCKER")
                .or(flag.as_ref())
                .filter(|v| !v.is_empty())
                .map_or(
                    installed && menu == Some(true) && !skodar && !frame_warp,
                    |s| enabled(s),
                );
        let beside = root.join("bin/winmm.dll");
        let dual = requested && selected.as_ref().is_some_and(|path| {
            beside.is_file()
                && matches!((path.canonicalize(), beside.canonicalize()), (Ok(a), Ok(b)) if a != b)
        });
        Self {
            menu,
            installed,
            verified: selected.is_some(),
            dual,
            flag,
        }
    }
}

pub(super) fn streamline(root: &Path, out: &Map<String>) -> bool {
    let dirs = if let Some(dir) = out.get("LARP_STREAMLINE_DIR") {
        vec![PathBuf::from(dir)]
    } else {
        let mut paths = vec![root.join("bin/streamline"), root.join("bin/dlss")];
        paths.extend(out.get("LARP_DLSS_PATH").map(PathBuf::from));
        paths
    };
    dirs.into_iter()
        .map(|dir| root.join(dir))
        .find(|dir| dir.join("sl.interposer.dll").is_file())
        .is_some_and(|dir| {
            [
                "sl.common.dll",
                "sl.dlss_g.dll",
                "sl.reflex.dll",
                "sl.pcl.dll",
            ]
            .iter()
            .all(|dll| dir.join(dll).is_file())
        })
}

pub(super) fn options(o: &Map<String>, out: &mut Map<String>, mfg: &Mfg) {
    if let Some(flag) = &mfg.flag {
        out.insert("LARP_MFG_UNLOCKER".into(), flag.clone());
    }
    if o["hdr"] == "on" {
        out.entry("LARP_HDR".into()).or_insert_with(|| "1".into());
    }
    if out.get("LARP_HDR").is_some_and(|s| enabled(s)) {
        if o["hdr_auto"] == "off" {
            out.entry("LARP_HDR_AUTO".into())
                .or_insert_with(|| "0".into());
        }
        for key in ["hdr_paper_white", "hdr_tonemap", "hdr_max_nits"] {
            let val = o[key].trim();
            if key == "hdr_max_nits"
                && (val.is_empty()
                    || val == "0"
                    || val.eq_ignore_ascii_case("auto")
                    || val.eq_ignore_ascii_case("display"))
            {
                continue;
            }
            if !val.eq_ignore_ascii_case("display") {
                out.entry(format!("LARP_{}", key.to_ascii_uppercase()))
                    .or_insert_with(|| o[key].clone());
            }
        }
    }
    if o.get("ds_speaker").is_some_and(|v| v == "off") {
        out.entry("LARP_DS_SPEAKER".into())
            .or_insert_with(|| "0".into());
    }
    if let Some(gain) = o.get("ds_speaker_gain").filter(|v| v.as_str() != "0") {
        out.entry("LARP_DS_SPEAKER_GAIN_DB".into())
            .or_insert_with(|| gain.clone());
    }
    if o.get("ds_police_radio").is_some_and(|v| v == "off") {
        out.entry("LARP_DS_POLICE_RADIO".into())
            .or_insert_with(|| "0".into());
    }
}

/// Auto-pick the DLSS 5 Neural Rendering DLL build (`"fp8"` on Blackwell / RTX 50,
/// `"fp16"` on RTX 20/30/40) and locate `nvngx_dlssnr.dll` across `bin/dlssnr/<build>`,
/// `bin/dlssnr`, and `bin/dlss`.
pub(super) fn resolve_dlss_nr_build(requested: &str, gpu: &discover::Hardware) -> &'static str {
    match requested.trim().to_ascii_lowercase().as_str() {
        "fp8" => "fp8",
        "fp16" => "fp16",
        "standard" => "standard",
        _ => {
            if rtx50(gpu) {
                "fp8"
            } else {
                "fp16"
            }
        }
    }
}

pub(super) fn find_dlss_nr_dir(
    root: &Path,
    requested_build: &str,
    gpu: &discover::Hardware,
) -> Option<PathBuf> {
    let build = resolve_dlss_nr_build(requested_build, gpu);
    let mut candidates = vec![root.join("bin/dlssnr").join(build)];
    if build == "fp8" {
        candidates.push(root.join("bin/dlssnr/standard"));
    }
    candidates.push(root.join("bin/dlssnr"));
    candidates.push(root.join("dlssnr").join(build));
    candidates.push(root.join("dlssnr"));
    candidates.push(root.join("bin/dlss-nr-compat"));
    candidates.push(root.join("bin/dlss"));
    candidates
        .into_iter()
        .find(|d| d.join("nvngx_dlssnr.dll").is_file())
}

pub(super) fn dlss_nr(
    root: &Path,
    o: &Map<String>,
    gpu: &discover::Hardware,
    out: &mut Map<String>,
) {
    if o.get("dlss_nr")
        .is_some_and(|v| v.eq_ignore_ascii_case("on"))
    {
        out.entry("LARP_DLSS_NR".into())
            .or_insert_with(|| "1".into());
    }
    if !out.get("LARP_DLSS_NR").is_some_and(|v| enabled(v)) {
        return;
    }
    let build = match o.get("dlss_nr_build").map(String::as_str) {
        Some("fp16") => "fp16",
        Some("fp8") => "fp8",
        Some("auto") => resolve_dlss_nr_build("auto", gpu),
        _ => "standard",
    };
    out.entry("LARP_DLSS_NR_BUILD".into())
        .or_insert_with(|| build.into());
    for (opt_key, env_key) in [
        ("dlss_nr_intensity", "LARP_DLSS_NR_INTENSITY"),
        ("dlss_nr_structure", "LARP_DLSS_NR_STRUCTURE"),
        ("dlss_nr_tone", "LARP_DLSS_NR_TONE"),
        ("dlss_nr_skin", "LARP_DLSS_NR_SKIN"),
    ] {
        if let Some(v) = o.get(opt_key).filter(|s| !s.is_empty()) {
            out.entry(env_key.into()).or_insert_with(|| v.clone());
        }
    }
    if let Some(model) = o.get("dlss_nr_model").map(String::as_str) {
        let code = match model {
            "a" => "0",
            "b" => "1",
            _ => "2",
        };
        out.entry("LARP_DLSS_NR_MODEL".into())
            .or_insert_with(|| code.into());
    }
    if let Some(net) = o.get("dlss_nr_network").filter(|s| !s.is_empty()) {
        out.entry("LARP_DLSS_NR_PRESET".into())
            .or_insert_with(|| net.clone());
    }
    if let Some(mask) = o.get("dlss_nr_automask").map(String::as_str) {
        let val = if mask == "off" { "0" } else { "1" };
        out.entry("LARP_DLSS_NR_AUTOMASK".into())
            .or_insert_with(|| val.into());
    }
    if !out.contains_key("LARP_DLSS_NR_PATH") {
        let candidates = [
            root.join("bin/dlssnr").join(build),
            root.join("bin/dlssnr"),
            root.join("bin/dlss"),
        ];
        if let Some(dir) = candidates
            .into_iter()
            .find(|d| d.join("nvngx_dlssnr.dll").is_file())
        {
            out.insert(
                "LARP_DLSS_NR_PATH".into(),
                dir.to_string_lossy().into_owned(),
            );
        }
    }
}

pub(super) fn adapter_defaults(gpu: &discover::Hardware, out: &mut Map<String>) {
    static AMD: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?i)\b(AMD|ATI|Radeon)\b").unwrap());
    static OTHER: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?i)\b(NVIDIA|Intel)\b").unwrap());
    let name = gpu.gpu.as_deref().unwrap_or_default();
    let key = "LARP_RT_OWN_COMPACTION";
    if gpu.vendor == Some(0x1002) || AMD.is_match(name) {
        out.insert(key.into(), "0".into());
    } else if !matches!(gpu.vendor, Some(0..=0xffff)) && !OTHER.is_match(name) {
        out.remove(key);
    }
}

pub(super) fn has_pack(dir: &Path, scopes: bool) -> bool {
    if no_link(dir).is_err() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if name.starts_with('.') || name == "cache" {
            return false;
        }
        let Ok(kind) = entry.file_type() else {
            return false;
        };
        if kind.is_file() {
            return name.ends_with(".data") || name.ends_with(".index");
        }
        if !kind.is_dir() {
            return false;
        }
        let path = entry.path();
        if name.contains("-generation-") {
            return no_link(&path).is_ok()
                && matches!(path.join(".compact.incomplete").try_exists(), Ok(false))
                && fs::read_dir(path).is_ok_and(|files| {
                    files.flatten().any(|file| {
                        file.file_name()
                            .to_string_lossy()
                            .to_ascii_lowercase()
                            .ends_with(".data")
                            && file.file_type().is_ok_and(|t| t.is_file())
                    })
                });
        }
        scopes && (name == "shaders" || name.starts_with("blobs")) && has_pack(&path, false)
    })
}

fn shared_cache(local: &Path) -> Result<PathBuf> {
    let shared = local.join("larp-epoch3-frontier/cache-v06");
    fs::create_dir_all(&shared)?;
    let mut probe = tempfile::NamedTempFile::new_in(&shared)?;
    probe.write_all(b"ok")?;
    probe.close()?;
    Ok(shared)
}

pub(super) fn finish(
    root: &Path,
    h: &Host,
    settings: (&Map<String>, &Mfg),
    game: &Map<String>,
    env: &Map<String>,
    out: &mut Map<String>,
    xess: bool,
) {
    let (o, mfg) = settings;
    if !out.contains_key("LARP_RECORDER_WORKERS")
        && !out.contains_key("LARP_SUBRENDER_WORKERS")
        && !env.contains_key("LARP_SUBRENDER_WORKERS")
    {
        out.insert(
            "LARP_SUBRENDER_WORKERS".into(),
            workers(h, &o["threads_auto"]).to_string(),
        );
    }
    if !env.contains_key("LARP_CACHE_DIR")
        && !h
            .inherited
            .get("LARP_CACHE_DIR")
            .is_some_and(|s| !s.is_empty())
        && let Some(local) = h.local.as_deref().filter(|d| d.is_absolute())
        && let Ok(shared) = shared_cache(local)
        && (!has_pack(&root.join("cache-v06"), true) || has_pack(&shared, true))
    {
        out.insert(
            "LARP_CACHE_DIR".into(),
            shared.to_string_lossy().into_owned(),
        );
    }
    if out
        .get("LARP_JOIN_WAKE")
        .is_some_and(|s| s.trim() == "report")
        && !h
            .inherited
            .get("LARP_MAIN_PRIO")
            .is_some_and(|s| !s.is_empty())
        && !env.contains_key("LARP_MAIN_PRIO")
    {
        out.remove("LARP_MAIN_PRIO");
    }
    let setting = |key: &str| {
        game.get(key)
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default()
    };
    let generator = setting("frame_generator");
    let multiplier = if let Some(value) = out.get("LARP_FRAME_GENERATION") {
        value.trim().to_ascii_lowercase()
    } else {
        setting("frame_generation")
    };
    let multi = matches!(multiplier.as_str(), "3x" | "4x" | "5x" | "6x");
    let skodar = out
        .get("LARP_FRAME_GENERATOR")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or(&generator)
        .eq_ignore_ascii_case("skodar");
    let warp = out.get("LARP_FRAME_WARP").is_some_and(|s| warp_enabled(s));
    static RTX40: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?i)GeForce RTX\s+40\d\d").unwrap());
    if mfg.menu.is_none()
        && o["mfg_unlocker"] == "auto"
        && multi
        && !skodar
        && !warp
        && !env.contains_key("LARP_MFG_UNLOCKER")
        && !out.contains_key("LARP_MFG_UNLOCKER")
        && h.gpu
            .gpu
            .as_deref()
            .is_some_and(|name| RTX40.is_match(name))
    {
        out.insert("LARP_MFG_UNLOCKER".into(), "1".into());
    }
    let requested = out
        .get("LARP_MFG_UNLOCKER")
        .filter(|s| !s.is_empty())
        .map_or(mfg.installed && mfg.menu == Some(true), |s| enabled(s))
        || out.contains_key("LARP_MFG_UNLOCKER_DLL");
    let unlocked = requested || (o["dlss_unlocked"] != "off" && h.unlocked);
    let pattern = r"(?i)GeForce RTX\s*(20|30)\d\d";
    if !unlocked
        && !out.contains_key("LARP_FRAME_GENERATOR")
        && !env.contains_key("LARP_FRAME_GENERATOR")
        && matches!(generator.as_str(), "" | "default")
        && multi
        && h.gpu
            .gpu
            .as_ref()
            .is_some_and(|s| regex::Regex::new(pattern).unwrap().is_match(s))
    {
        out.insert("LARP_FRAME_GENERATOR".into(), "mvfg".into());
    }
    if warp && xess && !env.contains_key("LARP_XESS_FG") {
        out.insert("LARP_XESS_FG".into(), "off".into());
    }
    if out.contains_key("LARP_FG_BACKEND") || env.contains_key("LARP_FG_BACKEND") {
        return;
    }
    if warp || skodar && requested && streamline(root, out) {
        out.insert("LARP_FG_BACKEND".into(), "native".into());
    } else if !skodar && o["streamline"] != "off" && !xess {
        out.insert("LARP_FG_BACKEND".into(), "streamline".into());
    }
}

#[cfg(test)]
mod tests;
