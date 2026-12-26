//! Fast mod inventory scanner, conflict guardrail engine, per-mod toggle/delete,
//! 1-click conflict resolution, and crash-safe Clean Session proxy stashing.

use super::{
    ConflictFix, ConflictKind, ConflictSeverity, ModConflict, ModEntry, ModInventory, ModKind,
    ViseStatus, bin_dir, bin_mods, bin_plugins, bin_reshade_presets, bin_scripts, bin_stream,
    clean_stash_dir, ensure_mods_dirs, local_appdata_mods, measure_path, move_no_replace, pe,
    remove_path_safe, root_mods, safe_name, sha256_prefix_12, vise,
};
use crate::{atomic, clean, inside, no_link};
use anyhow::{Context, Result, bail, ensure};
use larp_settings::lmb_config::LmbConfig;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

pub const CLEAN_STASH_PROXIES: &[&str] = &["dxgi.dll", "d3d12.dll", "winmm.dll"];

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CleanStashManifest {
    pid: u32,
    files: Vec<String>,
}

fn describe_known_mod(name: &str, kind: ModKind, identity: pe::ProxyIdentity) -> String {
    let lower = name.to_ascii_lowercase();
    if lower == "vise-menu.asi" || lower == "vise_menu.asi" {
        return "VISE In-Game Trainer (F4 / Insert)".into();
    }
    if lower == "vise-luau.asi" {
        return "Luau script engine · Toggle off if mouse look feels locked".into();
    }
    if lower == "vise-mnk.asi" {
        return "VISE KB&M plugin · Keep off while LMB native KB&M is enabled".into();
    }
    if lower == "vise-vfs.asi" {
        return "Non-destructive game stream asset loader".into();
    }
    if lower.contains("kerosene") {
        return "Kerosene trainer plugin".into();
    }
    if lower.contains("truekeys") {
        return "External KB&M mod (may conflict with LMB built-in KB&M)".into();
    }
    if lower == "dxgi.dll" || lower == "d3d12.dll" {
        return match identity {
            pe::ProxyIdentity::ReShade => {
                "ReShade DX12 overlay · auto-pairs with VISE DX12 mode".into()
            }
            pe::ProxyIdentity::OptiScaler => "OptiScaler DXGI upscaler proxy".into(),
            _ => "DirectX proxy DLL in bin\\".into(),
        };
    }
    if lower == "winmm.dll" {
        return "External winmm.dll proxy (check Skodar / Frame Warp compatibility)".into();
    }
    match kind {
        ModKind::Trainer => "In-game trainer plugin".into(),
        ModKind::LuauScript => "VISE Luau script (hot-reloads from bin\\scripts\\)".into(),
        ModKind::AsiPlugin => "ASI plugin loaded via VISE".into(),
        ModKind::StreamAsset => "Non-destructive VFS stream override".into(),
        ModKind::VisualAddon => "ReShade add-on or visual preset".into(),
        ModKind::NativeDll => "Native x64 mod DLL loaded by LMB".into(),
        ModKind::ProxyDll => "System proxy DLL in bin\\".into(),
    }
}

fn read_dir_sorted(dir: &Path) -> Vec<fs::DirEntry> {
    let mut list: Vec<_> = fs::read_dir(dir).into_iter().flatten().flatten().collect();
    list.sort_by_key(|e| e.file_name().to_string_lossy().to_ascii_lowercase());
    list
}

fn detect_vise_status(root: &Path) -> ViseStatus {
    let bin = bin_dir(root);
    let active = bin.join("xinput1_4.dll");
    let paused = bin.join("xinput1_4.dll.off");
    let version = vise::installed_vise_version(root).unwrap_or_else(|| "installed".into());
    let has_core_manifest =
        bin.join("vise_core.dll").is_file() && bin.join("vise-bundle.json").is_file();

    if active.is_file() {
        if pe::is_vise_xinput_proxy(&active) || has_core_manifest {
            ViseStatus::Active { version }
        } else {
            ViseStatus::ForeignProxy
        }
    } else if paused.is_file() && (pe::is_vise_xinput_proxy(&paused) || has_core_manifest) {
        ViseStatus::Paused { version }
    } else {
        ViseStatus::NotInstalled
    }
}

fn scan_pair(
    mods: &mut Vec<ModEntry>,
    dual_disabled_twins: &mut Vec<(String, PathBuf, String)>,
    live_dir: PathBuf,
    disabled_dir: PathBuf,
    display_dir: &str,
    loader: &str,
    exts: &[&str],
    kind_fn: &dyn Fn(&str) -> ModKind,
) {
    let mut live_names = BTreeSet::new();
    for entry in read_dir_sorted(&live_dir) {
        let p = entry.path();
        if !p.is_file() || no_link(&p).is_err() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("._") {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !exts.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        live_names.insert(lower.clone());
        let kind = kind_fn(&name);
        let (size_bytes, file_count) = measure_path(&p);
        let disabled_twin = disabled_dir.join(&name);
        let dual_copy = disabled_twin.is_file();
        if dual_copy {
            dual_disabled_twins.push((name.clone(), disabled_twin, format!("{display_dir}{name}")));
        }
        mods.push(ModEntry {
            id: format!("{display_dir}{lower}"),
            name: name.clone(),
            kind,
            enabled: true,
            path: p,
            display_dir: display_dir.into(),
            loader: loader.into(),
            size_bytes,
            file_count,
            description: describe_known_mod(&name, kind, pe::ProxyIdentity::None),
            sha256_prefix: None,
            protected: false,
            shadowed_by: None,
            dual_copy,
            is_dir: false,
        });
    }

    for entry in read_dir_sorted(&disabled_dir) {
        let p = entry.path();
        if !p.is_file() || no_link(&p).is_err() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("._") {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !exts.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        if live_names.contains(&lower) {
            continue; // Already represented by live copy + dual_copy badge
        }
        let kind = kind_fn(&name);
        let (size_bytes, file_count) = measure_path(&p);
        mods.push(ModEntry {
            id: format!("{display_dir}{lower}"),
            name: name.clone(),
            kind,
            enabled: false,
            path: p,
            display_dir: display_dir.into(),
            loader: loader.into(),
            size_bytes,
            file_count,
            description: describe_known_mod(&name, kind, pe::ProxyIdentity::None),
            sha256_prefix: None,
            protected: false,
            shadowed_by: None,
            dual_copy: false,
            is_dir: false,
        });
    }
}

/// Scan `<root>` (and optional `%LOCALAPPDATA%\larp\mods`) to build a complete `ModInventory`
/// with enabled/disabled states, shadowing, dual-copy detection, and Smart Conflict Guardrails.
pub fn scan(root: &Path, cfg: &LmbConfig, local_app_data: Option<&Path>) -> ModInventory {
    let vise_status = detect_vise_status(root);
    let vise_menu_enabled = vise::find_vise_menu_state(root).map(|(_, on)| on);
    let vise_rollback_version = vise::rollback_available(root);
    let has_stashed_proxies = clean_stash_dir(root).is_dir()
        && CLEAN_STASH_PROXIES
            .iter()
            .any(|n| clean_stash_dir(root).join(n).is_file());

    let mut mods: Vec<ModEntry> = Vec::new();
    let mut conflicts: Vec<ModConflict> = Vec::new();
    let mut dual_disabled_twins: Vec<(String, PathBuf, String)> = Vec::new();

    // 1. ASI plugins & Trainers (`bin/plugins/` <-> `bin/plugins/.disabled/`)
    scan_pair(
        &mut mods,
        &mut dual_disabled_twins,
        bin_plugins(root),
        bin_plugins(root).join(".disabled"),
        "bin\\plugins\\",
        "VISE Core",
        &["asi"],
        &|name| {
            let l = name.to_ascii_lowercase();
            if l == "vise-menu.asi"
                || l == "vise_menu.asi"
                || l.contains("kerosene")
                || l.contains("menyoo")
                || l.contains("trainer")
            {
                ModKind::Trainer
            } else {
                ModKind::AsiPlugin
            }
        },
    );

    // 2. Luau scripts (`bin/scripts/` <-> `bin/scripts/disabled/`)
    scan_pair(
        &mut mods,
        &mut dual_disabled_twins,
        bin_scripts(root),
        bin_scripts(root).join("disabled"),
        "bin\\scripts\\",
        "VISE Luau",
        &["luau", "lua"],
        &|_| ModKind::LuauScript,
    );

    // 3. Stream assets (`bin/mods/stream/` <-> `bin/mods/stream/.disabled/`)
    {
        let live_dir = bin_stream(root);
        let dis_dir = live_dir.join(".disabled");
        let mut live_names = BTreeSet::new();
        for entry in read_dir_sorted(&live_dir) {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let p = entry.path();
            if no_link(&p).is_err() {
                continue;
            }
            let is_dir = p.is_dir();
            if !is_dir && !p.is_file() {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            live_names.insert(lower.clone());
            let (size_bytes, file_count) = measure_path(&p);
            let twin = dis_dir.join(&name);
            let dual_copy = twin.exists();
            if dual_copy {
                dual_disabled_twins.push((
                    name.clone(),
                    twin,
                    format!("bin\\mods\\stream\\{name}"),
                ));
            }
            mods.push(ModEntry {
                id: format!("bin\\mods\\stream\\{lower}"),
                name: name.clone(),
                kind: ModKind::StreamAsset,
                enabled: true,
                path: p,
                display_dir: "bin\\mods\\stream\\".into(),
                loader: "VISE VFS".into(),
                size_bytes,
                file_count,
                description: if is_dir {
                    format!("Stream override pack ({file_count} files)")
                } else {
                    "game stream override".into()
                },
                sha256_prefix: None,
                protected: false,
                shadowed_by: None,
                dual_copy,
                is_dir,
            });
        }
        for entry in read_dir_sorted(&dis_dir) {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let p = entry.path();
            if no_link(&p).is_err() {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            if live_names.contains(&lower) {
                continue;
            }
            let is_dir = p.is_dir();
            let (size_bytes, file_count) = measure_path(&p);
            mods.push(ModEntry {
                id: format!("bin\\mods\\stream\\{lower}"),
                name,
                kind: ModKind::StreamAsset,
                enabled: false,
                path: p,
                display_dir: "bin\\mods\\stream\\".into(),
                loader: "VISE VFS".into(),
                size_bytes,
                file_count,
                description: if is_dir {
                    format!("Stream override pack ({file_count} files)")
                } else {
                    "game stream override".into()
                },
                sha256_prefix: None,
                protected: false,
                shadowed_by: None,
                dual_copy: false,
                is_dir,
            });
        }
    }

    // 4. Visual add-ons (`bin/*.addon64`, `bin/*.addon` + `.disabled`) & ReShade presets
    {
        let bin = bin_dir(root);
        let mut live_addons = BTreeSet::new();
        for entry in read_dir_sorted(&bin) {
            let p = entry.path();
            if !p.is_file() || no_link(&p).is_err() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".addon64") || lower.ends_with(".addon") {
                live_addons.insert(lower.clone());
                let (size_bytes, file_count) = measure_path(&p);
                let twin = bin.join(format!("{name}.disabled"));
                let dual_copy = twin.is_file();
                if dual_copy {
                    dual_disabled_twins.push((name.clone(), twin, format!("bin\\{name}")));
                }
                mods.push(ModEntry {
                    id: format!("bin\\{lower}"),
                    name: name.clone(),
                    kind: ModKind::VisualAddon,
                    enabled: true,
                    path: p,
                    display_dir: "bin\\".into(),
                    loader: "ReShade Add-on".into(),
                    size_bytes,
                    file_count,
                    description: "ReShade / RenoDX visual add-on".into(),
                    sha256_prefix: None,
                    protected: false,
                    shadowed_by: None,
                    dual_copy,
                    is_dir: false,
                });
            }
        }
        for entry in read_dir_sorted(&bin) {
            let p = entry.path();
            if !p.is_file() || no_link(&p).is_err() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let lower = name.to_ascii_lowercase();
            if let Some(base) = lower.strip_suffix(".disabled")
                && (base.ends_with(".addon64") || base.ends_with(".addon"))
                && !live_addons.contains(base)
            {
                let orig = name[..name.len() - ".disabled".len()].to_string();
                let (size_bytes, file_count) = measure_path(&p);
                mods.push(ModEntry {
                    id: format!("bin\\{base}"),
                    name: orig,
                    kind: ModKind::VisualAddon,
                    enabled: false,
                    path: p,
                    display_dir: "bin\\".into(),
                    loader: "ReShade Add-on".into(),
                    size_bytes,
                    file_count,
                    description: "ReShade / RenoDX visual add-on".into(),
                    sha256_prefix: None,
                    protected: false,
                    shadowed_by: None,
                    dual_copy: false,
                    is_dir: false,
                });
            }
        }
    }
    scan_pair(
        &mut mods,
        &mut dual_disabled_twins,
        bin_reshade_presets(root),
        bin_reshade_presets(root).join(".disabled"),
        "bin\\reshade-presets\\",
        "ReShade Preset",
        &["ini"],
        &|_| ModKind::VisualAddon,
    );

    // 5. Proxy DLLs in `bin\` (`dxgi.dll`, `d3d12.dll`, `winmm.dll`, `version.dll`)
    let mut has_reshade = false;
    let mut reshade_on_dxgi = false;
    let mut has_active_dxgi_or_d3d12 = false;
    let mut has_active_winmm = false;
    {
        let bin = bin_dir(root);
        for proxy in ["dxgi.dll", "d3d12.dll", "winmm.dll", "version.dll"] {
            let live = bin.join(proxy);
            let dis = bin.join(format!("{proxy}.disabled"));
            let (enabled, p, dual_copy) = if live.is_file() && no_link(&live).is_ok() {
                if dis.is_file() {
                    dual_disabled_twins.push((proxy.into(), dis.clone(), format!("bin\\{proxy}")));
                }
                (true, live, dis.is_file())
            } else if dis.is_file() && no_link(&dis).is_ok() {
                (false, dis, false)
            } else {
                continue;
            };
            let identity = pe::inspect_file(&p)
                .map(|i| i.identity)
                .unwrap_or(pe::ProxyIdentity::None);
            if enabled {
                if proxy == "dxgi.dll" || proxy == "d3d12.dll" {
                    has_active_dxgi_or_d3d12 = true;
                    if identity == pe::ProxyIdentity::ReShade || bin.join("ReShade.ini").is_file() {
                        has_reshade = true;
                        if proxy == "dxgi.dll" && identity == pe::ProxyIdentity::ReShade {
                            reshade_on_dxgi = true;
                        }
                    }
                }
                if proxy == "winmm.dll" {
                    has_active_winmm = true;
                }
            }
            let (size_bytes, file_count) = measure_path(&p);
            let sha = sha256_prefix_12(&p);
            mods.push(ModEntry {
                id: format!("bin\\{proxy}"),
                name: proxy.into(),
                kind: ModKind::ProxyDll,
                enabled,
                path: p,
                display_dir: "bin\\".into(),
                loader: "DLL Proxy".into(),
                size_bytes,
                file_count,
                description: describe_known_mod(proxy, ModKind::ProxyDll, identity),
                sha256_prefix: sha,
                protected: false,
                shadowed_by: None,
                dual_copy,
                is_dir: false,
            });
        }
    }

    // 6. Native DLLs / ASIs in engine search order: `<root>\mods\`, `bin\mods\`, `%LOCALAPPDATA%\larp\mods\`
    let mut native_owners: BTreeMap<String, String> = BTreeMap::new();
    let mut native_dirs: Vec<(PathBuf, String)> = vec![
        (root_mods(root), "mods\\".into()),
        (bin_mods(root), "bin\\mods\\".into()),
    ];
    if let Some(app_mods) = local_appdata_mods(local_app_data) {
        native_dirs.push((app_mods, "%LOCALAPPDATA%\\larp\\mods\\".into()));
    }
    for (dir, label) in native_dirs {
        let mut live_names = BTreeSet::new();
        for entry in read_dir_sorted(&dir) {
            let p = entry.path();
            if !p.is_file() || no_link(&p).is_err() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("._") {
                continue;
            }
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !(ext.eq_ignore_ascii_case("dll") || ext.eq_ignore_ascii_case("asi")) {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            live_names.insert(lower.clone());
            let shadowed_by = native_owners.get(&lower).cloned();
            native_owners
                .entry(lower.clone())
                .or_insert_with(|| label.clone());
            let twin = dir.join(format!("{name}.disabled"));
            let dual_copy = twin.is_file();
            if dual_copy {
                dual_disabled_twins.push((name.clone(), twin, format!("{label}{name}")));
            }
            let (size_bytes, file_count) = measure_path(&p);
            let kind = if ext.eq_ignore_ascii_case("asi") {
                ModKind::AsiPlugin
            } else {
                ModKind::NativeDll
            };
            mods.push(ModEntry {
                id: format!("{label}{lower}"),
                name: name.clone(),
                kind,
                enabled: true,
                path: p,
                display_dir: label.clone(),
                loader: "LMB Native".into(),
                size_bytes,
                file_count,
                description: describe_known_mod(&name, kind, pe::ProxyIdentity::None),
                sha256_prefix: None,
                protected: false,
                shadowed_by,
                dual_copy,
                is_dir: false,
            });
        }
        for entry in read_dir_sorted(&dir) {
            let p = entry.path();
            if !p.is_file() || no_link(&p).is_err() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let lower = name.to_ascii_lowercase();
            if let Some(base) = lower.strip_suffix(".disabled")
                && (base.ends_with(".dll") || base.ends_with(".asi"))
                && !live_names.contains(base)
            {
                let orig = name[..name.len() - ".disabled".len()].to_string();
                let kind = if base.ends_with(".asi") {
                    ModKind::AsiPlugin
                } else {
                    ModKind::NativeDll
                };
                let (size_bytes, file_count) = measure_path(&p);
                mods.push(ModEntry {
                    id: format!("{label}{base}"),
                    name: orig.clone(),
                    kind,
                    enabled: false,
                    path: p,
                    display_dir: label.clone(),
                    loader: "LMB Native".into(),
                    size_bytes,
                    file_count,
                    description: describe_known_mod(&orig, kind, pe::ProxyIdentity::None),
                    sha256_prefix: None,
                    protected: false,
                    shadowed_by: None,
                    dual_copy: false,
                    is_dir: false,
                });
            }
        }
    }

    // -----------------------------------------------------------------------
    // Smart Conflict Guardrails (8 rules)
    // -----------------------------------------------------------------------
    let vise_active = matches!(vise_status, ViseStatus::Active { .. });

    // 1. ViseMnkCollision: vise-mnk.asi or TrueKeys active alongside LMB native KB&M
    if cfg.controls.kbm_enabled {
        if let Some(mnk) = mods
            .iter()
            .find(|m| m.enabled && m.name.eq_ignore_ascii_case("vise-mnk.asi"))
        {
            conflicts.push(ModConflict {
                id: "mods.vise_mnk_collision".into(),
                kind: ConflictKind::ViseMnkCollision,
                severity: ConflictSeverity::Warning,
                title: "vise-mnk.asi conflicts with LMB KB&M".into(),
                detail: "Both VISE MnK and LMB built-in KB&M are enabled, which can cause double input or camera locks.".into(),
                fix_label: Some("Disable vise-mnk.asi".into()),
                fix: Some(ConflictFix::DisableViseMnk),
                related_mod_id: Some(mnk.id.clone()),
            });
        }
        if let Some(tk) = mods
            .iter()
            .find(|m| m.enabled && m.name.to_ascii_lowercase().contains("truekeys"))
        {
            conflicts.push(ModConflict {
                id: "mods.truekeys_mnk_collision".into(),
                kind: ConflictKind::ViseMnkCollision,
                severity: ConflictSeverity::Warning,
                title: "TrueKeys conflicts with LMB KB&M".into(),
                detail: "Running TrueKeys alongside LMB built-in KB&M causes input smoothing and forced melee.".into(),
                fix_label: Some(format!("Disable {}", tk.name)),
                fix: Some(ConflictFix::DisableMod {
                    path: tk.path.clone(),
                    name: tk.name.clone(),
                }),
                related_mod_id: Some(tk.id.clone()),
            });
        }
    }

    // 2. ExternalViceHook: standalone ViceHook.dll alongside active VISE
    if vise_active {
        for m in mods.iter().filter(|m| {
            m.enabled && m.name.eq_ignore_ascii_case("vicehook.dll") && m.display_dir != "bin\\"
        }) {
            conflicts.push(ModConflict {
                id: "mods.external_vicehook".into(),
                kind: ConflictKind::ExternalViceHook,
                severity: ConflictSeverity::Error,
                title: "Duplicate ViceHook.dll alongside VISE".into(),
                detail: "VISE already bundles ViceHook compatibility. A second ViceHook.dll can hide menu rows or crash.".into(),
                fix_label: Some("Disable External ViceHook.dll".into()),
                fix: Some(ConflictFix::DisableExternalViceHook(m.path.clone())),
                related_mod_id: Some(m.id.clone()),
            });
        }
    }

    // 3. DuplicatePlugin: same .asi/.dll enabled in multiple folders
    {
        let mut seen: BTreeMap<String, &ModEntry> = BTreeMap::new();
        for m in mods.iter().filter(|m| {
            m.enabled
                && matches!(
                    m.kind,
                    ModKind::AsiPlugin | ModKind::Trainer | ModKind::NativeDll
                )
        }) {
            let key = m.name.to_ascii_lowercase();
            if key == "vicehook.dll" {
                continue; // Handled by ExternalViceHook
            }
            if let Some(first) = seen.get(&key) {
                conflicts.push(ModConflict {
                    id: format!("mods.duplicate_plugin.{key}"),
                    kind: ConflictKind::DuplicatePlugin,
                    severity: ConflictSeverity::Warning,
                    title: format!("Duplicate mod '{}' in two folders", m.name),
                    detail: format!(
                        "Found in both '{}' and '{}'. Keep only one copy to avoid double-loading.",
                        first.display_dir, m.display_dir
                    ),
                    fix_label: Some("Keep One Copy".into()),
                    fix: Some(ConflictFix::RemoveDuplicatePlugin(m.path.clone())),
                    related_mod_id: Some(m.id.clone()),
                });
            } else {
                seen.insert(key, m);
            }
        }
    }

    // 4. ProxySlotConflict: ReShade dxgi.dll + PandaMart/OptiScaler, or winmm.dll alongside Skodar/VISE/FG
    {
        let has_pandamart = mods
            .iter()
            .any(|m| m.enabled && m.name.to_ascii_lowercase().contains("pandamart"));
        let has_optiscaler_ini = bin_dir(root).join("OptiScaler.ini").is_file();
        if reshade_on_dxgi && (has_pandamart || has_optiscaler_ini) {
            conflicts.push(ModConflict {
                id: "mods.proxy_slot_dxgi".into(),
                kind: ConflictKind::ProxySlotConflict,
                severity: ConflictSeverity::Warning,
                title: "ReShade dxgi.dll slot conflict".into(),
                detail: "Moving ReShade from bin\\dxgi.dll to bin\\d3d12.dll avoids PandaMart phone freezes and OptiScaler clashes.".into(),
                fix_label: Some("Move ReShade to d3d12.dll".into()),
                fix: Some(ConflictFix::MoveReShadeToD3d12),
                related_mod_id: Some("bin\\dxgi.dll".into()),
            });
        }
        let skodar_or_mfg = cfg.graphics.frame_generator == "skodar"
            || cfg.graphics.mfg_unlocker != "off"
            || vise_active;
        if has_active_winmm && skodar_or_mfg {
            conflicts.push(ModConflict {
                id: "mods.proxy_slot_winmm".into(),
                kind: ConflictKind::ProxySlotConflict,
                severity: ConflictSeverity::Warning,
                title: "External bin\\winmm.dll proxy conflict".into(),
                detail: "External winmm.dll hooks conflict with LMB built-in frame generation, Skodar, or VISE.".into(),
                fix_label: Some("Disable winmm.dll".into()),
                fix: Some(ConflictFix::DisableWinmmProxy),
                related_mod_id: Some("bin\\winmm.dll".into()),
            });
        }
    }

    // 5. ForeignXinput
    if matches!(vise_status, ViseStatus::ForeignProxy) {
        conflicts.push(ModConflict {
            id: "mods.foreign_xinput".into(),
            kind: ConflictKind::ForeignXinput,
            severity: ConflictSeverity::Warning,
            title: "Foreign bin\\xinput1_4.dll detected".into(),
            detail: "A non-VISE xinput1_4.dll is in bin\\. Installing VISE will safely back it up to xinput1_4.dll.pre-vise.bak.".into(),
            fix_label: None,
            fix: None,
            related_mod_id: None,
        });
    }

    // 6. DualCopy: live + disabled twin
    for (name, twin_path, display_id) in dual_disabled_twins {
        conflicts.push(ModConflict {
            id: format!("mods.dual_copy.{}", name.to_ascii_lowercase()),
            kind: ConflictKind::DualCopy,
            severity: ConflictSeverity::Warning,
            title: format!("Dual copy of '{name}'"),
            detail: format!(
                "Both an enabled and disabled copy exist for {display_id}. Clean the disabled duplicate before toggling."
            ),
            fix_label: Some("Clean Duplicate".into()),
            fix: Some(ConflictFix::RemoveDisabledTwin(twin_path)),
            related_mod_id: Some(display_id.to_ascii_lowercase()),
        });
    }

    // 7. NeedsVise: scripts / plugins / stream assets installed while VISE is missing or paused
    let has_vise_dependent = mods.iter().any(|m| {
        m.enabled
            && matches!(
                m.kind,
                ModKind::LuauScript | ModKind::StreamAsset | ModKind::AsiPlugin | ModKind::Trainer
            )
            && m.display_dir.starts_with("bin\\")
    });
    if has_vise_dependent && !vise_active {
        let paused = matches!(vise_status, ViseStatus::Paused { .. });
        conflicts.push(ModConflict {
            id: "mods.needs_vise".into(),
            kind: ConflictKind::NeedsVise,
            severity: ConflictSeverity::Info,
            title: if paused {
                "VISE is paused — scripts & plugins won't load".into()
            } else {
                "Installed mods require VISE".into()
            },
            detail: if paused {
                "Turn VISE back ON to load your installed scripts, plugins, and stream assets.".into()
            } else {
                "Install VISE from the top card to activate your .luau scripts, .asi plugins, and stream overrides.".into()
            },
            fix_label: paused.then(|| "Enable VISE".into()),
            fix: paused.then_some(ConflictFix::EnableVise),
            related_mod_id: None,
        });
    }

    // 8. AddonNeedsReShade: bin/*.addon64 present without active dxgi.dll/d3d12.dll
    let has_addon = mods.iter().any(|m| {
        m.enabled
            && m.kind == ModKind::VisualAddon
            && m.display_dir == "bin\\"
            && (m.name.to_ascii_lowercase().ends_with(".addon64")
                || m.name.to_ascii_lowercase().ends_with(".addon"))
    });
    if has_addon && !has_active_dxgi_or_d3d12 {
        conflicts.push(ModConflict {
            id: "mods.addon_needs_reshade".into(),
            kind: ConflictKind::AddonNeedsReShade,
            severity: ConflictSeverity::Info,
            title: "ReShade add-on needs ReShade DX12".into(),
            detail: "Drop ReShade's dxgi.dll (or d3d12.dll) onto the launcher so your .addon64 add-on can load.".into(),
            fix_label: None,
            fix: None,
            related_mod_id: None,
        });
    }

    ModInventory {
        vise: vise_status,
        vise_menu_enabled,
        vise_rollback_version,
        mods,
        conflicts,
        has_reshade,
        has_stashed_proxies,
    }
}

/// Toggle a single mod entry ON/OFF atomically using `move_no_replace`.
pub fn toggle_mod(root: &Path, entry: &ModEntry) -> Result<bool> {
    ensure!(
        !entry.protected,
        "Protected VISE core file cannot be toggled individually"
    );
    clean(&entry.path)?;
    ensure!(entry.path.exists(), "Mod file no longer exists on disk");

    let target = match entry.display_dir.as_str() {
        "bin\\scripts\\" => {
            let live = inside(root, &PathBuf::from("bin/scripts").join(&entry.name))?;
            let off = inside(
                root,
                &PathBuf::from("bin/scripts/disabled").join(&entry.name),
            )?;
            if entry.enabled { off } else { live }
        }
        "bin\\plugins\\" => {
            let live = inside(root, &PathBuf::from("bin/plugins").join(&entry.name))?;
            let off = inside(
                root,
                &PathBuf::from("bin/plugins/.disabled").join(&entry.name),
            )?;
            if entry.enabled { off } else { live }
        }
        "bin\\mods\\stream\\" => {
            let live = inside(root, &PathBuf::from("bin/mods/stream").join(&entry.name))?;
            let off = inside(
                root,
                &PathBuf::from("bin/mods/stream/.disabled").join(&entry.name),
            )?;
            if entry.enabled { off } else { live }
        }
        "bin\\reshade-presets\\" => {
            let live = inside(
                root,
                &PathBuf::from("bin/reshade-presets").join(&entry.name),
            )?;
            let off = inside(
                root,
                &PathBuf::from("bin/reshade-presets/.disabled").join(&entry.name),
            )?;
            if entry.enabled { off } else { live }
        }
        "bin\\" | "mods\\" | "bin\\mods\\" | "%LOCALAPPDATA%\\larp\\mods\\" => {
            let parent = entry.path.parent().context("Missing parent directory")?;
            if entry.enabled {
                parent.join(format!("{}.disabled", entry.name))
            } else {
                parent.join(&entry.name)
            }
        }
        other => bail!("Unsupported mod folder '{other}'"),
    };

    move_no_replace(&entry.path, &target)?;
    Ok(!entry.enabled)
}

/// Safely remove an installed mod file or pack directory (protects VISE core DLLs).
pub fn remove_mod(root: &Path, entry: &ModEntry) -> Result<()> {
    ensure!(
        !entry.protected,
        "Protected VISE core file cannot be removed individually"
    );
    let lower = entry.name.to_ascii_lowercase();
    ensure!(
        !matches!(lower.as_str(), "xinput1_4.dll" | "vise_core.dll")
            && !(lower == "vicehook.dll" && entry.display_dir == "bin\\"),
        "Use the VISE Master toggle to disable core VISE files"
    );
    clean(&entry.path)?;
    // Verify containment inside root or %LOCALAPPDATA%\larp\mods
    let canon_root = root.canonicalize()?;
    let canon_target = entry.path.canonicalize()?;
    let in_root = canon_target.starts_with(&canon_root);
    let in_appdata = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .and_then(|l| l.join("larp").join("mods").canonicalize().ok())
        .is_some_and(|m| canon_target.starts_with(&m));
    ensure!(
        in_root || in_appdata,
        "Refusing to delete file outside managed mod directories"
    );
    remove_path_safe(&entry.path)
}

impl ConflictFix {
    /// The file or folder this fix would permanently delete right now.
    pub fn deletes(&self, root: &Path) -> Option<PathBuf> {
        let unless_free = |path: PathBuf, disabled: PathBuf| {
            disabled.try_exists().unwrap_or(true).then_some(path)
        };
        match self {
            Self::DisableViseMnk => unless_free(
                bin_plugins(root).join("vise-mnk.asi"),
                bin_plugins(root).join(".disabled/vise-mnk.asi"),
            ),
            Self::DisableExternalViceHook(path) => {
                unless_free(path.clone(), path.with_file_name("ViceHook.dll.disabled"))
            }
            Self::RemoveDuplicatePlugin(path) => unless_free(path.clone(), disabled_copy(path)),
            Self::RemoveDisabledTwin(path) => Some(path.clone()),
            Self::DisableMod { .. }
            | Self::MoveReShadeToD3d12
            | Self::DisableWinmmProxy
            | Self::EnableVise => None,
        }
    }
}

fn disabled_copy(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".disabled");
    path.with_file_name(name)
}

/// Execute a 1-click conflict resolution fix and return a short human-readable status note.
/// A fix that deletes a file only runs when `approved_deletion` names that exact file.
pub fn resolve_conflict(
    root: &Path,
    conflict: &ModConflict,
    approved_deletion: Option<&Path>,
) -> Result<String> {
    let fix = conflict
        .fix
        .as_ref()
        .context("This notice does not have an automatic fix")?;
    let deletes = fix.deletes(root);
    ensure!(
        deletes.is_none() || deletes.as_deref() == approved_deletion,
        "This fix deletes a file, so it has to be confirmed first"
    );
    match fix {
        ConflictFix::DisableViseMnk => {
            let live = inside(root, Path::new("bin/plugins/vise-mnk.asi"))?;
            let off = inside(root, Path::new("bin/plugins/.disabled/vise-mnk.asi"))?;
            if deletes.is_some() {
                remove_path_safe(&live)?;
            } else {
                move_no_replace(&live, &off)?;
            }
            Ok("Disabled vise-mnk.asi".into())
        }
        ConflictFix::DisableMod { path, name } => {
            clean(path)?;
            let dst = path
                .parent()
                .context("Missing parent")?
                .join(format!("{name}.disabled"));
            move_no_replace(path, &dst)?;
            Ok(format!("Disabled {name}"))
        }
        ConflictFix::DisableExternalViceHook(path) => {
            clean(path)?;
            if deletes.is_some() {
                remove_path_safe(path)?;
            } else {
                move_no_replace(path, &path.with_file_name("ViceHook.dll.disabled"))?;
            }
            Ok("Disabled duplicate ViceHook.dll".into())
        }
        ConflictFix::RemoveDuplicatePlugin(path) => {
            clean(path)?;
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "duplicate".into());
            if deletes.is_some() {
                remove_path_safe(path)?;
            } else {
                move_no_replace(path, &disabled_copy(path))?;
            }
            Ok(format!("Disabled duplicate copy of {name}"))
        }
        ConflictFix::MoveReShadeToD3d12 => {
            let src = inside(root, Path::new("bin/dxgi.dll"))?;
            let dst = inside(root, Path::new("bin/d3d12.dll"))?;
            move_no_replace(&src, &dst)?;
            Ok("Moved ReShade to bin\\d3d12.dll".into())
        }
        ConflictFix::DisableWinmmProxy => {
            let src = inside(root, Path::new("bin/winmm.dll"))?;
            let dst = inside(root, Path::new("bin/winmm.dll.disabled"))?;
            move_no_replace(&src, &dst)?;
            Ok("Disabled bin\\winmm.dll".into())
        }
        ConflictFix::RemoveDisabledTwin(twin_path) => {
            clean(twin_path)?;
            remove_path_safe(twin_path)?;
            Ok("Cleaned disabled duplicate copy".into())
        }
        ConflictFix::EnableVise => {
            vise::toggle_vise_master(root, true)?;
            Ok("VISE enabled".into())
        }
    }
}

/// Stash `bin\{dxgi,d3d12,winmm}.dll` into `mods\.clean-session-stash\` for a Clean Launch session.
pub fn stash_proxies_for_clean_launch(root: &Path) -> Result<Vec<String>> {
    let bin = inside(root, Path::new("bin"))?;
    let mut found = Vec::new();
    for &name in CLEAN_STASH_PROXIES {
        let p = bin.join(name);
        if p.is_file() && no_link(&p).is_ok() {
            found.push(name.to_string());
        }
    }
    if found.is_empty() {
        return Ok(Vec::new());
    }

    ensure_mods_dirs(root)?;
    let stash = inside(root, Path::new("mods/.clean-session-stash"))?;
    fs::create_dir_all(&stash)?;
    no_link(&stash)?;

    let mut moved = Vec::new();
    for name in &found {
        safe_name(name)?;
        let src = bin.join(name);
        let dst = stash.join(name);
        if let Err(e) = move_no_replace(&src, &dst) {
            // Roll back any already-moved proxies on partial failure
            for prev in &moved {
                let _ = move_no_replace(&stash.join(prev), &bin.join(prev));
            }
            return Err(e);
        }
        moved.push(name.clone());
    }

    let manifest = CleanStashManifest {
        pid: std::process::id(),
        files: moved.clone(),
    };
    atomic(
        &stash.join("manifest.json"),
        &serde_json::to_vec(&manifest)?,
    )?;
    Ok(moved)
}

/// Restore any proxies parked in `mods\.clean-session-stash\` back to `bin\` (idempotent & crash-safe).
pub fn restore_stashed_proxies(root: &Path) -> Result<Vec<String>> {
    let stash = inside(root, Path::new("mods/.clean-session-stash"))?;
    if !stash.try_exists()? || !stash.is_dir() {
        return Ok(Vec::new());
    }
    no_link(&stash)?;
    let bin = inside(root, Path::new("bin"))?;
    fs::create_dir_all(&bin)?;
    no_link(&bin)?;

    let mut restored = Vec::new();
    let mut left_behind = false;
    for &name in CLEAN_STASH_PROXIES {
        let src = stash.join(name);
        if !src.is_file() {
            continue;
        }
        let dst = bin.join(name);
        if dst.try_exists()? {
            left_behind = true;
            continue;
        }
        move_no_replace(&src, &dst)?;
        restored.push(name.to_string());
    }

    if !left_behind {
        let _ = remove_path_safe(&stash.join("manifest.json"));
        let _ = fs::remove_dir(&stash);
    }
    Ok(restored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_detects_conflicts_and_resolves_them() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin/plugins"))?;
        fs::create_dir_all(root.join("mods"))?;

        // Install VISE
        let zip = vise::build_synthetic_vise_zip("0.8.0", false);
        let mut cfg = LmbConfig::default();
        cfg.mods.vise_auto_disable_mnk = false; // keep vise-mnk.asi active to trigger collision
        vise::install_vise_from_zip_bytes(root, &zip, None, &cfg)?;

        // Drop conflicting duplicate ViceHook.dll in mods/, winmm.dll in bin/, ReShade dxgi.dll + PandaMart.asi
        fs::write(
            root.join("mods/ViceHook.dll"),
            pe::synthetic_pe(0x8664, true, b"vh"),
        )?;
        fs::write(
            root.join("bin/winmm.dll"),
            pe::synthetic_pe(0x8664, true, b"winmm"),
        )?;
        fs::write(root.join("bin/dxgi.dll"), pe::synthetic_reshade_dll())?;
        fs::write(
            root.join("bin/plugins/PandaMart.asi"),
            pe::synthetic_pe(0x8664, true, b"pm"),
        )?;
        // Duplicate plugin in two folders
        fs::write(
            root.join("bin/plugins/overkill.asi"),
            pe::synthetic_pe(0x8664, true, b"ok"),
        )?;
        fs::write(
            root.join("mods/overkill.asi"),
            pe::synthetic_pe(0x8664, true, b"ok"),
        )?;

        let inv = scan(root, &cfg, None);
        assert!(inv.vise_active());
        assert!(inv.has_reshade);
        assert!(
            inv.conflicts
                .iter()
                .any(|c| c.kind == ConflictKind::ViseMnkCollision)
        );
        assert!(
            inv.conflicts
                .iter()
                .any(|c| c.kind == ConflictKind::ExternalViceHook)
        );
        assert!(
            inv.conflicts
                .iter()
                .any(|c| c.kind == ConflictKind::DuplicatePlugin)
        );
        assert!(inv.conflicts.iter().any(|c| c.id == "mods.proxy_slot_dxgi"));
        assert!(
            inv.conflicts
                .iter()
                .any(|c| c.id == "mods.proxy_slot_winmm")
        );

        // Resolve every fixable conflict
        for c in &inv.conflicts {
            if c.fix.is_some() {
                let deletes = c.fix.as_ref().and_then(|fix| fix.deletes(root));
                if deletes.is_some() {
                    assert!(resolve_conflict(root, c, None).is_err());
                    assert!(resolve_conflict(root, c, Some(root)).is_err());
                    assert!(deletes.as_ref().unwrap().exists());
                }
                resolve_conflict(root, c, deletes.as_deref())?;
            }
        }
        let after = scan(root, &cfg, None);
        assert!(
            after.conflicts.is_empty(),
            "Expected 0 conflicts after auto-fix, got: {:?}",
            after.conflicts
        );
        assert!(root.join("bin/d3d12.dll").is_file());
        assert!(!root.join("bin/dxgi.dll").exists());
        assert!(root.join("bin/winmm.dll.disabled").is_file());
        Ok(())
    }

    #[test]
    fn clean_launch_stash_and_restore_round_trips_safely() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin"))?;
        fs::write(root.join("bin/dxgi.dll"), b"reshade-bytes")?;
        fs::write(root.join("bin/winmm.dll"), b"winmm-bytes")?;

        let moved = stash_proxies_for_clean_launch(root)?;
        assert_eq!(moved, vec!["dxgi.dll", "winmm.dll"]);
        assert!(!root.join("bin/dxgi.dll").exists());
        assert!(!root.join("bin/winmm.dll").exists());
        assert!(root.join("mods/.clean-session-stash/dxgi.dll").is_file());

        let restored = restore_stashed_proxies(root)?;
        assert_eq!(restored, vec!["dxgi.dll", "winmm.dll"]);
        assert_eq!(fs::read(root.join("bin/dxgi.dll"))?, b"reshade-bytes");
        assert_eq!(fs::read(root.join("bin/winmm.dll"))?, b"winmm-bytes");
        assert!(!root.join("mods/.clean-session-stash").exists());
        Ok(())
    }

    #[test]
    fn toggle_and_remove_mod_respect_no_replace_and_protection() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("bin/scripts"))?;
        fs::write(root.join("bin/scripts/test.luau"), b"print(1)")?;

        let cfg = LmbConfig::default();
        let inv = scan(root, &cfg, None);
        let entry = inv.mods.iter().find(|m| m.name == "test.luau").unwrap();
        assert!(entry.enabled);

        assert!(!toggle_mod(root, entry)?);
        assert!(root.join("bin/scripts/disabled/test.luau").is_file());

        let inv2 = scan(root, &cfg, None);
        let entry2 = inv2.mods.iter().find(|m| m.name == "test.luau").unwrap();
        assert!(!entry2.enabled);
        assert!(toggle_mod(root, entry2)?);
        assert!(root.join("bin/scripts/test.luau").is_file());

        let inv3 = scan(root, &cfg, None);
        let entry3 = inv3.mods.iter().find(|m| m.name == "test.luau").unwrap();
        remove_mod(root, entry3)?;
        assert!(!root.join("bin/scripts/test.luau").exists());
        Ok(())
    }
}
