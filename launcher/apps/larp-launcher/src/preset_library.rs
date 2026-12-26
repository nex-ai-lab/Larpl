use anyhow::{Context, Result, ensure};
use larp_settings::lmb_config::LmbConfig;
use larp_settings_core::presets::{self, BUILTIN_PRESETS, ImportedPreset, Preset};
use larp_settings_core::{
    registry::{PresetScope, RAW_BLOCK_REGISTRY, REGISTRY, SettingId},
    toml::{LmbDoc, LmbValue, migrate_in_place},
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub fn display_name(name: &str) -> &str {
    match name {
        "ps5_pro" => "PS5 Pro",
        "series_x" => "Series X",
        "series_s" => "Series S",
        "low_spec_8gb" => "Low-Spec 8GB",
        "high_end_pc" => "High-End PC",
        name => name,
    }
}

fn read_preset(path: &Path) -> Result<ImportedPreset> {
    ensure!(is_toml(path), "Choose a .toml preset");
    let bytes = crate::read(path, 2 << 20).context("Cannot read preset file")?;
    let text = std::str::from_utf8(&bytes).context("Preset file must be UTF-8 text")?;
    let mut imported = presets::import_preset(text)?;
    let name = imported.preset.name.trim();
    let path_like = name.contains(['/', '\\', ':']);
    if path_like {
        imported.stripped_keys.push("meta.name".into());
    }
    let name = if name == "Imported" || path_like {
        path.file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("Imported preset")
    } else {
        name
    };
    let name: String = name
        .chars()
        .filter(|ch| !ch.is_control() && !matches!(ch, '/' | '\\' | ':'))
        .take(80)
        .collect();
    imported.preset.name = if name.is_empty() {
        "Imported preset".into()
    } else {
        name
    };
    Ok(imported)
}

pub fn is_toml(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
}

pub fn discover(root: &Path) -> Vec<Preset> {
    let mut presets = BUILTIN_PRESETS.to_vec();
    let Ok(dir) = crate::inside(root, Path::new("presets")) else {
        return presets;
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return presets;
    };
    let mut paths: Vec<_> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .collect();
    paths.sort();
    for path in paths {
        if is_toml(&path)
            && let Ok(mut imported) = read_preset(&path)
        {
            make_unique(&presets, &mut imported.preset);
            presets.push(imported.preset);
        }
    }
    presets
}

fn make_unique(presets: &[Preset], preset: &mut Preset) {
    let original = preset.name.clone();
    let mut suffix = 1;
    while preset.name.eq_ignore_ascii_case("Custom")
        || presets.iter().any(|other| {
            other.name.eq_ignore_ascii_case(&preset.name)
                || display_name(&other.name).eq_ignore_ascii_case(display_name(&preset.name))
        })
    {
        suffix += 1;
        preset.name = format!("{original} ({suffix})");
    }
}

pub fn stage_import(
    root: &Path,
    path: &Path,
    library: &[Preset],
) -> Result<(ImportedPreset, PathBuf)> {
    let mut imported = read_preset(path)?;
    make_unique(library, &mut imported.preset);
    let dir = crate::inside(root, Path::new("presets"))?;
    fs::create_dir_all(&dir)?;
    let target = dir.join(format!("preset-{}.toml", crate::nonce()));
    let cleaned = presets::export_preset(&imported.preset.settings, &imported.preset.name);
    crate::atomic(&target, cleaned.as_bytes())?;
    Ok((imported, target))
}

mod legacy;

fn canonical_default(def: &larp_settings_core::registry::SettingDef) -> &'static str {
    match (def.default, def.kind) {
        ("on", larp_settings_core::registry::Kind::Bool) => "true",
        ("off", larp_settings_core::registry::Kind::Bool) => "false",
        (value, _) => value,
    }
}

fn post_v081_quality_settings_default(doc: &LmbDoc) -> bool {
    REGISTRY.iter().all(|def| {
        if def.id == SettingId::GraphicsPreset
            || def.preset_scope != PresetScope::Quality
            || legacy::V081_SETTINGS
                .iter()
                .any(|&(section, key, _)| section == def.section && key == def.key)
        {
            return true;
        }
        match doc.get(def.section, def.key).and_then(LmbValue::scalar_text) {
            None => true,
            Some(value) => value.eq_ignore_ascii_case(canonical_default(def)),
        }
    })
}

pub fn settings_fingerprint(doc: &LmbDoc) -> String {
    let console = doc
        .get("meta", "console")
        .and_then(LmbValue::scalar_text)
        .unwrap_or_else(|| "series-x".into());
    let settings = REGISTRY
        .iter()
        .filter(|def| {
            def.id != SettingId::GraphicsPreset && def.preset_scope == PresetScope::Quality
        })
        .map(|def| (def.section, def.key, canonical_default(def)));
    fingerprint(
        doc,
        Some(console),
        settings,
        RAW_BLOCK_REGISTRY.iter().map(|def| def.key),
    )
}

pub fn legacy_v081_settings_fingerprint(doc: &LmbDoc) -> String {
    fingerprint(
        doc,
        None,
        legacy::V081_SETTINGS.iter().copied(),
        legacy::RAW_BLOCK.iter().copied(),
    )
}

pub fn legacy_v080_settings_fingerprint(doc: &LmbDoc) -> String {
    let settings = legacy::V081_SETTINGS
        .iter()
        .filter_map(|&(section, key, default)| {
            let default = match (section, key) {
                ("graphics", "fg_camera") | ("controls", "ds_ps5_feel") => return None,
                ("graphics", "sharpen_mode") => "nis",
                ("controls", "pad_first_person") => "square_dpad_down",
                _ => default,
            };
            Some((section, key, default))
        });
    fingerprint(doc, None, settings, legacy::RAW_BLOCK.iter().copied())
}

fn fingerprint(
    doc: &LmbDoc,
    console: Option<String>,
    settings: impl Iterator<Item = (&'static str, &'static str, &'static str)>,
    raw_block: impl Iterator<Item = &'static str>,
) -> String {
    let values = console
        .into_iter()
        .chain(settings.map(|(section, key, default)| {
            match doc.get(section, key) {
                Some(LmbValue::Array(items)) => items
                    .iter()
                    .filter_map(LmbValue::as_str)
                    .collect::<Vec<_>>()
                    .join(", "),
                value => value
                    .and_then(LmbValue::scalar_text)
                    .unwrap_or_else(|| default.to_owned()),
            }
        }))
        .chain(raw_block.map(|key| {
            doc.get("raw_block", key)
                .and_then(LmbValue::scalar_text)
                .unwrap_or_else(|| "default".into())
        }))
        .collect::<Vec<_>>();
    let data = serde_json::to_vec(&values).expect("setting values are strings");
    format!("{:x}", Sha256::digest(data))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetStamp {
    Missing,
    Current,
    Legacy,
    Modified,
}

fn matches_v080_low_spec_migrated_by_v081(doc: &LmbDoc, stored: &str) -> bool {
    if doc.get("meta", "launcher_preset").and_then(LmbValue::as_str) != Some("low_spec_8gb") {
        return false;
    }
    let ui_half_is_default = match doc.get("graphics", "ui_half") {
        None => true,
        Some(value) => value
            .scalar_text()
            .is_some_and(|text| text.eq_ignore_ascii_case("default")),
    };
    if !ui_half_is_default {
        return false;
    }
    let mut pre_v081 = doc.clone();
    pre_v081.set("graphics", "ui_half", "half");
    stored == legacy_v080_settings_fingerprint(&pre_v081)
}

pub fn preset_stamp(doc: &LmbDoc) -> PresetStamp {
    let Some(stored) = doc
        .get("meta", "launcher_preset_settings")
        .and_then(LmbValue::as_str)
    else {
        return PresetStamp::Missing;
    };
    if stored == settings_fingerprint(doc) {
        PresetStamp::Current
    } else if post_v081_quality_settings_default(doc)
        && (stored == legacy_v081_settings_fingerprint(doc)
            || stored == legacy_v080_settings_fingerprint(doc)
            || matches_v080_low_spec_migrated_by_v081(doc, stored))
    {
        PresetStamp::Legacy
    } else {
        PresetStamp::Modified
    }
}

pub(crate) fn stamp_settings(doc: &mut LmbDoc) {
    let fingerprint = settings_fingerprint(doc);
    doc.set("meta", "launcher_preset_settings", fingerprint.as_str());
}

pub fn apply(cfg: &mut LmbConfig, preset: &Preset) {
    cfg.edit_document(|doc| {
        presets::apply_preset(doc, preset);
        let detected = presets::detect_active_preset(doc, &BUILTIN_PRESETS[..]);
        if detected == "Custom" {
            doc.remove("meta", "profile");
        } else {
            doc.set("meta", "profile", detected);
        }
        migrate_in_place(doc);
        // This launcher metadata only tracks the displayed name. Starting the
        // game always reads the copied settings above from the document.
        doc.set("meta", "launcher_preset", preset.name.as_str());
        stamp_settings(doc);
    });
}

/// Match the exact template name, display name, or an older CLI spelling.
pub fn find<'a>(presets: &'a [Preset], name: &str) -> Option<&'a Preset> {
    let name = name.trim();
    let normalized = name.replace([' ', '-', '_'], "");
    let equivalent = |label: &str| {
        label
            .replace([' ', '-', '_'], "")
            .eq_ignore_ascii_case(&normalized)
    };
    presets
        .iter()
        .find(|preset| {
            preset.name.eq_ignore_ascii_case(name)
                || display_name(&preset.name).eq_ignore_ascii_case(name)
        })
        .or_else(|| {
            presets
                .iter()
                .find(|preset| equivalent(&preset.name) || equivalent(display_name(&preset.name)))
        })
        .or_else(|| {
            let id = match LmbConfig::canonical_profile_name(name)? {
                "low-end" | "low-spec" => "low_spec_8gb",
                "high-end" => "high_end_pc",
                _ => return None,
            };
            presets.iter().find(|preset| preset.name == id)
        })
}
