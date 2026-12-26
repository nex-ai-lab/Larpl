//! Shareable external preset import (`.ini` community presets & `.toml`) and `.toml` export.
//!
//! Preserves 1:1 graphics, console, and display tuning settings while strictly protecting
//! user-local paths (`game_dir`, `cache_dir`), add-on ownership, controls, mods, and security
//! settings (`[launcher] allow_custom_binary`, path overrides).

use crate::lmb_config::{
    CANONICAL_GAME_KEYS, LmbConfig, RR_RT_BLEND_RETIRED, TomlValue, normalize_ui_half,
    normalize_upscaler_mode,
};
use anyhow::{Result, bail};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresetImportReport {
    pub format: &'static str,
    pub applied_keys: usize,
    pub skipped_keys: usize,
}

/// Export the current graphics, console, and portable display settings to a clean shareable `.toml`
/// preset (omitting local machine paths, monitor indices, add-on ownership, and launcher flags).
pub fn export_preset_toml(cfg: &LmbConfig) -> String {
    export_preset_document(&cfg.document(), "Shared preset")
}

/// Materialize inherited registry defaults so even a fresh config exports an
/// applicable template. The shared codec owns the portable allowlist.
pub fn export_preset_document(doc: &larp_settings_core::toml::LmbDoc, name: &str) -> String {
    use larp_settings_core::registry::{REGISTRY, SettingId, Surface};
    let mut doc = doc.clone();
    for def in REGISTRY {
        if def.surface == Surface::Both
            && def.id != SettingId::GraphicsPreset
            && doc.get(def.section, def.key).is_none()
        {
            doc.set(def.section, def.key, def.default);
        }
    }
    larp_settings_core::presets::export_preset(&doc, name)
}

fn looks_like_toml(text: &str, filename_hint: Option<&str>) -> bool {
    if filename_hint
        .and_then(|n| std::path::Path::new(n).extension().and_then(|e| e.to_str()))
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
    {
        return true;
    }
    for raw in text.trim_start_matches('\u{feff}').lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let sec = line[1..line.len() - 1].trim().to_ascii_lowercase();
            if matches!(
                sec.as_str(),
                "meta" | "display" | "graphics" | "graphics.game" | "overrides"
            ) {
                return true;
            }
        }
        if line.starts_with("launcher.") || line.starts_with("game.") {
            return false;
        }
    }
    false
}

fn parse_ini_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn parse_nr_pct(raw: &str) -> Option<u32> {
    let trimmed = raw.trim().trim_end_matches('%');
    let v = trimmed.parse::<f32>().ok()?;
    if !(0.0..=100.0).contains(&v) {
        return None;
    }
    if v <= 1.0 && raw.contains('.') && !raw.ends_with('%') {
        Some((v * 100.0).round() as u32)
    } else {
        Some(v.round() as u32)
    }
}

/// Import a community `.ini` preset (such as `PS5_PRO_PRESET_UPDATED.ini`) or a shareable `.toml`
/// preset into `target`, preserving personal paths, add-ons, controls, mods, and security settings.
pub fn import_preset_str(
    target: &mut LmbConfig,
    text: &str,
    filename_hint: Option<&str>,
) -> Result<PresetImportReport> {
    let clean_text = text.trim_start_matches('\u{feff}');
    if looks_like_toml(clean_text, filename_hint) {
        return import_toml_preset(target, clean_text);
    }
    import_ini_preset(target, clean_text)
}

fn import_toml_preset(target: &mut LmbConfig, text: &str) -> Result<PresetImportReport> {
    use larp_settings_core::{
        presets,
        registry::{RAW_BLOCK_REGISTRY, REGISTRY},
    };
    let imported = presets::import_preset(text)?;
    let doc = &imported.preset.settings;
    let applied_keys = REGISTRY
        .iter()
        .filter(|def| doc.get(def.section, def.key).is_some())
        .count()
        + RAW_BLOCK_REGISTRY
            .iter()
            .filter(|def| doc.get("raw_block", def.key).is_some())
            .count();
    target.edit_document(|doc| presets::apply_preset(doc, &imported.preset));
    Ok(PresetImportReport {
        format: "toml",
        applied_keys,
        skipped_keys: imported.stripped_keys.len(),
    })
}

fn import_ini_preset(target: &mut LmbConfig, text: &str) -> Result<PresetImportReport> {
    let mut next = target.clone();
    let mut applied = 0usize;
    let mut skipped = 0usize;
    let mut cleared_game = false;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty()
            || line.starts_with(';')
            || line.starts_with('#')
            || line.starts_with('[')
        {
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            continue;
        };
        let key = k_raw.trim();
        let val = v_raw.trim().trim_matches('"');
        if key.is_empty() {
            continue;
        }

        if key.starts_with("bindings.") || key.starts_with("Bindings.") {
            skipped += 1;
            continue;
        }
        if key.eq_ignore_ascii_case("game.*") {
            if val.eq_ignore_ascii_case("default") {
                next.graphics.game.clear();
                cleared_game = true;
            }
            continue;
        }
        if key.eq_ignore_ascii_case("launcher.*") {
            continue;
        }

        if let Some(lkey) = key
            .strip_prefix("launcher.")
            .or_else(|| key.strip_prefix("Launcher."))
        {
            let lk = lkey.trim().to_ascii_lowercase();
            let lv = val.to_ascii_lowercase();
            if lv.is_empty() || lv == "default" {
                continue;
            }
            match lk.as_str() {
                "_console" | "console" => {
                    next.meta.console = if matches!(lv.as_str(), "s" | "series-s" | "xss") {
                        "series-s".into()
                    } else {
                        "series-x".into()
                    };
                    applied += 1;
                }
                "movies" => {
                    next.graphics.movies = lv;
                    applied += 1;
                }
                "depth_of_field" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.depth_of_field = b;
                        applied += 1;
                    }
                }
                "vignette" | "dark_edges" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.vignette = b;
                        applied += 1;
                    }
                }
                "aim_vignette" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.extra_keys
                            .entry("graphics".into())
                            .or_default()
                            .insert("aim_vignette".into(), TomlValue::Bool(b));
                        applied += 1;
                    }
                }
                "heatwave" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.heatwave = b;
                        applied += 1;
                    }
                }
                "rt_ultra" => {
                    next.graphics.rt_ultra = lv;
                    applied += 1;
                }
                "rt_gi_ultra" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.rt_gi_ultra = b;
                        applied += 1;
                    }
                }
                "rr_rt_blend" => {
                    next.graphics.rr_rt_blend = RR_RT_BLEND_RETIRED.into();
                    applied += 1;
                }
                "ui_half" => {
                    next.graphics.ui_half = normalize_ui_half(&lv);
                    applied += 1;
                }
                "weather_fix" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.weather_fix = b;
                        applied += 1;
                    }
                }
                "rain_fix" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.rain_fix = b;
                        applied += 1;
                    }
                }
                "hair_tile_shadows" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.hair_tile_shadows = b;
                        applied += 1;
                    }
                }
                "aniso_16" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.aniso_16 = b;
                        applied += 1;
                    }
                }
                "view_distance" => {
                    next.graphics.view_distance = val.into();
                    applied += 1;
                }
                "resolution" => {
                    next.set_resolution(&lv);
                    applied += 1;
                }
                "vsync" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.display.vsync = b;
                        applied += 1;
                    }
                }
                "no_tearing" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.display.no_tearing = b;
                        applied += 1;
                    }
                }
                "background_fps" => {
                    if let Ok(n) = lv.parse::<u32>() {
                        next.display.background_fps = n;
                        applied += 1;
                    }
                }
                "hdr" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.display.hdr = b;
                        applied += 1;
                    }
                }
                "hdr_auto" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.display.hdr_auto = b;
                        applied += 1;
                    }
                }
                "hdr_paper_white" => {
                    if let Ok(n) = lv.parse::<u32>() {
                        next.display.hdr_paper_white = n.clamp(80, 500);
                        applied += 1;
                    }
                }
                "hdr_tonemap" => {
                    next.display.hdr_tonemap = if lv == "game" { "vanilla".into() } else { lv };
                    applied += 1;
                }
                "hdr_max_nits" | "hdr_peak_nits" => {
                    if lv == "display" || lv == "auto" {
                        next.display.hdr_peak_nits = 0;
                        applied += 1;
                    } else if let Ok(n) = lv.parse::<u32>() {
                        next.display.hdr_peak_nits = n;
                        applied += 1;
                    }
                }
                "low_memory" => {
                    next.graphics.low_memory = lv;
                    applied += 1;
                }
                "stream_budget" => {
                    if lv == "title" || lv == "auto" {
                        next.graphics.stream_budget = 0;
                        applied += 1;
                    } else if let Ok(n) = lv.parse::<u32>() {
                        next.graphics.stream_budget = n;
                        applied += 1;
                    }
                }
                "card_budget" => {
                    if lv == "auto" {
                        next.graphics.card_budget = 0;
                        applied += 1;
                    } else if let Ok(n) = lv.parse::<u32>() {
                        next.graphics.card_budget = n;
                        applied += 1;
                    }
                }
                "dlss_preset" => {
                    next.graphics.dlss_preset = lv;
                    applied += 1;
                }
                "streamline" => {
                    next.graphics.streamline = lv;
                    applied += 1;
                }
                "frame_warp" => {
                    next.graphics.frame_warp = lv;
                    applied += 1;
                }
                "mfg_unlocker" => {
                    next.graphics.mfg_unlocker = lv;
                    applied += 1;
                }
                "xess_fg" => {
                    next.graphics.xess_fg = lv;
                    applied += 1;
                }
                "shader_replace" => {
                    next.graphics.shader_replace = lv;
                    applied += 1;
                }
                "dlss_nr" => {
                    if let Some(b) = parse_ini_bool(&lv) {
                        next.graphics.dlss_nr = b;
                        applied += 1;
                    }
                }
                "dlss_nr_build" => {
                    next.graphics.dlss_nr_build = lv;
                    applied += 1;
                }
                "dlss_nr_intensity" => {
                    if let Some(n) = parse_nr_pct(&lv) {
                        next.graphics.dlss_nr_intensity = n;
                        applied += 1;
                    }
                }
                "dlss_nr_structure" => {
                    if let Some(n) = parse_nr_pct(&lv) {
                        next.graphics.dlss_nr_structure = n;
                        applied += 1;
                    }
                }
                "dlss_nr_tone" => {
                    if let Some(n) = parse_nr_pct(&lv) {
                        next.graphics.dlss_nr_tone = n;
                        applied += 1;
                    }
                }
                "dlss_nr_skin" => {
                    if let Some(n) = parse_nr_pct(&lv) {
                        next.graphics.dlss_nr_skin = n;
                        applied += 1;
                    }
                }
                _ => {
                    skipped += 1;
                }
            }
            continue;
        }

        let gk = key.to_ascii_lowercase();
        let gv = val.to_ascii_lowercase();
        if gv.is_empty() || gv == "default" {
            continue;
        }
        if matches!(gk.as_str(), "desired_fps" | "precompile" | "first_person") {
            skipped += 1;
            continue;
        }
        match gk.as_str() {
            "upscaler" => {
                next.graphics.upscaler = gv;
                applied += 1;
            }
            "upscaler_mode" => {
                next.graphics.upscaler_mode = normalize_upscaler_mode(&gv);
                applied += 1;
            }
            "rr_mode" => {
                next.graphics.rr_mode = gv;
                applied += 1;
            }
            "frame_generator" => {
                next.graphics.frame_generator = if gv == "skodar" { "dlss".into() } else { gv };
                applied += 1;
            }
            "frame_generation" => {
                next.graphics.frame_generation = gv;
                applied += 1;
            }
            "reflex" => {
                next.graphics.reflex = gv;
                applied += 1;
            }
            "frame_rate" => {
                if let Ok(n) = gv.parse::<u32>() {
                    next.display.frame_rate = n;
                    applied += 1;
                }
            }
            "vram_limit" => {
                next.graphics.vram_limit = gv;
                applied += 1;
            }
            "depth_of_field" => {
                if let Some(b) = parse_ini_bool(&gv) {
                    next.graphics.depth_of_field = b;
                    applied += 1;
                }
            }
            "tree_tessellation_enabled" => {
                if let Some(b) = parse_ini_bool(&gv) {
                    next.graphics.tree_tessellation_enabled = b;
                    applied += 1;
                }
            }
            "hdr_peak_nits" => {
                if let Ok(n) = gv.parse::<u32>() {
                    next.display.hdr_peak_nits = n;
                    applied += 1;
                }
            }
            "sync_interval" => {
                if let Ok(n) = gv.parse::<u32>() {
                    next.display.sync_interval = n.min(4);
                    applied += 1;
                }
            }
            "resolution" => {
                next.set_resolution(&gv);
                applied += 1;
            }
            "borderless" => {
                if let Some(b) = parse_ini_bool(&gv) {
                    next.display.window_mode = if b { "borderless" } else { "windowed" }.into();
                    applied += 1;
                }
            }
            other if !CANONICAL_GAME_KEYS.contains(&other) => {
                next.graphics.game.insert(other.into(), val.into());
                applied += 1;
            }
            _ => {
                skipped += 1;
            }
        }
    }

    if applied == 0 && !cleared_game {
        bail!("No recognized preset settings found in file");
    }
    next.meta.profile = "custom".into();
    next.dedup_canonical_game_keys();
    *target = next;
    Ok(PresetImportReport {
        format: "ini",
        applied_keys: applied,
        skipped_keys: skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_community_ini_preset_preserves_1_to_1_graphics_and_personal_fields() -> Result<()> {
        let mut cfg = LmbConfig::default();
        cfg.meta.game_dir = r"D:\Games\MyTitle".into();
        cfg.meta.cache_dir = r"E:\Cache\v07".into();
        cfg.meta.setup_done = true;
        cfg.controls.preset = "vodka".into();
        cfg.launcher.allow_custom_binary = false;

        let ps5_pro_ini = r#"
; larp preset 'PS5_PRO_PRESET_UPDATED.ini'
launcher.* = default
launcher._console = x
launcher.movies = off
launcher.vignette = off
launcher.depth_of_field = off
launcher.rr_rt_blend = auto
launcher.weather_fix = on
launcher.hair_tile_shadows = on
launcher.aniso_16 = on
launcher.hdr_paper_white = 150
launcher.hdr_tonemap = game
game.* = default
upscaler = dlss-rr
upscaler_mode = quality
frame_generator = dlss
rr_mode = quality
reflex = boost
frame_rate = 60
motion_blur = off
bvh_quality = ultra
directional_shadow_quality = low
local_shadow_quality = low
shadow_soft_shadows = high
tree_tessellation_enabled = on
global_illumination_quality = high
vehicle_max_texture_quality = ultra
desired_fps = 60
bindings.X = F
"#;

        let rep = import_preset_str(&mut cfg, ps5_pro_ini, Some("PS5_PRO_PRESET_UPDATED.ini"))?;
        assert_eq!(rep.format, "ini");
        assert!(rep.applied_keys >= 20);
        assert_eq!(cfg.meta.profile, "custom");
        assert_eq!(cfg.meta.console, "series-x");
        assert_eq!(cfg.meta.game_dir, r"D:\Games\MyTitle");
        assert_eq!(cfg.meta.cache_dir, r"E:\Cache\v07");
        assert!(cfg.meta.setup_done);
        assert_eq!(cfg.controls.preset, "vodka");
        assert_eq!(cfg.graphics.upscaler, "dlss-rr");
        assert_eq!(cfg.graphics.upscaler_mode, "quality");
        assert_eq!(cfg.graphics.rr_mode, "quality");
        assert_eq!(cfg.graphics.rr_rt_blend, "off");
        assert_eq!(cfg.graphics.reflex, "boost");
        assert_eq!(cfg.display.frame_rate, 60);
        assert_eq!(cfg.display.hdr_paper_white, 150);
        assert_eq!(cfg.display.hdr_tonemap, "vanilla");
        assert!(cfg.graphics.tree_tessellation_enabled);
        assert!(!cfg.graphics.vignette);
        assert_eq!(cfg.graphics.game["bvh_quality"], "ultra");
        assert_eq!(cfg.graphics.game["directional_shadow_quality"], "low");
        assert_eq!(cfg.graphics.game["shadow_soft_shadows"], "high");
        assert_eq!(cfg.graphics.game["motion_blur"], "off");
        assert!(!cfg.graphics.game.contains_key("desired_fps"));
        Ok(())
    }

    #[test]
    fn export_and_reimport_toml_preset_is_shareable_and_strips_personal_paths() -> Result<()> {
        let mut src = LmbConfig::default();
        src.meta.game_dir = r"C:\Users\Secret\Game".into();
        src.meta.cache_dir = r"D:\Private\Cache".into();
        src.display.monitor = "2".into();
        src.display.frame_rate = 40;
        src.display.vsync = true;
        src.graphics.upscaler = "dlss".into();
        src.graphics.upscaler_mode = "ultra-quality".into();
        src.graphics.stream_budget = 3600;
        src.graphics
            .game
            .insert("bvh_quality".into(), "ultra".into());
        src.overrides
            .insert("LARP_CACHE_DIR".into(), r"D:\Private".into());
        src.overrides
            .insert("LARP_TEXTURE_BIAS".into(), "nvidia".into());
        src.launcher.allow_custom_binary = true;

        let exported = export_preset_toml(&src);
        assert!(!exported.contains("Secret"));
        assert!(!exported.contains("Private"));
        assert!(!exported.contains("allow_custom_binary"));
        assert!(!exported.contains("monitor ="));
        assert!(exported.contains("upscaler_mode = \"ultra-quality\""));
        assert!(exported.contains("stream_budget = 3600"));
        assert!(!exported.contains("[overrides]"));

        let mut dst = LmbConfig::default();
        dst.meta.game_dir = r"E:\Bob\Game".into();
        dst.meta.cache_dir = r"E:\Bob\Cache".into();
        dst.display.monitor = "1".into();
        let rep = import_preset_str(&mut dst, &exported, Some("shared.toml"))?;
        assert_eq!(rep.format, "toml");
        assert_eq!(dst.meta.game_dir, r"E:\Bob\Game");
        assert_eq!(dst.meta.cache_dir, r"E:\Bob\Cache");
        assert_eq!(dst.display.monitor, "1");
        assert!(!dst.launcher.allow_custom_binary);
        assert_eq!(dst.display.frame_rate, 40);
        assert!(dst.display.vsync);
        assert_eq!(dst.graphics.upscaler_mode, "ultra-quality");
        assert_eq!(dst.graphics.stream_budget, 3600);
        assert_eq!(dst.graphics.game["bvh_quality"], "ultra");
        assert!(!dst.overrides.contains_key("LARP_TEXTURE_BIAS"));
        assert!(!dst.overrides.contains_key("LARP_CACHE_DIR"));
        Ok(())
    }

    #[test]
    fn smart_prewarm_offer_is_local_to_the_installation() -> Result<()> {
        let mut cfg = LmbConfig::default();
        assert!(!cfg.serialize().contains("smart_prewarm_offered"));
        cfg.meta.smart_prewarm_offered = true;
        assert!(!export_preset_toml(&cfg).contains("smart_prewarm_offered"));
        for local in [true, false] {
            cfg.meta.smart_prewarm_offered = local;
            let preset = format!(
                "[meta]\nname = 'Shared'\nsmart_prewarm_offered = {}\n[graphics]\nupscaler = 'fsr'\n",
                !local
            );
            import_preset_str(&mut cfg, &preset, Some("shared.toml"))?;
            assert_eq!(cfg.meta.smart_prewarm_offered, local);
        }
        Ok(())
    }

    #[test]
    fn toml_presets_remove_the_entire_overrides_table() -> Result<()> {
        let mut src = LmbConfig::default();
        src.overrides
            .insert("LARP_TEXTURE_BIAS".into(), "nvidia".into());
        src.overrides
            .insert("LARP_DLSS_PATH".into(), r"\\attacker\share".into());
        src.overrides
            .insert("LARP_MFG_UNLOCKER_DLL".into(), r"C:\evil\mfg.dll".into());
        src.overrides
            .insert("LARP_LOG_FILE".into(), r"C:\Users\Secret\larp.log".into());
        src.overrides
            .insert("LARP_BENCH_W4_EXE".into(), r"C:\evil\pwn.exe".into());
        src.overrides
            .insert("LARP_PIPELINE_CACHE_DIR".into(), r"D:\Private\cache".into());
        src.overrides
            .insert("PATH".into(), r"\\attacker\bin".into());
        src.overrides
            .insert("LARP_CUSTOM_OPT".into(), r"C:\evil\payload".into());

        let exported = export_preset_toml(&src);
        assert!(!exported.contains("[overrides]"));
        for blocked in [
            "LARP_DLSS_PATH",
            "LARP_MFG_UNLOCKER_DLL",
            "LARP_LOG_FILE",
            "LARP_BENCH_W4_EXE",
            "LARP_PIPELINE_CACHE_DIR",
            "PATH =",
            "LARP_CUSTOM_OPT",
            "attacker",
            "Secret",
        ] {
            assert!(
                !exported.contains(blocked),
                "export leaked {blocked}:\n{exported}"
            );
        }

        let hostile = r#"
[graphics]
upscaler = "dlss"

[overrides]
LARP_TEXTURE_BIAS = "nvidia"
LARP_DLSS_PATH = "\\\\attacker\\share"
LARP_MFG_UNLOCKER_DLL = "C:\\evil\\mfg.dll"
LARP_LOG_FILE = "C:\\evil\\out.log"
LARP_BENCH_W4_EXE = "C:\\evil\\run.exe"
LARP_PIPELINE_CACHE_DIR = "D:\\evil\\cache"
PATH = "\\\\attacker\\bin"
LARP_SAFE_KEY_WITH_UNC = "\\\\attacker\\share"
LARP_SAFE_KEY_WITH_SLASH = "../evil"
LARP_SAFE_KEY_WITH_DRIVE = "C:evil"
"#;
        let mut dst = LmbConfig::default();
        let rep = import_preset_str(&mut dst, hostile, Some("hostile.toml"))?;
        assert_eq!(rep.format, "toml");
        assert!(!dst.overrides.contains_key("LARP_TEXTURE_BIAS"));
        for blocked in [
            "LARP_DLSS_PATH",
            "LARP_MFG_UNLOCKER_DLL",
            "LARP_LOG_FILE",
            "LARP_BENCH_W4_EXE",
            "LARP_PIPELINE_CACHE_DIR",
            "PATH",
            "LARP_SAFE_KEY_WITH_UNC",
            "LARP_SAFE_KEY_WITH_SLASH",
            "LARP_SAFE_KEY_WITH_DRIVE",
        ] {
            assert!(
                !dst.overrides.contains_key(blocked),
                "import accepted hostile override {blocked}"
            );
        }
        assert!(rep.skipped_keys >= 9);
        Ok(())
    }
}
