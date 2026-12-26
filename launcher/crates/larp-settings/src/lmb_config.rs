//! Zero-dependency `lmb.toml` (`schema_version = 1`) parser, serializer, and typed schema.
//!
//! Matches `LMB-TOML-CONTRACT.md`:
//! - Strict valid TOML v1.0 output with deterministic section order and literal `'...'`
//!   strings for Windows paths containing backslashes.
//! - Tolerant Notepad-friendly reader: strips UTF-8 BOM, supports `#` and `;` comments,
//!   tolerates unescaped Windows drive/path backslashes inside double quotes, accepts
//!   `true`/`false`/`on`/`off`/`1`/`0` booleans, and preserves unknown keys and sections
//!   losslessly.

use crate::Map;
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

mod document;

pub const SCHEMA_VERSION: u32 = 1;

/// Canonical keys owned by `[display]` or `[graphics]` that must not be duplicated in
/// `[graphics.game]`.
pub const CANONICAL_GAME_KEYS: &[&str] = &[
    "resolution",
    "upscaler",
    "upscaler_mode",
    "rr_mode",
    "frame_generator",
    "frame_generation",
    "reflex",
    "frame_rate",
    "vram_limit",
    "depth_of_field",
    "tree_tessellation_enabled",
    "hdr_peak_nits",
    "borderless",
    "first_person",
    "first_person_fov",
    "sync_interval",
];

const LEGACY_PAD_CHORD_KEY: &str = "overlay_pad_chord";

pub const SUPPORTED_RESOLUTIONS: &[&str] = &[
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

pub fn normalize_upscaler_mode(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ultra-quality" | "ultra_quality" | "ultra quality" => "ultra-quality".into(),
        "ultra-perf" | "ultra_perf" | "ultra performance" | "ultra-performance" => {
            "ultra-perf".into()
        }
        "perf" | "performance" => "perf".into(),
        "balanced" => "balanced".into(),
        "quality" => "quality".into(),
        "native" | "dlaa" => "native".into(),
        other => other.into(),
    }
}

pub const RR_RT_BLEND_RETIRED: &str = "off";

pub fn normalize_ui_half(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "half" | "on" | "1" => "default".into(),
        "0" => "off".into(),
        other => other.into(),
    }
}


#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TomlValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<String>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetaConfig {
    pub schema_version: u32,
    pub profile: String,
    pub console: String,
    pub game_dir: String,
    pub setup_done: bool,
    #[serde(default)]
    pub smart_prewarm_offered: bool,
    pub cache_dir: String,
    pub shader_replace_version: String,
    pub cache_epoch: String,
    pub shader_hash: String,
    pub last_version: String,
    pub cache_slot: String,
    pub old_cache_dir: String,
}

impl Default for MetaConfig {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            profile: "auto".into(),
            console: "series-x".into(),
            game_dir: String::new(),
            setup_done: false,
            smart_prewarm_offered: false,
            cache_dir: String::new(),
            shader_replace_version: String::new(),
            cache_epoch: String::new(),
            shader_hash: String::new(),
            last_version: String::new(),
            cache_slot: String::new(),
            old_cache_dir: String::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisplayConfig {
    pub monitor: String,
    pub resolution: String,
    pub window_mode: String,
    pub frame_pacing: String,
    pub vsync_before_auto: bool,
    pub frame_rate: u32,
    pub vsync: bool,
    pub no_tearing: bool,
    #[serde(default)]
    pub sync_interval: u32,
    pub hdr: bool,
    pub hdr_auto: bool,
    pub hdr_tonemap: String,
    pub hdr_peak_nits: u32,
    pub hdr_paper_white: u32,
    #[serde(default = "default_hdr_brightness")]
    pub hdr_brightness: f32,
    /// Distinguishes an explicit 1.0 from the inherited runtime default.
    #[serde(default)]
    hdr_brightness_default_explicit: bool,
    pub background_fps: u32,
    pub stretch: bool,
}

impl Default for DisplayConfig {
    fn default() -> Self {
        Self {
            monitor: "primary".into(),
            resolution: "match_monitor".into(),
            window_mode: "borderless".into(),
            frame_pacing: "manual".into(),
            vsync_before_auto: false,
            frame_rate: 0,
            vsync: false,
            no_tearing: false,
            sync_interval: 0,
            hdr: false,
            hdr_auto: true,
            hdr_tonemap: "vanilla".into(),
            hdr_peak_nits: 0,
            hdr_paper_white: 203,
            hdr_brightness: default_hdr_brightness(),
            hdr_brightness_default_explicit: false,
            background_fps: 30,
            stretch: false,
        }
    }
}

fn default_hdr_brightness() -> f32 {
    1.0
}

impl DisplayConfig {
    pub fn set_hdr_brightness(&mut self, value: f32) {
        if !value.is_nan() {
            self.hdr_brightness = value.clamp(0.25, 4.0);
            self.hdr_brightness_default_explicit = self.hdr_brightness == default_hdr_brightness();
        }
    }

    pub fn hdr_brightness_override(&self) -> Option<f32> {
        let value = self.hdr_brightness.clamp(0.25, 4.0);
        (value.is_finite()
            && (value != default_hdr_brightness() || self.hdr_brightness_default_explicit))
            .then_some(value)
    }
}

fn default_compile_speed() -> String {
    "auto".into()
}

fn default_sharpen_mode() -> String {
    "cas".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphicsConfig {
    pub upscaler: String,
    pub upscaler_mode: String,
    pub rr_mode: String,
    pub dlss_preset: String,
    #[serde(default = "default_sharpen_mode")]
    pub sharpen_mode: String,
    pub frame_generator: String,
    pub frame_generation: String,
    pub streamline: String,
    pub mfg_unlocker: String,
    pub xess_fg: String,
    pub reflex: String,
    pub frame_warp: String,
    pub frame_warp_with_fg: bool,
    pub dlss_nr: bool,
    pub dlss_nr_build: String,
    pub dlss_nr_intensity: u32,
    pub dlss_nr_structure: u32,
    pub dlss_nr_tone: u32,
    pub dlss_nr_skin: u32,
    pub rt_ultra: String,
    pub rt_gi_ultra: bool,
    pub depth_of_field: bool,
    pub vignette: bool,
    pub heatwave: bool,
    pub view_distance: String,
    pub movies: String,
    pub tree_tessellation_enabled: bool,
    pub hair_tile_shadows: bool,
    pub rr_rt_blend: String,
    pub aniso_16: bool,
    pub weather_fix: bool,
    #[serde(default = "default_true")]
    pub rain_fix: bool,
    #[serde(default = "default_true")]
    pub water_disturber_order: bool,
    pub ui_half: String,
    pub low_memory: String,
    pub prewarm_tier: String,
    #[serde(default = "default_compile_speed")]
    pub compile_speed: String,
    pub vram_limit: String,
    pub shader_replace: String,
    pub stream_budget: u32,
    pub card_budget: u32,
    pub game: Map<String>,
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        Self {
            upscaler: "dlss".into(),
            upscaler_mode: "quality".into(),
            rr_mode: "default".into(),
            dlss_preset: "default".into(),
            sharpen_mode: default_sharpen_mode(),
            frame_generator: "dlss".into(),
            frame_generation: "off".into(),
            streamline: "auto".into(),
            mfg_unlocker: "auto".into(),
            xess_fg: "auto".into(),
            reflex: "on".into(),
            frame_warp: "off".into(),
            frame_warp_with_fg: false,
            dlss_nr: false,
            dlss_nr_build: "auto".into(),
            dlss_nr_intensity: 100,
            dlss_nr_structure: 50,
            dlss_nr_tone: 50,
            dlss_nr_skin: 50,
            rt_ultra: "off".into(),
            rt_gi_ultra: false,
            depth_of_field: true,
            vignette: true,
            heatwave: true,
            view_distance: "1.00".into(),
            movies: "intro".into(),
            tree_tessellation_enabled: false,
            hair_tile_shadows: true,
            rr_rt_blend: RR_RT_BLEND_RETIRED.into(),
            aniso_16: true,
            weather_fix: true,
            rain_fix: true,
            water_disturber_order: true,
            ui_half: "default".into(),
            low_memory: "auto".into(),
            prewarm_tier: "smart".into(),
            compile_speed: default_compile_speed(),
            vram_limit: "off".into(),
            shader_replace: "auto".into(),
            stream_budget: 0,
            card_budget: 0,
            game: Map::new(),
        }
    }
}

/// Format revision written under `[controls] bindings_rev` matching engine `mouse.rs`
/// (`LMB_CONTROLS_BINDINGS_REV = 2`) so launcher-saved `lmb.toml` files preserve explicit
/// `[controls.bindings]` overrides out-of-the-box without requiring an F10 save first.
pub const CONTROLS_BINDINGS_REV: u32 = 2;

/// Horizontal first-person FOV degrees at 16:9 that `[controls] first_person_fov` accepts.
pub const FIRST_PERSON_FOV_DEGREES: std::ops::RangeInclusive<u32> = 60..=120;

/// Keeps `degrees` when it is in [`FIRST_PERSON_FOV_DEGREES`], otherwise `0` (the game's own FOV).
pub fn first_person_fov_or_default(degrees: u32) -> u32 {
    if FIRST_PERSON_FOV_DEGREES.contains(&degrees) {
        degrees
    } else {
        0
    }
}

fn default_bindings_rev() -> u32 {
    CONTROLS_BINDINGS_REV
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlsConfig {
    pub kbm_enabled: bool,
    pub keyboard_driving: bool,
    pub mixed_input: bool,
    pub prompts: String,
    pub preset: String,
    #[serde(default = "default_bindings_rev")]
    pub bindings_rev: u32,
    pub sensitivity: f32,
    pub invert_y: bool,
    pub native_aim: bool,
    pub menu_mouse: bool,
    pub first_person: bool,
    #[serde(default)]
    pub first_person_fov: u32,
    pub pad_first_person: String,
    pub ds_haptics: bool,
    pub ds_haptics_gain: i32,
    pub ds_triggers: bool,
    pub ds_trigger_strength: u32,
    pub ds_trigger_rumble: bool,
    pub ds_speaker: bool,
    pub ds_speaker_gain: i32,
    pub ds_police_radio: bool,
    pub ds_lightbar: bool,
    pub ds_touchpad_map: bool,
    pub bindings: Map<String>,
}

impl Default for ControlsConfig {
    fn default() -> Self {
        Self {
            kbm_enabled: true,
            keyboard_driving: false,
            mixed_input: true,
            prompts: "auto".into(),
            preset: "default".into(),
            bindings_rev: CONTROLS_BINDINGS_REV,
            sensitivity: 1.0,
            invert_y: false,
            native_aim: true,
            menu_mouse: true,
            first_person: false,
            first_person_fov: 0,
            pad_first_person: "off".into(),
            ds_haptics: true,
            ds_haptics_gain: 0,
            ds_triggers: true,
            ds_trigger_strength: 100,
            ds_trigger_rumble: true,
            ds_speaker: true,
            ds_speaker_gain: 0,
            ds_police_radio: true,
            ds_lightbar: true,
            ds_touchpad_map: true,
            bindings: Map::new(),
        }
    }
}

impl ControlsConfig {
    pub fn set_pad_first_person(&mut self, raw: &str) -> bool {
        let choice = raw.trim().to_ascii_lowercase();
        match choice.as_str() {
            "default" => {
                self.pad_first_person = "off".into();
                true
            }
            "square_dpad_down" | "off" | "stick_clicks" | "steam_grip" => {
                self.pad_first_person = choice;
                true
            }
            _ => false,
        }
    }
}

fn default_perf_overlay_style() -> String {
    "modern".into()
}

fn default_overlay_style() -> String {
    "modern".into()
}

pub fn normalize_overlay_style(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "classic" | "legacy" | "og" | "v0.6.3" | "v063" | "full" | "1" => "classic".into(),
        _ => "modern".into(),
    }
}

pub fn normalize_perf_overlay_style(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "classic" | "legacy" | "v0.6.3" | "0.6.3" => "classic".into(),
        _ => "modern".into(),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiConfig {
    #[serde(default = "default_overlay_style")]
    pub overlay_style: String,
    pub perf_overlay: String,
    #[serde(default = "default_perf_overlay_style")]
    pub perf_overlay_style: String,
    pub hud_specs: bool,
    #[serde(default = "default_true")]
    pub shader_toast: bool,
    pub pad_chord: bool,
    pub panel_corner: String,
    pub panel_opacity: u32,
    pub panel_scale: u32,
    pub panel_color: String,
    pub advisor: bool,
    pub reduce_motion: bool,
    pub check_updates: bool,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            overlay_style: default_overlay_style(),
            perf_overlay: "mini".into(),
            perf_overlay_style: default_perf_overlay_style(),
            hud_specs: false,
            shader_toast: true,
            pad_chord: true,
            panel_corner: "top-right".into(),
            panel_opacity: 75,
            panel_scale: 100,
            panel_color: "graphite".into(),
            advisor: true,
            reduce_motion: false,
            check_updates: true,
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModsSection {
    #[serde(default)]
    pub clean_launch: bool,
    #[serde(default = "default_true")]
    pub vise_auto_disable_mnk: bool,
    #[serde(default = "default_true")]
    pub auto_backup_saves: bool,
    #[serde(default)]
    pub vise_release_url: String,
    #[serde(default)]
    pub last_vise_check_epoch: u64,
}

impl Default for ModsSection {
    fn default() -> Self {
        Self {
            clean_launch: false,
            vise_auto_disable_mnk: true,
            auto_backup_saves: true,
            vise_release_url: String::new(),
            last_vise_check_epoch: 0,
        }
    }
}

fn default_ach_toasts() -> String {
    "auto".into()
}

fn default_ach_volume() -> u8 {
    50
}

fn default_ach_position() -> String {
    "top_center".into()
}

pub fn normalize_achievements_toasts(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" | "always" | "yes" | "force" | "true" | "1" => "on".into(),
        "off" | "never" | "no" | "false" | "0" => "off".into(),
        _ => "auto".into(),
    }
}

pub fn normalize_achievements_position(raw: &str) -> String {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    match norm.as_str() {
        "top_center" | "bottom_center" | "top_right" | "bottom_right" => norm,
        _ => "top_center".into(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AchievementsSection {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_ach_toasts")]
    pub toasts: String,
    #[serde(default = "default_true")]
    pub sound: bool,
    #[serde(default = "default_ach_volume")]
    pub volume: u8,
    #[serde(default = "default_ach_position")]
    pub position: String,
    #[serde(default = "default_true")]
    pub hide_secrets: bool,
    #[serde(default)]
    pub progress_toasts: bool,
}

impl Default for AchievementsSection {
    fn default() -> Self {
        Self {
            enabled: true,
            toasts: "auto".into(),
            sound: true,
            volume: 50,
            position: "top_center".into(),
            hide_secrets: true,
            progress_toasts: false,
        }
    }
}

fn default_update_channel() -> String {
    "auto".into()
}

pub fn normalize_update_channel(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "stable" => "stable".into(),
        "experimental" | "preview" | "beta" | "prerelease" | "pre" => "experimental".into(),
        _ => "auto".into(),
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LauncherConfig {
    /// Opt-in developer/tester bypass for strict binary SHA-256 verification
    /// when dropping a custom-built `bin/larp.exe` (default `false` for security).
    #[serde(default)]
    pub allow_custom_binary: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdatesSection {
    #[serde(default = "default_true")]
    pub check_on_startup: bool,
    #[serde(default = "default_update_channel")]
    pub channel: String,
    #[serde(default)]
    pub skipped_version: String,
}

impl Default for UpdatesSection {
    fn default() -> Self {
        Self {
            check_on_startup: true,
            channel: "auto".into(),
            skipped_version: String::new(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LmbConfig {
    pub meta: MetaConfig,
    pub display: DisplayConfig,
    pub graphics: GraphicsConfig,
    pub controls: ControlsConfig,
    pub ui: UiConfig,
    #[serde(default)]
    pub launcher: LauncherConfig,
    #[serde(default)]
    pub updates: UpdatesSection,
    #[serde(default)]
    pub mods: ModsSection,
    #[serde(default)]
    pub achievements: AchievementsSection,
    pub overrides: Map<String>,
    /// Unknown keys inside known sections, preserved losslessly across round-trips.
    pub extra_keys: Map<Map<TomlValue>>,
    /// Unknown sections, preserved losslessly across round-trips.
    pub extra_sections: Map<Map<TomlValue>>,
    #[serde(skip)]
    document: Option<larp_settings_core::toml::LmbDoc>,
}

impl LmbConfig {
    pub fn parse(input: &str) -> Result<Self> {
        let mut cfg = Self::default();
        // Start at 0 so pre-v0.7.1 files without `[controls] bindings_rev` are detected and
        // scrubbed before rev=2 is stamped on save (matching engine mouse.rs:1972-1989).
        cfg.controls.bindings_rev = 0;
        let text = input.strip_prefix('\u{feff}').unwrap_or(input);
        let mut section = String::new();
        let mut pad_chord_written = false;
        let mut ui_check_updates_written = false;
        let mut updates_check_written = false;
        let mut display_sync_interval_written = false;
        let mut legacy_game_sync_interval: Option<u32> = None;

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let stripped = strip_comment(raw_line).trim();
            if stripped.is_empty() {
                continue;
            }
            if stripped.starts_with('[') {
                ensure!(
                    stripped.ends_with(']') && stripped.len() >= 3,
                    "lmb.toml:{line_no}: malformed section header"
                );
                let name = stripped[1..stripped.len() - 1].trim();
                ensure!(
                    !name.is_empty() && !name.contains(['[', ']']),
                    "lmb.toml:{line_no}: invalid section header"
                );
                section = name.to_ascii_lowercase();
                continue;
            }
            let Some((raw_key, raw_val)) = split_key_value(stripped) else {
                bail!("lmb.toml:{line_no}: expected key = value");
            };
            let key = unquote_key(raw_key.trim());
            ensure!(!key.is_empty(), "lmb.toml:{line_no}: empty key");
            let val = parse_value(raw_val.trim(), line_no)?;
            pad_chord_written |= section == "ui" && key.eq_ignore_ascii_case("pad_chord");
            ui_check_updates_written |=
                section == "ui" && key.eq_ignore_ascii_case("check_updates");
            updates_check_written |= section == "updates"
                && (key.eq_ignore_ascii_case("check_on_startup")
                    || key.eq_ignore_ascii_case("check_updates"));
            if section == "display" && key.eq_ignore_ascii_case("sync_interval") {
                display_sync_interval_written = true;
            } else if section == "graphics.game" && key.eq_ignore_ascii_case("sync_interval") {
                if let Some(n) = as_u32(&val) {
                    legacy_game_sync_interval = Some(n.min(4));
                }
            }
            cfg.apply_parsed_entry(&section, &key, val);
        }

        if ui_check_updates_written && !updates_check_written {
            cfg.updates.check_on_startup = cfg.ui.check_updates;
        } else if updates_check_written && !ui_check_updates_written {
            cfg.ui.check_updates = cfg.updates.check_on_startup;
        }
        if !display_sync_interval_written {
            if let Some(n) = legacy_game_sync_interval {
                cfg.display.sync_interval = n;
            }
        }
        cfg.adopt_legacy_pad_chord(pad_chord_written);
        cfg.dedup_canonical_game_keys();
        cfg.migrate_legacy_controls_bindings();
        Ok(cfg)
    }

    pub fn serialize(&self) -> String {
        let mut out = ConfigOutput::Legacy(String::with_capacity(4096));
        self.write_fields(&mut out);
        let ConfigOutput::Legacy(text) = out else {
            unreachable!()
        };
        text
    }

    fn write_fields(&self, out: &mut ConfigOutput) {
        let mut copy = self.clone();
        copy.dedup_canonical_game_keys();

        // [meta]
        out.section("meta");
        write_u32(out, "schema_version", copy.meta.schema_version);
        write_str(out, "profile", &copy.meta.profile);
        write_str(out, "console", &copy.meta.console);
        write_str(out, "game_dir", &copy.meta.game_dir);
        write_bool(out, "setup_done", copy.meta.setup_done);
        if copy.meta.smart_prewarm_offered {
            write_bool(out, "smart_prewarm_offered", true);
        }
        write_str(out, "cache_dir", &copy.meta.cache_dir);
        write_str(
            out,
            "shader_replace_version",
            &copy.meta.shader_replace_version,
        );
        for (key, value) in [
            ("cache_epoch", &copy.meta.cache_epoch),
            ("shader_hash", &copy.meta.shader_hash),
            ("last_version", &copy.meta.last_version),
            ("cache_slot", &copy.meta.cache_slot),
            ("old_cache_dir", &copy.meta.old_cache_dir),
        ] {
            if !value.is_empty() {
                write_str(out, key, value);
            }
        }
        write_extras(out, copy.extra_keys.get("meta"));

        // [display]
        out.section("display");
        write_str(out, "monitor", &copy.display.monitor);
        write_str(out, "resolution", &copy.display.resolution);
        write_str(out, "window_mode", &copy.display.window_mode);
        write_str(out, "frame_pacing", &copy.display.frame_pacing);
        write_bool(out, "vsync_before_auto", copy.display.vsync_before_auto);
        write_u32(out, "frame_rate", copy.display.frame_rate);
        write_bool(out, "vsync", copy.display.vsync);
        write_bool(out, "no_tearing", copy.display.no_tearing);
        if copy.display.sync_interval > 0 {
            write_u32(out, "sync_interval", copy.display.sync_interval.min(4));
        }
        write_bool(out, "hdr", copy.display.hdr);
        write_bool(out, "hdr_auto", copy.display.hdr_auto);
        write_str(out, "hdr_tonemap", &copy.display.hdr_tonemap);
        write_u32(out, "hdr_peak_nits", copy.display.hdr_peak_nits);
        write_u32(out, "hdr_paper_white", copy.display.hdr_paper_white);
        if let Some(value) = copy.display.hdr_brightness_override() {
            out.value("hdr_brightness", TomlValue::Float(f64::from(value)), false);
        }
        write_u32(out, "background_fps", copy.display.background_fps);
        write_bool(out, "stretch", copy.display.stretch);
        write_extras(out, copy.extra_keys.get("display"));

        // [graphics]
        out.section("graphics");
        write_str(out, "upscaler", &copy.graphics.upscaler);
        write_str(out, "upscaler_mode", &copy.graphics.upscaler_mode);
        write_str(out, "rr_mode", &copy.graphics.rr_mode);
        write_str(out, "dlss_preset", &copy.graphics.dlss_preset);
        write_str(out, "sharpen_mode", &copy.graphics.sharpen_mode);
        write_str(out, "frame_generator", &copy.graphics.frame_generator);
        write_str(out, "frame_generation", &copy.graphics.frame_generation);
        write_str(out, "streamline", &copy.graphics.streamline);
        write_str(out, "mfg_unlocker", &copy.graphics.mfg_unlocker);
        write_str(out, "xess_fg", &copy.graphics.xess_fg);
        write_str(out, "reflex", &copy.graphics.reflex);
        write_str(out, "frame_warp", &copy.graphics.frame_warp);
        write_bool(out, "frame_warp_with_fg", copy.graphics.frame_warp_with_fg);
        write_bool(out, "dlss_nr", copy.graphics.dlss_nr);
        write_str(out, "dlss_nr_build", &copy.graphics.dlss_nr_build);
        write_u32(out, "dlss_nr_intensity", copy.graphics.dlss_nr_intensity);
        write_u32(out, "dlss_nr_structure", copy.graphics.dlss_nr_structure);
        write_u32(out, "dlss_nr_tone", copy.graphics.dlss_nr_tone);
        write_u32(out, "dlss_nr_skin", copy.graphics.dlss_nr_skin);
        write_str(out, "rt_ultra", &copy.graphics.rt_ultra);
        write_bool(out, "rt_gi_ultra", copy.graphics.rt_gi_ultra);
        write_bool(out, "depth_of_field", copy.graphics.depth_of_field);
        write_bool(out, "vignette", copy.graphics.vignette);
        write_bool(out, "heatwave", copy.graphics.heatwave);
        write_str(out, "view_distance", &copy.graphics.view_distance);
        write_str(out, "movies", &copy.graphics.movies);
        write_bool(
            out,
            "tree_tessellation_enabled",
            copy.graphics.tree_tessellation_enabled,
        );
        write_bool(out, "hair_tile_shadows", copy.graphics.hair_tile_shadows);
        write_str(out, "rr_rt_blend", &copy.graphics.rr_rt_blend);
        write_bool(out, "aniso_16", copy.graphics.aniso_16);
        write_bool(out, "weather_fix", copy.graphics.weather_fix);
        write_bool(out, "rain_fix", copy.graphics.rain_fix);
        if !copy.graphics.water_disturber_order {
            write_bool(
                out,
                "water_disturber_order",
                copy.graphics.water_disturber_order,
            );
        }
        write_str(out, "ui_half", &copy.graphics.ui_half);
        write_str(out, "low_memory", &copy.graphics.low_memory);
        write_str(out, "prewarm_tier", &copy.graphics.prewarm_tier);
        write_str(out, "compile_speed", &copy.graphics.compile_speed);
        write_str(out, "vram_limit", &copy.graphics.vram_limit);
        write_str(out, "shader_replace", &copy.graphics.shader_replace);
        write_u32(out, "stream_budget", copy.graphics.stream_budget);
        write_u32(out, "card_budget", copy.graphics.card_budget);
        write_extras(out, copy.extra_keys.get("graphics"));

        // [graphics.game]
        out.section("graphics.game");
        for (k, v) in &copy.graphics.game {
            write_str(out, k, v);
        }

        // [controls]
        out.section("controls");
        write_bool(out, "kbm_enabled", copy.controls.kbm_enabled);
        write_bool(out, "keyboard_driving", copy.controls.keyboard_driving);
        write_bool(out, "mixed_input", copy.controls.mixed_input);
        write_str(out, "prompts", &copy.controls.prompts);
        write_str(out, "preset", &copy.controls.preset);
        write_u32(
            out,
            "bindings_rev",
            copy.controls.bindings_rev.max(CONTROLS_BINDINGS_REV),
        );
        write_f32(out, "sensitivity", copy.controls.sensitivity);
        write_bool(out, "invert_y", copy.controls.invert_y);
        write_bool(out, "native_aim", copy.controls.native_aim);
        write_bool(out, "menu_mouse", copy.controls.menu_mouse);
        write_bool(out, "first_person", copy.controls.first_person);
        write_u32(out, "first_person_fov", copy.controls.first_person_fov);
        write_str(out, "pad_first_person", &copy.controls.pad_first_person);
        write_bool(out, "ds_haptics", copy.controls.ds_haptics);
        write_i32(out, "ds_haptics_gain", copy.controls.ds_haptics_gain);
        write_bool(out, "ds_triggers", copy.controls.ds_triggers);
        write_u32(
            out,
            "ds_trigger_strength",
            copy.controls.ds_trigger_strength,
        );
        write_bool(out, "ds_trigger_rumble", copy.controls.ds_trigger_rumble);
        write_bool(out, "ds_speaker", copy.controls.ds_speaker);
        write_i32(out, "ds_speaker_gain", copy.controls.ds_speaker_gain);
        write_bool(out, "ds_police_radio", copy.controls.ds_police_radio);
        write_bool(out, "ds_lightbar", copy.controls.ds_lightbar);
        write_bool(out, "ds_touchpad_map", copy.controls.ds_touchpad_map);
        write_extras(out, copy.extra_keys.get("controls"));

        // [controls.bindings]
        out.section("controls.bindings");
        for (k, v) in &copy.controls.bindings {
            write_str(out, k, v);
        }

        // [ui]
        out.section("ui");
        write_str(out, "overlay_style", &normalize_overlay_style(&copy.ui.overlay_style));
        write_str(out, "perf_overlay", &copy.ui.perf_overlay);
        write_str(
            out,
            "perf_overlay_style",
            &normalize_perf_overlay_style(&copy.ui.perf_overlay_style),
        );
        write_bool(out, "hud_specs", copy.ui.hud_specs);
        write_bool(out, "shader_toast", copy.ui.shader_toast);
        write_bool(out, "pad_chord", copy.ui.pad_chord);
        write_str(out, "panel_corner", &copy.ui.panel_corner);
        write_u32(out, "panel_opacity", copy.ui.panel_opacity);
        write_u32(out, "panel_scale", copy.ui.panel_scale);
        write_str(out, "panel_color", &copy.ui.panel_color);
        write_bool(out, "advisor", copy.ui.advisor);
        write_bool(out, "reduce_motion", copy.ui.reduce_motion);
        write_bool(out, "check_updates", copy.ui.check_updates);
        write_extras(out, copy.extra_keys.get("ui"));

        // [launcher] (omitted when all defaults and no unknown keys)
        if copy.launcher != LauncherConfig::default() || copy.extra_keys.contains_key("launcher") {
            out.section("launcher");
            write_bool(
                out,
                "allow_custom_binary",
                copy.launcher.allow_custom_binary,
            );
            write_extras(out, copy.extra_keys.get("launcher"));
        }

        // [updates] (omitted when all defaults and no unknown keys)
        copy.updates.channel = normalize_update_channel(&copy.updates.channel);
        copy.updates.skipped_version = copy.updates.skipped_version.trim().to_string();
        if copy.updates != UpdatesSection::default() || copy.extra_keys.contains_key("updates") {
            out.section("updates");
            write_bool(out, "check_on_startup", copy.updates.check_on_startup);
            write_str(out, "channel", &copy.updates.channel);
            if !copy.updates.skipped_version.is_empty() {
                write_str(out, "skipped_version", &copy.updates.skipped_version);
            }
            write_extras(out, copy.extra_keys.get("updates"));
        }

        // [mods] (omitted when all defaults and no unknown keys)
        if copy.mods != ModsSection::default() || copy.extra_keys.contains_key("mods") {
            out.section("mods");
            write_bool(out, "clean_launch", copy.mods.clean_launch);
            write_bool(
                out,
                "vise_auto_disable_mnk",
                copy.mods.vise_auto_disable_mnk,
            );
            write_bool(out, "auto_backup_saves", copy.mods.auto_backup_saves);
            if !copy.mods.vise_release_url.is_empty() {
                write_str(out, "vise_release_url", &copy.mods.vise_release_url);
            }
            if copy.mods.last_vise_check_epoch != 0 {
                write_u64(
                    out,
                    "last_vise_check_epoch",
                    copy.mods.last_vise_check_epoch,
                );
            }
            write_extras(out, copy.extra_keys.get("mods"));
        }

        // [achievements] (omitted when all defaults and no unknown keys)
        copy.achievements.toasts = normalize_achievements_toasts(&copy.achievements.toasts);
        copy.achievements.position = normalize_achievements_position(&copy.achievements.position);
        copy.achievements.volume = copy.achievements.volume.min(100);
        if copy.achievements != AchievementsSection::default()
            || copy.extra_keys.contains_key("achievements")
        {
            out.section("achievements");
            write_bool(out, "enabled", copy.achievements.enabled);
            write_str(out, "toasts", &copy.achievements.toasts);
            write_bool(out, "sound", copy.achievements.sound);
            write_u32(out, "volume", u32::from(copy.achievements.volume));
            write_str(out, "position", &copy.achievements.position);
            write_bool(out, "hide_secrets", copy.achievements.hide_secrets);
            write_bool(out, "progress_toasts", copy.achievements.progress_toasts);
            write_extras(out, copy.extra_keys.get("achievements"));
        }

        // [overrides]
        out.section("overrides");
        for (k, v) in &copy.overrides {
            if !is_retired_ownership_override(k) {
                write_str(out, k, v);
            }
        }
        const HELPFUL_OVERRIDES: &[(&str, &str)] = &[
            (
                "LARP_TEXTURE_BIAS",
                "# RR FLICKER: texture bias defaults to the NVIDIA DLSS curve (auto). Uncomment for the softer Nyquist curve:\n# LARP_TEXTURE_BIAS = \"nyquist\"\n",
            ),
            (
                "LARP_DLSS_RR_PRESET",
                "# LARP_DLSS_RR_PRESET = \"d\"       # try \"d\" or \"e\" if default RR model shimmers\n",
            ),
            (
                "LARP_RR_HIT_DISTANCE",
                "# LARP_RR_HIT_DISTANCE = \"0\"      # disables reflection hit-distance guide for RR\n",
            ),
            (
                "LARP_DLSS_JITTER_32",
                "# LARP_DLSS_JITTER_32 = \"0\"       # disables 32-phase jitter if distant lights shimmer\n",
            ),
            (
                "LARP_OVERLAY_LEGACY",
                "# LARP_OVERLAY_LEGACY = \"1\"       # classic compact FPS counter (or press Shift+F9 in-game)\n",
            ),
            (
                "LARP_PREWARM_TIER",
                "# LARP_PREWARM_TIER = \"fast\"      # faster boot once cache is warm\n",
            ),
        ];
        if !copy.overrides.contains_key("LARP_TEXTURE_BIAS") {
            out.comment(HELPFUL_OVERRIDES[0].1);
        }
        let missing_helpful: Vec<&str> = HELPFUL_OVERRIDES[1..]
            .iter()
            .filter(|(key, _)| !copy.overrides.contains_key(*key))
            .map(|(_, line)| *line)
            .collect();
        if !missing_helpful.is_empty() {
            out.comment("# Helpful optional overrides (uncomment as needed):\n");
            for line in missing_helpful {
                out.comment(line);
            }
        }

        // Unknown sections preserved losslessly
        for (sec, kvs) in &copy.extra_sections {
            out.section(sec);
            write_extras(out, Some(kvs));
        }
    }

    /// Canonicalize profile name from UI/CLI aliases (`"PS5 Pro"`, `"High End PC"`, `"Cinematic"`, etc.).
    pub fn canonical_profile_name(name: &str) -> Option<&'static str> {
        let norm = name.trim().to_ascii_lowercase().replace('_', "-");
        match norm.as_str() {
            "low-end" | "low end" | "low-end pc" | "low end pc" | "low-end (6 gb)" | "low" => {
                Some("low-end")
            }
            "low-spec"
            | "low spec"
            | "low-spec (8 gb)"
            | "low-spec (8 gb / 16 gb ram)"
            | "low spec (8 gb / 16 gb ram)"
            | "8gb"
            | "8gb-16gb" => Some("low-spec"),
            "series-s" | "series s" | "series s (xss)" | "xss" => Some("series-s"),
            "series-x" | "series x" | "series x (xsx)" | "xsx" => Some("series-x"),
            "ps5-pro" | "ps5 pro" => Some("ps5-pro"),
            "high-end" | "high end" | "high-end pc" | "high end pc" | "cinematic" | "ultra" => {
                Some("high-end")
            }
            "default" | "auto" => Some("ps5-pro"),
            "custom" => Some("custom"),
            _ => None,
        }
    }

    /// Apply a named quality profile while preserving display resolution and visual preferences.
    /// Restore `vsync` if leaving `auto_vrr`
    /// and avoid the old `Cinematic` `sync_interval = 2` + `alpha_transmission = ultra` self-conflict.
    pub fn apply_profile(&mut self, name: &str) -> Result<()> {
        let trimmed = name.trim();
        let builtin_name = if larp_settings_core::presets::BUILTIN_PRESETS
            .iter()
            .any(|preset| preset.name.eq_ignore_ascii_case(trimmed))
        {
            larp_settings_core::presets::BUILTIN_PRESETS
                .iter()
                .find(|preset| preset.name.eq_ignore_ascii_case(trimmed))
                .unwrap()
                .name
                .as_str()
        } else {
            match Self::canonical_profile_name(trimmed)
                .ok_or_else(|| anyhow::anyhow!("Unknown profile: {name}"))?
            {
                "custom" => {
                    if self.display.frame_pacing == "auto_vrr" {
                        self.display.vsync = self.display.vsync_before_auto;
                        self.display.frame_pacing = "manual".into();
                    }
                    self.edit_document(|doc| {
                        doc.set("meta", "profile", "custom");
                    });
                    return Ok(());
                }
                "ps5-pro" => "ps5_pro",
                "series-x" => "series_x",
                "series-s" => "series_s",
                "low-spec" | "low-end" => "low_spec_8gb",
                "high-end" => "high_end_pc",
                _ => unreachable!(),
            }
        };

        // Always restore vsync when leaving auto_vrr via a preset switch!
        if self.display.frame_pacing == "auto_vrr" {
            self.display.vsync = self.display.vsync_before_auto;
            self.display.frame_pacing = "manual".into();
        }
        let preset = larp_settings_core::presets::BUILTIN_PRESETS
            .iter()
            .find(|preset| preset.name == builtin_name)
            .ok_or_else(|| anyhow::anyhow!("Unknown profile: {name}"))?;
        self.edit_document(|doc| {
            larp_settings_core::presets::apply_preset(doc, preset);
            doc.set("meta", "profile", builtin_name);
            for key in ["shadow_quality", "sync_interval", "alpha_transmission"] {
                doc.remove("graphics.game", key);
            }
        });
        Ok(())
    }

    /// Set frame pacing mode (`"manual"` or `"auto_vrr"`), saving and restoring `vsync`.
    pub fn set_frame_pacing(&mut self, mode: &str) {
        let next = if mode.eq_ignore_ascii_case("auto_vrr") || mode.eq_ignore_ascii_case("auto") {
            "auto_vrr"
        } else {
            "manual"
        };
        if next == "auto_vrr" && self.display.frame_pacing != "auto_vrr" {
            self.display.vsync_before_auto = self.display.vsync;
            self.display.vsync = false;
            self.display.frame_rate = 0;
        } else if next != "auto_vrr" && self.display.frame_pacing == "auto_vrr" {
            self.display.vsync = self.display.vsync_before_auto;
        }
        self.display.frame_pacing = next.into();
    }

    /// Set display resolution and clear any conflicting entry in `[graphics.game]`.
    pub fn set_resolution(&mut self, res: &str) {
        let normalized = match res.trim().to_ascii_lowercase().as_str() {
            "" | "default" | "monitor" | "match_monitor" => "match_monitor".to_string(),
            other => other.to_string(),
        };
        self.display.resolution = normalized;
        self.graphics.game.remove("resolution");
    }

    /// Canonical Vodka PC bindings matching `larp-hle` `gameinput/mouse.rs` (`VODKA_PRESET`).
    pub const VODKA_CONTROL_BINDINGS: &'static [(&'static str, &'static str)] = &[
        ("move_up", "W"),
        ("move_down", "S"),
        ("move_left", "A"),
        ("move_right", "D"),
        ("walk", "G"),
        ("sprint", "SPACE"),
        ("jump", "E"),
        ("crouch", "SHIFT"),
        ("reload", "CTRL, BACKSPACE"),
        ("enter_vehicle", "F"),
        ("interact", "none"),
        ("weapon_wheel", "TAB"),
        ("cover", "Q"),
        ("look_behind", "C"),
        ("focus", "CAPSLOCK"),
        ("confirm", "ENTER"),
        ("cancel", "BACKSPACE"),
        ("view", "V, M"),
        ("menu", "ESC"),
        ("pause", "P"),
        ("map", "none"),
        ("dpad_up", "UP, T"),
        ("dpad_down", "DOWN"),
        ("dpad_left", "LEFT"),
        ("dpad_right", "RIGHT"),
        ("aim_key", "Z"),
        ("shoot_key", "X"),
        ("handbrake", "SPACE"),
        ("partial_trigger", "ALT"),
        ("right_stick_mouse", "none"),
        ("horn", "G"),
        ("radio_wheel", "Q"),
        ("headlights", "H"),
        ("left_stick_drag", "MOUSE4"),
        ("right_stick_drag", "MOUSE5"),
        ("flight_throttle_up", "NUMADD"),
        ("flight_throttle_down", "NUMSUBTRACT"),
        ("flight_yaw_left", "Q, NUM7"),
        ("flight_yaw_right", "E, NUM9"),
        ("flight_pitch_down", "W, NUM8"),
        ("flight_pitch_up", "S, NUM5"),
        ("flight_roll_left", "A, NUM4"),
        ("flight_roll_right", "D, NUM6"),
        ("flight_fire", "SPACE, NUM0"),
        ("flight_gear", "G"),
    ];

    /// Canonical Classic PC bindings matching `larp-hle` `gameinput/mouse.rs` (`CLASSIC_PRESET`).
    pub const CLASSIC_CONTROL_BINDINGS: &'static [(&'static str, &'static str)] = &[
        ("move_up", "W"),
        ("move_down", "S"),
        ("move_left", "A"),
        ("move_right", "D"),
        ("walk", "G"),
        ("sprint", "SPACE"),
        ("jump", "MOUSE3, B"),
        ("crouch", "SHIFT"),
        ("reload", "CTRL"),
        ("enter_vehicle", "F, E"),
        ("interact", "none"),
        ("weapon_wheel", "TAB"),
        ("cover", "Q"),
        ("look_behind", "C"),
        ("focus", "CAPSLOCK"),
        ("confirm", "ENTER"),
        ("cancel", "BACKSPACE"),
        ("view", "V, M"),
        ("menu", "ESC"),
        ("pause", "P"),
        ("map", "none"),
        ("dpad_up", "UP, T"),
        ("dpad_down", "DOWN"),
        ("dpad_left", "LEFT"),
        ("dpad_right", "RIGHT"),
        ("aim_key", "Z"),
        ("shoot_key", "X"),
        ("handbrake", "SPACE"),
        ("right_stick_mouse", "ALT"),
        ("horn", "G"),
        ("radio_wheel", "Q"),
        ("headlights", "H"),
        ("left_stick_drag", "MOUSE4"),
        ("right_stick_drag", "MOUSE5"),
        ("flight_throttle_up", "NUMADD"),
        ("flight_throttle_down", "NUMSUBTRACT"),
        ("flight_yaw_left", "Q, NUM7"),
        ("flight_yaw_right", "E, NUM9"),
        ("flight_pitch_down", "W, NUM8"),
        ("flight_pitch_up", "S, NUM5"),
        ("flight_roll_left", "A, NUM4"),
        ("flight_roll_right", "D, NUM6"),
        ("flight_fire", "SPACE, NUM0"),
        ("flight_gear", "G"),
    ];

    /// Apply a controls preset (`"default"`, `"vodka"`, `"classic"`, or `"custom"`).
    /// `"custom"` preserves existing `[controls.bindings]` untouched.
    pub fn apply_controls_preset(&mut self, preset: &str) {
        let p = match preset.trim().to_ascii_lowercase().as_str() {
            "vodka" => "vodka",
            "classic" => "classic",
            "custom" => "custom",
            _ => "default",
        };
        self.controls.preset = p.into();
        self.controls.bindings_rev = self.controls.bindings_rev.max(CONTROLS_BINDINGS_REV);
        if p == "custom" {
            return;
        }
        self.controls.bindings.clear();
        let table: &[(&str, &str)] = match p {
            "vodka" => Self::VODKA_CONTROL_BINDINGS,
            "classic" => Self::CLASSIC_CONTROL_BINDINGS,
            _ => &[],
        };
        for &(k, v) in table {
            self.controls.bindings.insert(k.into(), v.into());
        }
    }

    /// Override a single KBM binding in `[controls.bindings]` using canonical `mouse.rs`
    /// key names, stripping any shadowing legacy alias (`X`/`Y`/`B`/`A`/`LS`/`HalfTrigger`)
    /// so single-key rebinds always take effect and persist cleanly across launches.
    pub fn set_control_binding(&mut self, action: &str, keys: &str) {
        let canonical = action.trim().to_ascii_lowercase();
        if canonical.is_empty() {
            return;
        }
        let shadowing: &[&str] = match canonical.as_str() {
            "sprint" => &["a"],
            "jump" => &["x"],
            "reload" => &["b"],
            "enter_vehicle" => &["y"],
            "weapon_wheel" => &["lb"],
            "cover" => &["rb"],
            "crouch" => &["ls", "walkrunsprint"],
            "look_behind" => &["rs"],
            "partial_trigger" => &["halftrigger"],
            _ => &[],
        };
        if !shadowing.is_empty() {
            self.controls
                .bindings
                .retain(|k, _| !shadowing.iter().any(|alias| k.eq_ignore_ascii_case(alias)));
        }
        let value = keys.trim();
        if value.is_empty() {
            self.controls.bindings.remove(&canonical);
        } else {
            self.controls.bindings.insert(canonical, value.into());
        }
        self.controls.preset = "custom".into();
        self.controls.bindings_rev = self.controls.bindings_rev.max(CONTROLS_BINDINGS_REV);
    }

    /// Align pre-v0.7.1 `lmb.toml` files (missing or `< 2` `[controls] bindings_rev`) with
    /// engine `mouse.rs` (`LMB_CONTROLS_BINDINGS_REV = 2`): discard stale `[controls.bindings]`
    /// left behind on built-in presets (`default`/`vodka`/`classic`) and re-seed canonical tables
    /// before stamping `bindings_rev = 2`, while preserving `preset = "custom"` bindings untouched.
    fn migrate_legacy_controls_bindings(&mut self) {
        if self.controls.bindings_rev < CONTROLS_BINDINGS_REV {
            let preset = self.controls.preset.clone();
            if matches!(preset.as_str(), "default" | "vodka" | "classic") {
                self.apply_controls_preset(&preset);
            } else {
                self.controls.bindings_rev = CONTROLS_BINDINGS_REV;
            }
            return;
        }
        self.repair_legacy_preset_bindings();
    }

    /// Upgrade broken v0.7.0-hf2 stub preset bindings (`Y`/`X`/`HalfTrigger`/`WalkRunSprint`)
    /// when `preset = "vodka"` or `"classic"` has only those legacy stub keys.
    fn repair_legacy_preset_bindings(&mut self) {
        if self.controls.preset == "vodka" && !self.controls.bindings.is_empty() {
            let is_legacy_stub = self
                .controls
                .bindings
                .keys()
                .all(|k| matches!(k.as_str(), "Y" | "X" | "HalfTrigger" | "WalkRunSprint"))
                && self.controls.bindings.contains_key("WalkRunSprint");
            if is_legacy_stub {
                self.apply_controls_preset("vodka");
            }
        } else if self.controls.preset == "classic"
            && self.controls.bindings.len() == 2
            && self.controls.bindings.get("Y").map(String::as_str) == Some("F")
            && self.controls.bindings.get("X").map(String::as_str) == Some("R")
        {
            self.apply_controls_preset("classic");
        }
    }

    pub fn effective_console(&self) -> &str {
        if self.meta.console.eq_ignore_ascii_case("series-s") {
            "series-s"
        } else {
            "series-x"
        }
    }

    /// Build a short human-readable summary of differences from `previous` (for snapshot history).
    pub fn diff_summary(&self, previous: &Self) -> String {
        let mut changes = Vec::new();
        if self.meta.profile != previous.meta.profile {
            changes.push(format!("profile -> {}", self.meta.profile));
        }
        if self.display.resolution != previous.display.resolution {
            changes.push(format!("resolution -> {}", self.display.resolution));
        }
        if self.display.frame_pacing != previous.display.frame_pacing {
            changes.push(format!("pacing -> {}", self.display.frame_pacing));
        }
        if self.display.vsync != previous.display.vsync {
            changes.push(format!("vsync -> {}", self.display.vsync));
        }
        if self.display.hdr != previous.display.hdr {
            changes.push(format!("hdr -> {}", self.display.hdr));
        }
        if self.graphics.upscaler != previous.graphics.upscaler {
            changes.push(format!("upscaler -> {}", self.graphics.upscaler));
        }
        if self.graphics.frame_generator != previous.graphics.frame_generator {
            changes.push(format!(
                "frame_generator -> {}",
                self.graphics.frame_generator
            ));
        }
        if self.graphics.frame_generation != previous.graphics.frame_generation {
            changes.push(format!(
                "frame_generation -> {}",
                self.graphics.frame_generation
            ));
        }
        if self.graphics.frame_warp != previous.graphics.frame_warp {
            changes.push(format!("frame_warp -> {}", self.graphics.frame_warp));
        }
        if self.graphics.dlss_nr != previous.graphics.dlss_nr {
            changes.push(format!("dlss_nr -> {}", self.graphics.dlss_nr));
        }
        if self.controls.preset != previous.controls.preset {
            changes.push(format!("controls -> {}", self.controls.preset));
        }
        if self.mods.clean_launch != previous.mods.clean_launch {
            changes.push(format!("clean_launch -> {}", self.mods.clean_launch));
        }
        if self.achievements != previous.achievements {
            changes.push("achievements updated".into());
        }
        if self.overrides != previous.overrides {
            changes.push("overrides updated".into());
        }
        if changes.is_empty() {
            "Settings updated".into()
        } else if changes.len() <= 3 {
            changes.join(", ")
        } else {
            format!("{}, +{} more", changes[..2].join(", "), changes.len() - 2)
        }
    }

    fn adopt_legacy_pad_chord(&mut self, pad_chord_written: bool) {
        let Some(ui) = self.extra_keys.get_mut("ui") else {
            return;
        };
        let legacy = ui.remove(LEGACY_PAD_CHORD_KEY);
        if ui.is_empty() {
            self.extra_keys.remove("ui");
        }
        if pad_chord_written {
            return;
        }
        if let Some(enabled) = legacy.as_ref().and_then(as_bool) {
            self.ui.pad_chord = enabled;
        }
    }

    pub(crate) fn dedup_canonical_game_keys(&mut self) {
        for k in CANONICAL_GAME_KEYS {
            self.graphics.game.remove(*k);
        }
    }

    fn apply_parsed_entry(&mut self, section: &str, key: &str, val: TomlValue) {
        if is_retired_ownership_setting(section, key) {
            return;
        }
        let lower_key = key.to_ascii_lowercase();
        match section {
            "meta" => match lower_key.as_str() {
                "schema_version" => {
                    if let Some(n) = as_u32(&val) {
                        self.meta.schema_version = n;
                    }
                }
                "profile" => {
                    let raw = as_string(&val);
                    let trimmed = raw.trim();
                    let lower = trimmed.to_ascii_lowercase();
                    self.meta.profile =
                        if matches!(lower.as_str(), "" | "auto" | "default" | "custom") {
                            lower
                        } else {
                            Self::canonical_profile_name(trimmed)
                                .map(str::to_owned)
                                .unwrap_or(raw)
                        };
                }
                "console" => self.meta.console = as_string(&val).to_ascii_lowercase(),
                "game_dir" => self.meta.game_dir = as_string(&val),
                "setup_done" => {
                    if let Some(b) = as_bool(&val) {
                        self.meta.setup_done = b;
                    }
                }
                "smart_prewarm_offered" => {
                    if let Some(b) = as_bool(&val) {
                        self.meta.smart_prewarm_offered = b;
                    }
                }
                "cache_dir" => self.meta.cache_dir = as_string(&val),
                "shader_replace_version" => self.meta.shader_replace_version = as_string(&val),
                "cache_epoch" => self.meta.cache_epoch = as_string(&val),
                "shader_hash" => self.meta.shader_hash = as_string(&val),
                "last_version" => self.meta.last_version = as_string(&val),
                "cache_slot" => self.meta.cache_slot = as_string(&val),
                "old_cache_dir" => self.meta.old_cache_dir = as_string(&val),
                _ => {
                    self.extra_keys
                        .entry("meta".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "display" => match lower_key.as_str() {
                "monitor" => self.display.monitor = as_string(&val),
                "resolution" => {
                    let s = as_string(&val).to_ascii_lowercase();
                    self.display.resolution = if s == "monitor" || s == "default" || s.is_empty() {
                        "match_monitor".into()
                    } else {
                        s
                    };
                }
                "window_mode" => self.display.window_mode = as_string(&val).to_ascii_lowercase(),
                "frame_pacing" => self.display.frame_pacing = as_string(&val).to_ascii_lowercase(),
                "vsync_before_auto" => {
                    if let Some(b) = as_bool(&val) {
                        self.display.vsync_before_auto = b;
                    }
                }
                "frame_rate" => {
                    if let Some(n) = as_u32(&val) {
                        self.display.frame_rate = n;
                    }
                }
                "vsync" => {
                    if let Some(b) = as_bool(&val) {
                        self.display.vsync = b;
                    }
                }
                "no_tearing" => {
                    if let Some(b) = as_bool(&val) {
                        self.display.no_tearing = b;
                    }
                }
                "sync_interval" => {
                    if let Some(n) = as_u32(&val) {
                        self.display.sync_interval = n.min(4);
                    }
                }
                "hdr" => {
                    if let Some(b) = as_bool(&val) {
                        self.display.hdr = b;
                    }
                }
                "hdr_auto" => {
                    if let Some(b) = as_bool(&val) {
                        self.display.hdr_auto = b;
                    }
                }
                "hdr_tonemap" => self.display.hdr_tonemap = as_string(&val).to_ascii_lowercase(),
                "hdr_peak_nits" => {
                    if let Some(n) = as_u32(&val) {
                        self.display.hdr_peak_nits = n;
                    }
                }
                "hdr_paper_white" => {
                    if let Some(n) = as_u32(&val) {
                        self.display.hdr_paper_white = n;
                    }
                }
                "hdr_brightness" => {
                    if let Some(value) = as_f32(&val) {
                        self.display.set_hdr_brightness(value);
                    }
                }
                "background_fps" => {
                    if let Some(n) = as_u32(&val) {
                        self.display.background_fps = n;
                    }
                }
                "stretch" => {
                    if let Some(b) = as_bool(&val) {
                        self.display.stretch = b;
                    }
                }
                _ => {
                    self.extra_keys
                        .entry("display".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "graphics" => match lower_key.as_str() {
                "upscaler" => self.graphics.upscaler = as_string(&val).to_ascii_lowercase(),
                "upscaler_mode" => {
                    self.graphics.upscaler_mode = normalize_upscaler_mode(&as_string(&val))
                }
                "rr_mode" => self.graphics.rr_mode = as_string(&val).to_ascii_lowercase(),
                "dlss_preset" => self.graphics.dlss_preset = as_string(&val).to_ascii_lowercase(),
                "sharpen_mode" => {
                    let mode = as_string(&val).trim().to_ascii_lowercase();
                    if matches!(mode.as_str(), "nis" | "cas") {
                        self.graphics.sharpen_mode = mode;
                    }
                }
                "frame_generator" => {
                    let v = as_string(&val).to_ascii_lowercase();
                    self.graphics.frame_generator = if v == "skodar" { "dlss".into() } else { v };
                }
                "frame_generation" => {
                    self.graphics.frame_generation = as_string(&val).to_ascii_lowercase()
                }
                "streamline" => self.graphics.streamline = as_string(&val).to_ascii_lowercase(),
                "mfg_unlocker" => self.graphics.mfg_unlocker = as_string(&val).to_ascii_lowercase(),
                "xess_fg" => self.graphics.xess_fg = as_string(&val).to_ascii_lowercase(),
                "reflex" => self.graphics.reflex = as_string(&val).to_ascii_lowercase(),
                "frame_warp" => self.graphics.frame_warp = as_string(&val).to_ascii_lowercase(),
                "frame_warp_with_fg" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.frame_warp_with_fg = b;
                    }
                }
                "dlss_nr" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.dlss_nr = b;
                    }
                }
                "dlss_nr_build" => {
                    self.graphics.dlss_nr_build = as_string(&val).to_ascii_lowercase()
                }
                "dlss_nr_intensity" => {
                    if let Some(n) = as_u32(&val) {
                        self.graphics.dlss_nr_intensity = n;
                    }
                }
                "dlss_nr_structure" => {
                    if let Some(n) = as_u32(&val) {
                        self.graphics.dlss_nr_structure = n;
                    }
                }
                "dlss_nr_tone" => {
                    if let Some(n) = as_u32(&val) {
                        self.graphics.dlss_nr_tone = n;
                    }
                }
                "dlss_nr_skin" => {
                    if let Some(n) = as_u32(&val) {
                        self.graphics.dlss_nr_skin = n;
                    }
                }
                "rt_ultra" => self.graphics.rt_ultra = as_string(&val).to_ascii_lowercase(),
                "rt_gi_ultra" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.rt_gi_ultra = b;
                    }
                }
                "depth_of_field" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.depth_of_field = b;
                    }
                }
                "vignette" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.vignette = b;
                    }
                }
                "heatwave" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.heatwave = b;
                    }
                }
                "view_distance" => self.graphics.view_distance = as_string(&val),
                "movies" => self.graphics.movies = as_string(&val).to_ascii_lowercase(),
                "tree_tessellation" | "tree_tessellation_enabled" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.tree_tessellation_enabled = b;
                    }
                }
                "hair_tile_shadows" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.hair_tile_shadows = b;
                    }
                }
                "rr_rt_blend" => self.graphics.rr_rt_blend = RR_RT_BLEND_RETIRED.into(),
                "aniso_16" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.aniso_16 = b;
                    }
                }
                "weather_fix" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.weather_fix = b;
                    }
                }
                "rain_fix" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.rain_fix = b;
                    }
                }
                "water_disturber_order" => {
                    if let Some(b) = as_bool(&val) {
                        self.graphics.water_disturber_order = b;
                    }
                }
                "ui_half" => self.graphics.ui_half = normalize_ui_half(&as_string(&val)),
                "low_memory" => self.graphics.low_memory = as_string(&val).to_ascii_lowercase(),
                "prewarm_tier" => self.graphics.prewarm_tier = as_string(&val).to_ascii_lowercase(),
                "compile_speed" => {
                    self.graphics.compile_speed = as_string(&val).to_ascii_lowercase()
                }
                "vram_limit" => self.graphics.vram_limit = as_string(&val).to_ascii_lowercase(),
                "shader_replace" => {
                    self.graphics.shader_replace = as_string(&val).to_ascii_lowercase()
                }
                "stream_budget" => {
                    if let Some(n) = as_u32(&val) {
                        self.graphics.stream_budget = n;
                    }
                }
                "card_budget" => {
                    if let Some(n) = as_u32(&val) {
                        self.graphics.card_budget = n;
                    }
                }
                _ => {
                    self.extra_keys
                        .entry("graphics".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "graphics.game" => {
                if lower_key == "first_person" {
                    if let Some(b) = as_bool(&val) {
                        self.controls.first_person = b;
                    }
                } else if !CANONICAL_GAME_KEYS.contains(&lower_key.as_str()) {
                    self.graphics.game.insert(lower_key, as_string(&val));
                }
            }
            "controls" => match lower_key.as_str() {
                "kbm_enabled" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.kbm_enabled = b;
                    }
                }
                "keyboard_driving" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.keyboard_driving = b;
                    }
                }
                "mixed_input" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.mixed_input = b;
                    }
                }
                "prompts" => self.controls.prompts = canonical_prompts(&as_string(&val)),
                "preset" => {
                    let p = as_string(&val).trim().to_ascii_lowercase();
                    self.controls.preset = if p == "modern" { "default".into() } else { p };
                }
                "bindings_rev" => {
                    if let Some(n) = as_u32(&val) {
                        self.controls.bindings_rev = n;
                    }
                }
                "sensitivity" => {
                    if let Some(f) = as_f32(&val) {
                        self.controls.sensitivity = f;
                    }
                }
                "invert_y" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.invert_y = b;
                    }
                }
                "native_aim" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.native_aim = b;
                    }
                }
                "menu_mouse" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.menu_mouse = b;
                    }
                }
                "first_person" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.first_person = b;
                    }
                }
                "first_person_fov" => {
                    self.controls.first_person_fov =
                        as_u32(&val).map_or(0, first_person_fov_or_default);
                }
                "pad_first_person" => {
                    self.controls.set_pad_first_person(&as_string(&val));
                }
                "ds_touchpad_map" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.ds_touchpad_map = b;
                    }
                }
                "ds_haptics" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.ds_haptics = b;
                    }
                }
                "ds_haptics_gain" => {
                    if let Some(n) = as_i32(&val) {
                        self.controls.ds_haptics_gain = n;
                    }
                }
                "ds_triggers" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.ds_triggers = b;
                    }
                }
                "ds_trigger_strength" => {
                    if let Some(n) = as_u32(&val) {
                        self.controls.ds_trigger_strength = n.min(100);
                    }
                }
                "ds_trigger_rumble" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.ds_trigger_rumble = b;
                    }
                }
                "ds_speaker" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.ds_speaker = b;
                    }
                }
                "ds_speaker_gain" => {
                    if let Some(n) = as_i32(&val) {
                        self.controls.ds_speaker_gain = n.clamp(-12, 12);
                    }
                }
                "ds_police_radio" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.ds_police_radio = b;
                    }
                }
                "ds_lightbar" => {
                    if let Some(b) = as_bool(&val) {
                        self.controls.ds_lightbar = b;
                    }
                }
                _ => {
                    self.extra_keys
                        .entry("controls".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "controls.bindings" => {
                self.controls.bindings.insert(key.into(), as_string(&val));
            }
            "ui" => match lower_key.as_str() {
                "overlay_style" => {
                    self.ui.overlay_style = normalize_overlay_style(&as_string(&val));
                }
                "perf_overlay" => {
                    let s = as_string(&val);
                    self.ui.perf_overlay = match s.trim().to_ascii_lowercase().as_str() {
                        "off" | "0" => "off".into(),
                        "compact" | "small" | "mini" => "mini".into(),
                        "medium" | "expanded" | "detail" | "detailed" | "full" | "1" => {
                            "medium".into()
                        }
                        other => other.into(),
                    };
                }
                "perf_overlay_style" => {
                    self.ui.perf_overlay_style = normalize_perf_overlay_style(&as_string(&val));
                }
                "hud_specs" => {
                    if let Some(b) = as_bool(&val) {
                        self.ui.hud_specs = b;
                    }
                }
                "shader_toast" => {
                    if let Some(b) = as_bool(&val) {
                        self.ui.shader_toast = b;
                    }
                }
                "pad_chord" => {
                    if let Some(b) = as_bool(&val) {
                        self.ui.pad_chord = b;
                    }
                }
                "panel_corner" => {
                    let s = as_string(&val);
                    self.ui.panel_corner = match s.trim().to_ascii_lowercase().as_str() {
                        "top-left" | "top_left" | "left" => "top-left".into(),
                        "top-center" | "top_center" | "top-middle" | "center" => {
                            "top-center".into()
                        }
                        "top-right" | "top_right" | "right" => "top-right".into(),
                        "bottom-left" | "bottom_left" => "bottom-left".into(),
                        "bottom-right" | "bottom_right" => "bottom-right".into(),
                        other => other.into(),
                    };
                }
                "panel_opacity" => {
                    if let Some(n) = as_u32(&val) {
                        self.ui.panel_opacity = n;
                    }
                }
                "panel_scale" => {
                    if let Some(n) = as_u32(&val) {
                        self.ui.panel_scale = n;
                    }
                }
                "panel_color" => self.ui.panel_color = as_string(&val).to_ascii_lowercase(),
                "advisor" => {
                    if let Some(b) = as_bool(&val) {
                        self.ui.advisor = b;
                    }
                }
                "reduce_motion" => {
                    if let Some(b) = as_bool(&val) {
                        self.ui.reduce_motion = b;
                    }
                }
                "check_updates" => {
                    if let Some(b) = as_bool(&val) {
                        self.ui.check_updates = b;
                    }
                }
                _ => {
                    self.extra_keys
                        .entry("ui".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "launcher" => match lower_key.as_str() {
                "allow_custom_binary" => {
                    if let Some(b) = as_bool(&val) {
                        self.launcher.allow_custom_binary = b;
                    }
                }
                _ => {
                    self.extra_keys
                        .entry("launcher".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "updates" => match lower_key.as_str() {
                "check_on_startup" | "check_updates" => {
                    if let Some(b) = as_bool(&val) {
                        self.updates.check_on_startup = b;
                    }
                }
                "channel" => {
                    self.updates.channel = normalize_update_channel(&as_string(&val));
                }
                "skipped_version" => {
                    self.updates.skipped_version = as_string(&val).trim().to_string();
                }
                _ => {
                    self.extra_keys
                        .entry("updates".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "mods" => match lower_key.as_str() {
                "clean_launch" => {
                    if let Some(b) = as_bool(&val) {
                        self.mods.clean_launch = b;
                    }
                }
                "vise_auto_disable_mnk" => {
                    if let Some(b) = as_bool(&val) {
                        self.mods.vise_auto_disable_mnk = b;
                    }
                }
                "auto_backup_saves" => {
                    if let Some(b) = as_bool(&val) {
                        self.mods.auto_backup_saves = b;
                    }
                }
                "vise_release_url" => self.mods.vise_release_url = as_string(&val),
                "last_vise_check_epoch" => {
                    if let Some(n) = as_u64(&val) {
                        self.mods.last_vise_check_epoch = n;
                    }
                }
                _ => {
                    self.extra_keys
                        .entry("mods".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "achievements" => match lower_key.as_str() {
                "enabled" => {
                    if let Some(b) = as_bool(&val) {
                        self.achievements.enabled = b;
                    }
                }
                "toasts" => {
                    self.achievements.toasts = normalize_achievements_toasts(&as_string(&val));
                }
                "sound" => {
                    if let Some(b) = as_bool(&val) {
                        self.achievements.sound = b;
                    }
                }
                "volume" => {
                    if let Some(n) = as_i32(&val) {
                        self.achievements.volume = n.clamp(0, 100) as u8;
                    }
                }
                "position" => {
                    self.achievements.position = normalize_achievements_position(&as_string(&val));
                }
                "hide_secrets" => {
                    if let Some(b) = as_bool(&val) {
                        self.achievements.hide_secrets = b;
                    }
                }
                "progress_toasts" => {
                    if let Some(b) = as_bool(&val) {
                        self.achievements.progress_toasts = b;
                    }
                }
                _ => {
                    self.extra_keys
                        .entry("achievements".into())
                        .or_default()
                        .insert(key.into(), val);
                }
            },
            "overrides" => {
                self.overrides
                    .insert(key.to_ascii_uppercase(), as_string(&val));
            }
            other => {
                self.extra_sections
                    .entry(other.into())
                    .or_default()
                    .insert(key.into(), val);
            }
        }
    }
}

pub fn canonical_prompts(raw: &str) -> String {
    let lowered = raw.trim().to_ascii_lowercase();
    match lowered.as_str() {
        "" => "auto",
        "ps" | "ps4" | "ps5" | "dualsense" => "playstation",
        "keycaps" | "keyboard" | "kb" | "kbm" | "mnk" => "keys",
        "steamdeck" | "sc" => "steam",
        _ => return lowered,
    }
    .into()
}

// The legacy parser and hosted environment also accept data outside LmbDoc migration.
pub fn is_retired_ownership_override(key: &str) -> bool {
    key.trim().split_once('_').is_some_and(|(prefix, name)| {
        prefix.eq_ignore_ascii_case("LARP") && name.eq_ignore_ascii_case("OWNED")
    })
}

fn is_retired_ownership_setting(section: &str, key: &str) -> bool {
    if section.eq_ignore_ascii_case("addons") || is_retired_ownership_override(key) {
        return true;
    }
    let key = key.to_ascii_lowercase();
    key.starts_with("dlc_")
        || (["", "graphics", "graphics.game", "launcher"]
            .iter()
            .any(|name| section.eq_ignore_ascii_case(name))
            && (matches!(
                key.as_str(),
                "ultimate_edition" | "addon_content_pack" | "extra_ids" | "owned_addons"
            ) || is_former_content_pack_key(&key)))
}

fn is_former_content_pack_key(key: &str) -> bool {
    key.len() == 14
        && larp_settings_core::fnv1a_64_update(
            larp_settings_core::FNV1A_64_OFFSET_BASIS,
            key.as_bytes(),
        ) == 0x8395_06fa_76ed_f6a6
}

fn strip_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '\'' => in_single = true,
                '"' => in_double = true,
                '#' | ';' => return &line[..i],
                _ => {}
            }
        }
    }
    line
}

fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '\'' => in_single = true,
                '"' => in_double = true,
                '=' => return Some((&line[..i], &line[i + 1..])),
                _ => {}
            }
        }
    }
    None
}

fn unquote_key(raw: &str) -> String {
    if raw.len() >= 2
        && ((raw.starts_with('"') && raw.ends_with('"'))
            || (raw.starts_with('\'') && raw.ends_with('\'')))
    {
        raw[1..raw.len() - 1].to_string()
    } else {
        raw.to_string()
    }
}

fn parse_double_quoted(raw: &str, line_no: usize) -> Result<String> {
    ensure!(
        raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"'),
        "lmb.toml:{line_no}: unterminated double-quoted string"
    );
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.peek().copied() {
                Some('"') => {
                    chars.next();
                    out.push('"');
                }
                Some('\\') => {
                    chars.next();
                    out.push('\\');
                }
                Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('r') => {
                    chars.next();
                    out.push('\r');
                }
                Some('t') => {
                    chars.next();
                    out.push('\t');
                }
                // Tolerate unescaped Windows paths like "D:\Games\Cache"
                Some(other) => {
                    chars.next();
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn parse_array(raw: &str, line_no: usize) -> Result<Vec<String>> {
    ensure!(
        raw.starts_with('[') && raw.ends_with(']'),
        "lmb.toml:{line_no}: malformed array"
    );
    let inner = raw[1..raw.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut items = Vec::new();
    let mut start = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, ch) in inner.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '\'' => in_single = true,
                '"' => in_double = true,
                ',' => {
                    let elem = inner[start..i].trim();
                    if !elem.is_empty() {
                        items.push(as_string(&parse_value(elem, line_no)?));
                    }
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        items.push(as_string(&parse_value(tail, line_no)?));
    }
    Ok(items)
}

fn parse_value(raw: &str, line_no: usize) -> Result<TomlValue> {
    if raw.is_empty() {
        return Ok(TomlValue::Str(String::new()));
    }
    if raw.starts_with('\'') {
        ensure!(
            raw.len() >= 2 && raw.ends_with('\''),
            "lmb.toml:{line_no}: unterminated single-quoted literal string"
        );
        return Ok(TomlValue::Str(raw[1..raw.len() - 1].to_string()));
    }
    if raw.starts_with('"') {
        return Ok(TomlValue::Str(parse_double_quoted(raw, line_no)?));
    }
    if raw.starts_with('[') {
        return Ok(TomlValue::Array(parse_array(raw, line_no)?));
    }
    match raw.to_ascii_lowercase().as_str() {
        "true" => return Ok(TomlValue::Bool(true)),
        "false" => return Ok(TomlValue::Bool(false)),
        _ => {}
    }
    if let Ok(i) = raw.parse::<i64>() {
        return Ok(TomlValue::Int(i));
    }
    if raw.contains('.')
        && let Ok(f) = raw.parse::<f64>()
        && f.is_finite()
    {
        return Ok(TomlValue::Float(f));
    }
    Ok(TomlValue::Str(raw.to_string()))
}

fn as_bool(v: &TomlValue) -> Option<bool> {
    match v {
        TomlValue::Bool(b) => Some(*b),
        TomlValue::Int(0) => Some(false),
        TomlValue::Int(1) => Some(true),
        TomlValue::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "1" | "yes" => Some(true),
            "false" | "off" | "0" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn as_u32(v: &TomlValue) -> Option<u32> {
    match v {
        TomlValue::Int(i) => u32::try_from(*i).ok(),
        TomlValue::Str(s) => s.trim().parse::<u32>().ok(),
        _ => None,
    }
}

fn as_u64(v: &TomlValue) -> Option<u64> {
    match v {
        TomlValue::Int(i) => u64::try_from(*i).ok(),
        TomlValue::Str(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
}

fn as_i32(v: &TomlValue) -> Option<i32> {
    match v {
        TomlValue::Int(i) => i32::try_from(*i).ok(),
        TomlValue::Str(s) => s.trim().parse::<i32>().ok(),
        _ => None,
    }
}

fn as_f32(v: &TomlValue) -> Option<f32> {
    match v {
        TomlValue::Float(f) => Some(*f as f32),
        TomlValue::Int(i) => Some(*i as f32),
        TomlValue::Str(s) => s.trim().parse::<f32>().ok().filter(|f| f.is_finite()),
        _ => None,
    }
}

fn as_string(v: &TomlValue) -> String {
    match v {
        TomlValue::Str(s) => s.clone(),
        TomlValue::Bool(b) => if *b { "true" } else { "false" }.into(),
        TomlValue::Int(i) => i.to_string(),
        TomlValue::Float(f) => format!("{f:.2}"),
        TomlValue::Array(a) => a.join(","),
    }
}

fn format_key(k: &str) -> String {
    if !k.is_empty()
        && k.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        k.to_string()
    } else {
        format_toml_string(k)
    }
}

pub fn format_toml_string(s: &str) -> String {
    let has_bs = s.contains('\\');
    let has_sq = s.contains('\'');
    let has_ctrl = s
        .chars()
        .any(|c| c == '\n' || c == '\r' || c == '\t' || c.is_control());
    if has_bs && !has_sq && !has_ctrl {
        format!("'{s}'")
    } else {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                other => out.push(other),
            }
        }
        out.push('"');
        out
    }
}

enum ConfigOutput {
    Legacy(String),
    Document {
        doc: larp_settings_core::toml::LmbDoc,
        section: String,
    },
}

impl ConfigOutput {
    fn section(&mut self, name: &str) {
        match self {
            Self::Legacy(text) => {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&format!("[{name}]\n"));
            }
            Self::Document { section, .. } => name.clone_into(section),
        }
    }

    fn comment(&mut self, comment: &str) {
        if let Self::Legacy(text) = self {
            text.push_str(comment);
        }
    }

    fn value(&mut self, key: &str, value: TomlValue, round_float: bool) {
        use larp_settings_core::toml::LmbValue;
        match self {
            Self::Document { doc, section } => {
                let value = match value {
                    TomlValue::Bool(value) => LmbValue::Bool(value),
                    TomlValue::Int(value) => LmbValue::Int(value),
                    TomlValue::Float(value) if round_float => {
                        LmbValue::Float((value * 100.).round() / 100.)
                    }
                    TomlValue::Float(value) => LmbValue::Float(value),
                    TomlValue::Str(value) => LmbValue::Str(value),
                    TomlValue::Array(items) => {
                        LmbValue::Array(items.into_iter().map(LmbValue::Str).collect())
                    }
                };
                doc.set(section, key, value);
            }
            Self::Legacy(text) => {
                let formatted = match value {
                    TomlValue::Bool(value) => value.to_string(),
                    TomlValue::Int(value) => value.to_string(),
                    TomlValue::Float(value) if round_float => format!("{value:.2}"),
                    TomlValue::Float(value) => format!("{:?}", value as f32),
                    TomlValue::Str(value) => format_toml_string(&value),
                    TomlValue::Array(items) => format!(
                        "[{}]",
                        items
                            .iter()
                            .map(|item| format_toml_string(item))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                };
                text.push_str(&format!("{} = {formatted}\n", format_key(key)));
            }
        }
    }
}

fn write_str(out: &mut ConfigOutput, k: &str, v: &str) {
    out.value(k, TomlValue::Str(v.to_owned()), false);
}

fn write_bool(out: &mut ConfigOutput, k: &str, v: bool) {
    out.value(k, TomlValue::Bool(v), false);
}

fn write_u32(out: &mut ConfigOutput, k: &str, v: u32) {
    out.value(k, TomlValue::Int(i64::from(v)), false);
}

fn write_u64(out: &mut ConfigOutput, k: &str, v: u64) {
    let value = i64::try_from(v).map_or_else(|_| TomlValue::Str(v.to_string()), TomlValue::Int);
    out.value(k, value, false);
}

fn write_i32(out: &mut ConfigOutput, k: &str, v: i32) {
    out.value(k, TomlValue::Int(i64::from(v)), false);
}

fn write_f32(out: &mut ConfigOutput, k: &str, v: f32) {
    out.value(k, TomlValue::Float(f64::from(v)), true);
}

fn write_extras(out: &mut ConfigOutput, extras: Option<&Map<TomlValue>>) {
    if let Some(extras) = extras {
        for (key, value) in extras {
            out.value(key, value.clone(), true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_windows_paths() {
        let mut cfg = LmbConfig::default();
        cfg.meta.game_dir = r"D:\Games\Title\Content".into();
        cfg.meta.cache_dir = r"E:\Cache\v07".into();
        cfg.meta.setup_done = true;
        cfg.overrides.insert("LARP_DEBUG".into(), "1".into());
        cfg.controls.bindings.insert("Y".into(), "F".into());

        let text = cfg.serialize();
        assert!(text.contains(r"game_dir = 'D:\Games\Title\Content'"));
        assert!(text.contains(r"cache_dir = 'E:\Cache\v07'"));
        assert!(text.contains("movies = \"intro\""));

        let parsed = LmbConfig::parse(&text).unwrap();
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn update_tracking_meta_round_trips_and_stays_out_of_untouched_files() {
        let plain = LmbConfig::default().serialize();
        for key in [
            "cache_epoch",
            "shader_hash",
            "last_version",
            "cache_slot",
            "old_cache_dir",
        ] {
            assert!(!plain.contains(key), "{key} written while empty");
        }
        let mut cfg = LmbConfig::default();
        cfg.meta.cache_epoch = "v070-a".into();
        cfg.meta.shader_hash = "370024dc".into();
        cfg.meta.last_version = "v0.7.0".into();
        cfg.meta.cache_slot = "v070-a".into();
        cfg.meta.old_cache_dir = r"C:\Users\me\AppData\Local\larp-more-better\cache-v07".into();
        let text = cfg.serialize();
        assert!(text.contains("cache_epoch = \"v070-a\""));
        assert!(text.contains("last_version = \"v0.7.0\""));
        let parsed = LmbConfig::parse(&text).unwrap();
        assert_eq!(parsed, cfg);
        assert!(!parsed.extra_keys.contains_key("meta"));
    }

    #[test]
    fn tolerant_reader_bom_comments_backslashes_and_unknown_preservation() {
        let raw = "\u{feff}# top comment\n\
; semicolon comment\n\
[meta]\n\
game_dir = \"D:\\Games\\New\\Title\" # trailing comment\n\
future_meta_flag = true\n\
[display]\n\
hdr = on ; hand-edited boolean\n\
resolution = 2560x1440\n\
[graphics]\n\
dlss_preset = m\n\
[graphics.game]\n\
resolution = \"1920x1080\"\n\
texture_quality = \"ultra\"\n\
[custom.section]\n\
my_key = \"keep_me\"\n\
my_list = [\"a\", \"b\"]\n";
        let cfg = LmbConfig::parse(raw).unwrap();
        assert_eq!(cfg.meta.game_dir, r"D:\Games\New\Title");
        assert!(cfg.display.hdr);
        assert_eq!(cfg.display.resolution, "2560x1440");
        assert_eq!(cfg.graphics.dlss_preset, "m");
        // Duplicate canonical key stripped from [graphics.game]
        assert!(!cfg.graphics.game.contains_key("resolution"));
        assert_eq!(cfg.graphics.game["texture_quality"], "ultra");
        // Unknown key & section preserved across serialize/parse
        let out = cfg.serialize();
        assert!(out.contains("future_meta_flag = true"));
        assert!(out.contains("[custom.section]"));
        assert!(out.contains("my_key = \"keep_me\""));
        let reparsed = LmbConfig::parse(&out).unwrap();
        assert_eq!(reparsed, cfg);
    }

    #[test]
    fn auto_vrr_restores_vsync_on_leave_and_preset_switch() {
        let mut cfg = LmbConfig::default();
        cfg.display.vsync = true;
        cfg.set_frame_pacing("auto_vrr");
        assert!(!cfg.display.vsync);
        assert!(cfg.display.vsync_before_auto);
        assert_eq!(cfg.display.frame_pacing, "auto_vrr");

        // Switching presets must restore vsync!
        cfg.apply_profile("PS5 Pro").unwrap();
        assert_eq!(cfg.display.frame_pacing, "manual");
        assert!(cfg.display.vsync);

        // And leaving auto_vrr directly also restores vsync.
        cfg.display.vsync = false;
        cfg.set_frame_pacing("auto_vrr");
        cfg.set_frame_pacing("manual");
        assert!(!cfg.display.vsync);
    }

    #[test]
    fn high_end_profile_has_no_sync_interval_or_clamped_alpha_transmission() {
        let mut cfg = LmbConfig::default();
        cfg.apply_profile("High End PC").unwrap();
        assert_eq!(cfg.meta.profile, "high_end_pc");
        assert_eq!(cfg.graphics.frame_generation, "2x");
        assert!(!cfg.graphics.game.contains_key("sync_interval"));
        assert!(!cfg.graphics.game.contains_key("alpha_transmission"));
        assert_eq!(cfg.graphics.rr_mode, "default");
    }

    #[test]
    fn typed_defaults_follow_the_shared_registry() {
        use larp_settings_core::registry::{SettingId, setting};

        let cfg = LmbConfig::default();
        assert_eq!(cfg.graphics.upscaler, setting(SettingId::Upscaler).default);
        assert_eq!(
            cfg.graphics.upscaler_mode,
            setting(SettingId::UpscalerMode).default
        );
        assert_eq!(cfg.ui.perf_overlay, setting(SettingId::PerfOverlay).default);
        let rr = cfg.graphics.upscaler == "dlss-rr";
        assert_eq!(rr, setting(SettingId::RayReconstruction).default == "on");
    }

    #[test]
    fn default_and_presets_keep_rr_mode_default_so_it_follows_upscaler_mode() {
        let mut cfg = LmbConfig::default();
        assert_eq!(cfg.graphics.rr_mode, "default");
        cfg.apply_profile("PS5 Pro").unwrap();
        assert_eq!(cfg.graphics.upscaler_mode, "balanced");
        assert_eq!(cfg.graphics.rr_mode, "default");
        cfg.apply_profile("High End PC").unwrap();
        assert_eq!(cfg.graphics.rr_mode, "default");
        for preset in PRESET_NAMES {
            cfg.graphics.rr_mode = "perf".into();
            cfg.apply_profile(preset).unwrap();
            assert_eq!(cfg.graphics.rr_mode, "default", "{preset}");
        }
    }

    #[test]
    fn vsync_round_trips_without_a_zero_sync_interval_and_keeps_an_explicit_two() {
        let vsync = LmbConfig::parse("[display]\nvsync = true\n").unwrap();
        assert!(vsync.display.vsync);
        assert!(!vsync.serialize().contains("sync_interval"));
        assert!(!vsync.document().to_toml().contains("sync_interval"));

        let half_rate = LmbConfig::parse("[display]\nvsync = true\nsync_interval = 2\n").unwrap();
        assert!(half_rate.serialize().contains("sync_interval = 2\n"));
        assert_eq!(LmbConfig::parse(&half_rate.serialize()).unwrap(), half_rate);
    }

    #[test]
    fn smart_prewarm_is_the_default_and_full_round_trips() {
        assert_eq!(LmbConfig::parse("").unwrap().graphics.prewarm_tier, "smart");
        let cfg = LmbConfig::parse("[graphics]\nprewarm_tier = \"full\"\n").unwrap();
        assert_eq!(cfg.graphics.prewarm_tier, "full");
        let saved = LmbConfig::parse(&cfg.serialize()).unwrap();
        assert_eq!(saved.graphics.prewarm_tier, "full");
    }

    #[test]
    fn fresh_install_defaults_to_quality_upscaling() {
        let fresh = LmbConfig::default();
        assert_eq!(fresh.graphics.upscaler_mode, "quality");
        assert!(fresh.serialize().contains("upscaler_mode = \"quality\"\n"));
        assert_eq!(
            LmbConfig::parse("").unwrap().graphics.upscaler_mode,
            "quality"
        );
    }

    #[test]
    fn saved_upscaler_modes_survive_the_quality_default() {
        for mode in [
            "ultra-perf",
            "perf",
            "balanced",
            "quality",
            "ultra-quality",
            "native",
        ] {
            let saved = format!("[graphics]\nupscaler_mode = \"{mode}\"\n");
            let parsed = LmbConfig::parse(&saved).unwrap();
            assert_eq!(parsed.graphics.upscaler_mode, mode);
            let rewritten = parsed.serialize();
            assert!(
                rewritten.contains(&format!("upscaler_mode = \"{mode}\"\n")),
                "{mode}"
            );
            assert_eq!(LmbConfig::parse(&rewritten).unwrap(), parsed, "{mode}");
        }
    }

    #[test]
    fn sparse_lmb_toml_resolves_the_quality_default_and_keeps_preset_modes() {
        use larp_settings_core::registry::{SettingId, setting};
        use larp_settings_core::toml::{LmbDoc, LmbValue};
        let shared = setting(SettingId::UpscalerMode);
        let written_mode = |cfg: &LmbConfig| {
            LmbDoc::parse(&cfg.document().to_toml())
                .get(shared.section, shared.key)
                .and_then(LmbValue::scalar_text)
                .unwrap_or_else(|| shared.default.to_owned())
        };
        assert_eq!(LmbConfig::default().graphics.upscaler_mode, shared.default);
        assert_eq!(written_mode(&LmbConfig::default()), "quality");
        for (preset, mode) in [
            ("low-end", "quality"),
            ("low-spec", "quality"),
            ("series-s", "balanced"),
            ("series-x", "quality"),
            ("ps5-pro", "balanced"),
            ("high-end", "balanced"),
        ] {
            let mut cfg = LmbConfig::default();
            cfg.apply_profile(preset).unwrap();
            assert_eq!(cfg.graphics.upscaler_mode, mode, "{preset}");
            assert_eq!(written_mode(&cfg), mode, "{preset}");
            let reloaded = LmbConfig::from_document(LmbDoc::parse(&cfg.document().to_toml()));
            assert_eq!(reloaded.graphics.upscaler_mode, mode, "{preset}");
        }
    }

    const PRESET_NAMES: [&str; 6] = [
        "low-end", "low-spec", "series-s", "series-x", "ps5-pro", "high-end",
    ];

    #[test]
    fn ps5_pro_applies_the_runtime_quality_settings() {
        use larp_settings_core::toml::LmbDoc;
        let mut cfg = LmbConfig::default();
        cfg.apply_profile("ps5-pro").unwrap();
        let game = |key: &str| cfg.graphics.game.get(key).map(String::as_str);
        assert_eq!(game("directional_shadow_quality"), Some("high"));
        assert_eq!(game("local_shadow_quality"), Some("medium"));
        assert_eq!(game("weapon_max_texture_quality"), Some("high"));
        assert_eq!(game("texture_streaming_quality"), Some("high"));
        assert_eq!(game("reflection_quality"), Some("high"));
        assert_eq!(game("volumetrics_quality"), Some("high"));
        assert_eq!(game("water_quality"), Some("high"));
        assert_eq!(game("desired_fps"), None);
        assert_eq!(cfg.graphics.streamline, "auto");
        assert_eq!(game("ped_max_texture_quality"), Some("ultra"));
        assert_eq!(game("ped_prop_max_texture_quality"), Some("ultra"));
        assert_eq!(game("max_tex_upgrades_per_frame"), Some("20"));
        assert_eq!(game("vrs_enabled"), Some("false"));
        assert_eq!(game("async_compute_enabled"), Some("false"));
        assert!(!cfg.graphics.tree_tessellation_enabled);
        assert_eq!(game("soft_shadows"), Some("high"));
        assert_eq!(game("volumetrics_lighting_quality"), Some("medium"));
        let reread = LmbConfig::from_document(LmbDoc::parse(&cfg.document().to_toml()));
        assert_eq!(reread, cfg);
    }

    #[test]
    fn presets_match_the_shipped_launcher_presets() {
        use larp_settings_core::presets::{BUILTIN_PRESETS, detect_active_preset};
        for (
            name,
            builtin_id,
            console,
            upscaler,
            mode,
            fg,
            reflex,
            low_mem,
            ui_half,
            stream_budget,
            vram_limit,
        ) in [
            (
                "low-end",
                "low_spec_8gb",
                "series-s",
                "dlss",
                "quality",
                "2x",
                "on",
                "on",
                "default",
                3600,
                "85",
            ),
            (
                "low-spec",
                "low_spec_8gb",
                "series-s",
                "dlss",
                "quality",
                "2x",
                "on",
                "on",
                "default",
                3600,
                "85",
            ),
            (
                "series-s", "series_s", "series-s", "dlss", "balanced", "2x", "on", "auto",
                "default", 0, "off",
            ),
            (
                "series-x", "series_x", "series-x", "dlss", "quality", "2x", "boost", "auto",
                "default", 0, "off",
            ),
            (
                "ps5-pro", "ps5_pro", "series-x", "dlss-rr", "balanced", "2x", "boost", "auto",
                "default", 0, "off",
            ),
            (
                "high-end",
                "high_end_pc",
                "series-x",
                "dlss-rr",
                "balanced",
                "2x",
                "boost",
                "auto",
                "default",
                0,
                "off",
            ),
        ] {
            let mut cfg = LmbConfig::default();
            cfg.apply_profile(name).unwrap();
            assert_eq!(cfg.meta.console, console, "{name}");
            assert_eq!(cfg.graphics.upscaler, upscaler, "{name}");
            assert_eq!(cfg.graphics.upscaler_mode, mode, "{name}");
            assert_eq!(cfg.graphics.rr_mode, "default", "{name}");
            assert_eq!(cfg.graphics.frame_generator, "dlss", "{name}");
            assert_eq!(cfg.graphics.frame_generation, fg, "{name}");
            assert_eq!(cfg.graphics.reflex, reflex, "{name}");
            assert_eq!(cfg.graphics.low_memory, low_mem, "{name}");
            assert_eq!(cfg.graphics.ui_half, ui_half, "{name}");
            assert_eq!(cfg.graphics.stream_budget, stream_budget, "{name}");
            assert_eq!(cfg.graphics.card_budget, 0, "{name}");
            assert_eq!(cfg.graphics.vram_limit, vram_limit, "{name}");
            assert!(!cfg.graphics.tree_tessellation_enabled, "{name}");
            assert_eq!(
                detect_active_preset(&cfg.document(), &BUILTIN_PRESETS[..]),
                builtin_id,
                "{name}"
            );
        }

        // Switching to High-End PC applies its own lighting and ray tracing settings.
        let mut cfg = LmbConfig::default();
        cfg.apply_profile("ps5-pro").unwrap();
        cfg.apply_profile("high-end").unwrap();
        let doc = cfg.document();
        for (section, key, expected) in [
            ("raw_block", "lighting_quality", "ultra"),
            ("raw_block", "particle_quality", "ultra"),
            ("raw_block", "rt_directional_shadows", "low"),
            ("raw_block", "rt_lod_light_shadows", "true"),
            ("raw_block", "rt_dynamic_shadows", "true"),
            ("raw_block", "global_illumination_quality", "high"),
            ("graphics", "reflection_quality", "ultra"),
            ("raw_block", "mirror_quality", "ultra"),
            ("raw_block", "shadow_alpha_tinted_shadows", "true"),
            ("raw_block", "bvh_quality", "ultra+"),
            ("raw_block", "directional_screen_space_shadow_quality", "3"),
            ("raw_block", "decoration_resolution_shift", "0"),
        ] {
            assert_eq!(
                doc.get(section, key)
                    .and_then(larp_settings_core::toml::LmbValue::scalar_text)
                    .as_deref(),
                Some(expected),
                "High-End PC parity mismatch on [{section}] {key}"
            );
        }
        assert_eq!(doc.get("raw_block", "map_msaa").and_then(|v| v.as_bool()), Some(true));
    }

    #[test]
    fn switching_presets_leaves_nothing_behind_from_the_previous_preset() {
        for from in PRESET_NAMES {
            for to in PRESET_NAMES {
                let mut want = LmbConfig::default();
                want.display.frame_rate = 120;
                want.display.hdr_paper_white = 250;
                want.graphics.card_budget = 512;
                let mut cfg = want.clone();
                want.apply_profile(to).unwrap();
                cfg.apply_profile(from).unwrap();
                cfg.edit_document(|doc| {
                    doc.set("graphics", "lod_scale", "4");
                    doc.set("graphics", "view_distance", "1.5");
                    doc.set("graphics", "rt_ultra", "max");
                    doc.set("raw_block", "grass_lod", "ultra");
                    doc.set("raw_block", "alpha_transmission", "ultra");
                });
                cfg.graphics.stream_budget = 4096;
                cfg.graphics.low_memory = "on".into();
                cfg.graphics.ui_half = "half".into();
                cfg.graphics.rr_mode = "quality".into();
                cfg.apply_profile(to).unwrap();
                assert_eq!(cfg, want, "{from} -> {to}");
                assert_eq!(cfg.display.frame_rate, 120, "{from} -> {to}");
                assert_eq!(cfg.display.hdr_paper_white, 250, "{from} -> {to}");
                assert_eq!(cfg.graphics.card_budget, 512, "{from} -> {to}");
                let doc = cfg.document();
                assert!(doc.get("graphics", "lod_scale").is_none(), "{from} -> {to}");
                assert!(
                    doc.get("graphics", "view_distance").is_none(),
                    "{from} -> {to}"
                );
                assert!(
                    doc.get("raw_block", "grass_lod").is_none(),
                    "{from} -> {to}"
                );
            }
        }
    }

    #[test]
    fn vodka_controls_preset() {
        let mut cfg = LmbConfig::default();
        cfg.apply_controls_preset("vodka");
        assert_eq!(cfg.controls.preset, "vodka");
        assert_eq!(cfg.controls.bindings["enter_vehicle"], "F");
        assert_eq!(cfg.controls.bindings["jump"], "E");
        assert_eq!(cfg.controls.bindings["crouch"], "SHIFT");
        assert_eq!(cfg.controls.bindings["reload"], "CTRL, BACKSPACE");
        assert_eq!(cfg.controls.bindings["sprint"], "SPACE");
        assert_eq!(cfg.controls.bindings["partial_trigger"], "ALT");
        assert_eq!(cfg.controls.bindings["right_stick_mouse"], "none");
        // Must never emit shadowing legacy uppercase aliases or bogus WalkRunSprint key.
        for bad in ["Y", "X", "HalfTrigger", "WalkRunSprint"] {
            assert!(
                !cfg.controls.bindings.contains_key(bad),
                "unexpected legacy key {bad}"
            );
        }

        // Classic preset matches mouse.rs CLASSIC_PRESET.
        cfg.apply_controls_preset("classic");
        assert_eq!(cfg.controls.preset, "classic");
        assert_eq!(cfg.controls.bindings["enter_vehicle"], "F, E");
        assert_eq!(cfg.controls.bindings["jump"], "MOUSE3, B");
        assert_eq!(cfg.controls.bindings["reload"], "CTRL");
        assert_eq!(cfg.controls.bindings["right_stick_mouse"], "ALT");
        assert!(!cfg.controls.bindings.contains_key("partial_trigger"));

        // Individual binding override persists cleanly across round-trip and switches preset to custom.
        cfg.apply_controls_preset("vodka");
        cfg.set_control_binding("reload", "R");
        assert_eq!(cfg.controls.preset, "custom");
        assert_eq!(cfg.controls.bindings["reload"], "R");
        assert_eq!(cfg.controls.bindings["enter_vehicle"], "F");
        let reparsed = LmbConfig::parse(&cfg.serialize()).unwrap();
        assert_eq!(reparsed.controls.preset, "custom");
        assert_eq!(reparsed.controls.bindings["reload"], "R");
        assert_eq!(reparsed.controls.bindings["enter_vehicle"], "F");

        // Re-applying "custom" preserves existing bindings without clobbering.
        let mut custom = reparsed.clone();
        custom.apply_controls_preset("custom");
        assert_eq!(custom.controls.bindings["reload"], "R");

        // Broken v0.7.0-hf2 Vodka stub (even with stray stale custom key) upgrades cleanly on parse.
        let legacy_vodka = LmbConfig::parse(
            "[controls]\npreset = \"vodka\"\n[controls.bindings]\nY = \"F\"\nX = \"E\"\nHalfTrigger = \"LeftAlt\"\nWalkRunSprint = \"LeftShift\"\nreload = \"T\"\n",
        )
        .unwrap();
        assert_eq!(legacy_vodka.controls.bindings_rev, CONTROLS_BINDINGS_REV);
        assert_eq!(legacy_vodka.controls.bindings["enter_vehicle"], "F");
        assert_eq!(legacy_vodka.controls.bindings["jump"], "E");
        assert_eq!(legacy_vodka.controls.bindings["partial_trigger"], "ALT");
        assert_eq!(legacy_vodka.controls.bindings["reload"], "CTRL, BACKSPACE");
        assert!(!legacy_vodka.controls.bindings.contains_key("WalkRunSprint"));

        // Pre-v0.7.1 default preset WITHOUT bindings_rev discards stale [controls.bindings]
        // (matching engine mouse.rs:7269-7294) instead of resurrecting them when rev=2 is saved.
        let legacy_default = LmbConfig::parse(
            "[controls]\npreset = \"default\"\n[controls.bindings]\njump = \"G\"\n",
        )
        .unwrap();
        assert_eq!(legacy_default.controls.preset, "default");
        assert_eq!(legacy_default.controls.bindings_rev, CONTROLS_BINDINGS_REV);
        assert!(legacy_default.controls.bindings.is_empty());

        // Clean v0.7.1 bindings_rev = 2 with preset = "default" preserves explicit overrides.
        let rev2_default = LmbConfig::parse(
            "[controls]\npreset = \"default\"\nbindings_rev = 2\n[controls.bindings]\njump = \"E\"\nreload = \"T\"\n",
        )
        .unwrap();
        assert_eq!(rev2_default.controls.bindings_rev, 2);
        assert_eq!(rev2_default.controls.bindings["jump"], "E");
        assert_eq!(rev2_default.controls.bindings["reload"], "T");

        // Pre-v0.7.1 preset = "custom" preserves user bindings while upgrading bindings_rev to 2.
        let legacy_custom = LmbConfig::parse(
            "[controls]\npreset = \"custom\"\n[controls.bindings]\njump = \"E\"\n",
        )
        .unwrap();
        assert_eq!(legacy_custom.controls.preset, "custom");
        assert_eq!(legacy_custom.controls.bindings_rev, CONTROLS_BINDINGS_REV);
        assert_eq!(legacy_custom.controls.bindings["jump"], "E");
    }

    #[test]
    fn override_edits_replace_every_spelling_the_file_used() {
        use larp_settings_core::toml::LmbDoc;
        let source = "[overrides]\nlarp_example = \"original\"\nLarp_Example = \"NONE\"\nlarp_custom_flag = \"hello\"\nLARP_KEEP = \"1\"\n";
        let keys = |cfg: &LmbConfig| -> Vec<String> {
            LmbDoc::parse(&cfg.document().to_toml())
                .section("overrides")
                .map(|(key, _)| key.to_owned())
                .collect()
        };
        let reload =
            |cfg: &LmbConfig| LmbConfig::from_document(LmbDoc::parse(&cfg.document().to_toml()));
        let loaded = LmbConfig::from_document(LmbDoc::parse(source));
        assert_eq!(loaded.overrides["LARP_EXAMPLE"], "original");
        assert_eq!(
            keys(&loaded),
            [
                "LARP_KEEP",
                "Larp_Example",
                "larp_custom_flag",
                "larp_example"
            ],
            "an untouched override keeps the spelling of its file"
        );

        let mut removed = loaded.clone();
        removed.overrides.remove("LARP_EXAMPLE");
        assert_eq!(keys(&removed), ["LARP_KEEP", "larp_custom_flag"]);
        assert!(!reload(&removed).overrides.contains_key("LARP_EXAMPLE"));

        let mut updated = loaded.clone();
        updated
            .overrides
            .insert("LARP_EXAMPLE".into(), "updated".into());
        updated
            .overrides
            .insert("LARP_CUSTOM_FLAG".into(), "bye".into());
        assert_eq!(
            keys(&updated),
            ["LARP_CUSTOM_FLAG", "LARP_EXAMPLE", "LARP_KEEP"]
        );
        let reloaded = reload(&updated);
        assert_eq!(reloaded.overrides["LARP_EXAMPLE"], "updated");
        assert_eq!(reloaded.overrides["LARP_CUSTOM_FLAG"], "bye");
        assert_eq!(reloaded.overrides["LARP_KEEP"], "1");

        let disk = LmbConfig::from_document(LmbDoc::parse(
            &source.replace("\"hello\"", "\"changed elsewhere\""),
        ));
        let mut mine = removed.clone();
        mine.rebase_document(&loaded, &disk);
        assert_eq!(keys(&mine), ["LARP_KEEP", "larp_custom_flag"]);
        assert_eq!(mine.overrides["LARP_CUSTOM_FLAG"], "changed elsewhere");
        assert!(!mine.overrides.contains_key("LARP_EXAMPLE"));

        let mut renamed = loaded.clone();
        renamed.overrides.remove("LARP_KEEP");
        renamed.overrides.insert("larp_keep".into(), "2".into());
        assert_eq!(
            reload(&renamed).overrides.get("LARP_KEEP"),
            Some(&"2".into())
        );
    }

    #[test]
    fn controller_polish_defaults_match_the_engine() {
        let cfg = LmbConfig::default();
        assert!(cfg.controls.ds_touchpad_map);
        assert!(!cfg.controls.first_person);
        assert_eq!(cfg.controls.pad_first_person, "off");
        assert!(cfg.ui.pad_chord);
        assert_eq!(cfg.controls.bindings_rev, CONTROLS_BINDINGS_REV);
        let text = cfg.serialize();
        assert_eq!(text.matches("bindings_rev = 2").count(), 1);
        let reparsed = LmbConfig::parse(&text).unwrap();
        assert_eq!(reparsed.controls.bindings_rev, CONTROLS_BINDINGS_REV);
        assert!(
            !reparsed
                .extra_keys
                .get("controls")
                .is_some_and(|m| m.contains_key("bindings_rev")),
            "bindings_rev must not leak into extra_keys"
        );
        assert_eq!(reparsed.serialize().matches("bindings_rev = 2").count(), 1);
        let future = LmbConfig::parse("[controls]\nbindings_rev = 3\n").unwrap();
        assert_eq!(future.controls.bindings_rev, 3);
        assert!(future.serialize().contains("bindings_rev = 3"));
        for line in [
            "bindings_rev = 2",
            "ds_touchpad_map = true",
            "first_person = false",
            "pad_first_person = \"off\"",
            "pad_chord = true",
        ] {
            assert_eq!(text.lines().filter(|l| *l == line).count(), 1, "{line}");
        }
        assert!(!text.contains("pad_chord = false"));
    }

    #[test]
    fn the_f10_menu_style_defaults_to_modern_and_keeps_classic_across_a_round_trip() {
        let def = LmbConfig::default();
        assert_eq!(def.ui.overlay_style, "modern");
        assert!(def.serialize().lines().any(|l| l == r#"overlay_style = "modern""#));
        for (raw, expected) in [
            ("modern", "modern"),
            ("quick", "modern"),
            ("v0.8", "modern"),
            ("", "modern"),
            ("bogus", "modern"),
            ("classic", "classic"),
            ("Classic", "classic"),
            ("legacy", "classic"),
            ("og", "classic"),
            ("v0.6.3", "classic"),
            ("full", "classic"),
        ] {
            let parsed = LmbConfig::parse(&format!("[ui]\noverlay_style = \"{raw}\"\n")).unwrap();
            assert_eq!(parsed.ui.overlay_style, expected, "{raw:?}");
            let text = parsed.serialize();
            let line = format!(r#"overlay_style = "{expected}""#);
            assert_eq!(text.lines().filter(|l| *l == line).count(), 1, "{raw:?}");
            assert_eq!(LmbConfig::parse(&text).unwrap().ui.overlay_style, expected, "{raw:?}");
        }
        let mut hand_set = LmbConfig::default();
        hand_set.ui.overlay_style = "Legacy".into();
        assert!(hand_set.serialize().lines().any(|l| l == r#"overlay_style = "classic""#));
    }

    #[test]
    fn pad_chord_is_on_unless_a_file_turns_it_off() {
        for absent in ["", "[ui]\n", "[ui]\noverlay_style = \"full\"\n"] {
            assert!(LmbConfig::parse(absent).unwrap().ui.pad_chord, "{absent:?}");
        }
        for off in [
            "[ui]\npad_chord = false\n",
            "[ui]\npad_chord = \"off\"\n",
            "[ui]\npad_chord = 0\n",
            "[ui]\noverlay_pad_chord = \"0\"\n",
            "[ui]\noverlay_pad_chord = 0\n",
            "[ui]\noverlay_pad_chord = \"off\"\n",
            "[ui]\noverlay_pad_chord = false\n",
        ] {
            let cfg = LmbConfig::parse(off).unwrap();
            assert!(!cfg.ui.pad_chord, "{off:?}");
            let out = cfg.serialize();
            assert_eq!(
                out.lines()
                    .filter(|l| l.contains("pad_chord"))
                    .collect::<Vec<_>>(),
                ["pad_chord = false"],
                "{off:?}"
            );
            assert_eq!(LmbConfig::parse(&out).unwrap(), cfg, "{off:?}");
        }
        let unreadable = LmbConfig::parse("[ui]\noverlay_pad_chord = \"maybe\"\n").unwrap();
        assert!(unreadable.ui.pad_chord);
        assert!(!unreadable.serialize().contains("overlay_pad_chord"));
    }

    #[test]
    fn rc1_display_and_graphics_round_trip() -> Result<()> {
        let default = LmbConfig::parse("[display]\n[graphics]\n[controls]")?;
        assert_eq!(default.display.hdr_brightness, 1.0);
        assert_eq!(default.display.hdr_brightness_override(), None);
        assert!(!default.serialize().contains("hdr_brightness"));
        assert_eq!(default.graphics.sharpen_mode, "cas");
        assert_eq!(default.controls.pad_first_person, "off");

        for (input, expected) in [
            ("0.1", 0.25),
            ("1", 1.0),
            ("1.234567", 1.234567),
            ("9", 4.0),
        ] {
            let cfg = LmbConfig::parse(&format!(
                "[display]\nhdr_brightness = {input}\n[graphics]\nsharpen_mode = 'CAS'\n[controls]\npad_first_person = 'stick_clicks'"
            ))?;
            assert_eq!(cfg.display.hdr_brightness, expected);
            assert_eq!(cfg.display.hdr_brightness_override(), Some(expected));
            assert_eq!(cfg.graphics.sharpen_mode, "cas");
            assert_eq!(cfg.controls.pad_first_person, "stick_clicks");
            assert_eq!(LmbConfig::parse(&cfg.serialize())?, cfg);
        }

        let invalid = LmbConfig::parse(
            "[display]\nhdr_brightness = 'NaN'\n[graphics]\nsharpen_mode = 'unknown'\n[controls]\npad_first_person = ''",
        )?;
        assert_eq!(invalid, default);
        Ok(())
    }

    #[test]
    fn controller_polish_keys_round_trip_with_unknown_keys() {
        let raw = "[controls]\n\
prompts = \"steam\"\n\
ds_touchpad_map = false\n\
first_person = true\n\
pad_first_person = \"steam_grip\"\n\
future_pad_flag = 7\n\
[ui]\n\
pad_chord = true\n\
future_ui_flag = \"keep\"\n";
        let cfg = LmbConfig::parse(raw).unwrap();
        assert_eq!(cfg.controls.prompts, "steam");
        assert!(!cfg.controls.ds_touchpad_map);
        assert!(cfg.controls.first_person);
        assert_eq!(cfg.controls.pad_first_person, "steam_grip");
        assert!(cfg.ui.pad_chord);
        let out = cfg.serialize();
        for line in [
            "prompts = \"steam\"",
            "ds_touchpad_map = false",
            "first_person = true",
            "pad_first_person = \"steam_grip\"",
            "future_pad_flag = 7",
            "pad_chord = true",
            "future_ui_flag = \"keep\"",
        ] {
            assert_eq!(out.lines().filter(|l| *l == line).count(), 1, "{line}");
        }
        assert_eq!(LmbConfig::parse(&out).unwrap(), cfg);
    }

    #[test]
    fn first_person_fov_defaults_to_the_games_own_and_keeps_only_60_to_120() {
        let cfg = LmbConfig::default();
        assert_eq!(cfg.controls.first_person_fov, 0);
        assert!(cfg.serialize().lines().any(|l| l == "first_person_fov = 0"));
        let read = |raw: &str| {
            LmbConfig::parse(&format!("[controls]\nfirst_person_fov = {raw}\n"))
                .unwrap()
                .controls
                .first_person_fov
        };
        for (raw, want) in [
            ("60", 60),
            ("95", 95),
            ("120", 120),
            ("\"90\"", 90),
            ("0", 0),
            ("59", 0),
            ("121", 0),
            ("-1", 0),
            ("\"wide\"", 0),
            ("true", 0),
        ] {
            assert_eq!(read(raw), want, "{raw}");
        }
        let mut cfg = LmbConfig::parse("[graphics.game]\nfirst_person_fov = 80\n").unwrap();
        assert!(!cfg.graphics.game.contains_key("first_person_fov"));
        assert_eq!(cfg.controls.first_person_fov, 0);
        cfg.controls.first_person_fov = 95;
        let out = cfg.serialize();
        assert!(out.lines().any(|l| l == "first_person_fov = 95"));
        assert_eq!(LmbConfig::parse(&out).unwrap(), cfg);
    }

    #[test]
    fn prompt_aliases_fold_to_the_engine_choices() {
        for (raw, want) in [
            ("Steam", "steam"),
            ("steamdeck", "steam"),
            ("sc", "steam"),
            ("PS5", "playstation"),
            ("keyboard", "keys"),
            ("", "auto"),
            ("xbox", "xbox"),
            ("future-pad", "future-pad"),
        ] {
            let cfg = LmbConfig::parse(&format!("[controls]\nprompts = \"{raw}\"\n")).unwrap();
            assert_eq!(cfg.controls.prompts, want, "{raw}");
        }
    }

    #[test]
    fn legacy_pad_chord_and_game_first_person_move_to_their_canonical_keys() {
        let legacy = LmbConfig::parse(
            "[graphics.game]\nfirst_person = \"on\"\n[ui]\noverlay_pad_chord = \"1\"\n",
        )
        .unwrap();
        assert!(legacy.ui.pad_chord && legacy.controls.first_person);
        assert!(!legacy.graphics.game.contains_key("first_person"));
        let out = legacy.serialize();
        assert!(out.contains("\npad_chord = true\n") && !out.contains("overlay_pad_chord"));
        assert_eq!(LmbConfig::parse(&out).unwrap(), legacy);

        let canonical_wins = LmbConfig::parse(
            "[graphics.game]\nfirst_person = on\n[controls]\nfirst_person = false\n\
[ui]\noverlay_pad_chord = 1\npad_chord = false\n",
        )
        .unwrap();
        assert!(!canonical_wins.ui.pad_chord && !canonical_wins.controls.first_person);
        let either_order =
            LmbConfig::parse("[ui]\npad_chord = true\noverlay_pad_chord = 0\n").unwrap();
        assert!(either_order.ui.pad_chord);
    }

    #[test]
    fn low_spec_preset_applies_8gb_16gb_recipe_and_round_trips() -> Result<()> {
        assert_eq!(
            LmbConfig::canonical_profile_name("Low Spec (8 GB / 16 GB RAM)"),
            Some("low-spec")
        );
        let mut cfg = LmbConfig::default();
        cfg.apply_profile("low-spec")?;
        assert_eq!(cfg.meta.profile, "low_spec_8gb");
        assert_eq!(cfg.meta.console, "series-s");
        assert_eq!(cfg.graphics.stream_budget, 3600);
        assert_eq!(cfg.graphics.upscaler, "dlss");
        assert_eq!(cfg.graphics.upscaler_mode, "quality");
        assert_eq!(cfg.graphics.rr_rt_blend, "off");
        assert_eq!(cfg.graphics.low_memory, "on");
        assert_eq!(cfg.graphics.ui_half, "default");
        assert_eq!(cfg.graphics.vram_limit, "85");
        assert!(!cfg.graphics.tree_tessellation_enabled);
        let reparsed = LmbConfig::from_document(larp_settings_core::toml::LmbDoc::parse(
            &cfg.document().to_toml(),
        ));
        assert_eq!(reparsed, cfg);
        Ok(())
    }

    #[test]
    fn resolutions_16_10_and_ultra_quality_round_trip_without_downgrade() {
        for res in ["1920x1200", "2560x1600"] {
            assert!(SUPPORTED_RESOLUTIONS.contains(&res), "{res}");
            let mut cfg = LmbConfig::default();
            cfg.set_resolution(res);
            cfg.graphics.upscaler_mode = "ultra-quality".into();
            let parsed = LmbConfig::parse(&cfg.serialize()).unwrap();
            assert_eq!(parsed.display.resolution, res);
            assert_eq!(parsed.graphics.upscaler_mode, "ultra-quality");
        }
        for alias in ["ultra-quality", "ultra_quality", "Ultra Quality"] {
            let parsed =
                LmbConfig::parse(&format!("[graphics]\nupscaler_mode = \"{alias}\"\n")).unwrap();
            assert_eq!(parsed.graphics.upscaler_mode, "ultra-quality", "{alias}");
        }
        for legacy in [
            "default", "auto", "off", "0", "on", "1", "true", "strip", "raw", "0.5",
        ] {
            let parsed =
                LmbConfig::parse(&format!("[graphics]\nrr_rt_blend = \"{legacy}\"\n")).unwrap();
            assert_eq!(parsed.graphics.rr_rt_blend, "off", "{legacy}");
            assert!(
                parsed.serialize().contains("rr_rt_blend = \"off\""),
                "{legacy}"
            );
        }
    }

    #[test]
    fn saved_half_resolution_ui_loads_as_default_and_off_stays_off() {
        for (saved, expected) in [
            ("half", "default"),
            ("Half", "default"),
            ("on", "default"),
            ("1", "default"),
            ("default", "default"),
            ("off", "off"),
            ("0", "off"),
        ] {
            let parsed = LmbConfig::parse(&format!("[graphics]\nui_half = \"{saved}\"\n")).unwrap();
            assert_eq!(parsed.graphics.ui_half, expected, "{saved}");
        }
        let half =
            larp_settings_core::registry::setting(larp_settings_core::registry::SettingId::UiHalf);
        assert!(!half.accepts("half"));
        assert!(half.accepts("default") && half.accepts("off"));
    }

    #[test]
    fn rr_rt_blend_defaults_off_and_overrides_include_commented_guide() {
        let mut cfg = LmbConfig::default();
        assert_eq!(cfg.graphics.rr_rt_blend, "off");
        let out = cfg.serialize();
        assert!(out.contains("rr_rt_blend = \"off\""));
        assert!(out.contains(
            "# RR FLICKER: texture bias defaults to the NVIDIA DLSS curve (auto). Uncomment for the softer Nyquist curve:\n# LARP_TEXTURE_BIAS = \"nyquist\"\n"
        ));
        assert!(!out.contains("# LARP_TEXTURE_BIAS = \"nvidia\""));
        assert!(out.contains("# LARP_DLSS_RR_PRESET = \"d\""));
        assert!(out.contains("# LARP_PREWARM_TIER = \"fast\""));
        assert_eq!(LmbConfig::parse(&out).unwrap(), cfg);

        for preset in PRESET_NAMES {
            cfg.graphics.rr_rt_blend = "on".into();
            cfg.apply_profile(preset).unwrap();
            assert_eq!(cfg.graphics.rr_rt_blend, "off", "{preset}");
        }

        cfg.overrides
            .insert("LARP_TEXTURE_BIAS".into(), "nvidia".into());
        let with_bias = cfg.serialize();
        assert!(with_bias.contains("LARP_TEXTURE_BIAS = \"nvidia\"\n"));
        assert!(!with_bias.contains("# LARP_TEXTURE_BIAS"));
        assert!(with_bias.contains("# LARP_DLSS_RR_PRESET = \"d\""));
        let parsed_with_bias = LmbConfig::parse(&with_bias).unwrap();
        assert_eq!(parsed_with_bias.overrides, cfg.overrides);
        assert_eq!(parsed_with_bias.graphics.rr_rt_blend, "off");
        let reloaded = LmbConfig::from_document(larp_settings_core::toml::LmbDoc::parse(
            &cfg.document().to_toml(),
        ));
        assert_eq!(reloaded.document(), cfg.document());
    }

    #[test]
    fn mods_section_defaults_omission_and_round_trip() -> Result<()> {
        let def = LmbConfig::default();
        assert!(!def.mods.clean_launch);
        assert!(def.mods.vise_auto_disable_mnk);
        assert!(def.mods.auto_backup_saves);
        assert!(def.mods.vise_release_url.is_empty());
        assert_eq!(def.mods.last_vise_check_epoch, 0);
        let default_toml = def.serialize();
        assert!(!default_toml.contains("[mods]"));
        assert_eq!(LmbConfig::parse(&default_toml)?, def);

        let mut custom = def.clone();
        custom.mods.clean_launch = true;
        custom.mods.vise_auto_disable_mnk = false;
        custom.mods.auto_backup_saves = false;
        custom.mods.vise_release_url = "https://example.test/vise/latest".into();
        custom.mods.last_vise_check_epoch = 1_766_000_000;
        let toml = custom.serialize();
        assert!(toml.contains("[mods]"));
        assert!(toml.contains("clean_launch = true"));
        assert!(toml.contains("vise_auto_disable_mnk = false"));
        assert!(toml.contains("auto_backup_saves = false"));
        assert!(toml.contains("last_vise_check_epoch = 1766000000"));
        assert_eq!(LmbConfig::parse(&toml)?, custom);

        let with_unknown = LmbConfig::parse(
            r#"[mods]
clean_launch = on
future_mod_flag = "keep"
"#,
        )?;
        assert!(with_unknown.mods.clean_launch);
        assert!(with_unknown.mods.vise_auto_disable_mnk);
        assert!(with_unknown.mods.auto_backup_saves);
        let rt = with_unknown.serialize();
        assert!(rt.contains(r#"future_mod_flag = "keep""#));
        assert_eq!(LmbConfig::parse(&rt)?, with_unknown);
        Ok(())
    }

    #[test]
    fn achievements_section_defaults_omission_and_round_trip() -> Result<()> {
        let def = LmbConfig::default();
        assert!(def.achievements.enabled);
        assert_eq!(def.achievements.toasts, "auto");
        assert!(def.achievements.sound);
        assert_eq!(def.achievements.volume, 50);
        assert_eq!(def.achievements.position, "top_center");
        assert!(def.achievements.hide_secrets);
        assert!(!def.achievements.progress_toasts);

        let default_toml = def.serialize();
        assert!(!default_toml.contains("[achievements]"));
        assert_eq!(LmbConfig::parse(&default_toml)?, def);

        let mut custom = def.clone();
        custom.achievements.enabled = false;
        custom.achievements.toasts = "on".into();
        custom.achievements.sound = false;
        custom.achievements.volume = 85;
        custom.achievements.position = "bottom_right".into();
        custom.achievements.hide_secrets = false;
        custom.achievements.progress_toasts = true;
        let toml = custom.serialize();
        assert!(toml.contains("[achievements]"));
        assert!(toml.contains("enabled = false"));
        assert!(toml.contains(r#"toasts = "on""#));
        assert!(toml.contains("sound = false"));
        assert!(toml.contains("volume = 85"));
        assert!(toml.contains(r#"position = "bottom_right""#));
        assert!(toml.contains("hide_secrets = false"));
        assert!(toml.contains("progress_toasts = true"));
        assert_eq!(LmbConfig::parse(&toml)?, custom);

        let normalized = LmbConfig::parse(
            r#"[achievements]
enabled = 1
toasts = "OFF"
sound = off
volume = 140
position = "bottom-center"
hide_secrets = 0
progress_toasts = on
future_ach_flag = "keep"
"#,
        )?;
        assert!(normalized.achievements.enabled);
        assert_eq!(normalized.achievements.toasts, "off");
        assert!(!normalized.achievements.sound);
        assert_eq!(normalized.achievements.volume, 100);
        assert_eq!(normalized.achievements.position, "bottom_center");
        assert!(!normalized.achievements.hide_secrets);
        assert!(normalized.achievements.progress_toasts);
        let rt = normalized.serialize();
        assert!(rt.contains(r#"future_ach_flag = "keep""#));
        assert_eq!(LmbConfig::parse(&rt)?, normalized);

        // Unified toast alias parity with engine (`auto` | `on`/`always`/`yes`/`force`/`true`/`1` | `off`/`never`/`no`/`false`/`0`).
        for (raw, expected) in [
            ("auto", "auto"),
            ("AUTO", "auto"),
            ("on", "on"),
            ("always", "on"),
            ("ALWAYS", "on"),
            ("yes", "on"),
            ("force", "on"),
            ("true", "on"),
            ("1", "on"),
            ("off", "off"),
            ("never", "off"),
            ("NEVER", "off"),
            ("no", "off"),
            ("false", "off"),
            ("0", "off"),
        ] {
            let parsed = LmbConfig::parse(&format!("[achievements]\ntoasts = \"{raw}\"\n"))?;
            assert_eq!(parsed.achievements.toasts, expected, "alias {raw}");
        }
        Ok(())
    }

    #[test]
    fn retired_skodar_frame_generator_migrates_to_dlss_on_parse() -> Result<()> {
        let cfg = LmbConfig::parse("[graphics]\nframe_generator = \"skodar\"\n")?;
        assert_eq!(cfg.graphics.frame_generator, "dlss");
        let upper = LmbConfig::parse("[graphics]\nframe_generator = \"Skodar\"\n")?;
        assert_eq!(upper.graphics.frame_generator, "dlss");
        Ok(())
    }

    #[test]
    fn updates_section_defaults_omission_sync_and_round_trip() -> Result<()> {
        let def = LmbConfig::default();
        assert!(def.updates.check_on_startup);
        assert!(def.ui.check_updates);
        assert_eq!(def.updates.channel, "auto");
        assert!(def.updates.skipped_version.is_empty());

        let default_toml = def.serialize();
        assert!(!default_toml.contains("[updates]"));
        assert_eq!(LmbConfig::parse(&default_toml)?, def);

        let mut custom = def.clone();
        custom.ui.check_updates = false;
        custom.updates.check_on_startup = false;
        custom.updates.channel = "experimental".into();
        custom.updates.skipped_version = "v0.7.1".into();
        let toml = custom.serialize();
        assert!(toml.contains("[updates]"));
        assert!(toml.contains("check_on_startup = false"));
        assert!(toml.contains(r#"channel = "experimental""#));
        assert!(toml.contains(r#"skipped_version = "v0.7.1""#));
        assert_eq!(LmbConfig::parse(&toml)?, custom);

        let legacy_off = LmbConfig::parse("[ui]\ncheck_updates = false\n")?;
        assert!(!legacy_off.ui.check_updates);
        assert!(!legacy_off.updates.check_on_startup);

        let updates_only = LmbConfig::parse(
            "[updates]\ncheck_on_startup = false\nchannel = \"preview\"\nskipped_version = \" v0.7.2 \"\nfuture_flag = true\n",
        )?;
        assert!(!updates_only.updates.check_on_startup);
        assert!(!updates_only.ui.check_updates);
        assert_eq!(updates_only.updates.channel, "experimental");
        assert_eq!(updates_only.updates.skipped_version, "v0.7.2");
        let rt = updates_only.serialize();
        assert!(rt.contains("future_flag = true"));
        assert_eq!(LmbConfig::parse(&rt)?, updates_only);
        Ok(())
    }

    #[test]
    fn hdr_defaults_match_engine_vanilla_edid_peak_and_203_paper_white() -> Result<()> {
        let def = LmbConfig::default();
        assert_eq!(def.display.hdr_tonemap, "vanilla");
        assert_eq!(def.display.hdr_peak_nits, 0);
        assert_eq!(def.display.hdr_paper_white, 203);

        let serialized = def.serialize();
        assert!(serialized.contains(r#"hdr_tonemap = "vanilla""#));
        assert!(serialized.contains("hdr_peak_nits = 0"));
        assert!(serialized.contains("hdr_paper_white = 203"));

        let parsed = LmbConfig::parse(&serialized)?;
        assert_eq!(parsed.display.hdr_tonemap, "vanilla");
        assert_eq!(parsed.display.hdr_peak_nits, 0);
        assert_eq!(parsed.display.hdr_paper_white, 203);
        assert_eq!(parsed, def);
        Ok(())
    }

    #[test]
    fn perf_overlay_aliases_and_panel_corner_normalize_on_parse() {
        for (raw, expected) in [
            ("off", "off"),
            ("0", "off"),
            (" OFF ", "off"),
            ("mini", "mini"),
            ("small", "mini"),
            ("compact", "mini"),
            (" Compact ", "mini"),
            ("medium", "medium"),
            ("expanded", "medium"),
            ("detail", "medium"),
            ("detailed", "medium"),
            ("full", "medium"),
            ("1", "medium"),
            (" DETAILED ", "medium"),
        ] {
            let parsed = LmbConfig::parse(&format!("[ui]\nperf_overlay = \"{raw}\"\n")).unwrap();
            assert_eq!(parsed.ui.perf_overlay, expected, "{raw:?}");
        }
        for (raw, expected) in [
            ("top-left", "top-left"),
            ("left", "top-left"),
            ("TOP-RIGHT", "top-right"),
            ("right", "top-right"),
            ("bottom-left", "bottom-left"),
            ("bottom-right", "bottom-right"),
        ] {
            let parsed = LmbConfig::parse(&format!("[ui]\npanel_corner = \"{raw}\"\n")).unwrap();
            assert_eq!(parsed.ui.panel_corner, expected, "{raw:?}");
        }
    }

    #[test]
    fn sync_interval_overlay_schema_hdr_and_dualsense_gain_round_trip() {
        let def = LmbConfig::default();
        assert_eq!(def.display.sync_interval, 0);
        assert_eq!(def.ui.perf_overlay_style, "modern");
        assert_eq!(def.ui.panel_corner, "top-right");
        assert!(def.ui.shader_toast);

        // User-edited [graphics.game] sync_interval = "2" is adopted into [display] and preserved across presets.
        let mut parsed = LmbConfig::parse(
            "[graphics.game]\nsync_interval = \"2\"\n[display]\nhdr_tonemap = \"renodx\"\nhdr_paper_white = 203\n[controls]\nds_speaker = false\nds_speaker_gain = 12\n[ui]\nperf_overlay_style = \"v0.6.3\"\npanel_corner = \"top-center\"\nshader_toast = false\n",
        )
        .unwrap();
        assert_eq!(parsed.display.sync_interval, 2);
        assert!(!parsed.graphics.game.contains_key("sync_interval"));
        assert_eq!(parsed.display.hdr_tonemap, "renodx");
        assert_eq!(parsed.display.hdr_paper_white, 203);
        assert!(!parsed.controls.ds_speaker);
        assert_eq!(parsed.controls.ds_speaker_gain, 12);
        assert_eq!(parsed.ui.perf_overlay_style, "classic");
        assert_eq!(parsed.ui.panel_corner, "top-center");
        assert!(!parsed.ui.shader_toast);

        // Switching presets must NOT wipe [display] sync_interval.
        parsed.apply_profile("high-end").unwrap();
        assert_eq!(parsed.display.sync_interval, 2);

        let serialized = parsed.serialize();
        assert!(serialized.contains("sync_interval = 2"));
        assert!(serialized.contains(r#"perf_overlay_style = "classic""#));
        assert!(serialized.contains(r#"panel_corner = "top-center""#));
        assert!(serialized.contains("shader_toast = false"));
        let again = LmbConfig::from_document(larp_settings_core::toml::LmbDoc::parse(
            &parsed.document().to_toml(),
        ));
        assert_eq!(again, parsed);
        let legacy_again = LmbConfig::parse(&serialized).unwrap();
        assert_eq!(legacy_again.display, parsed.display);
        assert_eq!(legacy_again.ui, parsed.ui);
    }
}
