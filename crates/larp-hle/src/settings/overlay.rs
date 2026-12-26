use std::collections::BTreeMap;

use larp_game::settings::When;
use larp_ingame_ui::settings::value;
use larp_ingame_ui::{BundleNotice, DisplayInfo, HostError, OverlayHost, SettingId, Settings, ToastKind, When as Takes};

use larp_ingame_ui::host::LockReason;
use larp_ingame_ui::Canon;
use larp_settings_core::presets::{self as templates, BUILTIN_PRESETS, Preset as Template};
use larp_settings_core::registry::{Backend, BlockKind, Kind, RAW_BLOCK_REGISTRY, REGISTRY, RawBlockDef, SettingDef};
use larp_settings_core::toml::{self as core, LmbDoc};

use super::lmb_config::{self, LmbDocument};
use super::{Opt, Pick, State, extra, state, store};

#[cfg(test)]
mod contract;

enum Link {
    Opt { key: &'static str, picks: &'static [&'static str] },
    Kept { key: &'static str, var: Option<&'static str>, values: &'static [&'static str], takes: Takes },
    Start { key: &'static str, picks: &'static [&'static str] },
    Upscaler,
    RayReconstruction,
    MotionBlur,
    KbmEnabled,
    KeyboardDriving,
    Achievements,
    Canon,
    Latency,
    Session,
    Template,
}

const REFLEX: &str = "reflex";
const REFLEX_PICKS: [&str; 3] = ["off", "on", "boost"];
const FRAME_WARP_CHOICE: u16 = 3;
const LATENCY_TOKENS: [&str; 4] = ["off", "reflex", "reflex_boost", "frame_warp"];

const UPSCALERS: [&str; 6] = ["dlss", "fsr", "xess", "off", "dlss-rr", "dittosr"];
const DLSS: &str = "dlss";
const DLSS_RR: &str = "dlss-rr";
const UPSCALER: &str = "upscaler";
const PAD_CHORD: &str = "overlay_pad_chord";
const DLSS_PRESET: &str = "dlss_preset";
const RT_ULTRA: &str = "rt_ultra";
const MOTION_BLUR: &str = "motion_blur";
const MOTION_BLUR_SCALE: &str = "motion_blur_scale";
const BLUR_STEPS: [&str; 7] = ["off", "0.25", "0.5", "0.75", "1", "1.5", "2"];
const FIRST_PERSON_FOV_PICKS: [&str; 62] = ["", "60", "61", "62", "63", "64", "65", "66", "67", "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "80", "81", "82", "83", "84", "85", "86", "87", "88", "89", "90", "91", "92", "93", "94", "95", "96", "97", "98", "99", "100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "110", "111", "112", "113", "114", "115", "116", "117", "118", "119", "120"];
const HDR_BRIGHTNESS: &str = "hdr_brightness";
pub(super) const HDR_BRIGHTNESS_STEPS: [&str; 35] = [
    "0.50", "0.55", "0.60", "0.65", "0.70", "0.75", "0.80", "0.85", "0.90", "0.95", "1.00", "1.05", "1.10", "1.15", "1.20",
    "1.25", "1.30", "1.35", "1.40", "1.45", "1.50", "1.55", "1.60", "1.65", "1.70", "1.75", "1.80", "1.85", "1.90", "1.95",
    "2.00", "0.25", "2.50", "3.00", "4.00",
];
const SHARPEN_MODES: [&str; 2] = ["nis", "cas"];

fn link(id: SettingId) -> Link {
    match id {
        SettingId::Upscaler => Link::Upscaler,
        SettingId::RayReconstruction => Link::RayReconstruction,
        SettingId::DlssPreset => Link::Kept {
            key: DLSS_PRESET,
            var: Some("LARP_DLSS_PRESET"),
            values: &["", "j", "k", "l", "m"],
            takes: Takes::Reset,
        },
        SettingId::RrMode => Link::Opt {
            key: "rr_mode",
            picks: &["", "native", "quality", "balanced", "performance", "ultra performance"],
        },
        SettingId::UpscaleQuality => {
            Link::Opt { key: "upscaler_mode", picks: &["performance", "balanced", "quality", "ultra quality", "native", "ultra performance"] }
        }
        SettingId::FrameGen => {
            Link::Opt { key: "frame_generation", picks: &["off", "2x", "3x", "4x", "5x", "6x"] }
        }
        SettingId::FgCamera if lmb_config::active_path().is_some() => Link::Canon,
        SettingId::FgCamera => Link::Kept {
            key: "fg_camera",
            var: Some("LARP_FG_CAMERA"),
            values: &["projection", "real"],
            takes: Takes::Now,
        },
        SettingId::StreamlineFg if lmb_config::active_path().is_some() => Link::Canon,
        SettingId::StreamlineFg => Link::Kept {
            key: "fg_backend",
            var: Some("LARP_FG_BACKEND"),
            values: &["", "off", "streamline", "ngx", "fsr", "xess", "mvfg"],
            takes: Takes::Start,
        },
        SettingId::Reflex => Link::Latency,
        SettingId::Refresh => Link::Opt { key: "frame_rate", picks: &["unlimited", "30", "40", "60", "120", "240"] },
        SettingId::TextureDetail => {
            Link::Opt { key: "texture_detail", picks: &["full", "1 level down", "2 levels down"] }
        }
        SettingId::MotionBlur => Link::MotionBlur,
        SettingId::HdrPeak => Link::Opt {
            key: "hdr_peak_nits",
            picks: &[
                "400", "500", "600", "700", "800", "900", "1000", "1100", "1200", "1300", "1400", "1500",
                "1600", "1700", "1800", "1900", "2000", "2100", "2200", "2300", "2400", "2500", "2600", "2700",
                "2800", "2900", "3000", "3100", "3200", "3300", "3400", "3500", "3600", "3700", "3800", "3900",
                "4000", "4100", "4200", "4300", "4400", "4500", "4600", "4700", "4800", "4900", "5000", "5100",
                "5200", "5300", "5400", "5500", "5600", "5700", "5800", "5900", "6000", "6100", "6200", "6300",
                "6400", "6500", "6600", "6700", "6800", "6900", "7000", "7100", "7200", "7300", "7400", "7500",
                "7600", "7700", "7800", "7900", "8000", "8100", "8200", "8300", "8400", "8500", "8600", "8700",
                "8800", "8900", "9000", "9100", "9200", "9300", "9400", "9500", "9600", "9700", "9800", "9900",
                "10000", HDR_PEAK_DISPLAY,
            ],
        },
        SettingId::Sharpening => Link::Opt {
            key: "upscaler_sharpening",
            picks: &["off", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1"],
        },
        SettingId::RtQuality => {
            Link::Kept { key: RT_ULTRA, var: Some("LARP_RT_ULTRA"), values: &["", "crisp", "max", "auto", "raw", "rr"], takes: Takes::Reset }
        }
        SettingId::Hdr => Link::Kept { key: "hdr", var: Some("LARP_HDR"), values: &["", "1"], takes: Takes::Start },
        SettingId::Prompts => Link::Kept {
            key: "prompts",
            var: Some("LARP_PROMPTS"),
            values: &["", "xbox", "playstation", "keys", "steam"],
            takes: Takes::Now,
        },
        SettingId::PerfHud => {
            Link::Kept { key: "overlay_hud", var: None, values: &["off", "compact", "expanded"], takes: Takes::Now }
        }
        SettingId::ReduceMotion => {
            Link::Kept { key: "overlay_reduce_motion", var: None, values: &["", "1"], takes: Takes::Now }
        }
        SettingId::BootHint => Link::Kept { key: "overlay_hint", var: Some("LARP_OVERLAY_HINT"), values: &["0", ""], takes: Takes::Now },
        SettingId::PadChord => Link::Kept {
            key: PAD_CHORD,
            var: Some("LARP_OVERLAY_PAD_CHORD"),
            values: &["0", "1"],
            takes: Takes::Now,
        },
        SettingId::FrameWarp => Link::Kept {
            key: "frame_warp",
            var: Some("LARP_FRAME_WARP"),
            values: &["", "on"],
            takes: Takes::Start,
        },
        SettingId::DlssNr => Link::Kept {
            key: "dlss_nr",
            var: Some("LARP_DLSS_NR"),
            values: &["", "1"],
            takes: Takes::Start,
        },
        SettingId::HdrPaperWhite => Link::Opt {
            key: "hdr_game_nits",
            picks: &["80", "100", "120", "150", "180", "200", "203", "220", "250", "300", "350", "400", "450", "500"],
        },
        SettingId::KbmEnabled => Link::KbmEnabled,
        SettingId::KeyboardDriving => Link::KeyboardDriving,
        SettingId::HeatHaze => Link::Kept { key: "heatwave", var: None, values: &["0", "1"], takes: Takes::Now },
        SettingId::DepthOfField => Link::Kept { key: "depth_of_field", var: Some("LARP_DOF"), values: &["off", "on"], takes: Takes::Now },
        SettingId::Vignette => Link::Kept { key: "vignette", var: Some("LARP_VIGNETTE"), values: &["0", "1"], takes: Takes::Start },
        SettingId::Resolution => Link::Opt {
            key: "resolution",
            picks: &["", "5120x2160", "3840x2160", "5120x1440", "3840x1600", "3440x1440", "2560x1600", "2560x1440", "2560x1080", "1920x1200", "1920x1080", "1664x936", "1280x720"],
        },
        SettingId::Vsync => Link::Kept { key: "vsync", var: Some("LARP_VSYNC"), values: &["0", "1"], takes: Takes::Now },
        SettingId::RtGiUltra => Link::Kept { key: "rt_gi_ultra", var: Some("LARP_RT_GI_ULTRA"), values: &["0", "1"], takes: Takes::Reset },
        SettingId::ControlPreset => Link::Kept { key: "preset", var: None, values: &["default", "vodka", "classic", "custom"], takes: Takes::Now },
        SettingId::FirstPerson => Link::Opt { key: "first_person", picks: &["off", "on"] },
        SettingId::TouchpadMap => Link::Kept { key: "ds_touchpad_map", var: Some("LARP_DS_TOUCHPAD_MAP"), values: &["0", "1"], takes: Takes::Now },
        SettingId::PadFirstPerson => Link::Kept {
            key: "pad_first_person", var: Some("LARP_PAD_FIRST_PERSON"), values: &["off", "square_dpad_down", "stick_clicks", "steam_grip"], takes: Takes::Now,
        },
        SettingId::WindowMode => Link::Kept {
            key: "display_mode", var: Some("LARP_DISPLAY_MODE"), values: &["borderless", "fullscreen", "windowed"], takes: Takes::Now,
        },
        SettingId::HdrBrightness => Link::Kept {
            key: HDR_BRIGHTNESS, var: Some("LARP_HDR_BRIGHTNESS"), values: &HDR_BRIGHTNESS_STEPS, takes: Takes::Now,
        },
        SettingId::SharpenMode => Link::Kept {
            key: "sharpen_mode", var: Some("LARP_SHARPEN_MODE"), values: &SHARPEN_MODES, takes: Takes::Now,
        },
        SettingId::DsTriggers => Link::Kept { key: "ds_triggers", var: Some("LARP_DS_TRIGGERS"), values: &["0", "1"], takes: Takes::Now },
        SettingId::DsHaptics => Link::Kept { key: "ds_haptics", var: Some("LARP_DS_HAPTICS"), values: &["0", "1"], takes: Takes::Now },
        SettingId::DsPs5Feel => Link::Kept {
            key: "ds_ps5_feel", var: Some("LARP_DS_PS5_FEEL"), values: &["auto", "on", "off"], takes: Takes::Start,
        },
        SettingId::Achievements => Link::Achievements,
        SettingId::AimVignette => Link::Kept { key: "aim_vignette", var: Some("LARP_AIM_VIGNETTE"), values: &["0", "1"], takes: Takes::Start },
        SettingId::PerfOverlayStyle => Link::Kept {
            key: "perf_overlay_style", var: Some("LARP_PERF_OVERLAY_STYLE"), values: &["modern", "classic"], takes: Takes::Now,
        },
        SettingId::OverlayStyle => Link::Kept {
            key: "overlay_style", var: Some("LARP_OVERLAY_STYLE"), values: &["modern", "classic"], takes: Takes::Now,
        },
        SettingId::PerfCorner => Link::Kept {
            key: "panel_corner", var: Some("LARP_PANEL_CORNER"), values: &["top-right", "top-center", "top-left", "bottom-right", "bottom-left"], takes: Takes::Now,
        },
        SettingId::ShaderToast => Link::Kept {
            key: "shader_toast", var: Some("LARP_SHADER_TOAST"), values: &["0", "1"], takes: Takes::Now,
        },
        SettingId::WeatherFix => Link::Kept { key: "weather_fix", var: Some("LARP_WEATHER_FIX"), values: &["0", "1"], takes: Takes::Start },
        SettingId::RainFix => Link::Kept { key: "rain_fix", var: Some("LARP_RAIN_FIX"), values: &["0", "1"], takes: Takes::Now },
        SettingId::FirstPersonFov => Link::Opt { key: "first_person_fov", picks: &FIRST_PERSON_FOV_PICKS },
        SettingId::LookSensitivity => {
            Link::Start { key: "sensitivity", picks: &["0.25", "0.5", "0.75", "1", "1.25", "1.5", "2", "3"] }
        }
        SettingId::InvertY => Link::Start { key: "invert_y", picks: &["0", "1"] },
        SettingId::WheelInvert => Link::Start { key: "wheel_invert", picks: &["0", "1"] },
        SettingId::VehicleAutoCenter => Link::Start { key: "vehicle_auto_center", picks: &["1", "auto", "0"] },
        SettingId::MixedInput => Link::Start { key: "mixed_input", picks: &["off", "on"] },
        SettingId::SunShadowSharpness => Link::Opt {
            key: "sun_shadow_sharpness",
            picks: &["100", "150", "200", "300", "400", "500", "700", "1000", "2000"],
        },
        SettingId::TextureBias => Link::Opt { key: "texture_bias", picks: &["auto", "0", "0.25", "0.5", "0.75", "1", "1.25", "1.5", "2"] },
        SettingId::CardBudget if lmb_config::active_path().is_some() => Link::Canon,
        SettingId::CardBudget => Link::Start { key: "card_budget", picks: &["", "4096", "6144", "8192", "10240", "12288"] },
        SettingId::ScalingMode => Link::Opt { key: "scaling_mode", picks: &["", "1/1", "1/2", "2/3", "3/4", "4/5", "5/6", "7/8", "9/10", "11/12", "14/15", "29/30"] },
        SettingId::Taa => Link::Opt { key: "taa", picks: &["", "0", "1", "2"] },
        SettingId::Gamma => Link::Opt { key: "gamma", picks: &["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30"] },
        SettingId::StreamBudget if lmb_config::active_path().is_some() => Link::Canon,
        SettingId::StreamBudget => Link::Start { key: "stream_budget", picks: &["", "2000", "3000", "4000", "5000", "6000"] },
        SettingId::MotionBlurLimit => Link::Opt { key: "motion_blur_limit", picks: &["4", "8", "12", "16", "24", "32"] },
        SettingId::SyncInterval => Link::Opt { key: "sync_interval", picks: &["", "1", "2", "3", "4"] },
        SettingId::HdrTonemap => Link::Opt { key: "hdr_tonemap", picks: &["game", "off", "renodrt", "renodx", "psychov", "aces", "dice", "reinhard"] },
        SettingId::MfgUnlocker => Link::Start { key: "mfg_unlocker", picks: &["auto", "0"] },
        SettingId::ViewDistance
        | SettingId::SoftShadows
        | SettingId::LodScale
        | SettingId::Aniso16
        | SettingId::HairTileShadows
        | SettingId::TreeTessellation
        | SettingId::DirectionalShadowQuality
        | SettingId::LocalShadowQuality
        | SettingId::VolumetricsQuality
        | SettingId::ReflectionQuality
        | SettingId::WaterQuality
        | SettingId::FramePacing
        | SettingId::NoTearing
        | SettingId::BackgroundFps
        | SettingId::HdrAuto
        | SettingId::DsHapticsGain
        | SettingId::DsTriggerStrength
        | SettingId::DsTriggerRumble
        | SettingId::DsSpeaker
        | SettingId::DsSpeakerGain
        | SettingId::DsPoliceRadio
        | SettingId::DsLightbar
        | SettingId::HudSpecs
        | SettingId::DlssNrIntensity
        | SettingId::DlssNrStructure
        | SettingId::DlssNrTone
        | SettingId::DlssNrSkin
        | SettingId::DlssNrBuild
        | SettingId::FrameWarpWithFg
        | SettingId::WaterDisturberOrder
        | SettingId::LegacyAudioClamp => Link::Canon,
        SettingId::GraphicsPreset => Link::Template,
        SettingId::RawTweaks => Link::Session,
        SettingId::RawAmbientLightingQuality
        | SettingId::RawDesiredFps
        | SettingId::RawGlobalIlluminationQuality
        | SettingId::RawGraphicsQualityPreset
        | SettingId::RawLightingQuality
        | SettingId::RawMirrorQuality
        | SettingId::RawParticleQuality
        | SettingId::RawSubsurfaceScatterQuality
        | SettingId::RawTessellation
        | SettingId::RawTextureQuality
        | SettingId::RawAsyncComputeEnabled
        | SettingId::RawAlphaTransmission
        | SettingId::RawBvhQuality
        | SettingId::RawDamageModelsEnabled
        | SettingId::RawDecalQuality
        | SettingId::RawDecorationResolutionShift
        | SettingId::RawDeepsurfaceQuality
        | SettingId::RawDirectionalScreenSpaceShadowQuality
        | SettingId::RawFurDisplayQuality
        | SettingId::RawGrassLod
        | SettingId::RawHairGpuMemoryBudget
        | SettingId::RawHairSimulationQuality
        | SettingId::RawTexLodScaleGlobal
        | SettingId::RawTexLodScaleMatHigh
        | SettingId::RawTexLodScaleMatMed
        | SettingId::RawTexLodScaleMatLow
        | SettingId::RawTexLodScaleBuildings
        | SettingId::RawTexLodScaleObjects
        | SettingId::RawTexLodScaleHd
        | SettingId::RawTexLodScaleOrphanHd
        | SettingId::RawTexLodScaleLod
        | SettingId::RawTexLodScaleSlod1
        | SettingId::RawTexLodScaleSlod2
        | SettingId::RawTexLodScaleSlod3
        | SettingId::RawTexLodScaleSlod4
        | SettingId::RawSmallCullThreshold
        | SettingId::RawMaxTexUpgradesPerFrame
        | SettingId::RawTextureStreamingQuality
        | SettingId::RawLensFlaresScreenResDivExponent
        | SettingId::RawParticleLightingQuality
        | SettingId::RawPedMaxTextureQuality
        | SettingId::RawPedPropMaxTextureQuality
        | SettingId::RawPomQuality
        | SettingId::RawRtDirectionalShadows
        | SettingId::RawRtLocalShadows
        | SettingId::RawRtLodLightShadows
        | SettingId::RawRtDynamicShadows
        | SettingId::RawShadowAlphaShadowQuality
        | SettingId::RawShadowAlphaTintedShadows
        | SettingId::RawShadowGrassShadows
        | SettingId::RawShadowLongShadows
        | SettingId::RawShadowParticleShadows
        | SettingId::RawSharpenIntensity
        | SettingId::RawSsroSampleCount
        | SettingId::RawTransferQueuesEnabled
        | SettingId::RawTreeQuality
        | SettingId::RawImposterQuality
        | SettingId::RawVehicleLodBias
        | SettingId::RawVehicleMaxTextureQuality
        | SettingId::RawVehicleHdCount
        | SettingId::RawVolumetricsLightingQuality
        | SettingId::RawVolumetricsRaymarchQuality
        | SettingId::RawVolumetricsRaymarchResolutionUnclamped
        | SettingId::RawWaterLightingQuality
        | SettingId::RawWaterReflectionResX
        | SettingId::RawWaterReflectionResY
        | SettingId::RawWaterReflectionSsr
        | SettingId::RawWaterSimulationQuality
        | SettingId::RawWaterSurfaceWaveSimQuality
        | SettingId::RawWaterTessellationQuality
        | SettingId::RawWeaponMaxTextureQuality
        | SettingId::RawWorldHeightShadowQuality
        | SettingId::RawMapMsaa
        | SettingId::RawVrsEnabled
        | SettingId::RawTimecycleQuality
        | SettingId::PathTracing
        | SettingId::StandaloneRtao
        | SettingId::RtDistantFull => Link::Canon,
        SettingId::RawManualMipBias => Link::Opt {
            key: "manual_mip_bias",
            picks: SettingId::RawManualMipBias.canon().unwrap().tokens,
        },
        SettingId::RrPreset
        | SettingId::Exposure
        | SettingId::HudPlacement
        | SettingId::HudScale
        | SettingId::VramLimit
        | SettingId::NvapiCvv
        | SettingId::Language
        | SettingId::HdrExposure
        | SettingId::HdrHighlights
        | SettingId::HdrShadows
        | SettingId::HdrContrast
        | SettingId::HdrSaturation
        | SettingId::HdrHighlightSaturation
        | SettingId::HdrBlowout
        | SettingId::HdrBlackFloor
        | SettingId::HdrVignette
        | SettingId::HdrDither
        | SettingId::HdrHueCorrection
        | SettingId::HdrGradeStrength
        | SettingId::HdrWhiteClip
        | SettingId::HdrGammaCorrection
        | SettingId::HdrHueProcessor
        | SettingId::HdrPerChannel
        | SettingId::HdrBlowoutRestoration
        | SettingId::HdrSaturationCorrection
        | SettingId::HdrGradeHueCorrection
        | SettingId::HdrRenodxUpgrade => Link::Opt {
            key: id.game_key().expect("game setting key"),
            picks: id.spec().options,
        },
        SettingId::MotionBlurScale => Link::Opt {
            key: MOTION_BLUR_SCALE,
            picks: &["0.25", "0.5", "0.75", "1", "1.5", "2"],
        },
    }
}

fn takes(when: When) -> Takes {
    match when {
        When::Now => Takes::Now,
        When::Reset => Takes::Reset,
        When::Start(_) => Takes::Start,
    }
}

pub(super) fn opt(s: &State, key: &str) -> Result<usize, HostError> {
    s.opts.iter().position(|o| o.def.key == key).ok_or(HostError::Unavailable)
}

fn pick_of(s: &State, o: usize, text: Option<&str>) -> Result<Pick, HostError> {
    match text {
        None => Ok(None),
        Some(t) => s.opts[o].def.choices.iter().position(|c| c.text == t).map(Some).ok_or(HostError::Unavailable),
    }
}

pub(super) fn chosen(o: &Opt) -> Option<&str> {
    match &o.env {
        Some((text, number)) => o.def.choices.iter().find(|c| c.value == *number).map_or(Some(text.trim()), |c| Some(c.text)),
        None => o.wanted.map(|i| o.def.choices[i].text),
    }
}

pub(super) fn effective(o: &Opt) -> Option<&str> {
    if o.def.key == "frame_rate"
        && chosen(o).is_none()
        && let Some(cap) = o.launch_value
    {
        return o.def.choices.iter().find(|c| c.text != "unlimited" && c.value == cap).map(|c| c.text);
    }
    chosen(o)
        .or_else(|| o.title.and_then(|v| o.def.choices.iter().find(|c| c.value == v)).map(|c| c.text))
        .or_else(|| o.def.target.layer_default())
}

pub(super) fn set_pick(s: &mut State, o: usize, text: Option<&str>) -> Result<Takes, HostError> {
    if store::opt_lock(s, o).is_some() {
        return Err(HostError::Rejected);
    }
    let pick = pick_of(s, o, text)?;
    if s.opts[o].env.is_none() && s.opts[o].wanted == pick {
        return Ok(takes(s.opts[o].when(s.live)));
    }
    Ok(takes(store::apply_pick(s, o, pick)))
}

fn upscaler_text(_s: &State, v: u16) -> Result<&'static str, HostError> {
    match UPSCALERS.get(usize::from(v)) {
        Some(t) => Ok(*t),
        None => Err(HostError::Rejected),
    }
}

pub(super) fn rr_text(s: &State, v: u16) -> Result<Option<&'static str>, HostError> {
    let o = opt(s, UPSCALER)?;
    let now = chosen(&s.opts[o]);
    let dlss = matches!(now, Some(DLSS | DLSS_RR));
    match (v, now) {
        (value::OFF, Some(DLSS_RR)) => Ok(Some(DLSS)),
        (value::OFF, _) => Ok(None),
        (value::ON, None) => Ok(Some(DLSS_RR)),
        (value::ON, _) if dlss => Ok(Some(DLSS_RR)),
        _ => Err(HostError::Rejected),
    }
}

fn blur_choice(v: usize) -> Option<(&'static str, Option<&'static str>)> {
    BLUR_STEPS.get(v).map(|&step| if step == "off" { ("off", None) } else { ("on", Some(step)) })
}

fn apply_blur(s: &mut State, v: u16) -> Result<Takes, HostError> {
    let (enabled, scale) = blur_choice(usize::from(v)).ok_or(HostError::Rejected)?;
    let blur = opt(s, MOTION_BLUR)?;
    let strength = opt(s, MOTION_BLUR_SCALE)?;
    if fixed(s, SettingId::MotionBlur) {
        return Err(HostError::Rejected);
    }

    // Resolve both picks before changing either. Off retains the saved strength.
    let enabled = pick_of(s, blur, Some(enabled))?;
    if let Some(scale) = scale {
        let scale = pick_of(s, strength, Some(scale))?;
        if s.opts[strength].env.is_some() || s.opts[strength].wanted != scale {
            s.store.ephemeral_opts.remove(MOTION_BLUR_SCALE);
            store::apply_pick(s, strength, scale);
        }
    }
    if s.opts[blur].env.is_some() || s.opts[blur].wanted != enabled {
        store::apply_pick(s, blur, enabled);
    }
    Ok(takes(s.opts[blur].when(s.live)))
}

fn shown_blur(s: &State) -> Option<u16> {
    let blur = &s.opts[opt(s, MOTION_BLUR).ok()?];
    let enabled = chosen(blur).map_or_else(
        || blur.title.is_none_or(|v| v != 0.0),
        |text| text.eq_ignore_ascii_case("on"),
    );
    if !enabled {
        return Some(value::OFF);
    }
    let strength = &s.opts[opt(s, MOTION_BLUR_SCALE).ok()?];
    let scale = match chosen(strength) {
        Some(text) => text.parse::<f64>().ok()?,
        None => strength.title.unwrap_or(1.0),
    };
    BLUR_STEPS[1..].iter()
        .position(|text| text.parse::<f64>().is_ok_and(|step| (step - scale).abs() < 0.001))
        .map(|i| i as u16 + 1)
}

fn start_row(key: &str) -> Result<(usize, &'static extra::Start), HostError> {
    let i = extra::start(key).ok_or(HostError::Unavailable)?;
    Ok((i, &extra::STARTS[i]))
}

fn apply_start(
    s: &mut State,
    id: SettingId,
    key: &str,
    picks: &[&str],
    v: u16,
) -> Result<Takes, HostError> {
    let (i, row) = start_row(key)?;
    let pick = *picks.get(usize::from(v)).ok_or(HostError::Rejected)?;
    let to = row.values.iter().position(|(value, _)| *value == pick).ok_or(HostError::Rejected)?;
    if extra::fixed(i) {
        return Err(HostError::Rejected);
    }
    extra::set(s, i, to).map_err(|_| HostError::Io)?;
    if id == SettingId::MixedInput {
        return Ok(Takes::Now);
    }
    Ok(id.spec().when)
}

fn shown_start(s: &State, key: &str, picks: &[&str]) -> Option<u16> {
    let (i, row) = start_row(key).ok()?;
    let value = row.values[extra::current(s, i)].0;
    picks
        .iter()
        .position(|p| *p == value)
        .and_then(|i| u16::try_from(i).ok())
}

#[derive(Clone, Copy)]
enum Field {
    Setting(&'static SettingDef),
    Raw(&'static RawBlockDef),
}

fn canon_of(id: SettingId) -> Result<(&'static Canon, Field), HostError> {
    let canon = id.canon().ok_or(HostError::Unavailable)?;
    let field = if canon.section == "raw_block" {
        RAW_BLOCK_REGISTRY.iter().find(|raw| raw.key == canon.key).map(Field::Raw)
    } else {
        REGISTRY.iter().find(|d| d.section == canon.section && d.key == canon.key).map(Field::Setting)
    };
    Ok((canon, field.ok_or(HostError::Unavailable)?))
}

fn typed(field: Field, token: &str) -> Option<core::LmbValue> {
    match field {
        Field::Setting(def) => typed_setting(def, token),
        Field::Raw(raw) if !raw.accepts(token) => None,
        Field::Raw(raw) if raw.kind == BlockKind::Bool => core::parse_tolerant_bool(token).map(core::LmbValue::Bool),
        Field::Raw(_) => Some(core::LmbValue::from(token)),
    }
}

fn typed_setting(def: &SettingDef, token: &str) -> Option<core::LmbValue> {
    if !def.accepts(token) {
        return None;
    }
    match def.kind {
        Kind::Bool => core::parse_tolerant_bool(token).map(core::LmbValue::Bool),
        Kind::IntRange { .. } => token.parse().ok().map(core::LmbValue::Int),
        Kind::FloatStep { .. } => token.parse().ok().map(core::LmbValue::Float),
        Kind::Enum(_) | Kind::Text => Some(core::LmbValue::from(token)),
    }
}

fn token_index(canon: &Canon, value: &core::LmbValue) -> Option<usize> {
    let number = match value {
        core::LmbValue::Bool(on) => return canon.tokens.iter().position(|t| *t == if *on { "on" } else { "off" }),
        core::LmbValue::Str(text) => {
            if let Some(i) = canon.tokens.iter().position(|t| t.eq_ignore_ascii_case(text.trim())) {
                return Some(i);
            }
            text.trim().parse::<f64>().ok()?
        }
        core::LmbValue::Int(n) => *n as f64,
        core::LmbValue::Float(f) => *f,
        _ => return None,
    };
    canon.tokens.iter().position(|t| t.parse::<f64>().is_ok_and(|stop| (stop - number).abs() < 1e-6))
}

fn reread_canon(s: &mut State) {
    s.store.canon_doc = std::cell::OnceCell::new();
    s.store.canon_edits.clear();
}

fn canon_doc(s: &State) -> &LmbDoc {
    s.store.canon_doc.get_or_init(|| {
        lmb_config::active_path().and_then(|path| lmb_config::canonical_snapshot(&path).ok()).unwrap_or_default()
    })
}

fn shown_canon(s: &State, id: SettingId) -> Option<u16> {
    if let Some(switch) = LiveSwitch::of(id)
        && variable_lock(s, switch.var).is_some()
        && (id == SettingId::RtDistantFull || larp_gpu::pt::is_installed())
    {
        return Some(u16::from((switch.asked)()));
    }
    if id == SettingId::PathTracing && larp_gpu::pt::gi_only_asked() {
        return Some(value::PT_OFF);
    }
    if let Some(&v) = s.store.canon_edits.get(&id.index()) {
        return Some(v);
    }
    let (canon, _) = canon_of(id).ok()?;
    match canon_doc(s).get(canon.section, canon.key) {
        Some(value) => token_index(canon, value).and_then(|i| u16::try_from(i).ok()),
        None => Some(id.spec().default),
    }
}

fn canon_edit(id: SettingId, v: u16) -> Result<PendingLmbEdit, HostError> {
    let (canon, field) = canon_of(id)?;
    let token = *canon.tokens.get(usize::from(v)).ok_or(HostError::Rejected)?;
    let value = match token {
        "" => None,
        token => Some(typed(field, token).ok_or(HostError::Rejected)?),
    };
    Ok(PendingLmbEdit::Canonical { section: canon.section, key: canon.key, value })
}

const SAVED_TEMPLATE_SLOTS: usize = larp_ingame_ui::host::SAVED_PRESET_SLOTS;

fn templates(s: &State) -> &[Template] {
    s.store.templates.get_or_init(|| {
        let saved = lmb_config::active_path().map(|path| saved_templates(&presets_dir(&path))).unwrap_or_default();
        BUILTIN_PRESETS.iter().cloned().chain(saved).collect()
    })
}

fn presets_dir(lmb: &std::path::Path) -> std::path::PathBuf {
    lmb.parent().unwrap_or(std::path::Path::new(".")).join("presets")
}

fn saved_templates(dir: &std::path::Path) -> Vec<Template> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<std::path::PathBuf> =
        entries.filter_map(|entry| entry.ok().map(|entry| entry.path())).filter(|path| path.extension().is_some_and(|ext| ext == "toml")).collect();
    files.sort();
    files
        .iter()
        .filter_map(|path| templates::import_preset(&std::fs::read_to_string(path).ok()?).ok())
        .map(|imported| imported.preset)
        .take(SAVED_TEMPLATE_SLOTS)
        .collect()
}

fn template_choice(all: &[Template], name: &str) -> u16 {
    all.iter()
        .position(|template| template.name == name)
        .and_then(|i| u16::try_from(i + 1).ok())
        .unwrap_or(0)
}

fn detect_template(all: &[Template], doc: &LmbDoc) -> u16 {
    template_choice(all, templates::detect_active_preset(doc, all))
}

fn shown_template(s: &State) -> u16 {
    s.store.template.unwrap_or_else(|| detect_template(templates(s), canon_doc(s)))
}

fn template_edit(s: &State, v: u16) -> Result<PendingLmbEdit, HostError> {
    let all = templates(s);
    let template = match usize::from(v).checked_sub(1) {
        None => None,
        Some(i) => Some(all.get(i).ok_or(HostError::Rejected)?.clone()),
    };
    let builtin = template.as_ref().filter(|t| BUILTIN_PRESETS.iter().any(|b| b.name == t.name));
    let profile = builtin.map_or_else(|| "custom".to_owned(), |t| t.name.clone());
    Ok(PendingLmbEdit::Template { template, profile })
}

/// The saved templates' names for the sheet's Graphics Preset slots after the five built in.
pub(super) fn saved_template_names(s: &State) -> Vec<String> {
    templates(s).iter().skip(BUILTIN_PRESETS.len()).map(|t| t.name.clone()).collect()
}

pub(super) fn frame_warp_on(s: &State) -> bool {
    shown(s, SettingId::FrameWarp) == Some(value::ON)
}

fn apply_latency(s: &mut State, v: u16) -> Result<Takes, HostError> {
    let reflex = match v {
        FRAME_WARP_CHOICE => "on",
        _ => *REFLEX_PICKS.get(usize::from(v)).ok_or(HostError::Rejected)?,
    };
    let warp = v == FRAME_WARP_CHOICE;
    let warp_changes = warp != frame_warp_on(s);
    if warp_changes && fixed(s, SettingId::FrameWarp) {
        return Err(HostError::Rejected);
    }
    let o = opt(s, REFLEX)?;
    let takes = set_pick(s, o, Some(reflex))?;
    if !warp_changes {
        return Ok(takes);
    }
    apply(s, SettingId::FrameWarp, u16::from(warp))?;
    Ok(Takes::Start)
}

fn shown_opt(s: &State, id: SettingId, key: &str, picks: &[&str]) -> Option<u16> {
    let o = &s.opts[opt(s, key).ok()?];
    if id == SettingId::Resolution && chosen(o).is_none() {
        return Some(id.spec().default);
    }
    let text = effective(o).unwrap_or("");
    let unset = chosen(o).is_none() && o.launch_value.is_none() && o.title.is_none();
    picks
        .iter()
        .position(|p| p.eq_ignore_ascii_case(text))
        .or_else(|| picks.iter().position(|p| p.is_empty()).filter(|_| unset))
        .and_then(|i| u16::try_from(i).ok())
}

fn profile_index(profile: crate::modules::gameinput::mouse::Profile) -> u16 {
    use crate::modules::gameinput::mouse::Profile;
    match profile {
        Profile::Modern => 0,
        Profile::Vodka => 1,
        Profile::Classic => 2,
        Profile::Custom => 3,
    }
}

fn registry_when_to_takes(w: larp_settings_core::registry::When) -> Takes {
    match w {
        larp_settings_core::registry::When::Live => Takes::Now,
        larp_settings_core::registry::When::FrameReset => Takes::Reset,
        larp_settings_core::registry::When::Restart => Takes::Start,
    }
}

fn raw_numeric_value(raw: &RawBlockDef, token: &str) -> Option<f64> {
    if token.is_empty() || token.eq_ignore_ascii_case("default") {
        return None;
    }
    if raw.kind == BlockKind::Bool {
        return core::parse_tolerant_bool(token).map(|on| f64::from(u8::from(on)));
    }
    raw.choices
        .iter()
        .find(|c| c.text.eq_ignore_ascii_case(token))
        .map(|c| c.value)
        .or_else(|| token.parse::<f64>().ok().filter(|v| v.is_finite()))
}

fn dispatch_canon_live(field: Field, id: SettingId, token: &str) -> Result<Takes, HostError> {
    use larp_settings_core::registry::When as CoreWhen;
    match field {
        Field::Raw(raw) => {
            let val = raw_numeric_value(raw, token);
            if raw.offset == 0x58c && super::rt_local_booted_off() && val.is_some_and(|v| v > 0.0) {
                return Err(HostError::Rejected);
            }
            if matches!(raw.when, CoreWhen::Live | CoreWhen::FrameReset) {
                super::set_raw_override(raw.offset, raw.kind, val);
                return Ok(registry_when_to_takes(raw.when));
            }
            Ok(Takes::Start)
        }
        Field::Setting(def) => {
            match id {
                SettingId::FgCamera => {
                    larp_gpu::dlssfg::set_camera_mode(token);
                    return Ok(Takes::Now);
                }
                SettingId::FrameWarpWithFg => {
                    let on = core::parse_tolerant_bool(token).unwrap_or(true);
                    larp_gpu::framewarp::set_with_fg(on);
                    return Ok(Takes::Reset);
                }
                SettingId::StandaloneRtao | SettingId::RtDistantFull => {
                    let switch = LiveSwitch::of(id).ok_or(HostError::Unavailable)?;
                    let on = core::parse_tolerant_bool(token).unwrap_or(false);
                    (switch.ask)(on).map_err(|why| {
                        tracing::warn!(why, setting = def.key, "not switched");
                        HostError::Rejected
                    })?;
                    return Ok(registry_when_to_takes(def.when));
                }
                SettingId::ViewDistance => {
                    let scale = token.parse::<f64>().ok().filter(|v| v.is_finite());
                    super::set_lod_default(scale);
                    return Ok(Takes::Now);
                }
                SettingId::CardBudget => {
                    let mb = token.parse::<u64>().unwrap_or(0);
                    larp_gpu::cardmem::ask((mb > 0).then_some(mb << 20));
                    return Ok(Takes::Now);
                }
                SettingId::BackgroundFps => {
                    let fps = token.parse::<u32>().unwrap_or(0);
                    larp_gpu::frame::apply_unfocused_fps((fps > 0).then_some(fps));
                    return Ok(Takes::Now);
                }
                SettingId::FramePacing => {
                    larp_gpu::frame::set_pacing_token(token);
                    return Ok(Takes::Now);
                }
                SettingId::NoTearing => {
                    let on = core::parse_tolerant_bool(token).unwrap_or(false);
                    larp_gpu::set_no_tearing(on);
                    return Ok(Takes::Now);
                }
                SettingId::HudSpecs => {
                    let on = core::parse_tolerant_bool(token).unwrap_or(false);
                    larp_gpu::overlay::ingame::set_hud_specs_enabled(on);
                    return Ok(Takes::Now);
                }
                SettingId::DlssNrIntensity => {
                    let pct = token.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or(HostError::Rejected)?;
                    larp_gpu::nr::ask(0, Some((pct / 100.0).clamp(0.0, 1.0)));
                    return Ok(Takes::Now);
                }
                SettingId::DlssNrStructure => {
                    let pct = token.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or(HostError::Rejected)?;
                    larp_gpu::nr::ask(1, Some((pct / 100.0).clamp(0.0, 1.0)));
                    return Ok(Takes::Now);
                }
                SettingId::DlssNrTone => {
                    let pct = token.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or(HostError::Rejected)?;
                    larp_gpu::nr::ask(2, Some((pct / 100.0).clamp(0.0, 1.0)));
                    return Ok(Takes::Now);
                }
                SettingId::DlssNrSkin => {
                    let pct = token.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or(HostError::Rejected)?;
                    larp_gpu::nr::ask(3, Some((pct / 100.0).clamp(0.0, 1.0)));
                    return Ok(Takes::Now);
                }
                SettingId::DsHapticsGain => {
                    let raw = (!token.is_empty() && !token.eq_ignore_ascii_case("default")).then_some(token);
                    crate::modules::gameinput::haptics::set_gain_db(raw, false);
                    return Ok(Takes::Now);
                }
                SettingId::DsSpeakerGain => {
                    let raw = (!token.is_empty() && !token.eq_ignore_ascii_case("default")).then_some(token);
                    crate::modules::gameinput::haptics::set_speaker_gain_db(raw);
                    return Ok(Takes::Now);
                }
                SettingId::DsSpeaker => {
                    let on = core::parse_tolerant_bool(token).unwrap_or(true);
                    crate::modules::gameinput::haptics::set_speaker_enabled(on);
                    return Ok(Takes::Now);
                }
                SettingId::DsPoliceRadio => {
                    let on = core::parse_tolerant_bool(token).unwrap_or(true);
                    crate::modules::gameinput::haptics::set_police_radio(on);
                    return Ok(Takes::Now);
                }
                SettingId::DsTriggerStrength => {
                    let raw = (!token.is_empty() && !token.eq_ignore_ascii_case("default")).then_some(token);
                    crate::modules::gameinput::playstation::set_trigger_strength(raw);
                    return Ok(Takes::Now);
                }
                SettingId::DsTriggerRumble => {
                    let raw = (!token.is_empty() && !token.eq_ignore_ascii_case("default")).then_some(token);
                    crate::modules::gameinput::playstation::set_trigger_rumble(raw);
                    return Ok(Takes::Now);
                }
                SettingId::DsLightbar => {
                    let raw = (!token.is_empty() && !token.eq_ignore_ascii_case("default")).then_some(token);
                    crate::modules::gameinput::playstation::set_lightbar_override(raw);
                    return Ok(Takes::Now);
                }
                _ => {}
            }
            if let Backend::GameBlock { offset, kind } = def.backend
                && matches!(def.when, CoreWhen::Live | CoreWhen::FrameReset)
            {
                let val = if token.is_empty() || token.eq_ignore_ascii_case("default") {
                    None
                } else if kind == BlockKind::Bool {
                    core::parse_tolerant_bool(token).map(|on| f64::from(u8::from(on)))
                } else if let Kind::Enum(choices) = def.kind {
                    choices.iter().find(|c| c.text.eq_ignore_ascii_case(token)).map(|c| c.value)
                } else {
                    token.parse::<f64>().ok().filter(|v| v.is_finite())
                };
                super::set_raw_override(offset, kind, val);
                return Ok(registry_when_to_takes(def.when));
            }
            Ok(registry_when_to_takes(def.when))
        }
    }
}

fn ask_path_tracing(mode: u8) -> Result<(), HostError> {
    larp_gpu::pt::ask_mode(mode).map_err(|why| {
        tracing::warn!(why, "path tracing live transition rejected");
        HostError::Rejected
    })
}

/// Turns path tracing off after one of its prerequisites went away; whether it was on.
pub(super) fn leave_path_tracing(s: &mut State) -> Result<bool, HostError> {
    if shown(s, SettingId::PathTracing).is_none_or(|pt| pt == value::PT_OFF) {
        return Ok(false);
    }
    ask_path_tracing(0)?;
    s.store.canon_edits.insert(SettingId::PathTracing.index(), value::PT_OFF);
    Ok(true)
}

pub(super) fn ask_gi_only(s: Option<&mut State>, on: bool) -> Result<(), &'static str> {
    let replaced_path_tracing = on || larp_gpu::pt::gi_only_asked();
    larp_gpu::pt::ask_gi_only(on)?;
    if replaced_path_tracing && let Some(s) = s {
        s.store.canon_edits.insert(SettingId::PathTracing.index(), value::PT_OFF);
    }
    Ok(())
}

/// Why path tracing cannot be turned on now.
fn path_tracing_refusal(s: &State) -> Result<(), String> {
    let upscaler = opt(s, UPSCALER).map_err(|_| "the upscaler option is unavailable".to_owned())?;
    let needs = [
        (SettingId::Upscaler, !chosen(&s.opts[upscaler]).is_some_and(|text| text.eq_ignore_ascii_case(DLSS_RR))),
        (SettingId::RtQuality, shown(s, SettingId::RtQuality) == Some(value::RT_STOCK)),
        (SettingId::RtGiUltra, shown(s, SettingId::RtGiUltra) != Some(value::ON)),
    ];
    if let Some((id, reason)) = needs.into_iter().filter(|(_, change)| *change).find_map(|(id, _)| Some((id, lock_reason(s, id)?))) {
        return Err(format!("path tracing needs {} changed, which is locked ({})", id.spec().label, reason.label()));
    }
    larp_gpu::pt::pickable()?;
    crate::rtultra::arm_q3()?;
    Ok(())
}

/// Moves path tracing to `v` with everything it needs, or leaves every setting as it was.
pub(super) fn pick_path_tracing(s: &mut State, v: u16) -> Result<(), String> {
    if v == value::PT_OFF {
        larp_gpu::pt::ask_mode(0)?;
        s.store.canon_edits.insert(SettingId::PathTracing.index(), v);
        return Ok(());
    }
    path_tracing_refusal(s)?;
    let upscaler = opt(s, UPSCALER).map_err(|_| "the upscaler option is unavailable".to_owned())?;
    let was = s.opts[upscaler].wanted;
    set_pick(s, upscaler, Some(DLSS_RR)).map_err(|_| "DLSS Ray Reconstruction cannot be selected".to_owned())?;
    let gi_was_on = shown(s, SettingId::RtGiUltra) == Some(value::ON);
    let asked = super::ask_gi_ultra(true).and_then(|()| larp_gpu::pt::ask_mode(v as u8));
    if let Err(why) = asked {
        store::apply_pick(s, upscaler, was);
        if !gi_was_on {
            super::ask_gi_ultra(false)?;
        }
        return Err(why.to_owned());
    }
    if shown(s, SettingId::RtQuality) == Some(value::RT_STOCK) {
        keep(s, RT_ULTRA, "crisp");
        crate::rtultra::ask_mode(1);
    }
    if !gi_was_on {
        keep(s, "rt_gi_ultra", "1");
    }
    s.store.canon_edits.insert(SettingId::PathTracing.index(), v);
    Ok(())
}

pub(super) fn keep(s: &mut State, key: &'static str, kept: &str) {
    s.store.edited.insert(key);
    store::set_cached_value(s, key, (!kept.is_empty()).then_some(kept));
}

enum PresetEdit {
    Row(SettingId, u16),
    Release(SettingId, usize, Pick),
    Text(&'static SettingDef, String),
}

fn preset_value(id: SettingId, preset: &Template) -> Option<(&'static Canon, Option<&core::LmbValue>)> {
    let canon = id.canon()?;
    preset.decides(canon.section, canon.key).then(|| (canon, preset.settings.get(canon.section, canon.key)))
}

fn preset_upscaler(s: &State, preset: &Template) -> Option<u16> {
    let now = shown(s, SettingId::Upscaler);
    let rr = match preset_value(SettingId::RayReconstruction, preset) {
        Some((_, value)) => value.and_then(core::LmbValue::as_bool).unwrap_or(false),
        None => now == Some(value::UPSCALER_DLSS_RR),
    };
    let picked = match preset_value(SettingId::Upscaler, preset) {
        Some((canon, value)) => value.map_or(Some(SettingId::Upscaler.spec().default), |value| {
            token_index(canon, value).and_then(|i| u16::try_from(i).ok())
        }),
        None if preset_value(SettingId::RayReconstruction, preset).is_some() => now,
        None => return None,
    }?;
    Some(match picked {
        value::UPSCALER_DLSS | value::UPSCALER_DLSS_RR if rr => value::UPSCALER_DLSS_RR,
        value::UPSCALER_DLSS_RR => value::UPSCALER_DLSS,
        other => other,
    })
}

fn preset_row(s: &State, id: SettingId, preset: &Template, left_out: &BTreeMap<String, String>) -> Option<PresetEdit> {
    if matches!(id, SettingId::GraphicsPreset | SettingId::RayReconstruction) || matches!(link(id), Link::Start { .. }) {
        return None;
    }
    if id == SettingId::Upscaler {
        return preset_upscaler(s, preset).map(|v| PresetEdit::Row(id, v));
    }
    let (canon, value) = preset_value(id, preset)?;
    let Some(value) = value else {
        return Some(match link(id) {
            Link::Opt { key, .. } => {
                let o = opt(s, key).ok()?;
                PresetEdit::Release(id, o, left_out.get(key).and_then(|text| super::parse(s.opts[o].def, text)).flatten())
            }
            _ => PresetEdit::Row(id, id.spec().default),
        });
    };
    if let Some(v) = token_index(canon, value).and_then(|i| u16::try_from(i).ok()) {
        return Some(PresetEdit::Row(id, v));
    }
    match canon_of(id) {
        Ok((_, Field::Setting(def))) => Some(PresetEdit::Text(def, value.scalar_text()?)),
        _ => None,
    }
}

fn saved_text(doc: &LmbDoc, def: &SettingDef) -> String {
    doc.get(def.section, def.key).and_then(core::LmbValue::scalar_text).unwrap_or_else(|| def.default.to_owned())
}

fn game_settings_after(s: &State, preset: &Template) -> BTreeMap<String, String> {
    let mut doc = canon_doc(s).clone();
    templates::apply_preset(&mut doc, preset);
    lmb_config::read_game_settings(&LmbDocument::from_file_text(&doc.to_toml())).into_iter().collect()
}

fn preset_edits(s: &State, preset: &Template) -> Vec<PresetEdit> {
    let left_out = game_settings_after(s, preset);
    let mut edits: Vec<PresetEdit> =
        SettingId::ALL.into_iter().filter(|&id| id != SettingId::PathTracing).filter_map(|id| preset_row(s, id, preset, &left_out)).collect();
    let shown_nowhere = |def: &&'static SettingDef| {
        !SettingId::ALL.into_iter().any(|id| id.canon().is_some_and(|canon| canon.section == def.section && canon.key == def.key))
    };
    edits.extend(REGISTRY.iter().filter(shown_nowhere).filter(|def| preset.decides(def.section, def.key)).map(|def| {
        PresetEdit::Text(def, saved_text(&preset.settings, def))
    }));
    edits.extend(preset_row(s, SettingId::PathTracing, preset, &left_out));
    edits.retain(|edit| match *edit {
        PresetEdit::Row(id, v) => shown(s, id) != Some(v) && !pinned(s, id),
        PresetEdit::Release(id, o, pick) => s.opts[o].wanted != pick && !pinned(s, id),
        PresetEdit::Text(def, ref text) => !saved_text(canon_doc(s), def).eq_ignore_ascii_case(text),
    });
    edits
}

fn make_preset_edit(s: &mut State, edit: &PresetEdit) -> Result<(), String> {
    match *edit {
        PresetEdit::Row(id, v) => {
            apply(s, id, v).map_err(|e| format!("{} was not applied ({e:?})", id.spec().label))?;
            if let Link::Kept { key, values, .. } = link(id) {
                keep(s, key, values[usize::from(v)]);
            }
            Ok(())
        }
        PresetEdit::Release(id, o, pick) => {
            if store::opt_lock(s, o).is_some() {
                return Err(format!("{} is locked", id.spec().label));
            }
            store::apply_pick(s, o, pick);
            Ok(())
        }
        PresetEdit::Text(def, ref text) => super::inbox::apply_text_live(s, def, text),
    }
}

/// Applies every setting `preset` decides that differs from what runs, and returns the ones it
/// leaves out to their defaults. A refusal puts the settings already moved back; `Ok` says
/// whether anything changed. `kept` is whether the caller also writes the preset to the file.
pub(super) fn apply_preset_live(s: &mut State, preset: &Template, kept: bool) -> Result<bool, String> {
    let edits = preset_edits(s, preset);
    if edits.iter().any(|edit| matches!(edit, PresetEdit::Row(SettingId::PathTracing, v) if *v != value::PT_OFF)) {
        path_tracing_refusal(s)?;
    }
    let mut undo = Vec::new();
    let before: Vec<Pick> = s.opts.iter().map(|o| o.wanted).collect();
    for edit in &edits {
        let was = match *edit {
            PresetEdit::Row(id, _) if !matches!(link(id), Link::Opt { .. }) => shown(s, id).map(|v| PresetEdit::Row(id, v)),
            _ => None,
        };
        if let Err(why) = make_preset_edit(s, edit) {
            for was in undo.iter().rev() {
                if let Err(e) = make_preset_edit(s, was) {
                    tracing::warn!(e, "a setting the refused preset moved could not be put back");
                }
            }
            for (i, was) in before.into_iter().enumerate() {
                if s.opts[i].wanted != was {
                    store::apply_pick(s, i, was);
                }
            }
            s.store.reset_edited = None;
            return Err(why);
        }
        undo.extend(was);
    }
    for (i, was) in before.into_iter().enumerate() {
        let opt = &s.opts[i];
        if opt.wanted == was {
            continue;
        }
        if !kept {
            s.store.ephemeral_opts.insert(opt.def.key);
            continue;
        }
        let unset = if opt.def.key == "resolution" { "match_monitor" } else { "default" };
        let text = opt.wanted.map_or(unset, |pick| opt.def.choices[pick].text);
        s.file.set(opt.def.key, text, opt.def.page);
        s.store.ephemeral_opts.remove(opt.def.key);
    }
    s.store.reset_edited = None;
    Ok(!edits.is_empty())
}

pub(super) fn apply(s: &mut State, id: SettingId, v: u16) -> Result<Takes, HostError> {
    if fixed(s, id) {
        return Err(HostError::Rejected);
    }
    match link(id) {
        Link::Opt { key, picks } => {
            let o = opt(s, key)?;
            let text = *picks.get(usize::from(v)).ok_or(HostError::Rejected)?;
            set_pick(s, o, Some(text).filter(|t| !t.is_empty()))
        }
        Link::MotionBlur => apply_blur(s, v),
        Link::Start { key, picks } => apply_start(s, id, key, picks, v),
        Link::Upscaler => {
            let o = opt(s, UPSCALER)?;
            let text = upscaler_text(s, v)?;
            let res = set_pick(s, o, Some(text))?;
            if text != DLSS_RR {
                leave_path_tracing(s)?;
            }
            Ok(res)
        }
        Link::RayReconstruction => {
            let o = opt(s, UPSCALER)?;
            match rr_text(s, v)? {
                Some(text) => {
                    let res = set_pick(s, o, Some(text))?;
                    if text != DLSS_RR {
                        leave_path_tracing(s)?;
                    }
                    Ok(res)
                }
                None => {
                    if v == value::OFF {
                        leave_path_tracing(s)?;
                    }
                    Ok(takes(s.opts[o].when(s.live)))
                }
            }
        }
        Link::Kept { key, values, takes, .. } => {
            let kept = values.get(usize::from(v)).ok_or(HostError::Rejected)?;
            match id {
                SettingId::WindowMode => {
                    if !larp_gpu::set_borderless(matches!(v, 0 | 1)) {
                        s.store.edited.insert(key);
                        return Ok(Takes::Start);
                    }
                }
                SettingId::PerfHud => {
                    larp_gpu::overlay::ingame::set_hud_mode(v as u8);
                    if !larp_gpu::overlay::ingame::usable()
                        || larp_gpu::overlay::perf::classic_pinned()
                    {
                        larp_gpu::overlay::perf::set_size(larp_gpu::overlay::perf::Size::of(u32::from(v)));
                    }
                }
                SettingId::PerfOverlayStyle => {
                    let style = larp_gpu::overlay::perf::Style::from_choice(v as u8);
                    larp_gpu::overlay::perf::set_style(style);
                }
                SettingId::OverlayStyle => {
                    let classic = v == 1;
                    if !classic && larp_gpu::overlay::ingame::legacy_forced() {
                        return Err(HostError::Rejected);
                    }
                    larp_gpu::overlay::ingame::set_style(classic);
                    if classic {
                        super::menu::request_full();
                    }
                }
                SettingId::PerfCorner => {
                    let _ = larp_gpu::overlay::panels::set("panel_corner", kept);
                }
                SettingId::ShaderToast => {
                    larp_gpu::overlay::perf::set_shader_toast(v == value::ON);
                }
                SettingId::FgCamera => larp_gpu::dlssfg::set_camera_mode(kept),
                SettingId::Vsync => larp_gpu::set_vsync(v == value::ON),
                SettingId::DlssPreset => larp_gpu::dlss::set_sr_preset(kept),
                SettingId::ControlPreset => {
                    use crate::modules::gameinput::mouse::{Profile, set_profile};
                    set_profile(Profile::parse(kept).ok_or(HostError::Rejected)?).map_err(|_| HostError::Io)?;
                }
                SettingId::Prompts => larp_game::prompts::hook::set_mode(v as u8),
                SettingId::DsTriggers => crate::modules::gameinput::set_adaptive_triggers(v == value::ON),
                SettingId::DsHaptics => crate::modules::gameinput::set_haptics(v == value::ON),
                SettingId::DepthOfField => super::set_dof_enabled(v == value::ON),
                SettingId::RainFix => super::set_rain_fix_enabled(v == value::ON),
                SettingId::TouchpadMap => crate::modules::gameinput::set_touchpad_map(v == value::ON),
                SettingId::PadFirstPerson => crate::modules::gameinput::set_pad_first_person(v as u8),
                SettingId::Vignette if vignette_live() => larp_gpu::tonemap::set_vignette_off(v == value::OFF),
                SettingId::HdrBrightness => {
                    larp_gpu::tonemap::set_brightness(kept.parse().map_err(|_| HostError::Rejected)?);
                }
                SettingId::SharpenMode => {
                    larp_gpu::sharpen::set_mode(sharpen_mode(v).ok_or(HostError::Rejected)?)
                }
                SettingId::RtQuality => {
                    let m = match *kept {
                        "crisp" => 1,
                        "max" => 2,
                        "raw" | "rr" => 3,
                        "auto" => 1,
                        _ => 0,
                    };
                    crate::rtultra::ask_mode(m);
                }
                SettingId::RtGiUltra => {
                    let on = *kept == "1";
                    super::ask_gi_ultra(on).map_err(|why| {
                        tracing::warn!(why, "Ultra ray-traced GI not switched");
                        HostError::Rejected
                    })?;
                    if !on {
                        leave_path_tracing(s)?;
                    }
                }
                SettingId::HeatHaze => {
                    larp_gpu::pipeline::set_heatwave_enabled(*kept == "1");
                }
                _ => {}
            }
            s.store.edited.insert(key);
            Ok(kept_timing(id, takes))
        }
        Link::KbmEnabled => match v {
            value::OFF | value::ON => {
                use crate::modules::gameinput::mouse;
                if mouse::controls_mode() == mouse::ControlsMode::Pad {
                    Err(HostError::Rejected)
                } else {
                    mouse::set_live_enabled(v == value::ON)
                        .map(|_| Takes::Now)
                        .map_err(|_| HostError::Io)
                }
            }
            _ => Err(HostError::Rejected),
        },
        Link::KeyboardDriving => match v {
            value::OFF | value::ON => {
                crate::modules::gameinput::mouse::set_keyboard_driving(v == value::ON)
                    .map(|_| Takes::Now)
                    .map_err(|_| HostError::Io)
            }
            _ => Err(HostError::Rejected),
        },
        Link::Achievements => match v {
            value::OFF | value::ON => {
                if lock_reason(s, id).is_some() {
                    return Err(HostError::Rejected);
                }
                let mut cfg = crate::achievements::config();
                cfg.enabled = v == value::ON;
                crate::achievements::set_config(cfg);
                Ok(Takes::Now)
            }
            _ => Err(HostError::Rejected),
        },
        Link::Latency => apply_latency(s, v),
        Link::Canon => {
            let (canon, field) = canon_of(id)?;
            let _edit = canon_edit(id, v)?;
            let token = *canon.tokens.get(usize::from(v)).ok_or(HostError::Rejected)?;
            if lmb_config::active_path().is_none() {
                return Err(HostError::Unavailable);
            }
            if id == SettingId::PathTracing {
                pick_path_tracing(s, v).map_err(|why| {
                    tracing::warn!(why, "path tracing not switched");
                    HostError::Rejected
                })?;
                return Ok(Takes::Reset);
            }
            let timing = dispatch_canon_live(field, id, token)?;
            s.store.canon_edits.insert(id.index(), v);
            Ok(timing)
        }
        Link::Session => {
            s.store.raw_tweaks = v == value::ON;
            Ok(Takes::Now)
        }
        Link::Template => {
            let edit = template_edit(s, v)?;
            if lmb_config::active_path().is_none() {
                return Err(HostError::Unavailable);
            }
            if let PendingLmbEdit::Template { template: Some(tpl), .. } = &edit {
                apply_preset_live(s, tpl, true).map_err(|why| {
                    tracing::warn!(why, preset = tpl.name, "preset not applied");
                    HostError::Rejected
                })?;
            }
            s.store.template = Some(v);
            Ok(Takes::Reset)
        }
    }
}

fn persist(s: &mut State, id: SettingId, v: u16) -> Result<(), HostError> {
    let o = match link(id) {
        Link::Kept { key, values, .. } => {
            let kept = values.get(usize::from(v)).ok_or(HostError::Rejected)?;
            return store::write_value(s, key, (!kept.is_empty()).then_some(*kept)).map_err(|_| HostError::Io);
        }
        Link::KbmEnabled | Link::KeyboardDriving | Link::Start { .. } => return Ok(()),
        Link::Canon | Link::Template => return Err(HostError::Unavailable),
        Link::Session => return Ok(()),
        Link::Latency => {
            store::persist_pick(s, opt(s, REFLEX)?).map_err(|_| HostError::Io)?;
            return persist(s, SettingId::FrameWarp, u16::from(v == FRAME_WARP_CHOICE));
        }
        Link::Achievements => {
            let mut cfg = crate::achievements::config();
            cfg.enabled = v == value::ON;
            return crate::achievements::update_config(cfg).map_err(|_| HostError::Io);
        }
        Link::MotionBlur => {
            let (_, scale) = blur_choice(usize::from(v)).ok_or(HostError::Rejected)?;
            let blur = opt(s, MOTION_BLUR)?;
            let result = if scale.is_some() && !s.store.ephemeral_opts.contains(MOTION_BLUR_SCALE) {
                store::persist_picks(s, &[blur, opt(s, MOTION_BLUR_SCALE)?])
            } else {
                store::persist_pick(s, blur)
            };
            return result.map_err(|_| HostError::Io);
        }
        Link::Opt { key, .. } => opt(s, key)?,
        Link::Upscaler | Link::RayReconstruction => opt(s, UPSCALER)?,
    };
    store::persist_pick(s, o).map_err(|_| HostError::Io)
}

const HDR_PEAK_DISPLAY: &str = "display";

/// Baseline for settings whose files describe the next launch. Sample the same switches
/// their consumers read, before a native edit can change the saved value.
pub(super) struct StartupSwitches {
    hdr: bool,
    frame_warp: bool,
    neural_rendering: bool,
    gi_ultra: bool,
}

impl StartupSwitches {
    pub(super) fn read() -> Self {
        Self {
            hdr: larp_gpu::hdr::hdr_enabled(),
            frame_warp: larp_gpu::framewarp::wanted(),
            neural_rendering: larp_gpu::nr::wanted(),
            gi_ultra: super::gi_ultra_allowed(std::env::var("LARP_RT_GI_ULTRA").ok().as_deref()),
        }
    }

    fn choice(&self, id: SettingId) -> Option<u16> {
        Some(u16::from(match id {
            SettingId::Hdr => self.hdr,
            SettingId::FrameWarp => self.frame_warp,
            SettingId::DlssNr => self.neural_rendering,
            SettingId::RtGiUltra => self.gi_ultra,
            _ => return None,
        }))
    }
}

pub(super) fn shown(s: &State, id: SettingId) -> Option<u16> {
    if id == SettingId::FgCamera {
        return id.canon()?.tokens.iter().position(|&token| token == larp_gpu::dlssfg::camera_mode()).map(|i| i as u16);
    }
    let index = |i: usize| u16::try_from(i).ok();
    match link(id) {
        Link::Opt { key, picks } => shown_opt(s, id, key, picks),
        Link::Latency if frame_warp_on(s) => Some(FRAME_WARP_CHOICE),
        Link::Latency => shown_opt(s, id, REFLEX, &REFLEX_PICKS),
        Link::Upscaler => {
            let o = opt(s, UPSCALER).ok()?;
            // Keep the selection for stepping and pending settings. The display
            // label reflects a runtime fallback once that selection resolves.
            match chosen(&s.opts[o]) {
                Some(selection) => upscaler_row(selection),
                None => upscaler_index(larp_gpu::dlss::effective_upscaler()),
            }
        }
        Link::RayReconstruction => {
            let text = chosen(&s.opts[opt(s, UPSCALER).ok()?]);
            Some(u16::from(
                text.is_some_and(|t| t.eq_ignore_ascii_case(DLSS_RR)),
            ))
        }
        Link::MotionBlur => shown_blur(s),
        Link::Start { key, picks } => shown_start(s, key, picks),
        Link::KbmEnabled => Some(u16::from(crate::modules::gameinput::mouse::live_enabled())),
        Link::KeyboardDriving => Some(u16::from(
            crate::modules::gameinput::mouse::keyboard_driving_wanted(),
        )),
        Link::Achievements => Some(u16::from(crate::achievements::config().enabled)),
        Link::Canon => shown_canon(s, id),
        Link::Session => Some(u16::from(s.store.raw_tweaks)),
        Link::Template => Some(shown_template(s)),
        Link::Kept { .. } if id == SettingId::HeatHaze && larp_gpu::pipeline::heatwave_pinned_off() => Some(value::OFF),
        Link::Kept { key, var, values, .. } => {
            if !s.store.edited.contains(key) && let Some(v) = s.store.startup_switches.as_ref().and_then(|boot| boot.choice(id)) {
                return Some(v);
            }
            if id == SettingId::FrameWarp && !s.store.edited.contains(key) && lmb_config::active_path().is_some() {
                if let Some(mode) = canon_doc(s).get("graphics", "latency_mode").and_then(core::LmbValue::as_str) {
                    return match mode.trim().to_ascii_lowercase().as_str() {
                        "frame_warp" => Some(value::ON),
                        "reflex" => Some(value::OFF),
                        _ => None,
                    };
                }
            }
            if id == SettingId::PerfHud && !s.store.edited.contains(key) && extra::launch_seed("LARP_PERF_OVERLAY") {
                return Some(inherited_hud(std::env::var("LARP_PERF_OVERLAY").ok().as_deref()));
            }
            let env = var.filter(|v| !s.store.edited.contains(key) && (extra::launch_seed(v) || extra::explicit_override(v))).map(|var| std::env::var(var).ok());
            let kept = kept_text(key, env, store::value(s, key));
            // Inherit the former F9 counter until the user chooses a HUD mode.
            // An explicit off must survive the next settings snapshot.
            if id == SettingId::PerfHud && kept.is_none() {
                let legacy = std::env::var("LARP_PERF_OVERLAY").ok().or_else(|| store::value(s, "perf_overlay"));
                return Some(inherited_hud(legacy.as_deref()));
            }
            match kept.as_deref() {
                Some(text) if key == HDR_BRIGHTNESS => brightness_index(text).and_then(index),
                Some(text) => {
                    let text = if key == "fg_backend" { text.trim() } else { env_alias(key, text.trim()) };
                    kept_index(key, values, text).and_then(index)
                }
                None if id == SettingId::SharpenMode => Some(sharpen_index(larp_gpu::sharpen::mode())),
                None if id == SettingId::ControlPreset => Some(profile_index(crate::modules::gameinput::mouse::profile())),
                None => Some(id.spec().default),
            }
        }
    }
}

pub(super) fn brightness_index(text: &str) -> Option<usize> {
    let wanted: f64 = text.trim().parse().ok()?;
    HDR_BRIGHTNESS_STEPS
        .iter()
        .position(|step| step.parse::<f64>().is_ok_and(|step| (step - wanted).abs() < 0.001))
}

pub(super) fn sharpen_mode(v: u16) -> Option<larp_gpu::sharpen::Mode> {
    use larp_gpu::sharpen::Mode;
    match v {
        value::SHARPEN_NIS => Some(Mode::Nis),
        value::SHARPEN_CAS => Some(Mode::Cas),
        _ => None,
    }
}

fn sharpen_index(mode: larp_gpu::sharpen::Mode) -> u16 {
    match mode {
        larp_gpu::sharpen::Mode::Nis => value::SHARPEN_NIS,
        larp_gpu::sharpen::Mode::Cas => value::SHARPEN_CAS,
    }
}

fn inherited_hud(legacy: Option<&str>) -> u16 {
    use larp_gpu::overlay::perf::Size;
    match legacy.map(Size::from_setting) {
        Some(Size::Off) => value::HUD_OFF,
        None | Some(Size::Small) => value::HUD_COMPACT,
        Some(Size::Medium) => value::HUD_EXPANDED,
    }
}

fn upscaler_index(upscaler: u32) -> Option<u16> {
    use larp_gpu::dlss;
    let text = match upscaler {
        dlss::DLSS => DLSS,
        dlss::DLSS_RR => DLSS_RR,
        dlss::FSR => "fsr",
        dlss::XESS => "xess",
        dlss::OWN => "off",
        dlss::DITTO => "dittosr",
        _ => return None,
    };
    upscaler_row(text)
}

fn upscaler_row(text: &str) -> Option<u16> {
    UPSCALERS
        .iter()
        .position(|u| u.eq_ignore_ascii_case(text))
        .and_then(|i| u16::try_from(i).ok())
}

fn kept_text(key: &str, env: Option<Option<String>>, saved: Option<String>) -> Option<String> {
    match env {
        Some(env) => env.map(|v| env_alias(key, v.trim()).to_owned()),
        None => saved,
    }
}

fn env_alias<'a>(key: &str, kept: &'a str) -> &'a str {
    match key {
        "fg_backend" if kept.eq_ignore_ascii_case("auto") => "",
        "fg_backend" if kept.eq_ignore_ascii_case("sl") => "streamline",
        RT_ULTRA if kept.eq_ignore_ascii_case("off") => "",
        "ds_triggers" | "ds_haptics" if kept.eq_ignore_ascii_case("auto") => "1",
        "ds_ps5_feel" => crate::modules::gameinput::ps5_feel_choice(kept),
        "vsync" | "rt_gi_ultra" | "vignette" | "aim_vignette" | "heatwave" | "weather_fix" | "rain_fix" | "ds_touchpad_map" | "ds_triggers" | "ds_haptics" | "shader_toast" => {
            match super::lmb_config::parse_tolerant_bool(kept) {
                Some(true) => "1",
                Some(false) => "0",
                None => kept,
            }
        }
        "depth_of_field" => match super::lmb_config::parse_tolerant_bool(kept) {
            Some(true) => "on",
            Some(false) => "off",
            None => kept,
        },
        "prompts" => super::lmb_config::prompt_choice(kept).unwrap_or(kept),
        "overlay_reduce_motion" => match super::lmb_config::parse_tolerant_bool(kept) {
            Some(true) => "1",
            Some(false) => "",
            None => kept,
        },
        "frame_warp" => match kept.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "native" | "ngx" | "yes" | "reflex2" => "on",
            "0" | "off" | "false" | "no" => "",
            _ => kept,
        },
        "hdr" | "dlss_nr" => match kept.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => "1",
            "0" | "off" | "false" | "no" => "",
            _ => kept,
        },
        "pad_first_person" => match kept.to_ascii_lowercase().as_str() {
            "square+dpad_down" | "x_dpad_down" | "3" => "square_dpad_down",
            "" | "default" | "0" | "false" | "no" | "none" => "off",
            "1" => "stick_clicks",
            "2" => "steam_grip",
            _ => kept,
        },
        "overlay_hud" => super::lmb_config::hud_mode(kept).unwrap_or(kept),
        "perf_overlay_style" => super::lmb_config::perf_overlay_style_choice(kept).unwrap_or(kept),
        "overlay_style" => super::lmb_config::overlay_style_choice(kept).unwrap_or(kept),
        "panel_corner" => super::lmb_config::panel_corner_choice(kept).unwrap_or(kept),
        "sharpen_mode" => super::lmb_config::sharpen_mode_choice(kept).unwrap_or(kept),
        "display_mode" if kept.eq_ignore_ascii_case("exclusive") => "fullscreen",
        DLSS_PRESET => super::lmb_config::dlss_preset_choice(kept).unwrap_or(kept),
        _ => kept,
    }
}

fn fixed(s: &State, id: SettingId) -> bool {
    lock_reason(s, id).is_some()
}

fn pinned(s: &State, id: SettingId) -> bool {
    lock_reason(s, id).is_some_and(|reason| reason != LockReason::Unavailable)
}

struct LiveSwitch {
    var: &'static str,
    ask: fn(bool) -> Result<(), &'static str>,
    asked: fn() -> bool,
    available: fn() -> Result<(), &'static str>,
}

impl LiveSwitch {
    fn of(id: SettingId) -> Option<Self> {
        Some(match id {
            SettingId::StandaloneRtao => Self {
                var: "LARP_STANDALONE_RTAO",
                ask: larp_gpu::pt::ask_rtao,
                asked: larp_gpu::pt::rtao_asked,
                available: larp_gpu::pt::available,
            },
            SettingId::RtDistantFull => Self {
                var: "LARP_RT_DISTANT_FULL",
                ask: crate::rt_distant::set_full,
                asked: crate::rt_distant::is_full,
                available: crate::rt_distant::available,
            },
            _ => return None,
        })
    }
}

fn variable_lock(s: &State, var: &str) -> Option<LockReason> {
    s.store.lock_policy.reason(var, extra::launch_seed(var))
}

pub(super) fn lock_reason(s: &State, id: SettingId) -> Option<LockReason> {
    let by_env = |key| opt(s, key).ok().and_then(|o| store::opt_lock(s, o));
    let by_var = |var: &str| variable_lock(s, var);
    match link(id) {
        Link::Kept { .. } if id == SettingId::PerfHud => by_var("LARP_PERF_OVERLAY"),
        Link::Kept { var, .. } if id == SettingId::OverlayStyle => {
            larp_gpu::overlay::ingame::legacy_forced().then_some(LockReason::Launch).or_else(|| var.and_then(by_var))
        }
        Link::Kept { .. } if id == SettingId::HeatHaze && larp_gpu::pipeline::heatwave_pinned_off() => Some(LockReason::Launch),
        Link::Kept { var, .. } => var.and_then(by_var),
        Link::Opt { key, .. } => by_env(key),
        Link::MotionBlur => by_env(MOTION_BLUR).or_else(|| by_env(MOTION_BLUR_SCALE)),
        Link::Upscaler | Link::RayReconstruction => by_env(UPSCALER),
        Link::KbmEnabled => (crate::modules::gameinput::mouse::controls_mode() == crate::modules::gameinput::mouse::ControlsMode::Pad).then_some(LockReason::Launch),
        Link::KeyboardDriving => None,
        Link::Start { key, .. } => start_row(key).ok().and_then(|(_, row)| extra::variable(row)).and_then(by_var),
        Link::Achievements => by_var("LARP_ACHIEVEMENTS"),
        Link::Latency => by_env(REFLEX),
        Link::Canon if id == SettingId::PathTracing && path_tracing_unavailable(s) => Some(LockReason::Unavailable),
        Link::Canon if live_switch_unavailable(s, id) => Some(LockReason::Unavailable),
        Link::Canon if id == SettingId::RawBvhQuality && super::bvh_tier_forced() => Some(LockReason::Launch),
        Link::Canon => match canon_of(id) {
            Ok((_, Field::Setting(def))) => match def.backend {
                Backend::Engine(var) if var.starts_with("LARP_") => by_var(var),
                _ => None,
            },
            _ => None,
        },
        Link::Session | Link::Template => None,
    }
}

fn path_tracing_unavailable(s: &State) -> bool {
    shown(s, SettingId::PathTracing) == Some(value::PT_OFF) && larp_gpu::pt::pickable().is_err()
}

fn live_switch_unavailable(s: &State, id: SettingId) -> bool {
    LiveSwitch::of(id).is_some_and(|switch| shown(s, id) == Some(value::OFF) && (switch.available)().is_err())
}

fn bvh_tier_label(tier: u32) -> Option<&'static str> {
    Some(match tier {
        0 => "Running: Low (Tier 0)",
        1 => "Running: Medium (Tier 1)",
        2 => "Running: High (Tier 2)",
        3 => "Running: Ultra (Tier 3)",
        4 => "Running: Ultra+ (Tier 4)",
        _ => return None,
    })
}

const GI_HELD_BY_QUALITY: &str = "Held by Global illumination quality";

fn held_reason(id: SettingId) -> Option<&'static str> {
    match id {
        SettingId::PathTracing => larp_gpu::pt::suspended().map(|(_, why)| why),
        SettingId::StandaloneRtao => larp_gpu::pt::rtao_held(),
        SettingId::RtGiUltra => {
            state().as_ref().is_some_and(super::gi_ultra_held_by_quality).then_some(GI_HELD_BY_QUALITY)
        }
        _ => None,
    }
}

fn hinted(settings: Settings) -> Settings {
    static HINT_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let disabled = *HINT_DISABLED.get_or_init(|| {
        larp_gpu::overlay::ingame::hint_disabled(std::env::vars())
    });
    if disabled {
        settings.with(SettingId::BootHint, value::OFF)
    } else {
        settings
    }
}

fn kept_index(key: &str, values: &[&str], kept: &str) -> Option<usize> {
    values.iter().position(|v| v.eq_ignore_ascii_case(kept)).or_else(|| {
        let start = extra::STARTS.iter().find(|st| st.key == key)?;
        let default = start.values.first()?.0;
        if default.eq_ignore_ascii_case(kept) { values.iter().position(|v| v.is_empty()) } else { None }
    })
}

fn boot_from(s: &State) -> Settings {
    SettingId::ALL.into_iter().fold(Settings::defaults(), |settings, id| match shown(s, id) {
        Some(v) => settings.with(id, v),
        None => settings.with_unknown(id),
    })
}

pub(super) fn vignette_live() -> bool {
    larp_gpu::tonemap::vignette_switchable_at_runtime()
}

fn kept_timing(id: SettingId, takes: Takes) -> Takes {
    if id == SettingId::Vignette && vignette_live() {
        Takes::Now
    } else { takes }
}

fn timing(s: &State, id: SettingId) -> Takes {
    if id == SettingId::FrameGen
        && (super::frame_generation_needs_streamline_restart() || super::frame_generator_awaits_restart())
    {
        return Takes::Start;
    }
    match link(id) {
        Link::Kept { takes, .. } => kept_timing(id, takes),
        Link::KbmEnabled | Link::KeyboardDriving | Link::Achievements | Link::Session => Takes::Now,
        Link::Start { .. } | Link::Canon | Link::Template => {
            if id == SettingId::MixedInput {
                Takes::Now
            } else {
                id.spec().when
            }
        }
        Link::Opt { key, .. } => opt(s, key).map_or(id.spec().when, |o| takes(s.opts[o].when(s.live))),
        Link::Latency if frame_warp_on(s) => Takes::Start,
        Link::Latency => opt(s, REFLEX).map_or(id.spec().when, |o| takes(s.opts[o].when(s.live))),
        Link::MotionBlur => opt(s, MOTION_BLUR).map_or(id.spec().when, |o| takes(s.opts[o].when(s.live))),
        Link::Upscaler | Link::RayReconstruction => opt(s, UPSCALER).map_or(id.spec().when, |o| takes(s.opts[o].when(s.live))),
    }
}

/// The overlay's settings as the settings file, the menu's own file and the
/// environment have them; the catalog's defaults before the file is read.
pub fn overlay_boot() -> Settings {
    hinted(state().as_ref().map_or_else(Settings::defaults, boot_from))
}

const PRESET_SETTINGS: [SettingId; 8] = [
    SettingId::Upscaler,
    SettingId::UpscaleQuality,
    SettingId::FrameGen,
    SettingId::Reflex,
    SettingId::RayReconstruction,
    SettingId::DlssPreset,
    SettingId::RtQuality,
    SettingId::RtGiUltra,
];

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Preset {
    choice: u16,
}

impl Preset {
    pub(super) fn read(doc: &LmbDocument) -> Self {
        Self { choice: detect_template(&*BUILTIN_PRESETS, &doc.canonical_doc()) }
    }
}

enum PendingLmbEdit {
    PathTracing { mode: &'static str, crisp: bool },

    MenuValue { key: &'static str, value: Option<&'static str> },
    GameSettings(Vec<(&'static str, &'static str)>),
    Achievements(crate::achievements::AchievementsConfig),
    Canonical { section: &'static str, key: &'static str, value: Option<core::LmbValue> },
    Template { template: Option<Template>, profile: String },
}

pub(super) fn write_path_tracing(canonical: &mut LmbDoc, mode: &str, crisp: bool) {
    canonical.set("graphics", "path_tracing", mode);
    canonical.set("graphics", UPSCALER, DLSS);
    canonical.set("graphics", "ray_reconstruction", core::LmbValue::Bool(true));
    canonical.set("graphics", "rt_gi_ultra", core::LmbValue::Bool(true));
    let rt_quality = canonical.get("graphics", RT_ULTRA).and_then(core::LmbValue::as_str);
    if crisp && rt_quality.is_none_or(|rt| rt == "off") {
        canonical.set("graphics", RT_ULTRA, "crisp");
    }
}

fn apply_pending_lmb_edit(doc: &mut LmbDocument, edit: Option<PendingLmbEdit>, mark_custom: bool, pt_off: bool) {
    match edit {
        Some(PendingLmbEdit::MenuValue { key, value }) => {
            lmb_config::set_menu_value(doc, key, value);
        }
        Some(PendingLmbEdit::GameSettings(entries)) => {
            for (key, text) in entries {
                lmb_config::set_game_setting(doc, key, text);
            }
        }
        Some(PendingLmbEdit::Achievements(cfg)) => {
            lmb_config::write_achievements_config(doc, &cfg);
        }
        Some(PendingLmbEdit::Canonical { section, key, value }) => {
            let mut canonical = doc.canonical_doc();
            match value {
                Some(value) => canonical.set(section, key, value),
                None => drop(canonical.remove(section, key)),
            }
            *doc = LmbDocument::from_file_text(&canonical.to_toml());
        }
        Some(PendingLmbEdit::PathTracing { mode, crisp }) => {
            let mut canonical = doc.canonical_doc();
            write_path_tracing(&mut canonical, mode, crisp);
            *doc = LmbDocument::from_file_text(&canonical.to_toml());
        }
        Some(PendingLmbEdit::Template { template, profile }) => {
            let mut canonical = doc.canonical_doc();
            if let Some(template) = &template {
                templates::apply_preset(&mut canonical, template);
            }
            canonical.set("meta", "profile", profile.as_str());
            *doc = LmbDocument::from_file_text(&canonical.to_toml());
        }
        None => {}
    }
    if pt_off {
        let mut canonical = doc.canonical_doc();
        if canonical.get("graphics", "path_tracing").is_some() {
            canonical.set("graphics", "path_tracing", "off");
            *doc = LmbDocument::from_file_text(&canonical.to_toml());
        }
    }
    if mark_custom {
        doc.set("meta", "profile", lmb_config::LmbValue::Str("custom".to_owned()));
    }
}

fn settle_template(doc: &mut LmbDocument, all: &[Template], before: u16) -> u16 {
    let mut canonical = doc.canonical_doc();
    let after = detect_template(all, &canonical);
    if before != 0 && after == 0 {
        canonical.set("meta", "profile", "custom");
        *doc = LmbDocument::from_file_text(&canonical.to_toml());
    }
    after
}

fn should_leave_preset(s: &State, id: SettingId) -> bool {
    (PRESET_SETTINGS.contains(&id) || id == SettingId::RrMode)
        && s.store.preset.as_ref().is_some_and(|preset| preset.choice != 0)
}

pub(super) fn runs_crisp(s: &State) -> bool {
    shown(s, SettingId::RtQuality) == Some(value::RT_CRISP)
}

fn stage_lmb_persist(
    s: &mut State,
    id: SettingId,
    v: u16,
) -> Result<Option<PendingLmbEdit>, HostError> {
    let picks: Vec<usize> = match link(id) {
        Link::Kept { key, values, .. } => {
            let kept = values.get(usize::from(v)).ok_or(HostError::Rejected)?;
            let to = (!kept.is_empty()).then_some(*kept);
            store::set_cached_value(s, key, to);
            return Ok(Some(PendingLmbEdit::MenuValue { key, value: to }));
        }
        Link::KbmEnabled | Link::KeyboardDriving | Link::Start { .. } | Link::Session => return Ok(None),
        Link::Canon if id == SettingId::PathTracing && matches!(v, value::PT_LITE | value::PT_FULL) => {
            let upscaler = opt(s, UPSCALER)?;
            s.file.set(UPSCALER, DLSS_RR, s.opts[upscaler].def.page);
            let crisp = runs_crisp(s);
            let mode = if v == value::PT_FULL { "full" } else { "lite" };
            return Ok(Some(PendingLmbEdit::PathTracing { mode, crisp }));
        }
        Link::Canon => return canon_edit(id, v).map(Some),
        Link::Template => return template_edit(s, v).map(Some),
        Link::Latency => {
            let token = *LATENCY_TOKENS.get(usize::from(v)).ok_or(HostError::Rejected)?;
            let o = opt(s, REFLEX)?;
            let reflex = s.opts[o].wanted.map_or("default", |i| s.opts[o].def.choices[i].text);
            s.file.set(REFLEX, reflex, s.opts[o].def.page);
            store::set_cached_value(s, "frame_warp", (v == FRAME_WARP_CHOICE).then_some("on"));
            return Ok(Some(PendingLmbEdit::Canonical { section: "graphics", key: "latency_mode", value: Some(core::LmbValue::from(token)) }));
        }
        Link::Achievements => {
            let mut cfg = crate::achievements::config();
            cfg.enabled = v == value::ON;
            return Ok(Some(PendingLmbEdit::Achievements(cfg)));
        }
        Link::MotionBlur => {
            let (_, scale) = blur_choice(usize::from(v)).ok_or(HostError::Rejected)?;
            let blur = opt(s, MOTION_BLUR)?;
            if scale.is_some() && !s.store.ephemeral_opts.contains(MOTION_BLUR_SCALE) {
                vec![blur, opt(s, MOTION_BLUR_SCALE)?]
            } else {
                vec![blur]
            }
        }
        Link::Opt { key, .. } => vec![opt(s, key)?],
        Link::Upscaler | Link::RayReconstruction => vec![opt(s, UPSCALER)?],
    };
    let mut entries = Vec::with_capacity(picks.len());
    for o in picks {
        let opt = &s.opts[o];
        let unset = if opt.def.key == "resolution" { "match_monitor" } else { "default" };
        let text = opt.wanted.map_or(unset, |i| opt.def.choices[i].text);
        s.file.set(opt.def.key, text, opt.def.page);
        entries.push((opt.def.key, text));
    }
    Ok(Some(PendingLmbEdit::GameSettings(entries)))
}

/// The in-game overlay's view of the layer's settings: changes go through
/// the same paths as the menu and are kept in the same files.
pub struct OverlaySettings;

impl OverlayHost for OverlaySettings {
    fn apply_live_setting(
        &mut self,
        id: SettingId,
        value: u16,
        _when: Takes,
    ) -> Result<Takes, HostError> {
        let result = {
            let mut guard = state();
            let s = guard.as_mut().ok_or(HostError::Unavailable)?;
            let result = apply(s, id, value);
            if let Err(e) = result {
                tracing::warn!(?id, value, ?e, "in-game overlay: setting not applied");
            }
            result
        };
        super::audit::changed();
        result
    }

    fn persist_setting(&mut self, id: SettingId, value: u16) -> Result<(), HostError> {
        let lmb = lmb_config::active_path();
        if let Some(lmb) = lmb {
            let staged = {
                let mut guard = state();
                let s = guard.as_mut().ok_or(HostError::Unavailable)?;
                match stage_lmb_persist(s, id, value) {
                    Ok(edit) => {
                        let leave = should_leave_preset(s, id);
                        if leave {
                            s.store.preset.iter_mut().for_each(|preset| preset.choice = 0);
                        }
                        let pt_off = matches!(id, SettingId::Upscaler | SettingId::RayReconstruction | SettingId::RtGiUltra | SettingId::GraphicsPreset)
                            && s.store.canon_edits.get(&SettingId::PathTracing.index()) == Some(&value::PT_OFF);
                        Ok((edit, leave, pt_off, templates(s).to_vec()))
                    }
                    Err(e) => Err(e),
                }
            };
            return match staged {
                Ok((edit, leave, pt_off, all)) => {
                    if edit.is_none() && !leave && !pt_off {
                        return Ok(());
                    }
                    let picked = matches!(edit, Some(PendingLmbEdit::Template { .. }));
                    let settled = lmb_config::update_async_returning(&lmb, |doc| {
                        let before = detect_template(&all, &doc.canonical_doc());
                        apply_pending_lmb_edit(doc, edit, leave, pt_off);
                        settle_template(doc, &all, before)
                    });
                    let detected = match settled {
                        Ok(detected) => detected,
                        Err(e) => {
                            tracing::warn!(?id, value, %e, "in-game overlay: setting not saved");
                            return Err(HostError::Io);
                        }
                    };
                    if let Some(s) = state().as_mut() {
                        if picked {
                            s.store.template = Some(value);
                            s.store.canon_edits.clear();
                        } else {
                            s.store.template = Some(detected);
                        }
                        s.store.canon_doc = std::cell::OnceCell::new();
                    }
                    Ok(())
                }
                Err(e) => {
                    tracing::warn!(?id, value, ?e, "in-game overlay: setting not saved");
                    Err(e)
                }
            };
        }
        let mut guard = state();
        let s = guard.as_mut().ok_or(HostError::Unavailable)?;
        let result = persist(s, id, value);
        if let Err(e) = result {
            tracing::warn!(?id, value, ?e, "in-game overlay: setting not saved");
        }
        result
    }

    fn undo_last(&mut self, restored: &[(SettingId, u16)]) {
        println!("settings       overlay: undid {} change(s)", restored.len());
    }

    fn current_display_info(&self) -> DisplayInfo {
        let (width, height) = super::requested_resolution().unwrap_or((1920, 1080));
        let hdr = larp_gpu::hdr::hdr_active();
        let peak_nits = larp_gpu::tonemap::explicit_peak_nits()
            .or_else(|| larp_gpu::hdr::display_info().map(|[_, max, _]| max))
            .map_or(0, |max| max.clamp(0.0, f32::from(u16::MAX)) as u16);
        DisplayInfo {
            width,
            height,
            refresh_hz: refresh_hz(),
            vrr: larp_gpu::overlay::ingame::variable_refresh(),
            hdr,
            peak_nits,
        }
    }

    fn trigger_toast(&mut self, kind: ToastKind) {
        tracing::debug!(?kind, "in-game overlay: toast");
    }

    fn timing(&self, id: SettingId) -> Takes {
        state().as_ref().map_or(id.spec().when, |s| timing(s, id))
    }

    fn current(&self, id: SettingId) -> Option<u16> {
        state().as_ref().and_then(|s| shown(s, id))
    }

    fn custom_label(&self, id: SettingId) -> Option<larp_ingame_ui::line::Line<32>> {
        state().as_ref().and_then(|s| custom_label(s, id))
    }

    fn snapshot(&self) -> Option<Settings> {
        let mut guard = state();
        let s = guard.as_mut()?;
        reread_canon(s);
        Some(hinted(boot_from(s)))
    }

    fn saved_preset_names(&self) -> [Option<larp_ingame_ui::line::Line<32>>; larp_ingame_ui::host::SAVED_PRESET_SLOTS] {
        let mut names = [None; larp_ingame_ui::host::SAVED_PRESET_SLOTS];
        if let Some(s) = state().as_ref() {
            for (slot, name) in names.iter_mut().zip(saved_template_names(s)) {
                *slot = Some(larp_ingame_ui::line::Line::format(format_args!("{name}")));
            }
        }
        names
    }

    fn export_preset(&mut self) -> Result<larp_ingame_ui::line::Line<192>, HostError> {
        let path = lmb_config::active_path().ok_or(HostError::Unavailable)?;
        let doc = lmb_config::canonical_snapshot(&path).map_err(|_| HostError::Io)?;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let name = format!("exported-{}", crate::achievements::format_local_stamp(now).as_str());
        let file = presets_dir(&path).join(format!("{name}.toml"));
        lmb_config::write_atomic_bytes(&file, templates::export_preset(&doc, &name).as_bytes()).map_err(|e| {
            tracing::warn!(%e, file = %file.display(), "in-game overlay: preset not exported");
            HostError::Io
        })?;
        Ok(larp_ingame_ui::line::Line::format(format_args!("{name}.toml")))
    }

    fn pipeline_base(&self) -> Option<larp_ingame_ui::PipelineBase> {
        super::boot::boot_pipeline().map(|(intent, caps)| larp_ingame_ui::PipelineBase { intent, caps })
    }

    fn fixed(&self, id: SettingId) -> bool {
        state().as_ref().is_some_and(|s| fixed(s, id))
    }

    fn lock_reason(&self, id: SettingId) -> Option<LockReason> {
        state().as_ref().and_then(|s| lock_reason(s, id))
    }

    fn request_bug_bundle(&mut self) -> Result<(), HostError> {
        if larp_gpu::bug_bundle::request() { Ok(()) } else { Err(HostError::Rejected) }
    }

    fn poll_bundle_toast(&mut self) -> Option<BundleNotice> {
        larp_gpu::bug_bundle::take_notice()
    }

    fn poll_screenshot_toast(&mut self) -> Option<larp_ingame_ui::host::ScreenshotNotice> {
        larp_gpu::hdrshot::take_notice()
    }

    fn poll_achievement_toast(&mut self) -> Option<larp_ingame_ui::achievements::AchievementNotice> {
        crate::achievements::poll_toast()
    }

    fn achievements_snapshot(&self) -> Option<larp_ingame_ui::achievements::AchievementsSnapshot> {
        Some(crate::achievements::ui_snapshot())
    }

    fn set_achievement_settings(
        &mut self,
        settings: larp_ingame_ui::achievements::AchievementSettingsView,
    ) -> Result<(), HostError> {
        let cfg = crate::achievements::AchievementsConfig::from_ui_view(settings);
        crate::achievements::update_config(cfg).map_err(|e| {
            tracing::warn!(error = %e, "in-game overlay: could not persist [achievements]");
            HostError::Io
        })
    }

    fn trigger_test_achievement_toast(&mut self) -> Result<(), HostError> {
        if crate::achievements::trigger_test_toast() {
            Ok(())
        } else {
            Err(HostError::Rejected)
        }
    }

    fn held_reason(&self, id: SettingId) -> Option<&'static str> {
        held_reason(id)
    }

    fn running_bvh_tier(&self) -> Option<&'static str> {
        super::running_bvh_tier().and_then(bvh_tier_label)
    }

    fn clamped(&self, id: SettingId) -> bool {
        state().as_ref().is_some_and(|s| match link(id) {
            Link::Opt { key, .. } => opt(s, key).is_ok_and(|o| s.opts[o].is_clamped()),
            _ => false,
        })
    }

    fn exit_game(&mut self) -> bool {
        crate::modules::lifecycle::end_title("exit game", Box::new(|| {}));
        true
    }
}

fn refresh_hz() -> u16 {
    use windows_sys::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
    let mut mode = DEVMODEW { dmSize: std::mem::size_of::<DEVMODEW>() as u16, ..Default::default() };
    let read = unsafe { EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, &mut mode) };
    if read != 0 && mode.dmDisplayFrequency > 1 { u16::try_from(mode.dmDisplayFrequency).unwrap_or(u16::MAX) } else { 0 }
}


pub(super) fn custom_label(s: &State, id: SettingId) -> Option<larp_ingame_ui::line::Line<32>> {
    use larp_ingame_ui::line::Line;
    if id == SettingId::Upscaler {
        use larp_gpu::dlss;
        let selected = shown(s, id)?;
        let requested = dlss::requested_upscaler();
        if Some(selected) == upscaler_index(requested) && requested != dlss::upscaler_mode() {
            let label = dlss::active_upscaler_label();
            if label.ends_with(" (fallback)") {
                return Some(Line::format(format_args!("{label}")));
            }
        }
    }
    if shown(s, id).is_some() {
        return None;
    }
    match id {
        SettingId::Refresh => {
            let o = &s.opts[opt(s, "frame_rate").ok()?];
            let fps = o.written().map(|v| v.round() as u32)?;
            Some(Line::format(format_args!("{fps} FPS")))
        }
        SettingId::HdrPeak => {
            let o = &s.opts[opt(s, "hdr_peak_nits").ok()?];
            let nits = o.written().map(|v| v.round() as u32)?;
            if nits == 0 {
                Some(Line::format(format_args!("Display")))
            } else {
                Some(Line::format(format_args!("{nits} nits")))
            }
        }
        SettingId::HdrPaperWhite => {
            let o = &s.opts[opt(s, "hdr_game_nits").ok()?];
            let nits = o.written().map(|v| v.round() as u32)?;
            Some(Line::format(format_args!("{nits} nits")))
        }
        SettingId::CardBudget | SettingId::StreamBudget => {
            let (canon, _) = canon_of(id).ok()?;
            let mb = canon_doc(s).get(canon.section, canon.key).and_then(|v| match v { core::LmbValue::Int(n) => Some(*n), _ => None })?;
            Some(Line::format(format_args!("{mb} MB")))
        }
        SettingId::BackgroundFps => {
            let fps = canon_doc(s).get("display", "background_fps").and_then(|v| match v { core::LmbValue::Int(n) => Some(*n), _ => None })?;
            Some(Line::format(format_args!("{fps} FPS")))
        }
        SettingId::DsTriggerStrength
        | SettingId::DlssNrIntensity
        | SettingId::DlssNrStructure
        | SettingId::DlssNrTone
        | SettingId::DlssNrSkin => {
            let (canon, _) = canon_of(id).ok()?;
            let pct = canon_doc(s).get(canon.section, canon.key).and_then(|v| match v { core::LmbValue::Int(n) => Some(*n), _ => None })?;
            Some(Line::format(format_args!("{pct}%")))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
