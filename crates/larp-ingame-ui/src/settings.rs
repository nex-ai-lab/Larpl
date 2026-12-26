use larp_settings_core::pipeline::FgBackend;

// larp-game owns the option definitions. Compile its data here without adding a
// package dependency, so both settings surfaces use the same choices and timing.
#[allow(dead_code)]
#[path = "../../larp-game/src/settings.rs"]
mod game_settings;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum When {
    Now,
    Reset,
    Start,
}

impl When {
    pub fn badge(self) -> &'static str {
        match self {
            When::Now => "Live",
            When::Reset => "Resets frame",
            When::Start => "Restart needed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tab {
    Graphics,
    DisplayHdr,
    Controls,
    OverlayHud,
    Experimental,
    Achievements,
}

impl Tab {
    pub const ALL: [Tab; 6] = [
        Tab::Graphics,
        Tab::DisplayHdr,
        Tab::Controls,
        Tab::OverlayHud,
        Tab::Experimental,
        Tab::Achievements,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Tab::Graphics => "Graphics",
            Tab::DisplayHdr => "Display & HDR",
            Tab::Controls => "Controls",
            Tab::OverlayHud => "Overlay & HUD",
            Tab::Experimental => "Experimental",
            Tab::Achievements => "Achievements",
        }
    }

    pub(crate) fn short_label(self) -> &'static str {
        match self {
            Tab::Graphics => "Graphics",
            Tab::DisplayHdr => "Display",
            Tab::Controls => "Controls",
            Tab::OverlayHud => "Overlay",
            Tab::Experimental => "Labs",
            Tab::Achievements => "Achievements",
        }
    }

    pub(crate) fn shown(achievements_enabled: bool) -> &'static [Tab] {
        let all: &'static [Tab] = &Tab::ALL;
        if achievements_enabled { all } else { &all[..Tab::Achievements.index()] }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn step(self, delta: i32) -> Tab {
        let n = Tab::ALL.len() as i32;
        Tab::ALL[(self.index() as i32 + delta).rem_euclid(n) as usize]
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SettingId {
    Upscaler,
    UpscaleQuality,
    DlssPreset,
    RayReconstruction,
    RtQuality,
    PathTracing,
    StandaloneRtao,
    RtDistantFull,
    RrPreset,
    RrMode,
    FrameGen,
    StreamlineFg,
    FgCamera,
    Reflex,
    Refresh,
    Hdr,
    Exposure,
    HdrPeak,
    Sharpening,
    TextureDetail,
    MotionBlur,
    HudPlacement,
    HudScale,
    Language,
    PerfHud,
    Prompts,
    ReduceMotion,
    BootHint,
    PadChord,
    FrameWarp,
    DlssNr,
    HdrPaperWhite,
    KbmEnabled,
    KeyboardDriving,
    HeatHaze,
    DepthOfField,
    Vignette,
    Resolution,
    Vsync,
    VramLimit,
    NvapiCvv,
    RtGiUltra,
    ControlPreset,
    FirstPerson,
    TouchpadMap,
    PadFirstPerson,
    WindowMode,
    HdrBrightness,
    SharpenMode,
    DsTriggers,
    DsHaptics,
    DsPs5Feel,
    Achievements,
    AimVignette,
    PerfOverlayStyle,
    OverlayStyle,
    PerfCorner,
    ShaderToast,
    WeatherFix,
    RainFix,
    FirstPersonFov,
    LookSensitivity,
    InvertY,
    WheelInvert,
    VehicleAutoCenter,
    MixedInput,
    TextureBias,
    ViewDistance,
    SoftShadows,
    LodScale,
    Aniso16,
    HairTileShadows,
    TreeTessellation,
    DirectionalShadowQuality,
    SunShadowSharpness,
    LocalShadowQuality,
    VolumetricsQuality,
    ReflectionQuality,
    WaterQuality,
    CardBudget,
    ScalingMode,
    Taa,
    Gamma,
    StreamBudget,
    MotionBlurLimit,
    FramePacing,
    NoTearing,
    SyncInterval,
    BackgroundFps,
    HdrAuto,
    HdrTonemap,
    DsHapticsGain,
    DsTriggerStrength,
    DsTriggerRumble,
    DsSpeaker,
    DsSpeakerGain,
    DsPoliceRadio,
    DsLightbar,
    HudSpecs,
    DlssNrIntensity,
    DlssNrStructure,
    DlssNrTone,
    DlssNrSkin,
    DlssNrBuild,
    FrameWarpWithFg,
    MfgUnlocker,
    WaterDisturberOrder,
    LegacyAudioClamp,
    GraphicsPreset,
    RawTweaks,
    RawAmbientLightingQuality,
    RawDesiredFps,
    RawGlobalIlluminationQuality,
    RawGraphicsQualityPreset,
    RawLightingQuality,
    RawMirrorQuality,
    RawParticleQuality,
    RawSubsurfaceScatterQuality,
    RawTessellation,
    RawTextureQuality,
    RawAsyncComputeEnabled,
    RawAlphaTransmission,
    RawBvhQuality,
    RawDamageModelsEnabled,
    RawDecalQuality,
    RawDecorationResolutionShift,
    RawDeepsurfaceQuality,
    RawDirectionalScreenSpaceShadowQuality,
    RawFurDisplayQuality,
    RawGrassLod,
    RawHairGpuMemoryBudget,
    RawHairSimulationQuality,
    RawTexLodScaleGlobal,
    RawTexLodScaleMatHigh,
    RawTexLodScaleMatMed,
    RawTexLodScaleMatLow,
    RawTexLodScaleBuildings,
    RawTexLodScaleObjects,
    RawTexLodScaleHd,
    RawTexLodScaleOrphanHd,
    RawTexLodScaleLod,
    RawTexLodScaleSlod1,
    RawTexLodScaleSlod2,
    RawTexLodScaleSlod3,
    RawTexLodScaleSlod4,
    RawSmallCullThreshold,
    RawMaxTexUpgradesPerFrame,
    RawTextureStreamingQuality,
    RawLensFlaresScreenResDivExponent,
    RawParticleLightingQuality,
    RawPedMaxTextureQuality,
    RawPedPropMaxTextureQuality,
    RawPomQuality,
    RawRtDirectionalShadows,
    RawRtLocalShadows,
    RawRtLodLightShadows,
    RawRtDynamicShadows,
    RawShadowAlphaShadowQuality,
    RawShadowAlphaTintedShadows,
    RawShadowGrassShadows,
    RawShadowLongShadows,
    RawShadowParticleShadows,
    RawSharpenIntensity,
    RawSsroSampleCount,
    RawTransferQueuesEnabled,
    RawTreeQuality,
    RawImposterQuality,
    RawVehicleLodBias,
    RawVehicleMaxTextureQuality,
    RawVehicleHdCount,
    RawVolumetricsLightingQuality,
    RawVolumetricsRaymarchQuality,
    RawVolumetricsRaymarchResolutionUnclamped,
    RawWaterLightingQuality,
    RawWaterReflectionResX,
    RawWaterReflectionResY,
    RawWaterReflectionSsr,
    RawWaterSimulationQuality,
    RawWaterSurfaceWaveSimQuality,
    RawWaterTessellationQuality,
    RawWeaponMaxTextureQuality,
    RawWorldHeightShadowQuality,
    RawMapMsaa,
    RawVrsEnabled,
    RawTimecycleQuality,
    RawManualMipBias,
    HdrExposure,
    HdrHighlights,
    HdrShadows,
    HdrContrast,
    HdrSaturation,
    HdrHighlightSaturation,
    HdrBlowout,
    HdrBlackFloor,
    HdrVignette,
    HdrDither,
    HdrHueCorrection,
    HdrGradeStrength,
    HdrWhiteClip,
    HdrGammaCorrection,
    HdrHueProcessor,
    HdrPerChannel,
    HdrBlowoutRestoration,
    HdrSaturationCorrection,
    HdrGradeHueCorrection,
    HdrRenodxUpgrade,
    MotionBlurScale,
}

pub const SETTING_COUNT: usize = 207;

impl SettingId {
    pub const ALL: [SettingId; SETTING_COUNT] = [
        SettingId::Upscaler,
        SettingId::UpscaleQuality,
        SettingId::DlssPreset,
        SettingId::RayReconstruction,
        SettingId::RtQuality,
        SettingId::PathTracing,
        SettingId::StandaloneRtao,
        SettingId::RtDistantFull,
        SettingId::RrPreset,
        SettingId::RrMode,
        SettingId::FrameGen,
        SettingId::StreamlineFg,
        SettingId::FgCamera,
        SettingId::Reflex,
        SettingId::Refresh,
        SettingId::Hdr,
        SettingId::Exposure,
        SettingId::HdrPeak,
        SettingId::Sharpening,
        SettingId::TextureDetail,
        SettingId::MotionBlur,
        SettingId::HudPlacement,
        SettingId::HudScale,
        SettingId::Language,
        SettingId::PerfHud,
        SettingId::Prompts,
        SettingId::ReduceMotion,
        SettingId::BootHint,
        SettingId::PadChord,
        SettingId::FrameWarp,
        SettingId::DlssNr,
        SettingId::HdrPaperWhite,
        SettingId::KbmEnabled,
        SettingId::KeyboardDriving,
        SettingId::HeatHaze,
        SettingId::DepthOfField,
        SettingId::Vignette,
        SettingId::Resolution,
        SettingId::Vsync,
        SettingId::VramLimit,
        SettingId::NvapiCvv,
        SettingId::RtGiUltra,
        SettingId::ControlPreset,
        SettingId::FirstPerson,
        SettingId::TouchpadMap,
        SettingId::PadFirstPerson,
        SettingId::WindowMode,
        SettingId::HdrBrightness,
        SettingId::SharpenMode,
        SettingId::DsTriggers,
        SettingId::DsHaptics,
        SettingId::DsPs5Feel,
        SettingId::Achievements,
        SettingId::AimVignette,
        SettingId::PerfOverlayStyle,
        SettingId::OverlayStyle,
        SettingId::PerfCorner,
        SettingId::ShaderToast,
        SettingId::WeatherFix,
        SettingId::RainFix,
        SettingId::FirstPersonFov,
        SettingId::LookSensitivity,
        SettingId::InvertY,
        SettingId::WheelInvert,
        SettingId::VehicleAutoCenter,
        SettingId::MixedInput,
        SettingId::TextureBias,
        SettingId::ViewDistance,
        SettingId::SoftShadows,
        SettingId::LodScale,
        SettingId::Aniso16,
        SettingId::HairTileShadows,
        SettingId::TreeTessellation,
        SettingId::DirectionalShadowQuality,
        SettingId::SunShadowSharpness,
        SettingId::LocalShadowQuality,
        SettingId::VolumetricsQuality,
        SettingId::ReflectionQuality,
        SettingId::WaterQuality,
        SettingId::CardBudget,
        SettingId::ScalingMode,
        SettingId::Taa,
        SettingId::Gamma,
        SettingId::StreamBudget,
        SettingId::MotionBlurLimit,
        SettingId::FramePacing,
        SettingId::NoTearing,
        SettingId::SyncInterval,
        SettingId::BackgroundFps,
        SettingId::HdrAuto,
        SettingId::HdrTonemap,
        SettingId::DsHapticsGain,
        SettingId::DsTriggerStrength,
        SettingId::DsTriggerRumble,
        SettingId::DsSpeaker,
        SettingId::DsSpeakerGain,
        SettingId::DsPoliceRadio,
        SettingId::DsLightbar,
        SettingId::HudSpecs,
        SettingId::DlssNrIntensity,
        SettingId::DlssNrStructure,
        SettingId::DlssNrTone,
        SettingId::DlssNrSkin,
        SettingId::DlssNrBuild,
        SettingId::FrameWarpWithFg,
        SettingId::MfgUnlocker,
        SettingId::WaterDisturberOrder,
        SettingId::LegacyAudioClamp,
        SettingId::GraphicsPreset,
        SettingId::RawTweaks,
        SettingId::RawAmbientLightingQuality,
        SettingId::RawDesiredFps,
        SettingId::RawGlobalIlluminationQuality,
        SettingId::RawGraphicsQualityPreset,
        SettingId::RawLightingQuality,
        SettingId::RawMirrorQuality,
        SettingId::RawParticleQuality,
        SettingId::RawSubsurfaceScatterQuality,
        SettingId::RawTessellation,
        SettingId::RawTextureQuality,
        SettingId::RawAsyncComputeEnabled,
        SettingId::RawAlphaTransmission,
        SettingId::RawBvhQuality,
        SettingId::RawDamageModelsEnabled,
        SettingId::RawDecalQuality,
        SettingId::RawDecorationResolutionShift,
        SettingId::RawDeepsurfaceQuality,
        SettingId::RawDirectionalScreenSpaceShadowQuality,
        SettingId::RawFurDisplayQuality,
        SettingId::RawGrassLod,
        SettingId::RawHairGpuMemoryBudget,
        SettingId::RawHairSimulationQuality,
        SettingId::RawTexLodScaleGlobal,
        SettingId::RawTexLodScaleMatHigh,
        SettingId::RawTexLodScaleMatMed,
        SettingId::RawTexLodScaleMatLow,
        SettingId::RawTexLodScaleBuildings,
        SettingId::RawTexLodScaleObjects,
        SettingId::RawTexLodScaleHd,
        SettingId::RawTexLodScaleOrphanHd,
        SettingId::RawTexLodScaleLod,
        SettingId::RawTexLodScaleSlod1,
        SettingId::RawTexLodScaleSlod2,
        SettingId::RawTexLodScaleSlod3,
        SettingId::RawTexLodScaleSlod4,
        SettingId::RawSmallCullThreshold,
        SettingId::RawMaxTexUpgradesPerFrame,
        SettingId::RawTextureStreamingQuality,
        SettingId::RawLensFlaresScreenResDivExponent,
        SettingId::RawParticleLightingQuality,
        SettingId::RawPedMaxTextureQuality,
        SettingId::RawPedPropMaxTextureQuality,
        SettingId::RawPomQuality,
        SettingId::RawRtDirectionalShadows,
        SettingId::RawRtLocalShadows,
        SettingId::RawRtLodLightShadows,
        SettingId::RawRtDynamicShadows,
        SettingId::RawShadowAlphaShadowQuality,
        SettingId::RawShadowAlphaTintedShadows,
        SettingId::RawShadowGrassShadows,
        SettingId::RawShadowLongShadows,
        SettingId::RawShadowParticleShadows,
        SettingId::RawSharpenIntensity,
        SettingId::RawSsroSampleCount,
        SettingId::RawTransferQueuesEnabled,
        SettingId::RawTreeQuality,
        SettingId::RawImposterQuality,
        SettingId::RawVehicleLodBias,
        SettingId::RawVehicleMaxTextureQuality,
        SettingId::RawVehicleHdCount,
        SettingId::RawVolumetricsLightingQuality,
        SettingId::RawVolumetricsRaymarchQuality,
        SettingId::RawVolumetricsRaymarchResolutionUnclamped,
        SettingId::RawWaterLightingQuality,
        SettingId::RawWaterReflectionResX,
        SettingId::RawWaterReflectionResY,
        SettingId::RawWaterReflectionSsr,
        SettingId::RawWaterSimulationQuality,
        SettingId::RawWaterSurfaceWaveSimQuality,
        SettingId::RawWaterTessellationQuality,
        SettingId::RawWeaponMaxTextureQuality,
        SettingId::RawWorldHeightShadowQuality,
        SettingId::RawMapMsaa,
        SettingId::RawVrsEnabled,
        SettingId::RawTimecycleQuality,
        SettingId::RawManualMipBias,
        SettingId::HdrExposure,
        SettingId::HdrHighlights,
        SettingId::HdrShadows,
        SettingId::HdrContrast,
        SettingId::HdrSaturation,
        SettingId::HdrHighlightSaturation,
        SettingId::HdrBlowout,
        SettingId::HdrBlackFloor,
        SettingId::HdrVignette,
        SettingId::HdrDither,
        SettingId::HdrHueCorrection,
        SettingId::HdrGradeStrength,
        SettingId::HdrWhiteClip,
        SettingId::HdrGammaCorrection,
        SettingId::HdrHueProcessor,
        SettingId::HdrPerChannel,
        SettingId::HdrBlowoutRestoration,
        SettingId::HdrSaturationCorrection,
        SettingId::HdrGradeHueCorrection,
        SettingId::HdrRenodxUpgrade,
        SettingId::MotionBlurScale,
    ];

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn spec(self) -> &'static SettingSpec {
        &CATALOG[self.index()]
    }

    /// The `lmb.toml` key this row saves and the token each of its options writes there.
    pub const fn canon(self) -> Option<&'static Canon> {
        crate::canon::of(self)
    }

    pub const fn game_key(self) -> Option<&'static str> {
        match self {
            Self::RrPreset => Some("rr_preset"),
            Self::Exposure => Some("exposure"),
            Self::HudPlacement => Some("hud_placement"),
            Self::HudScale => Some("hud_scale"),
            Self::VramLimit => Some("vram_limit"),
            Self::NvapiCvv => Some("nvapi_cvv"),
            Self::Language => Some("language"),
            Self::HdrExposure => Some("hdr_exposure"),
            Self::HdrHighlights => Some("hdr_highlights"),
            Self::HdrShadows => Some("hdr_shadows"),
            Self::HdrContrast => Some("hdr_contrast"),
            Self::HdrSaturation => Some("hdr_saturation"),
            Self::HdrHighlightSaturation => Some("hdr_highlight_saturation"),
            Self::HdrBlowout => Some("hdr_blowout"),
            Self::HdrBlackFloor => Some("hdr_black_floor"),
            Self::HdrVignette => Some("hdr_vignette"),
            Self::HdrDither => Some("hdr_dither"),
            Self::HdrHueCorrection => Some("hdr_hue_correction"),
            Self::HdrGradeStrength => Some("hdr_grade_strength"),
            Self::HdrWhiteClip => Some("hdr_white_clip"),
            Self::HdrGammaCorrection => Some("hdr_gamma_correction"),
            Self::HdrHueProcessor => Some("hdr_hue_processor"),
            Self::HdrPerChannel => Some("hdr_per_channel"),
            Self::HdrBlowoutRestoration => Some("hdr_blowout_restoration"),
            Self::HdrSaturationCorrection => Some("hdr_saturation_correction"),
            Self::HdrGradeHueCorrection => Some("hdr_grade_hue_correction"),
            Self::HdrRenodxUpgrade => Some("hdr_renodx_upgrade"),
            _ => None,
        }
    }

    pub fn listed(self) -> bool {
        !UNLISTED.contains(&self)
    }

    /// True for a field of the game's settings block offered by Raw Engine Tweaks.
    pub fn is_raw(self) -> bool {
        self.canon().is_some_and(|canon| canon.section == "raw_block")
    }
}

pub const UNLISTED: [SettingId; 1] = [SettingId::DlssNr];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Toggle,
    Choice,
    Slider,
}

/// Where a row lives in `lmb.toml` and the token each option index stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Canon {
    pub section: &'static str,
    pub key: &'static str,
    pub tokens: &'static [&'static str],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SettingSpec {
    pub id: SettingId,
    pub label: &'static str,
    pub home: Tab,
    pub advanced: bool,
    pub when: When,
    pub control: Control,
    pub options: &'static [&'static str],
    pub default: u16,
    pub blurb: [&'static str; 2],
}

pub mod value {
    pub const PRESET_FIRST_SAVED: u16 = 6;
    pub const OFF: u16 = 0;
    pub const ON: u16 = 1;
    pub const UPSCALER_DLSS: u16 = 0;
    pub const UPSCALER_OFF: u16 = 3;
    pub const UPSCALER_DLSS_RR: u16 = 4;
    pub const FG_OFF: u16 = 0;
    pub const FG_2X: u16 = 1;
    pub const FG_3X: u16 = 2;
    pub const FG_4X: u16 = 3;
    pub const FG_6X: u16 = 5;
    pub const FG_BACKEND_AUTO: u16 = 0;
    pub const FG_BACKEND_OFF: u16 = 1;
    pub const FG_BACKEND_STREAMLINE: u16 = 2;
    pub const FG_CAMERA_PROJECTION: u16 = 0;
    pub const FG_CAMERA_REAL: u16 = 1;
    pub const RT_STOCK: u16 = 0;
    pub const RT_CRISP: u16 = 1;
    pub const RT_MAX: u16 = 2;
    pub const RT_AUTO: u16 = 3;
    pub const PT_OFF: u16 = 0;
    pub const PT_LITE: u16 = 1;
    pub const PT_FULL: u16 = 2;
    pub const FPS_UNLIMITED: u16 = 0;
    pub const FPS_30: u16 = 1;
    pub const FPS_40: u16 = 2;
    pub const FPS_60: u16 = 3;
    pub const FPS_120: u16 = 4;
    pub const FPS_240: u16 = 5;
    pub const HUD_OFF: u16 = 0;
    pub const HUD_COMPACT: u16 = 1;
    pub const HUD_EXPANDED: u16 = 2;
    pub const PERF_STYLE_MODERN: u16 = 0;
    pub const PERF_STYLE_CLASSIC: u16 = 1;
    pub const OVERLAY_STYLE_MODERN: u16 = 0;
    pub const OVERLAY_STYLE_CLASSIC: u16 = 1;
    pub const CORNER_TOP_RIGHT: u16 = 0;
    pub const CORNER_TOP_CENTER: u16 = 1;
    pub const CORNER_TOP_LEFT: u16 = 2;
    pub const CORNER_BOTTOM_RIGHT: u16 = 3;
    pub const CORNER_BOTTOM_LEFT: u16 = 4;
    pub const PROMPTS_AUTO: u16 = 0;
    pub const PROMPTS_XBOX: u16 = 1;
    pub const PROMPTS_PLAYSTATION: u16 = 2;
    pub const PROMPTS_KEYBOARD: u16 = 3;
    pub const PROMPTS_STEAM: u16 = 4;
    pub const WINDOW_BORDERLESS: u16 = 0;
    pub const WINDOW_FULLSCREEN: u16 = 1;
    pub const WINDOW_WINDOWED: u16 = 2;
    pub const SHARPEN_NIS: u16 = 0;
    pub const SHARPEN_CAS: u16 = 1;
    pub const PAD_FIRST_PERSON_OFF: u16 = 0;
    pub const PAD_FIRST_PERSON_SQUARE_DPAD_DOWN: u16 = 1;
    pub const PAD_FIRST_PERSON_STICKS: u16 = 2;
    pub const PAD_FIRST_PERSON_GRIP: u16 = 3;
    pub const HDR_BRIGHTNESS_NEUTRAL: u16 = 10;
}

const OFF_ON: &[&str] = &["Off", "On"];
pub const PRESET_CHOICES: &[&str] = &["Custom", "PS5 Pro", "Series X", "Series S", "Low Spec 8 GB", "High-End PC", "Saved 1", "Saved 2", "Saved 3", "Saved 4"];
pub const CUSTOM: &str = "Custom";

const fn same_key(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a.as_bytes()[i] != b.as_bytes()[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn game_def(id: SettingId) -> &'static game_settings::Setting {
    let key = id.game_key().expect("game setting key");
    let mut i = 0;
    while i < game_settings::SETTINGS.len() {
        let def = &game_settings::SETTINGS[i];
        if same_key(def.key, key) {
            return def;
        }
        i += 1;
    }
    panic!("game setting definition missing")
}

const fn game_choices<const N: usize>(id: SettingId) -> [&'static str; N] {
    let choices = game_def(id).choices;
    // The leading empty pick uses the engine's unset/default behavior.
    let mut labels = [""; N];
    let mut i = 0;
    while i < choices.len() {
        labels[i + 1] = choices[i].text;
        i += 1;
    }
    labels
}

macro_rules! game_row {
    ($id:ident, $home:ident, $control:ident, $label:literal, $first:literal, $second:literal) => {
        SettingSpec {
            id: SettingId::$id,
            label: $label,
            home: Tab::$home,
            advanced: true,
            when: match game_def(SettingId::$id).when {
                game_settings::When::Now => When::Now,
                game_settings::When::Reset => When::Reset,
                game_settings::When::Start(_) => When::Start,
            },
            control: Control::$control,
            options: &game_choices::<{ game_def(SettingId::$id).choices.len() + 1 }>(
                SettingId::$id,
            ),
            default: 0,
            blurb: [$first, $second],
        }
    };
}

pub const CATALOG: [SettingSpec; SETTING_COUNT] = [
    SettingSpec {
        id: SettingId::Upscaler,
        label: "Upscaler",
        home: Tab::Graphics,
        advanced: false,
        when: When::Reset,
        control: Control::Choice,
        options: &["DLSS", "FSR", "XeSS", "Off", "DLSS RR", "DittoSR"],
        default: 0,
        blurb: [
            "Draws fewer pixels, then rebuilds a sharp full-size image.",
            "Off keeps the game's own scaler; DLSS suits NVIDIA.",
        ],
    },
    SettingSpec {
        id: SettingId::UpscaleQuality,
        label: "Upscale Quality",
        home: Tab::Graphics,
        advanced: false,
        when: When::Reset,
        control: Control::Choice,
        options: &["Performance", "Balanced", "Quality", "Ultra Quality", "Native", "Ultra Perf"],
        default: 2,
        blurb: [
            "How far below your screen's resolution the game is drawn.",
            "Performance gives the most frames; Native keeps every pixel.",
        ],
    },
    SettingSpec {
        id: SettingId::DlssPreset,
        label: "DLSS Preset",
        home: Tab::Graphics,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Auto", "Preset J", "Preset K", "Preset L", "Preset M"],
        default: 0,
        blurb: [
            "Picks which NVIDIA image model cleans up the picture.",
            "Auto chooses a preset based on the DLSS quality mode.",
        ],
    },
    SettingSpec {
        id: SettingId::RayReconstruction,
        label: "Ray Reconstruction",
        home: Tab::Graphics,
        advanced: false,
        when: When::Reset,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Uses NVIDIA's AI to clean up ray-traced light and reflections.",
            "Needs DLSS as the upscaler.",
        ],
    },
    SettingSpec {
        id: SettingId::RtQuality,
        label: "Ray Tracing Quality",
        home: Tab::Graphics,
        advanced: false,
        when: When::Reset,
        control: Control::Choice,
        options: &["Default (stock)", "Crisp", "Max", "Auto", "Raw", "RR"],
        default: 0,
        blurb: [
            "Fine-tunes how ray-traced lighting is cleaned up each frame.",
            "Default keeps the stock look; Crisp and Max look sharper.",
        ],
    },
    SettingSpec {
        id: SettingId::PathTracing,
        label: "Path Tracing",
        home: Tab::Experimental,
        advanced: false,
        when: When::Reset,
        control: Control::Choice,
        options: &["Off", "Lite", "Full"],
        default: 0,
        blurb: [
            "Experimental: traces indirect light, and sun shadows on Full.",
            "Applies at the next frame reset with DLSS RR and Ultra GI.",
        ],
    },
    SettingSpec {
        id: SettingId::StandaloneRtao,
        label: "Standalone RTAO",
        home: Tab::Experimental,
        advanced: false,
        when: When::Reset,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Experimental: ray-traced contact shading without Path Tracing.",
            "Works with DLSS, DLAA, FSR and XeSS; Path Tracing replaces it.",
        ],
    },
    SettingSpec {
        id: SettingId::RtDistantFull,
        label: "Full-rate distant RT shadows",
        home: Tab::Experimental,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Experimental: traces far ray-traced shadows at every pixel.",
            "Changes apply straight away.",
        ],
    },
    game_row!(
        RrPreset,
        Graphics,
        Choice,
        "Ray Reconstruction Preset",
        "Chooses the DLSS Ray Reconstruction model.",
        "Default follows the engine's preset."
    ),
    SettingSpec {
        id: SettingId::RrMode,
        label: "Ray Reconstruction Mode",
        home: Tab::Graphics,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Auto", "Native", "Quality", "Balanced", "Performance", "Ultra Perf"],
        default: 0,
        blurb: [
            "How sharp the picture is while Ray Reconstruction runs.",
            "Auto follows Upscale Quality.",
        ],
    },
    SettingSpec {
        id: SettingId::FrameGen,
        label: "Frame Generation",
        home: Tab::Graphics,
        advanced: false,
        when: When::Reset,
        control: Control::Choice,
        options: &["Off", "2×", "3×", "4×", "5×", "6×"],
        default: 0,
        blurb: [
            "Adds extra frames between real ones so motion looks smoother.",
            "Adds a little input delay, so it works best above 60 FPS.",
        ],
    },
    SettingSpec {
        id: SettingId::StreamlineFg,
        label: "Frame Generation Backend",
        home: Tab::Graphics,
        advanced: false,
        when: When::Start,
        control: Control::Choice,
        options: &[
            FgBackend::Auto.label(),
            FgBackend::Off.label(),
            FgBackend::DlssStreamline.label(),
            FgBackend::DlssNgx.label(),
            FgBackend::Fsr.label(),
            FgBackend::Xess.label(),
            FgBackend::Mvfg.label(),
        ],
        default: 0,
        blurb: [
            "Auto chooses a backend for your upscaler and hardware.",
            "Applies at reset on same owner; owner switch needs restart.",
        ],
    },
    SettingSpec {
        id: SettingId::FgCamera,
        label: "FG Camera Mode",
        home: Tab::Graphics,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Projection", "Real (Default)"],
        default: 1,
        blurb: ["", ""],
    },
    SettingSpec {
        id: SettingId::Reflex,
        label: "NVIDIA Reflex",
        home: Tab::Graphics,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Off", "On", "On + Boost", "Frame Warp"],
        default: 1,
        blurb: [
            "Cuts the delay between pressing a button and seeing it happen.",
            "Boost goes a bit further at the cost of a little more power.",
        ],
    },
    SettingSpec {
        id: SettingId::Refresh,
        label: "Frame Rate Limit",
        home: Tab::DisplayHdr,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Unlimited", "30 FPS", "40 FPS", "60 FPS", "120 FPS", "240 FPS"],
        default: 0,
        blurb: [
            "Caps how many frames the game draws each second.",
            "A cap keeps motion steady and fans quieter.",
        ],
    },
    SettingSpec {
        id: SettingId::Hdr,
        label: "HDR Output",
        home: Tab::DisplayHdr,
        advanced: false,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Brighter highlights and richer colour on an HDR screen.",
            "Turn it on only if your display supports HDR.",
        ],
    },
    game_row!(
        Exposure,
        DisplayHdr,
        Slider,
        "Exposure (EV)",
        "Brightens or darkens the finished picture.",
        "Zero keeps the original brightness."
    ),
    SettingSpec {
        id: SettingId::HdrPeak,
        label: "HDR Peak Brightness",
        home: Tab::DisplayHdr,
        advanced: false,
        when: When::Now,
        control: Control::Slider,
        options: &[
            "400 nits", "500 nits", "600 nits", "700 nits", "800 nits", "900 nits", "1000 nits", "1100 nits",
            "1200 nits", "1300 nits", "1400 nits", "1500 nits", "1600 nits", "1700 nits", "1800 nits", "1900 nits",
            "2000 nits", "2100 nits", "2200 nits", "2300 nits", "2400 nits", "2500 nits", "2600 nits", "2700 nits",
            "2800 nits", "2900 nits", "3000 nits", "3100 nits", "3200 nits", "3300 nits", "3400 nits", "3500 nits",
            "3600 nits", "3700 nits", "3800 nits", "3900 nits", "4000 nits", "4100 nits", "4200 nits", "4300 nits",
            "4400 nits", "4500 nits", "4600 nits", "4700 nits", "4800 nits", "4900 nits", "5000 nits", "5100 nits",
            "5200 nits", "5300 nits", "5400 nits", "5500 nits", "5600 nits", "5700 nits", "5800 nits", "5900 nits",
            "6000 nits", "6100 nits", "6200 nits", "6300 nits", "6400 nits", "6500 nits", "6600 nits", "6700 nits",
            "6800 nits", "6900 nits", "7000 nits", "7100 nits", "7200 nits", "7300 nits", "7400 nits", "7500 nits",
            "7600 nits", "7700 nits", "7800 nits", "7900 nits", "8000 nits", "8100 nits", "8200 nits", "8300 nits",
            "8400 nits", "8500 nits", "8600 nits", "8700 nits", "8800 nits", "8900 nits", "9000 nits", "9100 nits",
            "9200 nits", "9300 nits", "9400 nits", "9500 nits", "9600 nits", "9700 nits", "9800 nits", "9900 nits",
            "10000 nits",
            "Display",
        ],
        default: 97,
        blurb: [
            "Tells the game how bright your screen can get.",
            "Match your display so highlights neither clip nor look dull.",
        ],
    },
    SettingSpec {
        id: SettingId::Sharpening,
        label: "Sharpening",
        home: Tab::Graphics,
        advanced: false,
        when: When::Now,
        control: Control::Slider,
        options: &["Off", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"],
        default: 0,
        blurb: [
            "Makes the upscaled picture look crisper.",
            "Too much can make edges look harsh.",
        ],
    },
    SettingSpec {
        id: SettingId::TextureDetail,
        label: "Texture Detail",
        home: Tab::Graphics,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Full", "1 level down", "2 levels down"],
        default: 0,
        blurb: [
            "Lower detail frees video memory and steadies the frame rate.",
            "Full keeps the highest texture detail.",
        ],
    },
    SettingSpec {
        id: SettingId::MotionBlur,
        label: "Motion Blur",
        home: Tab::Graphics,
        advanced: false,
        when: When::Reset,
        control: Control::Choice,
        options: &["Off", "25%", "50%", "75%", "100%", "150%", "200%"],
        default: 4,
        blurb: [
            "Controls how much fast movement blurs.",
            "100% is the game's standard strength.",
        ],
    },
    game_row!(
        HudPlacement,
        OverlayHud,
        Choice,
        "HUD Placement",
        "Moves the radar to the edges of an ultrawide screen.",
        "Centered keeps the original placement."
    ),
    game_row!(
        HudScale,
        OverlayHud,
        Slider,
        "HUD Scale",
        "Changes the size of the radar at the bottom left.",
        "100% keeps its original size."
    ),
    game_row!(
        Language,
        OverlayHud,
        Choice,
        "Language",
        "Sets the language for the menu and performance HUD.",
        "Default follows the system language."
    ),
    SettingSpec {
        id: SettingId::PerfHud,
        label: "Performance Overlay",
        home: Tab::OverlayHud,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Off", "Compact", "Detailed"],
        default: value::HUD_COMPACT,
        blurb: [
            "Shows frame rate and frame time on screen while you play.",
            "Press F9 to cycle it at any time.",
        ],
    },
    SettingSpec {
        id: SettingId::Prompts,
        label: "Button Prompts",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Auto", "Xbox", "PlayStation", "Keyboard", "Steam"],
        default: 0,
        blurb: [
            "Chooses which button icons the game shows.",
            "Auto follows the controller or keyboard you used last.",
        ],
    },
    SettingSpec {
        id: SettingId::ReduceMotion,
        label: "Reduce Motion",
        home: Tab::OverlayHud,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Turns off the sliding and fading animations in this menu.",
            "Changes apply straight away.",
        ],
    },
    SettingSpec {
        id: SettingId::BootHint,
        label: "Boot Hint",
        home: Tab::OverlayHud,
        advanced: true,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: [
            "Shows a short reminder of the menu keys when the game starts.",
            "It hides itself after a few seconds.",
        ],
    },
    SettingSpec {
        id: SettingId::PadChord,
        label: "Controller Menu Chord",
        home: Tab::OverlayHud,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: [
            "Off: Start and Select act instantly; F10 opens this menu.",
            "On: Start+Select also opens it, with a short wait on each press.",
        ],
    },
    SettingSpec {
        id: SettingId::FrameWarp,
        label: "Reflex 2 Frame Warp (Exp.)",
        home: Tab::Graphics,
        advanced: true,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Experimental: warps the view with late input before display.",
            "Uses native presenter (no Streamline/XeSS FG). Restart needed.",
        ],
    },
    SettingSpec {
        id: SettingId::DlssNr,
        label: "DLSS 5 Neural Rendering (Exp.)",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Experimental: relights upscaled frames with NVIDIA DLSS 5.",
            "Needs DLSS or RR and a supported driver; falls back if absent.",
        ],
    },
    SettingSpec {
        id: SettingId::HdrPaperWhite,
        label: "HDR Paper White",
        home: Tab::DisplayHdr,
        advanced: false,
        when: When::Now,
        control: Control::Slider,
        options: &[
            "80 nits", "100 nits", "120 nits", "150 nits", "180 nits", "200 nits", "203 nits",
            "220 nits", "250 nits", "300 nits", "350 nits", "400 nits", "450 nits", "500 nits",
        ],
        default: 6,
        blurb: [
            "Controls midtone and non-peak brightness in HDR.",
            "200 nits is reference; adjust live to match room lighting.",
        ],
    },
    SettingSpec {
        id: SettingId::KbmEnabled,
        label: "Mouse & Keyboard",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: [
            "Enables PC mouse and keyboard input alongside controllers.",
            "Changes apply live without restarting the game.",
        ],
    },
    SettingSpec {
        id: SettingId::KeyboardDriving,
        label: "Keyboard Driving",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Uses W/S for gas/brake and Space for handbrake while driving.",
            "Changes apply live without restarting the game.",
        ],
    },
    SettingSpec {
        id: SettingId::HeatHaze,
        label: "Heat haze",
        home: Tab::Graphics,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Enables the heat distortion effect.", "Applies to heat shimmer around vehicles and scenery."],
    },
    SettingSpec {
        id: SettingId::DepthOfField,
        label: "Depth of field",
        home: Tab::Graphics,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Enables scene depth-of-field blur.", "May change focus effects in cutscenes and gameplay."],
    },
    SettingSpec {
        id: SettingId::Vignette,
        label: "Vignette (Dark Edges)",
        home: Tab::Graphics,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Enables screen-edge darkening.", "Turn it off to remove dark edges live."],
    },
    SettingSpec {
        id: SettingId::Resolution,
        label: "Resolution",
        home: Tab::DisplayHdr,
        advanced: false,
        when: When::Start,
        control: Control::Choice,
        options: &["Match monitor", "5120x2160", "3840x2160", "5120x1440", "3840x1600", "3440x1440", "2560x1600", "2560x1440", "2560x1080", "1920x1200", "1920x1080", "1664x936", "1280x720"],
        default: 0,
        blurb: ["Sets the title display size at startup.", "Match monitor uses the launcher display size."],
    },
    SettingSpec {
        id: SettingId::Vsync,
        label: "VSync",
        home: Tab::DisplayHdr,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Synchronizes presentation to display refresh.", "Changes apply immediately."],
    },
    game_row!(
        VramLimit,
        Experimental,
        Choice,
        "Video Memory Limit",
        "Caps textures and pools at a share of the GPU's memory.",
        "Off uses the engine's normal budget."
    ),
    game_row!(
        NvapiCvv,
        Experimental,
        Choice,
        "NVAPI CPU-Visible VRAM (CVV)",
        "Uses CPU-visible VRAM on supported NVIDIA cards.",
        "Needs Resizable BAR. Restart to apply."
    ),
    SettingSpec {
        id: SettingId::RtGiUltra,
        label: "Ultra Ray-Traced GI",
        home: Tab::Experimental,
        advanced: false,
        when: When::Reset,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: [
            "Improves the quality of ray-traced indirect light.",
            "Uses more GPU time and video memory.",
        ],
    },
    SettingSpec {
        id: SettingId::ControlPreset,
        label: "Keyboard & Mouse Preset",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Stock", "Vodka", "Classic", "Custom"],
        default: 0,
        blurb: ["Selects the keyboard and mouse layout.", "Changes apply immediately."],
    },
    SettingSpec {
        id: SettingId::FirstPerson,
        label: "First-person view",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Switches the title camera. F7 also toggles it.", "Applies on foot and while driving."],
    },
    SettingSpec {
        id: SettingId::TouchpadMap,
        label: "DualSense map gestures",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Swipe to pan and pinch to zoom on the map.", "Touchpad clicks keep their normal controls."],
    },
    SettingSpec {
        id: SettingId::PadFirstPerson,
        label: "First-Person Shortcut",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Off", "Square / X + D-Pad Down", "L3 + R3", "Steam Right Grip"],
        default: value::PAD_FIRST_PERSON_OFF,
        blurb: ["Switches between first and third person on a controller.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::WindowMode,
        label: "Window Mode",
        home: Tab::DisplayHdr,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Borderless", "Fullscreen", "Windowed"],
        default: value::WINDOW_BORDERLESS,
        blurb: ["Chooses how the game window fills the screen.", "Changes apply immediately."],
    },
    SettingSpec {
        id: SettingId::HdrBrightness,
        label: "HDR Brightness",
        home: Tab::DisplayHdr,
        advanced: false,
        when: When::Now,
        control: Control::Slider,
        options: &[
            "0.50", "0.55", "0.60", "0.65", "0.70", "0.75", "0.80", "0.85", "0.90", "0.95", "1.00",
            "1.05", "1.10", "1.15", "1.20", "1.25", "1.30", "1.35", "1.40", "1.45", "1.50", "1.55",
            "1.60", "1.65", "1.70", "1.75", "1.80", "1.85", "1.90", "1.95", "2.00", "0.25", "2.50",
            "3.00", "4.00",
        ],
        default: value::HDR_BRIGHTNESS_NEUTRAL,
        blurb: [
            "Scales HDR brightness below the peak.",
            "Changes apply straight away.",
        ],
    },
    SettingSpec {
        id: SettingId::SharpenMode,
        label: "Sharpening Mode",
        home: Tab::Graphics,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["NVIDIA NIS", "FidelityFX CAS"],
        default: value::SHARPEN_CAS,
        blurb: ["Chooses the filter that sharpens the upscaled image.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DsTriggers,
        label: "DualSense Adaptive Triggers",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Adds trigger resistance and effects on a DualSense.", "Changes apply immediately."],
    },
    SettingSpec {
        id: SettingId::DsHaptics,
        label: "DualSense Haptics",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Plays game audio through the DualSense haptic motors.", "Changes apply immediately."],
    },
    SettingSpec {
        id: SettingId::DsPs5Feel,
        label: "DualSense PS5 feel",
        home: Tab::Controls,
        advanced: false,
        when: When::Start,
        control: Control::Choice,
        options: &["Auto", "On", "Off"],
        default: 0,
        blurb: [
            "Uses PS5 engine and shake tuning on PlayStation",
            "DualSense pads only. Auto disables it for Xbox controllers.",
        ],
    },
    SettingSpec {
        id: SettingId::Achievements,
        label: "Achievements",
        home: Tab::OverlayHud,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: [
            "Tracks offline achievements and shows the Achievements tab.",
            "When off, achievement capture and disk writes are disabled.",
        ],
    },
    SettingSpec {
        id: SettingId::AimVignette,
        label: "Aim & speed vignette",
        home: Tab::Graphics,
        advanced: false,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: [
            "Darkens edges when aiming or moving fast.",
            "Also off when Vignette is off. Next start.",
        ],
    },
    SettingSpec {
        id: SettingId::PerfOverlayStyle,
        label: "FPS Monitor Style",
        home: Tab::OverlayHud,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Modern", "Classic (v0.6.3)"],
        default: value::PERF_STYLE_MODERN,
        blurb: [
            "Choose the modern bar or the v0.6.3 frosted glass HUD.",
            "Classic shows feature chips and an expanded frametime graph.",
        ],
    },
    SettingSpec {
        id: SettingId::OverlayStyle,
        label: "F10 Menu Style",
        home: Tab::OverlayHud,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Modern (v0.8)", "Classic (Legacy OG)"],
        default: value::OVERLAY_STYLE_MODERN,
        blurb: [
            "Classic restores the original F10 menu with every option.",
            "Press M in it for the compact panel.",
        ],
    },
    SettingSpec {
        id: SettingId::PerfCorner,
        label: "Overlay Corner",
        home: Tab::OverlayHud,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["Top Right", "Top Center", "Top Left", "Bottom Right", "Bottom Left"],
        default: value::CORNER_TOP_RIGHT,
        blurb: [
            "Sets where the FPS monitor sits on screen.",
            "Changes apply straight away.",
        ],
    },
    SettingSpec {
        id: SettingId::ShaderToast,
        label: "Shader Compile Toast",
        home: Tab::OverlayHud,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: value::ON,
        blurb: [
            "Shows the compiling-shaders status during gameplay.",
            "Turn off to hide gameplay shader compile notices.",
        ],
    },
    SettingSpec {
        id: SettingId::WeatherFix,
        label: "Seasonal weather fix",
        home: Tab::Experimental,
        advanced: false,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: [
            "Fixes seasonal weather while keeping story weather.",
            "Chapters 1-3 are naturally dry. Takes effect next start.",
        ],
    },
    SettingSpec {
        id: SettingId::RainFix,
        label: "Free-roam rain fix",
        home: Tab::Experimental,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: [
            "Restores falling free-roam rain outside missions.",
            "Chapters 1-3 are naturally dry. Applies live.",
        ],
    },
    SettingSpec {
        id: SettingId::FirstPersonFov,
        label: "First-person FOV (Experimental)",
        home: Tab::Experimental,
        advanced: false,
        when: When::Now,
        control: Control::Slider,
        options: &["Off", "60°", "61°", "62°", "63°", "64°", "65°", "66°", "67°", "68°", "69°", "70°", "71°", "72°", "73°", "74°", "75°", "76°", "77°", "78°", "79°", "80°", "81°", "82°", "83°", "84°", "85°", "86°", "87°", "88°", "89°", "90°", "91°", "92°", "93°", "94°", "95°", "96°", "97°", "98°", "99°", "100°", "101°", "102°", "103°", "104°", "105°", "106°", "107°", "108°", "109°", "110°", "111°", "112°", "113°", "114°", "115°", "116°", "117°", "118°", "119°", "120°"],
        default: 0,
        blurb: [
            "Experimental: base horizontal first-person view at 16:9.",
            "Off keeps the game's own view. Game build 1.0.2.1 only.",
        ],
    },
    SettingSpec {
        id: SettingId::LookSensitivity,
        label: "Mouse Sensitivity",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["0.25", "0.5", "0.75", "1.0", "1.25", "1.5", "2.0", "3.0"],
        default: 3,
        blurb: ["How far the camera turns for each inch of mouse travel.", "Saved to controls.ini and applied live."],
    },
    SettingSpec {
        id: SettingId::InvertY,
        label: "Invert Mouse Y",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Moving the mouse forward looks down instead of up.", "Saved to controls.ini and applied live."],
    },
    SettingSpec {
        id: SettingId::WheelInvert,
        label: "Invert Mouse Wheel",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Flips the scroll direction for weapon and radio wheels.", "Saved to controls.ini and applied live."],
    },
    SettingSpec {
        id: SettingId::VehicleAutoCenter,
        label: "Vehicle Camera Auto-Center",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Choice,
        options: &["On", "Auto (1.5 s)", "Off"],
        default: 0,
        blurb: ["Whether the driving camera swings back behind the car.", "Auto waits 1.5 s after you move the mouse."],
    },
    SettingSpec {
        id: SettingId::MixedInput,
        label: "Mixed Input",
        home: Tab::Controls,
        advanced: false,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Lets a pad and mouse and keyboard play at the same time.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::TextureBias,
        label: "Texture LOD Bias",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Auto", "0", "0.25", "0.5", "0.75", "1", "1.25", "1.5", "2"],
        default: 0,
        blurb: ["Higher values pick sharper texture levels sooner.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::ViewDistance,
        label: "View Distance",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["75%", "100%", "125%", "150%"],
        default: 1,
        blurb: ["How far out the game keeps full scenery detail.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::SoftShadows,
        label: "Soft Shadows",
        home: Tab::Graphics,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Softness of shadow edges; Default keeps the title's.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::LodScale,
        label: "Level of Detail Scale",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4"],
        default: 0,
        blurb: ["Scales how soon distant models switch detail.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::Aniso16,
        label: "16x Anisotropic Filtering",
        home: Tab::Graphics,
        advanced: true,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Keeps textures sharp at steep viewing angles.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::HairTileShadows,
        label: "Hair Tile Shadows",
        home: Tab::Graphics,
        advanced: true,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Self-shadowing on character hair.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::TreeTessellation,
        label: "Tree Tessellation",
        home: Tab::Graphics,
        advanced: true,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Adds geometry to tree trunks and branches.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::DirectionalShadowQuality,
        label: "Sun Shadow Quality",
        home: Tab::Graphics,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Resolution of shadows cast by the sun and moon.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::SunShadowSharpness,
        label: "Sun Shadow Sharpness",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["100%", "150%", "200%", "300%", "400%", "500%", "700%", "1000%", "2000%"],
        default: 0,
        blurb: ["Higher values narrow the blur of sun shadow edges.", "Best with Sun Shadow Quality on Ultra. Applies straight away."],
    },
    SettingSpec {
        id: SettingId::LocalShadowQuality,
        label: "Local Shadow Quality",
        home: Tab::Graphics,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Resolution of shadows from lamps and headlights.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::VolumetricsQuality,
        label: "Volumetrics Quality",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Detail of fog, haze and light shafts.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::ReflectionQuality,
        label: "Reflection Quality",
        home: Tab::Graphics,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Detail of reflections on glass, cars and water.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::WaterQuality,
        label: "Water Quality",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Detail of water surfaces and waves.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::CardBudget,
        label: "Graphics Memory Budget",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Default", "4096 MB", "6144 MB", "8192 MB", "10240 MB", "12288 MB"],
        default: 0,
        blurb: ["Video memory the game may use for its assets.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::ScalingMode,
        label: "Title Render Scale",
        home: Tab::Graphics,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Default", "1/1", "1/2", "2/3", "3/4", "4/5", "5/6", "7/8", "9/10", "11/12", "14/15", "29/30"],
        default: 0,
        blurb: ["The game's own render scale before upscaling.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::Taa,
        label: "Temporal Anti-Aliasing",
        home: Tab::Graphics,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Default", "Off", "Low", "High"],
        default: 0,
        blurb: ["The game's own TAA; upscalers replace it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::Gamma,
        label: "Gamma",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Slider,
        options: &["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30"],
        default: 15,
        blurb: ["Brightness of dark areas; 15 is the game's default.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::StreamBudget,
        label: "Streaming Budget",
        home: Tab::Graphics,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Default", "2000 MB", "3000 MB", "4000 MB", "5000 MB", "6000 MB"],
        default: 0,
        blurb: ["Memory kept for streaming the world as you move.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::MotionBlurLimit,
        label: "Motion Blur Limit",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["4", "8", "12", "16", "24", "32"],
        default: 3,
        blurb: ["Longest blur streak the game draws.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::FramePacing,
        label: "Frame Pacing",
        home: Tab::DisplayHdr,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Manual", "Auto (VRR)"],
        default: 0,
        blurb: ["Auto (VRR) caps just under a variable refresh range.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::NoTearing,
        label: "No Tearing",
        home: Tab::DisplayHdr,
        advanced: true,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Waits for the display so frames never tear.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::SyncInterval,
        label: "Sync Interval",
        home: Tab::DisplayHdr,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Default", "1", "2", "3", "4"],
        default: 0,
        blurb: ["Refreshes the game waits for between frames.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::BackgroundFps,
        label: "Background FPS",
        home: Tab::DisplayHdr,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["No cap", "10", "15", "20", "30", "40", "45", "60", "90", "120", "144", "165", "240"],
        default: 4,
        blurb: ["Frame cap while the game window is in the background.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::HdrAuto,
        label: "Auto HDR",
        home: Tab::DisplayHdr,
        advanced: true,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Turns HDR on when Windows has it on for the display.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::HdrTonemap,
        label: "HDR Tone Mapping",
        home: Tab::DisplayHdr,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game", "Off", "RenoDRT", "RenoDX", "PsychoV", "ACES", "DICE", "Reinhard"],
        default: 0,
        blurb: ["How HDR highlights are mapped to your display.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DsHapticsGain,
        label: "DualSense Haptics Gain",
        home: Tab::Controls,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["-12 dB", "-11 dB", "-10 dB", "-9 dB", "-8 dB", "-7 dB", "-6 dB", "-5 dB", "-4 dB", "-3 dB", "-2 dB", "-1 dB", "0 dB", "+1 dB", "+2 dB", "+3 dB", "+4 dB", "+5 dB", "+6 dB", "+7 dB", "+8 dB", "+9 dB", "+10 dB", "+11 dB", "+12 dB"],
        default: 12,
        blurb: ["Strength of DualSense haptic feedback.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DsTriggerStrength,
        label: "DualSense Trigger Strength",
        home: Tab::Controls,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["0%", "5%", "10%", "15%", "20%", "25%", "30%", "35%", "40%", "45%", "50%", "55%", "60%", "65%", "70%", "75%", "80%", "85%", "90%", "95%", "100%"],
        default: 20,
        blurb: ["Resistance of the adaptive triggers.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DsTriggerRumble,
        label: "DualSense Trigger Rumble",
        home: Tab::Controls,
        advanced: true,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Vibration in the adaptive triggers.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DsSpeaker,
        label: "DualSense Speaker",
        home: Tab::Controls,
        advanced: true,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Plays game sounds from the controller speaker.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DsSpeakerGain,
        label: "DualSense Speaker Gain",
        home: Tab::Controls,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["-12 dB", "-11 dB", "-10 dB", "-9 dB", "-8 dB", "-7 dB", "-6 dB", "-5 dB", "-4 dB", "-3 dB", "-2 dB", "-1 dB", "0 dB", "+1 dB", "+2 dB", "+3 dB", "+4 dB", "+5 dB", "+6 dB", "+7 dB", "+8 dB", "+9 dB", "+10 dB", "+11 dB", "+12 dB"],
        default: 12,
        blurb: ["Volume of the controller speaker.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DsPoliceRadio,
        label: "DualSense Police Radio",
        home: Tab::Controls,
        advanced: true,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Plays police scanner chatter on the controller.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DsLightbar,
        label: "DualSense Lightbar",
        home: Tab::Controls,
        advanced: true,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Lights the controller bar to match the game.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::HudSpecs,
        label: "HUD System Specs",
        home: Tab::OverlayHud,
        advanced: true,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Shows CPU and GPU names in the expanded HUD.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DlssNrIntensity,
        label: "DLSS 5 Intensity",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["0%", "5%", "10%", "15%", "20%", "25%", "30%", "35%", "40%", "45%", "50%", "55%", "60%", "65%", "70%", "75%", "80%", "85%", "90%", "95%", "100%"],
        default: 20,
        blurb: ["Overall strength of DLSS 5 neural rendering.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DlssNrStructure,
        label: "DLSS 5 Structure",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["0%", "5%", "10%", "15%", "20%", "25%", "30%", "35%", "40%", "45%", "50%", "55%", "60%", "65%", "70%", "75%", "80%", "85%", "90%", "95%", "100%"],
        default: 10,
        blurb: ["How much DLSS 5 reshapes surface detail.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DlssNrTone,
        label: "DLSS 5 Tone",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["0%", "5%", "10%", "15%", "20%", "25%", "30%", "35%", "40%", "45%", "50%", "55%", "60%", "65%", "70%", "75%", "80%", "85%", "90%", "95%", "100%"],
        default: 10,
        blurb: ["How much DLSS 5 shifts colour and contrast.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DlssNrSkin,
        label: "DLSS 5 Skin",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["0%", "5%", "10%", "15%", "20%", "25%", "30%", "35%", "40%", "45%", "50%", "55%", "60%", "65%", "70%", "75%", "80%", "85%", "90%", "95%", "100%"],
        default: 10,
        blurb: ["How much DLSS 5 changes skin rendering.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::DlssNrBuild,
        label: "DLSS 5 Model Build",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Auto", "FP8", "FP16"],
        default: 0,
        blurb: ["FP8 is faster on cards that support it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::FrameWarpWithFg,
        label: "Frame Warp with Frame Gen",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Keeps Frame Warp on when frame generation is on.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::MfgUnlocker,
        label: "Multi Frame Gen Unlocker",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Auto", "Off"],
        default: 0,
        blurb: ["Lets multi frame generation run on more cards.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::WaterDisturberOrder,
        label: "Water Disturber Order",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 1,
        blurb: ["Keeps wakes and splashes drawn in the right order.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::LegacyAudioClamp,
        label: "Legacy Audio Clamp",
        home: Tab::Experimental,
        advanced: false,
        when: When::Start,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Uses the stock 2-slot audio buffer if audio misbehaves.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::GraphicsPreset,
        label: "Graphics Preset",
        home: Tab::Graphics,
        advanced: false,
        when: When::Reset,
        control: Control::Choice,
        options: PRESET_CHOICES,
        default: 0,
        blurb: ["Loads a whole template; any edit makes it Custom.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawTweaks,
        label: "Raw Engine Tweaks",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Toggle,
        options: OFF_ON,
        default: 0,
        blurb: ["Lists every field of the game's settings block.", "Unsupported values can break the picture."],
    },
    SettingSpec {
        id: SettingId::RawAmbientLightingQuality,
        label: "Ambient lighting quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x494; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawDesiredFps,
        label: "Desired frame rate",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "30", "40", "60"],
        default: 0,
        blurb: ["Engine field 0x49c; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawGlobalIlluminationQuality,
        label: "Global illumination quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x4a8; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawGraphicsQualityPreset,
        label: "Graphics quality preset",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "0", "1", "2", "3"],
        default: 0,
        blurb: ["Engine field 0x4ac; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawLightingQuality,
        label: "Lighting quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x4b4; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawMirrorQuality,
        label: "Mirror quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x4bc; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawParticleQuality,
        label: "Particle quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x4c0; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawSubsurfaceScatterQuality,
        label: "Subsurface scattering",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x4c8; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawTessellation,
        label: "Tessellation",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x4d0; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawTextureQuality,
        label: "Texture quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x4d4; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawAsyncComputeEnabled,
        label: "Asynchronous compute",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x4f0; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawAlphaTransmission,
        label: "Light through thin surfaces",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x4f4; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawBvhQuality,
        label: "RT BVH Quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra", "Ultra+ (Tier 4)"],
        default: 0,
        blurb: ["Engine field 0x4f8; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawDamageModelsEnabled,
        label: "Damage models",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x4fc; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawDecalQuality,
        label: "Decal quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x500; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawDecorationResolutionShift,
        label: "Decoration texture shift",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "0", "1", "2", "3"],
        default: 0,
        blurb: ["Engine field 0x504; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawDeepsurfaceQuality,
        label: "Deep surface quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x508; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawDirectionalScreenSpaceShadowQuality,
        label: "Sun screen-space shadows",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0", "1", "2", "3"],
        default: 0,
        blurb: ["Engine field 0x50c; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawFurDisplayQuality,
        label: "Fur display quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x514; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawGrassLod,
        label: "Grass detail distance",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4"],
        default: 0,
        blurb: ["Engine field 0x518; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawHairGpuMemoryBudget,
        label: "Hair memory budget",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x51c; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawHairSimulationQuality,
        label: "Hair simulation quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x520; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleGlobal,
        label: "Texture distance, all",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4"],
        default: 0,
        blurb: ["Engine field 0x528; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleMatHigh,
        label: "Texture distance, high mat.",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.0625", "0.125", "0.1875", "0.25", "0.375", "0.5", "1"],
        default: 0,
        blurb: ["Engine field 0x52c; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleMatMed,
        label: "Texture distance, medium mat.",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.125", "0.25", "0.375", "0.5", "0.75", "1", "2"],
        default: 0,
        blurb: ["Engine field 0x530; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleMatLow,
        label: "Texture distance, low mat.",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4"],
        default: 0,
        blurb: ["Engine field 0x534; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleBuildings,
        label: "Texture distance, buildings",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4"],
        default: 0,
        blurb: ["Engine field 0x538; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleObjects,
        label: "Texture distance, objects",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4"],
        default: 0,
        blurb: ["Engine field 0x53c; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleHd,
        label: "Texture distance, HD models",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4"],
        default: 0,
        blurb: ["Engine field 0x540; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleOrphanHd,
        label: "Texture distance, lone HD",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.25", "0.5", "0.75", "1", "1.5", "2", "4"],
        default: 0,
        blurb: ["Engine field 0x544; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleLod,
        label: "Texture distance, distant",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0.5", "1", "1.5", "2", "3", "4", "8"],
        default: 0,
        blurb: ["Engine field 0x548; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleSlod1,
        label: "Texture distance, far 1",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "1", "2", "3", "4", "6", "8", "16"],
        default: 0,
        blurb: ["Engine field 0x54c; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleSlod2,
        label: "Texture distance, far 2",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "2", "4", "6", "8", "12", "16", "32"],
        default: 0,
        blurb: ["Engine field 0x550; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleSlod3,
        label: "Texture distance, far 3",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "4", "8", "12", "16", "24", "32", "64"],
        default: 0,
        blurb: ["Engine field 0x554; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTexLodScaleSlod4,
        label: "Texture distance, far 4",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "8", "16", "24", "32", "48", "64", "128"],
        default: 0,
        blurb: ["Engine field 0x558; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawSmallCullThreshold,
        label: "Small object cull size",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0", "0.5", "1", "2", "4"],
        default: 0,
        blurb: ["Engine field 0x55c; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawMaxTexUpgradesPerFrame,
        label: "Texture upgrades a frame",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "1", "2", "5", "10", "20", "40"],
        default: 0,
        blurb: ["Engine field 0x560; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTextureStreamingQuality,
        label: "Texture streaming quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x564; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawLensFlaresScreenResDivExponent,
        label: "Lens flare resolution shift",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "0", "1", "2", "3", "4"],
        default: 0,
        blurb: ["Engine field 0x568; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawParticleLightingQuality,
        label: "Particle lighting quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x578; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawPedMaxTextureQuality,
        label: "People texture limit",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x57c; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawPedPropMaxTextureQuality,
        label: "People props texture limit",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x580; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawPomQuality,
        label: "Parallax occlusion quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x584; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawRtDirectionalShadows,
        label: "Ray-traced sun shadows",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x588; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawRtLocalShadows,
        label: "Ray-traced local shadows",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x58c; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawRtLodLightShadows,
        label: "Ray-traced distant lights",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x590; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawRtDynamicShadows,
        label: "Ray-traced moving shadows",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x591; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawShadowAlphaShadowQuality,
        label: "See-through shadow quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x59c; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawShadowAlphaTintedShadows,
        label: "Tinted see-through shadows",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x5a0; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawShadowGrassShadows,
        label: "Grass shadows",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x5a4; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawShadowLongShadows,
        label: "Long shadows",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x5a8; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawShadowParticleShadows,
        label: "Particle shadows",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x5a9; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawSharpenIntensity,
        label: "Sharpening strength (adv.)",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0", "0.25", "0.5", "0.75", "1", "1.25", "1.5", "2"],
        default: 0,
        blurb: ["Engine field 0x5b4; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawSsroSampleCount,
        label: "Screen-space samples",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "1", "2", "4", "8"],
        default: 0,
        blurb: ["Engine field 0x5b8; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawTransferQueuesEnabled,
        label: "Transfer queues",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x5c4; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawTreeQuality,
        label: "Tree quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x5c8; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawImposterQuality,
        label: "Imposter quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x5d0; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawVehicleLodBias,
        label: "Vehicle detail bias",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "-1", "-0.5", "0", "0.5", "1"],
        default: 0,
        blurb: ["Engine field 0x5d4; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawVehicleMaxTextureQuality,
        label: "Vehicle texture limit",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x5d8; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawVehicleHdCount,
        label: "High-detail vehicles",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0", "1", "2", "3", "4", "6", "8"],
        default: 0,
        blurb: ["Engine field 0x5dc; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawVolumetricsLightingQuality,
        label: "Volumetric lighting quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x5e0; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawVolumetricsRaymarchQuality,
        label: "Volumetric ray-march quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x5e4; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawVolumetricsRaymarchResolutionUnclamped,
        label: "Volumetric full resolution",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x5e8; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawWaterLightingQuality,
        label: "Water lighting quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x5ec; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawWaterReflectionResX,
        label: "Water reflection width",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "256", "512", "1024", "2048"],
        default: 0,
        blurb: ["Engine field 0x5f0; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawWaterReflectionResY,
        label: "Water reflection height",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "128", "256", "512", "1024"],
        default: 0,
        blurb: ["Engine field 0x5f4; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawWaterReflectionSsr,
        label: "Water screen-space reflection",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x5f8; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawWaterSimulationQuality,
        label: "Water simulation quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x604; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawWaterSurfaceWaveSimQuality,
        label: "Water wave simulation",
        home: Tab::Experimental,
        advanced: true,
        when: When::Reset,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x608; Game default leaves it.", "Applies at the next frame reset."],
    },
    SettingSpec {
        id: SettingId::RawWaterTessellationQuality,
        label: "Water tessellation",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x60c; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawWeaponMaxTextureQuality,
        label: "Weapon texture limit",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x610; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawWorldHeightShadowQuality,
        label: "Height-map shadow quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "0", "1", "2", "3"],
        default: 0,
        blurb: ["Engine field 0x614; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawMapMsaa,
        label: "Map multisampling",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x618; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawVrsEnabled,
        label: "Variable-rate shading",
        home: Tab::Experimental,
        advanced: true,
        when: When::Start,
        control: Control::Choice,
        options: &["Game default", "Off", "On"],
        default: 0,
        blurb: ["Engine field 0x619; Game default leaves it.", "Takes effect the next time the game starts."],
    },
    SettingSpec {
        id: SettingId::RawTimecycleQuality,
        label: "Time-of-day quality",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "Low", "Medium", "High", "Ultra"],
        default: 0,
        blurb: ["Engine field 0x61c; Game default leaves it.", "Changes apply straight away."],
    },
    SettingSpec {
        id: SettingId::RawManualMipBias,
        label: "Texture level bias",
        home: Tab::Experimental,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["Game default", "-2", "-1", "-0.5", "0", "0.5", "1"],
        default: 0,
        blurb: ["Adds to the upscaler's texture LOD bias.", "Negative sharpens. Positive softens."],
    },
    game_row!(
        HdrExposure,
        DisplayHdr,
        Slider,
        "HDR Exposure",
        "Adjusts the overall brightness of the HDR scene.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrHighlights,
        DisplayHdr,
        Slider,
        "HDR Highlights",
        "Changes brightness in the lightest parts of the scene.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrShadows,
        DisplayHdr,
        Slider,
        "HDR Shadows",
        "Changes brightness in the darkest parts of the scene.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrContrast,
        DisplayHdr,
        Slider,
        "HDR Contrast",
        "Changes the difference between light and dark tones.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrSaturation,
        DisplayHdr,
        Slider,
        "HDR Saturation",
        "Changes overall color intensity in the HDR scene.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrHighlightSaturation,
        DisplayHdr,
        Slider,
        "HDR Highlight Saturation",
        "Changes color intensity in bright highlights.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrBlowout,
        DisplayHdr,
        Slider,
        "HDR Highlight Blowout",
        "Adjusts how bright colors fade toward white.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrBlackFloor,
        DisplayHdr,
        Slider,
        "HDR Black Floor",
        "Raises the darkest black level in the HDR scene.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrVignette,
        DisplayHdr,
        Slider,
        "HDR Vignette",
        "Changes how much the edges of the picture darken.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrDither,
        DisplayHdr,
        Slider,
        "HDR Dither",
        "Adds fine noise to reduce bands in HDR gradients.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrHueCorrection,
        DisplayHdr,
        Slider,
        "HDR Hue Correction",
        "Adjusts how closely bright colors keep their hue.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrGradeStrength,
        DisplayHdr,
        Slider,
        "HDR Grade Strength",
        "Adjusts how strongly the game's color grade is applied.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrWhiteClip,
        DisplayHdr,
        Slider,
        "HDR White Clip",
        "Adjusts where the tone mapper clips bright whites.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrGammaCorrection,
        DisplayHdr,
        Choice,
        "HDR Gamma Correction",
        "Chooses the gamma correction applied to the grade.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrHueProcessor,
        DisplayHdr,
        Choice,
        "HDR Hue Processor",
        "Chooses the color model used for hue correction.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrPerChannel,
        DisplayHdr,
        Choice,
        "HDR Per-Channel Tone Mapping",
        "Tone-maps each color channel separately when enabled.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrBlowoutRestoration,
        DisplayHdr,
        Slider,
        "HDR Blowout Restoration",
        "Restores color in bright areas during tone mapping.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrSaturationCorrection,
        DisplayHdr,
        Slider,
        "HDR Saturation Correction",
        "Adjusts saturation compensation in the HDR grade.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrGradeHueCorrection,
        DisplayHdr,
        Slider,
        "HDR Grade Hue Correction",
        "Reduces hue shifts from the game's color grade.",
        "Applies live while HDR grading is active."
    ),
    game_row!(
        HdrRenodxUpgrade,
        DisplayHdr,
        Choice,
        "HDR Grade Upgrade (RenoDX)",
        "Uses RenoDX to carry the game's SDR grade into HDR.",
        "Applies live while HDR grading is active."
    ),
    SettingSpec {
        id: SettingId::MotionBlurScale,
        label: "Motion Blur Strength",
        home: Tab::Graphics,
        advanced: true,
        when: When::Now,
        control: Control::Choice,
        options: &["25%", "50%", "75%", "100%", "150%", "200%"],
        default: 3,
        blurb: [
            "Scales motion blur shutter length when Motion Blur is on.",
            "Changes apply straight away.",
        ],
    },
];

/// Returns `Some(reason)` when a row does not apply to the currently active upscaler
/// (e.g. normal DLSS-only controls under DLSS RR, or `RrMode` when DLSS RR is off).
fn rr_active(settings: &Settings) -> bool {
    let upscaler = settings.known(SettingId::Upscaler);
    upscaler == Some(value::UPSCALER_DLSS_RR)
        || (upscaler == Some(value::UPSCALER_DLSS)
            && settings.known(SettingId::RayReconstruction) == Some(value::ON))
}

pub fn rr_controls(settings: &Settings, id: SettingId) -> bool {
    rr_active(settings) && match id {
        SettingId::DlssPreset => true,
        SettingId::UpscaleQuality => settings.known(SettingId::RrMode).is_some_and(|m| m != 0),
        _ => false,
    }
}

pub fn row_disabled_reason(settings: &Settings, id: SettingId) -> Option<&'static str> {
    let upscaler = settings.known(SettingId::Upscaler);
    match id {
        SettingId::RrMode if !rr_active(settings) => Some("Needs DLSS RR"),
        SettingId::DlssPreset if rr_controls(settings, id)
            || upscaler.is_some_and(|u| u != value::UPSCALER_DLSS) => Some("DLSS only"),
        SettingId::UpscaleQuality if rr_controls(settings, id) => Some("Using RR Mode"),
        SettingId::FrameGen
            if upscaler == Some(value::UPSCALER_OFF)
                && settings.known(SettingId::FrameGen).is_none_or(|fg| fg == value::FG_OFF) =>
        {
            Some("Needs upscaler")
        }
        _ => None,
    }
}

/// Settings as a set, one bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IdSet([u64; SETTING_COUNT.div_ceil(64)]);

impl IdSet {
    pub fn contains(&self, id: SettingId) -> bool {
        self.0[id.index() / 64] & (1 << (id.index() % 64)) != 0
    }

    pub fn insert(&mut self, id: SettingId) {
        self.0[id.index() / 64] |= 1 << (id.index() % 64);
    }

    pub fn remove(&mut self, id: SettingId) {
        self.0[id.index() / 64] &= !(1 << (id.index() % 64));
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    pub fn len(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }

    pub fn iter(self) -> impl Iterator<Item = SettingId> {
        SettingId::ALL.into_iter().filter(move |&id| self.contains(id))
    }

    pub fn words(&self) -> &[u64] {
        &self.0
    }
}

impl FromIterator<SettingId> for IdSet {
    fn from_iter<I: IntoIterator<Item = SettingId>>(ids: I) -> Self {
        let mut set = Self::default();
        ids.into_iter().for_each(|id| set.insert(id));
        set
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    values: [u16; SETTING_COUNT],
    unknown: IdSet,
}

impl Default for Settings {
    fn default() -> Self {
        Self::defaults()
    }
}

impl Settings {
    pub fn defaults() -> Self {
        Self {
            values: CATALOG.map(|s| s.default),
            unknown: IdSet::default(),
        }
    }

    pub fn get(&self, id: SettingId) -> u16 {
        self.values[id.index()]
    }

    /// The value the host is known to hold, or `None` when it holds a choice this menu cannot show.
    pub fn known(&self, id: SettingId) -> Option<u16> {
        self.is_known(id).then(|| self.get(id))
    }

    pub fn is_known(&self, id: SettingId) -> bool {
        !self.unknown.contains(id)
    }

    /// Marks the host's value as a choice outside this menu's options, so it is shown and kept as is.
    pub fn with_unknown(mut self, id: SettingId) -> Self {
        self.values[id.index()] = 0;
        self.unknown.insert(id);
        self
    }

    pub fn is_on(&self, id: SettingId) -> bool {
        self.get(id) != value::OFF
    }

    pub fn set(&mut self, id: SettingId, v: u16) -> bool {
        let max = id.spec().options.len() as u16 - 1;
        let v = v.min(max);
        let changed = self.values[id.index()] != v || !self.is_known(id);
        self.values[id.index()] = v;
        self.unknown.remove(id);
        changed
    }

    pub fn with(mut self, id: SettingId, v: u16) -> Self {
        self.set(id, v);
        self
    }

    pub fn label(&self, id: SettingId) -> &'static str {
        if !self.is_known(id) {
            return CUSTOM;
        }
        match id.spec().options[usize::from(self.get(id))] {
            "" => "Default",
            text => text,
        }
    }

    pub(crate) fn blurb(&self, id: SettingId) -> &'static [&'static str] {
        if id == SettingId::FgCamera {
            return match self.known(id) {
                Some(value::FG_CAMERA_PROJECTION) => &[
                    "Warning: Projection hides camera movement from DLSS",
                    "Frame Generation and may blur the road behind cars.",
                    "Keep Real (Default) unless troubleshooting.",
                ],
                _ => &[
                    "Camera data sent to DLSS Frame Generation.",
                    "Real is the recommended default: it uses the camera",
                    "each frame was drawn with.",
                ],
            };
        }
        if id != SettingId::StreamlineFg {
            return &id.spec().blurb;
        }

        let backend = self
            .known(id)
            .and_then(|index| id.canon()?.tokens.get(usize::from(index)))
            .and_then(|token| FgBackend::from_token(token));
        match backend {
            Some(FgBackend::Off) => &["Disables frame generation.", "Restart to apply."],
            Some(FgBackend::DlssStreamline) => &[
                "Skodar runs DLSS frame generation through NVIDIA Streamline.",
                "Needs RTX and the Streamline files. Restart to apply.",
            ],
            Some(FgBackend::DlssNgx) => &[
                "Runs NVIDIA DLSS frame generation directly, up to 2×.",
                "Needs RTX 40 or 50. Restart to apply.",
            ],
            Some(FgBackend::Fsr) => &[
                "Uses AMD's frame generation on supported GPUs, up to 2×.",
                "Restart to apply.",
            ],
            Some(FgBackend::Xess) => &[
                "Uses Intel's frame generation. Intel Arc supports up to 4×.",
                "Restart to apply.",
            ],
            Some(FgBackend::Mvfg) => &[
                "Uses the game's motion to generate frames at 2×–6×.",
                "Works on RTX 40/50 without Streamline. Restart to apply.",
            ],
            Some(FgBackend::Auto) | None => &id.spec().blurb,
        }
    }

    pub fn stepped(&self, id: SettingId, delta: i32, wrap: bool) -> u16 {
        let n = id.spec().options.len() as i32;
        if !self.is_known(id) {
            return if delta > 0 { 0 } else { (n - 1) as u16 };
        }
        let v = self.get(id) as i32 + delta;
        if wrap {
            v.rem_euclid(n) as u16
        } else {
            v.clamp(0, n - 1) as u16
        }
    }
}

pub const MAX_ROWS: usize = SETTING_COUNT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    ids: [SettingId; MAX_ROWS],
    len: usize,
}

impl Rows {
    pub fn for_tab(tab: Tab, advanced: bool) -> Self {
        Self::for_view(tab, advanced, true)
    }

    /// The rows a tab lists, with the raw engine rows only while Raw Engine Tweaks is on.
    pub fn for_view(tab: Tab, advanced: bool, raw: bool) -> Self {
        let mut ids = [SettingId::Upscaler; MAX_ROWS];
        let mut len = 0;
        for s in &CATALOG {
            if s.home == tab && (advanced || !s.advanced) && s.id.listed() && (raw || !s.id.is_raw()) {
                ids[len] = s.id;
                len += 1;
            }
        }
        Self { ids, len }
    }

    /// Every listed row, on any tab and at any tier, that the shared search or the row's own label matches.
    pub fn search(query: &str, raw: bool) -> Self {
        use larp_settings_core::registry::{SearchHit, SurfaceFilter, search_settings};
        let hits = search_settings(query, raw, SurfaceFilter::F10);
        let wanted = query.trim().trim_start_matches('/').to_lowercase();
        let found = |id: SettingId| {
            id.canon().is_some_and(|canon| {
                hits.iter().any(|hit| match hit {
                    SearchHit::Setting(def) => def.section == canon.section && def.key == canon.key,
                    SearchHit::RawBlock(def) => canon.section == "raw_block" && def.key == canon.key,
                })
            })
        };
        let mut ids = [SettingId::Upscaler; MAX_ROWS];
        let mut len = 0;
        for s in &CATALOG {
            let labelled = !wanted.is_empty() && s.label.to_lowercase().contains(&wanted);
            let renodx = s.id.game_key().is_some_and(|key| {
                key.starts_with("hdr_") && matches!(wanted.as_str(), "renodx" | "lut" | "grade")
            });
            if s.id.listed() && (raw || !s.id.is_raw()) && (labelled || renodx || found(s.id)) {
                ids[len] = s.id;
                len += 1;
            }
        }
        Self { ids, len }
    }

    pub fn as_slice(&self) -> &[SettingId] {
        &self.ids[..self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_experimental_ray_tracing_switch_starts_off() {
        for (id, key, when) in [
            (SettingId::StandaloneRtao, "standalone_rtao", When::Reset),
            (SettingId::RtDistantFull, "rt_distant_full", When::Now),
        ] {
            assert!(Rows::for_tab(Tab::Experimental, false).as_slice().contains(&id));
            let spec = id.spec();
            assert_eq!((spec.id, spec.control, spec.when), (id, Control::Toggle, when));
            assert_eq!(spec.options[spec.default as usize], "Off");
            let canon = id.canon().unwrap();
            assert_eq!((canon.section, canon.key, canon.tokens), ("graphics", key, &["off", "on"][..]));
        }
    }

    #[test]
    fn no_tab_tier_or_search_offers_standalone_path_traced_gi() {
        let gi = |id: &SettingId| {
            let label = id.spec().label.to_lowercase().replace('-', " ");
            label.contains("path traced gi") || id.canon().is_some_and(|canon| canon.key == "pt_gi_only")
        };
        for tab in Tab::ALL {
            for advanced in [false, true] {
                for raw in [false, true] {
                    let rows = Rows::for_view(tab, advanced, raw);
                    assert_eq!(rows.as_slice().iter().find(|id| gi(id)), None, "{tab:?}");
                }
            }
        }
        for query in ["standalone path traced gi", "path traced gi", "pt_gi_only", "standalone"] {
            for raw in [false, true] {
                assert_eq!(Rows::search(query, raw).as_slice().iter().find(|id| gi(id)), None, "{query}");
            }
        }
        assert!(Rows::search("standalone", false).as_slice().contains(&SettingId::StandaloneRtao));
    }

    #[test]
    fn path_tracing_is_an_experimental_choice_that_starts_off() {
        assert!(Rows::for_tab(Tab::Experimental, false).as_slice().contains(&SettingId::PathTracing));
        for advanced in [false, true] {
            assert!(!Rows::for_tab(Tab::Graphics, advanced).as_slice().contains(&SettingId::PathTracing));
        }
        let spec = &CATALOG[SettingId::PathTracing.index()];
        assert_eq!((spec.options[spec.default as usize], spec.when), ("Off", When::Reset));
        for query in ["path", "tracing", "path_tracing"] {
            assert!(
                Rows::search(query, false)
                    .as_slice()
                    .contains(&SettingId::PathTracing),
                "query={query}"
            );
        }
    }


    use super::*;

    #[test]
    fn catalog_is_indexed_by_id() {
        for (i, s) in CATALOG.iter().enumerate() {
            assert_eq!(s.id.index(), i);
            assert_eq!(SettingId::ALL[i], s.id);
            assert!((s.default as usize) < s.options.len());
            if s.control == Control::Toggle {
                assert_eq!(s.options, OFF_ON);
            }
        }
    }

    #[test]
    fn every_tab_has_rows_and_each_row_lives_on_one_tab() {
        for tab in Tab::ALL {
            if tab == Tab::Achievements {
                continue;
            }
            for advanced in [false, true] {
                let rows = Rows::for_tab(tab, advanced);
                assert!(!rows.is_empty(), "{tab:?} {advanced}");
                assert!(rows.len() <= MAX_ROWS, "{tab:?} {advanced}");
            }
        }
        let listed: usize = Tab::ALL.into_iter().map(|tab| Rows::for_tab(tab, true).len()).sum();
        assert_eq!(listed, SETTING_COUNT - UNLISTED.len());
        assert!(Rows::for_tab(Tab::Graphics, false).as_slice().contains(&SettingId::StreamlineFg));
        assert!(Rows::for_tab(Tab::Graphics, false).as_slice().contains(&SettingId::RtQuality));
        assert!(Rows::for_tab(Tab::Graphics, true).as_slice().contains(&SettingId::RrMode));
        assert!(!Rows::for_tab(Tab::Graphics, false).as_slice().contains(&SettingId::RrMode));
        assert_eq!(Tab::ALL.map(Tab::label), ["Graphics", "Display & HDR", "Controls", "Overlay & HUD", "Experimental", "Achievements"]);
    }

    #[test]
    fn the_new_live_rows_carry_their_choices_and_timing() {
        assert_eq!(SettingId::TextureDetail.spec().options, &["Full", "1 level down", "2 levels down"]);
        assert_eq!(SettingId::TextureDetail.spec().when, When::Now);
        assert_eq!(SettingId::MotionBlur.spec().when, When::Reset);
        assert_eq!(SettingId::MotionBlur.spec().control, Control::Choice);
        assert_eq!(SettingId::RrMode.spec().options.len(), 6);
        assert_eq!(SettingId::RrMode.spec().home, Tab::Graphics);
        assert_eq!(SettingId::Refresh.spec().when, When::Now);
        assert_eq!(SettingId::Reflex.spec().when, When::Now);
        assert_eq!(SettingId::UpscaleQuality.spec().when, When::Reset);
    }

    #[test]
    fn streamline_frame_gen_backend_shows_the_skodar_label() {
        let id = SettingId::StreamlineFg;
        let settings = Settings::defaults().with(id, value::FG_BACKEND_STREAMLINE);
        assert_eq!(settings.label(id), "Streamline (Skodar)");
        let mvfg = id
            .canon()
            .unwrap()
            .tokens
            .iter()
            .position(|token| *token == "mvfg")
            .unwrap();
        let settings = settings.with(id, mvfg as u16);
        assert_eq!(settings.label(id), "MVFG");
        assert!(settings.blurb(id)[1].contains("without Streamline"));
    }

    #[test]
    fn simple_mode_hides_only_advanced_rows() {
        let simple = Rows::for_tab(Tab::Graphics, false);
        let advanced = Rows::for_tab(Tab::Graphics, true);
        assert!(!simple.as_slice().contains(&SettingId::DlssPreset));
        assert!(advanced.as_slice().contains(&SettingId::DlssPreset));
        assert!(simple.as_slice().contains(&SettingId::StreamlineFg));
    }

    #[test]
    fn set_clamps_and_steps_wrap_or_stop() {
        let mut s = Settings::defaults();
        assert!(s.set(SettingId::FrameGen, 9));
        assert_eq!(s.get(SettingId::FrameGen), value::FG_6X);
        assert_eq!(s.stepped(SettingId::FrameGen, 1, true), value::FG_OFF);
        assert_eq!(s.stepped(SettingId::FrameGen, 1, false), value::FG_6X);
        assert!(!s.set(SettingId::FrameGen, value::FG_6X));
    }

    #[test]
    fn frame_generation_steps_live_from_2x_to_4x_and_up_to_6x() {
        let mut s = Settings::defaults().with(SettingId::FrameGen, value::FG_2X);
        assert_eq!(s.label(SettingId::FrameGen), "2×");
        let to = s.stepped(SettingId::FrameGen, 2, false);
        assert_eq!(to, value::FG_4X);
        assert!(s.set(SettingId::FrameGen, to));
        assert_eq!(s.label(SettingId::FrameGen), "4×");
        assert_eq!(s.stepped(SettingId::FrameGen, 9, false), value::FG_6X);
        assert_eq!(SettingId::FrameGen.spec().options, &["Off", "2×", "3×", "4×", "5×", "6×"]);
    }

    #[test]
    fn an_id_set_holds_every_setting_on_its_own() {
        let mut all = IdSet::default();
        for id in SettingId::ALL {
            assert!(!all.contains(id));
            all.insert(id);
        }
        assert_eq!(all.len() as usize, SETTING_COUNT);
        assert!(all.iter().eq(SettingId::ALL));
        let last = SettingId::ALL[SETTING_COUNT - 1];
        all.remove(last);
        assert!(!all.contains(last) && all.contains(SettingId::ALL[0]));
        assert_eq!(SettingId::ALL.into_iter().collect::<IdSet>().len() as usize, SETTING_COUNT);
        assert!(IdSet::default().is_empty());
    }

    #[test]
    fn an_unknown_host_value_reads_custom_and_any_edit_replaces_it() {
        let s = Settings::defaults().with_unknown(SettingId::Refresh);
        assert_eq!(s.label(SettingId::Refresh), CUSTOM);
        assert_eq!(s.known(SettingId::Refresh), None);
        assert_eq!(s.stepped(SettingId::Refresh, 1, false), 0);
        assert_eq!(s.stepped(SettingId::Refresh, -1, false), value::FPS_240);
        let mut edited = s;
        assert!(edited.set(SettingId::Refresh, s.get(SettingId::Refresh)));
        assert_eq!(edited.known(SettingId::Refresh), Some(value::FPS_UNLIMITED));
        assert_eq!(edited.label(SettingId::Refresh), "Unlimited");
        assert_ne!(s, edited);
    }

    #[test]
    fn defaults_match_what_the_game_runs_with_nothing_saved() {
        let s = Settings::defaults();
        assert_eq!(s.label(SettingId::FrameGen), "Off");
        assert_eq!(s.label(SettingId::UpscaleQuality), "Quality");
        assert_eq!(SettingId::Upscaler.spec().options[3], "Off");
        assert_eq!(s.get(SettingId::PadChord), value::ON, "Start and Select open the quick panel");
        assert_eq!(s.label(SettingId::PadFirstPerson), "Off");
        assert_eq!(s.label(SettingId::WindowMode), "Borderless");
        assert_eq!(s.label(SettingId::HdrBrightness), "1.00");
        assert_eq!(s.label(SettingId::SharpenMode), "FidelityFX CAS");
        assert_eq!(s.label(SettingId::PerfOverlayStyle), "Modern");
        assert_eq!(s.label(SettingId::OverlayStyle), "Modern (v0.8)");
        assert_eq!(s.label(SettingId::PerfCorner), "Top Right");
        assert_eq!(s.get(SettingId::ShaderToast), value::ON);
        assert_eq!((s.get(SettingId::DsTriggers), s.get(SettingId::DsHaptics), s.get(SettingId::AimVignette)), (value::ON, value::ON, value::ON));
        assert_eq!((s.get(SettingId::WeatherFix), s.get(SettingId::RainFix)), (value::ON, value::ON));
    }

    #[test]
    fn pc_port_rows_are_honest_about_when_they_apply() {
        for (id, when) in [
            (SettingId::WindowMode, When::Now),
            (SettingId::HdrBrightness, When::Now),
            (SettingId::SharpenMode, When::Now),
            (SettingId::PadFirstPerson, When::Now),
            (SettingId::DsTriggers, When::Now),
            (SettingId::DsHaptics, When::Now),
            (SettingId::DsPs5Feel, When::Start),
            (SettingId::Vignette, When::Now),
            (SettingId::AimVignette, When::Start),
            (SettingId::WeatherFix, When::Start),
            (SettingId::RainFix, When::Now),
            (SettingId::FirstPersonFov, When::Now),
        ] {
            assert_eq!(id.spec().when, when, "{id:?}");
        }
        let brightness = SettingId::HdrBrightness.spec();
        assert_eq!(brightness.control, Control::Slider);
        assert_eq!((brightness.options.len(), brightness.options[0], brightness.options[30]), (35, "0.50", "2.00"));
        let fov = SettingId::FirstPersonFov.spec();
        assert_eq!((fov.control, fov.home, fov.default), (Control::Slider, Tab::Experimental, value::OFF));
        assert!(fov.label.contains("Experimental"));
        assert_eq!((fov.options.len(), fov.options[0], fov.options[1], fov.options[61]), (62, "Off", "60°", "120°"));
        assert_eq!(Settings::defaults().label(SettingId::FirstPersonFov), "Off");
    }

    #[test]
    fn the_controller_chord_is_a_live_controls_toggle() {
        let spec = SettingId::PadChord.spec();
        assert_eq!(spec.label, "Controller Menu Chord");
        assert_eq!((spec.home, spec.when, spec.control), (Tab::OverlayHud, When::Now, Control::Toggle));
        assert!(Rows::for_tab(Tab::OverlayHud, false).as_slice().contains(&SettingId::PadChord));
        assert!(spec.blurb[0].contains("F10") && spec.blurb[1].contains("Start+Select"));
    }

    #[test]
    fn badges_never_promise_instant_apply_for_reset_or_start() {
        assert_eq!(When::Now.badge(), "Live");
        assert_eq!(When::Reset.badge(), "Resets frame");
        assert_eq!(When::Start.badge(), "Restart needed");
        assert_eq!(SettingId::StreamlineFg.spec().when, When::Start);
        assert_eq!(SettingId::RtQuality.spec().when, When::Reset);
        assert_eq!(SettingId::PathTracing.spec().when, When::Reset);
        assert_eq!(SettingId::FrameWarp.spec().when, When::Start);
        assert_eq!(SettingId::DlssNr.spec().when, When::Start);
        assert!(Rows::for_tab(Tab::Graphics, true).as_slice().contains(&SettingId::FrameWarp));
        assert!(!Rows::for_tab(Tab::Graphics, false).as_slice().contains(&SettingId::FrameWarp));
    }

    #[test]
    fn hidden_settings_stay_out_of_tabs_and_search() {
        let hidden = [SettingId::DlssNr];
        assert_eq!(UNLISTED, hidden);
        for tab in Tab::ALL {
            for advanced in [false, true] {
                let expected: Vec<SettingId> = CATALOG
                    .iter()
                    .filter(|s| s.home == tab)
                    .filter(|s| advanced || !s.advanced)
                    .map(|s| s.id)
                    .filter(|id| !hidden.contains(id))
                    .collect();
                assert_eq!(Rows::for_tab(tab, advanced).as_slice(), expected.as_slice(), "{tab:?} {advanced}");
            }
        }
        assert!(SettingId::ALL.into_iter().filter(|&id| !id.listed()).eq(hidden));
    }

    #[test]
    fn frame_gen_shows_needs_upscaler_when_upscaler_is_off_but_allows_turning_off() {
        let mut s = Settings::defaults()
            .with(SettingId::Upscaler, value::UPSCALER_OFF)
            .with(SettingId::FrameGen, value::FG_OFF);
        assert_eq!(row_disabled_reason(&s, SettingId::FrameGen), Some("Needs upscaler"));

        // If FrameGen was already non-Off in saved config, still allow turning it Off.
        s.set(SettingId::FrameGen, value::FG_2X);
        assert_eq!(row_disabled_reason(&s, SettingId::FrameGen), None);

        // With an active upscaler (DLSS), FrameGen is enabled.
        s.set(SettingId::Upscaler, value::UPSCALER_DLSS);
        s.set(SettingId::FrameGen, value::FG_OFF);
        assert_eq!(row_disabled_reason(&s, SettingId::FrameGen), None);
    }

    #[test]
    fn fg_camera_defaults_to_real_and_its_blurb_warns_on_projection() {
        let base = Settings::defaults();
        assert_eq!(base.get(SettingId::FgCamera), value::FG_CAMERA_REAL);
        let real = base.blurb(SettingId::FgCamera).join(" ");
        assert!(real.contains("recommended default"), "{real}");
        assert!(!real.contains("Warning:"), "{real}");

        let proj = base.with(SettingId::FgCamera, value::FG_CAMERA_PROJECTION).blurb(SettingId::FgCamera).join(" ");
        assert!(proj.starts_with("Warning: Projection"), "{proj}");
        assert!(proj.contains("Real (Default)"), "{proj}");
    }

}
