/// Opaque RT reflection denoiser shaders (`LARP_RR_RT_BLEND`, rickestrickster/larp v1.3.0-rr-release).
pub const RT_OPAQUE: [u64; 3] = include!("rr/rt_opaque.rs");
pub const RT_OPAQUE_TEMPORAL_RESOLVE: u64 = RT_OPAQUE[0];
pub const RT_OPAQUE_SPATIAL_FILTER_STD: u64 = RT_OPAQUE[1];
pub const RT_OPAQUE_SPATIAL_FILTER: u64 = RT_OPAQUE[2];

/// What `LARP_RR_RT_BLEND` asks of the [`RT_OPAQUE`] programs while DLSS-RR denoises: stock
/// only, the resolve's history weight capped (spatial filters stripped at full resolution), or all three stripped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RrRtBlend {
    Off,
    Strip(f32),
    Raw,
}

/// The stripped sibling of one [`RT_OPAQUE`] program ([`super::translate_rr_stripped`]): the
/// resolve with its history weight capped, or a spatial filter on its no-samples path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RrStrip {
    Temporal(f32),
    Spatial,
}

impl RrStrip {
    /// Whether a dispatch binds the stripped sibling: only while DLSS-RR denoises, the spatial
    /// filters only at full-resolution reflections or under [`RrRtBlend::Raw`].
    pub fn engaged(self, blend: RrRtBlend, rr_denoising: bool, full_res: bool) -> bool {
        rr_denoising
            && match self {
                Self::Temporal(_) => blend != RrRtBlend::Off,
                Self::Spatial => blend == RrRtBlend::Raw || (blend != RrRtBlend::Off && full_res),
            }
    }
}

pub fn parse_rr_rt_blend(value: Option<&str>) -> RrRtBlend {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return RrRtBlend::Off;
    };
    if raw.eq_ignore_ascii_case("default")
        || raw.eq_ignore_ascii_case("auto")
        || raw.eq_ignore_ascii_case("off")
        || raw.eq_ignore_ascii_case("stock")
    {
        return RrRtBlend::Off;
    }
    if raw.eq_ignore_ascii_case("on") || raw.eq_ignore_ascii_case("strip") {
        return RrRtBlend::Strip(0.0);
    }
    if raw.eq_ignore_ascii_case("raw") || raw.eq_ignore_ascii_case("bypass") {
        return RrRtBlend::Raw;
    }
    match raw.parse::<f32>() {
        Ok(c) if c.is_finite() && c >= 0.999 => RrRtBlend::Off,
        Ok(c) if c.is_finite() && c <= 0.0 => RrRtBlend::Raw,
        Ok(c) if c.is_finite() => RrRtBlend::Strip(c.min(0.99)),
        _ => RrRtBlend::Off,
    }
}

/// `LARP_RR_RT_BLEND` as the process started with it.
pub fn rr_rt_blend() -> RrRtBlend {
    static BLEND: std::sync::OnceLock<RrRtBlend> = std::sync::OnceLock::new();
    *BLEND.get_or_init(|| parse_rr_rt_blend(std::env::var("LARP_RR_RT_BLEND").ok().as_deref()))
}

/// The stripped sibling program `h` has under `blend`, if any.
pub fn rr_strip(h: u64, blend: RrRtBlend) -> Option<RrStrip> {
    let cap = match blend {
        RrRtBlend::Off => return None,
        RrRtBlend::Strip(cap) => cap,
        RrRtBlend::Raw => 0.0,
    };
    match h {
        RT_OPAQUE_TEMPORAL_RESOLVE => Some(RrStrip::Temporal(cap)),
        RT_OPAQUE_SPATIAL_FILTER_STD | RT_OPAQUE_SPATIAL_FILTER => Some(RrStrip::Spatial),
        _ => None,
    }
}

// BEGIN reflection ray noise scope
pub const RR_RAW_OPAQUE_SSR: u64 = 0x7168_dd78_1ca7_efb9;
pub const RR_RAW_ALPHA: u64 = 0xd2b1_69b8_2f67_ec5b;
/// Reflection RR uses the existing RR user word with a distinct slot.
pub const RR_REFLECTION_GATE_SLOT: u8 = 1;
pub const RR_GLASS_GATE_SLOT: u8 = 2;
pub const RR_WATER_GATE_SLOT: u8 = 3;

pub const fn reflection_noise_slot(program: u64) -> Option<u8> {
    match program {
        RR_RAW_OPAQUE_SSR | RR_RAW_OPAQUE | RR_RAW_MATERIAL => Some(RR_REFLECTION_GATE_SLOT),
        RR_RAW_ALPHA => Some(RR_GLASS_GATE_SLOT),
        RR_RAW_WATER | RR_RAW_WATER_SSR => Some(RR_WATER_GATE_SLOT),
        _ => None,
    }
}
// END reflection ray noise scope

pub const RR_RAW_OPAQUE: u64 = 0xfd83_93c7_f4e0_e3da;
pub const RR_RAW_WATER: u64 = 0x0494_59e0_c78e_0d50;
pub const RR_RAW_WATER_SSR: u64 = 0x1127_6d0c_8bbe_180a;
pub const RR_RAW_CULL: u64 = 0x03e3_e267_83a5_799b;
pub const RR_RAW_MATERIAL: u64 = 0xf0c9_1b4d_2578_f5bf;
pub const RR_RAW: [u64; 5] = [RR_RAW_OPAQUE, RR_RAW_WATER, RR_RAW_WATER_SSR, RR_RAW_CULL, RR_RAW_MATERIAL];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RrRaw {
    pub keep: u16,
}

// BEGIN reflection ray noise scope
impl RrRaw {
    /// Explicit cache variant for the RR-gated ray and material programs.
    pub const HASHED: Self = Self { keep: 0x8000 };

    pub const fn hashed_output(program: u64) -> bool {
        reflection_noise_slot(program).is_some()
    }
}

// END reflection ray noise scope

impl Default for RrRaw {
    fn default() -> Self {
        Self { keep: 0x444 }
    }
}

pub fn rr_raw(hash: u64) -> bool {
    RR_RAW.contains(&hash)
}
