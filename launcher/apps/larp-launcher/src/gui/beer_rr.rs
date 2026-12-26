use super::rows::{self, ROWS};
use larp_settings::lmb_config::LmbConfig;
use larp_settings_core::toml::LmbDoc;

pub(crate) const PILL: &str = "Beer RR (Crisp Reflections)";
pub(crate) const NEEDS_RTX: &str =
    "Beer RR needs an NVIDIA RTX GPU (it runs on DLSS Ray Reconstruction)";
pub(crate) const INACTIVE: &str = "Inactive: needs RTX + DLSS + Ray Reconstruction";

fn value(doc: &LmbDoc, key: &str) -> String {
    ROWS[rows::index(key)].value(doc)
}

pub(crate) fn is_on(doc: &LmbDoc) -> bool {
    value(doc, "rr_raw") == "on"
}

pub(crate) fn note(rt_quality: &str) -> String {
    format!(
        "Beer RR enabled: DLSS + Ray Reconstruction + RT Quality ({}) + Raw Reflections",
        ROWS[rows::index("rt_ultra")].label(rt_quality)
    )
}

pub(crate) fn enable(cfg: &mut LmbConfig) -> String {
    let rt_quality = match value(&cfg.document(), "rt_ultra").as_str() {
        "off" => "crisp".to_owned(),
        kept => kept.to_owned(),
    };
    for (key, wanted) in [
        ("upscaler", "dlss"),
        ("ray_reconstruction", "on"),
        ("rt_ultra", rt_quality.as_str()),
        ("rr_rt_blend", "off"),
        ("rr_raw", "on"),
    ] {
        ROWS[rows::index(key)].set(cfg, wanted);
    }
    note(&rt_quality)
}
