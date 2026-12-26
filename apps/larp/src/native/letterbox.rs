//! Cutscene letterbox bar removal (`larp_game::hooks::Letterbox`, issue #65).
//!
//! Letterbox effect toggle: in retail build
//! 1.0.2.1 (`b99f876b...`), replacing the 4-byte `vmulps xmm0, xmm2, xmm0` at
//! `title+0x1914942` with `vxorps xmm0, xmm2, xmm2` zeroes the cutscene
//! letterbox bar height before `vmovlps` stores it at `title+0x1914946`.
//!
//! Activation (`LARP_NO_LETTERBOX` or alias `LARP_ULTRAWIDE_LETTERBOX`):
//! - Unset / `auto` (default): automatically enabled when the configured display
//!   output is wider than 16:9 (e.g. 21:9 `2560x1080` / `3440x1440` /
//!   `3840x1600`, 32:9 `5120x1440`).
//! - `1` / `on` / `true` / `yes` / `always`: always enabled (even on 16:9).
//! - `0` / `off` / `false` / `no`: always disabled.


/// Aspect ratio threshold above 16:9 (~1.7955) to distinguish true ultrawide
/// outputs from 16:9 (1.7778) and 16:10 (1.6000) modes.
const ULTRAWIDE_ASPECT_MIN: f64 = (16.0 / 9.0) * 1.01;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Auto,
    Always,
    Off,
}

fn parse_one(value: Option<&str>) -> Option<Result<Mode, String>> {
    let raw = value?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(match trimmed.to_ascii_lowercase().as_str() {
        "auto" => Ok(Mode::Auto),
        "1" | "on" | "true" | "yes" | "always" => Ok(Mode::Always),
        "0" | "off" | "false" | "no" => Ok(Mode::Off),
        _ => Err(format!("unrecognised letterbox setting {raw:?}")),
    })
}

pub(crate) fn resolve_mode(primary: Option<&str>, alias: Option<&str>) -> Result<Mode, String> {
    if let Some(res) = parse_one(primary) {
        return res;
    }
    if let Some(res) = parse_one(alias) {
        return res;
    }
    Ok(Mode::Auto)
}

fn is_ultrawide_aspect(width: u32, height: u32) -> bool {
    height > 0 && (f64::from(width) / f64::from(height)) > ULTRAWIDE_ASPECT_MIN
}

pub(crate) fn should_apply(mode: Mode, output_resolution: Option<(u32, u32)>) -> bool {
    match mode {
        Mode::Always => true,
        Mode::Off => false,
        Mode::Auto => output_resolution.is_some_and(|(w, h)| is_ultrawide_aspect(w, h)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_resolution_and_precedence() {
        assert_eq!(resolve_mode(None, None), Ok(Mode::Auto));
        assert_eq!(resolve_mode(Some(""), Some("")), Ok(Mode::Auto));
        assert_eq!(resolve_mode(Some("auto"), None), Ok(Mode::Auto));
        assert_eq!(resolve_mode(Some("1"), None), Ok(Mode::Always));
        assert_eq!(resolve_mode(Some("on"), None), Ok(Mode::Always));
        assert_eq!(resolve_mode(Some("0"), None), Ok(Mode::Off));
        assert_eq!(resolve_mode(Some("off"), None), Ok(Mode::Off));
        // Alias works when primary is unset or empty.
        assert_eq!(resolve_mode(None, Some("1")), Ok(Mode::Always));
        assert_eq!(resolve_mode(Some(""), Some("off")), Ok(Mode::Off));
        // Primary takes precedence over alias.
        assert_eq!(resolve_mode(Some("0"), Some("1")), Ok(Mode::Off));
        assert_eq!(resolve_mode(Some("1"), Some("0")), Ok(Mode::Always));
        assert!(resolve_mode(Some("maybe"), None).is_err());
    }

    #[test]
    fn ultrawide_aspect_detection() {
        assert!(!is_ultrawide_aspect(1920, 1080));
        assert!(!is_ultrawide_aspect(2560, 1440));
        assert!(!is_ultrawide_aspect(3840, 2160));
        assert!(!is_ultrawide_aspect(2560, 1600));
        assert!(!is_ultrawide_aspect(3440, 0));
        assert!(is_ultrawide_aspect(2560, 1080));
        assert!(is_ultrawide_aspect(3440, 1440));
        assert!(is_ultrawide_aspect(3840, 1600));
        assert!(is_ultrawide_aspect(5120, 1440));
        assert!(is_ultrawide_aspect(5120, 2160));

        assert!(!should_apply(Mode::Auto, None));
        assert!(!should_apply(Mode::Auto, Some((3840, 2160))));
        assert!(should_apply(Mode::Auto, Some((3440, 1440))));
        assert!(should_apply(Mode::Auto, Some((5120, 1440))));
        assert!(should_apply(Mode::Auto, Some((5120, 2160))));
        assert!(should_apply(Mode::Auto, Some((3840, 1600))));
        assert!(should_apply(Mode::Always, Some((1920, 1080))));
        assert!(should_apply(Mode::Always, None));
        assert!(!should_apply(Mode::Off, Some((3440, 1440))));
    }

}
