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

use larp_game::hooks::Letterbox;

/// Aspect ratio threshold above 16:9 (~1.7955) to distinguish true ultrawide
/// outputs from 16:9 (1.7778) and 16:10 (1.6000) modes.
const ULTRAWIDE_ASPECT_MIN: f64 = (16.0 / 9.0) * 1.01;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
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

fn resolve_mode(primary: Option<&str>, alias: Option<&str>) -> Result<Mode, String> {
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

fn should_apply(mode: Mode, output_resolution: Option<(u32, u32)>) -> bool {
    match mode {
        Mode::Always => true,
        Mode::Off => false,
        Mode::Auto => output_resolution.is_some_and(|(w, h)| is_ultrawide_aspect(w, h)),
    }
}

/// Checks all three signature windows (`before`, `patch.old`, `after`) within
/// `image_size` and invokes `apply_patch` only if every byte matches verbatim.
fn verify_and_patch<FRead, FPatch>(
    lb: Letterbox,
    image_size: usize,
    mut read_bytes: FRead,
    mut apply_patch: FPatch,
) -> Result<(), String>
where
    FRead: FnMut(usize, usize) -> Option<Vec<u8>>,
    FPatch: FnMut(usize, &[u8], &[u8]) -> Result<(), String>,
{
    let checks: [(&str, usize, &[u8]); 3] = [
        ("before", lb.before.0, lb.before.1),
        ("patch", lb.patch.rva, lb.patch.old),
        ("after", lb.after.0, lb.after.1),
    ];
    for (name, rva, want) in checks {
        let Some(end) = rva.checked_add(want.len()) else {
            return Err(format!("{name} offset {rva:#x} overflows"));
        };
        if end > image_size {
            return Err(format!("{name} at title+{rva:#x}..{end:#x} exceeds image size {image_size:#x}"));
        }
        let Some(got) = read_bytes(rva, want.len()) else {
            return Err(format!("could not read {name} at title+{rva:#x}"));
        };
        if got.as_slice() != want {
            return Err(format!("{name} bytes at title+{rva:#x} do not match this build"));
        }
    }
    apply_patch(lb.patch.rva, lb.patch.old, lb.patch.new)
}

/// Applies the cutscene letterbox removal patch before title code runs when
/// enabled (or auto-enabled on an ultrawide output resolution).
pub fn install(blake3_hex: &str, base: usize, image_size: usize) {
    let primary = std::env::var("LARP_NO_LETTERBOX").ok();
    let alias = std::env::var("LARP_ULTRAWIDE_LETTERBOX").ok();
    let mode = match resolve_mode(primary.as_deref(), alias.as_deref()) {
        Ok(m) => m,
        Err(why) => {
            tracing::warn!("letterbox: {why}; falling back to auto");
            Mode::Auto
        }
    };
    let res = larp_core::NATIVE_OUTPUT
        .get()
        .copied()
        .or_else(larp_hle::settings::effective_resolution);
    if !should_apply(mode, res) {
        if mode == Mode::Off {
            tracing::info!("letterbox: removal disabled by env");
        }
        return;
    }

    let Some(lb) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.letterbox) else {
        tracing::debug!("letterbox: no patch entry for this build");
        return;
    };

    let result = verify_and_patch(
        lb,
        image_size,
        |rva, len| {
            // SAFETY: `rva + len <= image_size` was checked above; image is mapped
            // at `base` and no title thread is running yet.
            let slice = unsafe { core::slice::from_raw_parts((base + rva) as *const u8, len) };
            Some(slice.to_vec())
        },
        |rva, old, new| {
            // SAFETY: all 3 signature windows verified above before title threads start.
            unsafe { larp_loader::patch(base + rva, old, new) }.map_err(|e| e.to_string())
        },
    );

    match result {
        Ok(()) => {
            let reason = match (mode, res) {
                (Mode::Always, _) => "forced by env".to_owned(),
                (Mode::Auto, Some((w, h))) => format!("auto for {w}x{h} ultrawide"),
                _ => "enabled".to_owned(),
            };
            tracing::info!(
                "letterbox: cutscene letterbox bars removed at title+{:#x} ({reason})",
                lb.patch.rva
            );
        }
        Err(why) => {
            tracing::warn!("letterbox: {why}; leaving cutscene letterboxing untouched");
        }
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

    #[test]
    fn verify_and_patch_checks_all_three_windows_before_writing() {
        let lb = larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
            .and_then(|h| h.letterbox)
            .expect("1.0.2.1 letterbox entry");
        let base_rva = lb.before.0;
        let image_size = lb.after.0 + lb.after.1.len() + 16;

        let mut buf = vec![0u8; image_size - base_rva];
        buf[lb.before.0 - base_rva..lb.before.0 - base_rva + lb.before.1.len()]
            .copy_from_slice(lb.before.1);
        buf[lb.patch.rva - base_rva..lb.patch.rva - base_rva + lb.patch.old.len()]
            .copy_from_slice(lb.patch.old);
        buf[lb.after.0 - base_rva..lb.after.0 - base_rva + lb.after.1.len()]
            .copy_from_slice(lb.after.1);

        // Matching image writes `patch.new` cleanly.
        let mut applied = Vec::new();
        let res = verify_and_patch(
            lb,
            image_size,
            |rva, len| Some(buf[rva - base_rva..rva - base_rva + len].to_vec()),
            |rva, _old, new| {
                applied.push((rva, new.to_vec()));
                Ok(())
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(applied, vec![(lb.patch.rva, lb.patch.new.to_vec())]);

        // Corrupting `after` must prevent writing the patch.
        buf[lb.after.0 - base_rva] ^= 0xFF;
        applied.clear();
        let res = verify_and_patch(
            lb,
            image_size,
            |rva, len| Some(buf[rva - base_rva..rva - base_rva + len].to_vec()),
            |rva, _old, new| {
                applied.push((rva, new.to_vec()));
                Ok(())
            },
        );
        assert!(res.is_err());
        assert!(applied.is_empty());
    }
}
