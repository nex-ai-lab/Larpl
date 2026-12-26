use super::settings::{CsBank0, cs_bank0, cs_bank0_override};

/// Whether a lane stopped by the iteration limit ([`loop_limit`]) says so:
/// with the `diagnostics` feature and `LARP_LOOP_REPORT` set (not `0`),
/// the back edge that stops it stores the program's hash and the loop
/// header's console offset into the host's report buffer
/// ([`loop_report_slot`], `shader::Shader::report_loop`), and the host says
/// each loop once (`larp-gpu`'s `loopreport`). So one run names every
/// program whose loop ends at the limit and not by its own test: a
/// translation that does not end (a value two host waves do not share), or
/// a count read from data the host has not got. The store changes the
/// translation, so the switch is part of the shader cache's key
/// ([`crate::SWITCHES`]); a pixel program with it writes a view, which the
/// card may run without early depth tests.
pub fn loop_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("LARP_LOOP_REPORT").is_some_and(|v| v != "0")
    })
}

/// `LARP_AUTO_ZERO_GS` (default ON; `0`/`off`/`false`/`no` disables): automated
/// zero-HLSL `TOPO(19)` (`RECTANGLES`) vertex shader expansion, eliminating
/// `rect_list_gs` Geometry Shaders on eligible pipelines.
pub fn auto_zero_gs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_AUTO_ZERO_GS")
            .ok()
            .as_deref()
            .map(str::trim)
            .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

pub fn parse_opt_active_flag_default(raw: &str, name: &str, default: bool) -> bool {
    let mut out = default;
    for tok in raw.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace()) {
        let tok = tok.trim();
        let Some((k, v)) = tok.split_once('=') else { continue };
        if k.trim().eq_ignore_ascii_case(name) {
            let vl = v.trim().to_ascii_lowercase();
            if matches!(vl.as_str(), "0" | "off" | "false" | "no") {
                out = false;
            } else if matches!(vl.as_str(), "1" | "on" | "true" | "yes") {
                out = true;
            }
        }
    }
    out
}

pub fn with_opt_override<R>(
    slot: &'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>,
    on: bool,
    f: impl FnOnce() -> R,
) -> R {
    struct Guard(
        &'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>,
        Option<bool>,
    );
    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.with(|o| o.set(self.1));
        }
    }
    let prev = slot.with(|o| o.replace(Some(on)));
    let _guard = Guard(slot, prev);
    f()
}

thread_local! {
    static INDIRECT_NOSPLIT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `W7-INDIRECT-NOSPLIT` is enabled (Epoch 2 default ON; `=0` disables).
pub fn indirect_nosplit_enabled() -> bool {
    static ENV_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    INDIRECT_NOSPLIT_OVERRIDE.with(|o| o.get()).unwrap_or_else(|| {
        *ENV_ENABLED.get_or_init(|| {
            parse_opt_active_flag_default(
                &std::env::var("LARP_OPT_ACTIVE").unwrap_or_default(),
                "W7-INDIRECT-NOSPLIT",
                true,
            )
        })
    })
}

pub fn with_indirect_nosplit<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&INDIRECT_NOSPLIT_OVERRIDE, on, f)
}

thread_local! {
    static W11_FLAT_TABLE_ULDC_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W11_PROMO_CBV_ULDC_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W11_ULDC_SKIP_MESH_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W11_ULDC_COMPUTE_ONLY_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W11_ULDC_NO_PROMO_GFX_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W11_ULDC_CS_S3_ONLY_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W11_ULDC_CS_S2_ONLY_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W11_PROMO_WINDOW_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W11_CS_SINGLE_ROOT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Scoped root and descriptor choices that can vary between translations in the
/// same process. An explicit false can override a stage default, so keep it
/// distinct from no override.
pub fn root_translation_overrides() -> [Option<bool>; 11] {
    let bank = cs_bank0_override();
    [
        bank.map(CsBank0::s23),
        bank.map(CsBank0::single_root),
        W11_FLAT_TABLE_ULDC_OVERRIDE.get(),
        W11_PROMO_CBV_ULDC_OVERRIDE.get(),
        W11_ULDC_SKIP_MESH_OVERRIDE.get(),
        W11_ULDC_COMPUTE_ONLY_OVERRIDE.get(),
        W11_ULDC_NO_PROMO_GFX_OVERRIDE.get(),
        W11_ULDC_CS_S3_ONLY_OVERRIDE.get(),
        W11_ULDC_CS_S2_ONLY_OVERRIDE.get(),
        W11_PROMO_WINDOW_OVERRIDE.get(),
        W11_CS_SINGLE_ROOT_OVERRIDE.get(),
    ]
}

pub fn root_overrides_active() -> bool {
    root_translation_overrides().iter().any(Option::is_some)
}

pub fn read_cs_s23_override(
    key: &'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>,
    opt_name: &str,
) -> bool {
    if let Some(v) = key.get() {
        return v;
    }
    if let Some(v) = parse_opt_active_flag(opt_name) {
        return v;
    }
    cs_bank0().s23()
}

pub fn parse_opt_active_flag(name: &str) -> Option<bool> {
    let raw = std::env::var("LARP_OPT_ACTIVE").ok()?;
    let mut found = None;
    for entry in raw.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace()) {
        let Some((k, v)) = entry.trim().split_once('=') else { continue };
        if k.trim().eq_ignore_ascii_case(name) {
            let vl = v.trim().to_ascii_lowercase();
            found = match vl.as_str() {
                "1" | "true" | "on" | "yes" => Some(true),
                "0" | "false" | "off" | "no" => Some(false),
                _ => found,
            };
        }
    }
    found
}

pub fn flat_table_uldc_override() -> Option<bool> {
    W11_FLAT_TABLE_ULDC_OVERRIDE.get()
}

pub fn flat_table_uldc_enabled() -> bool {
    read_cs_s23_override(&W11_FLAT_TABLE_ULDC_OVERRIDE, "W11-FLAT-TABLE-ULDC")
}
pub fn with_flat_table_uldc<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_FLAT_TABLE_ULDC_OVERRIDE, on, f)
}
pub fn promo_cbv_uldc_override() -> Option<bool> {
    W11_PROMO_CBV_ULDC_OVERRIDE.get()
}

pub fn promo_cbv_uldc_enabled() -> bool {
    read_cs_s23_override(&W11_PROMO_CBV_ULDC_OVERRIDE, "W11-PROMO-CBV-ULDC")
}
pub fn with_promo_cbv_uldc<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_PROMO_CBV_ULDC_OVERRIDE, on, f)
}
pub fn uldc_skip_mesh_enabled() -> bool {
    W11_ULDC_SKIP_MESH_OVERRIDE
        .get()
        .or_else(|| parse_opt_active_flag("W11-ULDC-SKIP-MESH"))
        .unwrap_or(false)
}
pub fn with_uldc_skip_mesh<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_ULDC_SKIP_MESH_OVERRIDE, on, f)
}
pub fn uldc_compute_only_enabled() -> bool {
    read_cs_s23_override(&W11_ULDC_COMPUTE_ONLY_OVERRIDE, "W11-ULDC-COMPUTE-ONLY")
}
pub fn with_uldc_compute_only<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_ULDC_COMPUTE_ONLY_OVERRIDE, on, f)
}
pub fn uldc_no_promo_gfx_enabled() -> bool {
    W11_ULDC_NO_PROMO_GFX_OVERRIDE
        .get()
        .or_else(|| parse_opt_active_flag("W11-ULDC-NO-PROMO-GFX"))
        .unwrap_or(false)
}
pub fn with_uldc_no_promo_gfx<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_ULDC_NO_PROMO_GFX_OVERRIDE, on, f)
}
pub fn uldc_cs_s3_only_enabled() -> bool {
    W11_ULDC_CS_S3_ONLY_OVERRIDE
        .get()
        .or_else(|| parse_opt_active_flag("W11-ULDC-COMPUTE-S3-ONLY"))
        .unwrap_or(false)
}
pub fn with_uldc_cs_s3_only<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_ULDC_CS_S3_ONLY_OVERRIDE, on, f)
}
pub fn uldc_cs_s2_only_enabled() -> bool {
    W11_ULDC_CS_S2_ONLY_OVERRIDE
        .get()
        .or_else(|| parse_opt_active_flag("W11-ULDC-COMPUTE-S2-ONLY"))
        .unwrap_or(false)
}
pub fn with_uldc_cs_s2_only<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_ULDC_CS_S2_ONLY_OVERRIDE, on, f)
}
pub fn promo_window_enabled() -> bool {
    read_cs_s23_override(&W11_PROMO_WINDOW_OVERRIDE, "W11-PROMO-WINDOW")
}
thread_local! {
    static STATIC_VIEW_PROMO_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static PS_SPACE4_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static PS_SPACE4_MAX_INPUTS_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static CS_SPACE4_MIN_INSTS_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Default maximum PS interpolant count (`StageIo::Ps::inputs.len()`) eligible for
/// full-table `space4` promotion. Keeps fullscreen/tiled-lighting/postfx PS (`0..=2`
/// inputs, 1 draw/f) while skipping 3D mesh G-Buffer PS (`>=4` inputs, 50-270 draws/f)
/// whose per-object material tables churn `CopyDescriptors` on every draw.
/// Selected native Blackwell mesh shaders use a separate capped SRV table.
pub const DEFAULT_PS_SPACE4_MAX_INPUTS: usize = 3;

/// Default minimum GFX10 instruction count for compute `space4` promotion.
pub const DEFAULT_CS_SPACE4_MIN_INSTS: usize = 700;

/// Pure-native Tier-3 static SRV/UAV promotion into the 1-DW `space4` descriptor table
/// (CS `t0..t31` + `u0..u15`; PS `t0..t63` + `u0..u15`). Default ON (`LARP_STATIC_VIEW_PROMO=0` disables).
pub fn static_view_promo_enabled() -> bool {
    if let Some(v) = STATIC_VIEW_PROMO_OVERRIDE.get() {
        return v;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("LARP_STATIC_VIEW_PROMO")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

pub fn with_static_view_promo<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&STATIC_VIEW_PROMO_OVERRIDE, on, f)
}

/// Pixel-shader `space4` static view promotion (`t0..t63` SRVs + `u0..u15` UAVs).
/// Default ON (`LARP_PS_SPACE4=0` disables).
pub fn ps_space4_enabled() -> bool {
    if let Some(v) = PS_SPACE4_OVERRIDE.get() {
        return v;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("LARP_PS_SPACE4")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

pub fn with_ps_space4<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&PS_SPACE4_OVERRIDE, on, f)
}

/// Maximum PS interpolant input count eligible for `space4` static-view promotion
/// (default `3`; override via `LARP_PS_SPACE4_MAX_INPUTS`, e.g. `255` for all PS).
pub fn ps_space4_max_inputs() -> usize {
    if let Some(v) = PS_SPACE4_MAX_INPUTS_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    static MAX_INPUTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_INPUTS.get_or_init(|| {
        std::env::var("LARP_PS_SPACE4_MAX_INPUTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PS_SPACE4_MAX_INPUTS)
    })
}

pub fn with_ps_space4_max_inputs<R>(max_inputs: usize, f: impl FnOnce() -> R) -> R {
    let prev = PS_SPACE4_MAX_INPUTS_OVERRIDE.replace(Some(max_inputs));
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            PS_SPACE4_MAX_INPUTS_OVERRIDE.set(self.0);
        }
    }
    let _g = Reset(prev);
    f()
}

/// Minimum GFX10 instruction count for compute `space4` promotion
/// (default `700`; override via `LARP_CS_SPACE4_MIN_INSTS`).
pub fn cs_space4_min_insts() -> usize {
    if let Some(v) = CS_SPACE4_MIN_INSTS_OVERRIDE.get() {
        return v;
    }
    static MIN_INSTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_INSTS.get_or_init(|| {
        std::env::var("LARP_CS_SPACE4_MIN_INSTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_CS_SPACE4_MIN_INSTS)
    })
}

pub fn with_cs_space4_min_insts<R>(min_insts: usize, f: impl FnOnce() -> R) -> R {
    let prev = CS_SPACE4_MIN_INSTS_OVERRIDE.replace(Some(min_insts));
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CS_SPACE4_MIN_INSTS_OVERRIDE.set(self.0);
        }
    }
    let _g = Reset(prev);
    f()
}
pub fn with_promo_window<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_PROMO_WINDOW_OVERRIDE, on, f)
}
/// Selects the dense title-sampler register ABI for graphics translations.
pub fn gfx_static_sampler_root_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| static_sampler_root_from(std::env::var("LARP_GFX_STATIC_SAMPLER_ROOT").ok().as_deref()))
}

fn static_sampler_root_from(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

pub fn cs_single_root_enabled() -> bool {
    W11_CS_SINGLE_ROOT_OVERRIDE
        .get()
        .or_else(|| parse_opt_active_flag("W11-CS-SINGLE-ROOT"))
        .unwrap_or_else(|| cs_bank0().single_root())
}
pub fn with_cs_single_root<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W11_CS_SINGLE_ROOT_OVERRIDE, on, f)
}

// BEGIN window shader scope
/// Window lighting. Bits 0..16 hold the night, 17..23 the percentage, 24..31 the distant blend.
pub const USER_WINDOW_NIGHT: u32 = 0x10d;
// END window shader scope

#[cfg(test)]
mod static_sampler_root_tests {
    use super::static_sampler_root_from;

    #[test]
    fn static_sampler_root_is_on_unless_turned_off() {
        for on in [None, Some(""), Some("1"), Some("on"), Some("yes")] {
            assert!(static_sampler_root_from(on), "{on:?}");
        }
        for off in ["0", "off", "OFF", " false ", "No"] {
            assert!(!static_sampler_root_from(Some(off)), "{off:?}");
        }
    }
}
