use std::cell::Cell;
use std::sync::OnceLock;

pub const PROGRAMS: &[u64] = &[
    0x7c64_9c42_2f62_08e4,
    0x0416_2eae_d327_d750,
    0x0d51_6ef9_c316_e80e,
    0x21da_915f_3071_c7a5,
    0x31d2_5b75_128c_30a0,
    0x5970_ee6d_bc47_ec61,
    0x6318_f669_e4f1_7d65,
    0x7a5b_7c59_1df6_8abf,
    0x7e42_3c68_e634_6a24,
    0xbe9c_4e35_19c1_360a,
    0xbfd6_18d6_a92d_6fbd,
    0xedc1_d860_ca8c_db6f,
];

pub const BLITS: &[u64] = &[0x76cf_2130_6691_cd0c, 0x6c94_8c6e_5643_0fb7];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    pub join: bool,
    pub vignette_off: bool,
}

static SETTINGS: OnceLock<Settings> = OnceLock::new();

thread_local! {
    static SETTINGS_OVERRIDE: Cell<Option<Settings>> = const { Cell::new(None) };
}

/// The host supplies both options before it opens the shader cache.
pub fn set(join: bool, vignette_off: bool) -> Settings {
    *SETTINGS.get_or_init(|| Settings { join, vignette_off })
}

pub fn settings() -> Settings {
    SETTINGS_OVERRIDE.get().or_else(|| SETTINGS.get().copied()).unwrap_or_default()
}

pub fn with_settings<R>(settings: Settings, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<Settings>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SETTINGS_OVERRIDE.set(self.0);
        }
    }
    let _guard = Guard(SETTINGS_OVERRIDE.replace(Some(settings)));
    f()
}

pub fn pack_settings(programs: &[u64], settled: Settings) -> Vec<Settings> {
    if programs.iter().any(|program| PROGRAMS.contains(program)) {
        vec![
            Settings { join: false, vignette_off: true },
            Settings { join: true, vignette_off: true },
            Settings { join: false, vignette_off: false },
        ]
    } else if programs.iter().any(|program| BLITS.contains(program)) {
        [false, true].map(|join| Settings { join, ..settled }).to_vec()
    } else {
        vec![settled]
    }
}

pub fn on() -> bool {
    settings().join
}

pub fn joined(hash: u64) -> bool {
    matches!(cache_tag(hash), Some(41 | 42))
}

pub fn vignette_only(hash: u64) -> bool {
    cache_tag(hash) == Some(43)
}

pub fn needs_layer_constants(hash: u64) -> bool {
    cache_tag(hash).is_some()
}

pub fn tag(hash: u64, settings: Settings) -> Option<u64> {
    if PROGRAMS.contains(&hash) {
        if settings.join {
            Some(41)
        } else if settings.vignette_off {
            Some(43)
        } else {
            None
        }
    } else if settings.join && BLITS.contains(&hash) {
        Some(42)
    } else {
        None
    }
}

pub fn cache_tag(hash: u64) -> Option<u64> {
    tag(hash, settings())
}
