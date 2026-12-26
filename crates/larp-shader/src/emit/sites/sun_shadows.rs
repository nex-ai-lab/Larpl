use std::cell::Cell;
use std::sync::OnceLock;

/// The twenty RTShadowTrace32HQ / RTShadowTrace32TemporalHQ programs of the sun's ray-traced shadows.
pub const PROGRAMS: [u64; 20] = [
    0x1250_dc06_56b3_c091,
    0x2219_25bf_9ed4_e06e,
    0x22f3_f0f7_4693_bff9,
    0x43ce_3255_529b_200a,
    0x534b_3645_dd34_4ab2,
    0x693d_1d78_7d4a_22eb,
    0x7ec1_22fc_9eed_f367,
    0x8137_8347_8ebb_80e6,
    0x8816_46f6_29ed_5b13,
    0x9701_445d_b7a7_e2f9,
    0x9ad3_5778_22ed_8af2,
    0xa41f_0b55_3a07_e79d,
    0xa96b_b7e1_9625_fc8d,
    0xb1e1_f8b5_8b12_a8bb,
    0xc2d3_fdef_fa83_9418,
    0xd50c_03da_6d93_5d87,
    0xe9c3_9e7e_fe3c_508d,
    0xf656_e96a_62bb_116b,
    0xfb51_5ca9_5d69_4c18,
    0xffd9_788b_a9fe_c033,
];

/// Whether `hash` names one of [`PROGRAMS`].
pub fn is_sun_program(hash: u64) -> bool {
    PROGRAMS.binary_search(&hash).is_ok()
}

pub(crate) const LEAF_LOD_SCALE: f32 = 0.004_625;
pub(crate) const NO_TEST_KINDS: u32 = 0x3_C000;
pub(crate) const SEE_THROUGH_NEVER: u32 = 1 << 9;
pub(crate) const TWO_SIDED: u32 = 1 << 8;
pub(crate) const KIND_BITS: u32 = 7;
pub(crate) const LEAF_KIND: u32 = 3;
pub(crate) const THRESHOLD_AT: u32 = 84;

/// The eight full-rate sun programs whose temporal cap, blur width and noise RR takes raw.
pub const RR_PROGRAMS: [u64; 8] = [
    0x1250_dc06_56b3_c091,
    0x43ce_3255_529b_200a,
    0x534b_3645_dd34_4ab2,
    0x8137_8347_8ebb_80e6,
    0x8816_46f6_29ed_5b13,
    0xb1e1_f8b5_8b12_a8bb,
    0xe9c3_9e7e_fe3c_508d,
    0xfb51_5ca9_5d69_4c18,
];

pub use larp_shader_abi::emit::sites::sun_shadows_abi::{RR_ON, USER_SUN_RR, USER_SUN_SEED};

pub(crate) const NOISE_TEXELS: u32 = 0x1_ffff;
const XXH_PRIME2: u32 = 2_246_822_519;
const XXH_PRIME3: u32 = 3_266_489_917;
const XXH_PRIME4: u32 = 668_265_263;
const XXH_PRIME5: u32 = 374_761_393;

pub(crate) enum WordOp {
    Add,
    Mul,
    Shl,
    LShr,
    Or,
    Xor,
    And,
}

pub(crate) trait Words {
    type W: Copy;
    fn word(&mut self, k: u32) -> Self::W;
    fn op(&mut self, op: WordOp, a: Self::W, b: Self::W) -> Self::W;

    fn with(&mut self, op: WordOp, a: Self::W, k: u32) -> Self::W {
        let k = self.word(k);
        self.op(op, a, k)
    }
}

pub(crate) fn xxhash32<T: Words>(t: &mut T, words: [T::W; 3]) -> T::W {
    let mut h = t.word(XXH_PRIME5.wrapping_add(12));
    for w in words {
        let mixed = t.with(WordOp::Mul, w, XXH_PRIME3);
        h = t.op(WordOp::Add, h, mixed);
        let left = t.with(WordOp::Shl, h, 17);
        let right = t.with(WordOp::LShr, h, 15);
        let turned = t.op(WordOp::Or, left, right);
        h = t.with(WordOp::Mul, turned, XXH_PRIME4);
    }
    for (shift, prime) in [(15, Some(XXH_PRIME2)), (13, Some(XXH_PRIME3)), (16, None)] {
        let down = t.with(WordOp::LShr, h, shift);
        h = t.op(WordOp::Xor, h, down);
        if let Some(p) = prime {
            h = t.with(WordOp::Mul, h, p);
        }
    }
    h
}

pub(crate) fn raw_noise<T: Words>(t: &mut T, x: T::W, y: T::W, seed: T::W, index: T::W) -> T::W {
    let drawn = xxhash32(t, [x, y, seed]);
    let drawn = t.with(WordOp::And, drawn, NOISE_TEXELS);
    let rest = t.with(WordOp::And, index, !NOISE_TEXELS);
    t.op(WordOp::Or, drawn, rest)
}

/// The sun shadow switches: `LARP_SUN_LEAF_ALPHA`, `LARP_SUN_LEAF_MIP0`, `LARP_SUN_LEAF_LOD_SCALE`, `LARP_SUN_RR`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub leaf_alpha: bool,
    pub full_rate: bool,
    pub leaf_mip0: bool,
    pub leaf_lod_scale: f32,
    pub rr: bool,
}

impl Settings {
    /// What an unset environment gives.
    pub const DEFAULT: Self = Self { leaf_alpha: true, full_rate: true, leaf_mip0: false, leaf_lod_scale: LEAF_LOD_SCALE, rr: true };

    /// The settings `var` names, each unset or unreadable value at its default.
    pub fn from_vars(var: impl Fn(&str) -> Option<String>) -> Self {
        let flag = |name: &str, default: bool| match var(name).map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true" | "yes") => true,
            Some("0" | "off" | "false" | "no") => false,
            _ => default,
        };
        let scale = var("LARP_SUN_LEAF_LOD_SCALE")
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(LEAF_LOD_SCALE);
        Self {
            leaf_alpha: flag("LARP_SUN_LEAF_ALPHA", true),
            full_rate: flag("LARP_SUN_FULL_RATE", true),
            leaf_mip0: flag("LARP_SUN_LEAF_MIP0", false),
            leaf_lod_scale: scale,
            rr: flag("LARP_SUN_RR", true),
        }
    }

    pub(crate) fn words(self) -> Vec<u32> {
        if !self.leaf_alpha {
            return vec![0];
        }
        vec![1, u32::from(self.leaf_mip0), if self.leaf_mip0 { 0 } else { self.leaf_lod_scale.to_bits() }]
    }
}

thread_local! {
    static OVERRIDE: Cell<Option<Settings>> = const { Cell::new(None) };
}

/// The settings on this thread: those of [`with_settings`] inside it, else the environment's.
pub fn settings() -> Settings {
    static ENV: OnceLock<Settings> = OnceLock::new();
    OVERRIDE.get().unwrap_or_else(|| *ENV.get_or_init(|| Settings::from_vars(|n| std::env::var(n).ok())))
}

/// Runs `f` with `s` in place of the environment's settings on this thread.
pub fn with_settings<R>(s: Settings, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&OVERRIDE, Some(s), f)
}

pub(crate) fn rules(hash: u64) -> Option<Vec<u32>> {
    let s = settings();
    if let Some(site) = FULL_RATE_SITES.iter().find(|site| site.hash == hash) {
        return s.full_rate.then(|| vec![site.replacement]);
    }
    let raw = is_rr_program(hash) && s.rr;
    (is_sun_program(hash) && (s.leaf_alpha || raw)).then(|| {
        let mut words = s.words();
        if is_rr_program(hash) {
            words.push(u32::from(raw));
        }
        words
    })
}

fn is_rr_program(hash: u64) -> bool {
    RR_PROGRAMS.binary_search(&hash).is_ok()
}

pub(crate) fn raw_sun(hash: u64) -> bool {
    is_rr_program(hash) && settings().rr
}

pub(crate) fn leaf_alpha(hash: u64) -> bool {
    is_sun_program(hash) && settings().leaf_alpha
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Leaf {
    Whole,
    Reject,
    Alpha,
}

#[cfg(test)]
pub(crate) fn leaf(kinds: u32, threshold: f32, front: bool) -> Leaf {
    let whole = kinds & KIND_BITS == LEAF_KIND;
    let tested = kinds & NO_TEST_KINDS == 0 && threshold > 0.0;
    let unseen = kinds & SEE_THROUGH_NEVER != 0 || (!front && kinds & TWO_SIDED == 0);
    match (tested, whole, unseen) {
        (false, ..) => Leaf::Whole,
        (true, false, true) => Leaf::Reject,
        _ => Leaf::Alpha,
    }
}

#[cfg(test)]
pub(crate) fn leaf_kinds(kinds: u32, commit: bool) -> u32 {
    let kind = kinds & KIND_BITS;
    let decided = match (commit, kind == LEAF_KIND) {
        (true, _) => LEAF_KIND,
        (false, true) => 0,
        (false, false) => kind,
    };
    (kinds & !KIND_BITS) | decided
}

#[cfg(test)]
pub(crate) fn leaf_commits(kinds: u32, threshold: f32, front: bool, alpha: f32) -> bool {
    match leaf(kinds, threshold, front) {
        Leaf::Whole => kinds & KIND_BITS == LEAF_KIND,
        Leaf::Reject => false,
        Leaf::Alpha => alpha >= threshold,
    }
}

#[cfg(test)]
pub(crate) fn leaf_lod(scale: f32, t: f32, width: u32, height: u32) -> f32 {
    let far = (7.0 + (2.0 * scale * t).log2()).max(0.0);
    let coarsest = ((width.min(height) as f32).log2() - 6.0).max(0.0);
    far.min(coarsest)
}

struct Marks {
    len: usize,
    fnv: u64,
    at: &'static [(usize, u32, u32)],
}

const MARK_SRC1: u32 = 0x1ff << 9;
const ZERO_SRC1: u32 = 0x80 << 9;

const BLOCK_MARKS: &[Marks] = &[
    Marks { len: 0xae00, fnv: 0xee37b3ae431d9657, at: &[(0x57dc, 0xd501000f, 0x00012080), (0xaca0, 0xd5010001, 0x00012080)] },
    Marks { len: 0xd140, fnv: 0x1256c480d132fe31, at: &[(0x6928, 0xd5010010, 0x00052080), (0xd018, 0xd5010006, 0x00052080)] },
    Marks { len: 0xdf00, fnv: 0xf86b5059a129011c, at: &[(0x701c, 0xd501000f, 0x00092080), (0xddec, 0xd5010005, 0x00052080)] },
    Marks { len: 0xedc0, fnv: 0xa9df78d844ddaaf2, at: &[(0x7778, 0xd501000f, 0x00012080), (0xec50, 0xd5010001, 0x00012080)] },
    Marks { len: 0xf140, fnv: 0x808d68acb3757c51, at: &[(0x79a0, 0xd501000f, 0x00012080), (0xefdc, 0xd5010001, 0x00012080)] },
    Marks { len: 0xf340, fnv: 0x38496aadfa1b744c, at: &[(0x7a40, 0xd5010012, 0x00092080), (0xf1e8, 0xd5010006, 0x00052080)] },
    Marks { len: 0x13280, fnv: 0xab251761357189a0, at: &[(0x9a00, 0xd501000f, 0x00012080), (0x13100, 0xd5010001, 0x00012080)] },
    Marks { len: 0x152c0, fnv: 0x6fe6bd8c19814733, at: &[(0xa9d8, 0xd5010010, 0x00052080), (0x15194, 0xd5010006, 0x00052080)] },
    Marks { len: 0x15b80, fnv: 0x1f308a3ea7245a42, at: &[(0x7624, 0xd5010012, 0x00012080), (0xe8dc, 0xd5010010, 0x00012080), (0x15a08, 0xd5010005, 0x00012080)] },
    Marks { len: 0x160c0, fnv: 0x27167c6d216fb805, at: &[(0xb0e8, 0xd501000f, 0x00092080), (0x15fb4, 0xd5010005, 0x00052080)] },
    Marks { len: 0x17540, fnv: 0xd578ede8f7ad5ad9, at: &[(0xbb38, 0xd5010012, 0x00092080), (0x173e0, 0xd5010006, 0x00052080)] },
    Marks { len: 0x1c180, fnv: 0xeea01d780b42dd7c, at: &[(0x9794, 0xd5010012, 0x00012080), (0x12c5c, 0xd5010010, 0x00012080), (0x1bfe0, 0xd5010005, 0x00012080)] },
    Marks { len: 0x1ed80, fnv: 0x5ecc721421c2d89e, at: &[(0xa65c, 0xd5010015, 0x00052080), (0x14964, 0xd5010015, 0x00052080), (0x1ebf0, 0xd5010006, 0x00052080)] },
    Marks { len: 0x20280, fnv: 0x03a3ecab252245a6, at: &[(0xad70, 0xd5010017, 0x00092080), (0x15798, 0xd5010014, 0x00092080), (0x20124, 0xd5010005, 0x00052080)] },
    Marks { len: 0x21c40, fnv: 0x205cd93f8d144bff, at: &[(0xb63c, 0xd5010012, 0x00012080), (0x16974, 0xd5010010, 0x00012080), (0x21ac4, 0xd5010005, 0x00012080)] },
    Marks { len: 0x22040, fnv: 0x004d0df516736998, at: &[(0xb798, 0xd5010016, 0x00092080), (0x16b70, 0xd5010013, 0x00092080), (0x21eb8, 0xd5010006, 0x00052080)] },
    Marks { len: 0x286c0, fnv: 0x3b3471499ed3667b, at: &[(0xd8c0, 0xd5010012, 0x00012080), (0x1af24, 0xd5010010, 0x00012080), (0x284ec, 0xd5010005, 0x00012080)] },
    Marks { len: 0x37300, fnv: 0xe26a19ee883564ca, at: &[(0x12874, 0xd5010015, 0x00052080), (0x24d64, 0xd5010015, 0x00052080), (0x37130, 0xd5010006, 0x00052080)] },
    Marks { len: 0x38840, fnv: 0x22d27b65474098e6, at: &[(0x12f94, 0xd5010017, 0x00092080), (0x25b64, 0xd5010014, 0x00092080), (0x3866c, 0xd5010005, 0x00052080)] },
    Marks { len: 0x3a740, fnv: 0xb1ff265b9d060f84, at: &[(0x13a28, 0xd5010016, 0x00092080), (0x27040, 0xd5010013, 0x00092080), (0x3a550, 0xd5010006, 0x00052080)] },
];

#[cfg(test)]
pub(crate) fn body_ordinals(hash: u64) -> std::collections::BTreeSet<u32> {
    let mut first = 0;
    let mut out = std::collections::BTreeSet::new();
    for e in super::table() {
        if e.hash == hash {
            out.extend(e.sites.iter().enumerate().filter(|(_, s)| s.body.is_some()).map(|(k, _)| first + k as u32));
        }
        first += e.sites.len() as u32;
    }
    out
}

struct FullRateSite {
    hash: u64,
    len: usize,
    fnv: u64,
    at: usize,
    original: u32,
    replacement: u32,
}

const FULL_RATE_SITES: [FullRateSite; 2] = [
    FullRateSite {
        hash: 0x6735_3810_417f_6c19,
        len: 4800,
        fnv: 0xf674_d57a_15df_1e2c,
        at: 0x248,
        original: 0x4a06_0696,
        replacement: 0x7e06_0296,
    },
    FullRateSite {
        hash: 0x4e9b_58cc_637d_9272,
        len: 4544,
        fnv: 0x4fdb_e2f0_c8d3_ea21,
        at: 0x244,
        original: 0x4a0a_0a96,
        replacement: 0x7e0a_0296,
    },
];

pub(crate) fn patch_code(code: &mut [u8]) {
    let rate_candidate = FULL_RATE_SITES.iter().find(|site| site.len == code.len());
    if rate_candidate.is_none() && BLOCK_MARKS.iter().all(|m| m.len != code.len()) {
        return;
    }
    let fnv = super::super::by_hash::code_key(code);
    if let Some(site) = rate_candidate.filter(|site| site.fnv == fnv) {
        let word = &mut code[site.at..site.at + 4];
        if settings().full_rate && word == site.original.to_le_bytes() {
            word.copy_from_slice(&site.replacement.to_le_bytes());
        }
        return;
    }
    let Some(marks) = BLOCK_MARKS.iter().find(|m| m.len == code.len() && m.fnv == fnv) else { return };
    if !settings().leaf_alpha {
        return;
    }
    for &(at, op, mark) in marks.at {
        let word = |k: usize| u32::from_le_bytes(code[at + 4 * k..at + 4 * k + 4].try_into().expect("a word"));
        if word(0) == op && word(1) == mark {
            code[at + 4..at + 8].copy_from_slice(&((mark & !MARK_SRC1) | ZERO_SRC1).to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_rate_promotes_only_the_two_classifiers_and_opt_out_keeps_the_original() {
        use crate::emit::{rules_for, translate};
        use crate::{Container, FourCC, gfx10, native_programs};

        let Some(corpus) = std::env::var_os("LARP_CORPUS_DXBC_DIR").map(std::path::PathBuf::from) else {
            eprintln!("NOTICE: skipping sun_rate corpus checks (set LARP_CORPUS_DXBC_DIR to enforce)");
            return;
        };
        let dxv = std::env::var_os("LARP_DXV");
        let on = Settings::from_vars(|_| None);
        let off = Settings::from_vars(|key| (key == "LARP_SUN_FULL_RATE").then(|| "0".to_owned()));
        assert!(on.full_rate);
        assert!(!off.full_rate);

        for (site, register) in FULL_RATE_SITES.iter().zip([3, 5]) {
            let shader = std::fs::read(corpus.join(format!("{:016x}.dxbc", site.hash))).unwrap();
            let container = Container::parse(&shader).unwrap();
            assert_eq!(super::super::super::by_hash::hash(&container), site.hash);
            let programs = native_programs(container.part(FourCC::DXIL).unwrap().data).unwrap();
            assert_eq!(programs.len(), 1);
            let native = &programs[0];
            assert_eq!(native.stage, crate::HwStage::Cs);
            let instruction = |code: &[u8]| {
                gfx10::decode(code).unwrap().iter().find(|i| i.offset == site.at).unwrap().text(native.wave64)
            };
            let original = format!("v_add_nc_u32 v{register}, 22, v{register}");
            assert_eq!(instruction(&native.code), original);
            assert_eq!(native.code[site.at..site.at + 4], site.original.to_le_bytes());
            let mut results = Vec::new();
            for (settings, expected) in [(on, format!("v_mov_b32 v{register}, 22")), (off, original)] {
                let (key, dxil) = with_settings(settings, || {
                    assert_eq!(instruction(&crate::spill::patched_code(native)), expected);
                    (rules_for(&shader), translate(&shader).unwrap().dxil)
                });
                let dxbc = Container::parse(&dxil).unwrap();
                assert!(dxbc.part(FourCC::DXIL).is_some());
                if let Some(dxv) = &dxv {
                    let path = std::env::temp_dir().join(format!("larp-sun-rate-{}-{:016x}.dxil", std::process::id(), site.hash));
                    std::fs::write(&path, &dxil).unwrap();
                    let output = std::process::Command::new(dxv).arg(&path).output();
                    std::fs::remove_file(path).unwrap();
                    let output = output.unwrap();
                    assert!(output.status.success(), "{:016x} full_rate={} dxv: {}{}", site.hash, settings.full_rate,
                        String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
                    eprintln!("{:016x} full_rate={} dxv_ok", site.hash, settings.full_rate);
                }
                results.push((key, dxil));
            }
            assert_ne!(results[0].0, results[1].0);
            assert_ne!(results[0].1, results[1].1);
        }

        for hash in [0xeae3_498e_6553_afa8_u64, 0x1250_dc06_56b3_c091] {
            let shader = std::fs::read(corpus.join(format!("{hash:016x}.dxbc"))).unwrap();
            assert_eq!(with_settings(on, || rules_for(&shader)), with_settings(off, || rules_for(&shader)));
        }
    }

    #[test]
    fn programs_are_sorted_and_distinct() {
        assert!(PROGRAMS.windows(2).all(|w| w[0] < w[1]));
        assert!(PROGRAMS.iter().all(|&h| is_sun_program(h)));
        assert!(!is_sun_program(0x0789_3bfb_77fe_cebb));
    }

    #[test]
    fn settings_parse_their_variables() {
        let of = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
            Settings::from_vars(move |n| pairs.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone()))
        };
        assert_eq!(of(&[]), Settings::DEFAULT);
        assert!(!of(&[("LARP_SUN_LEAF_ALPHA", "0")]).leaf_alpha);
        assert!(!of(&[("LARP_SUN_LEAF_ALPHA", " Off ")]).leaf_alpha);
        assert!(!of(&[("LARP_SUN_LEAF_ALPHA", "false")]).leaf_alpha);
        assert!(!of(&[("LARP_SUN_LEAF_ALPHA", "no")]).leaf_alpha);
        assert!(of(&[("LARP_SUN_LEAF_ALPHA", "junk")]).leaf_alpha);
        assert!(of(&[("LARP_SUN_LEAF_ALPHA", "")]).leaf_alpha);
        assert!(of(&[]).leaf_alpha);
        assert!(of(&[("LARP_SUN_LEAF_ALPHA", " On ")]).leaf_alpha);
        assert!(of(&[("LARP_SUN_LEAF_MIP0", "1")]).leaf_mip0);
        assert!(!of(&[("LARP_SUN_RR", "0")]).rr);
        assert_eq!(of(&[("LARP_SUN_LEAF_LOD_SCALE", "0.01")]).leaf_lod_scale, 0.01);
        for bad in ["-1", "0", "nan", "inf", "x"] {
            assert_eq!(of(&[("LARP_SUN_LEAF_LOD_SCALE", bad)]).leaf_lod_scale, LEAF_LOD_SCALE, "{bad}");
        }
    }

    #[test]
    fn rule_words_tell_every_setting_apart_and_off_ignores_the_rest() {
        let off = Settings { leaf_alpha: false, ..Settings::DEFAULT };
        let on = Settings { leaf_alpha: true, ..off };
        assert!(!off.leaf_alpha);
        assert_eq!(off.words(), Settings { leaf_mip0: true, leaf_lod_scale: 2.0, ..off }.words());
        let words = [
            off.words(),
            on.words(),
            Settings { leaf_mip0: true, ..on }.words(),
            Settings { leaf_lod_scale: 0.01, ..on }.words(),
        ];
        for (i, a) in words.iter().enumerate() {
            for b in &words[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(
            Settings { leaf_mip0: true, ..on }.words(),
            Settings { leaf_mip0: true, leaf_lod_scale: 0.5, ..on }.words()
        );
    }

    #[test]
    fn overrides_reach_rules_only_for_sun_programs() {
        let on = Settings::DEFAULT;
        let off = Settings { leaf_alpha: false, ..Settings::DEFAULT };
        with_settings(off, || {
            assert_eq!(rules(PROGRAMS[1]), None);
            assert!(!leaf_alpha(PROGRAMS[1]));
        });
        with_settings(on, || {
            assert_eq!(rules(PROGRAMS[1]), Some(on.words()));
            assert!(leaf_alpha(PROGRAMS[19]));
            assert_eq!(rules(0x0789_3bfb_77fe_cebb), None);
            assert!(!leaf_alpha(0x0789_3bfb_77fe_cebb));
        });
    }

    #[test]
    fn rr_programs_are_sorted_full_rate_sun_programs_and_take_a_rule_word() {
        assert!(RR_PROGRAMS.windows(2).all(|w| w[0] < w[1]));
        assert!(RR_PROGRAMS.iter().all(|&h| is_sun_program(h)));
        assert!(Settings::DEFAULT.rr);
        let off = Settings { leaf_alpha: false, rr: false, ..Settings::DEFAULT };
        let leaf = Settings { leaf_alpha: true, ..off };
        let on = with_settings(Settings { leaf_alpha: false, ..Settings::DEFAULT }, || (rules(RR_PROGRAMS[0]), rules(PROGRAMS[1]), raw_sun(RR_PROGRAMS[7]), raw_sun(PROGRAMS[1])));
        let gone = with_settings(off, || (rules(RR_PROGRAMS[0]), rules(PROGRAMS[1]), raw_sun(RR_PROGRAMS[7])));
        let leaf_only = with_settings(leaf, || (rules(RR_PROGRAMS[0]), rules(PROGRAMS[1])));
        assert_eq!(on.0, Some(vec![0, 1]));
        assert_eq!((gone.0, gone.1, on.1), (None, None, None));
        assert_eq!(leaf_only.0, Some([leaf.words(), vec![0]].concat()));
        assert_eq!(leaf_only.1, Some(leaf.words()));
        assert!(on.2 && !on.3 && !gone.2);
    }

    struct Plain;

    impl Words for Plain {
        type W = u32;

        fn word(&mut self, k: u32) -> u32 {
            k
        }

        fn op(&mut self, op: WordOp, a: u32, b: u32) -> u32 {
            match op {
                WordOp::Add => a.wrapping_add(b),
                WordOp::Mul => a.wrapping_mul(b),
                WordOp::Shl => a << b,
                WordOp::LShr => a >> b,
                WordOp::Or => a | b,
                WordOp::Xor => a ^ b,
                WordOp::And => a & b,
            }
        }
    }

    #[test]
    fn xxhash32_matches_the_reference_digests_of_three_little_endian_words() {
        assert_eq!(xxhash32(&mut Plain, [0, 0, 0]), 0x31b8_da82);
        assert_eq!(xxhash32(&mut Plain, [1, 2, 3]), 0x1f57_8c88);
        assert_eq!(xxhash32(&mut Plain, [127, 1000, 0x1_002a]), 0x7db1_9ebb);
    }

    #[test]
    fn raw_noise_draws_the_texel_and_keeps_the_slice_bits() {
        let index = 0xabcd_ef12;
        let drawn = raw_noise(&mut Plain, 127, 1000, 0x1_002a, index);
        assert_eq!(drawn, (0x7db1_9ebb & 131_071) | (index & 4_294_836_224));
        assert_ne!(raw_noise(&mut Plain, 127, 1000, 0x1_002b, index), drawn);
    }

    #[test]
    fn leaf_truth_table() {
        let leaf3 = 3;
        let other = 1;
        for (kinds, threshold, front, want) in [
            (leaf3, 0.5, true, Leaf::Alpha),
            (leaf3, 0.5, false, Leaf::Alpha),
            (leaf3 | SEE_THROUGH_NEVER, 0.5, true, Leaf::Alpha),
            (leaf3, 0.0, true, Leaf::Whole),
            (leaf3, -1.0, true, Leaf::Whole),
            (leaf3, f32::NAN, true, Leaf::Whole),
            (leaf3 | 0x4000, 0.5, true, Leaf::Whole),
            (leaf3 | 0x2_0000, 0.5, true, Leaf::Whole),
            (other, 0.5, true, Leaf::Alpha),
            (other | SEE_THROUGH_NEVER, 0.5, true, Leaf::Reject),
            (other | SEE_THROUGH_NEVER | TWO_SIDED, 0.5, false, Leaf::Reject),
            (other, 0.5, false, Leaf::Reject),
            (other | TWO_SIDED, 0.5, false, Leaf::Alpha),
            (other | 0x8000, 0.5, false, Leaf::Whole),
            (other, 0.0, true, Leaf::Whole),
        ] {
            assert_eq!(leaf(kinds, threshold, front), want, "{kinds:#x} {threshold} {front}");
        }
    }

    #[test]
    fn commits_follow_the_reference_test() {
        let reference = |kinds: u32, threshold: f32, front: bool, alpha: f32| {
            let whole = kinds & 7 == 3;
            if kinds & 0x3_C000 != 0 || !(0.0 < threshold) {
                return whole;
            }
            if !whole && (kinds & 512 != 0 || (!front && kinds & 256 == 0)) {
                return false;
            }
            alpha >= threshold
        };
        for kinds in [0u32, 1, 2, 3, 4, 7, 0x103, 0x203, 0x301, 0x101, 0x201, 0x4003, 0x2_0001, 0x10b] {
            for threshold in [-0.5f32, 0.0, 0.25, 0.5, f32::NAN] {
                for front in [false, true] {
                    for alpha in [0.0f32, 0.25, 0.49, 0.5, 1.0] {
                        assert_eq!(
                            leaf_commits(kinds, threshold, front, alpha),
                            reference(kinds, threshold, front, alpha),
                            "{kinds:#x} {threshold} {front} {alpha}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rewritten_kinds_decide_as_the_commit_and_keep_the_other_bits() {
        for kinds in [0u32, 1, 3, 5, 7, 0xffff_fff8, 0x1234_5673, 0x1234_5671] {
            for commit in [false, true] {
                let k = leaf_kinds(kinds, commit);
                assert_eq!(k & 7 == 3, commit, "{kinds:#x} {commit}");
                assert_eq!(k & !7, kinds & !7);
                if !commit && kinds & 7 != 3 {
                    assert_eq!(k, kinds);
                }
            }
        }
    }

    #[test]
    fn lod_rises_with_distance_and_stops_at_64_texels() {
        let s = LEAF_LOD_SCALE;
        assert_eq!(leaf_lod(s, 0.0, 1024, 1024), 0.0);
        assert_eq!(leaf_lod(s, 0.5, 1024, 1024), 0.0);
        let near = leaf_lod(s, 5.0, 4096, 4096);
        let far = leaf_lod(s, 20.0, 4096, 4096);
        assert!((far - near - 2.0).abs() < 1e-4, "{near} {far}");
        assert_eq!(leaf_lod(s, 1.0e6, 1024, 512), 3.0);
        assert_eq!(leaf_lod(s, 1.0e6, 32, 32), 0.0);
        assert_eq!(leaf_lod(s, 1.0e6, 0, 0), 0.0);
    }

    #[test]
    fn marks_are_vop3_cndmasks_of_16_and_patch_to_0() {
        for m in BLOCK_MARKS {
            assert!(!m.at.is_empty());
            for &(at, op, mark) in m.at {
                assert_eq!(op >> 16, 0xD501, "{:#x} {at:#x}", m.fnv);
                assert_eq!(mark & 0x1ff, 0x80, "{:#x} {at:#x}", m.fnv);
                assert_eq!(mark & MARK_SRC1, 0x90 << 9, "{:#x} {at:#x}", m.fnv);
                assert!(at.is_multiple_of(4) && at + 8 <= m.len);
            }
        }
        assert!(BLOCK_MARKS.windows(2).all(|w| (w[0].len, w[0].fnv) < (w[1].len, w[1].fnv)));
    }
}
