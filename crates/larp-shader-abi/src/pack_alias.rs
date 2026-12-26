use std::ffi::OsString;

use crate::emit::{RectVsPlan, RrRaw, RrRtBlend, hdr_join, layout, settings, sites};
use crate::file_rules::FileRules;

pub const CONVERTER_ID: &str = "shader-alias";
pub const CONVERTER_VERSION: u32 = 1;
pub const DIAGNOSTICS: bool = cfg!(feature = "diagnostics");

const PROFILE_DOMAIN: &[u8] = b"larp-shader-alias-profile-v1";

const UNLISTED_SWITCHES: &[&str] = &["LARP_CUBE_ARRAYS", "LARP_VERIFY", "LARP_WARP"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Variant {
    Base,
    QuadMasked,
    RrStripped(RrRtBlend),
    RrRaw(RrRaw),
}

impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::QuadMasked => "quad-masked",
            Self::RrStripped(_) => "rr-stripped",
            Self::RrRaw(_) => "rr-raw",
        }
    }

    fn tag(self) -> [u8; 5] {
        match self {
            Self::RrRaw(raw) => {
                let keep = raw.keep.to_le_bytes();
                [5, keep[0], keep[1], 0, 0]
            }
            _ => {
                let (kind, cap) = match self {
                    Self::Base => (0, 0.0),
                    Self::QuadMasked => (1, 0.0),
                    Self::RrStripped(RrRtBlend::Off) => (2, 0.0),
                    Self::RrStripped(RrRtBlend::Strip(cap)) => (3, cap),
                    Self::RrStripped(RrRtBlend::Raw) => (4, 0.0),
                    Self::RrRaw(_) => unreachable!(),
                };
                let cap = f32::to_le_bytes(cap);
                [kind, cap[0], cap[1], cap[2], cap[3]]
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Helper {
    QuadMaskPs = 1,
    RectListGs = 2,
    RectExpandedVs = 3,
}

impl Helper {
    pub fn name(self) -> &'static str {
        match self {
            Self::QuadMaskPs => "quad_mask_ps",
            Self::RectListGs => "rect_list_gs",
            Self::RectExpandedVs => "rect_expanded_vs",
        }
    }
}

pub fn helper_input(build: &[u8; 32], helper: Helper, parts: &[Option<&[u8]>]) -> Vec<u8> {
    let mut input = [&build[..], &[helper as u8, u8::from(DIAGNOSTICS)]].concat();
    for part in parts {
        match part {
            Some(bytes) => {
                input.push(1);
                input.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                input.extend_from_slice(bytes);
            }
            None => input.push(0),
        }
    }
    input
}

pub fn encode_rect_expanded_payload(
    plan: RectVsPlan,
    encoded_host: Option<&[u8]>,
    facts: NativeFacts,
) -> Vec<u8> {
    if plan == RectVsPlan::FallbackGs {
        return vec![RectVsPlan::FallbackGs.to_u8()];
    }
    let Some(host_bytes) = encoded_host else {
        return vec![RectVsPlan::FallbackGs.to_u8()];
    };
    let mut out = Vec::with_capacity(2 + host_bytes.len());
    out.push(plan.to_u8());
    out.push(facts.to_bits());
    out.extend_from_slice(host_bytes);
    out
}

pub fn decode_rect_expanded_payload(payload: &[u8]) -> Option<Option<(RectVsPlan, NativeFacts, &[u8])>> {
    let (&tag, rest) = payload.split_first()?;
    let plan = RectVsPlan::from_u8(tag)?;
    if plan == RectVsPlan::FallbackGs {
        return rest.is_empty().then_some(None);
    }
    let (&bits, host_bytes) = rest.split_first()?;
    let facts = NativeFacts::from_bits(bits)?;
    (!host_bytes.is_empty()).then_some(Some((plan, facts, host_bytes)))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeFacts {
    pub stores: bool,
    pub stores_by_address: bool,
    pub stores_images: bool,
    pub rt_listed: bool,
    pub rt_heap_views: bool,
}

impl NativeFacts {
    const KNOWN: u8 = 0b1_1111;

    pub fn to_bits(self) -> u8 {
        self.bits()
    }

    fn bits(self) -> u8 {
        u8::from(self.stores)
            | u8::from(self.stores_by_address) << 1
            | u8::from(self.stores_images) << 2
            | u8::from(self.rt_listed) << 3
            | u8::from(self.rt_heap_views) << 4
    }

    pub fn from_bits(bits: u8) -> Option<Self> {
        (bits & !Self::KNOWN == 0).then_some(Self {
            stores: bits & 1 != 0,
            stores_by_address: bits & 2 != 0,
            stores_images: bits & 4 != 0,
            rt_listed: bits & 8 != 0,
            rt_heap_views: bits & 16 != 0,
        })
    }
}

#[derive(Clone, Copy)]
pub struct Sources<'a> {
    pub translator: &'a [u8; 32],
    pub data: &'a [u8; 32],
    pub scoped: &'a [(&'a str, [u8; 32])],
}

impl Sources<'static> {
    pub const BUILT: Self =
        Self { translator: &crate::TRANSLATOR_DIGEST, data: &crate::DATA_DIGEST, scoped: crate::SCOPED_DIGESTS };
}

pub fn profile(var: impl Fn(&str) -> Option<OsString>, files: &FileRules) -> [u8; 32] {
    profile_of(Sources::BUILT, var, files)
}

pub fn profile_of(sources: Sources, var: impl Fn(&str) -> Option<OsString>, files: &FileRules) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&(PROFILE_DOMAIN.len() as u64).to_le_bytes());
    hash.update(PROFILE_DOMAIN);
    hash.update(sources.translator);
    hash.update(sources.data);
    hash.update(&(sources.scoped.len() as u64).to_le_bytes());
    for (name, digest) in sources.scoped {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(digest);
    }
    files.feed(&mut hash);
    for name in crate::SWITCHES.iter().chain(UNLISTED_SWITCHES) {
        match var(name) {
            Some(value) => {
                let value = value.into_encoded_bytes();
                hash.update(&[1]);
                hash.update(&(value.len() as u64).to_le_bytes());
                hash.update(&value);
            }
            None => {
                hash.update(&[0]);
            }
        }
    }
    let bank0 = settings::cs_bank0();
    let join = hdr_join::settings();
    hash.update(&[
        u8::from(settings::host_native_16bit()),
        u8::from(settings::host_native_16bit_refused()),
        u8::from(settings::host_nvidia()),
        u8::from(settings::host_is_amd()),
        u8::from(settings::host_blackwell()),
        u8::from(settings::host_nvidia_windows()),
        u8::from(sites::host_rt_initialized()),
        u8::from(sites::host_ray_queries()),
        u8::from(sites::triangle_positions_6_10()),
        u8::from(sites::nvapi_op98()),
        u8::from(sites::committed_guard()),
        u8::from(bank0.s23()),
        u8::from(bank0.single_root()),
        u8::from(join.join),
        u8::from(join.vignette_off),
    ]);
    hash.update(&settings::host_max_wave().to_le_bytes());
    hash.update(&layout::view_heap_limit().to_le_bytes());
    hash.update(&layout::view_title_limit().to_le_bytes());
    *hash.finalize().as_bytes()
}

pub fn input(build: &[u8; 32], variant: Variant, wave32: bool, diagnostics: bool, container: &[u8]) -> Vec<u8> {
    [&build[..], &variant.tag(), &[u8::from(wave32), u8::from(diagnostics)], container].concat()
}

pub fn payload(translation_key: &[u8; 32], facts: NativeFacts) -> Vec<u8> {
    [&translation_key[..], &[facts.bits()]].concat()
}

pub fn parse(payload: &[u8]) -> Option<([u8; 32], NativeFacts)> {
    let (key, bits) = payload.split_first_chunk::<32>()?;
    let [bits] = bits else { return None };
    Some((*key, NativeFacts::from_bits(*bits)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_round_trips_and_refuses_other_shapes() {
        let facts = NativeFacts { stores: true, stores_images: true, rt_heap_views: true, ..NativeFacts::default() };
        let record = payload(&[7; 32], facts);
        assert_eq!(parse(&record), Some(([7; 32], facts)));
        assert_eq!(parse(&record[..32]), None);
        assert_eq!(parse(&[&record[..], &[0]].concat()), None);
        assert_eq!(parse(&[&[7; 32][..], &[0x20]].concat()), None);
    }

    #[test]
    fn every_variant_and_mode_has_its_own_input() {
        let variants = [
            Variant::Base,
            Variant::QuadMasked,
            Variant::RrStripped(RrRtBlend::Off),
            Variant::RrStripped(RrRtBlend::Strip(0.0)),
            Variant::RrStripped(RrRtBlend::Strip(0.5)),
            Variant::RrStripped(RrRtBlend::Raw),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for variant in variants {
            for wave32 in [false, true] {
                for diagnostics in [false, true] {
                    assert!(seen.insert(input(&[1; 32], variant, wave32, diagnostics, b"DXBC")));
                }
            }
        }
        assert!(seen.insert(input(&[2; 32], Variant::Base, false, false, b"DXBC")));
        assert!(seen.insert(input(&[1; 32], Variant::Base, false, false, b"DXBD")));
    }

    #[test]
    fn profile_follows_listed_and_unlisted_switches() {
        let profile = |var: &dyn Fn(&str) -> Option<OsString>| profile(var, &FileRules::default());
        let unset = profile(&|_| None);
        assert_eq!(unset, profile(&|name| (name == "LARP_BENCH").then(|| OsString::from("1"))));
        assert_ne!(unset, profile(&|name| (name == "LARP_SHADER_OPT").then(|| OsString::from("0"))));
        assert_ne!(unset, profile(&|name| (name == "LARP_CUBE_ARRAYS").then(|| OsString::from("0"))));
        assert_ne!(
            profile(&|name| (name == "LARP_SHADER_OPT").then(|| OsString::from("0"))),
            profile(&|name| (name == "LARP_SHADER_OPT").then(OsString::new)),
        );
    }

    #[test]
    fn the_wave_scalar_tests_switch_is_profiled_apart_from_the_active_list() {
        let with = |direct: Option<&str>| {
            profile(
                |name| match name {
                    "LARP_OPT_ACTIVE" => Some(OsString::from("WAVE-SCALAR-TESTS")),
                    "LARP_WAVE_SCALAR_TESTS" => direct.map(OsString::from),
                    _ => None,
                },
                &FileRules::default(),
            )
        };
        assert_ne!(with(None), with(Some("0")));
        assert_ne!(with(Some("1")), with(Some("0")));
    }

    #[test]
    fn every_scoped_source_is_profiled_by_name_and_digest_in_order() {
        let files = FileRules::default();
        let of = |scoped: &[(&str, [u8; 32])]| profile_of(Sources { scoped, ..Sources::BUILT }, |_| None, &files);
        let built = profile(|_| None, &files);
        assert!(crate::SCOPED_DIGESTS.len() > 1);
        assert_eq!(built, of(crate::SCOPED_DIGESTS));
        for at in 0..crate::SCOPED_DIGESTS.len() {
            let mut edited = crate::SCOPED_DIGESTS.to_vec();
            edited[at].1[31] ^= 1;
            assert_ne!(of(&edited), built, "{}", edited[at].0);
            let mut renamed = crate::SCOPED_DIGESTS.to_vec();
            renamed[at].0 = "emit/another.rs";
            assert_ne!(of(&renamed), built, "{}", crate::SCOPED_DIGESTS[at].0);
        }
        let mut swapped = crate::SCOPED_DIGESTS.to_vec();
        swapped.swap(0, 1);
        assert_ne!(of(&swapped), built);
        assert_ne!(of(&crate::SCOPED_DIGESTS[1..]), built);
    }

    #[test]
    fn rect_expanded_payload_codec_round_trips_and_rejects_corrupt() {
        let facts = NativeFacts {
            stores: true,
            stores_by_address: false,
            stores_images: true,
            rt_listed: false,
            rt_heap_views: true,
        };
        let fb = encode_rect_expanded_payload(RectVsPlan::FallbackGs, None, facts);
        assert_eq!(fb, vec![0]);
        assert_eq!(decode_rect_expanded_payload(&fb), Some(None));
        assert_eq!(decode_rect_expanded_payload(&[0, 1]), None);
        assert_eq!(decode_rect_expanded_payload(&[]), None);
        assert_eq!(decode_rect_expanded_payload(&[99]), None);

        for plan in [
            RectVsPlan::TiledVertsPerTile3To6,
            RectVsPlan::ExpandVertexIdGeneral,
            RectVsPlan::AffineVertexBuffer,
        ] {
            let body = b"encoded-host-shader";
            let encoded = encode_rect_expanded_payload(plan, Some(body), facts);
            assert_eq!(decode_rect_expanded_payload(&encoded), Some(Some((plan, facts, &body[..]))));
            assert_eq!(decode_rect_expanded_payload(&[plan.to_u8()]), None);
            assert_eq!(decode_rect_expanded_payload(&[plan.to_u8(), facts.to_bits()]), None);
            assert_eq!(decode_rect_expanded_payload(&[plan.to_u8(), 0xff, 1]), None);
            assert_eq!(encode_rect_expanded_payload(plan, None, facts), vec![0]);
        }
    }

    #[test]
    fn helper_input_and_rr_raw_variant_tags_stay_distinct() {
        let b = [0x42u8; 32];
        assert_ne!(
            helper_input(&b, Helper::RectListGs, &[Some(b"vs"), None]),
            helper_input(&b, Helper::RectListGs, &[Some(b"vs"), Some(&[])]),
        );
        assert_ne!(
            helper_input(&b, Helper::RectExpandedVs, &[Some(b"vs")]),
            helper_input(&b, Helper::QuadMaskPs, &[Some(b"vs")]),
        );
        let base = input(&b, Variant::Base, true, false, b"c");
        let rr_def = input(&b, Variant::RrRaw(RrRaw::default()), true, false, b"c");
        let rr_alt = input(&b, Variant::RrRaw(RrRaw { keep: 0x123 }), true, false, b"c");
        let strip = input(&b, Variant::RrStripped(RrRtBlend::Raw), true, false, b"c");
        assert_ne!(base, rr_def);
        assert_ne!(rr_def, rr_alt);
        assert_ne!(rr_def, strip);
    }
}
