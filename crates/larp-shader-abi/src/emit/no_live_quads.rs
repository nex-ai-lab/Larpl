use super::settings::host_is_amd;
use crate::Container;

/// Pixel programs translated with killed lanes leaving at the kill (`without_live_quads`)
/// on AMD GPUs when `LARP_NO_LIVE_QUADS` is unset or `default`: these three shaders trigger
/// world-entry `DXGI_ERROR_DEVICE_HUNG` (`0x887A0006`) on AMD RDNA drivers when killed lanes
/// stay live in the quad (kept sorted for binary search).
pub const DEFAULT_NO_LIVE_QUADS: [u64; 3] = [
    0x43fc_2af1_f709_20f1,
    0x59b1_ba49_4f18_c894,
    0xc10e_7d95_d826_6d2a,
];

/// Pixel programs recorded from prior AMD device removals (`no-live-quads-learned.txt`),
/// set once before shader translation via [`set_learned_no_live_quads`].
static LEARNED_NO_LIVE_QUADS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();

/// Sets the learned pixel program hashes for AMD `no_live_quads` recovery; the first call wins.
pub fn set_learned_no_live_quads(mut programs: Vec<u64>) {
    programs.sort_unstable();
    programs.dedup();
    let _ = LEARNED_NO_LIVE_QUADS.set(programs);
}

pub fn learned_no_live_quad(hash: u64) -> bool {
    LEARNED_NO_LIVE_QUADS
        .get()
        .is_some_and(|list| list.binary_search(&hash).is_ok())
}

/// Whether `container` is covered only by [`LEARNED_NO_LIVE_QUADS`] (so the shader cache keys
/// learned entries per program without invalidating the rest of the cache).
pub fn learned_no_live_quads_takes(container: &[u8]) -> bool {
    let learned = LEARNED_NO_LIVE_QUADS.get().map_or(&[][..], Vec::as_slice);
    learned_takes(no_live_quads(), host_is_amd(), learned, container)
}

fn learned_takes(asked: &NoLiveQuads, host_amd: bool, learned: &[u64], container: &[u8]) -> bool {
    *asked == NoLiveQuads::ByHost
        && host_amd
        && Container::parse(container).is_ok_and(|c| {
            let h = c.program_hash();
            learned.binary_search(&h).is_ok() && DEFAULT_NO_LIVE_QUADS.binary_search(&h).is_err()
        })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoLiveQuads {
    /// Unset / `default`: [`DEFAULT_NO_LIVE_QUADS`] on AMD, none on NVIDIA/Intel.
    ByHost,
    /// `0`, `off`, `none`.
    None,
    /// `1`, `on`, `all`.
    All,
    /// Explicit comma-separated 16-hex-digit program hashes (sorted, deduped).
    Named(Vec<u64>),
}

fn parse_no_live_quads(value: Option<&str>) -> NoLiveQuads {
    let v = value.map(str::trim).unwrap_or_default().to_ascii_lowercase();
    match v.as_str() {
        "" | "default" => NoLiveQuads::ByHost,
        "0" | "off" | "none" => NoLiveQuads::None,
        "1" | "on" | "all" => NoLiveQuads::All,
        list => {
            let parse_hash = |h: &str| {
                let h = h.strip_prefix("0x").unwrap_or(h);
                (h.len() == 16).then(|| u64::from_str_radix(h, 16).ok()).flatten()
            };
            let named: Option<Vec<u64>> = list
                .split(',')
                .map(str::trim)
                .filter(|h| !h.is_empty())
                .map(parse_hash)
                .collect();
            match named {
                Some(mut hashes) if !hashes.is_empty() => {
                    hashes.sort_unstable();
                    hashes.dedup();
                    NoLiveQuads::Named(hashes)
                }
                _ => NoLiveQuads::ByHost,
            }
        }
    }
}

impl NoLiveQuads {
    pub fn takes(&self, host_amd: bool, hash: u64) -> bool {
        match self {
            NoLiveQuads::ByHost => host_amd && DEFAULT_NO_LIVE_QUADS.binary_search(&hash).is_ok(),
            NoLiveQuads::None => false,
            NoLiveQuads::All => true,
            NoLiveQuads::Named(named) => named.binary_search(&hash).is_ok(),
        }
    }

    fn key(&self, host_amd: bool) -> Option<String> {
        match self {
            NoLiveQuads::ByHost => host_amd.then(|| {
                DEFAULT_NO_LIVE_QUADS
                    .iter()
                    .map(|h| format!("{h:016x}"))
                    .collect::<Vec<_>>()
                    .join(",")
            }),
            NoLiveQuads::None => None,
            NoLiveQuads::All => Some("all".to_owned()),
            NoLiveQuads::Named(named) => {
                Some(named.iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(","))
            }
        }
    }
}

pub fn no_live_quads() -> &'static NoLiveQuads {
    static ASKED: std::sync::OnceLock<NoLiveQuads> = std::sync::OnceLock::new();
    ASKED.get_or_init(|| parse_no_live_quads(std::env::var("LARP_NO_LIVE_QUADS").ok().as_deref()))
}

/// Active `LARP_NO_LIVE_QUADS` selection for this host (used for shader cache keying and logs).
/// Returns `None` on NVIDIA when unset/default so non-AMD cache keys stay untouched.
pub fn no_live_quads_key() -> Option<String> {
    no_live_quads().key(host_is_amd())
}

#[cfg(test)]
mod no_live_quads_tests {
    use super::{DEFAULT_NO_LIVE_QUADS, NoLiveQuads, parse_no_live_quads};

    const A: u64 = 0x43fc_2af1_f709_20f1;
    const B: u64 = 0xc10e_7d95_d826_6d2a;

    #[test]
    fn default_list_is_sorted_and_amd_only() {
        assert!(
            DEFAULT_NO_LIVE_QUADS.windows(2).all(|w| w[0] < w[1]),
            "DEFAULT_NO_LIVE_QUADS must stay sorted for binary_search"
        );
        for val in [None, Some(""), Some("default"), Some(" DEFAULT ")] {
            let parsed = parse_no_live_quads(val);
            assert_eq!(parsed, NoLiveQuads::ByHost, "{val:?}");
            for h in DEFAULT_NO_LIVE_QUADS {
                assert!(parsed.takes(true, h), "AMD must take default hash {h:016x}");
                assert!(!parsed.takes(false, h), "NVIDIA must not take default hash {h:016x}");
            }
            assert!(!parsed.takes(true, 0x1111_2222_3333_4444));
            assert!(parsed.key(false).is_none());
            assert_eq!(
                parsed.key(true).as_deref(),
                Some("43fc2af1f70920f1,59b1ba494f18c894,c10e7d95d8266d2a")
            );
        }
    }

    #[test]
    fn off_all_named_and_invalid_parse_correctly() {
        for off in ["0", "off", "none", " OFF "] {
            let p = parse_no_live_quads(Some(off));
            assert_eq!(p, NoLiveQuads::None);
            assert!(!p.takes(true, A) && !p.takes(false, A));
            assert!(p.key(true).is_none());
        }
        for all in ["1", "on", "all", "ALL"] {
            let p = parse_no_live_quads(Some(all));
            assert_eq!(p, NoLiveQuads::All);
            assert!(p.takes(true, A) && p.takes(false, 0xdead_beef_cafe_babe));
            assert_eq!(p.key(false).as_deref(), Some("all"));
        }
        let named = parse_no_live_quads(Some(" C10E7D95D8266D2A , 0x43fc2af1f70920f1, c10e7d95d8266d2a,"));
        assert_eq!(named, NoLiveQuads::Named(vec![A, B]));
        for amd in [false, true] {
            assert!(named.takes(amd, A) && named.takes(amd, B));
            assert!(!named.takes(amd, A + 1));
        }
        for bad in ["yes", "c10e7d95", "c10e7d95d8266d2a,xyz", ","] {
            assert_eq!(parse_no_live_quads(Some(bad)), NoLiveQuads::ByHost, "{bad:?}");
        }
    }
}

#[cfg(test)]
mod learned_tests {
    use super::{NoLiveQuads, learned_takes};
    use crate::Container;

    fn container(total: u32, digest: u8) -> Vec<u8> {
        let mut bytes = b"DXBC".to_vec();
        bytes.extend_from_slice(&[digest; 16]);
        bytes.extend_from_slice(&[1, 0, 0, 0]);
        bytes.extend_from_slice(&total.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes
    }

    fn whole(bytes: &[u8]) -> u64 {
        u64::from_be_bytes(blake3::hash(bytes).as_bytes()[..8].try_into().unwrap())
    }

    #[test]
    fn a_padded_container_learned_between_boots_is_taken_by_its_declared_bytes() {
        let exact = container(0x20, 7);
        let padded = [&exact[..], &[0; 12]].concat();
        let own = Container::parse(&exact).unwrap().program_hash();
        assert_eq!(own, whole(&exact));
        assert_eq!(Container::parse(&padded).unwrap().program_hash(), own);
        assert_ne!(whole(&padded), own);

        let by_host = NoLiveQuads::ByHost;
        for bytes in [&exact, &padded] {
            assert!(!learned_takes(&by_host, true, &[], bytes));
            assert!(learned_takes(&by_host, true, &[own], bytes));
            assert!(!learned_takes(&by_host, false, &[own], bytes));
            assert!(!learned_takes(&NoLiveQuads::None, true, &[own], bytes));
            assert!(!learned_takes(&NoLiveQuads::All, true, &[own], bytes));
        }
        assert!(!learned_takes(&by_host, true, &[whole(&padded)], &padded));
        assert!(!learned_takes(&by_host, true, &[own], b"not a container"));
    }
}
