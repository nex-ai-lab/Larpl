//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures).

pub mod frustum;
pub mod hooks;
pub mod mips;
pub mod phone_exposure;
pub mod prompts;
pub mod seed_pipelines;
pub mod settings;
pub mod sgd5;
pub mod subrender;

/// Retail Xbox Series master 1.0.2.1 BLAKE3 hash.
pub const RETAIL_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
/// `Native-VI-baketls.exe` (scarlett-gut `--tls-mode=bake-thunks`, 0 Xbox DLLs) BLAKE3 hash.
pub const NATIVE_VI_BAKETLS_BLAKE3: &str =
    "c5d9cd7973c6e41ae6e71db4641b5e54ed9a9fd5bd17aefc21f4bac5660d8e7a";
/// `Native-VI.exe` (scarlett-gut `--tls-mode=keep-index0`, 0 Xbox DLLs) BLAKE3 hash.
pub const NATIVE_VI_BLAKE3: &str =
    "fc2dbcd4a7c686f096c9e4d3006061dba37f1b8141f1bcb634206b734d410abc";
/// `Native-VI-step2.exe` (scarlett-gut Step 1+2 baked SGA detours) BLAKE3 hash.
pub const NATIVE_VI_STEP2_BLAKE3: &str =
    "cae7217664314526cbbbe9eefd6c68a4a095ba8e1304d717acd71a8e654bf7d2";
/// `Native-VI-clwbhook.exe` (scarlett-gut `--clwb-mode=hook`) BLAKE3 hash.
pub const NATIVE_VI_CLWBHOOK_BLAKE3: &str =
    "92f944cf5894dd36dfadfef57ea26a022a57beb46dcd816d29742c776c19e256";

const RETAIL_KEY_PROMPTS: prompts::HookOffsets = prompts::HookOffsets {
    movie_address_builder: prompts::PointerOffset(0x62f_3388),
    string_assign: prompts::CodeOffset(0xeb_ba60),
    class_lookup: prompts::CodeOffset(0x58f_2b90),
    class_lookup_entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60],
};

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Canonical retail BLAKE3 whose `.text` RVA table applies to this build.
    pub canonical_blake3: &'static str,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
    /// The script dispatch slot and pause Exit binding verified on build 1.0.2.1.
    pub has_native_pause_exit: bool,
    /// Pipeline keys its draws asked for in earlier runs.
    pub seed_pipelines: seed_pipelines::SeedPipelines,
}

/// Builds we support.
pub static KNOWN_BUILDS: &[KnownBuild] = &[
    KnownBuild {
        label: "Xbox Series master",
        blake3: RETAIL_BLAKE3,
        canonical_blake3: RETAIL_BLAKE3,
        key_prompts: RETAIL_KEY_PROMPTS,
        has_native_pause_exit: true,
        seed_pipelines: seed_pipelines::XBOX_SERIES_MASTER,
    },
    KnownBuild {
        label: "Larp (baked TLS)",
        blake3: NATIVE_VI_BAKETLS_BLAKE3,
        canonical_blake3: RETAIL_BLAKE3,
        key_prompts: RETAIL_KEY_PROMPTS,
        has_native_pause_exit: true,
        seed_pipelines: seed_pipelines::XBOX_SERIES_MASTER,
    },
    KnownBuild {
        label: "Larp (keep-index0)",
        blake3: NATIVE_VI_BLAKE3,
        canonical_blake3: RETAIL_BLAKE3,
        key_prompts: RETAIL_KEY_PROMPTS,
        has_native_pause_exit: true,
        seed_pipelines: seed_pipelines::XBOX_SERIES_MASTER,
    },
    KnownBuild {
        label: "Larp (step2 detours)",
        blake3: NATIVE_VI_STEP2_BLAKE3,
        canonical_blake3: RETAIL_BLAKE3,
        key_prompts: RETAIL_KEY_PROMPTS,
        has_native_pause_exit: true,
        seed_pipelines: seed_pipelines::XBOX_SERIES_MASTER,
    },
    KnownBuild {
        label: "Larp (clwb hook)",
        blake3: NATIVE_VI_CLWBHOOK_BLAKE3,
        canonical_blake3: RETAIL_BLAKE3,
        key_prompts: RETAIL_KEY_PROMPTS,
        has_native_pause_exit: true,
        seed_pipelines: seed_pipelines::XBOX_SERIES_MASTER,
    },
];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

/// Maps any recognized build alias (such as `Native-VI-baketls.exe`) to its
/// canonical retail BLAKE3 hash for `.text` RVA lookups; unknown hashes pass
/// through unchanged.
pub fn canonical_blake3(blake3_hex: &str) -> &str {
    identify(blake3_hex).map_or(blake3_hex, |b| b.canonical_blake3)
}

/// Returns `true` when `build` shares the retail Xbox Series master `.text` RVAs.
pub fn is_retail_equivalent(build: &KnownBuild) -> bool {
    build.canonical_blake3.eq_ignore_ascii_case(RETAIL_BLAKE3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_vi_baketls_identifies_as_retail_equivalent() {
        let retail = identify(RETAIL_BLAKE3).expect("retail build present");
        let baketls = identify(NATIVE_VI_BAKETLS_BLAKE3).expect("Native-VI-baketls present");
        assert!(is_retail_equivalent(retail));
        assert!(is_retail_equivalent(baketls));
        assert_eq!(baketls.canonical_blake3, RETAIL_BLAKE3);
        assert_eq!(canonical_blake3(NATIVE_VI_BAKETLS_BLAKE3), RETAIL_BLAKE3);
        assert_eq!(
            canonical_blake3(&NATIVE_VI_BAKETLS_BLAKE3.to_ascii_uppercase()),
            RETAIL_BLAKE3
        );
        assert_eq!(baketls.has_native_pause_exit, retail.has_native_pause_exit);
        assert_eq!(
            baketls.key_prompts.class_lookup.0,
            retail.key_prompts.class_lookup.0
        );
        assert_eq!(baketls.seed_pipelines.drawn, retail.seed_pipelines.drawn);
        assert_eq!(baketls.seed_pipelines.quads, retail.seed_pipelines.quads);
        assert!(hooks::hooks(NATIVE_VI_BAKETLS_BLAKE3).is_some());
        assert!(mips::mips(NATIVE_VI_BAKETLS_BLAKE3).is_some());
    }

    #[test]
    fn all_native_vi_variants_resolve_and_unknown_hash_stays_none() {
        for hash in [
            NATIVE_VI_BAKETLS_BLAKE3,
            NATIVE_VI_BLAKE3,
            NATIVE_VI_STEP2_BLAKE3,
            NATIVE_VI_CLWBHOOK_BLAKE3,
        ] {
            let b = identify(hash).expect("variant identified");
            assert!(is_retail_equivalent(b));
            assert!(hooks::hooks(hash).is_some());
            assert!(mips::mips(hash).is_some());
        }
        let unknown = "0000000000000000000000000000000000000000000000000000000000000000";
        assert!(identify(unknown).is_none());
        assert_eq!(canonical_blake3(unknown), unknown);
        assert!(hooks::hooks(unknown).is_none());
        assert!(mips::mips(unknown).is_none());
    }
}
