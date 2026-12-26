//! Keys of the graphics pipelines draws asked for in earlier runs of a
//! build, shipped so a first run keeps and warms them before its own cache
//! lists them. Only `make::key_of` digests: no shader or state bytes.

/// The drawn and quad mask variant pipeline keys of one build, one
/// 32-digit lowercase hex key per line.
#[derive(Debug, Clone, Copy)]
pub struct SeedPipelines {
    pub drawn: &'static str,
    pub quads: &'static str,
}

pub(crate) const XBOX_SERIES_MASTER: SeedPipelines = SeedPipelines {
    drawn: include_str!("seed_pipelines/drawn-b99f876b74d4a77f.txt"),
    quads: include_str!("seed_pipelines/quad-b99f876b74d4a77f.txt"),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KNOWN_BUILDS;

    fn keys(list: &str) -> Vec<&str> {
        assert!(list.ends_with('\n'), "a seed list ends with a line feed");
        list.lines().collect()
    }

    fn is_key(line: &str) -> bool {
        line.len() == 32 && line.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }

    #[test]
    fn every_seed_line_is_one_sorted_unique_32_digit_lowercase_hex_key() {
        for build in KNOWN_BUILDS {
            for list in [build.seed_pipelines.drawn, build.seed_pipelines.quads] {
                let keys = keys(list);
                assert!(!keys.is_empty(), "{}", build.label);
                assert!(keys.iter().all(|k| is_key(k)), "{}", build.label);
                assert!(keys.windows(2).all(|w| w[0] < w[1]), "{}", build.label);
            }
        }
    }

    #[test]
    fn the_master_build_seeds_its_frontier_draws_and_every_quad_was_drawn() {
        let drawn = keys(XBOX_SERIES_MASTER.drawn);
        let quads = keys(XBOX_SERIES_MASTER.quads);
        assert_eq!((drawn.len(), quads.len()), (2738, 283));
        assert!(
            drawn
                .binary_search(&"fe82fb68eae0270d80818df967132d79")
                .is_ok()
        );
        assert!(quads.iter().all(|q| drawn.binary_search(q).is_ok()));
        let master = KNOWN_BUILDS
            .iter()
            .find(|b| b.blake3.starts_with("b99f876b74d4a77f"));
        assert_eq!(
            master.map(|b| b.seed_pipelines.drawn),
            Some(XBOX_SERIES_MASTER.drawn)
        );
    }

    #[test]
    fn warmup_seeds_the_live_drive_pipeline_misses() {
        let drawn = keys(XBOX_SERIES_MASTER.drawn);
        for key in [
            "bc623e9edd365ab8a299eacb98f8da37",
            "01f40f9eab16dfbed3305ce6cffb8d24",
            "6bc0fbac01fd06c27f9087a5d55bd1e9",
            "ff1c56979296f364a60e3d9e075e7cec",
        ] {
            assert!(drawn.binary_search(&key).is_ok(), "missing live drive pipeline {key}");
        }
    }

    #[test]
    fn warmup_seeds_the_morning_route_pipeline_misses() {
        let drawn = keys(XBOX_SERIES_MASTER.drawn);
        for key in [
            "8f30f466eb8359322775c4eb27f9505c",
            "92bcebe1f2ecaef9522b80e22d54cdab",
            "6bf5f8b7e4173f7e8cfcc7b90ea4761b",
            "de90a147fb923e15d4c23fa0e71efd94",
        ] {
            assert!(drawn.binary_search(&key).is_ok(), "missing route pipeline {key}");
        }
    }
}
