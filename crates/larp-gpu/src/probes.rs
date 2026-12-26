//! Bounded stride-64 paint SRVs for RT resolves. Their fallback buffer can
//! have only one element. Out-of-range reads must see zero, even when the
//! allocation is followed by other data in the same heap.
//! Adapted from ZakME/larp-club-sandwich bc2a7e10 (GPL-3.0-or-later).

use std::sync::OnceLock;

fn parse_paint_bounded_env(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no" | "none"
        )
    })
}

pub(crate) fn rt_paint_bounded_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_RT_PAINT_BOUNDED").ok();
        let on = parse_paint_bounded_env(raw.as_deref());
        tracing::info!(
            on,
            "bounded stride-64 RT paint SRVs (LARP_RT_PAINT_BOUNDED)"
        );
        on
    })
}

/// Table entries whose reads can step past the bound buffer end and rely on
/// console OOB-reads-zero (ZakME `bc2a7e10`). In `<material>:CS_RaytracingResolve_*`
/// passes (identified by binding both stride-68 and stride-116 SRVs), batched props,
/// trunks, and trees read stride-64 paint SRVs past a 1-element fallback buffer; under
/// whole-heap `BYTES_IN_HEAP` addressing those OOB reads pull stale frame memory.
pub(crate) fn ended_entries(
    used: &[larp_shader::UsedResource],
    slot: u8,
) -> impl Iterator<Item = u32> + '_ {
    let list = |u: &larp_shader::UsedResource, stride: u32| {
        u.kind == larp_shader::ResourceType::Srv && u.stride == stride
    };
    let looks_up_hits = [68, 116]
        .iter()
        .all(|&stride| used.iter().any(|u| list(u, stride)));
    used.iter()
        .filter(move |u| looks_up_hits && u.slot == slot && list(u, 64))
        .map(|u| u.table_offset_dwords / 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_lookups_give_their_64_byte_records_an_end() {
        use larp_shader::ResourceType::{Srv, Uav};
        let list = |kind, slot, entry: u32, stride| larp_shader::UsedResource {
            kind,
            root: larp_shader::RootType::Table,
            table_offset_dwords: entry * 8,
            lower_bound: 200 + entry,
            stride,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let entries = |used: &[larp_shader::UsedResource], slot| {
            ended_entries(used, slot).collect::<Vec<_>>()
        };
        let resolve = [
            list(Srv, 1, 3, 68),
            list(Srv, 1, 4, 116),
            list(Srv, 1, 7, 64),
            list(Srv, 1, 30, 64),
            list(Uav, 1, 12, 64),
            list(Srv, 1, 15, 4),
            list(Srv, 0, 2, 64),
        ];
        assert_eq!(entries(&resolve, 1), vec![7, 30]);
        assert_eq!(entries(&resolve, 0), vec![2]);
        // Without both stride-68 and stride-116 SRVs, stride-64 SRVs stay on BYTES_IN_HEAP.
        assert!(entries(&resolve[1..], 1).is_empty());
    }

    #[test]
    fn bounded_paint_defaults_on_and_allows_disable() {
        assert!(parse_paint_bounded_env(None));
        assert!(parse_paint_bounded_env(Some("1")));
        for off in ["0", "off", "FALSE", "no", "none"] {
            assert!(!parse_paint_bounded_env(Some(off)), "{off}");
        }
    }
}
