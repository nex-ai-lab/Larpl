use crate::hostmem::{self, Place, Pool, mib};
use serde_json::{Value, json};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static EPOCH: AtomicU64 = AtomicU64::new(0);
static CONTROL: Mutex<()> = Mutex::new(());

pub(crate) fn epoch() -> u64 {
    EPOCH.load(Relaxed)
}

pub(crate) fn count(counter: &AtomicU64, reset: bool) -> u64 {
    if reset { counter.swap(0, Relaxed) } else { counter.load(Relaxed) }
}

pub fn snapshot(reset: bool) -> Value {
    let _control = CONTROL.lock().unwrap_or_else(|error| error.into_inner());
    if reset {
        crate::pt::retire_counter_samples();
        crate::rrdecode::frontdoor::retire_counter_samples();
        EPOCH.fetch_add(1, Relaxed);
    }
    let (bounce, half, reuse) = crate::pt::counter_snapshot(reset);
    let rr = crate::rrdecode::frontdoor::counter_snapshot(reset);
    let memory = hostmem::now();
    let rt = crate::rt::vram_snapshot();
    let [rt_card, rt_pc] = memory.pools[Pool::RayTracing as usize];
    let local = crate::host::host_if_initialized().and_then(|h| h.video_memory_segments()[0]);
    let mut pools = json!({});
    for (name, [card, pc]) in hostmem::TELEMETRY_POOLS.into_iter().zip(memory.pools) {
        pools[name] = json!({"card_mib": mib(card), "pc_mib": mib(pc)});
    }
    let aliases = crate::poolheap::counter_snapshot();
    let mut poolheap = json!({
        "alias_rr_pt_shared": aliases.rr_pt_shared,
        "alias_rr_pt_resets": aliases.rr_pt_resets
    });
    for (reason, [count, bytes]) in crate::poolheap::EXEMPT_REASONS.into_iter().zip(aliases.exempt) {
        poolheap[format!("alias_exempt_{reason}")] = json!(count);
        poolheap[format!("alias_exempt_{reason}_mib")] = json!(mib(bytes));
    }
    let records = crate::pc_bindless::records::vram_snapshot();
    let pieces = crate::pieces::vram_snapshot();
    let mut data = json!({
        "pt_bounce": bounce,
        "pt_rtao_half": half,
        "pt_reuse": reuse,
        "pt_probe_step1": crate::pt::probe_step1::counter_snapshot(reset),
        "rt_plants": crate::pt::plants::counter_snapshot(reset),
        "rr_frontdoor": rr,
        "hostmem": {
            "pools": pools,
            "dxgi_used_mib": local.map(|d| mib(d[1])),
            "dxgi_budget_mib": local.map(|d| mib(d[0])),
            "share_pool": crate::cardmem::sharing_active(),
            "card_bytes": memory.total(Place::Card),
            "pc_bytes": memory.total(Place::Pc),
            "card_free_bytes": memory.free[Place::Card as usize],
            "pc_free_bytes": memory.free[Place::Pc as usize]
        },
        "pc_records": {
            "live_mib": mib(records.live),
            "peak_mib": mib(records.peak),
            "cap_mib": mib(records.cap),
            "refused": records.refused
        },
        "pieces": {
            "whole_buffers": pieces.whole_256m_total,
            "whole_empty": pieces.whole_256m_empty,
            "whole_bytes": pieces.whole_bytes,
            "own_buffers": pieces.own_buffers,
            "own_bytes": pieces.own_bytes,
            "live_bytes": pieces.live_bytes,
            "live_pieces": pieces.live_pieces,
            "reserved_units": pieces.reserved_units,
            "sparse_reserved_bytes": pieces.sparse_reserved_bytes,
            "sparse_mapped_bytes": pieces.sparse_mapped_bytes,
            "total_bytes": pieces.whole_bytes + pieces.own_bytes + pieces.sparse_mapped_bytes
        },
        "rt": {
            "card_bytes": rt_card,
            "pc_bytes": rt_pc,
            "slab_bytes": rt.slab_bytes,
            "leased_bytes": rt.leased_bytes,
            "oversize_spares": rt.oversize_spares
        }
    });
    data["poolheap"] = poolheap;
    #[cfg(feature = "diagnostics")]
    {
        data["top_committed_textures"] = Value::Array(hostmem::top_committed_textures(40));
    }
    data
}

#[test]
fn dump_exposes_all_pools_and_live_gauges() {
    let data = snapshot(false);
    let pools = data["hostmem"]["pools"].as_object().unwrap();
    assert_eq!(pools.len(), 13);
    for name in hostmem::TELEMETRY_POOLS {
        assert!(pools[name]["card_mib"].is_number() && pools[name]["pc_mib"].is_number());
    }
    for reason in crate::poolheap::EXEMPT_REASONS {
        assert!(data["poolheap"][format!("alias_exempt_{reason}")].is_number());
    }
    assert!(data["pc_records"]["refused"].is_number());
    assert!(data["pieces"]["sparse_mapped_bytes"].is_number());
    assert_eq!(data["top_committed_textures"].is_array(), cfg!(feature = "diagnostics"));
}
