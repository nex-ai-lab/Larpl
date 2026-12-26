//! Only committed allocations in the two texture pools. No COM references.
use super::{Pool, TELEMETRY_POOLS, mib};
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, Once};
use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;

#[derive(Clone, Copy)]
struct Entry {
    ptr: usize,
    pool: Pool,
    width: u64,
    height: u32,
    format: i32,
    flags: i32,
    caller: &'static Location<'static>,
}

// A fresh serial for each tag, even if the same address is retagged before
// the previous tag is released. Keep the largest entries at the front.
type Key = (Reverse<u64>, u64);
static LIVE: Mutex<BTreeMap<Key, Entry>> = Mutex::new(BTreeMap::new());
static NEXT: AtomicU64 = AtomicU64::new(1);

pub(super) struct Registration(Key);

impl Registration {
    #[track_caller]
    pub(super) fn new(
        pool: Pool,
        ptr: usize,
        bytes: u64,
        desc: &D3D12_RESOURCE_DESC,
    ) -> Option<Self> {
        if !matches!(pool, Pool::Textures | Pool::Sharpen) {
            return None;
        }
        let key = (Reverse(bytes), NEXT.fetch_add(1, Relaxed));
        let entry = Entry {
            ptr,
            pool,
            width: desc.Width,
            height: desc.Height,
            format: desc.Format.0,
            flags: desc.Flags.0,
            caller: Location::caller(),
        };
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, entry);
        Some(Self(key))
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.0);
    }
}

pub(crate) fn top_committed_textures(limit: usize) -> Vec<Value> {
    let entries: Vec<_> = LIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .take(limit)
        .map(|(&key, &entry)| (key, entry))
        .collect();
    entries.into_iter().map(|((Reverse(bytes), id), e)| {
        let file = e.caller.file().rsplit(['/', '\\']).next().unwrap_or_default();
        json!({
            "id": id, "ptr": format!("{:#x}", e.ptr), "pool": TELEMETRY_POOLS[e.pool as usize],
            "bytes": bytes, "mib": mib(bytes), "width": e.width, "height": e.height,
            "fmt": e.format, "flags": e.flags, "caller_tag": format!("{file}:{}", e.caller.line())
        })
    }).collect()
}

pub(crate) fn log_once() {
    static LOG: Once = Once::new();
    LOG.call_once(|| {
        if std::env::var("LARP_VRAM_XRAY").as_deref() == Ok("1") {
            let top = Value::Array(top_committed_textures(20));
            tracing::info!(target: "vram_telemetry", "vram_xray top_committed_textures={top}");
        }
    });
}

#[test]
fn registration_survives_pointer_reuse_and_ranks_both_pools() {
    let desc = D3D12_RESOURCE_DESC {
        Width: 1234,
        Height: 567,
        ..Default::default()
    };
    assert!(Registration::new(Pool::Copies, 1, 1, &desc).is_none());
    let old = Registration::new(Pool::Textures, 1, u64::MAX - 1, &desc).unwrap();
    let new = Registration::new(Pool::Sharpen, 1, u64::MAX, &desc).unwrap();
    let ids = [(new.0).1, (old.0).1];
    let top = top_committed_textures(2);
    assert_eq!(top[0]["id"], ids[0]);
    assert_eq!(top[0]["width"], 1234);
    assert_eq!(top[1]["id"], ids[1]);
    drop(old);
    assert_eq!(top_committed_textures(1)[0]["id"], ids[0]);
    drop(new);
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    assert!(live.keys().all(|key| !ids.contains(&key.1)));
}

#[test]
fn dump_serializes_only_the_largest_forty_live_entries() {
    let _host = crate::host::host().expect("D3D12 test adapter");
    let desc = D3D12_RESOURCE_DESC {
        Width: 1920,
        Height: 1080,
        ..Default::default()
    };
    let live: Vec<_> = (1..=10_000)
        .map(|n| Registration::new(Pool::Textures, n, (n as u64) << 16, &desc).unwrap())
        .collect();
    let start = std::time::Instant::now();
    let dump = crate::diag_counters::snapshot(false);
    let json = serde_json::to_vec(&dump).unwrap();
    eprintln!(
        "VRAM dump with {} synthetic tags, {} JSON bytes in {:?}",
        live.len(),
        json.len(),
        start.elapsed()
    );
    let top = dump["top_committed_textures"].as_array().unwrap();
    assert_eq!(top.len(), 40);
    assert!(
        top.windows(2)
            .all(|pair| pair[0]["bytes"].as_u64() >= pair[1]["bytes"].as_u64())
    );
    assert!(top[39]["bytes"].as_u64().unwrap() >= 9961 << 16);
}
