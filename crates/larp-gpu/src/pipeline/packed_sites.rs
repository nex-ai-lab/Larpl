use std::collections::BTreeMap;
use std::sync::Mutex;

use larp_shader_abi::pack_alias::NativeFacts;

pub(crate) const PROGRAMS: usize = 0;

#[derive(Clone, Copy, Default)]
struct Walks {
    listed: bool,
    heap_views: bool,
}

static WALKS: Mutex<BTreeMap<u64, Walks>> = Mutex::new(BTreeMap::new());

pub(crate) fn note(hash: &str, facts: NativeFacts) {
    if !(facts.rt_listed || facts.rt_heap_views) {
        return;
    }
    let Ok(hash) = u64::from_str_radix(hash, 16) else { return };
    let walks = Walks { listed: facts.rt_listed, heap_views: facts.rt_heap_views };
    WALKS.lock().unwrap_or_else(|e| e.into_inner()).insert(hash, walks);
}

fn walks(hash: u64) -> Walks {
    WALKS.lock().unwrap_or_else(|e| e.into_inner()).get(&hash).copied().unwrap_or_default()
}

pub(crate) fn listed(hash: u64) -> bool {
    walks(hash).listed
}

pub(crate) fn heap_views(hash: u64) -> bool {
    walks(hash).heap_views
}

pub(crate) fn program(_hash: u64) -> Option<usize> {
    None
}

#[cfg(feature = "diagnostics")]
pub(crate) fn program_hash(_place: usize) -> Option<u64> {
    None
}

#[cfg(feature = "diagnostics")]
pub(crate) fn sites_listed() -> usize {
    0
}

#[cfg(feature = "diagnostics")]
pub(crate) fn counter_site(_ordinal: usize) -> Option<(u64, usize, usize, usize)> {
    None
}

#[cfg(feature = "diagnostics")]
pub(crate) fn has_body(_ordinal: usize) -> bool {
    false
}

#[cfg(feature = "diagnostics")]
pub(crate) fn view_slot(_ordinal: u32) -> Option<u32> {
    None
}
