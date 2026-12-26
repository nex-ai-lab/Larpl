//! One owner per title entry shared by a host detour and a recomp replacement:
//! recomp publishes into the host hook's slot instead of patching a claimed entry.

use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}};

const HOST_SLOTS: usize = 8;
const OWNED_SLOTS: usize = 160;
const SAVED_MAX: usize = 24;

struct HostClaim {
    rva: AtomicUsize,
    body: AtomicPtr<AtomicUsize>,
    original: AtomicUsize,
}

impl HostClaim {
    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY: Self = Self {
        rva: AtomicUsize::new(0),
        body: AtomicPtr::new(std::ptr::null_mut()),
        original: AtomicUsize::new(0),
    };
}

struct Owned {
    rva: AtomicUsize,
    saved: [AtomicU64; SAVED_MAX / 8],
    saved_len: AtomicUsize,
    replacement: AtomicUsize,
    yielded: AtomicUsize,
}

impl Owned {
    #[allow(clippy::declare_interior_mutable_const)]
    const EMPTY: Self = Self {
        rva: AtomicUsize::new(0),
        saved: [const { AtomicU64::new(0) }; SAVED_MAX / 8],
        saved_len: AtomicUsize::new(0),
        replacement: AtomicUsize::new(0),
        yielded: AtomicUsize::new(0),
    };
}

static HOST: [HostClaim; HOST_SLOTS] = [HostClaim::EMPTY; HOST_SLOTS];
static OWNED: [Owned; OWNED_SLOTS] = [Owned::EMPTY; OWNED_SLOTS];
static PUBLISHED: [AtomicUsize; HOST_SLOTS] = [const { AtomicUsize::new(0) }; HOST_SLOTS];

fn host_claim(rva: usize) -> Option<(usize, &'static HostClaim)> {
    HOST.iter().enumerate().find(|(_, c)| rva != 0 && c.rva.load(Acquire) == rva)
}

fn owned(rva: usize) -> Option<&'static Owned> {
    OWNED.iter().find(|o| rva != 0 && o.rva.load(Acquire) == rva)
}

/// Registers the host detour at `rva` as the single owner of that entry.
/// `body` is the slot the hook calls through; it must already hold the host
/// trampoline (the function as it was). If recomp yielded this entry earlier,
/// its replacement is published into `body` now. Returns `false` when the
/// claim table is full or `rva` is 0.
pub fn host_owns(rva: usize, body: &'static AtomicUsize) -> bool {
    if rva == 0 {
        return false;
    }
    let slot = match host_claim(rva) {
        Some((i, _)) => i,
        None => match HOST.iter().position(|c| c.rva.compare_exchange(0, rva, AcqRel, Acquire).is_ok()) {
            Some(i) => i,
            None => return false,
        },
    };
    let claim = &HOST[slot];
    claim.original.store(body.load(Acquire), Release);
    claim.body.store(body as *const AtomicUsize as *mut AtomicUsize, Release);
    if let Some(o) = owned(rva).filter(|o| o.yielded.load(Acquire) != 0) {
        let replacement = o.replacement.load(Acquire);
        body.store(replacement, Release);
        PUBLISHED[slot].store(replacement, Release);
    }
    true
}

/// Whether a host detour owns the entry at `rva`.
pub fn host_claimed(rva: usize) -> bool {
    host_claim(rva).is_some_and(|(_, c)| !c.body.load(Acquire).is_null())
}

/// The function as it was behind the host detour at `rva` (its trampoline).
pub fn host_original(rva: usize) -> Option<usize> {
    host_claim(rva).map(|(_, c)| c.original.load(Acquire)).filter(|&a| a != 0)
}

/// The recomp body published into the host slot at `rva`, if any.
pub fn published(rva: usize) -> Option<usize> {
    host_claim(rva).map(|(i, _)| PUBLISHED[i].load(Acquire)).filter(|&a| a != 0)
}

/// Publishes `replacement` into the host-owned slot at `rva` and returns
/// `true`; returns `false` when no host detour owns `rva`.
pub(crate) fn publish(rva: usize, replacement: usize) -> bool {
    let Some((i, claim)) = host_claim(rva) else { return false };
    let body = claim.body.load(Acquire);
    if body.is_null() {
        return false;
    }
    unsafe { &*body }.store(replacement, Release);
    PUBLISHED[i].store(replacement, Release);
    true
}

pub(crate) fn record_owned(rva: usize, saved: &[u8], replacement: usize) -> bool {
    if saved.len() > SAVED_MAX {
        return false;
    }
    let mut words = [0u8; SAVED_MAX];
    words[..saved.len()].copy_from_slice(saved);
    let slot = match owned(rva) {
        Some(o) => o,
        None => match OWNED.iter().find(|o| o.rva.compare_exchange(0, rva, AcqRel, Acquire).is_ok()) {
            Some(o) => o,
            None => return false,
        },
    };
    for (cell, chunk) in slot.saved.iter().zip(words.chunks_exact(8)) {
        cell.store(u64::from_le_bytes(chunk.try_into().unwrap_or_default()), Relaxed);
    }
    slot.saved_len.store(saved.len(), Relaxed);
    slot.replacement.store(replacement, Relaxed);
    slot.yielded.store(0, Release);
    true
}

/// Whether recomp currently owns the entry at `rva`, either by its own patch
/// or through a host slot it published into.
pub fn recomp_owns(rva: usize) -> bool {
    owned(rva).is_some_and(|o| o.yielded.load(Acquire) == 0) || published(rva).is_some()
}

fn yield_saved(rva: usize) -> Option<Vec<u8>> {
    let o = owned(rva).filter(|o| o.yielded.load(Acquire) == 0)?;
    let mut saved: Vec<u8> = o.saved.iter().flat_map(|w| w.load(Relaxed).to_le_bytes()).collect();
    saved.truncate(o.saved_len.load(Relaxed));
    Some(saved)
}

/// Restores the title bytes recomp overwrote at `base + rva` so a host
/// detour can be placed there; [`host_owns`] then hands the host slot the
/// replacement. Returns `false` when recomp does not own `rva`.
///
/// # Safety
/// `base + rva` is the mapped entry recomp patched and no thread runs it.
#[cfg(windows)]
pub unsafe fn yield_to_host(base: usize, rva: usize) -> bool {
    let Some(saved) = yield_saved(rva) else { return false };
    if unsafe { super::write_code_bytes(base + rva, &saved) }.is_err() {
        return false;
    }
    mark_yielded(rva);
    true
}

/// Test-only twin of [`yield_to_host`] for plain writable memory.
///
/// # Safety
/// `at` is writable for the bytes recomp saved.
pub unsafe fn yield_into(at: usize, rva: usize) -> bool {
    let Some(saved) = yield_saved(rva) else { return false };
    unsafe { std::ptr::copy_nonoverlapping(saved.as_ptr(), at as *mut u8, saved.len()) };
    mark_yielded(rva);
    true
}

fn mark_yielded(rva: usize) {
    if let Some(o) = owned(rva) {
        o.yielded.store(1, Release);
    }
}

/// Every entry recomp owns, by patch or by host slot, in registration order.
pub fn owned_rvas() -> Vec<usize> {
    let mut out: Vec<usize> = OWNED
        .iter()
        .filter(|o| o.yielded.load(Acquire) == 0)
        .map(|o| o.rva.load(Acquire))
        .filter(|&r| r != 0)
        .collect();
    out.extend(HOST.iter().enumerate().filter(|(i, _)| PUBLISHED[*i].load(Acquire) != 0).map(|(_, c)| c.rva.load(Acquire)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    static BODY_A: AtomicUsize = AtomicUsize::new(0);
    static BODY_B: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn host_first_then_recomp_publishes_into_the_host_slot() {
        let rva = 0x7f00_0010;
        BODY_A.store(0xAAAA, Release);
        assert!(host_owns(rva, &BODY_A));
        assert!(host_claimed(rva));
        assert_eq!(host_original(rva), Some(0xAAAA));
        assert!(!recomp_owns(rva));
        assert!(publish(rva, 0xBBBB));
        assert_eq!(BODY_A.load(Acquire), 0xBBBB);
        assert_eq!(host_original(rva), Some(0xAAAA));
        assert!(recomp_owns(rva));
        assert_eq!(HOST.iter().filter(|c| c.rva.load(Acquire) == rva).count(), 1);
    }

    #[test]
    fn recomp_first_yields_its_bytes_and_the_host_gets_the_replacement() {
        let rva = 0x7f00_0020;
        let mut code = [0xe9u8, 1, 2, 3, 4, 0x90, 0x90];
        assert!(record_owned(rva, &[0x41, 0x57, 0x41, 0x56, 0x41], 0xCCCC));
        assert!(recomp_owns(rva));
        assert!(!publish(rva, 0xDDDD));
        assert!(unsafe { yield_into(code.as_mut_ptr() as usize, rva) });
        assert_eq!(code[..5], [0x41, 0x57, 0x41, 0x56, 0x41]);
        assert!(!recomp_owns(rva));
        BODY_B.store(0x1111, Release);
        assert!(host_owns(rva, &BODY_B));
        assert_eq!(BODY_B.load(Acquire), 0xCCCC);
        assert_eq!(host_original(rva), Some(0x1111));
        assert!(recomp_owns(rva));
        assert!(!unsafe { yield_into(code.as_mut_ptr() as usize, rva) });
    }

    #[test]
    fn unclaimed_entries_are_neither_published_nor_yielded() {
        assert!(!publish(0x7f00_0030, 1));
        assert!(!host_claimed(0x7f00_0030));
        assert!(!host_owns(0, &BODY_A));
        let mut code = [0u8; 5];
        assert!(!unsafe { yield_into(code.as_mut_ptr() as usize, 0x7f00_0030) });
        assert_eq!(code, [0; 5]);
    }

    #[test]
    fn a_longer_patch_gives_back_every_byte_it_overwrote() {
        let rva = 0x7f00_0040;
        let title: Vec<u8> = (0x40..0x51).collect();
        let mut code = [0xccu8; 20];
        assert!(record_owned(rva, &title, 0xEEEE));
        assert!(!record_owned(0x7f00_0050, &[0u8; 25], 0xEEEE));
        assert!(unsafe { yield_into(code.as_mut_ptr() as usize, rva) });
        assert_eq!(code[..title.len()], title[..]);
        assert_eq!(code[title.len()..], [0xcc; 3]);
    }
}
