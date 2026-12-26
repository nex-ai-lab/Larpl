//! One owner per title entry shared by a host detour and a recomp replacement:
//! recomp publishes into the host hook's slot instead of patching a claimed entry.

use std::sync::OnceLock;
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

static BAKED_SGA_RVAS: OnceLock<[u32; crate::baked_sga::SLOT_COUNT]> = OnceLock::new();

const BAKED_SGA_BODIES: [(u32, u32); crate::baked_sga::SLOT_COUNT] = [
    (0x7270, 0x7323), (0x320e0, 0x32130), (0x32130, 0x3251d), (0x32520, 0x33cb5),
    (0x56a20, 0x56b95), (0x575f0, 0x5764e), (0x75480, 0x75a08), (0x94360, 0x94459),
    (0xbfa70, 0xbffc9), (0xf9f00, 0xfa0b0), (0x10e0b0, 0x10e163), (0x13e340, 0x13e468),
    (0x164ee0, 0x164f10), (0x188430, 0x18857d), (0x274750, 0x274948), (0x343e80, 0x3441e9),
    (0x3441f0, 0x3443a2), (0x34beb0, 0x34c146), (0x4f4210, 0x4f4b54), (0x6c6630, 0x6c668c),
    (0x6ebaa0, 0x6ebbe2), (0x7d2150, 0x7d21ac), (0x979c40, 0x979d76), (0xa71de0, 0xa71f26),
    (0xb18dc0, 0xb18df4), (0xb96f50, 0xb97077), (0xbd96a0, 0xbd97bf), (0xbfae70, 0xbfae91),
    (0xc4b030, 0xc4b3e6), (0xcc2960, 0xcc2a5e), (0xea6c60, 0xea6f11), (0xf2c470, 0xf2cd18),
    (0xfa09f0, 0xfa0e4d), (0xfe4e50, 0xfe5619), (0x12b9800, 0x12b9830), (0x14a6940, 0x14a6a22),
    (0x1560960, 0x15609b6), (0x161d080, 0x161d0d2), (0x16475f0, 0x1647625), (0x16f7100, 0x16f724f),
    (0x193de10, 0x193e3d9), (0x1a0dc40, 0x1a0dd15), (0x1a0e040, 0x1a0e096), (0x1b4d9f0, 0x1b4da86),
    (0x1c744f0, 0x1c745f3), (0x1cf3280, 0x1cf33ac), (0x1d0b2b0, 0x1d0b364), (0x1d6bdf0, 0x1d6c062),
    (0x1d6e620, 0x1d6e699), (0x1f75f60, 0x1f76065), (0x2215fd0, 0x22160ad), (0x2216390, 0x22163bd),
    (0x22163d0, 0x2216940), (0x2216940, 0x2216a5f), (0x221ad20, 0x221ad49), (0x2472e80, 0x2472ee9),
    (0x2472ef0, 0x2472f11), (0x2473090, 0x24731bf), (0x24731c0, 0x247323d), (0x2474500, 0x247461e),
    (0x2474660, 0x2474683), (0x24746d0, 0x24746f9), (0x2474a90, 0x2474bdd), (0x2474be0, 0x2474c50),
    (0x2474c50, 0x2474c9b), (0x2474cc0, 0x2474ce8), (0x2475030, 0x2475139), (0x24753f0, 0x24754f9),
    (0x24774c0, 0x2477a88), (0x2479f40, 0x247a5f1), (0x247ab10, 0x247ac17), (0x247ac20, 0x247ad08),
    (0x247fc40, 0x247fcf9), (0x247fd30, 0x248004b), (0x2480050, 0x24800f8), (0x2481aa0, 0x2481bfc),
    (0x2481c30, 0x2481c96), (0x2481ca0, 0x2481e73), (0x2481e90, 0x2482653), (0x24826a0, 0x2482778),
    (0x2482ae0, 0x2482bc0), (0x2484180, 0x2484321), (0x2484330, 0x248446a), (0x24845b0, 0x2484656),
    (0x2484aa0, 0x2484acd), (0x2484ad0, 0x2484b1b), (0x248c140, 0x248c1a3), (0x248c1b0, 0x248c228),
    (0x248c230, 0x248c296), (0x248c2a0, 0x248c6a3), (0x248c6b0, 0x248ca57), (0x248ca60, 0x248ca8d),
    (0x248ca90, 0x248cbd2), (0x248cbe0, 0x248cd20), (0x248cd20, 0x248ce00), (0x248ce00, 0x248cffd),
    (0x248d000, 0x248d1b0), (0x248d1b0, 0x248d34f), (0x248d350, 0x248d500), (0x248d500, 0x248d69f),
    (0x248d810, 0x248d97e), (0x248ff40, 0x248ff8b), (0x248ffd0, 0x2490040), (0x2490080, 0x24900fe),
    (0x2490110, 0x24908d9), (0x24908f0, 0x2490a0f), (0x2490a20, 0x2490cd1), (0x2678250, 0x26782a9),
    (0x28ef1d0, 0x28ef464), (0x28ef470, 0x28ef52c), (0x28ef560, 0x28ef678), (0x28ef700, 0x28f060a),
    (0x28f0610, 0x28f0668), (0x43ae950, 0x43ae9b7), (0x4d9dce0, 0x4d9deaf), (0x4d9f200, 0x4d9f3b2),
    (0x4d9f450, 0x4d9f4e3), (0x4d9f510, 0x4d9f62c), (0x4da61b0, 0x4da6202), (0x4da8e40, 0x4da8e64),
    (0x4da8e70, 0x4da8f68), (0x4e31bb0, 0x4e31d68), (0x4e32500, 0x4e326cd), (0x4e33e10, 0x4e34001),
    (0x4e4ca80, 0x4e4cafa), (0x4e6cdf0, 0x4e6ce14), (0x4e6d0a0, 0x4e6d198), (0x4e89d80, 0x4e89df6),
    (0x4e8aa10, 0x4e8abc1), (0x4e9b480, 0x4e9b515), (0x4ecc800, 0x4ecc830), (0x4ecc830, 0x4ecc886),
    (0x4ecc940, 0x4eccd52), (0x4ed4670, 0x4ed46c3), (0x4ee2a00, 0x4ee2b51), (0x4eecb40, 0x4eecca8),
    (0x4eeccb0, 0x4eecdb3), (0x4f55040, 0x4f550b5), (0x4fb0200, 0x4fb0323), (0x4fd2940, 0x4fd2975),
    (0x50a5eb0, 0x50a69a8), (0x50b8970, 0x50b8a02), (0x511f160, 0x511f2a8), (0x5121980, 0x5121d90),
    (0x517a290, 0x517a440), (0x524dab0, 0x524dbe5), (0x555e570, 0x555e5be), (0x555e640, 0x555e7f3),
    (0x555e800, 0x555e9db), (0x555eb70, 0x555ebfc), (0x55ac240, 0x55ac2a8), (0x55ac630, 0x55acc5e),
    (0x56ac100, 0x56ac1b7), (0x5b52510, 0x5b525a6), (0x5ba6c10, 0x5ba6c6f), (0x5cabb00, 0x5cabb49),
    (0x5eb1fa0, 0x5eb1fcf),
];

/// Publishes the sorted title RVAs of the registered baked SGA entries.
pub fn claim_baked_sga(rvas: [u32; crate::baked_sga::SLOT_COUNT]) -> Result<(), &'static str> {
    BAKED_SGA_RVAS.set(rvas).map_err(|_| "baked SGA ownership already registered")
}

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

/// Whether recomp owns the entry through a dynamic patch, host slot, or baked SGA import.
pub fn recomp_owns(rva: usize) -> bool {
    u32::try_from(rva).ok().zip(BAKED_SGA_RVAS.get())
        .is_some_and(|(rva, baked)| baked.binary_search(&rva).is_ok())
        || owned(rva).is_some_and(|o| o.yielded.load(Acquire) == 0)
        || published(rva).is_some()
}

/// Whether `rva` lies in a title body `[start, end)` that a baked SGA entry replaced and no title code runs.
/// The graphics-state flush body is excluded: its continuation stub re-enters it.
pub fn recomp_owns_body(rva: usize) -> bool {
    let Ok(rva) = u32::try_from(rva) else { return false };
    BAKED_SGA_BODIES.partition_point(|&(start, _)| start <= rva).checked_sub(1)
        .map(|index| BAKED_SGA_BODIES[index])
        .is_some_and(|(start, end)| rva < end && start != crate::baked_sga::FLUSH_RVA)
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
    fn sga_baked_ownership_has_no_yieldable_original() {
        let rvas = std::array::from_fn(|slot| 0x7e00_0000 + slot as u32 * 16);
        claim_baked_sga(rvas).unwrap();
        for rva in rvas {
            assert!(recomp_owns(rva as usize));
            assert!(yield_saved(rva as usize).is_none());
        }
        assert!(!recomp_owns(rvas[0] as usize + 1));
    }

    #[test]
    fn sga_baked_bodies_start_at_every_baked_entry_in_order() {
        let entries = crate::baked_sga::entries().unwrap();
        assert_eq!(BAKED_SGA_BODIES.map(|(start, _)| start), entries.map(|entry| entry.rva));
        assert!(BAKED_SGA_BODIES.iter().all(|&(start, end)| start < end));
        assert!(BAKED_SGA_BODIES.windows(2).all(|pair| pair[0].1 <= pair[1].0));
        assert_eq!(BAKED_SGA_BODIES.iter().map(|&(start, end)| end - start).sum::<u32>(), 73_273);
    }

    #[test]
    fn recomp_owns_body_covers_each_dead_baked_body_and_nothing_else() {
        let flush = crate::baked_sga::FLUSH_RVA;
        for (index, &(start, end)) in BAKED_SGA_BODIES.iter().enumerate() {
            let dead = start != flush;
            for rva in [start, start + 5, end - 1] {
                assert_eq!(recomp_owns_body(rva as usize), dead, "{rva:#x}");
            }
            let next = BAKED_SGA_BODIES.get(index + 1).map_or(u32::MAX, |&(start, _)| start);
            if end < next {
                assert!(!recomp_owns_body(end as usize), "{end:#x}");
            }
            let previous = index.checked_sub(1).map_or(0, |i| BAKED_SGA_BODIES[i].1);
            if previous < start {
                assert!(!recomp_owns_body(start as usize - 1), "{start:#x}");
            }
        }
        assert_eq!(BAKED_SGA_BODIES.iter().filter(|&&(start, _)| start == flush).count(), 1);
        assert!(!recomp_owns_body(0));
        assert!(!recomp_owns_body(0x4e8_abc1));
        assert!(recomp_owns_body(0x4e8_abc0));
        assert!(!recomp_owns_body(usize::MAX));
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
