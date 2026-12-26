//! Hooks in the title's own code, placed before it runs: the table for
//! the build is `larp_game::hooks`, the detours are the loader's, and
//! what a hook learns goes to the graphics side.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

pub(crate) static FENCE_WAIT_ORIG: AtomicUsize = AtomicUsize::new(0);
pub(crate) static DEFAULT_COMPARE: AtomicUsize = AtomicUsize::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FAST_HITS: AtomicU64 = AtomicU64::new(0);
static SPIN_HITS: AtomicU64 = AtomicU64::new(0);
static WAKE_HITS: AtomicU64 = AtomicU64::new(0);
static TIMEOUT_HITS: AtomicU64 = AtomicU64::new(0);
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
pub(crate) struct FenceDesc {
    context: usize,
    compare: usize,
}

/// Safety-net `WaitOnAddress` timeout in `fence_wait_detour`. `fence::set()`
/// wakes waiters immediately via `WakeByAddressAll`, so this ceiling only
/// bounds recovery from an unexpected missed wake; 25 ms avoids 1 ms OS timer
/// wakeups on every 16-35 ms GPU-bound frame.
const FENCE_WAIT_TIMEOUT_MS: u32 = 25;

fn fence_reached(observed: u64, expected: u64) -> bool {
    observed.wrapping_sub(expected) & 0x0080_0000_0000_0000 == 0
}

pub(crate) extern "system" fn fence_wait_detour(obj: *const c_void, expected: u64, desc: *const FenceDesc, mode: u8) {
    let fallback = || {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        type Original = extern "system" fn(*const c_void, u64, *const FenceDesc, u8);
        // SAFETY: the installed detour saved the original with this ABI.
        let original: Original = unsafe { std::mem::transmute(FENCE_WAIT_ORIG.load(Ordering::Acquire)) };
        original(obj, expected, desc, mode);
    };
    if obj.is_null() || desc.is_null() {
        return fallback();
    }
    // SAFETY: the title passes a live descriptor for this call.
    let desc = unsafe { &*desc };
    if desc.context != 0 || desc.compare != DEFAULT_COMPARE.load(Ordering::Relaxed) {
        return fallback();
    }
    type Address = extern "system" fn(*const c_void) -> u64;
    // SAFETY: the title's live fence object has an address method at slot 12.
    let get_address: Address = unsafe {
        let vtable = *obj.cast::<*const usize>();
        std::mem::transmute(*vtable.add(0x60 / size_of::<usize>()))
    };
    let addr = get_address(obj);
    if addr == 0 || addr & 7 != 0 {
        return fallback();
    }
    // SAFETY: the fence owns this aligned qword throughout the call.
    let value = unsafe { &*(addr as *const AtomicU64) };
    let mut observed = value.load(Ordering::Acquire);
    if observed == u64::MAX {
        return fallback();
    }
    if fence_reached(observed, expected) {
        FAST_HITS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    for _ in 0..64 {
        std::hint::spin_loop();
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    loop {
        // SAFETY: `addr` is an aligned live fence qword and `observed` is a local u64.
        let woken = unsafe {
            larp_hle::wait_on_address(addr as *const c_void, (&raw const observed).cast(), 8, FENCE_WAIT_TIMEOUT_MS)
        };
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            let hit = if woken { &WAKE_HITS } else { &TIMEOUT_HITS };
            let hits = hit.fetch_add(1, Ordering::Relaxed) + 1;
            if hits == 1 || (hits >= 64 && hits.is_power_of_two()) || hits.is_multiple_of(4096) {
                tracing::info!(
                    fast_hits = FAST_HITS.load(Ordering::Relaxed),
                    spin_hits = SPIN_HITS.load(Ordering::Relaxed),
                    wake_hits = WAKE_HITS.load(Ordering::Relaxed),
                    timeout_hits = TIMEOUT_HITS.load(Ordering::Relaxed),
                    timeouts = TIMEOUTS.load(Ordering::Relaxed),
                    fallbacks = FALLBACKS.load(Ordering::Relaxed),
                    "hook: title fence wait counters"
                );
            }
            return;
        }
        if !woken {
            TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        }
    }
}


/// Whether the title is in its mode without an audio output, as the last
/// [`audio_output_mode`] saw it.
static AUDIO_NO_OUTPUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Entered at `aud_engine_set_no_output_q(engine, on)`: says when the title
/// gives up on an audio output, and when it has one again after that.
pub(crate) unsafe extern "C" fn audio_output_mode(regs: *mut larp_loader::callhook::Regs) {
    // SAFETY: the thunk passes its saved registers.
    let on = unsafe { (*regs).rdx } & 0xFF != 0;
    let was = AUDIO_NO_OUTPUT.swap(on, Ordering::Relaxed);
    larp_hle::modules::audio::set_no_audio_output(on);
    if on && !was {
        tracing::warn!(
            "audio: the title found no audio output it could use and runs without sound (it may stay silent until the playback device changes or the game restarts)"
        );
    } else if !on && was {
        tracing::info!("audio: the title has an output again");
    }
}

/// Computes the 2 MiB-aligned UI memory pool size for two 3840x2160 legacy UI
/// surfaces plus two `w x h` RGBA8 64 KiB-tiled (`SW_64KB_D_X`, 128x128 px/tile)
/// UI targets. The title asserts at `+0x247AF2D` that at most `0x1FFFFF` bytes
/// remain unused in this pool (Issues #7 & #14).
pub fn ui_pool_bytes_for(w: u32, h: u32) -> u32 {
    ui_pool_bytes_for_layout((3840, 2160), (w, h))
}

pub(crate) fn ui_pool_bytes_for_layout(legacy: (u32, u32), output: (u32, u32)) -> u32 {
    let surface_64k = |(width, height): (u32, u32)| -> u64 {
        u64::from(width.div_ceil(128)) * u64::from(height.div_ceil(128)) * 65_536
    };
    let total = surface_64k(legacy) * 2 + surface_64k(output) * 2;
    total.next_multiple_of(2 << 20) as u32
}


#[cfg(test)]
mod ui_pool_tests {
    use super::{ui_pool_bytes_for, ui_pool_bytes_for_layout};

    #[test]
    fn ui_pool_matches_known_console_and_1440p_sizes() {
        assert_eq!(ui_pool_bytes_for(1920, 1080), 0x0520_0000); // 82 MiB (exact Series S stock)
        assert_eq!(ui_pool_bytes_for(2560, 1440), 0x05E0_0000); // 94 MiB (1440p)
        assert_eq!(ui_pool_bytes_for(3840, 2160), 0x0800_0000); // 128 MiB (4K S)
        assert_eq!(ui_pool_bytes_for(1664, 936), 0x04E0_0000); // 78 MiB
        assert_eq!(ui_pool_bytes_for(1280, 720), 0x0480_0000); // 72 MiB
        assert_eq!(ui_pool_bytes_for_layout((5160, 2160), (3440, 1440)), 128 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (3440, 1440)), 106 << 20);
        assert_eq!(ui_pool_bytes_for_layout((7680, 2160), (5120, 1440)), 188 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (5120, 1440)), 124 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (5120, 2160)), 150 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (3840, 1600)), 114 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2400), (2560, 1600)), 104 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (2560, 1600)), 98 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2400), (1920, 1200)), 90 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (1920, 1200)), 84 << 20);
    }
}

/// The write-combined heap's size given to the title in place of the
/// console's: the most its allocator's u32 offsets hold, on the heap's
/// 2 MiB pages.
pub(crate) const WC_HEAP: u64 = 0xF000_0000;
/// The alias pool's pages given to the title in place of the console's
/// (4 GiB minus 64 KiB, max that survives the title's 32-bit `shl ecx, 16`;
/// virtual reservation only — fixes Series X 4K Ultra `+0x2473E88`, #4585).
pub(crate) const ALIAS_PAGES: u32 = 0xFFFF;

/// `xmem_extheap_alloc_vfn` and `xmem_extheap_free_vfn` as they were.
pub(crate) static WC_HEAP_ALLOC: AtomicUsize = AtomicUsize::new(0);
pub(crate) static WC_HEAP_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_extheap_alloc_vfn(allocator, size, align)`: the
/// function as it was, then the pages of what it handed out are committed
/// if the allocator is the write-combined heap's (`larp_gpu::wcdemand`).
pub(crate) extern "system" fn wc_heap_alloc(allocator: u64, size: u64, align: u64) -> u64 {
    // SAFETY: the function as it was, with its arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_ALLOC.load(Ordering::Acquire)) };
    let at = original(allocator, size, align);
    if larp_hle::wcdemand::allocated(allocator as usize, at as usize, size as usize) {
        return at;
    }
    wc_heap_free(allocator, at);
    0
}

/// In place of `xmem_extheap_free_vfn(allocator, address)`: the pages only
/// this allocation holds are given back, then the function as it was.
pub(crate) extern "system" fn wc_heap_free(allocator: u64, at: u64) -> u64 {
    larp_hle::wcdemand::freeing(allocator as usize, at as usize);
    // SAFETY: the function as it was, with its arguments; its `rax` is passed back.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_FREE.load(Ordering::Acquire)) };
    original(allocator, at)
}

/// Gives the title's write-combined heap and its alias pool room past the
/// console's (`larp_game::hooks::Capacities`), in the image at `base`,
/// if it is a build we have them for. Both are sized for the console's
/// memory, by the model the title sees, and the title stops at a break
/// when its render targets do not fit: at the render sizes and quality
/// options this host is given they do not (the pool's placer wanted 811
/// and 1293 MiB of its 710; the heap had no range for a target of the
/// output's size). Here neither size is memory: the heap is a reservation
/// committed as the title allocates from it (`larp_gpu::wcdemand`), and
/// the pool's pages are a section never committed, its targets and buffers
/// on the card only (`larp_gpu::regions`).
///
/// The pool's page numbers lie in a table in the image with room for 1 GiB
/// of pages, so the table moves to memory of ours near the image and the
/// four instructions that address it are aimed there; without that the
/// pool keeps the console's size. Call before the title runs.
/// `slot_ensure` as it was, and the title's lock functions and the range
/// allocator's lock token, as addresses (`larp_game::hooks::RangeAllocator`).
pub(crate) static SLOT_ENSURE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static RANGE_LOCK: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// In place of `slot_ensure(owner, size, slot)`: the function, with the range
/// allocator's lock held from its unlocked size check to its last allocation, so
/// two workers cannot both allocate a slot's live node. The lock is the title's
/// own and recursive: the frees and allocations inside take it again as they did.
pub(crate) extern "system" fn slot_ensuring(owner: u64, size: u64, slot: u64) -> u64 {
    let [lock_fn, unlock_fn, lock] = [0, 1, 2].map(|i| RANGE_LOCK[i].load(Ordering::Acquire));
    // SAFETY: the title's function as it was and its lock functions, whose
    // addresses were stored before the detour was placed; the registers reach
    // the function as its caller set them.
    unsafe {
        let original: extern "system" fn(u64, u64, u64) -> u64 =
            std::mem::transmute(SLOT_ENSURE.load(Ordering::Acquire));
        let enter: extern "system" fn(usize) = std::mem::transmute(lock_fn);
        let leave: extern "system" fn(usize) = std::mem::transmute(unlock_fn);
        enter(lock);
        let result = original(owner, size, slot);
        leave(lock);
        result
    }
}


const FRAME_RING_MIN_PAGES: u32 = 32;
/// Hard upper bound proved by the packed 32-bit per-context transient quota word
/// (`0x49b0`, `0x31b90`, `0x4deb640`, `0x55cc030`, `0x57300`, `0x94460`, `0x2483f40`):
/// `quota` (bits 0..7), `used` (bits 8..15), and `borrowed` (bits 16..23) are
/// 8-bit unsigned fields. Keeping `page_count <= 255` guarantees
/// `page_count - 4 <= 251` across all rank budgets and global borrow reserve.
const FRAME_RING_MAX_PAGES: u32 = 255;
const FRAME_RING_FALLBACK_PAGES: u32 = 32;
const FRAME_RING_MIN_PAGE_KB: u32 = 64;
const FRAME_RING_MAX_PAGE_KB: u32 = 4096;
const FRAME_RING_FALLBACK_PAGE_BYTES: u32 = 256 * 1024;
/// Joint transient pool cap (`256 MiB`): strictly below `u32::MAX` for
/// `FUN_14247ac20`'s 32-bit `page_size * page_count`, keeps `FUN_141e86440`'s
/// stack physical-page array under 64 KiB, and preserves process commit headroom.
const FRAME_RING_MAX_POOL_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameRingConfig {
    pages: Option<u32>,
    page_bytes: Option<u32>,
    pages_clamped_from: Option<u32>,
    page_kb_adjusted_from: Option<u32>,
}

pub(crate) struct FrameRingAt {
    pub(crate) fr: larp_game::hooks::FrameRing,
    pub(crate) base: usize,
    pub(crate) cfg: FrameRingConfig,
}

pub(crate) static FRAME_RING_AT: std::sync::OnceLock<FrameRingAt> = std::sync::OnceLock::new();
pub(crate) static FRAME_RING_INIT_ORIG: AtomicUsize = AtomicUsize::new(0);
static FRAME_RING_APPLIED: AtomicBool = AtomicBool::new(false);
pub(crate) static VIEW_CENSUS_BASE: AtomicUsize = AtomicUsize::new(0);

fn publish_view_census() {
    let base = VIEW_CENSUS_BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    let read = |rva: usize| unsafe { ((base + rva) as *const u64).read_volatile() };
    larp_gpu::pc_bindless::publish_title_census(larp_gpu::pc_bindless::TitleViewCensus {
        heap_base: read(0x75df188),
        record_bytes: read(0x75df190),
        ring_bytes: read(0x75df168),
        index_base: read(0xa943aa8),
        null_constant: read(0x75e7598),
    });
    name_slots();
}

fn name_slots() {
    use larp_gpu::pc_bindless as pc;
    use larp_recomp::dynslots;
    larp_recomp::sga_step4b::on_ring_descriptor_retirement(larp_gpu::descriptor::retire_ring_descriptors);
    larp_gpu::descriptor::use_ring_descriptor_pages(larp_recomp::sga_step4b::with_ring_descriptor_chain);
    let Some((census, _)) = pc::title_census().filter(|_| pc::dynslots()) else { return };
    larp_gpu::heapfeed::on_fed(dynslots::fed_heap);
    pc::count_slot_writes(dynslots::writes);
    pc::count_tail_windows(dynslots::tail_windows);
    larp_recomp::frame_lists::on_card_tail(larp_gpu::heapfeed::clear_tail);
    pc::use_tail_validation(larp_recomp::sga_step4b::ring_tail_live);
    pc::use_tail_proof(larp_recomp::sga_step4b::ring_tail_proven);
    larp_gpu::descriptor::use_range_sources(|address, bytes| larp_recomp::sga_step4b::range_source(address, bytes) as usize);
    use larp_shader_abi::pc::{PcPipelineFamily, PcRawCheck, pc_exact_raw_dword_bounds, pc_raw_check};
    let policy = pc_raw_check();
    let checked = !pc_exact_raw_dword_bounds() || [PcPipelineFamily::Graphics, PcPipelineFamily::Compute]
        .into_iter().all(|family| policy.for_family(family) != PcRawCheck::Z1);
    dynslots::allow_checked_reads(checked);
    dynslots::turn_on(census.heap_base..census.heap_base + census.record_bytes);
    tracing::info!("pc binds: buffer slots name windows of the fed heap");
}

fn parse_frame_ring_pages(value: Option<&str>) -> Result<Option<(u32, Option<u32>)>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Ok(None),
        _ => match trimmed.parse::<u32>() {
            Ok(0) => Ok(None),
            Ok(n) => {
                let clamped = n.clamp(FRAME_RING_MIN_PAGES, FRAME_RING_MAX_PAGES);
                Ok(Some((clamped, (clamped != n).then_some(n))))
            }
            Err(_) => Err(format!("invalid LARP_FRAME_RING_PAGES={raw:?}")),
        },
    }
}

fn parse_frame_ring_page_kb(value: Option<&str>) -> Result<Option<(u32, Option<u32>)>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Ok(None),
        _ => match trimmed.parse::<u32>() {
            Ok(0) => Ok(None),
            Ok(kb) => {
                let clamped = kb.clamp(FRAME_RING_MIN_PAGE_KB, FRAME_RING_MAX_PAGE_KB);
                let aligned_kb = ((clamped + 63) & !63).min(FRAME_RING_MAX_PAGE_KB);
                Ok(Some((aligned_kb * 1024, (aligned_kb != kb).then_some(kb))))
            }
            Err(_) => Err(format!("invalid LARP_FRAME_RING_PAGE_KB={raw:?}")),
        },
    }
}

pub(crate) fn parse_frame_ring_config(
    pages_env: Option<&str>,
    page_kb_env: Option<&str>,
) -> (Option<FrameRingConfig>, Vec<String>) {
    let mut warnings = Vec::new();
    let (pages, pages_clamped_from) = match parse_frame_ring_pages(pages_env) {
        Ok(Some((p, from))) => (Some(p), from),
        Ok(None) => (None, None),
        Err(e) => {
            warnings.push(e);
            (None, None)
        }
    };
    let (page_bytes, page_kb_adjusted_from) = match parse_frame_ring_page_kb(page_kb_env) {
        Ok(Some((b, from))) => (Some(b), from),
        Ok(None) => (None, None),
        Err(e) => {
            warnings.push(e);
            (None, None)
        }
    };
    if pages.is_none() && page_bytes.is_none() {
        (None, warnings)
    } else {
        (
            Some(FrameRingConfig { pages, page_bytes, pages_clamped_from, page_kb_adjusted_from }),
            warnings,
        )
    }
}

/// Resolves the final `(page_count, page_size_bytes, budget_capped)` pair from
/// the title's boot values and user config, enforcing 8-bit `page_count <= 255`,
/// 64 KiB `page_size` alignment, and the `256 MiB` total transient pool budget.
fn resolve_frame_ring_values(stock_pages: u32, stock_page_bytes: u32, cfg: FrameRingConfig) -> (u32, u32, bool) {
    let eff_pages = if stock_pages == 0 { FRAME_RING_FALLBACK_PAGES } else { stock_pages };
    let eff_page_bytes = if stock_page_bytes == 0 {
        FRAME_RING_FALLBACK_PAGE_BYTES
    } else {
        (stock_page_bytes.saturating_add(0xFFFF) & !0xFFFF).max(FRAME_RING_MIN_PAGE_KB * 1024)
    };
    let pages = cfg.pages.unwrap_or(eff_pages).clamp(FRAME_RING_MIN_PAGES, FRAME_RING_MAX_PAGES);
    let mut page_bytes = cfg
        .page_bytes
        .unwrap_or(eff_page_bytes)
        .saturating_add(0xFFFF)
        & !0xFFFF;
    page_bytes = page_bytes.max(FRAME_RING_MIN_PAGE_KB * 1024);

    let mut budget_capped = false;
    if u64::from(pages) * u64::from(page_bytes) > FRAME_RING_MAX_POOL_BYTES {
        let max_per_page = (FRAME_RING_MAX_POOL_BYTES / u64::from(pages)) & !0xFFFF;
        page_bytes = (max_per_page as u32).max(FRAME_RING_MIN_PAGE_KB * 1024);
        budget_capped = true;
    }
    (pages, page_bytes, budget_capped)
}

pub(crate) extern "system" fn frame_ring_graphics_init() -> u64 {
    let orig: extern "system" fn() -> u64 =
        unsafe { std::mem::transmute(FRAME_RING_INIT_ORIG.load(Ordering::Acquire)) };
    if let Some(at) = FRAME_RING_AT.get()
        && !FRAME_RING_APPLIED.swap(true, Ordering::AcqRel)
    {
        let size_ptr = (at.base + at.fr.page_size) as *mut u32;
        let count_ptr = (at.base + at.fr.page_count) as *mut u32;
        // SAFETY: `page_size` and `page_count` are aligned title globals written
        // once before `FUN_142478440` and read inside it during single-threaded boot.
        let (old_page_bytes, old_pages) = unsafe { (size_ptr.read_unaligned(), count_ptr.read_unaligned()) };
        let (new_pages, new_page_bytes, budget_capped) =
            resolve_frame_ring_values(old_pages, old_page_bytes, at.cfg);
        unsafe {
            size_ptr.write_unaligned(new_page_bytes);
            count_ptr.write_unaligned(new_pages);
        }
        let old_mib = (u64::from(if old_pages == 0 { FRAME_RING_FALLBACK_PAGES } else { old_pages })
            * u64::from(if old_page_bytes == 0 { FRAME_RING_FALLBACK_PAGE_BYTES } else { old_page_bytes }))
            >> 20;
        let new_mib = (u64::from(new_pages) * u64::from(new_page_bytes)) >> 20;
        if budget_capped {
            tracing::warn!(
                "hook: frame_ring capped page_size to {} KiB so {} pages fit within {} MiB budget",
                new_page_bytes >> 10,
                new_pages,
                FRAME_RING_MAX_POOL_BYTES >> 20,
            );
        }
        tracing::info!(
            "hook: frame_ring transient pool {}x{} KiB ({old_mib} MiB) -> {}x{} KiB ({new_mib} MiB)",
            old_pages,
            old_page_bytes >> 10,
            new_pages,
            new_page_bytes >> 10,
        );
    }
    let made = orig();
    publish_view_census();
    made
}

/// The title's functions as they were, for the detours below, and where
/// its globals for the pager's windows are.
pub(crate) static RELEASE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
pub(crate) static VERTEX_FILLS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
pub(crate) static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// The pager's windows as the title's globals hold them now.
fn pager_windows() -> larp_hle::streamed::Windows {
    // SAFETY: the title's globals, eight bytes each, in its mapped image
    // (their addresses were stored before any detour could run).
    let read = |i: usize| unsafe { (WINDOW_GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile() };
    larp_hle::streamed::Windows { cpu: read(0), size: read(1), gpu: read(2) }
}

/// The physical chunks of a resource map as the title lays it out: counts
/// of virtual and physical chunks at +0 and +1, chunks of 24 bytes
/// `{source, destination, size}` from +16, the physical ones after the
/// virtual ones; (destination, size) of each.
///
/// # Safety
/// `map` is a resource map the title passed to one of its functions, alive
/// for the call.
unsafe fn physical_chunks(map: *const u8) -> Vec<(usize, usize)> {
    // SAFETY: by the contract, the header and the chunks it counts.
    unsafe {
        let (virtuals, physicals) = (usize::from(map.read()), usize::from(map.add(1).read()));
        (virtuals..virtuals + physicals)
            .map(|i| {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                (chunk.add(1).read_unaligned() as usize, chunk.add(2).read_unaligned() as usize)
            })
            .collect()
    }
}

/// In place of `xmem_pager_writeback_ranges_if_unaliased_q(map)`, with the
/// layer's allocator in the pager's place (`larp_gpu::pager`): the map's
/// physical chunks are final. The title's function does nothing else on a
/// console with a GPU, and with the pager's windows one it writes the
/// chunks' cache lines back, which is the console's concern and not the
/// host's. It has no result (what it leaves in the register is the window's
/// address or its loop's counter).
pub(crate) extern "system" fn chunks_placed(map: *const u8) {
    // SAFETY: the map the title passed, alive for this call.
    let chunks = unsafe { physical_chunks(map) };
    if larp_gpu::uma_harvest::on() {
        larp_gpu::uma_harvest::ranges_published(&chunks);
    }
    larp_hle::streamed::placed(pager_windows(), &chunks);
}

/// In place of `xmem_stream_free_single_chunk_q(address, size,
/// is_physical)`: a physical chunk stops being final, then the function
/// gives it back (from then on it can be handed out again).
pub(crate) extern "system" fn chunk_released(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: as above, three arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RELEASE.load(Ordering::Acquire)) };
    // A byte, in the low byte of its register.
    if is_physical & 0xff != 0 {
        larp_hle::streamed::released(
            pager_windows(),
            address as usize,
            size as usize,
            larp_hle::streamed::Release::Chunk,
        );
    }
    original(address, size, is_physical)
}

/// In place of `xmem_resource_map_release_q(manager, map)`: the map's
/// physical chunks that go back other than through
/// `xmem_stream_free_single_chunk_q` (under 0x801 bytes, to the tiny slab;
/// all of a map with a page count at +2) stop being final, then the
/// function releases the map.
pub(crate) extern "system" fn map_released(manager: usize, map: *const u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_MAP.load(Ordering::Acquire)) };
    // SAFETY: the map the title passed, alive for this call.
    let (whole, chunks) = unsafe { (map.add(2).cast::<u16>().read_unaligned() != 0, physical_chunks(map)) };
    let windows = pager_windows();
    for (address, size) in chunks {
        if address != 0 && (whole || size < 0x801) {
            larp_hle::streamed::released(windows, address, size, larp_hle::streamed::Release::InMap);
        }
    }
    original(manager, map)
}

/// In place of one of the three functions that write the vertices of a
/// vertex-buffer editor copy (`fn(owner, ...)`): the function itself, then
/// the bytes of the vertex buffer of the copy the owner now shows are final
/// (`larp_gpu::streamed::filled`). The buffer has no resource of the API
/// (bind 9: `gbuf_wants_d3d_resource` is false), so its range is read from
/// the title's buffer object.
fn vertex_copy_filled<const N: usize>(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; it takes at most four integer
    // arguments and its `rax` is passed back as it comes.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(VERTEX_FILLS[N].load(Ordering::Acquire)) };
    let result = original(owner, b, c, d);
    // SAFETY: the owner the title passed, alive for this call: its current
    // copy at +32 (null if none was made), the copy's vertex buffer object
    // at +32 (null if its creation failed), which the copy keeps alive.
    let (memory, len) = unsafe {
        let copy = (owner as *const u8).add(32).cast::<usize>().read_unaligned();
        let buffer = if copy == 0 { 0 } else { (copy as *const u8).add(32).cast::<usize>().read_unaligned() };
        if buffer == 0 {
            (0, 0)
        } else {
            let buffer = resource_at(buffer as *const u8);
            (buffer.memory, buffer.len)
        }
    };
    larp_hle::streamed::filled(pager_windows(), memory, len);
    result
}

pub(crate) extern "system" fn vertex_copy_filled_0(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<0>(owner, b, c, d)
}

pub(crate) extern "system" fn vertex_copy_filled_1(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<1>(owner, b, c, d)
}

pub(crate) extern "system" fn vertex_copy_filled_2(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<2>(owner, b, c, d)
}

/// Where the title keeps what the replacements of its pager read: the
/// windows' bases and size, the prereserved window and its size (offsets
/// resolved to addresses), and the functions the readback's destination
/// calls.
pub(crate) static PAGER_GLOBALS: std::sync::OnceLock<PagerGlobals> = std::sync::OnceLock::new();

pub(crate) static MIP_JOB_ALLOC_ORIG: AtomicUsize = AtomicUsize::new(0);

/// Detour around `0x20CF700(free_bytes)` when `LARP_STREAM_POOL_12G=1`: clamps
/// free bytes so `[job + 0x24]` never exceeds `0x7FFF` 64 KiB pages and
/// `0x43C513D` (`shl eax, 0x10; movsxd rcx, eax`) can never overflow `i32`.
pub(crate) extern "system" fn mip_job_alloc_clamped(free_bytes: u64, rdx: u64, r8: u64, r9: u64) -> usize {
    let arg0 = if larp_hle::pager::stream_pool_unlock_applied() {
        larp_hle::pager::clamp_mip_job_free_bytes(free_bytes as i64)
    } else {
        free_bytes
    };
    // SAFETY: trampoline installed by `larp_loader::detour` before the title runs; forwards rdx/r8/r9 intact.
    let orig: extern "system" fn(u64, u64, u64, u64) -> usize =
        unsafe { std::mem::transmute(MIP_JOB_ALLOC_ORIG.load(Ordering::Acquire)) };
    orig(arg0, rdx, r8, r9)
}

pub(crate) struct PagerGlobals {
    pub(crate) window_a: usize,
    pub(crate) window_size: usize,
    pub(crate) window_b: usize,
    pub(crate) prereserved: usize,
    pub(crate) prereserved_size: usize,
    pub(crate) readback: larp_game::hooks::ReadbackCalls,
    pub(crate) base: usize,
}

fn pager_globals() -> &'static PagerGlobals {
    PAGER_GLOBALS.get().expect("set before the replacements are placed")
}

/// In place of `xmem_pager_init(window_size, pool_size)`: the arena of the
/// layer's allocator, of the window's size (the prereserved window's, which
/// overrides the argument as in the title's code), in the title's window's
/// address range (XMem flags 0x21: from 4 GiB to 2^40), published as both
/// windows; no pool, no pool view, no queue. Beside it, by the same call,
/// the range of the pieces' addresses (`larp_gpu::pieces`), of the
/// same size: reserved, never backed. 0 if the windows are set already, or
/// the arena cannot be reserved (said).
pub(crate) extern "system" fn pager_init(window_size: u64, _pool_size: u64) -> u64 {
    let g = pager_globals();
    // SAFETY: the title's globals, eight bytes each, in its mapped image.
    let read = |at: usize| unsafe { (at as *const u64).read_volatile() };
    if read(g.window_a) != 0 {
        return 0;
    }
    let (pre, pre_size) = (read(g.prereserved), read(g.prereserved_size));
    let size = if pre != 0 && pre_size != 0 { pre_size } else { window_size } as usize;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 4;
    let arena =
        larp_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if arena.is_null() {
        larp_hle::pager::not_reserved(size);
        return 0;
    }
    larp_hle::pager::output_requested(larp_hle::settings::effective_resolution());
    larp_hle::pager::open(arena as usize, size);
    let pieces =
        larp_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if pieces.is_null() {
        larp_hle::pieces::not_reserved(size);
    } else {
        larp_hle::pieces::open(pieces as usize, size);
    }
    // SAFETY: the title's globals, as above; no title thread reads them
    // before the init returns.
    unsafe {
        (g.window_size as *mut u64).write_volatile(size as u64);
        (g.window_b as *mut u64).write_volatile(arena as u64);
        (g.window_a as *mut u64).write_volatile(arena as u64);
    }
    1
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`.
pub(crate) extern "system" fn pager_alloc_map(_cmds: usize, map: *mut u8) -> u64 {
    // SAFETY: the title's resource map, alive for the call.
    u64::from(unsafe { larp_hle::pager::alloc_map(map) })
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`.
pub(crate) extern "system" fn pager_free_map(_cmds: usize, map: *mut u8) {
    // SAFETY: as above.
    unsafe { larp_hle::pager::free_map(map) }
}

/// In place of `xmem_pager_span_encode(address, size)`: no span of pool
/// pages, so every read names its destination by address.
pub(crate) extern "system" fn pager_span_encode(_address: u64, _size: u64) -> u64 {
    0
}

/// In place of `xmem_readback_item_alloc_dest_q(item)` (0x1409799E0, read
/// in its disassembly): it sizes the item and says where the CPU reads the
/// texture, as the title's does with three differences. The copy into a
/// block of the general heap is made whenever `tex_readback_copy_wanted_q`
/// says so (the title's test that window A is not window B is gone: the
/// card's memory is apart from the processor's here, always); the
/// texture's address is taken as it is (the title moves one in window B
/// into window A; the allocator's arena is both windows); and an item over
/// a texture the card writes reads a block of the layer's (below).
///
/// The item (`title_tex_readback_item`): +8 its descriptor (width +8, height
/// +0xA, depth +0xC, dimension +0xE, format +0xF), +0x18 the CPU's source,
/// +0x24 the size, +0x30 the texture, +0x38 the getter, +0x40 the mip
/// (eight bytes copied), +0x48 the kind, +0x50 the copy's destination,
/// +0x58 the row pitch. The texture (`title_gpu_resource`): +8 the count,
/// +0xC the stride (low 12 bits), +0xE the bind flags, +0x10 the memory
/// flags, +0x18 the memory, +0x20 the resource, +0x30 the attribute list,
/// +0x38 its descriptor, whose byte +0xC (+0x44) holds the flags.
pub(crate) extern "system" fn readback_dest(item: *mut u8) -> u64 {
    let g = pager_globals();
    let calls = &g.readback;
    let at = |rva: usize| g.base + rva;
    // SAFETY: the title's functions at their offsets in this build, with
    // the signatures read in their disassembly.
    let (substitute, blocks, bits, getter, set_getter, copy_wanted, new16, plain_size) = unsafe {
        (
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(calls.substitute)),
            std::mem::transmute::<usize, extern "system" fn(u32, u32, u32) -> u32>(at(calls.blocks)),
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(calls.bits)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> usize>(at(calls.getter)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8, usize)>(at(calls.set_getter)),
            std::mem::transmute::<usize, extern "system" fn(usize, u8) -> u64>(at(calls.copy_wanted)),
            std::mem::transmute::<usize, extern "system" fn(u64) -> u64>(at(calls.new16)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> u32>(at(calls.plain_size)),
        )
    };
    // SAFETY: the item the title passed and its texture, alive for the call,
    // at the offsets above.
    unsafe {
        let mut format = u32::from(item.add(0xF).read());
        if (format <= 0x37 && (0x0080_0100_0010_0000u64 >> format) & 1 != 0) || format == 0x76 {
            format = substitute(format);
            item.add(0xF).write(format as u8);
        }
        let texture = item.add(0x30).cast::<*mut u8>().read_unaligned();
        // Block-compressed formats (BC1 to BC5, BC6H and BC7, and 121 to 124):
        // a row of blocks is four rows of pixels.
        let bc = (format.wrapping_sub(0x46) as u8) < 0xF
            || (format.wrapping_sub(0x5E) as u8) < 6
            || (format.wrapping_sub(0x79) as u8) < 4;
        let shift = u32::from(bc) * 2;
        let width = blocks(u32::from(item.add(8).cast::<u16>().read_unaligned()), format, 0);
        let height = blocks(u32::from(item.add(0xA).cast::<u16>().read_unaligned()), format, 0);
        // Bits times width, in bytes (per row of blocks for a compressed
        // format), on 256 bytes, at least 256.
        let row = (bits(format).wrapping_mul(width) >> ((shift ^ 3) & 31)).wrapping_add(0xFF) & 0xFFFF_FF00;
        let pitch = if row >= 0x101 { row } else { 0x100 };
        item.add(0x58).cast::<u32>().write_unaligned(pitch);
        let depth =
            if item.add(0xE).read() == 3 { u32::from(item.add(0xC).cast::<u16>().read_unaligned()) } else { 1 };
        item.add(0x24).cast::<u32>().write_unaligned(depth.wrapping_mul(height).wrapping_mul(pitch >> shift));
        item.add(0x50).cast::<u64>().write_unaligned(0);
        // A texture the card writes: the console's reader read its memory
        // in place, through a layout of the texture's. Here the item reads
        // a block of the layer's holding the item's level, rows in order at
        // the item's pitch (`crate::copyback::item_block`), through the
        // layout of the item's description (its level the first) in the
        // plain layout: swizzle mode (byte 8) 0 and flags byte 0xC without
        // 0x10, which would force a tiled mode (`tex_desc_to_d3d_desc`).
        let resource = texture.add(0x20).cast::<usize>().read_unaligned();
        if crate::copyback::card_written(resource) {
            let mut block = [0u64; 4];
            let b = block.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(item.add(8).cast_const(), b, 14);
            b.add(8).write(0);
            b.add(0xC).write(b.add(0xC).read() & !0x10);
            b.add(0xE).write(texture.add(0x10).read() & 3);
            b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
            b.add(0x1C).write(item.add(0x48).read());
            let layout = getter(b);
            set_getter(item, layout);
            return crate::copyback::item_block(item as usize, resource, layout);
        }
        // The getter's block: the texture's descriptor (its first 14
        // bytes), the memory flags' low two bits, the item's mip (eight
        // bytes), the bind flags, the kind. The title leaves byte 15 and
        // the last three as its stack held them; here they are 0.
        let mut block = [0u64; 4];
        let b = block.as_mut_ptr().cast::<u8>();
        b.cast::<u64>().write_unaligned(texture.add(0x38).cast::<u64>().read_unaligned());
        b.add(6).cast::<u64>().write_unaligned(texture.add(0x3E).cast::<u64>().read_unaligned());
        b.add(0xE).write(texture.add(0x10).read() & 3);
        b.add(0x10).cast::<u64>().write_unaligned(item.add(0x40).cast::<u64>().read_unaligned());
        b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
        b.add(0x1C).write(item.add(0x48).read());
        set_getter(item, getter(b));
        let mut memory = texture.add(0x18).cast::<u64>().read_unaligned();
        if memory == 0 {
            // The resource's GPU address (its vtable's +88).
            let resource = texture.add(0x20).cast::<*mut usize>().read_unaligned();
            let vtable = resource.read() as *const usize;
            let gpu_address: extern "system" fn(*mut usize) -> u64 = std::mem::transmute(vtable.add(11).read());
            memory = gpu_address(resource);
        }
        let bytes = u32::from(texture.add(0xC).cast::<u16>().read_unaligned() & 0xFFF)
            .wrapping_mul(texture.add(8).cast::<u32>().read_unaligned());
        if copy_wanted(texture.add(0x30).cast::<usize>().read_unaligned(), texture.add(0x44).read()) != 0 {
            memory = new16(u64::from(bytes));
            item.add(0x50).cast::<u64>().write_unaligned(memory);
        }
        item.add(0x18).cast::<u64>().write_unaligned(memory);
        let size = if bytes != 0 { bytes } else { plain_size(item.add(8)) };
        item.add(0x24).cast::<u32>().write_unaligned(size);
        u64::from(size)
    }
}

/// The title's function that calls a render phase, as it was; the offset
/// of the phase's number in its record; and for each number the names of
/// its zone on the card's rows and of its zone on the recording thread.
pub(crate) static PHASE_INVOKE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static PHASE_ID: AtomicUsize = AtomicUsize::new(0);
static PHASE_NAMES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();

/// In place of the title's call of a render phase: the same call, with the
/// phase named to the layer for as long as it records
/// (`larp_hle::cardzones::title_records`), and a zone on this thread.
pub(crate) extern "system" fn phase_invoke(phase: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(PHASE_INVOKE.load(Ordering::Acquire)) };
    // SAFETY: the title's record of the phase, which it is about to read.
    let id = unsafe { ((phase + PHASE_ID.load(Ordering::Relaxed)) as *const u32).read_unaligned() };
    let names = PHASE_NAMES.get().and_then(|names| names.get(id as usize)).copied();
    let _zone = larp_tracy::Zone::named(names.map_or("title records a phase", |n| n.1));
    let before = larp_hle::cardzones::title_records(names.map(|n| n.0));
    let result = original(phase);
    larp_hle::cardzones::title_records(before);
    result
}

pub(crate) fn prepare_phase_names(phases: larp_game::hooks::RenderPhases) {
    PHASE_ID.store(phases.id, Ordering::Relaxed);
    let _ = PHASE_NAMES.set(
        (0..256u32)
            .map(|id| -> (&'static str, &'static str) {
                let text = match phases.names.iter().find(|(n, _)| *n == id) {
                    Some((_, name)) => format!("phase {id}: {name}"),
                    None => format!("phase {id}"),
                };
                let recorded = format!("title records {text}");
                (Box::leak(text.into_boxed_str()), Box::leak(recorded.into_boxed_str()))
            })
            .collect(),
    );
}

/// `frame_render_phases_create` as it was.
pub(crate) static PHASES_CREATE: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_render_phases_create()`: the function, which ends
/// with the title's own wait for all its pipeline jobs, then the layer's
/// wait for the host pipelines of what it created
/// (`larp_gpu::pipeline`, `make::wait_until_all_made`).
pub(crate) extern "system" fn phases_created() -> u64 {
    // SAFETY: the function as it was; it takes no argument.
    let original: extern "system" fn() -> u64 = unsafe { std::mem::transmute(PHASES_CREATE.load(Ordering::Acquire)) };
    let result = original();
    larp_hle::modules::d3d12x::wait_until_all_made();
    result
}

pub(crate) static PHASE_BASE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static ORIG_SUBRENDER_TASK: AtomicUsize = AtomicUsize::new(0);

pub(crate) extern "system" fn phase_subrender_task<const TIMED: bool>(task: usize, gctx: usize, async_ctx: usize) -> u64 {
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(ORIG_SUBRENDER_TASK.load(Ordering::Acquire)) };
    larp_core::flight::note_subrender_task();
    let run = || crate::subrender::phase_timing::record_task::<TIMED>(task, || {
        crate::char_graph::claim(task);
        orig(task, gctx, async_ctx)
    });
    if !larp_core::phase::enabled() {
        return run();
    }
    let t0 = larp_core::phase::now_us();
    let tag = if task != 0 {
        let base = PHASE_BASE.load(Ordering::Relaxed);
        let phase_obj = unsafe { *(task as *const usize) };
        if phase_obj != 0 {
            let phase_id = unsafe { *((phase_obj + 0x1c) as *const u32) } as usize;
            let fn_rva = unsafe { *((phase_obj + 0x08) as *const usize) }.wrapping_sub(base);
            ((phase_id & 0xFFFF) << 40) | (fn_rva & 0xFF_FFFF_FFFF)
        } else {
            0
        }
    } else {
        0
    };
    let r = run();
    let t1 = larp_core::phase::now_us();
    static NEXT_W: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    thread_local! {
        static MY_W: u64 = NEXT_W.fetch_add(1, Ordering::Relaxed);
    }
    let tid = MY_W.with(|&id| id);
    larp_core::phase::subrender_task(tid, t0, t1, tag);
    r
}

pub(crate) static SYSDEP_BASE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static ORIG_SYSDEP_WAKE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static SYSDEP_FUTEX_READY: AtomicBool = AtomicBool::new(false);
const SYSDEP_WAIT_TIMEOUT_MS: u32 = 50;

#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const std::ffi::c_void,
        compare_address: *const std::ffi::c_void,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32;
    fn WakeByAddressSingle(address: *const std::ffi::c_void);
}

fn job_futex_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_JOB_FUTEX").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

#[path = "event_ticket.rs"]
mod event_ticket;

pub(crate) mod worker_events {
    use super::event_ticket;
    use super::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering, SYSDEP_WAIT_TIMEOUT_MS};
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    use std::time::{Duration, Instant};
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};

    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static V2: AtomicBool = AtomicBool::new(false);
    static RECORDS: [Record; 256] = [const { Record::new() }; 256];
    static WAIT_ERRORS: AtomicU64 = AtomicU64::new(0);
    static SIGNAL_ERRORS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static TSC_PER_US: AtomicU64 = AtomicU64::new(0);
    static POOL_RECORDS: [[AtomicUsize; FAST_SLOTS]; FAST_POOLS] =
        [const { [const { AtomicUsize::new(0) }; FAST_SLOTS] }; FAST_POOLS];
    static POOL_SPINNERS: [AtomicU32; FAST_POOLS] = [const { AtomicU32::new(0) }; FAST_POOLS];
    static POOL_CURSORS: [AtomicU32; FAST_POOLS + 1] = [const { AtomicU32::new(0) }; FAST_POOLS + 1];
    static COUNTERS: V2Counters = V2Counters::new();

    const FAST_POOLS: usize = 4;
    const FAST_SLOTS: usize = 16;
    const SLOT_POOL: usize = 0x08;
    const SLOT_STRIDE: usize = 0x40;
    const POOL_ID: usize = 0x10;
    const POOL_COUNT: usize = 0x14;
    const POOL_LINKED: usize = 0x30;
    const STATE_MASK: u64 = 0b11;
    const GEN_STEP: u64 = 1 << 2;
    const RUNNING: u64 = 0;
    const SPINNING: u64 = 1;
    const WOKEN: u64 = 2;
    const SLEEPING: u64 = 3;
    const SPIN_UNSET: u32 = u32::MAX;
    const SPIN_PAUSES: u32 = 16;
    const LOG_EVERY_WAKES: u64 = 1 << 16;
    const TIMEOUT_CLAIM_LOG_LIMIT: u64 = 8;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum WaitMode {
        Address,
        Event,
        FutexV2,
    }

    #[repr(align(64))]
    struct Record {
        key: AtomicUsize,
        handle: AtomicUsize,
        ticket: AtomicU64,
        generation: AtomicU64,
        state_gen: AtomicU64,
        spin_budget_us: AtomicU32,
    }

    const _: () = assert!(std::mem::size_of::<Record>() == 64);

    impl Record {
        const fn new() -> Self {
            Self {
                key: AtomicUsize::new(0),
                handle: AtomicUsize::new(0),
                ticket: AtomicU64::new(0),
                generation: AtomicU64::new(0),
                state_gen: AtomicU64::new(RUNNING),
                spin_budget_us: AtomicU32::new(SPIN_UNSET),
            }
        }

        fn handle(&self) -> HANDLE {
            self.handle.load(Relaxed) as HANDLE
        }

        // Only the worker owning this slot advances its generation.
        fn next_nonzero(&self) -> u64 {
            let next = self.generation.load(Relaxed).wrapping_add(1);
            let t = if next == u64::MAX { 1 } else { next.max(1) };
            self.generation.store(t, Relaxed);
            t
        }
    }

    fn requested(raw: Option<&str>, known: bool, futex: bool, linked: bool) -> WaitMode {
        let value = raw.unwrap_or_default().trim();
        let is = |names: &[&str]| names.iter().any(|name| value.eq_ignore_ascii_case(name));
        if is(&["0", "off", "false", "no", "address", "futex", "default"]) {
            return WaitMode::Address;
        }
        let wanted = if value.is_empty() || is(&["event", "1", "on", "true", "yes"]) {
            Some(WaitMode::Event)
        } else if is(&["futex_v2"]) {
            Some(WaitMode::FutexV2)
        } else {
            None
        };
        let reason = match wanted {
            None => "unknown mode",
            Some(_) if !known => "unverified image",
            Some(_) if !futex => "job futex disabled",
            Some(_) if !linked => "linked recheck disabled",
            Some(mode) => return mode,
        };
        tracing::warn!(
            value = if value.is_empty() { "event (default)" } else { value },
            reason,
            "LARP_SYSDEP_WAIT_MODE: falling back to address waits"
        );
        WaitMode::Address
    }

    fn prepare(
        records: &[Record],
        mut create: impl FnMut() -> HANDLE,
        close: impl Fn(HANDLE),
    ) -> bool {
        for (i, record) in records.iter().enumerate() {
            let handle = create();
            if handle.is_null() {
                let error = std::io::Error::last_os_error();
                for prior in &records[..i] {
                    close(prior.handle.swap(0, Relaxed) as HANDLE);
                }
                tracing::warn!(%error, "CreateEventW failed, using address waits");
                return false;
            }
            record.handle.store(handle as usize, Relaxed);
        }
        true
    }

    fn create_event() -> HANDLE {
        unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) }
    }

    pub(crate) fn init(known: bool) {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            let mode = requested(
                std::env::var("LARP_SYSDEP_WAIT_MODE").ok().as_deref(),
                known,
                super::job_futex_enabled(),
                crate::thread_policy::linked_recheck_enabled(),
            );
            if mode != WaitMode::Address
                && prepare(&RECORDS, create_event, |handle| unsafe {
                    CloseHandle(handle);
                })
            {
                if mode == WaitMode::FutexV2 {
                    larp_core::phase::enable_run_phases_tracking();
                    V2.store(true, Ordering::Release);
                    tracing::info!(config = ?config(), "SysDependency futex_v2 user-space wakes enabled");
                }
                // Published handles and keys stay valid even for a delayed sender.
                ACTIVE.store(true, Ordering::Release);
                tracing::info!(?mode, "SysDependency event waits enabled");
            }
        });
    }

    pub(super) fn active() -> bool {
        ACTIVE.load(Ordering::Acquire)
    }

    pub(super) fn futex_v2() -> bool {
        V2.load(Ordering::Acquire)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct SpinPolicy {
        cap: u32,
        max_us: u32,
    }

    impl SpinPolicy {
        const OFF: Self = Self { cap: 0, max_us: 0 };

        fn initial(self) -> u32 {
            if self.max_us == 0 { 0 } else { (self.max_us / 2).max(1) }
        }

        fn boost(self) -> u32 {
            if self.max_us == 0 { 0 } else { (self.max_us / 3).max(1) }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct SpinConfig {
        render: SpinPolicy,
        update: SpinPolicy,
        linked: SpinPolicy,
        queue_cap: bool,
    }

    fn parse_config(get: impl Fn(&str) -> Option<String>) -> SpinConfig {
        let num = |name: &str, default: u32, max: u32| {
            get(name).and_then(|v| v.trim().parse::<u32>().ok()).map_or(default, |v| v.min(max))
        };
        let off = get("LARP_SYSDEP_QUEUE_CAP")
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        SpinConfig {
            render: SpinPolicy {
                cap: num("LARP_SYSDEP_SPIN_CAP_RENDER", 2, FAST_SLOTS as u32),
                max_us: num("LARP_SYSDEP_SPIN_US_RENDER", 16, 500),
            },
            update: SpinPolicy {
                cap: num("LARP_SYSDEP_SPIN_CAP_UPDATE", 2, FAST_SLOTS as u32),
                max_us: num("LARP_SYSDEP_SPIN_US_UPDATE", 20, 500),
            },
            linked: SpinPolicy {
                cap: num("LARP_SYSDEP_SPIN_CAP_LINKED", 1, FAST_SLOTS as u32),
                max_us: num("LARP_SYSDEP_SPIN_US_LINKED", 6, 500),
            },
            queue_cap: !off,
        }
    }

    fn config() -> &'static SpinConfig {
        static CONFIG: std::sync::OnceLock<SpinConfig> = std::sync::OnceLock::new();
        CONFIG.get_or_init(|| parse_config(|name| std::env::var(name).ok()))
    }

    fn spin_policy(pool_id: u32, linked: bool, in_run_phases: bool, config: &SpinConfig) -> SpinPolicy {
        match (pool_id, linked, in_run_phases) {
            (0, _, true) => config.render,
            (0, _, false) => config.update,
            (1, true, _) => config.linked,
            _ => SpinPolicy::OFF,
        }
    }

    const KERNEL_WAKE_FLOOR_US: u64 = 30;
    const RECOVERY_SLEEP_FLOOR_US: u32 = 60;

    fn catchable_sleep(exit: Exit, spun: Option<bool>, slept: u64, budget: u32, policy: SpinPolicy, per_us: u64) -> bool {
        if exit != Exit::Woken || per_us == 0 || policy.max_us == 0 {
            return false;
        }
        match spun {
            // The measured wait includes the kernel wakeup latency as well as time waiting for work.
            Some(false) => {
                budget < policy.max_us
                    && slept < (KERNEL_WAKE_FLOOR_US + u64::from(policy.max_us - budget)).saturating_mul(per_us)
            },
            // While idle (`spun == None`), include kernel `WaitForSingleObject` wakeup floor so workers
            // recover back to `initial()` once bursts resume, while staying at 0 across idle sleeps.
            None => slept < u64::from((policy.max_us * 4).max(RECOVERY_SLEEP_FLOOR_US)) * per_us,
            Some(true) => false,
        }
    }

    fn adapt(stored: u32, budget: u32, policy: SpinPolicy, spun: Option<bool>, catchable: bool) -> u32 {
        if policy.max_us == 0 {
            return stored;
        }
        let next = match (spun, catchable) {
            (Some(true), _) | (Some(false), true) => budget.saturating_add(policy.boost()),
            (Some(false), false) => if budget >= 4 { budget / 2 } else { 0 },
            (None, true) => budget.max(policy.initial()),
            (None, false) => return stored,
        };
        next.min(policy.max_us)
    }

    struct Spinner<'a>(&'a AtomicU32);

    impl<'a> Spinner<'a> {
        fn try_new(count: &'a AtomicU32, cap: u32) -> Option<Self> {
            count
                .fetch_update(Ordering::AcqRel, Relaxed, |n| (n < cap).then_some(n + 1))
                .ok()
                .map(|_| Self(count))
        }
    }

    impl Drop for Spinner<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }

    struct V2Counters {
        wakes: AtomicU64,
        user_wakes: AtomicU64,
        kernel_wakes: AtomicU64,
        queue_capped: AtomicU64,
        spin_hits: AtomicU64,
        spin_misses: AtomicU64,
        failed_cas: AtomicU64,
        timeout_claims: AtomicU64,
        benign_timeout_races: AtomicU64,
    }

    impl V2Counters {
        const fn new() -> Self {
            Self {
                wakes: AtomicU64::new(0),
                user_wakes: AtomicU64::new(0),
                kernel_wakes: AtomicU64::new(0),
                queue_capped: AtomicU64::new(0),
                spin_hits: AtomicU64::new(0),
                spin_misses: AtomicU64::new(0),
                failed_cas: AtomicU64::new(0),
                timeout_claims: AtomicU64::new(0),
                benign_timeout_races: AtomicU64::new(0),
            }
        }

        fn note_wake(&self, kernel: bool) {
            if kernel { &self.kernel_wakes } else { &self.user_wakes }.fetch_add(1, Relaxed);
            if (self.wakes.fetch_add(1, Relaxed) + 1).is_multiple_of(LOG_EVERY_WAKES)
                && crate::tupdate_trace::active()
            {
                tracing::info!(
                    user_wakes = self.user_wakes.load(Relaxed),
                    kernel_wakes = self.kernel_wakes.load(Relaxed),
                    queue_capped = self.queue_capped.load(Relaxed),
                    spin_hits = self.spin_hits.load(Relaxed),
                    spin_misses = self.spin_misses.load(Relaxed),
                    failed_cas = self.failed_cas.load(Relaxed),
                    timeout_claims = self.timeout_claims.load(Relaxed),
                    benign_timeout_races = self.benign_timeout_races.load(Relaxed),
                    "SysDependency futex_v2 wakes"
                );
            }
        }
    }

    pub(super) unsafe fn wake_pool_v2<'a>(
        pool: usize,
        n: usize,
        count: i32,
        slot: impl Fn(usize) -> usize,
        word: impl Fn(usize) -> &'a AtomicU32,
    ) -> Option<crate::thread_policy::WakeV2> {
        let id = unsafe { ((pool + POOL_ID) as *const u32).read_unaligned() };
        let traced = id == 0 && crate::tupdate_trace::active();
        let out = crate::thread_policy::wake_exact_v2(
            n,
            count,
            &POOL_CURSORS[(id as usize).min(FAST_POOLS)],
            &word,
            |i| peer_state(id, i, slot(i)),
            |i| notify_peer(id, i, slot(i), word(i)),
            |need| unsafe { crate::thread_policy::pool_queue_view(pool, need, config().queue_cap, traced) },
        )?;
        if out.capped {
            COUNTERS.queue_capped.fetch_add(1, Relaxed);
        }
        if out.stats.failed != 0 {
            COUNTERS.failed_cas.fetch_add(out.stats.failed.into(), Relaxed);
        }
        if traced && out.stats.sleepers > 0 {
            super::note_wake_counts(out.stats, u64::from(out.kernel));
            let weight = unsafe { (&*((pool + 0x1c) as *const AtomicU32)).load(Relaxed) };
            crate::tupdate_trace::note_wake(
                id,
                count,
                out.stats.awake,
                out.stats.sleepers,
                weight,
                out.stats.published != 0,
                out.stats.woken,
            );
        }
        Some(out)
    }

    thread_local! {
        static MINE: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }

    unsafe fn fast_index(slot: usize) -> Option<(usize, usize)> {
        let pool = unsafe { ((slot + SLOT_POOL) as *const usize).read_volatile() };
        if pool == 0 {
            return None;
        }
        let id = unsafe { ((pool + POOL_ID) as *const u32).read_volatile() } as usize;
        let n = unsafe { ((pool + POOL_COUNT) as *const u32).read_volatile() } as usize;
        let offset = slot.checked_sub(unsafe { (pool as *const usize).read_volatile() })?;
        let index = offset / SLOT_STRIDE;
        (offset % SLOT_STRIDE == 0 && index < n && id < FAST_POOLS && index < FAST_SLOTS).then_some((id, index))
    }

    fn own_record(slot: usize) -> Option<&'static Record> {
        if let Ok((cached, at)) = MINE.try_with(std::cell::Cell::get)
            && cached == slot
            && at != 0
        {
            return Some(unsafe { &*(at as *const Record) });
        }
        let r = lookup(&RECORDS, slot, true)?;
        let at = r as *const Record as usize;
        if let Some((id, index)) = unsafe { fast_index(slot) } {
            POOL_RECORDS[id][index].store(at, Ordering::Release);
        }
        let _ = MINE.try_with(|mine| mine.set((slot, at)));
        Some(r)
    }

    fn peer_record(pool_id: u32, index: usize, slot: usize) -> Option<&'static Record> {
        if let Some(cell) = POOL_RECORDS.get(pool_id as usize).and_then(|row| row.get(index)) {
            let at = cell.load(Ordering::Acquire);
            if at != 0 {
                let r = unsafe { &*(at as *const Record) };
                if r.key.load(Ordering::Acquire) == slot {
                    return Some(r);
                }
            }
        }
        lookup(&RECORDS, slot, false)
    }

    fn peer_state(pool_id: u32, index: usize, slot: usize) -> crate::thread_policy::Peer {
        use crate::thread_policy::Peer;
        match peer_record(pool_id, index, slot).map(|r| r.state_gen.load(Relaxed) & STATE_MASK) {
            Some(SPINNING) => Peer::Spinning,
            Some(WOKEN) => Peer::Woken,
            _ => Peer::Cold,
        }
    }

    fn notify_peer(pool_id: u32, index: usize, slot: usize, a: &AtomicU32) -> bool {
        notify_v2(peer_record(pool_id, index, slot), a)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Wake {
        None,
        User,
        Kernel,
    }

    fn signal_v2(r: &Record, a: &AtomicU32, set: impl FnOnce(HANDLE) -> i32) -> Wake {
        loop {
            let s = r.state_gen.load(SeqCst);
            if a.load(SeqCst) != 1 {
                return Wake::None;
            }
            let g = s & !STATE_MASK;
            match s & STATE_MASK {
                SPINNING => {
                    if r.state_gen.compare_exchange(s, g | WOKEN, SeqCst, SeqCst).is_ok() {
                        return Wake::User;
                    }
                }
                SLEEPING => {
                    if r.state_gen.compare_exchange(s, g | WOKEN, SeqCst, SeqCst).is_ok() {
                        if set(r.handle()) == 0 {
                            let errors = SIGNAL_ERRORS.fetch_add(1, Relaxed) + 1;
                            tracing::error!(errors, "SysDependency futex_v2 SetEvent failed");
                        }
                        return Wake::Kernel;
                    }
                }
                _ => return Wake::User,
            }
        }
    }

    fn notify_v2(r: Option<&Record>, a: &AtomicU32) -> bool {
        let wake = match r {
            Some(r) => signal_v2(r, a, |handle| unsafe { SetEvent(handle) }),
            None => {
                unsafe { super::WakeByAddressSingle(a.as_ptr().cast()) };
                Wake::Kernel
            }
        };
        if wake != Wake::None {
            COUNTERS.note_wake(wake == Wake::Kernel);
        }
        wake == Wake::Kernel
    }

    pub(super) trait Park {
        fn wait(&mut self, handle: HANDLE, ms: u32) -> u32;

        fn try_consume_event(&mut self, handle: HANDLE) -> bool {
            self.wait(handle, 0) == WAIT_OBJECT_0
        }

        fn sweep(&mut self);

        fn now(&mut self) -> Instant {
            Instant::now()
        }

        fn ticks(&mut self) -> u64 {
            unsafe { core::arch::x86_64::_rdtsc() }
        }

        fn poll(&mut self, pool: usize) -> bool {
            unsafe { crate::thread_policy::own_or_linked_job_waiting(pool) }
        }

        fn poll_linked(&mut self, pool: usize) -> bool {
            pool != 0
                && unsafe {
                    crate::thread_policy::pool_has_published_job(
                        (&*((pool + POOL_LINKED) as *const AtomicUsize)).load(Ordering::Acquire),
                    )
                }
        }
    }

    struct Os;

    impl Park for Os {
        fn wait(&mut self, handle: HANDLE, ms: u32) -> u32 {
            unsafe { WaitForSingleObject(handle, ms) }
        }

        fn try_consume_event(&mut self, handle: HANDLE) -> bool {
            unsafe { WaitForSingleObject(handle, 0) == WAIT_OBJECT_0 }
        }

        fn sweep(&mut self) {
            larp_gpu::pieces::sweep_stale_tls_cache();
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Exit {
        Awake,
        SpinHit,
        Job,
        Shutdown,
        Woken,
        Timeout,
        TimeoutRace,
        LateClaim,
        Failed,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Parked {
        exit: Exit,
        spun: Option<bool>,
        slept: u64,
    }

    pub(super) unsafe fn park_v2(slot: usize, a: &AtomicU32) -> bool {
        let Some(r) = own_record(slot) else {
            return false;
        };
        let pool = unsafe { ((slot + SLOT_POOL) as *const usize).read_volatile() };
        let (pool_id, linked) = if pool == 0 {
            (u32::MAX, false)
        } else {
            unsafe {
                (
                    ((pool + POOL_ID) as *const u32).read_volatile(),
                    (&*((pool + POOL_LINKED) as *const AtomicUsize)).load(Ordering::Acquire) != 0,
                )
            }
        };
        let policy = spin_policy(pool_id, linked, larp_core::phase::in_run_phases(), config());
        let per_us = TSC_PER_US.load(Relaxed);
        let stored = r.spin_budget_us.load(Relaxed);
        let budget = if stored == SPIN_UNSET { policy.initial() } else { stored.min(policy.max_us) };
        let guard = (budget > 0 && per_us > 0)
            .then(|| POOL_SPINNERS.get(pool_id as usize).and_then(|count| Spinner::try_new(count, policy.cap)))
            .flatten();
        let ticks = if guard.is_some() { u64::from(budget) * per_us } else { 0 };
        let out = unsafe { futex_park(a, r, pool, ticks, guard, &mut Os) };
        let catchable = catchable_sleep(out.exit, out.spun, out.slept, budget, policy, per_us);
        r.spin_budget_us.store(adapt(stored, budget, policy, out.spun, catchable), Relaxed);
        match out.spun {
            Some(true) => COUNTERS.spin_hits.fetch_add(1, Relaxed),
            Some(false) => COUNTERS.spin_misses.fetch_add(1, Relaxed),
            None => 0,
        };
        true
    }

    unsafe fn idle_exit(a: &AtomicU32, pool: usize, p: &mut impl Park) -> Option<Exit> {
        if p.poll(pool) {
            a.store(1, SeqCst);
            if p.poll_linked(pool) {
                crate::thread_policy::note_linked_recheck_hit();
            }
            return Some(Exit::Job);
        }
        (!unsafe { crate::thread_policy::pool_running(pool) }).then_some(Exit::Shutdown)
    }

    unsafe fn spin(a: &AtomicU32, r: &Record, pool: usize, ticks: u64, p: &mut impl Park) -> Option<Exit> {
        if a.load(SeqCst) != 0 {
            return Some(Exit::Awake);
        }
        if let Some(exit) = unsafe { idle_exit(a, pool, p) } {
            return Some(exit);
        }
        let start = p.ticks();
        let mut checks = 0u32;
        loop {
            for _ in 0..SPIN_PAUSES {
                std::hint::spin_loop();
            }
            if r.state_gen.load(Ordering::Acquire) & STATE_MASK == WOKEN || a.load(Ordering::Acquire) != 0 {
                return (a.load(SeqCst) != 0).then_some(Exit::SpinHit);
            }
            checks = checks.wrapping_add(1);
            if checks.is_multiple_of(4) {
                if p.poll_linked(pool) {
                    a.store(1, SeqCst);
                    crate::thread_policy::note_linked_recheck_hit();
                    return Some(Exit::Job);
                }
                if !unsafe { crate::thread_policy::pool_running(pool) } {
                    return Some(Exit::Shutdown);
                }
            }
            if checks.is_multiple_of(2) && p.ticks().wrapping_sub(start) >= ticks {
                return None;
            }
        }
    }

    unsafe fn futex_park(
        a: &AtomicU32,
        r: &Record,
        pool: usize,
        ticks: u64,
        spinner: Option<Spinner<'_>>,
        p: &mut impl Park,
    ) -> Parked {
        let mut g = (r.state_gen.load(Relaxed) & !STATE_MASK).wrapping_add(GEN_STEP);
        let mut out = Parked { exit: Exit::Awake, spun: None, slept: 0 };
        if ticks > 0 {
            let spinning = g | SPINNING;
            r.state_gen.store(spinning, SeqCst);
            let exit = unsafe { spin(a, r, pool, ticks, p) };
            drop(spinner);
            if let Some(exit) = exit {
                r.state_gen.store(g | RUNNING, Ordering::Release);
                out.exit = exit;
                out.spun = matches!(exit, Exit::SpinHit | Exit::Job).then_some(true);
                return out;
            }
            out.spun = Some(false);
            p.sweep();
            if r.state_gen.compare_exchange(spinning, g | SLEEPING, SeqCst, Ordering::Acquire).is_err() {
                r.state_gen.store(g | RUNNING, Ordering::Release);
                if a.load(SeqCst) != 0 {
                    out.exit = Exit::SpinHit;
                    out.spun = Some(true);
                    return out;
                }
                g = g.wrapping_add(GEN_STEP);
                r.state_gen.store(g | SLEEPING, SeqCst);
            }
        } else {
            drop(spinner);
            p.sweep();
            r.state_gen.store(g | SLEEPING, SeqCst);
        }
        unsafe { sleep(a, r, pool, g, p, &mut out) };
        out
    }

    unsafe fn sleep(a: &AtomicU32, r: &Record, pool: usize, mut g: u64, p: &mut impl Park, out: &mut Parked) {
        let mut end = None;
        loop {
            let early = if a.load(SeqCst) != 0 {
                Some(Exit::Awake)
            } else {
                unsafe { idle_exit(a, pool, p) }.or_else(|| (a.load(SeqCst) != 0).then_some(Exit::Awake))
            };
            if let Some(exit) = early {
                r.state_gen.store(g | RUNNING, SeqCst);
                out.exit = exit;
                return;
            }
            let end = *end.get_or_insert_with(|| p.now() + Duration::from_millis(SYSDEP_WAIT_TIMEOUT_MS.into()));
            let left = end.saturating_duration_since(p.now()).as_nanos().div_ceil(1_000_000) as u32;
            let t0 = p.ticks();
            let rc = if left == 0 { WAIT_TIMEOUT } else { p.wait(r.handle(), left) };
            out.slept = out.slept.wrapping_add(p.ticks().wrapping_sub(t0));
            let prev_sg = r.state_gen.swap(g | RUNNING, SeqCst);
            if a.load(SeqCst) != 0 {
                out.exit = if rc == WAIT_TIMEOUT {
                    let was_woken = prev_sg == (g | WOKEN);
                    let event_ready = was_woken && p.try_consume_event(r.handle());
                    if left > 0 && was_woken && !event_ready {
                        let count = COUNTERS.timeout_claims.fetch_add(1, Relaxed) + 1;
                        if count <= TIMEOUT_CLAIM_LOG_LIMIT {
                            let qpc = larp_core::flight::qpc_now();
                            let pool_id = if pool == 0 {
                                u32::MAX
                            } else {
                                unsafe { ((pool + POOL_ID) as *const u32).read_volatile() }
                            };
                            let queue_depth = if pool == 0 {
                                0
                            } else {
                                unsafe { crate::thread_policy::pool_queued_upper_bound(pool, 64) }
                            };
                            let per_us = TSC_PER_US.load(Relaxed);
                            let slept_us = if per_us > 0 { out.slept / per_us } else { 0 };
                            let slot = r.key.load(Relaxed);
                            tracing::warn!(
                                count,
                                qpc,
                                pool_id,
                                slot = format_args!("{slot:#x}"),
                                queue_depth,
                                gen = g >> 2,
                                slept_us,
                                "SysDependency futex_v2 genuine timeout claim"
                            );
                        }
                        Exit::LateClaim
                    } else {
                        COUNTERS.benign_timeout_races.fetch_add(1, Relaxed);
                        Exit::TimeoutRace
                    }
                } else {
                    Exit::Woken
                };
                return;
            }
            if rc == WAIT_OBJECT_0 {
                g = g.wrapping_add(GEN_STEP);
                r.state_gen.store(g | SLEEPING, SeqCst);
                continue;
            }
            out.exit = if rc == WAIT_TIMEOUT {
                Exit::Timeout
            } else {
                let errors = WAIT_ERRORS.fetch_add(1, Relaxed) + 1;
                tracing::error!(errors, rc, "SysDependency futex_v2 wait failed");
                Exit::Failed
            };
            return;
        }
    }

    fn lookup(records: &[Record], slot: usize, insert: bool) -> Option<&Record> {
        if slot == 0 {
            return None;
        }
        let mask = records.len() - 1;
        let start = (slot >> 6) & mask;
        for i in 0..records.len() {
            let r = &records[(start + i) & mask];
            match r.key.load(SeqCst) {
                0 if !insert => return None,
                0 => match r.key.compare_exchange(0, slot, SeqCst, Relaxed) {
                    Ok(_) => return Some(r),
                    Err(key) if key == slot => return Some(r),
                    _ => {}
                },
                key if key == slot => return Some(r),
                _ => {}
            }
        }
        None
    }

    fn signal(r: &Record, a: &AtomicU32, set: impl FnOnce(HANDLE) -> i32) -> bool {
        if event_ticket::claim(&r.ticket, a) {
            if set(r.handle()) == 0 {
                // No token will arrive. Permit the next park to arm again.
                r.ticket.store(0, SeqCst);
                let errors = SIGNAL_ERRORS.fetch_add(1, Relaxed) + 1;
                tracing::error!(errors, "SysDependency SetEvent failed");
                return false;
            }
            return true;
        }
        false
    }

    // Only the winner of the awake CAS may notify. A registered worker
    // without an armed ticket observes the claim before entering the kernel.
    pub(super) fn notify_claim(slot: usize, a: &AtomicU32) -> bool {
        if futex_v2() {
            return notify_v2(lookup(&RECORDS, slot, false), a);
        }
        if active()
            && let Some(r) = lookup(&RECORDS, slot, false)
        {
            return signal(r, a, |handle| unsafe { SetEvent(handle) });
        }
        unsafe { super::WakeByAddressSingle(a.as_ptr().cast()) };
        true
    }

    pub(super) unsafe fn park_if_registered(slot: usize, a: &AtomicU32) -> bool {
        if !active() {
            return false;
        }
        let Some(r) = lookup(&RECORDS, slot, true) else {
            return false;
        };
        unsafe { event_park(slot, a, r, |handle, ms| WaitForSingleObject(handle, ms)) };
        true
    }

    unsafe fn event_park(
        slot: usize,
        a: &AtomicU32,
        r: &Record,
        mut wait: impl FnMut(HANDLE, u32) -> u32,
    ) {
        let end = Instant::now() + Duration::from_millis(SYSDEP_WAIT_TIMEOUT_MS.into());
        loop {
            // Stay active through the linked queue check and deadline math.
            // A claim in this interval needs no kernel token.
            if a.load(SeqCst) != 0 {
                return;
            }
            if unsafe { crate::thread_policy::linked_job_waiting(slot) } {
                a.store(1, SeqCst);
                crate::thread_policy::note_linked_recheck_hit();
                return;
            }
            let left = end
                .saturating_duration_since(Instant::now())
                .as_nanos()
                .div_ceil(1_000_000) as u32;
            let generation = r.next_nonzero();
            if left == 0 || !event_ticket::arm(&r.ticket, generation, a) {
                return;
            }
            let rc = wait(r.handle(), left);
            event_ticket::retire(&r.ticket, generation, rc == WAIT_OBJECT_0);
            if a.load(SeqCst) != 0 {
                return;
            }
            if rc == WAIT_OBJECT_0 {
                // A late sender left a token from an earlier park.
                continue;
            }
            if rc != WAIT_TIMEOUT {
                let errors = WAIT_ERRORS.fetch_add(1, Relaxed) + 1;
                tracing::error!(errors, rc, "SysDependency event wait failed");
            }
            return;
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::thread_policy::sysdep_fake::Worker;

        #[test]
        fn event_requires_verified_futex_and_linked_recheck() {
            for raw in [
                Some("0"),
                Some("off"),
                Some("OFF"),
                Some("false"),
                Some("no"),
                Some("address"),
                Some("ADDRESS"),
                Some("futex"),
                Some(" futex "),
                Some("default"),
                Some("DEFAULT"),
                Some("unknown"),
            ] {
                assert_eq!(requested(raw, true, true, true), WaitMode::Address, "{raw:?}");
            }
            for (raw, mode) in [
                (None, WaitMode::Event),
                (Some(""), WaitMode::Event),
                (Some("  "), WaitMode::Event),
                (Some("event"), WaitMode::Event),
                (Some(" EVENT "), WaitMode::Event),
                (Some("1"), WaitMode::Event),
                (Some("on"), WaitMode::Event),
                (Some("futex_v2"), WaitMode::FutexV2),
                (Some(" FUTEX_V2 "), WaitMode::FutexV2),
            ] {
                for flags in 0..8 {
                    assert_eq!(
                        requested(raw, flags & 1 != 0, flags & 2 != 0, flags & 4 != 0),
                        if flags == 7 { mode } else { WaitMode::Address },
                        "{raw:?} flags={flags}"
                    );
                }
            }
        }

        #[test]
        fn collision_wrap_reuse_and_capacity() {
            let table = [const { Record::new() }; 2];
            assert!(lookup(&table, 0, true).is_none());
            assert!(lookup(&table, 64, false).is_none());
            for (slot, index) in [(64, 1), (192, 0), (64, 1)] {
                assert!(std::ptr::eq(
                    lookup(&table, slot, true).unwrap(),
                    &table[index]
                ));
                assert!(std::ptr::eq(
                    lookup(&table, slot, false).unwrap(),
                    &table[index]
                ));
            }
            assert!(lookup(&table, 320, true).is_none());
            assert!(lookup(&table, 320, false).is_none());
            table[1].generation.store(u64::MAX, Relaxed);
            assert_eq!(table[1].next_nonzero(), 1);
        }

        #[test]
        fn failed_creation_only_closes_unpublished_handles() {
            let table = [const { Record::new() }; 4];
            let mut n = 0;
            let closed = std::cell::RefCell::new(vec![]);
            assert!(!prepare(
                &table,
                || {
                    n += 1;
                    if n == 3 {
                        std::ptr::null_mut()
                    } else {
                        n as HANDLE
                    }
                },
                |h| closed.borrow_mut().push(h as usize)
            ));
            assert_eq!(*closed.borrow(), [1, 2]);
            assert!(table.iter().all(|r| r.handle().is_null()));
        }

        #[test]
        fn stale_token_rearms_and_timeout_preserves_concurrent_claim() {
            let worker = Worker::of(None);
            let r = Record::new();
            let a = AtomicU32::new(0);
            let mut first = 0;
            let mut calls = 0;
            unsafe {
                event_park(worker.at(), &a, &r, |_, ms| {
                    calls += 1;
                    assert!((1..=50).contains(&ms));
                    let t = r.ticket.load(SeqCst);
                    assert_ne!(t, 0);
                    if calls == 1 {
                        first = t;
                        return WAIT_OBJECT_0;
                    }
                    assert_ne!(first, t);
                    a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                    WAIT_TIMEOUT
                });
            }
            assert_eq!(calls, 2);
            assert_eq!(a.load(SeqCst), 1);
            assert_eq!(r.ticket.load(SeqCst), 0);
            unsafe { event_park(worker.at(), &a, &r, |_, _| unreachable!()) };
            assert!(!signal(&r, &a, |_| unreachable!()));
        }

        #[test]
        fn failed_calls_disarm_without_fabricating_claims() {
            let r = Record::new();
            let a = AtomicU32::new(0);
            let worker = Worker::of(None);
            let before = WAIT_ERRORS.load(Relaxed);
            unsafe { event_park(worker.at(), &a, &r, |_, _| u32::MAX) };
            assert!(WAIT_ERRORS.load(Relaxed) > before);
            assert_eq!(a.load(SeqCst), 0);
            assert_eq!(r.ticket.load(SeqCst), 0);
            r.ticket.store(42, SeqCst);
            a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
            let before = SIGNAL_ERRORS.load(Relaxed);
            assert!(!signal(&r, &a, |_| 0));
            assert!(SIGNAL_ERRORS.load(Relaxed) > before);
            assert_eq!(r.ticket.load(SeqCst), 0);
            assert_eq!(a.load(SeqCst), 1);
        }

        #[test]
        fn event_timeout_preserves_one_pending_set_across_parks() {
            let worker = Worker::of(None);
            let r = Record::new();
            let a = AtomicU32::new(1);
            let calls = std::cell::Cell::new(0);
            let set = |_| { calls.set(calls.get() + 1); 1 };
            assert!(!signal(&r, &a, set));
            a.store(0, SeqCst);
            unsafe {
                event_park(worker.at(), &a, &r, |_, _| {
                    a.store(1, SeqCst);
                    assert!(signal(&r, &a, set));
                    WAIT_TIMEOUT
                });
                a.store(0, SeqCst);
                event_park(worker.at(), &a, &r, |_, _| {
                    a.store(1, SeqCst);
                    assert!(!signal(&r, &a, set));
                    WAIT_OBJECT_0
                });
            }
            assert_eq!(calls.get(), 1);
            assert_eq!(r.ticket.load(SeqCst), 0);
        }

        #[test]
        fn real_auto_reset_token_and_single_deadline() {
            let r = Record::new();
            let a = AtomicU32::new(0);
            let worker = Worker::of(None);
            let handle = create_event();
            assert!(!handle.is_null());
            r.handle.store(handle as usize, Relaxed);
            let mut calls = 0;
            let start = Instant::now();
            unsafe {
                assert_ne!(SetEvent(handle), 0);
                event_park(worker.at(), &a, &r, |h, ms| {
                    calls += 1;
                    WaitForSingleObject(h, ms)
                });
                assert_eq!(calls, 2);
                assert!(start.elapsed() >= Duration::from_millis(35));
                assert_eq!(a.load(SeqCst), 0);
                std::thread::scope(|scope| {
                    let (tx, rx) = std::sync::mpsc::channel();
                    let (r, a) = (&r, &a);
                    scope.spawn(move || {
                        rx.recv_timeout(Duration::from_secs(2)).unwrap();
                        a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                        assert!(signal(r, a, |h| SetEvent(h)));
                        assert!(!signal(r, a, |_| unreachable!()));
                    });
                    event_park(worker.at(), a, r, |h, ms| {
                        tx.send(()).unwrap();
                        let rc = WaitForSingleObject(h, ms);
                        assert_eq!(rc, WAIT_OBJECT_0);
                        rc
                    });
                });
                assert_eq!(a.load(SeqCst), 1);
                assert_eq!(WaitForSingleObject(handle, 0), WAIT_TIMEOUT);
                CloseHandle(handle);
            }
        }

        #[test]
        fn startup_wait_mode_uses_environment_and_real_pair() {
            init(true);
            let mode = requested(
                std::env::var("LARP_SYSDEP_WAIT_MODE").ok().as_deref(),
                true,
                super::super::job_futex_enabled(),
                crate::thread_policy::linked_recheck_enabled(),
            );
            assert_eq!(active(), mode != WaitMode::Address);
            assert_eq!(futex_v2(), mode == WaitMode::FutexV2);
            let event = mode == WaitMode::Event;
            if mode != WaitMode::Address {
                assert!(RECORDS.iter().all(|r| !r.handle().is_null()));
            }
            let worker = Worker::of(None);
            let slot = worker.at();
            super::super::profiled_sysdep_wait(slot);
            assert_eq!(worker.awake(), 0);
            assert_eq!(lookup(&RECORDS, slot, false).is_some(), mode != WaitMode::Address);
            if event {
                let r = lookup(&RECORDS, slot, false).unwrap();
                let a = unsafe { &*((slot + 0x10) as *const AtomicU32) };
                std::thread::scope(|scope| {
                    let sender = scope.spawn(|| {
                        let end = Instant::now() + Duration::from_secs(2);
                        while r.ticket.load(SeqCst) == 0 {
                            assert!(Instant::now() < end);
                            std::thread::yield_now();
                        }
                        a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                        notify_claim(slot, a);
                    });
                    super::super::profiled_sysdep_wait(slot);
                    sender.join().unwrap();
                });
                assert_eq!(worker.awake(), 1);
                assert_eq!(r.ticket.load(SeqCst), 0);
            }
        }

        #[test]
        fn startup_wait_mode_defaults_to_event_and_honors_opt_out() {
            const CHILD: &str = "LARP_TEST_SYSDEP_WAIT_MODE_CHILD";
            if let Ok(expect) = std::env::var(CHILD) {
                init(true);
                assert_eq!(active(), expect == "1", "LARP_SYSDEP_WAIT_MODE={:?}", std::env::var("LARP_SYSDEP_WAIT_MODE").ok());
                return;
            }
            let cases: &[(Option<&str>, &str)] = &[
                (None, "1"),
                (Some("event"), "1"),
                (Some("futex_v2"), "1"),
                (Some("futex"), "0"),
                (Some("default"), "0"),
                (Some("address"), "0"),
                (Some("0"), "0"),
                (Some("off"), "0"),
            ];
            for &(mode, expect) in cases {
                let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                cmd.args(["--exact", std::thread::current().name().unwrap()])
                    .env(CHILD, expect)
                    .env_remove("LARP_SYSDEP_WAIT_MODE")
                    .env_remove("LARP_JOB_FUTEX")
                    .env_remove("LARP_SYSDEP_LINKED_RECHECK");
                if let Some(mode) = mode {
                    cmd.env("LARP_SYSDEP_WAIT_MODE", mode);
                }
                let out = cmd.output().unwrap();
                assert!(
                    out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                    "mode={mode:?} out={out:?}"
                );
            }
        }

        struct Fake<'a> {
            wait: Box<dyn FnMut(u32) -> u32 + 'a>,
            consume: Box<dyn FnMut() -> bool + 'a>,
            tick: Box<dyn FnMut(u64) -> u64 + 'a>,
            sweep: Box<dyn FnMut() + 'a>,
            poll: Box<dyn FnMut() -> bool + 'a>,
            ticks: u64,
            waits: u32,
            consumes: u32,
            nows: u32,
            sweeps: u32,
        }

        impl<'a> Fake<'a> {
            fn new() -> Self {
                Self {
                    wait: Box::new(|_| unreachable!("wait")),
                    consume: Box::new(|| false),
                    tick: Box::new(|t| t + 1),
                    sweep: Box::new(|| {}),
                    poll: Box::new(|| false),
                    ticks: 0,
                    waits: 0,
                    consumes: 0,
                    nows: 0,
                    sweeps: 0,
                }
            }

            fn wait(mut self, wait: impl FnMut(u32) -> u32 + 'a) -> Self {
                self.wait = Box::new(wait);
                self
            }

            fn consume(mut self, consume: impl FnMut() -> bool + 'a) -> Self {
                self.consume = Box::new(consume);
                self
            }

            fn tick(mut self, tick: impl FnMut(u64) -> u64 + 'a) -> Self {
                self.tick = Box::new(tick);
                self
            }

            fn sweep(mut self, sweep: impl FnMut() + 'a) -> Self {
                self.sweep = Box::new(sweep);
                self
            }

            fn poll(mut self, poll: impl FnMut() -> bool + 'a) -> Self {
                self.poll = Box::new(poll);
                self
            }
        }

        impl Park for Fake<'_> {
            fn wait(&mut self, _: HANDLE, ms: u32) -> u32 {
                self.waits += 1;
                assert!((1..=SYSDEP_WAIT_TIMEOUT_MS).contains(&ms));
                (self.wait)(ms)
            }

            fn try_consume_event(&mut self, _: HANDLE) -> bool {
                self.consumes += 1;
                (self.consume)()
            }

            fn sweep(&mut self) {
                self.sweeps += 1;
                (self.sweep)();
            }

            fn now(&mut self) -> Instant {
                self.nows += 1;
                Instant::now()
            }

            fn ticks(&mut self) -> u64 {
                self.ticks = (self.tick)(self.ticks);
                self.ticks
            }

            fn poll(&mut self, _: usize) -> bool {
                (self.poll)()
            }
        }

        fn state(r: &Record) -> (u64, u64) {
            let s = r.state_gen.load(SeqCst);
            (s >> 2, s & STATE_MASK)
        }

        fn claim(r: &Record, a: &AtomicU32) -> Wake {
            a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
            signal_v2(r, a, |_| 1)
        }

        #[test]
        fn futex_v2_spin_hit_skips_set_event_and_instant_now() {
            let r = Record::new();
            let a = AtomicU32::new(0);
            let spinners = AtomicU32::new(0);
            let woke = std::cell::Cell::new(None);
            let mut p = Fake::new().tick(|t| {
                if t == 3 {
                    assert_eq!(state(&r).1, SPINNING);
                    woke.set(Some(signal_v2(&r, &a, |_| unreachable!("SetEvent on a spinner"))));
                    a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                    woke.set(Some(signal_v2(&r, &a, |_| unreachable!("SetEvent on a spinner"))));
                }
                t + 1
            });
            let guard = Spinner::try_new(&spinners, 1);
            assert_eq!(spinners.load(SeqCst), 1);
            let out = unsafe { futex_park(&a, &r, 0, u64::MAX, guard, &mut p) };
            assert_eq!(woke.get(), Some(Wake::User));
            assert_eq!((out.exit, out.spun), (Exit::SpinHit, Some(true)));
            assert_eq!((p.waits, p.nows, p.sweeps), (0, 0, 0));
            assert_eq!(state(&r), (1, RUNNING));
            assert_eq!(spinners.load(SeqCst), 0);
            assert_eq!(signal_v2(&r, &a, |_| unreachable!()), Wake::User);
            a.store(0, SeqCst);
            assert_eq!(signal_v2(&r, &a, |_| unreachable!()), Wake::None);
            let mut p = Fake::new();
            a.store(1, SeqCst);
            let out = unsafe { futex_park(&a, &r, 0, u64::MAX, None, &mut p) };
            assert_eq!((out.exit, out.spun, p.nows, p.sweeps), (Exit::Awake, None, 0, 0));
        }

        #[test]
        fn futex_v2_spin_to_sleep_race_never_loses_wake() {
            let r = Record::new();
            let a = AtomicU32::new(0);
            let mut p = Fake::new().tick(|t| t + 10).sweep(|| assert_eq!(claim(&r, &a), Wake::User));
            let out = unsafe { futex_park(&a, &r, 0, 100, None, &mut p) };
            assert_eq!((out.exit, out.spun, p.waits, p.sweeps), (Exit::SpinHit, Some(true), 0, 1));
            assert_eq!(state(&r).1, RUNNING);

            a.store(0, SeqCst);
            let set = std::cell::Cell::new(0);
            let mut p = Fake::new().tick(|t| t + 10).wait(|_| {
                assert_eq!(state(&r).1, SLEEPING);
                a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                assert_eq!(signal_v2(&r, &a, |_| { set.set(set.get() + 1); 1 }), Wake::Kernel);
                assert_eq!(state(&r).1, WOKEN);
                assert_eq!(signal_v2(&r, &a, |_| unreachable!("second SetEvent")), Wake::User);
                WAIT_OBJECT_0
            });
            let out = unsafe { futex_park(&a, &r, 0, 100, None, &mut p) };
            assert_eq!((out.exit, out.spun, p.waits, set.get()), (Exit::Woken, Some(false), 1, 1));
            assert_eq!(state(&r).1, RUNNING);

            a.store(0, SeqCst);
            let set = std::cell::Cell::new(0);
            let mut p = Fake::new().poll(|| {
                assert_eq!(state(&r).1, SLEEPING);
                a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                assert_eq!(signal_v2(&r, &a, |_| { set.set(set.get() + 1); 1 }), Wake::Kernel);
                false
            });
            let out = unsafe { futex_park(&a, &r, 0, 0, None, &mut p) };
            assert_eq!((out.exit, out.spun, p.waits, set.get()), (Exit::Awake, None, 0, 1));
            assert_eq!(state(&r).1, RUNNING);

            a.store(0, SeqCst);
            let armed = std::cell::Cell::new(vec![]);
            let mut p = Fake::new().wait(|_| {
                let mut gens = armed.take();
                let (g, s) = state(&r);
                assert_eq!(s, SLEEPING);
                gens.push(g);
                let rc = if gens.len() == 1 {
                    WAIT_OBJECT_0
                } else {
                    a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                    assert_eq!(signal_v2(&r, &a, |_| 1), Wake::Kernel);
                    WAIT_OBJECT_0
                };
                armed.set(gens);
                rc
            });
            let out = unsafe { futex_park(&a, &r, 0, 0, None, &mut p) };
            let gens = armed.take();
            assert_eq!((out.exit, p.waits, a.load(SeqCst)), (Exit::Woken, 2, 1));
            assert_eq!(gens[1], gens[0] + 1);
            assert_eq!(state(&r), (gens[1], RUNNING));

            struct Real;
            impl Park for Real {
                fn wait(&mut self, handle: HANDLE, ms: u32) -> u32 {
                    unsafe { WaitForSingleObject(handle, ms) }
                }

                fn try_consume_event(&mut self, handle: HANDLE) -> bool {
                    unsafe { WaitForSingleObject(handle, 0) == WAIT_OBJECT_0 }
                }

                fn sweep(&mut self) {}
            }
            let handle = create_event();
            assert!(!handle.is_null());
            let r = Record::new();
            r.handle.store(handle as usize, Relaxed);
            let a = AtomicU32::new(1);
            let round = AtomicU32::new(0);
            const ROUNDS: u32 = 600;
            let exits = std::thread::scope(|scope| {
                let (r, a, round) = (&r, &a, &round);
                scope.spawn(move || {
                    let mut x = 0x9e37_79b9u32;
                    for n in 1..=ROUNDS {
                        while round.load(SeqCst) != n {
                            std::hint::spin_loop();
                        }
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        for _ in 0..(x % 4000) {
                            std::hint::spin_loop();
                        }
                        a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                        signal_v2(r, a, |h| unsafe { SetEvent(h) });
                    }
                });
                let mut exits = vec![];
                for n in 1..=ROUNDS {
                    a.store(0, SeqCst);
                    round.store(n, SeqCst);
                    let out = unsafe { futex_park(a, r, 0, u64::from(n % 3) * 3000, None, &mut Real) };
                    assert_eq!(a.load(SeqCst), 1, "round {n} returned unclaimed via {:?}", out.exit);
                    exits.push(out.exit);
                }
                exits
            });
            assert!(exits.iter().all(|e| matches!(e, Exit::Awake | Exit::SpinHit | Exit::Woken)), "{exits:?}");
            unsafe { CloseHandle(handle) };
        }

        #[test]
        fn futex_v2_delayed_producer_gen_mismatch_cannot_corrupt_next_park() {
            let r = Record::new();
            let a = AtomicU32::new(0);
            let old = std::cell::Cell::new(0);
            let mut p = Fake::new().wait(|_| {
                old.set(r.state_gen.load(SeqCst));
                WAIT_TIMEOUT
            });
            let out = unsafe { futex_park(&a, &r, 0, 0, None, &mut p) };
            assert_eq!(out.exit, Exit::Timeout);
            let old = old.get();
            assert_eq!((old >> 2, old & STATE_MASK), (1, SLEEPING));
            let set = std::cell::Cell::new(0);
            let mut p = Fake::new().wait(|_| {
                let now = r.state_gen.load(SeqCst);
                assert_eq!((now >> 2, now & STATE_MASK), (2, SLEEPING));
                assert!(r.state_gen.compare_exchange(old, (old & !STATE_MASK) | RUNNING, SeqCst, SeqCst).is_err());
                assert_eq!(signal_v2(&r, &a, |_| unreachable!("unclaimed SetEvent")), Wake::None);
                assert_eq!(r.state_gen.load(SeqCst), now);
                a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                assert_eq!(signal_v2(&r, &a, |_| { set.set(set.get() + 1); 1 }), Wake::Kernel);
                assert_eq!(state(&r), (2, WOKEN));
                WAIT_OBJECT_0
            });
            let out = unsafe { futex_park(&a, &r, 0, 0, None, &mut p) };
            assert_eq!((out.exit, set.get(), state(&r)), (Exit::Woken, 1, (2, RUNNING)));

            a.store(0, SeqCst);
            let mut calls = 0;
            let mut p = Fake::new().wait(|_| {
                calls += 1;
                if calls == 1 {
                    return WAIT_OBJECT_0;
                }
                assert_eq!(state(&r), (4, SLEEPING));
                assert_eq!(claim(&r, &a), Wake::Kernel);
                WAIT_OBJECT_0
            });
            let out = unsafe { futex_park(&a, &r, 0, 0, None, &mut p) };
            assert_eq!((out.exit, p.waits, p.nows, p.sweeps), (Exit::Woken, 2, 3, 1));
        }

        #[test]
        fn futex_v2_spinner_cap_and_pool_policy_zero_spin_on_p2_p3_and_unlinked_p1() {
            let config = parse_config(|_| None);
            assert!(config.queue_cap);
            assert_eq!(spin_policy(0, false, true, &config), SpinPolicy { cap: 2, max_us: 16 });
            assert_eq!(spin_policy(0, true, true, &config), SpinPolicy { cap: 2, max_us: 16 });
            assert_eq!(spin_policy(0, false, false, &config), SpinPolicy { cap: 2, max_us: 20 });
            assert_eq!(spin_policy(1, true, false, &config), SpinPolicy { cap: 1, max_us: 6 });
            assert_eq!(spin_policy(1, true, true, &config), SpinPolicy { cap: 1, max_us: 6 });
            assert_eq!([config.update, config.render, config.linked].map(|p| (p.initial(), p.boost())), [(10, 6), (8, 5), (3, 2)]);
            for (id, linked) in [(1, false), (2, true), (2, false), (3, true), (3, false), (4, true), (u32::MAX, false)] {
                for phases in [false, true] {
                    assert_eq!(spin_policy(id, linked, phases, &config), SpinPolicy::OFF, "{id} {linked} {phases}");
                }
            }
            let env = |pairs: &'static [(&'static str, &'static str)]| {
                parse_config(move |name| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string()))
            };
            let render_ablation = env(&[("LARP_SYSDEP_SPIN_CAP_RENDER", "1")]);
            assert_eq!(render_ablation, SpinConfig { render: SpinPolicy { cap: 1, max_us: 16 }, ..config });
            let tuned = env(&[
                ("LARP_SYSDEP_SPIN_CAP_RENDER", "99"),
                ("LARP_SYSDEP_SPIN_US_RENDER", "15"),
                ("LARP_SYSDEP_SPIN_CAP_UPDATE", "0"),
                ("LARP_SYSDEP_SPIN_US_UPDATE", "bogus"),
                ("LARP_SYSDEP_SPIN_CAP_LINKED", "0"),
                ("LARP_SYSDEP_SPIN_US_LINKED", "0"),
                ("LARP_SYSDEP_QUEUE_CAP", " OFF "),
            ]);
            assert_eq!(tuned.render, SpinPolicy { cap: 16, max_us: 15 });
            assert_eq!(tuned.update, SpinPolicy { cap: 0, max_us: 20 });
            assert_eq!(tuned.linked, SpinPolicy { cap: 0, max_us: 0 });
            assert!(!tuned.queue_cap);
            assert!(env(&[("LARP_SYSDEP_QUEUE_CAP", "1")]).queue_cap);

            let count = AtomicU32::new(0);
            let first = Spinner::try_new(&count, 2).unwrap();
            let second = Spinner::try_new(&count, 2).unwrap();
            assert!(Spinner::try_new(&count, 2).is_none());
            drop(first);
            let third = Spinner::try_new(&count, 2).unwrap();
            assert_eq!(count.load(SeqCst), 2);
            drop((second, third));
            assert_eq!(count.load(SeqCst), 0);
            assert!(Spinner::try_new(&count, 0).is_none());

            // Cold workers start low (`initial() == max_us / 2`) and decay fast on uncatchable miss.
            let policy = SpinPolicy { cap: 2, max_us: 8 }; // cap=2, max_us=8, initial=4, boost=2
            assert_eq!((policy.initial(), policy.boost()), (4, 2));
            assert_eq!(adapt(SPIN_UNSET, policy.initial(), policy, Some(false), false), 2);
            assert_eq!(adapt(2, 2, policy, Some(false), false), 0);
            // From max_us (8), three consecutive misses decay to 0 (`8 -> 4 -> 2 -> 0`); linked (6) decays in 2 (`6 -> 3 -> 0`).
            assert_eq!((0..3).fold(8, |b, _| adapt(b, b, policy, Some(false), false)), 0);
            assert_eq!((0..2).fold(6, |b, _| adapt(b, b, SpinPolicy { cap: 1, max_us: 6 }, Some(false), false)), 0);
            // Spin hits ramp up by `boost()` capped at `max_us`.
            assert_eq!(adapt(4, 4, policy, Some(true), false), 6);
            assert_eq!(adapt(6, 6, policy, Some(true), false), 8);
            assert_eq!(adapt(8, 8, policy, Some(true), false), 8);
            // Catchable short-sleep miss boosts when budget < max_us; uncatchable at max_us decays!
            assert!(catchable_sleep(Exit::Woken, Some(false), 3300, 4, policy, 100)); // 33 us < 30 us + 4 us
            assert!(!catchable_sleep(Exit::Woken, Some(false), 3500, 4, policy, 100));
            assert!(!catchable_sleep(Exit::Woken, Some(false), 1, 8, policy, 100)); // already at max_us -> never boost on miss
            assert!(catchable_sleep(Exit::Woken, None, 3500, 0, policy, 100)); // 35us kernel wake < 60us floor -> recover
            assert!(!catchable_sleep(Exit::Woken, None, 6500, 0, policy, 100)); // 65us idle sleep >= 60us -> stay idle
            assert!(!catchable_sleep(Exit::TimeoutRace, None, 100, 0, policy, 100));
            assert_eq!(adapt(4, 4, policy, Some(false), true), 6);
            assert_eq!(adapt(0, 0, policy, None, true), 4);
            assert_eq!(adapt(5, 5, policy, None, false), 5);
            assert_eq!(adapt(0, 0, SpinPolicy::OFF, Some(true), false), 0);
            assert_eq!(adapt(SPIN_UNSET, 0, SpinPolicy::OFF, None, false), SPIN_UNSET);
        }

        #[test]
        fn futex_v2_spin_miss_accounts_for_kernel_wake_floor() {
            let policy = SpinPolicy { cap: 2, max_us: 16 };
            let budget = policy.initial();
            let per_us = 3000;
            let after_miss = |slept_us| {
                let spun = Some(false);
                let catchable = catchable_sleep(Exit::Woken, spun, slept_us * per_us, budget, policy, per_us);
                adapt(SPIN_UNSET, budget, policy, spun, catchable)
            };
            assert_eq!(budget, 8);
            assert_eq!(after_miss(32), 13);
            assert_eq!(after_miss(38), 4);
            assert_eq!(after_miss(50), 4);
        }

        struct InfoEvents(std::sync::Arc<AtomicU32>);

        impl tracing::Subscriber for InfoEvents {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                *metadata.level() == tracing::Level::INFO
            }

            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                unreachable!("wake diagnostics do not open spans")
            }

            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}

            fn event(&self, _: &tracing::Event<'_>) {
                self.0.fetch_add(1, Relaxed);
            }
        }

        #[test]
        fn futex_v2_scored_wakes_skip_published_sampling_and_periodic_info() {
            use crate::thread_policy::sysdep_fake::{Crew, Pool};

            assert!(!crate::tupdate_trace::active());
            let pool = Pool::new(6);
            pool.set_running(true);
            pool.push(0, 1);
            let crew = Crew::new(&pool, 2);
            let counters = V2Counters::new();
            counters.wakes.store(LOG_EVERY_WAKES - 1, Relaxed);
            let events = std::sync::Arc::new(AtomicU32::new(0));

            let (kernel, published) = tracing::subscriber::with_default(InfoEvents(events.clone()), || {
                counters.note_wake(true);
                let (mut kernel, mut published) = (0, 0);
                // Cross the exact-wake log interval on the real v2 producer path.
                while kernel < 4096 {
                    for i in 0..2 {
                        crew.awake(i).store(0, SeqCst);
                    }
                    let out = unsafe { wake_pool_v2(pool.at(), 2, 2, |i| crew.slot(i), |i| crew.awake(i)) }.unwrap();
                    assert!(out.kernel > 0);
                    kernel += out.kernel;
                    published += out.stats.published;
                }
                (kernel, published)
            });

            assert!(kernel >= 4096);
            assert_eq!(counters.kernel_wakes.load(Relaxed), 1);
            assert_eq!((published, events.load(Relaxed)), (0, 0));
        }

        #[test]
        fn futex_v2_timeout_claim_disambiguates_benign_races_from_genuine_lost_wakes() {
            let before_genuine = COUNTERS.timeout_claims.load(SeqCst);
            let before_benign = COUNTERS.benign_timeout_races.load(SeqCst);

            // Case 1: Benign race — WaitForSingleObject timed out, producer set `a = 1` right at
            // timeout before transitioning `SLEEPING -> WOKEN`. Must count as benign, not genuine,
            // and skip `try_consume_event`.
            let r = Record::new();
            let a = AtomicU32::new(0);
            let mut p = Fake::new().wait(|_| {
                a.store(1, SeqCst);
                WAIT_TIMEOUT
            });
            let out = unsafe { futex_park(&a, &r, 0, 0, None, &mut p) };
            assert_eq!((out.exit, p.consumes), (Exit::TimeoutRace, 0));
            assert_eq!(COUNTERS.timeout_claims.load(SeqCst) - before_genuine, 0);
            assert_eq!(COUNTERS.benign_timeout_races.load(SeqCst) - before_benign, 1);

            // Case 2: Benign race — producer transitioned `SLEEPING -> WOKEN` + called `SetEvent`
            // in the post-timeout window; `WaitForSingleObject(handle, 0)` immediately returns
            // `WAIT_OBJECT_0` (`try_consume_event == true`), proving `SetEvent` arrived at timeout.
            a.store(0, SeqCst);
            let mut p = Fake::new()
                .wait(|_| {
                    assert_eq!(claim(&r, &a), Wake::Kernel);
                    WAIT_TIMEOUT
                })
                .consume(|| true);
            let out = unsafe { futex_park(&a, &r, 0, 0, None, &mut p) };
            assert_eq!((out.exit, p.consumes), (Exit::TimeoutRace, 1));
            assert_eq!(COUNTERS.timeout_claims.load(SeqCst) - before_genuine, 0);
            assert_eq!(COUNTERS.benign_timeout_races.load(SeqCst) - before_benign, 2);

            // Case 3: Real Win32 auto-reset event — verifies `WaitForSingleObject(h, 0)` both
            // detects the post-timeout `SetEvent` and drains the token so the next poll times out.
            let handle = create_event();
            assert!(!handle.is_null());
            let real_rec = Record::new();
            real_rec.handle.store(handle as usize, Relaxed);
            a.store(0, SeqCst);
            let mut p = Fake::new()
                .wait(|_| {
                    a.compare_exchange(0, 1, SeqCst, Relaxed).unwrap();
                    assert_eq!(signal_v2(&real_rec, &a, |h| unsafe { SetEvent(h) }), Wake::Kernel);
                    WAIT_TIMEOUT
                })
                .consume(|| unsafe { WaitForSingleObject(handle, 0) == WAIT_OBJECT_0 });
            let out = unsafe { futex_park(&a, &real_rec, 0, 0, None, &mut p) };
            assert_eq!(out.exit, Exit::TimeoutRace);
            assert_eq!(unsafe { WaitForSingleObject(handle, 0) }, WAIT_TIMEOUT, "auto-reset token must be drained");
            unsafe { CloseHandle(handle) };
            assert_eq!(COUNTERS.timeout_claims.load(SeqCst) - before_genuine, 0);
            assert_eq!(COUNTERS.benign_timeout_races.load(SeqCst) - before_benign, 3);

            // Case 4: Genuine claimed-wake timeout — `state_gen` transitioned to `WOKEN`, wait
            // timed out, and `try_consume_event` returned `false` (no event signaled). Exercises
            // bounded diagnostic logging with real pool/queue metadata (`pool_id`, `queue_depth`).
            let pool = crate::thread_policy::sysdep_fake::Pool::new(0);
            pool.set_id(0);
            pool.set_running(true);
            pool.push(0, 0x1234);
            let rec_with_slot = Record::new();
            rec_with_slot.key.store(0xdead_beef, Relaxed);
            a.store(0, SeqCst);
            let mut p = Fake::new()
                .wait(|_| {
                    assert_eq!(claim(&rec_with_slot, &a), Wake::Kernel);
                    WAIT_TIMEOUT
                })
                .consume(|| false);
            let out = unsafe { futex_park(&a, &rec_with_slot, pool.at(), 0, None, &mut p) };
            assert_eq!((out.exit, p.consumes), (Exit::LateClaim, 1));
            assert_eq!(COUNTERS.timeout_claims.load(SeqCst) - before_genuine, 1);
            assert_eq!(COUNTERS.benign_timeout_races.load(SeqCst) - before_benign, 3);
        }

        #[test]
        fn futex_v2_shutdown_pool_running_zero_exits_spin_and_sleep() {
            let pool = crate::thread_policy::sysdep_fake::Pool::new(0);
            pool.set_running(true);
            let r = Record::new();
            let a = AtomicU32::new(0);
            let mut p = Fake::new().tick(|t| {
                if t == 20 {
                    pool.set_running(false);
                }
                t + 1
            });
            let out = unsafe { futex_park(&a, &r, pool.at(), u64::MAX, None, &mut p) };
            assert_eq!((out.exit, a.load(SeqCst), p.waits, p.sweeps), (Exit::Shutdown, 0, 0, 0));
            assert_eq!(state(&r).1, RUNNING);

            let mut p = Fake::new();
            let out = unsafe { futex_park(&a, &r, pool.at(), 0, None, &mut p) };
            assert_eq!((out.exit, a.load(SeqCst), p.waits, p.nows), (Exit::Shutdown, 0, 0, 0));
            assert_eq!(state(&r).1, RUNNING);

            pool.set_running(true);
            let mut p = Fake::new().wait(|_| {
                pool.set_running(false);
                WAIT_OBJECT_0
            });
            let out = unsafe { futex_park(&a, &r, pool.at(), 0, None, &mut p) };
            assert_eq!((out.exit, a.load(SeqCst), p.waits), (Exit::Shutdown, 0, 1));
            assert_eq!(state(&r).1, RUNNING);
            assert_eq!(signal_v2(&r, &a, |_| unreachable!()), Wake::None);
        }

        #[test]
        fn futex_v2_track_c_tls_sweep_runs_only_before_sleep() {
            let r = Record::new();
            let a = AtomicU32::new(0);
            let seen = std::cell::RefCell::new(vec![]);
            let order = std::cell::RefCell::new(vec![]);
            let mut p = Fake::new()
                .tick(|t| t + 10)
                .sweep(|| {
                    seen.borrow_mut().push(state(&r).1);
                    order.borrow_mut().push("sweep");
                })
                .wait(|_| {
                    order.borrow_mut().push("wait");
                    assert_eq!(state(&r).1, SLEEPING);
                    assert_eq!(claim(&r, &a), Wake::Kernel);
                    WAIT_OBJECT_0
                });
            let out = unsafe { futex_park(&a, &r, 0, 100, None, &mut p) };
            assert_eq!((out.exit, p.sweeps), (Exit::Woken, 1));
            assert_eq!(*seen.borrow(), [SPINNING]);
            assert_eq!(*order.borrow(), ["sweep", "wait"]);

            a.store(0, SeqCst);
            seen.borrow_mut().clear();
            let mut p = Fake::new().sweep(|| seen.borrow_mut().push(state(&r).1)).wait(|_| {
                assert_eq!(claim(&r, &a), Wake::Kernel);
                WAIT_OBJECT_0
            });
            let out = unsafe { futex_park(&a, &r, 0, 0, None, &mut p) };
            assert_eq!((out.exit, p.sweeps), (Exit::Woken, 1));
            assert_eq!(*seen.borrow(), [RUNNING]);

            a.store(0, SeqCst);
            let mut p = Fake::new().tick(|t| {
                if t == 5 {
                    assert_eq!(claim(&r, &a), Wake::User);
                }
                t + 1
            });
            let out = unsafe { futex_park(&a, &r, 0, u64::MAX, None, &mut p) };
            assert_eq!((out.exit, p.sweeps, p.waits), (Exit::SpinHit, 0, 0));

            let pool = crate::thread_policy::sysdep_fake::Pool::new(0);
            let linked = crate::thread_policy::sysdep_fake::Pool::new(0);
            pool.set_running(true);
            a.store(0, SeqCst);
            let mut p = Fake::new().tick(|t| {
                if t == 7 {
                    linked.push(0, 9);
                    pool.link_to(Some(&linked));
                }
                t + 1
            });
            let before = crate::thread_policy::note_linked_recheck_hit();
            let out = unsafe { futex_park(&a, &r, pool.at(), u64::MAX, None, &mut p) };
            assert_eq!((out.exit, out.spun, a.load(SeqCst), p.sweeps), (Exit::Job, Some(true), 1, 0));
            assert_eq!(crate::thread_policy::note_linked_recheck_hit(), before + 2);
        }

        #[test]
        fn futex_v2_idle_exit_counts_a_linked_recheck_hit_only_for_a_linked_job() {
            let pool = crate::thread_policy::sysdep_fake::Pool::new(0);
            let linked = crate::thread_policy::sysdep_fake::Pool::new(0);
            pool.set_running(true);
            pool.link_to(Some(&linked));
            let r = Record::new();
            let a = AtomicU32::new(0);

            let before = crate::thread_policy::note_linked_recheck_hit();
            let mut p = Fake::new().poll(|| true);
            let out = unsafe { futex_park(&a, &r, pool.at(), 0, None, &mut p) };
            assert_eq!((out.exit, a.load(SeqCst), p.waits), (Exit::Job, 1, 0));
            assert_eq!(crate::thread_policy::note_linked_recheck_hit(), before + 1);

            linked.push(0, 9);
            a.store(0, SeqCst);
            let before = crate::thread_policy::note_linked_recheck_hit();
            let mut p = Fake::new().poll(|| true);
            let out = unsafe { futex_park(&a, &r, pool.at(), 0, None, &mut p) };
            assert_eq!((out.exit, a.load(SeqCst), p.waits), (Exit::Job, 1, 0));
            assert_eq!(crate::thread_policy::note_linked_recheck_hit(), before + 2);
        }

        #[test]
        fn sysdep_futex_v2_mt_stress() {
            const CHILD: &str = "LARP_TEST_SYSDEP_FUTEX_V2_STRESS";
            if let Ok(arm) = std::env::var(CHILD) {
                let (spin, kmax) = arm.split_once('/').unwrap();
                stress_child(spin == "spin", kmax.parse().unwrap());
                return;
            }
            let began = Instant::now();
            let field = |line: &str, key: &str| -> f64 {
                line.split_whitespace()
                    .find_map(|kv| kv.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
                    .unwrap()
                    .parse()
                    .unwrap()
            };
            let per_item = |line: &str| field(line, "kernel_signals") / field(line, "pushed");
            let ratio = |line: &str| field(line, "kernel_signals") / field(line, "total_wakes");
            let (mut sparse, mut dense, mut wide) = (false, false, false);
            for attempt in 1..=3 {
                let mut lines = vec![];
                for (arm, wide_spin) in [
                    ("spin/8", false),
                    ("control/8", false),
                    ("spin/4", false),
                    ("control/4", false),
                    ("spin/4", true),
                ] {
                    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                    cmd.args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                        .env(CHILD, arm)
                        .env("LARP_SYSDEP_WAIT_MODE", "futex_v2")
                        .env_remove("LARP_JOB_FUTEX")
                        .env_remove("LARP_SYSDEP_EXACT_WAKE")
                        .env_remove("LARP_SYSDEP_LINKED_RECHECK")
                        .env_remove("LARP_SYSDEP_QUEUE_CAP")
                        .env_remove("LARP_SYSDEP_SPIN_CAP_UPDATE")
                        .env_remove("LARP_SYSDEP_SPIN_US_UPDATE")
                        .env_remove("LARP_SYSDEP_SPIN_CAP_RENDER")
                        .env_remove("LARP_SYSDEP_SPIN_US_RENDER")
                        .env_remove("LARP_SYSDEP_SPIN_CAP_LINKED")
                        .env_remove("LARP_SYSDEP_SPIN_US_LINKED");
                    if wide_spin {
                        cmd.env("LARP_SYSDEP_SPIN_CAP_UPDATE", "4")
                            .env("LARP_SYSDEP_SPIN_US_UPDATE", "30");
                    }
                    let out = cmd.output().unwrap();
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    assert!(out.status.success() && stdout.contains("1 passed"), "arm={arm} wide={wide_spin} out={out:?}");
                    let line = stdout.lines().find(|l| l.starts_with("futex_v2_stress ")).unwrap().to_string();
                    println!("{line}");
                    lines.push(line);
                }
                for pair in lines[..4].chunks(2) {
                    println!(
                        "futex_v2_stress burst=1..{} kernel_over_total spin={:.3} control={:.3} kernel_signals_per_item spin={:.3} control={:.3} reduction={:.1}%",
                        field(&pair[0], "kmax"),
                        ratio(&pair[0]),
                        ratio(&pair[1]),
                        per_item(&pair[0]),
                        per_item(&pair[1]),
                        100.0 * (1.0 - per_item(&pair[0]) / per_item(&pair[1]))
                    );
                }
                sparse |= ratio(&lines[2]) < 0.94 && per_item(&lines[2]) <= 0.94 * per_item(&lines[3]);
                dense |= per_item(&lines[0]) <= 0.94 * per_item(&lines[1]);
                wide |= ratio(&lines[4]) < 0.25;
                println!(
                    "futex_v2_stress attempt={attempt} sparse_ok={sparse} dense_ok={dense} wide_ok={wide} wide_ratio={:.3}",
                    ratio(&lines[4])
                );
                if sparse && dense && wide {
                    break;
                }
            }
            println!("futex_v2_stress elapsed_ms={}", began.elapsed().as_millis());
            assert!(sparse, "default (2,20) burst 1..4 failed to trim kernel wakes vs control in 3 attempts");
            assert!(dense, "default (2,20) burst 1..8 failed to trim kernel signals per item in 3 attempts");
            assert!(wide, "wide spin override (4,30) burst 1..4 kernel_over_total stayed at or above 0.25 in 3 attempts");
            assert!(began.elapsed() < Duration::from_secs(10));
        }

        #[repr(C, align(16))]
        struct Item {
            stamp: AtomicU64,
            _pad: u32,
            priority: std::sync::atomic::AtomicU8,
        }

        struct Snapshot {
            user: u64,
            kernel: u64,
            spin_hits: u64,
            spin_misses: u64,
            capped: u64,
            failed: u64,
            late: u64,
        }

        fn snapshot() -> Snapshot {
            let c = &COUNTERS;
            Snapshot {
                user: c.user_wakes.load(SeqCst),
                kernel: c.kernel_wakes.load(SeqCst),
                spin_hits: c.spin_hits.load(SeqCst),
                spin_misses: c.spin_misses.load(SeqCst),
                capped: c.queue_capped.load(SeqCst),
                failed: c.failed_cas.load(SeqCst),
                late: c.timeout_claims.load(SeqCst),
            }
        }

        fn stress_child(spin: bool, kmax: u32) {
            use crate::thread_policy::sysdep_fake::{Crew, Pool};
            use larp_recomp::sync::{recomp_mpmc_priority_pop, recomp_mpmc_priority_push};
            const P0_WORKERS: usize = 8;
            const P1_WORKERS: usize = 5;
            const PRODUCERS: usize = 4;
            const BURSTS: usize = 6250;
            const TOP: i32 = 6;
            const LOST_MS: u64 = 40;
            let rdtsc = || unsafe { core::arch::x86_64::_rdtsc() };
            let (t0, i0) = (rdtsc(), Instant::now());
            std::thread::sleep(Duration::from_millis(30));
            let per_us = (rdtsc() - t0) / (i0.elapsed().as_micros() as u64).max(1);
            assert!(per_us > 0);
            init(true);
            assert!(futex_v2() && active());
            if spin {
                TSC_PER_US.store(per_us, SeqCst);
            }
            super::super::SYSDEP_FUTEX_READY.store(true, SeqCst);

            let p0 = Pool::new(TOP);
            let p1 = Pool::new(TOP);
            p0.set_id(0);
            p1.set_id(1);
            p0.set_running(true);
            p1.set_running(true);
            let c0 = Crew::new(&p0, P0_WORKERS);
            let c1 = Crew::new(&p1, P1_WORKERS);
            let items: Vec<Item> = (0..PRODUCERS * BURSTS * 8)
                .map(|_| Item { stamp: AtomicU64::new(0), _pad: 0, priority: std::sync::atomic::AtomicU8::new(0) })
                .collect();
            let pushed = AtomicU64::new(0);
            let taken = AtomicU64::new(0);
            let lost = AtomicU64::new(0);
            let worst = AtomicU64::new(0);
            let done = AtomicBool::new(false);
            let start = snapshot();
            let mut end = None;
            let began = Instant::now();
            let word = |at: usize| unsafe { &*(at as *const AtomicUsize) };
            std::thread::scope(|scope| {
                let worker = |pool: usize, slot: usize| {
                    let (taken, lost, worst) = (&taken, &lost, &worst);
                    move || {
                        let a = unsafe { &*((slot + 0x10) as *const AtomicU32) };
                        let running = unsafe { &*((pool + 0x20) as *const AtomicU32) };
                        let pop = |p: usize| if p == 0 { 0 } else { recomp_mpmc_priority_pop(p as *const u8) };
                        let take = |job: usize| {
                            let item = unsafe { &*(job as *const Item) };
                            let waited = rdtsc().saturating_sub(item.stamp.load(Relaxed)) / per_us;
                            worst.fetch_max(waited, Relaxed);
                            if waited >= LOST_MS * 1000 {
                                lost.fetch_add(1, Relaxed);
                            }
                            taken.fetch_add(1, SeqCst);
                            for _ in 0..64 {
                                std::hint::spin_loop();
                            }
                        };
                        loop {
                            let job = match pop(pool) {
                                0 => pop(word(pool + 0x30).load(Ordering::Acquire)),
                                job => job,
                            };
                            if job != 0 {
                                take(job);
                                continue;
                            }
                            a.swap(0, SeqCst);
                            let job = pop(pool);
                            if job != 0 {
                                a.store(1, SeqCst);
                                take(job);
                                continue;
                            }
                            super::super::sysdep_worker_wait(slot);
                            if running.load(SeqCst) == 0 {
                                return;
                            }

                        }
                    }
                };
                let workers: Vec<_> = (0..P0_WORKERS)
                    .map(|i| scope.spawn(worker(p0.at(), c0.slot(i))))
                    .chain((0..P1_WORKERS).map(|i| scope.spawn(worker(p1.at(), c1.slot(i)))))
                    .collect();
                let (a0, a1) = (p0.at(), p1.at());
                let done = &done;
                let chaos = scope.spawn(move || {
                    let mut on = false;
                    while !done.load(SeqCst) {
                        on = !on;
                        word(a1 + 0x30).store(if on { a0 } else { 0 }, SeqCst);
                        word(a0 + 0x28).store(if on { a1 } else { 0 }, SeqCst);
                        let until = Instant::now() + Duration::from_micros(300);
                        while Instant::now() < until {
                            std::hint::spin_loop();
                        }
                    }
                });
                let producers: Vec<_> = (0..PRODUCERS)
                    .map(|n| {
                        let (items, pushed) = (&items, &pushed);
                        scope.spawn(move || {
                            let mut x = 0x2545_f491u32 ^ (n as u32 + 1).wrapping_mul(0x9e37_79b9);
                            let mut next = || {
                                x ^= x << 13;
                                x ^= x >> 17;
                                x ^= x << 5;
                                x
                            };
                            let mut cursor = n * BURSTS * 8;
                            for _ in 0..BURSTS {
                                let gap = Instant::now() + Duration::from_micros(u64::from(next() % 41));
                                while Instant::now() < gap {
                                    std::hint::spin_loop();
                                }
                                let pool = a0;
                                let k = 1 + (next() % kmax) as usize;
                                let queues = word(pool + 0x08).load(Relaxed);
                                for _ in 0..k {
                                    let item = &items[cursor];
                                    cursor += 1;
                                    item.priority.store((next() % (TOP as u32 + 1)) as u8, Relaxed);
                                    item.stamp.store(rdtsc(), Relaxed);
                                    pushed.fetch_add(1, SeqCst);
                                    recomp_mpmc_priority_push(queues as *mut u8, item as *const Item as *mut u8);
                                }
                                let ask = (2 * k) as i32;
                                super::super::sysdep_wake_workers(pool, ask);
                                let overflow = word(pool + 0x28).load(Ordering::Acquire);
                                let own = unsafe { ((pool + 0x14) as *const i32).read_volatile() };
                                if overflow != 0 && ask > own {
                                    super::super::sysdep_wake_workers(overflow, ask - own);
                                }
                            }
                        })
                    })
                    .collect();
                for producer in producers {
                    producer.join().unwrap();
                }
                let deadline = Instant::now() + Duration::from_secs(5);
                while taken.load(SeqCst) != pushed.load(SeqCst) {
                    assert!(Instant::now() < deadline, "drain stalled taken={} pushed={}", taken.load(SeqCst), pushed.load(SeqCst));
                    std::thread::yield_now();
                }
                done.store(true, SeqCst);
                chaos.join().unwrap();
                end = Some(snapshot());
                for (pool, n) in [(&p0, P0_WORKERS), (&p1, P1_WORKERS)] {
                    pool.set_running(false);
                    super::super::sysdep_wake_workers(pool.at(), n as i32);
                }
                for worker in workers {
                    worker.join().unwrap();
                }
            });
            let end = end.unwrap();
            let d = |f: fn(&Snapshot) -> u64| f(&end) - f(&start);
            let (user, kernel) = (d(|s| s.user), d(|s| s.kernel));
            let total = user + kernel;
            let (pushed, taken) = (pushed.load(SeqCst), taken.load(SeqCst));
            println!(
                "futex_v2_stress arm={} kmax={kmax} pushed={pushed} taken={taken} total_wakes={total} user_wakes={user} kernel_signals={kernel} \
                 spin_hits={} spin_misses={} queue_capped={} failed_cas={} wait_timeouts={} lost_wakes={} worst_us={} elapsed_ms={}",
                if spin { "spin" } else { "control" },
                d(|s| s.spin_hits),
                d(|s| s.spin_misses),
                d(|s| s.capped),
                d(|s| s.failed),
                d(|s| s.late),
                lost.load(SeqCst),
                worst.load(SeqCst),
                began.elapsed().as_millis()
            );
            assert_eq!(taken, pushed);
            assert_eq!(lost.load(SeqCst), 0, "lost wakes");
            assert_eq!(d(|s| s.late), 0, "wait timeouts on claimed wakes");
            assert!(POOL_SPINNERS.iter().all(|n| n.load(SeqCst) == 0));
            assert!(total > 0);
            if spin {
                assert!(d(|s| s.spin_hits) > 0);
            } else {
                assert_eq!(d(|s| s.spin_hits) + d(|s| s.spin_misses), 0);
            }
        }

        #[test]
        fn empty_wake_gate_is_opt_in_and_counts_each_outcome() {
            use crate::thread_policy::WakeStats;
            for raw in [None, Some(""), Some("0"), Some("off"), Some("true"), Some("typo")] {
                assert!(!super::super::empty_wake_gate_requested(raw), "{raw:?}");
            }
            for raw in [Some("1"), Some(" on "), Some("ON")] {
                assert!(super::super::empty_wake_gate_requested(raw), "{raw:?}");
            }
            let gate = super::super::EmptyWakeGate::new();
            let stats = |awake, woken, suppressed| WakeStats {
                woken,
                awake,
                sleepers: 3,
                published: 0,
                extra: 0,
                failed: 0,
                suppressed,
            };
            assert!(!gate.note(stats(1, 0, 3), 0));
            assert!(!gate.note(stats(0, 2, 0), 1));
            assert!(!gate.note(stats(2, 1, 0), 1));
            assert!(gate.note(stats(2, 1, 0), super::super::EMPTY_WAKE_LOG_SIGNALS));
            assert_eq!(gate.signaled.load(SeqCst), super::super::EMPTY_WAKE_LOG_SIGNALS + 2);
            assert_eq!(gate.suppressed_empty.load(SeqCst), 3);
            assert_eq!(gate.awake0_forced.load(SeqCst), 1);
        }

        #[test]
        fn empty_wake_gate_100k_never_strands_a_dependent_job() {
            use crate::thread_policy::sysdep_fake::{Crew, Pool};
            use crate::thread_policy::{QueueWake, running_pool_drained, wake_exact_gated};
            use larp_recomp::sync::{recomp_mpmc_priority_pop, recomp_mpmc_priority_push};
            const WORKERS: usize = 2;
            const ROUNDS: usize = 100_000;
            const TOP: i32 = 2;
            const LOST_MS: u32 = 2000;

            let pool = Pool::new(TOP);
            pool.set_running(true);
            let crew = Crew::new(&pool, WORKERS);
            let records = [const { Record::new() }; WORKERS];
            for r in &records {
                r.handle.store(create_event() as usize, Relaxed);
                assert!(!r.handle().is_null());
            }
            let jobs = [0u8, 1].map(|kind| Item {
                stamp: AtomicU64::new(kind.into()),
                _pad: 0,
                priority: std::sync::atomic::AtomicU8::new(kind),
            });
            let pushed = AtomicU64::new(0);
            let started = AtomicU64::new(0);
            let finished = [const { AtomicU64::new(0) }; 2];
            let lost = AtomicBool::new(false);
            let spin_until = |ready: &dyn Fn() -> bool| {
                while !ready() && !lost.load(SeqCst) {
                    std::hint::spin_loop();
                }
            };
            let (mut suppressed, mut awake0, mut nonempty) = (0u64, 0u64, 0u64);
            let mut signal_worker = |i: usize| {
                signal(&records[i], crew.awake(i), |handle| unsafe { SetEvent(handle) });
            };
            std::thread::scope(|scope| {
                for (i, r) in records.iter().enumerate() {
                    let (pool, slot) = (pool.at(), crew.slot(i));
                    let (pushed, started, finished) = (&pushed, &started, &finished);
                    let (lost, spin_until) = (&lost, &spin_until);
                    scope.spawn(move || {
                        let a = unsafe { &*((slot + 0x10) as *const AtomicU32) };
                        let pop = || recomp_mpmc_priority_pop(pool as *const u8);
                        let run = |job: usize| {
                            let kind = unsafe { &*(job as *const Item) }.stamp.load(Relaxed);
                            if kind != 0 {
                                finished[1].fetch_add(1, SeqCst);
                                return;
                            }
                            let round = started.fetch_add(1, SeqCst) + 1;
                            spin_until(&|| finished[1].load(SeqCst) == round);
                            finished[0].fetch_add(1, SeqCst);
                            let stay_awake_for_next_push = round % 4 != 3 && round < ROUNDS as u64;
                            if stay_awake_for_next_push {
                                spin_until(&|| pushed.load(SeqCst) > round);
                            }
                        };
                        loop {
                            let job = pop();
                            if job != 0 {
                                run(job);
                                continue;
                            }
                            a.swap(0, SeqCst);
                            let job = pop();
                            if job != 0 {
                                a.store(1, SeqCst);
                                run(job);
                                continue;
                            }
                            if lost.load(SeqCst) || !unsafe { crate::thread_policy::pool_running(pool) } {
                                return;
                            }
                            unsafe {
                                event_park(slot, a, r, |handle, _| {
                                    let rc = WaitForSingleObject(handle, LOST_MS);
                                    if rc != WAIT_OBJECT_0 {
                                        lost.store(true, SeqCst);
                                    }
                                    rc
                                });
                            }
                        }
                    });
                }
                for round in 1..=ROUNDS as u64 {
                    if lost.load(SeqCst) {
                        break;
                    }
                    if round % 4 == 0 {
                        spin_until(&|| (0..WORKERS).all(|i| crew.awake(i).load(SeqCst) == 0));
                    }
                    for (kind, job) in jobs.iter().enumerate() {
                        for _ in 0..(round * 7 + kind as u64 * 13) % 64 {
                            std::hint::spin_loop();
                        }
                        recomp_mpmc_priority_push(pool.queues_base() as *mut u8, job as *const Item as *mut u8);
                        if kind == 0 {
                            pushed.store(round, SeqCst);
                        }
                        let mut consulted = false;
                        let stats = wake_exact_gated(
                            WORKERS,
                            WORKERS as i32,
                            (QueueWake::Off, false),
                            |i| crew.awake(i),
                            &mut signal_worker,
                            |_| unreachable!(),
                            |need, awake| crate::thread_policy::empty_wake_budget(need, awake, || {
                                consulted = true;
                                if round % 4 == 1 && kind == 0 {
                                    spin_until(&|| started.load(SeqCst) == round);
                                }
                                unsafe { running_pool_drained(pool.at()) }
                            }),
                        )
                        .unwrap();
                        assert!(stats.awake != 0 || stats.suppressed == 0);
                        assert!(consulted || stats.suppressed == 0);
                        if consulted && round % 4 == 1 && kind == 0 && !lost.load(SeqCst) {
                            assert_ne!(stats.suppressed, 0);
                        }
                        suppressed += u64::from(stats.suppressed);
                        awake0 += u64::from(stats.awake == 0);
                        nonempty += u64::from(consulted && stats.suppressed == 0);
                    }
                    spin_until(&|| finished.iter().all(|count| count.load(SeqCst) == round));
                }
                pool.set_running(false);
                std::sync::atomic::fence(SeqCst);
                for i in 0..WORKERS {
                    if crew.awake(i).compare_exchange(0, 1, SeqCst, Relaxed).is_ok() {
                        signal_worker(i);
                    }
                }
            });
            println!("empty_wake_gate_100k suppressed={suppressed} awake0={awake0} consulted_nonempty={nonempty}");
            assert!(!lost.load(SeqCst), "a sleeper never received its wake");
            assert_eq!(finished.map(|count| count.into_inner()), [ROUNDS as u64; 2]);
            assert!(suppressed > 0 && awake0 > 0 && nonempty > 0);
            for r in &records {
                unsafe { CloseHandle(r.handle()) };
            }
        }

        #[test]
        fn ready_wake_cap_budgets_before_claims_and_counts_only_reductions() {
            use crate::thread_policy::{QueueWake, sysdep_fake::Pool, wake_exact_gated};
            let cap = super::super::ReadyWakeCap::new();
            let pool = Pool::new(2);
            let linked = Pool::new(3);
            pool.set_running(true);
            let scan = |awake: usize, ask, policy, contest| {
                let slots = [const { AtomicU32::new(0) }; 8];
                for slot in &slots[..awake] {
                    slot.store(1, SeqCst);
                }
                wake_exact_gated(
                    slots.len(),
                    ask,
                    (policy, false),
                    |i| &slots[i],
                    |_| {},
                    |limit| unsafe { crate::thread_policy::published_prefix(pool.at(), limit) },
                    |need, active| {
                        if contest {
                            // Another submitter claimed our first sleeper and
                            // that worker already took the preceding job.
                            slots[awake].store(1, SeqCst);
                            assert_eq!(pool.pop(0), Some(99));
                        }
                        unsafe { cap.budget(pool.at(), need, active) }
                    },
                ).unwrap()
            };
            let off = QueueWake::Off;
            assert_eq!(scan(0, 8, off, false).woken, 8);
            assert_eq!(scan(1, 8, off, false).suppressed, 7);
            assert_eq!(scan(0, 0, off, false).woken, 0);
            let hole = pool.reserve(2);
            assert_eq!(scan(0, 8, off, false).woken, 1);
            assert_eq!(scan(1, 8, off, false).woken, 1);
            assert_eq!(scan(0, 0, off, false).woken, 1);
            pool.publish(2, hole, 1);
            pool.push(0, 99);
            let contested = scan(1, 8, off, true);
            assert_eq!((contested.woken, contested.failed), (1, 1));
            pool.link_to(Some(&linked));
            linked.push(3, 2);
            linked.push(0, 3);
            assert_eq!(scan(0, 8, off, false).woken, 3);
            assert_eq!(cap.capped_delta.load(SeqCst), 7 + 7 + 6 + 6 + 5);
            assert_eq!(cap.suppressed_to_zero.load(SeqCst), 1);
            assert_eq!(cap.awake0_forced.load(SeqCst), 2);
            assert_eq!(cap.fallback_invalid.load(SeqCst), 0);

            pool.link_to(None);
            pool.push(2, 2);
            pool.push(2, 3);
            for (policy, expected) in [(QueueWake::One, 1), (QueueWake::Cap2, 2), (QueueWake::Exact, 3)] {
                for awake in [0, 1] {
                    let stats = scan(awake, awake as i32, policy, false);
                    assert_eq!((stats.woken, stats.extra), (expected, expected));
                }
            }
            pool.set_running(false);
            assert_eq!(scan(1, 8, off, false).woken, 7);
            assert!(!cap.note(super::super::EMPTY_WAKE_LOG_SIGNALS - 1));
            assert!(cap.note(2));
            assert!(!cap.note(0));
            assert_eq!(cap.scans.load(SeqCst), 3);
            assert_eq!(cap.signaled.load(SeqCst), super::super::EMPTY_WAKE_LOG_SIGNALS + 1);
        }

        #[test]
        fn ready_wake_cap_invalid_metadata_keeps_legacy_budget() {
            use crate::thread_policy::sysdep_fake::{Pool, QUEUE_SLOTS};
            let cap = super::super::ReadyWakeCap::new();
            let pool = Pool::new(0);
            let linked = Pool::new(0);
            pool.set_running(true);
            let check = |count| {
                assert_eq!(unsafe { cap.budget(pool.at(), 7, 1) }, 7);
                assert_eq!(cap.fallback_invalid.load(SeqCst), count);
                assert_eq!(cap.capped_delta.load(SeqCst), 0);
                assert_eq!(cap.suppressed_to_zero.load(SeqCst), 0);
            };
            pool.set_top(-1);
            check(1);
            pool.set_top(64);
            check(2);
            pool.set_top(0);
            pool.link_to(Some(&linked));
            unsafe { (linked.queues_base() as *mut u32).write(QUEUE_SLOTS + 1) };
            check(3);
            linked.clear_queues();
            check(4);
            pool.clear_queues();
            check(5);
        }

        #[test]
        fn ready_wake_cap_100k_singletons_and_100k_concurrent_jobs() {
            use super::super::{READY_WAKE_CAP as cap, sysdep_wake_workers};
            use crate::thread_policy::sysdep_fake::{Crew, Pool};
            use larp_recomp::sync::{recomp_mpmc_priority_pop, recomp_mpmc_priority_push};

            // Isolate process-global event registration and startup flags.
            const CHILD: &str = "LARP_TEST_READY_WAKE_CAP";
            if std::env::var_os(CHILD).is_none() {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                    .env(CHILD, "1")
                    .env("LARP_SYSDEP_READY_WAKE_CAP", " On ")
                    .env("LARP_SYSDEP_EMPTY_WAKE_GATE", "1")
                    .env("LARP_SYSDEP_WAIT_MODE", "event")
                    .env_remove("LARP_SYSDEP_QUEUE_WAKE")
                    .env_remove("LARP_JOB_FUTEX")
                    .env_remove("LARP_SYSDEP_LINKED_RECHECK")
                    .env_remove("LARP_SYSDEP_EXACT_WAKE")
                    .status().unwrap();
                assert!(status.success());
                return;
            }
            init(true);
            super::super::SYSDEP_FUTEX_READY.store(true, SeqCst);
            const N: usize = 8;
            const JOBS: usize = 100_000;
            const PRODUCERS: usize = 4;
            let pool = Pool::new(3);
            pool.set_running(true);
            let crew = Crew::new(&pool, N);
            let (base, queues) = (pool.at(), pool.queues_base());

            // A single queued job still wakes all slots with just the empty
            // gate, and on a different pool even after the cap starts.
            super::super::start_empty_wake_gate();
            assert!(super::super::EMPTY_WAKE_GATE.enabled.load(SeqCst));
            pool.push(0, 1);
            let control = || {
                for i in 0..N {
                    crew.awake(i).store(0, SeqCst);
                }
                sysdep_wake_workers(base, N as i32);
                assert!((0..N).all(|i| crew.awake(i).load(SeqCst) == 1));
                assert_eq!(cap.scans.load(SeqCst), 0);
            };
            assert!(!cap.enabled.load(SeqCst));
            control();
            super::super::start_ready_wake_cap();
            assert!(cap.enabled.load(SeqCst));
            pool.set_id(1);
            control();
            pool.set_id(0);
            assert_eq!(pool.pop(0), Some(1));
            let items: Vec<_> = (0..2 * JOBS)
                .map(|i| Item {
                    stamp: AtomicU64::new(0),
                    _pad: 0,
                    priority: std::sync::atomic::AtomicU8::new((i % 4) as u8),
                })
                .collect();
            let push = |item: &Item| {
                recomp_mpmc_priority_push(queues as *mut u8, item as *const Item as *mut u8);
                sysdep_wake_workers(base, N as i32);
            };
            let completed = AtomicUsize::new(0);
            let parked = AtomicUsize::new(0);
            let timeouts = AtomicUsize::new(0);
            let stop = AtomicBool::new(false);
            let wait_for = |count| {
                while completed.load(SeqCst) != count || parked.load(SeqCst) != N {
                    std::hint::spin_loop();
                }
            };
            std::thread::scope(|scope| {
                for i in 0..N {
                    let (slot, a) = (crew.slot(i), crew.awake(i));
                    let r = lookup(&RECORDS, slot, true).unwrap();
                    let (completed, parked, timeouts, stop) = (&completed, &parked, &timeouts, &stop);
                    scope.spawn(move || {
                        let pop = || recomp_mpmc_priority_pop(base as *const u8);
                        while !stop.load(SeqCst) {
                            let mut job = pop();
                            if job == 0 {
                                a.swap(0, SeqCst);
                                job = pop();
                                if job == 0 {
                                    // No short timeout polling to rescue a missed claim.
                                    unsafe {
                                        event_park(slot, a, r, |handle, _| {
                                            parked.fetch_add(1, SeqCst);
                                            let rc = WaitForSingleObject(handle, 10_000);
                                            parked.fetch_sub(1, SeqCst);
                                            if rc != WAIT_OBJECT_0 {
                                                timeouts.fetch_add(1, SeqCst);
                                            }
                                            rc
                                        });
                                    }
                                    continue;
                                }
                                a.store(1, SeqCst);
                            }
                            let item = unsafe { &*(job as *const Item) };
                            item.stamp.fetch_add(1, SeqCst);
                            completed.fetch_add(1, SeqCst);
                        }
                    });
                }
                for (i, item) in items[..JOBS].iter().enumerate() {
                    wait_for(i);
                    push(item);
                }
                wait_for(JOBS);
                let single = (cap.signaled.load(SeqCst), cap.capped_delta.load(SeqCst));
                std::thread::scope(|producers| {
                    for batch in items[JOBS..].chunks_exact(JOBS / PRODUCERS) {
                        producers.spawn(|| batch.iter().for_each(push));
                    }
                });
                wait_for(2 * JOBS);
                let scans = cap.scans.load(SeqCst);
                stop.store(true, SeqCst);
                pool.set_running(false);
                sysdep_wake_workers(base, N as i32);
                assert_eq!(single, (JOBS as u64, 7 * JOBS as u64));
                assert_eq!(scans, 2 * JOBS as u64);
                println!(
                    "ready_wake_cap single={JOBS} signals={} delta={} concurrent={JOBS} scans={scans}",
                    single.0, single.1,
                );
            });
            let lost = items.iter().filter(|i| i.stamp.load(SeqCst) != 1).count();
            println!(
                "ready_wake_cap completed={} missing_or_duplicate={lost} timeouts={}",
                completed.load(SeqCst),
                timeouts.load(SeqCst),
            );
            assert_eq!(lost, 0);
            assert_eq!(timeouts.load(SeqCst), 0);
            assert_eq!(SIGNAL_ERRORS.load(SeqCst), 0);
        }

        #[test]
        fn fallback_handles_large_pools_and_minimum_ask() {
            for event in [true, false] {
                let words = [const { AtomicU32::new(0) }; 65];
                words[0].store(1, SeqCst);
                let mut calls = vec![];
                for ask in [i32::MIN, 3] {
                    super::super::fallback_wake(65, ask, event, |i| &words[i], |i| calls.push(i));
                }
                assert_eq!(calls, [1, 2]);
            }
        }
    }
}

struct WakeCounters {
    published: AtomicU64,
    extras: AtomicU64,
    failed: AtomicU64,
    signals: AtomicU64,
}

fn note_wake_counts(stats: crate::thread_policy::WakeStats, signals: u64) {
    static COUNTERS: WakeCounters = WakeCounters {
        published: AtomicU64::new(0),
        extras: AtomicU64::new(0),
        failed: AtomicU64::new(0),
        signals: AtomicU64::new(0),
    };
    use Ordering::Relaxed;
    let c = &COUNTERS;
    if stats.published != 0 {
        c.published.fetch_add(stats.published as u64, Relaxed);
    }
    if stats.extra != 0 {
        c.extras.fetch_add(stats.extra.into(), Relaxed);
    }
    if stats.failed != 0 {
        c.failed.fetch_add(stats.failed.into(), Relaxed);
    }
    if signals != 0 {
        let total = c.signals.fetch_add(signals, Relaxed) + signals;
        if (total - signals) / 4096 != total / 4096 {
            tracing::info!(
                signals = total,
                published = c.published.load(Relaxed),
                extras = c.extras.load(Relaxed),
                failed_cas = c.failed.load(Relaxed),
                "SysDependency exact wakes on pool 0"
            );
        }
    }
}

struct EmptyWakeGate {
    enabled: AtomicBool,
    signaled: AtomicU64,
    suppressed_empty: AtomicU64,
    awake0_forced: AtomicU64,
}

static EMPTY_WAKE_GATE: EmptyWakeGate = EmptyWakeGate::new();
const EMPTY_WAKE_LOG_SIGNALS: u64 = 1 << 19;

impl EmptyWakeGate {
    const fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            signaled: AtomicU64::new(0),
            suppressed_empty: AtomicU64::new(0),
            awake0_forced: AtomicU64::new(0),
        }
    }

    fn note(&self, stats: crate::thread_policy::WakeStats, signals: u64) -> bool {
        use Ordering::Relaxed;
        if stats.suppressed != 0 {
            self.suppressed_empty.fetch_add(stats.suppressed.into(), Relaxed);
        }
        if stats.awake == 0 && stats.woken != 0 {
            self.awake0_forced.fetch_add(1, Relaxed);
        }
        if signals == 0 {
            return false;
        }
        let before = self.signaled.fetch_add(signals, Relaxed);
        before / EMPTY_WAKE_LOG_SIGNALS != (before + signals) / EMPTY_WAKE_LOG_SIGNALS
    }

    fn log(&self, when: &str) {
        use Ordering::Relaxed;
        tracing::info!(
            "empty_wake_gate: enabled={} signaled={} suppressed_empty={} awake0_forced={} at={when}",
            self.enabled.load(Relaxed),
            self.signaled.load(Relaxed),
            self.suppressed_empty.load(Relaxed),
            self.awake0_forced.load(Relaxed)
        );
    }
}

fn empty_wake_gate_requested(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| {
        let value = value.trim();
        value == "1" || value.eq_ignore_ascii_case("on")
    })
}

fn exact_event_mode() -> bool {
    job_futex_enabled()
        && worker_events::active()
        && !worker_events::futex_v2()
        && crate::thread_policy::exact_wake_enabled()
}

pub(crate) fn start_empty_wake_gate() {
    let requested =
        empty_wake_gate_requested(std::env::var("LARP_SYSDEP_EMPTY_WAKE_GATE").ok().as_deref());
    let event_mode = exact_event_mode();
    let enabled = requested && event_mode;
    EMPTY_WAKE_GATE.enabled.store(enabled, Ordering::Release);
    tracing::info!("empty_wake_gate: enabled={enabled} requested={requested} event_mode={event_mode} pool=0");
    if enabled {
        larp_hle::modules::lifecycle::log_at_exit(|| EMPTY_WAKE_GATE.log("exit"));
    }
}

struct ReadyWakeCap {
    enabled: AtomicBool,
    scans: AtomicU64,
    signaled: AtomicU64,
    capped_delta: AtomicU64,
    suppressed_to_zero: AtomicU64,
    fallback_invalid: AtomicU64,
    awake0_forced: AtomicU64,
}

static READY_WAKE_CAP: ReadyWakeCap = ReadyWakeCap::new();

impl ReadyWakeCap {
    const fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            scans: AtomicU64::new(0),
            signaled: AtomicU64::new(0),
            capped_delta: AtomicU64::new(0),
            suppressed_to_zero: AtomicU64::new(0),
            fallback_invalid: AtomicU64::new(0),
            awake0_forced: AtomicU64::new(0),
        }
    }

    // Called after the slot scan, before any claims. An awake worker might
    // be blocked inside a payload, so never subtract it from queued work.
    unsafe fn budget(&self, pool: usize, need: usize, awake: usize) -> usize {
        use crate::thread_policy::{pool_running, queued_depth};
        use Ordering::Relaxed;
        std::sync::atomic::fence(Ordering::SeqCst);
        if !unsafe { pool_running(pool) } {
            return need;
        }
        let depth = unsafe { queued_depth(pool, need.max(1)) };
        if depth == usize::MAX {
            self.fallback_invalid.fetch_add(1, Relaxed);
            return need;
        }
        if awake == 0 {
            if depth == 0 {
                // Match the empty gate: no awake witness, keep the whole ask.
                if need > 0 {
                    self.awake0_forced.fetch_add(1, Relaxed);
                }
                return need;
            }
            if need == 0 {
                self.awake0_forced.fetch_add(1, Relaxed);
                return 1;
            }
        }
        let effective = need.min(depth);
        if effective < need {
            self.capped_delta.fetch_add((need - effective) as u64, Relaxed);
            if effective == 0 {
                self.suppressed_to_zero.fetch_add(1, Relaxed);
            }
        }
        effective
    }

    fn note(&self, signals: u64) -> bool {
        use Ordering::Relaxed;
        self.scans.fetch_add(1, Relaxed);
        if signals == 0 {
            return false;
        }
        let before = self.signaled.fetch_add(signals, Relaxed);
        before / EMPTY_WAKE_LOG_SIGNALS != (before + signals) / EMPTY_WAKE_LOG_SIGNALS
    }

    fn log(&self, when: &str) {
        use Ordering::Relaxed;
        tracing::info!(
            "ready_wake_cap: enabled={} scans={} signaled={} capped_delta={} suppressed_to_zero={} fallback_invalid={} awake0_forced={} at={when}",
            self.enabled.load(Relaxed),
            self.scans.load(Relaxed),
            self.signaled.load(Relaxed),
            self.capped_delta.load(Relaxed),
            self.suppressed_to_zero.load(Relaxed),
            self.fallback_invalid.load(Relaxed),
            self.awake0_forced.load(Relaxed),
        );
    }
}

pub(crate) fn start_ready_wake_cap() {
    let requested =
        empty_wake_gate_requested(std::env::var("LARP_SYSDEP_READY_WAKE_CAP").ok().as_deref());
    let event_mode = exact_event_mode();
    let enabled = requested && event_mode;
    READY_WAKE_CAP.enabled.store(enabled, Ordering::Release);
    tracing::info!("ready_wake_cap: enabled={enabled} requested={requested} event_mode={event_mode} pool=0");
    if enabled {
        larp_hle::modules::lifecycle::log_at_exit(|| READY_WAKE_CAP.log("exit"));
    }
}

/// Wake only slots successfully claimed with the remaining wake budget.
pub(crate) extern "system" fn sysdep_wake_workers(pool: usize, count: i32) {
    if !job_futex_enabled() || !SYSDEP_FUTEX_READY.load(Ordering::Acquire) || pool == 0 {
        let orig: extern "system" fn(usize, i32) =
            unsafe { std::mem::transmute(ORIG_SYSDEP_WAKE.load(Ordering::Acquire)) };
        orig(pool, count);
        return;
    }
    // SAFETY: `pool` is the engine's `SysDependency` worker pool struct.
    unsafe {
        let n = ((pool + 0x14) as *const u32).read() as usize;
        if n == 0 {
            return;
        }
        let slots = (pool as *const usize).read();
        if slots == 0 {
            return;
        }
        let slot = |i: usize| slots + i * 0x40;
        let word = |i| &*((slot(i) + 0x10) as *const AtomicU32);
        if worker_events::futex_v2()
            && crate::thread_policy::exact_wake_enabled()
            && n <= 64
            && let Some(out) = worker_events::wake_pool_v2(pool, n, count, slot, word)
        {
            crate::worker_poll::note_wake(pool, out.stats.woken, out.kernel.into());
            return;
        }
        if crate::thread_policy::exact_wake_enabled() && n <= 64 {
            use crate::thread_policy::{self, QueueWake};
            let policy = thread_policy::queue_wake();
            let traced = crate::tupdate_trace::active();
            let gate = EMPTY_WAKE_GATE.enabled.load(Ordering::Relaxed);
            let cap = READY_WAKE_CAP.enabled.load(Ordering::Relaxed);
            let pool0 = (cap || gate || traced || policy != QueueWake::Off)
                && ((pool + 0x10) as *const u32).read_unaligned() == 0;
            let gate = gate && pool0;
            let cap = cap && pool0;
            let main = pool0 && (traced || policy != QueueWake::Off);
            let mut signals = 0;
            if let Some(stats) = thread_policy::wake_exact_gated(
                n,
                count,
                (if main { policy } else { QueueWake::Off }, traced && main),
                word,
                |i| signals += u64::from(worker_events::notify_claim(slot(i), word(i))),
                |limit| thread_policy::published_prefix(pool, limit),
                |need, awake| {
                    if cap {
                        // One depth scan also covers the empty-only gate.
                        READY_WAKE_CAP.budget(pool, need, awake)
                    } else {
                        thread_policy::empty_wake_budget(need, awake, || {
                            gate && thread_policy::running_pool_drained(pool)
                        })
                    }
                },
            ) {
                crate::worker_poll::note_wake(pool, stats.woken, signals);
                if cap && READY_WAKE_CAP.note(signals) {
                    READY_WAKE_CAP.log("periodic");
                }
                if gate && EMPTY_WAKE_GATE.note(stats, signals) {
                    EMPTY_WAKE_GATE.log("periodic");
                }
                if main && stats.sleepers > 0 {
                    note_wake_counts(stats, signals);
                    if traced {
                        let weight =
                            (&*((pool + 0x1c) as *const AtomicU32)).load(Ordering::Relaxed);
                        crate::tupdate_trace::note_wake(
                            0,
                            count,
                            stats.awake,
                            stats.sleepers,
                            weight,
                            stats.published != 0,
                            stats.woken,
                        );
                    }
                }
                return;
            }
        }
        let (mut claims, mut signals) = (0, 0);
        fallback_wake(n, count, worker_events::active(), word, |i| {
            claims += 1;
            signals += u64::from(worker_events::notify_claim(slot(i), word(i)));
        });
        crate::worker_poll::note_wake(pool, claims, signals);
    }
}

fn fallback_wake<'a>(
    n: usize,
    ask: i32,
    event: bool,
    word: impl Fn(usize) -> &'a AtomicU32,
    mut notify: impl FnMut(usize),
) {
    let mut need = i64::from(ask).min(n as i64);
    std::sync::atomic::fence(Ordering::SeqCst);
    for i in 0..n {
        need -= i64::from(word(i).load(if event {
            Ordering::SeqCst
        } else {
            Ordering::Acquire
        }));
    }
    for i in 0..n {
        if need <= 0 {
            break;
        }
        let a = word(i);
        if a.load(if event {
            Ordering::SeqCst
        } else {
            Ordering::Relaxed
        }) == 0
            && a.compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
        {
            notify(i);
            need -= 1;
        }
    }
}

/// Replaces `0x221c3b9: mov rcx, [rsi+0x18]; call 0x1784d0` (`WaitForSingleObject`)
/// in `SysDependency` worker sleep with a phase-aware spin followed by a bounded park.
pub(crate) extern "system" fn sysdep_worker_wait(slot: usize) {
    if !job_futex_enabled() {
        let base = SYSDEP_BASE.load(Ordering::Relaxed);
        unsafe {
            let ev = ((slot + 0x18) as *const usize).read();
            let wait_fn: extern "system" fn(usize) = std::mem::transmute(base + 0x17_84D0);
            wait_fn(ev);
        }
        return;
    }
    unsafe {
        let awake = &*((slot + 0x10) as *const std::sync::atomic::AtomicU32);
        if worker_events::futex_v2() {
            if awake.load(Ordering::SeqCst) != 0 || worker_events::park_v2(slot, awake) {
                return;
            }
        }
        if worker_events::park_if_registered(slot, awake) {
            return;
        }
        // Only address-mode fallback has an optional spin budget.
        for _ in 0..crate::thread_policy::sysdep_spin_iters() {
            if awake.load(Ordering::Acquire) != 0 {
                return;
            }
            std::hint::spin_loop();
        }
        if crate::thread_policy::linked_recheck_enabled() && crate::thread_policy::linked_job_waiting(slot) {
            awake.store(1, Ordering::SeqCst);
            crate::thread_policy::note_linked_recheck_hit();
            return;
        }
        let zero: u32 = 0;
        let _ = WaitOnAddress(
            (awake as *const std::sync::atomic::AtomicU32).cast(),
            (&zero as *const u32).cast(),
            4,
            SYSDEP_WAIT_TIMEOUT_MS,
        );
    }
}

pub(crate) extern "system" fn profiled_sysdep_wait(slot: usize) {
    crate::tupdate_trace::park(slot, || sysdep_worker_wait(slot));
}

/// `frame_game_state_ingame_tick_q` as it was.
pub(crate) static INGAME_TICK: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_game_state_ingame_tick_q(state)`: runs between Reflex's
/// pre-tick sleep + `SimulationStart` and `tick_end` (`SimulationEnd` closes
/// early at `frameheap_flip` before RAGE's `T_render` wait; `tick_end` only
/// emits `SimulationEnd` on non-flip ticks via `SIM_OPEN`).
pub(crate) extern "system" fn ingame_ticking(state: usize) -> usize {
    // SAFETY: the function as it was; its caller passes the state alone.
    let original: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(INGAME_TICK.load(Ordering::Acquire)) };
    larp_hle::reflex::tick_begin();
    let result = original(state);
    larp_hle::reflex::tick_end();
    result
}

/// `frame_post_frame_token` as it was.
pub(crate) static POST_FRAME_TOKEN: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_post_frame_token(token)`, which the render thread
/// calls as it begins a frame: the frame takes its number
/// (`larp_gpu::reflex`), a change of upscaler not yet taken asks for the
/// title's frame reset (`larp_gpu::dlss` `render_frame_begins`), then
/// the function, which posts the item the submit thread runs.
pub(crate) extern "system" fn frame_token_posting(token: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(POST_FRAME_TOKEN.load(Ordering::Acquire)) };
    larp_hle::reflex::frame_posted(token);
    larp_hle::dlss::render_frame_begins(token);
    original(token)
}

/// Detours the title's in-game tick and its render thread's posting of a
/// frame's token item in the image at `base`, if it is a build we have them
/// for: the driver's low latency mode then decides when a frame's
/// simulation starts, the frame's number goes with it to its present, and
/// the render thread's frame begin is where the upscaler asks for a frame reset
/// (the third place, the frame heaps' flip, is a heap event's hook). Call
/// before the title runs.
pub(crate) extern "system" fn profiled_ingame_tick(state: usize) -> usize {
    crate::tupdate_trace::tick(|| ingame_ticking(state))
}

/// The two functions that bind a global block's shared table, as they
/// were; where the title's byte per block is and how many blocks there are;
/// the lock one thread holds while a block's table is rewritten; first
/// binds that took the lock, and those of them that found another thread
/// holding it.
pub(crate) static GLOBAL_TABLE_BINDS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
pub(crate) static GLOBAL_TABLE_WRITTEN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[repr(align(64))]
struct AlignedMutex(std::sync::Mutex<()>);
static GLOBAL_TABLE_SHARDS: [AlignedMutex; 64] =
    [const { AlignedMutex(std::sync::Mutex::new(())) }; 64];
static GLOBAL_TABLE_COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
thread_local! {
    /// This thread is inside a bind that holds the lock (a block's setter
    /// may bind another block).
    static GLOBAL_TABLE_INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Bitmask of `GLOBAL_TABLE_SHARDS` currently held by this thread (prevents reentrant deadlock).
    static HELD_GLOBAL_SHARDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn lock_shard_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let parse_opt = |name: &str| -> Option<bool> {
            let v = std::env::var(name).ok()?;
            match v.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "off" | "no" => Some(false),
                "1" | "true" | "on" | "yes" => Some(true),
                _ => None,
            }
        };
        let on = parse_opt("LARP_LOCK_SHARD").or_else(|| parse_opt("W5-LOCK-SHARD")).unwrap_or(true);
        if on {
            tracing::info!("global tables: 64-way sharded bind lock enabled (LARP_LOCK_SHARD=1)");
        }
        on
    })
}

struct ShardMaskGuard {
    bit: u64,
}

impl Drop for ShardMaskGuard {
    fn drop(&mut self) {
        let _ = HELD_GLOBAL_SHARDS.try_with(|m| m.set(m.get() & !self.bit));
    }
}

struct InsideGuard {
    entered: bool,
}

impl Drop for InsideGuard {
    fn drop(&mut self) {
        if self.entered {
            GLOBAL_TABLE_INSIDE.set(false);
        }
    }
}

#[inline]
fn global_block_written(index: usize) -> bool {
    let ok = index < GLOBAL_TABLE_WRITTEN[1].load(Ordering::Relaxed)
        // SAFETY: the title's array of a byte per block, in its image.
        && unsafe { ((GLOBAL_TABLE_WRITTEN[0].load(Ordering::Relaxed) + index) as *const u8).read_volatile() } & 1 != 0;
    if ok {
        std::sync::atomic::fence(Ordering::Acquire);
    }
    ok
}

fn acquire_global_shard(
    shard: usize,
    index: usize,
    count_contention: bool,
) -> std::sync::MutexGuard<'static, ()> {
    let lock = &GLOBAL_TABLE_SHARDS[shard].0;
    match lock.try_lock() {
        Ok(held) => held,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            if count_contention {
                let waited = GLOBAL_TABLE_COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
                if waited.is_power_of_two() {
                    tracing::debug!(
                        "global tables: a frame's first bind found another thread in block {index} {waited} times so far, of {} \
                         first binds",
                        GLOBAL_TABLE_COUNTS[0].load(Ordering::Relaxed) + 1
                    );
                }
            }
            lock.lock().unwrap_or_else(|e| e.into_inner())
        }
    }
}

/// In place of `desc_global_table_bind_gfx_q(context, block)` and
/// `desc_global_table_bind_compute_q(context, block)`: the function, with
/// one thread at a time in it while the block's byte says its table is not
/// written this frame. The first thread rewrites the table and sets the
/// byte; the others wait, find the byte set and bind the address alone, so
/// no thread rewrites a table that another already records draws from
/// (`larp_game::hooks::GlobalTables`). A bind that finds the byte set
/// takes no lock: the byte is set after the last entry is written.
///
/// The title takes no lock here: two threads that find the byte clear both
/// rewrite the table, and a rewrite first writes the entry of the render
/// slot's state as the null view and then puts a view of a fresh copy
/// there. The console's card reads the entries when the lists run, after
/// every rewrite; the layer reads them as each draw is recorded
/// (`larp_gpu` `table_lists`), where a draw on one thread met another
/// thread's rewrite and read that entry as null for one frame.
fn global_table_bound_with_mode(
    sharded: bool,
    index: usize,
    context: u64,
    block: u64,
    original: extern "system" fn(u64, u64) -> u64,
) -> u64 {
    // Only shard when the build's block table has <= 64 blocks (retail Scarlett has 62)
    // and `index < 64`, guaranteeing a strict 1:1 block-to-shard bijection with zero
    // aliasing and deadlock-free blocking locks across acyclic nested block setters.
    let block_count = GLOBAL_TABLE_WRITTEN[1].load(Ordering::Relaxed);
    if !sharded || block_count > 64 || index >= 64 {
        let written = index < GLOBAL_TABLE_WRITTEN[1].load(Ordering::Relaxed)
            // SAFETY: the title's array of a byte per block, in its image.
            && unsafe { ((GLOBAL_TABLE_WRITTEN[0].load(Ordering::Relaxed) + index) as *const u8).read_volatile() } & 1 != 0;
        if written || GLOBAL_TABLE_INSIDE.get() {
            return original(context, block);
        }
        let held = match GLOBAL_TABLE_LOCK.try_lock() {
            Ok(held) => held,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let waited = GLOBAL_TABLE_COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
                if waited.is_power_of_two() {
                    tracing::debug!(
                        "global tables: a frame's first bind found another thread in one {waited} times so far, of {} \
                         first binds",
                        GLOBAL_TABLE_COUNTS[0].load(Ordering::Relaxed) + 1
                    );
                }
                GLOBAL_TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
            }
        };
        GLOBAL_TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        let drained = larp_hle::thin_drain();
        let _inside = InsideGuard { entered: true };
        GLOBAL_TABLE_INSIDE.set(true);
        let rewriting = larp_hle::tablefill::rewriting();
        let result = original(context, block);
        drop(rewriting);
        drop(_inside);
        drop(drained);
        drop(held);
        return result;
    }

    if global_block_written(index) {
        return original(context, block);
    }
    let shard = index & 63;
    let bit = 1u64 << shard;
    let held_mask = HELD_GLOBAL_SHARDS.get();
    if held_mask & bit != 0 {
        return original(context, block);
    }
    let held = acquire_global_shard(shard, index, true);
    if global_block_written(index) {
        drop(held);
        return original(context, block);
    }
    GLOBAL_TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    HELD_GLOBAL_SHARDS.set(held_mask | bit);
    let _mask_guard = ShardMaskGuard { bit };
    let rewriting = larp_hle::tablefill::rewriting();
    let result = original(context, block);
    drop(rewriting);
    drop(_mask_guard);
    drop(held);
    result
}

fn global_table_bound<const N: usize>(context: u64, block: u64) -> u64 {
    // SAFETY: the function as it was, two integer arguments.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(GLOBAL_TABLE_BINDS[N].load(Ordering::Acquire)) };
    let index = block as u32 as usize;
    let sharded = lock_shard_enabled() && !larp_hle::thin_on();
    global_table_bound_with_mode(sharded, index, context, block, original)
}

pub(crate) extern "system" fn global_table_bound_gfx(context: u64, block: u64) -> u64 {
    global_table_bound::<0>(context, block)
}

pub(crate) extern "system" fn global_table_bound_compute(context: u64, block: u64) -> u64 {
    global_table_bound::<1>(context, block)
}

/// The two fill functions as they were (graphics, async compute).
pub(crate) static TABLE_FILLS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// In place of a descriptor table fill `fn(binding block, layout, table)`:
/// the function fills the table, then the layer is told the table and its
/// layout, for the bind that follows on this thread
/// (`larp_gpu::tablefill`).
fn table_filled<const N: usize>(block: u64, layout: u64, table: u64) -> u64 {
    // SAFETY: the function as it was, three integer arguments; it returns
    // nothing, and `rax` is passed back as it comes.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TABLE_FILLS[N].load(Ordering::Acquire)) };
    let result = if crate::pc_binds::filled(N == 1, block, layout, table) { 0 } else { original(block, layout, table) };
    larp_hle::tablefill::filled(table, layout);
    result
}

pub(crate) extern "system" fn table_filled_gfx(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<0>(block, layout, table)
}

pub(crate) extern "system" fn table_filled_compute(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<1>(block, layout, table)
}

/// The title's functions as they were, for the write-combined heap's
/// detours below.
#[cfg(feature = "diagnostics")]
pub(crate) static RING_LOCK: AtomicUsize = AtomicUsize::new(0);
pub(crate) static TEX_UNLOCK: AtomicUsize = AtomicUsize::new(0);
pub(crate) static RELEASE_PARTS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static RING_FILL: AtomicUsize = AtomicUsize::new(0);
pub(crate) static BUFFER_RELEASE: AtomicUsize = AtomicUsize::new(0);
/// The functions that make rings whose members are taken, as they were.
pub(crate) static TAKEN_RINGS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
/// The functions that make rings whose members are buffer objects, as they
/// were.
pub(crate) static OBJECT_RINGS: [AtomicUsize; 1] = [const { AtomicUsize::new(0) }; 1];
/// The open-lock diagnostic's rings: where their globals are, and their
/// offsets in the image (their names).
#[cfg(feature = "diagnostics")]
static WATCHED_RINGS: [(AtomicUsize, AtomicUsize); 2] = [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 2];

/// A title buffer's fields the write-combined heap's events need, as
/// `larp_game::hooks::WcHeapWrites` lays them out, and its bind flags
/// (+0xE, two bytes) for the diagnostics.
///
/// # Safety
/// `resource` is a resource object the title passed to one of its
/// functions, alive for the call.
pub(crate) unsafe fn resource_at(resource: *const u8) -> larp_hle::wcheap::Resource {
    // SAFETY: by the contract, the object's header.
    unsafe {
        let count = resource.add(8).cast::<u32>().read_unaligned() as usize;
        let stride = (resource.add(0xC).cast::<u16>().read_unaligned() & 0xFFF) as usize;
        larp_hle::wcheap::Resource {
            mem_flags: resource.add(0x10).cast::<u16>().read_unaligned(),
            bind: resource.add(0xE).cast::<u16>().read_unaligned(),
            memory: resource.add(0x18).cast::<u64>().read_unaligned() as usize,
            len: count * stride,
        }
    }
}

/// A title lock as it is now (`title_tex_lock`).
///
/// # Safety
/// `lock` is a lock the title passed to one of its functions, alive for
/// the call; its resource, if not null, is alive too.
pub(crate) unsafe fn lock_at(lock: *const u8) -> larp_hle::wcheap::Lock {
    // SAFETY: by the contract, the lock's 64 bytes and its resource.
    unsafe {
        let resource = lock.add(0x30).cast::<u64>().read_unaligned() as *const u8;
        larp_hle::wcheap::Lock {
            ptr: lock.cast::<u64>().read_unaligned() as usize,
            size: lock.add(0x18).cast::<u32>().read_unaligned() as usize,
            mode: lock.add(0x3C).read(),
            resource: (!resource.is_null()).then(|| resource_at(resource)),
        }
    }
}

/// In place of `gbuf_ring_lock_write(ring, lock) -> bool` (diagnostics
/// builds): the function (which ends in `tex_lock`, told above), then a
/// lock of a watched ring is told to the open-lock diagnostic.
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn ring_locked(ring: usize, lock: *mut u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *mut u8) -> u64 =
        unsafe { std::mem::transmute(RING_LOCK.load(Ordering::Acquire)) };
    let result = original(ring, lock);
    if result & 0xff != 0 {
        watched_ring_locked(ring, lock);
    }
    result
}

/// A ring lock that succeeded, if the ring is one the open-lock
/// diagnostic watches: its member locked, its members and its counter.
#[cfg(feature = "diagnostics")]
fn watched_ring_locked(ring: usize, lock: *const u8) {
    for (global, name) in &WATCHED_RINGS {
        let global = global.load(Ordering::Relaxed);
        // SAFETY: the title's global, eight bytes in its mapped image.
        if global == 0 || unsafe { (global as *const usize).read_volatile() } != ring {
            continue;
        }
        // SAFETY: the ring the title locked and the lock it passed, alive
        // for this call (`title_gpu_buffer_ring`: members +0, flags +0x18,
        // counter +0x20; the lock's resource +0x30; a member's memory
        // +0x18).
        unsafe {
            let ring_at = ring as *const u8;
            let count: u8 = if ring_at.add(0x18).cast::<u32>().read_unaligned() & 2 != 0 { 3 } else { 2 };
            let resource = lock.add(0x30).cast::<usize>().read_unaligned();
            let mut members = [0usize; 3];
            let mut member = None;
            for i in 0..count as usize {
                let buffer = ring_at.add(8 * i).cast::<usize>().read_unaligned();
                if buffer != 0 {
                    members[i] = (buffer as *const u8).add(0x18).cast::<usize>().read_unaligned();
                }
                if buffer == resource {
                    member = Some(i as u8);
                }
            }
            let counter = ring_at.add(0x20).cast::<u64>().read_unaligned();
            larp_hle::wcheap::watched_ring_locked(name.load(Ordering::Relaxed), ring, member, members, count, counter);
        }
        return;
    }
}

/// In place of `tex_unlock(lock)`: the end of the write window is told,
/// then the function runs with the lock's mode left for the Unmap it makes
/// (the texture events take it there: `tex_lock` never passes the mode to
/// the API), and the mode is taken back after it.
pub(crate) extern "system" fn tex_unlocking(lock: *mut u8) -> u64 {
    // SAFETY: the lock the title passed, alive for this call.
    let l = unsafe { lock_at(lock) };
    larp_hle::wcheap::unlocking(l);
    unsafe { finish_tex_unlock(lock, l.mode) }
}

/// # Safety
/// The live retail lock has completed its WC-heap close exactly once.
pub(crate) unsafe fn finish_tex_unlock(lock: *mut u8, mode: u8) -> u64 {
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(TEX_UNLOCK.load(Ordering::Acquire)) };
    larp_hle::texevents::unlocking(Some(mode));
    let result = original(lock);
    larp_hle::texevents::unlocking(None);
    result
}

/// In place of `gbuf_release(buffer)`: a buffer on borrowed memory is told
/// released (one that owns its memory is told by `gbuf_release_parts`,
/// which this calls) and a buffer over streamed memory ended, its piece
/// with it (`larp_gpu::pieces`: this is where the title ends a buffer
/// object's resource, from every class's destructor and for an object it
/// makes again); then the function runs.
pub(crate) extern "system" fn buffer_released(buffer: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(BUFFER_RELEASE.load(Ordering::Acquire)) };
    // SAFETY: the buffer the title passed, alive for this call.
    let resource = unsafe { resource_at(buffer) };
    larp_hle::pieces::ended(buffer as usize, resource.memory);
    larp_hle::wcheap::buffer_releasing(resource);
    original(buffer)
}

/// In place of `gbuf_ring_fill(ring, flags, factory) -> bool`: the buffers
/// created while it runs on this thread are ring members.
pub(crate) extern "system" fn ring_filled(ring: *mut u8, flags: u32, factory: *const u8) -> u64 {
    // SAFETY: as above, three arguments; `rax` passed back.
    let original: extern "system" fn(*mut u8, u32, *const u8) -> u64 =
        unsafe { std::mem::transmute(RING_FILL.load(Ordering::Acquire)) };
    larp_hle::wcheap::ring_filling(true);
    let result = original(ring, flags, factory);
    larp_hle::wcheap::ring_filling(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// taken (at most three arguments; the four argument registers are passed
/// as found): the ring members made while it runs on this thread are the
/// GPU's.
pub(crate) extern "system" fn taken_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TAKEN_RINGS[N].load(Ordering::Acquire)) };
    larp_hle::wcheap::taken_rings_making(true);
    let result = original(a, b, c, d);
    larp_hle::wcheap::taken_rings_making(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// buffer objects despite their bind (at most three arguments; the four
/// argument registers are passed as found): the ring members made while it
/// runs on this thread are in the CPU-written class.
pub(crate) extern "system" fn object_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(OBJECT_RINGS[N].load(Ordering::Acquire)) };
    larp_hle::wcheap::object_rings_making(true);
    let result = original(a, b, c, d);
    larp_hle::wcheap::object_rings_making(false);
    result
}

/// In place of `gbuf_release_parts(parts)`: the buffer's memory is told
/// released, then the function gives it back.
pub(crate) extern "system" fn buffer_parts_released(parts: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_PARTS.load(Ordering::Acquire)) };
    // SAFETY: the parts record the title passed, alive for this call.
    let (memory, cpu_kind) =
        unsafe { (parts.add(0x18).cast::<u64>().read_unaligned() as usize, parts.add(0x10).read()) };
    larp_hle::wcheap::released(memory, cpu_kind);
    original(parts)
}

/// The title's upscaler pick as it was, and where its caps are.
pub(crate) static PICK_MODE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static UPSCALER_CAPS: AtomicUsize = AtomicUsize::new(0);

/// Maps the title's native upscaler mode pick using its capability byte and whether
/// a PC upscaler (DLSS/FSR) is answering in this run.
fn map_upscaler_mode(picked: u32, caps: u8, pc_upscaler_answers: bool) -> u32 {
    if pc_upscaler_answers {
        if picked == 6 && caps & 0x40 != 0 { 7 } else { picked }
    } else if picked == 7 {
        6
    } else {
        picked
    }
}

/// In place of `frame_upscaler_pick_mode() -> u32`: the function itself,
/// then where it picked the title's own upscaler (6) on a device that is
/// not a Series S, FidelityFX (7) under the same condition on the caps as
/// its Series S branch (0x40), read after the call (it fills them on first
/// use), while the settings have DLSS or FSR as the title last took them
/// (`larp_gpu::dlss` `answers`). FidelityFX is then answered by that.
/// When no PC upscaler answers (or the settings chose the title's own),
/// a native Series S FidelityFX pick (7) falls back to the title's own
/// TAA2 (6) so the console's un-translatable FSR4 shaders are not invoked.
pub(crate) extern "system" fn upscaler_mode_picked() -> u32 {
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns the mode in eax.
    let original: extern "system" fn() -> u32 = unsafe { std::mem::transmute(PICK_MODE.load(Ordering::Acquire)) };
    let picked = original();
    // SAFETY: the title's global, a byte in its mapped image.
    let caps = unsafe { (UPSCALER_CAPS.load(Ordering::Relaxed) as *const u8).read_volatile() };
    let answered = map_upscaler_mode(picked, caps, larp_hle::dlss::answers());
    larp_hle::dlss::mode_picked(picked, answered);
    answered
}

/// The title's viewport records, as addresses ([`camera_source`]).
static VIEWPORTS: std::sync::OnceLock<(larp_game::hooks::Viewports, usize, u32)> = std::sync::OnceLock::new();
static LAST_CAMERA: std::sync::Mutex<Option<larp_hle::dlssfg::Camera>> = std::sync::Mutex::new(None);

/// The calling thread's block of the title's static thread-local data.
/// The title's code reads it as slot 0 of the thread's TLS array (it was
/// built as the process's executable); the loader maps the title as a
/// library with a TLS index of its own and redirects those loads
/// (`larp_loader::title_tls_index`), so code of ours that does what a
/// title function does takes the block from that index. Slot 0 is another
/// module's block: a write at a title offset there lands past its end, in
/// whatever the heap put behind it.
pub(crate) fn title_tls_block() -> Option<usize> {
    let index = larp_loader::title_tls_index()?;
    let array = current_tls_array();
    if array == 0 {
        return None;
    }
    // SAFETY: the loader published a valid title slot in this thread's TLS array.
    let block = unsafe { *((array as *const usize).add(index as usize)) };
    (block != 0).then_some(block)
}

pub(crate) unsafe fn read_viewport(v: &larp_game::hooks::Viewports, base: usize, index: i32) -> Option<larp_hle::dlssfg::Camera> {
    if !(0..16).contains(&index) {
        return None;
    }
    let record = base + v.table + index as usize * v.record;
    unsafe {
        let matrix = ((record + v.camera) as *const [[f32; 4]; 4]).read_volatile();
        let [near, far, fov_degrees, aspect] = ((record + v.perspective) as *const [f32; 4]).read_volatile();
        Some(larp_hle::dlssfg::Camera { matrix, near, far, fov_degrees, aspect })
    }
}

pub(crate) fn viewport_camera(index: i32) -> Option<larp_hle::dlssfg::Camera> {
    let (v, base, _) = VIEWPORTS.get()?;
    let cam = unsafe { read_viewport(v, *base, index) }?;
    if let Ok(mut guard) = LAST_CAMERA.try_lock() {
        *guard = Some(cam);
    }
    if larp_gpu::qa_remote::enabled() {
        larp_gpu::qa_remote::publish_camera_pos(
            cam.matrix[3][0],
            cam.matrix[3][1],
            cam.matrix[3][2],
            cam.fov_degrees,
            larp_core::flight::qpc_now(),
        );
    }
    Some(cam)
}

/// The camera of the frame the calling thread draws, from the title's
/// viewport record: the one `pass_postfx_chain_q` takes its upscaler's
/// planes and field of view from, picked as it picks it (by the thread's
/// flags). For frame generation (`larp_gpu::dlssfg`), which checks it
/// against the dispatch.
fn camera() -> Option<larp_hle::dlssfg::Camera> {
    let (v, base, tls_index) = VIEWPORTS.get()?;
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    if array == 0 {
        return None;
    }
    // SAFETY: the thread's TLS array and, if the thread has one, the
    // title's static block in it (the dispatch is recorded by a thread of
    // the title's); the title's globals in its mapped image, the index
    // bounded so that the record read is inside it.
    unsafe {
        let block = ((array + 8 * *tls_index as usize) as *const usize).read();
        if block == 0 {
            return None;
        }
        let flags = ((block + v.thread_flags) as *const u32).read_unaligned();
        let index = ((base + v.index[usize::from(flags & v.thread_mask != 0)]) as *const i32).read_volatile();
        viewport_camera(index)
    }
}

/// Gives frame generation the title's camera, if this build's viewport
/// records are known; false if not. Call before the title runs.
pub fn camera_source(blake3_hex: &str, base: usize) -> bool {
    let Some(viewports) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.viewports) else {
        return false;
    };
    let Some(tls_index) = larp_loader::title_tls_index() else {
        return false;
    };
    let _ = VIEWPORTS.set((viewports, base, tls_index));
    larp_hle::dlssfg::set_camera_source(camera);
    true
}

/// Returns the most recently observed title camera (for `state/spawn_spot.json`), falling back
/// to a volatile read of viewport slot 0 if `camera()` has not run on an upscaler thread yet.
pub fn latest_camera() -> Option<larp_hle::dlssfg::Camera> {
    if let Some(cam) = *LAST_CAMERA.lock().unwrap_or_else(|e| e.into_inner()) {
        return Some(cam);
    }
    let &(v, base, _) = VIEWPORTS.get()?;
    if base == 0 {
        return None;
    }
    // SAFETY: mapped title viewport table slot 0 read-only volatile load.
    unsafe {
        let index = ((base + v.index[0]) as *const i32).read_volatile();
        if !(0..16).contains(&index) {
            return None;
        }
        let record = base + v.table + index as usize * v.record;
        let matrix = ((record + v.camera) as *const [[f32; 4]; 4]).read_volatile();
        let [near, far, fov_degrees, aspect] = ((record + v.perspective) as *const [f32; 4]).read_volatile();
        if ![near, far, fov_degrees, aspect].into_iter().all(f32::is_finite) {
            return None;
        }
        Some(larp_hle::dlssfg::Camera { matrix, near, far, fov_degrees, aspect })
    }
}

/// The frame reset's callback that sets the sizes, as it was.
pub(crate) static RESET_SIZES: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_reset_cb_output_render_size()`: what the settings ask
/// of the upscaler is taken (`larp_gpu::dlss` `resetting`), then the function
/// itself, which asks the upscaler's pick and render size, as does every
/// callback of the reset after it.
pub(crate) extern "system" fn reset_sizes() {
    crate::subrender::reset_frame(|| {
        larp_gpu::begin_rt_reset_memory_census();
        larp_hle::dlss::resetting();
        // SAFETY: what the detour stored before this could be reached: the
        // function as it was, which takes nothing and returns nothing.
        let original: extern "system" fn() = unsafe { std::mem::transmute(RESET_SIZES.load(Ordering::Acquire)) };
        original()
    })
}

/// `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` as they were.
pub(crate) static BVH_ALLOC: AtomicUsize = AtomicUsize::new(0);
pub(crate) static BVH_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer's card address
/// (`larp_gpu::bvh::structure_block`), or what the function as it was makes, a block of the
/// write-combined heap.
pub(crate) extern "system" fn bvh_alloc(size: u64) -> u64 {
    larp_hle::bvh::structure_block(size, |size| {
        // SAFETY: the function as it was, which takes the size and returns the address.
        let original: extern "system" fn(u64) -> u64 =
            unsafe { std::mem::transmute(BVH_ALLOC.load(Ordering::Acquire)) };
        original(size)
    })
}

/// In place of `xmem_free_bvh(memory)`: the layer ends what it holds at the address
/// (`larp_gpu::bvh::structure_freed`), then the function as it was gives the memory back
/// unless it was a buffer of the layer's. The function returns nothing (it ends in jumps to
/// the two frees, or returns what a test left in `rax`; the callers read in the database call
/// it for nothing back), so 0 stands for it when it does not run.
pub(crate) extern "system" fn bvh_freed(memory: u64) -> u64 {
    if !larp_hle::bvh::structure_freed(memory) {
        return 0;
    }
    // SAFETY: the function as it was, which takes the address; its `rax` is passed back.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(BVH_FREE.load(Ordering::Acquire)) };
    original(memory)
}

/// `desc_view_pool_free` as it was.
pub(crate) static VIEW_POOL_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `desc_view_pool_free(slot)`: the layer is told that the
/// slot is no texture's any more; the slot's record is made to read as no
/// view and the slot is held back from the title's pool until no list in
/// flight can name it, when the function as it was pushes it
/// (`larp_gpu::slotfree`); then the layer is told that the slot holds no
/// view (`larp_gpu::descriptor`). The function's `rax` was its
/// compare-and-exchange's leftover, which no caller reads:
/// `desc_view_free_slot` and `gbuf_release_parts` return nothing, and
/// `desc_view_free_slot_nocheck` leaves `rax` as it came when the view has
/// no slot.
pub(crate) extern "system" fn view_pool_freed(slot: u64) -> u64 {
    larp_hle::view_slot_freeing(slot);
    larp_hle::slotfree::defer(slot);
    larp_hle::view_slot_freed(slot);
    0
}

/// In place of `tex_stream_band_from_thresholds(d2, thresholds, n, scale)`:
/// the title's band (`larp_game::hooks` `Hooks::stream_band` has its
/// rule), less the levels the texture detail or the streaming pressure
/// asks for at that band (`larp_hle::cardmem::band_drop`), at least 0.
///
/// The title asks for a texture's levels by band, one mip level a band, 3
/// the finest, from its distance against thresholds four times apart (two
/// times in distance). So every band less k is every streamed texture asked
/// for k levels coarser at every distance: the finest k levels of those
/// near the camera, and as far out as their bands reach. Scaling the
/// thresholds instead (the title's free-memory scale, the view's scale
/// terms) moves the bands outward but leaves the nearest textures whole, and
/// misses paths that build thresholds without that term or shrinks the
/// range of entities streamed at all. The title drops the
/// levels through its own jobs and sets its own views; a texture whose
/// class has fewer levels is capped by the title after this, as before.
pub(crate) extern "system" fn stream_band(d2: f32, thresholds: *const f32, n: u32, scale: f32) -> u32 {
    let x = d2 * scale;
    // With none the title reads nothing (the pointer need not be one).
    let i = if n == 0 {
        0
    } else {
        // SAFETY: the title's `n` thresholds, as the function it replaces
        // reads them.
        let thresholds = unsafe { std::slice::from_raw_parts(thresholds, n as usize) };
        thresholds.iter().position(|&t| t > x).unwrap_or(n as usize)
    };
    let band = 3u32.saturating_sub(i as u32);
    band.saturating_sub(larp_hle::cardmem::band_drop(band))
}

/// `frame_settings_mgr_apply` and `frame_settings_mgr_update` as they were.
pub(crate) static SETTINGS_APPLY: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
pub(crate) static SETTINGS_UPDATE: AtomicUsize = AtomicUsize::new(0);
/// `frame_settings_mgr_needs_update` as it was.
pub(crate) static SETTINGS_ASK: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_settings_mgr_apply(manager, settings, flag)`: the
/// layer's settings go into the block (`larp_hle::settings`), then the
/// function applies it. Every reader of the settings reads them from the
/// block this makes current.
pub(crate) extern "system" fn settings_applied(manager: usize, settings: usize, flag: u32) -> u64 {
    crate::subrender::reset_frame(|| {
        // SAFETY: the title's settings block, 0x6F8 bytes, which it is about to
        // read whole on this thread.
        unsafe { larp_hle::settings::applying(settings as *mut u8) };
        // SAFETY: the function as it was, with its own arguments.
        let original: extern "system" fn(usize, usize, u32) -> u64 =
            unsafe { std::mem::transmute(SETTINGS_APPLY.load(Ordering::Acquire)) };
        original(manager, settings, flag)
    })
}

/// In place of `frame_settings_mgr_update(manager)`, in a diagnostics
/// build: counted (`larp_hle::settings`). The function takes its one
/// argument in rcx and returns in al.
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn settings_updated(manager: usize) -> u64 {
    // SAFETY: the title's settings manager.
    unsafe { larp_hle::settings::updating(manager) };
    // SAFETY: the function as it was, with its argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(SETTINGS_UPDATE.load(Ordering::Acquire)) };
    original(manager)
}

/// In place of `frame_settings_mgr_needs_update(manager)`, the condition
/// of the update's node: a change of the layer's settings that takes
/// effect in this run goes to the manager's set first
/// (`larp_hle::settings::asking`), then the condition answers with what
/// the set left pending. One argument in rcx; `al` returned.
pub(crate) extern "system" fn settings_asked(manager: usize) -> u64 {
    // SAFETY: the title's settings manager, at the entry of its update's
    // condition.
    unsafe { larp_hle::settings::asking(manager) };
    // SAFETY: the function as it was, with its argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(SETTINGS_ASK.load(Ordering::Acquire)) };
    original(manager)
}

/// `pass_rain_collision_render_prepare_q` as it was.
pub(crate) static RAIN_PREPARE: AtomicUsize = AtomicUsize::new(0);

/// In place of `pass_rain_collision_render_prepare_q(phase)`: the function
/// copies the phase's view for its depth draws, then the layer copies the
/// height range that goes with that view (`larp_hle::rainrange`).
pub(crate) extern "system" fn rain_collision_prepared(phase: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(RAIN_PREPARE.load(Ordering::Acquire)) };
    let result = original(phase);
    // SAFETY: the rain collision phase object, whose prepare this is.
    unsafe { larp_hle::rainrange::prepared(phase) };
    result
}

/// In place of `pass_rain_collision_phase_get()` at the height map build's
/// two calls: the load after each reads the copy's top or bottom.
pub(crate) extern "system" fn rain_height_range_read() -> usize {
    larp_hle::rainrange::read()
}

pub(crate) static FIRST_PERSON_STATE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FIRST_PERSON_MODE_AT: AtomicUsize = AtomicUsize::new(0);

/// At the entry of the title's camera selector, on its camera thread: the
/// view mode is held at first person or given back
/// (`larp_hle::firstperson`).
pub(crate) extern "C" fn first_person_selecting() {
    // SAFETY: the title's own accessor, which takes no arguments, called on the camera thread
    // as the title calls it.
    let state = unsafe { std::mem::transmute::<usize, extern "C" fn() -> usize>(FIRST_PERSON_STATE.load(Ordering::Acquire)) }();
    if state != 0 {
        // SAFETY: the live object whose view mode the title's own test reads.
        unsafe { larp_hle::firstperson::selecting((state + FIRST_PERSON_MODE_AT.load(Ordering::Acquire)) as *mut u32) };
    }
}

/// Whether an opt-in `LARP_*` lever is on (`1`, `true` or `on`); unset or anything else is off.
pub fn parse_opt_in(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"))
}

/// One title TLAS create seen by `LARP_TLAS_AUDIT=1`: its scene and partition, instance count and top flag bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlasCreate {
    pub scene: Option<u32>,
    pub partition: Option<u32>,
    pub instances: u32,
    pub flags: u32,
}

const TLAS_AUDIT_CALLS: u32 = 128;
const TLAS_AUDIT_MAX_SCENES: u32 = 64;
pub(crate) static TLAS_AUDIT_AT: std::sync::OnceLock<(usize, larp_game::hooks::TlasAudit)> = std::sync::OnceLock::new();
static TLAS_AUDIT_SEEN: AtomicU32 = AtomicU32::new(0);

/// Decodes a TLAS create from its description word, its partition bit, and the scene whose partition lists are `lists`.
pub fn tlas_create(word: u32, partition_bit: u64, lists: u64, scenes: u32, scene_lists: impl Fn(u32) -> u64) -> TlasCreate {
    TlasCreate {
        scene: (0..scenes.min(TLAS_AUDIT_MAX_SCENES)).find(|&i| scene_lists(i) == lists),
        partition: (partition_bit != 0).then(|| partition_bit.trailing_zeros()),
        instances: word & 0x3FF_FFFF,
        flags: word >> 26,
    }
}

pub(crate) unsafe extern "C" fn tlas_audit_before(regs: *mut larp_loader::callhook::Regs) {
    let seen = TLAS_AUDIT_SEEN.fetch_add(1, Ordering::Relaxed);
    let Some(&(base, a)) = TLAS_AUDIT_AT.get().filter(|_| seen < TLAS_AUDIT_CALLS) else {
        return;
    };
    let create = unsafe {
        let regs = &*regs;
        let desc = regs.rcx as usize;
        let scenes = ((base + a.scene_count) as *const u32).read();
        tlas_create(
            ((desc + 0x10) as *const u32).read_unaligned(),
            ((desc + 0x18) as *const u64).read_unaligned(),
            regs.rdx,
            scenes,
            |i| ((base + a.scenes + i as usize * a.scene_stride + a.scene_partitions) as *const u64).read_unaligned(),
        )
    };
    tracing::info!(
        call = seen,
        scene = ?create.scene,
        partition = ?create.partition,
        instances = create.instances,
        flags = format_args!("{:#x}", create.flags),
        "TLAS audit: title TLAS create"
    );
}

/// Mip streaming's decisions as they were, for the diagnostics counts
/// (`larp_gpu::texevents::mips`): add entry, eligible,
/// records' expiry, handle release, record init, owner band (the swap-in's
/// count is taken by its replacement, `crate::mips`).
#[cfg(feature = "diagnostics")]
pub(crate) static MIP_COUNTS: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];

/// # Safety
/// Slot `i` of [`MIP_COUNTS`] holds the function as it was, of type `F`.
#[cfg(feature = "diagnostics")]
unsafe fn mip_original<F: Copy>(i: usize) -> F {
    let at = MIP_COUNTS[i].load(Ordering::Acquire);
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// In place of `tex_mip_job_add_entry_q(job, texinfo, target, prio)`:
/// four register arguments, nothing read above its return address; `rax`
/// (0 added, 1 the job's pages, 2 its ring) passed back.
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn mip_add_entry(job: u64, texinfo: u64, target: u64, prio: u64) -> u64 {
    use larp_hle::texevents::mips;
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { mip_original(0) };
    let queued = mips::queued(texinfo as usize);
    let outcome = original(job, texinfo, target, prio);
    mips::asked(texinfo as usize, target as u8, queued, outcome as u32);
    outcome
}

/// In place of `tex_mip_request_eligible_q(class, slot, job, target,
/// force)`: the fifth argument is on the stack and is passed on there;
/// the result is al.
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn mip_eligible(class: u64, slot: u64, job: u64, target: u64, force: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64, u64) -> u64 = unsafe { mip_original(1) };
    let result = original(class, slot, job, target, force);
    larp_hle::texevents::mips::eligible(
        class as u32,
        slot as u16,
        job as usize,
        target as u8,
        force as u8 != 0,
        result as u8 != 0,
    );
    result
}

/// In place of `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`.
pub(crate) extern "system" fn mip_lower_caps(saved: u64, shortfall: u64, lo: u64, hi: u64) -> u64 {
    let at = LOWER_CAPS_ORIGINAL.load(Ordering::Acquire);
    // SAFETY: the installed detour supplied the original function at this address.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(at) };
    larp_hle::pager::note_lower_caps(shortfall);
    #[cfg(feature = "diagnostics")]
    let read = || {
        if saved == 0 {
            return 0;
        }
        // SAFETY: the title's i64 the function adds to, alive through its call.
        unsafe { (saved as *const i64).read_unaligned() }
    };
    #[cfg(feature = "diagnostics")]
    let before = read();
    let result = original(saved, shortfall, lo, hi);
    #[cfg(feature = "diagnostics")]
    larp_hle::texevents::mips::lowered(shortfall as i64, read().wrapping_sub(before));
    result
}

pub(crate) static LOWER_CAPS_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// In place of `tex_stream_records_expire_q(map)`: the thread marked while
/// it runs.
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn mip_expire(map: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64) -> u64 = unsafe { mip_original(2) };
    larp_hle::texevents::mips::expiring(true);
    let result = original(map);
    larp_hle::texevents::mips::expiring(false);
    result
}

/// In place of `tex_stream_handle_release(&handle)`: a live handle counted
/// before the call (which clears it).
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn mip_release(handle: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64) -> u64 = unsafe { mip_original(3) };
    // SAFETY: the title's handle dword, alive through its own call.
    if handle != 0 && unsafe { (handle as *const u32).read_unaligned() } & 0x1FFF_FFFF != 0 {
        larp_hle::texevents::mips::released();
    }
    original(handle)
}

/// In place of `tex_stream_record_init_q`: seven arguments, the last three
/// on the stack (the sixth a float, passed on by its bits).
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn mip_record_init(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64, u64, u64, u64) -> u64 = unsafe { mip_original(4) };
    larp_hle::texevents::mips::record_made();
    original(a, b, c, d, e, f, g)
}

/// In place of `tex_stream_owner_set_band(owner, band)`: the owner's band
/// (+13 bits 4-6) read before the call.
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn mip_set_band(owner: u64, band: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64) -> u64 = unsafe { mip_original(5) };
    // SAFETY: the title's owner, alive through its own call.
    let old = if owner != 0 { (unsafe { (owner as *const u8).add(13).read() } >> 4) & 7 } else { 4 };
    larp_hle::texevents::mips::band_set(old, band as u8);
    original(owner, band)
}

/// `tex_bink_writeback_frame_planes` as it was, and where its player's
/// fields are (`larp_game::hooks::VideoPlanes`).
pub(crate) static WRITEBACK: AtomicUsize = AtomicUsize::new(0);
pub(crate) static VIDEO_FIELDS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];

/// In place of `tex_bink_writeback_frame_planes(player)`: the function
/// itself (it only writes cache lines back), then, as it decides, the
/// present planes of the set just decoded are told to the texture events
/// (`larp_gpu::texevents::video_written`) with their window-A pointers,
/// or why it did nothing. Wrapped: one argument in rcx, nothing read above
/// its return address; the other argument registers are passed on as they
/// come and `rax` is passed back.
pub(crate) extern "system" fn planes_written_back(player: u64, b: u64, c: u64, d: u64) -> u64 {
    use larp_hle::texevents::VideoSkip;
    // SAFETY: the function as it was.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WRITEBACK.load(Ordering::Acquire)) };
    let result = original(player, b, c, d);
    let field = |i: usize| VIDEO_FIELDS[i].load(Ordering::Relaxed);
    let [no_textures_at, state_at, playing, set_at, sets_at, set_stride, plane_stride, sets, planes] =
        std::array::from_fn(field);
    let p = player as *const u8;
    if p.is_null() {
        return result;
    }
    // SAFETY: the player the title passed, alive through its own call; the
    // offsets are the build's (`VideoPlanes`).
    let (no_textures, state) = unsafe { (p.add(no_textures_at).read(), p.add(state_at).read()) };
    if no_textures != 0 {
        larp_hle::texevents::video_skipped(VideoSkip::NoTextures);
        return result;
    }
    if usize::from(state) != playing {
        larp_hle::texevents::video_skipped(VideoSkip::NotPlaying);
        return result;
    }
    // SAFETY: as above.
    let set = unsafe { p.add(set_at).cast::<u32>().read_unaligned() };
    if set as usize >= sets {
        larp_hle::texevents::video_skipped(VideoSkip::SetIndex);
        return result;
    }
    let mut stack_present = [(0u32, 0usize); 8];
    let mut heap_present = Vec::new();
    let mut count = 0usize;
    for plane in 0..planes.min(64) {
        // SAFETY: as above: the set's planes, 16 bytes each.
        let (buffer, allocate) = unsafe {
            let at = p.add(sets_at + set_stride * set as usize + plane_stride * plane);
            (at.cast::<u64>().read_unaligned(), at.add(8).cast::<u32>().read_unaligned())
        };
        if allocate != 0 && buffer != 0 {
            let entry = (plane as u32, buffer as usize);
            if count < stack_present.len() {
                stack_present[count] = entry;
                count += 1;
            } else {
                if heap_present.is_empty() {
                    heap_present.extend_from_slice(&stack_present);
                }
                heap_present.push(entry);
            }
        }
    }
    let slice = if heap_present.is_empty() { &stack_present[..count] } else { &heap_present };
    larp_hle::texevents::video_written(pager_windows(), player as usize, set, slice);
    result
}

/// TEMPORARY (phone audio): `aud_speech_line_play_q` and the two speech
/// prepares as they were.
#[cfg(feature = "diagnostics")]
pub(crate) static LINE_PLAY: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
pub(crate) static PREPARE_SOUND: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
pub(crate) static PREPARE_WITH_DSP: AtomicUsize = AtomicUsize::new(0);

/// A title string of at most 96 bytes, or `-` for a null pointer.
#[cfg(feature = "diagnostics")]
fn title_str(at: usize) -> String {
    if at == 0 {
        return "-".into();
    }
    // SAFETY: a string the title reads in the same function.
    let bytes = (0..96).map(|i| unsafe { ((at + i) as *const u8).read() }).take_while(|&b| b != 0);
    String::from_utf8_lossy(&bytes.collect::<Vec<_>>()).into_owned()
}

/// In place of `aud_speech_line_play_q(line, params)`: the function, and a
/// line naming the line, its volume type and route, the player index the
/// route set, the result and the speech sound and owner it made, which the
/// prepare lines name.
#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn speech_line_play(line: usize, params: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(LINE_PLAY.load(Ordering::Acquire)) };
    // SAFETY: the title's line and its sound parameters, which the function reads.
    let ((context, other, kind), route, player) = unsafe {
        let desc = ((line + 48) as *const usize).read();
        let names = if desc == 0 {
            ("-".to_string(), "-".to_string(), u32::MAX)
        } else {
            (
                title_str((desc as *const usize).read()),
                title_str(((desc + 8) as *const usize).read()),
                ((desc + 16) as *const u32).read(),
            )
        };
        (names, ((params + 96) as *const u32).read(), ((params + 404) as *const u8).read())
    };
    let result = original(line, params);
    // SAFETY: as above; the sound the function stored, live unless its state is 6.
    let (sound, owner) = unsafe {
        let sound = ((line + 24) as *const usize).read();
        let live = sound != 0 && ((sound + 532) as *const u32).read() != 6;
        (sound, if live { ((sound + 456) as *const usize).read() } else { 0 })
    };
    tracing::debug!(
        %context,
        %other,
        volume_type = kind,
        route = format_args!("{route:#010x}"),
        player,
        played = result as u8,
        sound = format_args!("{sound:#x}"),
        owner = format_args!("{owner:#x}"),
        "speech line"
    );
    result
}

/// The last result each speech owner's prepare gave, by function.
#[cfg(feature = "diagnostics")]
fn speech_prepared(which: &'static str, owner: usize, slot: usize, result: u32) {
    static LAST: std::sync::Mutex<Option<std::collections::HashMap<(&'static str, usize), u32>>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let before = last.get_or_insert_with(Default::default).insert((which, owner), result);
    if before != Some(result) {
        tracing::debug!(
            owner = format_args!("{owner:#x}"),
            slot = format_args!("{slot:#x}"),
            before = ?before,
            result,
            "speech {which}: result changed (0 ready, 1 pending, 2 failed)"
        );
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn speech_prepare_sound(owner: usize, slot: usize, a3: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(PREPARE_SOUND.load(Ordering::Acquire)) };
    let result = original(owner, slot, a3);
    speech_prepared("prepare", owner, slot, result as u32);
    result
}

#[cfg(feature = "diagnostics")]
pub(crate) extern "system" fn speech_prepare_with_dsp(owner: usize, slot: usize, a3: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(PREPARE_WITH_DSP.load(Ordering::Acquire)) };
    let result = original(owner, slot, a3);
    speech_prepared("prepare with DSP presets", owner, slot, result as u32);
    result
}

#[cfg(test)]
mod tests {
    use super::{FENCE_WAIT_TIMEOUT_MS, fence_reached, map_upscaler_mode, physical_chunks};

    #[test]
    fn the_pager_write_back_publishes_exactly_the_physical_chunks_the_title_walks() {
        let mut map = vec![0u8; 16 + 24 * 6];
        map[0] = 2;
        map[1] = 3;
        let chunk = |i: usize| (0x5_0000 + 0x1_0000 * i, 0x40 * (i + 1));
        for i in 0..6 {
            let (destination, size) = chunk(i);
            let at = 16 + 24 * i;
            map[at..at + 8].copy_from_slice(&(0xDEAD_0000u64 + i as u64).to_le_bytes());
            map[at + 8..at + 16].copy_from_slice(&(destination as u64).to_le_bytes());
            map[at + 16..at + 24].copy_from_slice(&(size as u64).to_le_bytes());
        }
        assert_eq!(unsafe { physical_chunks(map.as_ptr()) }, [chunk(2), chunk(3), chunk(4)]);
        map[1] = 0;
        assert!(unsafe { physical_chunks(map.as_ptr()) }.is_empty());
    }

    #[test]
    fn fence_wait_uses_the_titles_wrapping_comparison() {
        assert!(fence_reached(42, 42));
        assert!(!fence_reached(41, 42));
        assert!(fence_reached(1, u64::MAX - 1));
        assert!(fence_reached(0, (1u64 << 56) - 1));
        assert!(!fence_reached(0x0080_0000_0000_0000, 0));
    }

    #[test]
    fn fence_wait_timeout_avoids_1ms_timer_polling_and_stays_bounded() {
        const {
            assert!(FENCE_WAIT_TIMEOUT_MS >= 16);
            assert!(FENCE_WAIT_TIMEOUT_MS <= 100);
        }
    }

    #[test]
    fn map_upscaler_mode_handles_series_s_fallback_and_pc_upscaler() {
        // Without a PC upscaler answering, Series S native mode 7 falls back to TAA2 (6).
        assert_eq!(map_upscaler_mode(7, 0x40, false), 6);
        assert_eq!(map_upscaler_mode(7, 0x00, false), 6);
        assert_eq!(map_upscaler_mode(6, 0x40, false), 6);

        // With a ready PC upscaler answering, mode 6 with cap bit 0x40 maps to 7,
        // mode 6 without cap bit stays 6, and native mode 7 stays 7.
        assert_eq!(map_upscaler_mode(6, 0x40, true), 7);
        assert_eq!(map_upscaler_mode(6, 0x00, true), 6);
        assert_eq!(map_upscaler_mode(7, 0x40, true), 7);

        // Unrelated modes remain unchanged in both directions.
        for mode in [0, 1, 5, 8] {
            assert_eq!(map_upscaler_mode(mode, 0x40, false), mode);
            assert_eq!(map_upscaler_mode(mode, 0x40, true), mode);
        }
    }
}

// ---------------------------------------------------------------------------
// Scarlett spinlock, MPMC job pop, and frameheap DIV-free hooks (`LARP_TTAS_SPINFIX` / `W5-TTAS-SPINFIX`)
// ---------------------------------------------------------------------------

const CS_FREE_OWNER: u64 = 0xFFFF_FFFF_0000_0000;
const CS_TTAS_SPIN_CAP_DEFAULT: u32 = 1024;
/// Calibrated default on Intel hybrid / 12th-gen+ P-cores where `PAUSE`
/// stalls ~140 cycles (~2.2x AMD Zen 4/5's ~65 cycles).
const CS_TTAS_SPIN_CAP_INTEL_DEFAULT: u32 = 512;

#[inline]
fn resolve_cs_ttas_spin_cap(override_raw: Option<&str>, intel_long_pause: bool) -> (Option<u32>, u32) {
    let explicit = override_raw
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&v| v <= 16_384);
    let default = if intel_long_pause {
        CS_TTAS_SPIN_CAP_INTEL_DEFAULT
    } else {
        CS_TTAS_SPIN_CAP_DEFAULT
    };
    (explicit, default)
}

#[inline]
fn cs_ttas_spin_cap() -> (Option<u32>, u32) {
    static CAP: std::sync::OnceLock<(Option<u32>, u32)> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        resolve_cs_ttas_spin_cap(
            std::env::var("LARP_TTAS_SPIN_CAP").ok().as_deref(),
            larp_core::thread_policy::is_intel_long_pause_cpu(),
        )
    })
}
const MPMC_RING_MASK: u32 = 0x7FF;
const MPMC_RING_STRIDE: u32 = 0x800;

pub(crate) static TLS_INDEX: AtomicU32 = AtomicU32::new(u32::MAX);
pub(crate) static TID_OFFSET: AtomicUsize = AtomicUsize::new(0);
pub(crate) static GET_TID: AtomicUsize = AtomicUsize::new(0);
pub(crate) static SLOW_WAIT: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FRAMEHEAP_ALIGN_TABLE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FRAMEHEAP_BIAS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FRAMEHEAP_BASE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FRAMEHEAP_BUFFERS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FRAMEHEAP_STATE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FRAMEHEAP_BUFFER_STRIDE: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FRAMEHEAP_ALLOC_ORIG: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
#[inline]
fn current_tls_array() -> usize {
    let array: usize;
    // SAFETY: reads ThreadLocalStoragePointer from Win64 TEB `gs:[0x58]`.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly)) };
    array
}

#[cfg(not(all(target_arch = "x86_64", target_os = "windows")))]
#[inline]
fn current_tls_array() -> usize {
    0
}

#[cold]
#[inline(never)]
fn fetch_title_tid(slot: *mut u32, thunk: &AtomicUsize) -> u32 {
    // SAFETY: the installer publishes the title's thread ID thunk and
    // only a mapped, thread-local cache field is passed for writeback.
    let get_tid: extern "system" fn() -> u32 =
        unsafe { std::mem::transmute(thunk.load(Ordering::Relaxed)) };
    let tid = get_tid();
    if !slot.is_null() {
        unsafe { slot.write(tid) };
    }
    tid
}

#[inline(always)]
fn resolve_title_tid(
    index: u32,
    array: impl FnOnce() -> usize,
    offset: &AtomicUsize,
    thunk: &AtomicUsize,
) -> u32 {
    if index != u32::MAX {
        let tls = array();
        if tls != 0 {
            // SAFETY: the OS-assigned title TLS index selects this thread's block.
            let block = unsafe { *((tls as *const usize).add(index as usize)) };
            if block != 0 {
                let slot = (block + offset.load(Ordering::Relaxed)) as *mut u32;
                let cached = unsafe { slot.read() };
                if cached != u32::MAX {
                    return cached;
                }
                return fetch_title_tid(slot, thunk);
            }
        }
    }
    fetch_title_tid(std::ptr::null_mut(), thunk)
}

#[inline(always)]
fn try_cs(lock: usize, tid: u32) -> Result<(), u64> {
    // SAFETY: the guest token is aligned and only the owner writes depth.
    let owner = unsafe { &*(lock as *const AtomicU64) };
    let depth = (lock + 0x10) as *mut u32;
    let seen = owner.load(Ordering::Relaxed);
    if (seen >> 32) as u32 == tid {
        unsafe { depth.write(depth.read().wrapping_add(1)) };
        return Ok(());
    }
    if seen != CS_FREE_OWNER {
        return Err(seen);
    }
    owner.compare_exchange(
        CS_FREE_OWNER,
        ((tid as u64) << 32) | 1,
        Ordering::Acquire,
        Ordering::Relaxed,
    )?;
    unsafe { depth.write(1) };
    Ok(())
}

#[inline(always)]
fn acquire_critical_section_ttas(
    lock: usize,
    tid: u32,
    slow_wait: impl FnMut(usize, u32, u64) -> u64,
) {
    if let Err(observed) = try_cs(lock, tid) {
        contended(lock, tid, observed, slow_wait);
    }
}

#[cold]
#[inline(never)]
fn contended(
    lock: usize,
    tid: u32,
    mut observed: u64,
    mut slow_wait: impl FnMut(usize, u32, u64) -> u64,
) {
    let owner_word = unsafe { &*(lock as *const AtomicU64) };
    let recursion = (lock + 0x10) as *mut u32;
    let spin_cap = unsafe { *((lock + 0x1c) as *const u32) };
    let desired = ((tid as u64) << 32) | 1;
    let (cap, default_cap) = cs_ttas_spin_cap();
    let existing = spin_cap.min(cap.unwrap_or(default_cap));
    let floor = larp_hle::spin_floor::budget(spin_cap).min(cap.unwrap_or(u32::MAX));
    let mut rem = existing.max(floor);
    let mut backoff = 1u32;
    while rem > 0 {
        if observed == CS_FREE_OWNER {
            match owner_word.compare_exchange_weak(
                CS_FREE_OWNER,
                desired,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // SAFETY: lock just acquired by this thread.
                    unsafe { *recursion = 1 };
                    return;
                }
                Err(cur) => observed = cur,
            }
        } else {
            for _ in 0..backoff {
                std::hint::spin_loop();
            }
            if backoff < 4 {
                backoff <<= 1;
            }
            observed = owner_word.load(Ordering::Relaxed);
            rem -= 1;
        }
    }

    loop {
        while observed != CS_FREE_OWNER {
            let waited = slow_wait(lock, tid, observed);
            if (waited as u8) != 0 {
                return;
            }
            observed = owner_word.load(Ordering::Relaxed);
        }
        match owner_word.compare_exchange(
            CS_FREE_OWNER,
            desired,
            Ordering::Acquire,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                // SAFETY: lock just acquired by this thread.
                unsafe { *recursion = 1 };
                return;
            }
            Err(cur) => observed = cur,
        }
    }
}

pub(crate) extern "system" fn critical_lock_hook(lock: usize) {
    let tid = resolve_title_tid(
        TLS_INDEX.load(Ordering::Acquire),
        current_tls_array,
        &TID_OFFSET,
        &GET_TID,
    );
    acquire_critical_section_ttas(lock, tid, |l, t, obs| {
        // SAFETY: verified title slow waiter returns completion in AL.
        let slow_wait: extern "system" fn(usize, u32, u64) -> u64 =
            unsafe { std::mem::transmute(SLOW_WAIT.load(Ordering::Relaxed)) };
        slow_wait(l, t, obs)
    });
}

/// Bounded 2048-slot Vyukov MPMC queue pop matching `0x4D9DA60`, adding `PAUSE` on contention retries.
#[inline]
pub(crate) extern "system" fn mpmc_pop_hook(queue: usize) -> u64 {
    // SAFETY: `queue` layout verified at `0x4D9DA60`.
    let dequeue_pos = unsafe { &*((queue + 0x04) as *const std::sync::atomic::AtomicU32) };
    let seqs = (queue + 0x08) as *const std::sync::atomic::AtomicU32;
    let items = (queue + 0x2008) as *const u64;

    let mut pos = dequeue_pos.load(Ordering::Relaxed);
    loop {
        let idx = (pos & MPMC_RING_MASK) as usize;
        // SAFETY: `idx < 2048`.
        let seq_cell = unsafe { &*seqs.add(idx) };
        let expected = pos.wrapping_add(1);
        let seq = seq_cell.load(Ordering::Acquire);
        let diff = seq.wrapping_sub(expected) as i32;
        if diff == 0 {
            match dequeue_pos.compare_exchange_weak(
                pos,
                expected,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // SAFETY: slot `idx` is exclusively claimed by this consumer until `seq_cell` store.
                    let item = unsafe { *items.add(idx) };
                    seq_cell.store(pos.wrapping_add(MPMC_RING_STRIDE), Ordering::Release);
                    return item;
                }
                Err(new_pos) => {
                    std::hint::spin_loop();
                    pos = new_pos;
                }
            }
        } else if diff < 0 {
            return 0;
        } else {
            std::hint::spin_loop();
            pos = dequeue_pos.load(Ordering::Relaxed);
        }
    }
}

#[inline]
fn binary_gcd_u64(mut u: u64, mut v: u64) -> u64 {
    if u == 0 {
        return v;
    }
    if v == 0 {
        return u;
    }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v {
            std::mem::swap(&mut u, &mut v);
        }
        v -= u;
        if v == 0 {
            return u << shift;
        }
    }
}

#[inline]
fn frameheap_lcm_exact(table_align: u64, caller_align: u64) -> Option<u64> {
    if table_align == 0 || caller_align == 0 {
        return None;
    }
    if table_align.is_power_of_two()
        && caller_align.is_power_of_two()
        && (table_align.trailing_zeros() + caller_align.trailing_zeros() < 64)
    {
        return Some(table_align.max(caller_align));
    }
    if table_align == 0x30 && caller_align.is_power_of_two() && caller_align <= (1u64 << 57) {
        return Some(if caller_align <= 16 { 0x30 } else { caller_align * 3 });
    }
    let g = binary_gcd_u64(table_align, caller_align);
    let lcm = table_align.wrapping_mul(caller_align) / g;
    (lcm != 0).then_some(lcm)
}

#[inline]
fn rem_fast_u64(x: u64, align: u64) -> u64 {
    if align.is_power_of_two() {
        x & (align - 1)
    } else if align == 0x30 {
        x % 0x30
    } else if align == 0x60 {
        x % 0x60
    } else if align == 0xC0 {
        x % 0xC0
    } else {
        x % align
    }
}

#[inline]
fn frameheap_align_up_exact(off: u64, delta: u64, align: u64) -> u64 {
    let sum = delta.wrapping_add(off);
    if rem_fast_u64(sum, align) == 0 {
        off
    } else {
        let a = align.wrapping_add(sum).wrapping_sub(1);
        let b = align.wrapping_add(off).wrapping_sub(1);
        b.wrapping_sub(rem_fast_u64(a, align))
    }
}

#[inline]
fn frameheap_align_down_exact(off: u64, delta: u64, align: u64) -> u64 {
    let sum = delta.wrapping_add(off);
    off.wrapping_sub(rem_fast_u64(sum, align))
}

#[inline]
fn frameheap_bump_cas(
    state_slot: &std::sync::atomic::AtomicU64,
    size32: u32,
    is_reverse: bool,
    delta: u64,
    lcm: u64,
    heap: usize,
    base: u64,
) -> Result<u32, u64> {
    let mut state = state_slot.load(Ordering::Relaxed);
    let mut retries = 0;
    if !is_reverse {
        loop {
            let low32 = state as u32 as u64;
            let high32 = (state >> 32) as u32;
            let aligned = frameheap_align_up_exact(low32, delta, lcm) as u32;
            let end = aligned.wrapping_add(size32);
            if (end as i32) > (high32 as i32) {
                return Err(retries);
            }
            let next = (end as i32 as i64 as u64) | (state & 0xFFFF_FFFF_0000_0000);
            match state_slot.compare_exchange_weak(
                state,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    larp_recomp::alloc::pressure::committed(heap, base, size32, retries, state, next);
                    return Ok(aligned);
                }
                Err(cur) => {
                    retries += 1;
                    std::hint::spin_loop();
                    state = cur;
                }
            }
        }
    } else {
        loop {
            let top = ((state >> 32) as u32).wrapping_sub(size32) & 0xFFFF_FF80;
            let aligned = frameheap_align_down_exact(top as u64, delta, lcm) as u32;
            if (state as i32) > (aligned as i32) {
                return Err(retries);
            }
            let next = (state as i32 as i64 as u64) | ((aligned as u64) << 32);
            match state_slot.compare_exchange_weak(
                state,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    larp_recomp::alloc::pressure::committed(heap, base, size32, retries, state, next);
                    return Ok(aligned);
                }
                Err(cur) => {
                    retries += 1;
                    std::hint::spin_loop();
                    state = cur;
                }
            }
        }
    }
}

#[inline]
pub(crate) fn frameheap_take(
    state_slot: &std::sync::atomic::AtomicU64, size: u32, reverse: bool, delta: u64, lcm: u64, heap: usize, base: u64,
) -> Option<u64> {
    use larp_recomp::{frame_lists, frame_tails};
    let take = |slot, size| {
        frameheap_bump_cas(slot, size, reverse, delta, lcm, heap, base).map(|offset| u64::from(offset).wrapping_add(base))
    };
    if reverse {
        if let Some(room) = frame_lists::room(heap, size)
            && let Ok(address) = take(state_slot, room)
        {
            frame_lists::took(address, size);
            return Some(address);
        }
    } else if let Some(buffer) = frame_tails::buffer_at(base)
        && let Some(room) = buffer.room(size)
        && let Ok(address) = take(state_slot, room)
    {
        unsafe { buffer.publish(address, size) };
        return Some(address);
    }
    let retries = match take(state_slot, size) {
        Ok(address) => return Some(address),
        Err(retries) => retries,
    };
    if heap == frame_lists::CARD_HEAP
        && let Some(spare) = frame_lists::CARD_TURNS.spare(base)
        && let Ok(address) = take(spare, size)
    {
        return Some(address);
    }
    larp_recomp::alloc::pressure::fallback(heap, size, retries);
    None
}

#[cold]
#[inline(never)]
fn frameheap_fallback(size: u64, reverse: u64, class: u64, align: u64, heap: u64) -> u64 {
    let trampoline = FRAMEHEAP_ALLOC_ORIG.load(Ordering::Acquire);
    assert_ne!(trampoline, 0, "missing frameheap trampoline");
    // SAFETY: installed before title execution with the stock five-argument ABI.
    let original: extern "system" fn(u64, u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(trampoline) };
    original(size, reverse, class, align, heap)
}

pub(crate) extern "system" fn frameheap_alloc_hook(
    size: u64,
    is_reverse: u64,
    class_idx: u64,
    caller_align: u64,
    heap_idx: u64,
) -> u64 {
    let class = (class_idx as u32) as usize;
    // SAFETY: `frameheap_align_table` holds `u64` alignment entries indexed by `class_idx`.
    let table_align =
        unsafe { *((FRAMEHEAP_ALIGN_TABLE.load(Ordering::Relaxed) + class * 8) as *const u64) };
    let Some(lcm) = frameheap_lcm_exact(table_align, caller_align) else {
        larp_recomp::alloc::pressure::fallback(heap_idx as u32 as usize, size as u32, 0);
        return frameheap_fallback(size, is_reverse, class_idx, caller_align, heap_idx);
    };

    let heap = (heap_idx as u32) as usize;
    // SAFETY: `g_frameheap` arrays are indexed by `heap_idx` (`u32`).
    let (delta, heap_base, state_slot) = unsafe {
        let bias = *((FRAMEHEAP_BIAS.load(Ordering::Relaxed) + heap * 4) as *const u32) as u64;
        let heap_base = *((FRAMEHEAP_BASE.load(Ordering::Relaxed) + heap * 8) as *const u64);
        let buf_base = *((FRAMEHEAP_BUFFERS.load(Ordering::Relaxed)
            + heap * FRAMEHEAP_BUFFER_STRIDE.load(Ordering::Relaxed))
            as *const u64);
        let state_slot = &*((FRAMEHEAP_STATE.load(Ordering::Relaxed) + heap * 8)
            as *const std::sync::atomic::AtomicU64);
        (
            bias.wrapping_add(heap_base).wrapping_sub(buf_base),
            heap_base,
            state_slot,
        )
    };

    let is_reverse_alloc = (is_reverse as u8) != 0;
    if crate::constant_slab::serves(heap, class, is_reverse_alloc)
        && let Some(offset) =
            crate::constant_slab::take(size as u32, |cursor| frameheap_align_up_exact(cursor, delta, lcm))
    {
        return u64::from(offset).wrapping_add(heap_base);
    }

    frameheap_take(state_slot, size as u32, is_reverse_alloc, delta, lcm, heap, heap_base)
        .unwrap_or_else(|| frameheap_fallback(size, is_reverse, class_idx, caller_align, heap_idx))
}

#[cfg(test)]
mod lc2_plus_ours_tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicU64};

    const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

    #[test]
    fn disabled_futex_and_heap_fallback_forward_original_arguments() {
        const CHILD: &str = "LARP_TEST_FALLBACK_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .env("LARP_JOB_FUTEX", "0")
                .env("LARP_SYSDEP_WAIT_MODE", "event")
                .output()
                .unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "{out:?}"
            );
            return;
        }

        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        extern "system" fn guest_wait(handle: usize) {
            unsafe { WaitForSingleObject(handle as _, 0) };
        }
        worker_events::init(true);
        assert!(!worker_events::active());
        let handle = unsafe { CreateEventW(std::ptr::null(), 0, 1, std::ptr::null()) };
        assert!(!handle.is_null());
        let slot = [0usize, 0, 0, handle as usize];
        SYSDEP_BASE.store(
            guest_wait as *const () as usize - 0x1784d0,
            Ordering::Release,
        );
        sysdep_worker_wait(slot.as_ptr() as usize);
        unsafe {
            assert_eq!(WaitForSingleObject(handle, 0), WAIT_TIMEOUT);
            CloseHandle(handle);
        }

        static CALLS: AtomicU32 = AtomicU32::new(0);
        static ARGS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
        extern "system" fn original(a: u64, b: u64, c: u64, d: u64, e: u64) -> u64 {
            for (out, arg) in ARGS.iter().zip([a, b, c, d, e]) {
                out.store(arg, Ordering::Relaxed);
            }
            CALLS.fetch_add(1, Ordering::Relaxed);
            0xaaaa_5555_3333_0000
        }
        let table = [0u64];
        FRAMEHEAP_ALIGN_TABLE.store(table.as_ptr() as usize, Ordering::Relaxed);
        FRAMEHEAP_ALLOC_ORIG.store(original as *const () as usize, Ordering::Release);
        let args = [1 << 35, 2 << 35, 3 << 35, 4 << 35, 5 << 35];
        let [a, b, c, d, e] = args;
        assert_eq!(frameheap_alloc_hook(a, b, c, d, e), 0xaaaa_5555_3333_0000);
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(ARGS.each_ref().map(|v| v.load(Ordering::Relaxed)), args);
    }

    #[repr(C, align(8))]
    struct MockCritSec {
        owner: AtomicU64,
        wait_sema: u64,
        recursion: u32,
        pad: [u32; 2],
        spin_cap: u32,
    }

    #[test]
    fn ttas_critical_section_recursion_and_slow_wait() {
        let mut cs = MockCritSec {
            owner: AtomicU64::new(CS_FREE_OWNER),
            wait_sema: 0,
            recursion: 0,
            pad: [0; 2],
            spin_cap: 16,
        };
        let addr = (&raw mut cs) as usize;
        acquire_critical_section_ttas(addr, 42, |_, _, _| unreachable!());
        assert_eq!(cs.owner.load(Ordering::Relaxed), (42u64 << 32) | 1);
        assert_eq!(cs.recursion, 1);
        acquire_critical_section_ttas(addr, 42, |_, _, _| unreachable!());
        assert_eq!(cs.recursion, 2);

        cs.owner.store((42u64 << 32) | 0x1234, Ordering::Relaxed);
        cs.recursion = u32::MAX;
        assert_eq!(try_cs(addr, 42), Ok(()));
        assert_eq!(cs.recursion, 0);
        assert_eq!(cs.owner.load(Ordering::Relaxed), (42u64 << 32) | 0x1234);

        let mut contended = MockCritSec {
            owner: AtomicU64::new((99u64 << 32) | 1),
            wait_sema: 0,
            recursion: 1,
            pad: [0; 2],
            spin_cap: 4,
        };
        let c_addr = (&raw mut contended) as usize;
        let mut slow_calls = 0u32;
        acquire_critical_section_ttas(c_addr, 77, |lock_ptr, tid, obs| {
            slow_calls += 1;
            assert_eq!(obs, (99u64 << 32) | 1);
            unsafe {
                (&*(lock_ptr as *const AtomicU64)).store(((tid as u64) << 32) | 1, Ordering::Release);
                *((lock_ptr + 0x10) as *mut u32) = 1;
            }
            0x101
        });
        assert_eq!(slow_calls, 1);
        acquire_critical_section_ttas(c_addr, 78, |_, _, _| {
            contended.owner.store(CS_FREE_OWNER, Ordering::Release);
            0x100
        });
        assert_eq!(contended.owner.load(Ordering::Relaxed), (78u64 << 32) | 1);
        assert_eq!(contended.recursion, 1);
    }

    #[test]
    fn frameheap_mixed_direction_race_and_relative_bias() {
        let slot = AtomicU64::new(8192u64 << 32);
        std::thread::scope(|scope| {
            for reverse in [true, false] {
                let slot = &slot;
                scope.spawn(move || {
                    for _ in 0..32 {
                        assert!(frameheap_bump_cas(slot, 128, reverse, 0, 128, 1, 0).is_ok());
                    }
                });
            }
        });
        assert_eq!(slot.load(Ordering::Relaxed), (4096u64 << 32) | 4096);
        assert_eq!(frameheap_bump_cas(&slot, 1, false, 0, 1, 1, 0), Err(0));
        slot.store(4096u64 << 32, Ordering::Relaxed);
        for reverse in [true, false] {
            let offset = frameheap_bump_cas(&slot, 17, reverse, 16, 48, 1, 0).unwrap();
            assert_eq!((offset + 16) % 48, 0);
        }
    }

    #[test]
    fn frameheap_lcm_and_bump_cas_match_exact() {
        assert_eq!(frameheap_lcm_exact(0x10, 0x100), Some(0x100));
        assert_eq!(frameheap_lcm_exact(0x30, 0x10), Some(0x30));
        assert_eq!(frameheap_lcm_exact(0x30, 0x20), Some(0x60));
        assert_eq!(frameheap_lcm_exact(0, 0x10), None);

        let slot = AtomicU64::new((4096u64 << 32) | 0x10);
        let off = frameheap_bump_cas(&slot, 0x40, false, 0, 0x100, 0, 0).unwrap();
        assert_eq!(off, 0x100);
        assert_eq!(slot.load(Ordering::Relaxed) as u32, 0x140);
        assert_eq!(frameheap_bump_cas(&slot, 8192, false, 0, 0x100, 0, 0), Err(0));
    }

    #[test]
    fn sharded_global_table_reentrant_same_and_distinct_shards_do_not_deadlock() {
        extern "system" fn leaf(_c: u64, b: u64) -> u64 {
            b.wrapping_add(1)
        }
        extern "system" fn nested_same_and_other(c: u64, b: u64) -> u64 {
            let same = global_table_bound_with_mode(true, b as usize, c, b, leaf);
            let other = global_table_bound_with_mode(true, 11, c, 11, leaf);
            same + other
        }
        let written = [0u8; 128];
        GLOBAL_TABLE_WRITTEN[0].store(written.as_ptr() as usize, Ordering::Relaxed);
        GLOBAL_TABLE_WRITTEN[1].store(62, Ordering::Relaxed);
        let r = global_table_bound_with_mode(true, 7, 0, 7, nested_same_and_other);
        assert_eq!(r, 8 + 12);
        assert_eq!(HELD_GLOBAL_SHARDS.get(), 0);
        // Builds with > 64 blocks fall back cleanly to the unsharded global lock.
        GLOBAL_TABLE_WRITTEN[1].store(128, Ordering::Relaxed);
        let r2 = global_table_bound_with_mode(true, 7, 0, 7, leaf);
        assert_eq!(r2, 8);
        GLOBAL_TABLE_WRITTEN[1].store(0, Ordering::Relaxed);
    }

    #[test]
    fn mpmc_pop_wraps_both_position_and_sequence() {
        let mut q = vec![0u64; 0x6008 / 8];
        let ptr = q.as_mut_ptr() as usize;
        unsafe {
            ((ptr + 4) as *mut u32).write(u32::MAX);
            ((ptr + 8 + 2047 * 4) as *mut u32).write(0);
            ((ptr + 0x2008 + 2047 * 8) as *mut u64).write(17);
            ((ptr + 8) as *mut u32).write(1);
            ((ptr + 0x2008) as *mut u64).write(19);
            assert_eq!(mpmc_pop_hook(ptr), 17);
            assert_eq!(((ptr + 8 + 2047 * 4) as *const u32).read(), 2047);
            assert_eq!(mpmc_pop_hook(ptr), 19);
            assert_eq!(mpmc_pop_hook(ptr), 0);
        }
    }

    #[test]
    fn mpmc_concurrent_producers_and_consumers_recycle_every_slot() {
        const JOBS: usize = 8192;
        let mut q = vec![0u64; 0x6008 / 8];
        let ptr = q.as_mut_ptr() as usize;
        let seq = |i: usize| unsafe { &*((ptr + 8 + 4 * i) as *const AtomicU32) };
        for i in 0..2048 {
            seq(i).store(i as u32, Ordering::Relaxed);
        }
        let next = AtomicU32::new(0);
        let seen = (0..JOBS)
            .map(|_| AtomicBool::new(false))
            .collect::<Vec<_>>();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    for _ in 0..JOBS / 2 {
                        let pos = next.fetch_add(1, Ordering::Relaxed);
                        let i = (pos & MPMC_RING_MASK) as usize;
                        while seq(i).load(Ordering::Acquire) != pos {
                            assert!(std::time::Instant::now() < deadline);
                            std::thread::yield_now();
                        }
                        unsafe { ((ptr + 0x2008 + i * 8) as *mut u64).write(pos as u64 + 1) };
                        seq(i).store(pos + 1, Ordering::Release);
                    }
                });
                scope.spawn(|| {
                    for _ in 0..JOBS / 2 {
                        loop {
                            let job = mpmc_pop_hook(ptr);
                            if job != 0 {
                                assert!(!seen[job as usize - 1].swap(true, Ordering::Relaxed));
                                break;
                            }
                            assert!(std::time::Instant::now() < deadline);
                            std::thread::yield_now();
                        }
                    }
                });
            }
        });
        assert!(seen.iter().all(|s| s.load(Ordering::Relaxed)));
        assert_eq!(mpmc_pop_hook(ptr), 0);
    }

    #[test]
    fn mpmc_pop_hook_drains_and_returns_zero_when_empty() {
        #[repr(C)]
        struct MockQueue {
            enqueue_pos: AtomicU32,
            dequeue_pos: AtomicU32,
            seqs: [AtomicU32; 2048],
            items: [u64; 2048],
        }
        let mut q = Box::new(MockQueue {
            enqueue_pos: AtomicU32::new(1),
            dequeue_pos: AtomicU32::new(0),
            seqs: std::array::from_fn(|i| AtomicU32::new(i as u32)),
            items: [0u64; 2048],
        });
        q.items[0] = 0xDEAD_BEEF;
        q.seqs[0].store(1, Ordering::Release);
        let ptr = (&raw mut *q) as usize;
        assert_eq!(mpmc_pop_hook(ptr), 0xDEAD_BEEF);
        assert_eq!(q.seqs[0].load(Ordering::Acquire), MPMC_RING_STRIDE);
        assert_eq!(mpmc_pop_hook(ptr), 0);
    }

    #[test]
    fn missing_title_tls_uses_the_thread_id_thunk() {
        extern "system" fn get_tid() -> u32 {
            731
        }
        assert_eq!(larp_loader::title_tls_index(), None);
        assert_eq!(title_tls_block(), None);
        let fixes = larp_game::hooks::hooks(RETAIL_BUILD).unwrap().spin_fixes.unwrap();
        let base = get_tid as *const () as usize - fixes.get_current_tid;
        let get = AtomicUsize::new(base + fixes.get_current_tid);
        let offset = AtomicUsize::new(4);
        assert_eq!(
            resolve_title_tid(u32::MAX, || unreachable!(), &offset, &get),
            731
        );
        assert_eq!(resolve_title_tid(1, || 0, &offset, &get), 731);
        let mut block = [0, u32::MAX];
        let array = [0, block.as_mut_ptr() as usize];
        let read = |index| resolve_title_tid(index, || array.as_ptr() as usize, &offset, &get);
        assert_eq!(read(0), 731);
        assert_eq!(read(1), 731);
        assert_eq!(block[1], 731);
        block[1] = 99;
        assert_eq!(read(1), 99);
        assert_eq!(block[1], 99);
    }
}

#[cfg(test)]
mod range_allocator_tests {
    use super::{RANGE_LOCK, SLOT_ENSURE, slot_ensuring};
    use std::sync::{Mutex, MutexGuard};
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

    #[derive(Debug, PartialEq, Eq)]
    enum Step {
        Enter(usize),
        Original { owner: u64, size: u64, slot: u64, depth: i64 },
        Leave(usize),
    }

    static STEPS: Mutex<Vec<Step>> = Mutex::new(Vec::new());
    static DEPTH: AtomicI64 = AtomicI64::new(0);
    static SERIAL: Mutex<()> = Mutex::new(());

    fn steps() -> MutexGuard<'static, Vec<Step>> {
        STEPS.lock().unwrap_or_else(|e| e.into_inner())
    }

    extern "system" fn enter(lock: usize) {
        DEPTH.fetch_add(1, Ordering::SeqCst);
        steps().push(Step::Enter(lock));
    }

    extern "system" fn leave(lock: usize) {
        DEPTH.fetch_sub(1, Ordering::SeqCst);
        steps().push(Step::Leave(lock));
    }

    extern "system" fn original(owner: u64, size: u64, slot: u64) -> u64 {
        let depth = DEPTH.load(Ordering::SeqCst);
        steps().push(Step::Original { owner, size, slot, depth });
        owner.wrapping_mul(31) ^ size.rotate_left(7) ^ slot
    }

    fn slots() -> [&'static AtomicUsize; 4] {
        [&SLOT_ENSURE, &RANGE_LOCK[0], &RANGE_LOCK[1], &RANGE_LOCK[2]]
    }

    fn installed_now() -> [usize; 4] {
        slots().map(|slot| slot.load(Ordering::Acquire))
    }

    struct Installed {
        before: [usize; 4],
    }

    impl Installed {
        fn new(_serial: &MutexGuard<'static, ()>, values: [usize; 4]) -> Self {
            let before = installed_now();
            for (slot, value) in slots().into_iter().zip(values) {
                slot.store(value, Ordering::Release);
            }
            Self { before }
        }
    }

    impl Drop for Installed {
        fn drop(&mut self) {
            for (slot, value) in slots().into_iter().zip(self.before) {
                slot.store(value, Ordering::Release);
            }
        }
    }

    #[test]
    fn slot_ensure_runs_whole_inside_one_hold_of_the_range_lock() {
        let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let outside = installed_now();
        let unrelated = [0x1111_0000, 0x2222_0000, 0x3333_0000, 0x4444_0000];
        let around = Installed::new(&serial, unrelated);

        let lock_word = 0u64;
        let token = &raw const lock_word as usize;
        let mocks = Installed::new(&serial, [
            original as *const () as usize,
            enter as *const () as usize,
            leave as *const () as usize,
            token,
        ]);
        steps().clear();
        DEPTH.store(0, Ordering::SeqCst);

        let (owner, size, slot) = (0x1_2345_6789, 0x40_0000, 0x7FF6_A5C3_9E48);
        let result = slot_ensuring(owner, size, slot);
        drop(mocks);
        let after_mocks = installed_now();
        drop(around);

        assert_eq!(result, owner.wrapping_mul(31) ^ size.rotate_left(7) ^ slot);
        assert_eq!(
            *steps(),
            [
                Step::Enter(token),
                Step::Original { owner, size, slot, depth: 1 },
                Step::Leave(token),
            ]
        );
        assert_eq!(DEPTH.load(Ordering::SeqCst), 0);
        assert_eq!(after_mocks, unrelated);
        assert_eq!(installed_now(), outside);
    }

    struct Hold {
        step: usize,
        lock_lea: usize,
        before_lock: &'static [u8],
        lock_call: usize,
        unlock_lea: usize,
        before_unlock: &'static [u8],
        unlock_branch: usize,
        unlock_op: u8,
        end: usize,
    }

    const HOLDS: [Hold; 5] = [
        Hold {
            step: 0xBC_04D0,
            lock_lea: 0xBC_04D8,
            before_lock: &[],
            lock_call: 0xBC_04DF,
            unlock_lea: 0xBC_04FD,
            before_unlock: &[0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E],
            unlock_branch: 0xBC_050A,
            unlock_op: 0xE9,
            end: 0xBC_0529,
        },
        Hold {
            step: 0xBC_0530,
            lock_lea: 0xBC_0539,
            before_lock: &[0x89, 0xD6],
            lock_call: 0xBC_0542,
            unlock_lea: 0xBC_0596,
            before_unlock: &[0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5F, 0x5E],
            unlock_branch: 0xBC_05A4,
            unlock_op: 0xE9,
            end: 0xBC_05A9,
        },
        Hold {
            step: 0xBC_05B0,
            lock_lea: 0xBC_05B8,
            before_lock: &[],
            lock_call: 0xBC_05BF,
            unlock_lea: 0xBC_05E8,
            before_unlock: &[0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E],
            unlock_branch: 0xBC_05F5,
            unlock_op: 0xE9,
            end: 0xBC_0635,
        },
        Hold {
            step: 0xBC_0670,
            lock_lea: 0xBC_067C,
            before_lock: &[0x44, 0x89, 0xCD, 0x44, 0x89, 0xC6, 0x89, 0xD7],
            lock_call: 0xBC_068B,
            unlock_lea: 0xBC_072C,
            before_unlock: &[0x48, 0x83, 0xC4, 0x30, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E],
            unlock_branch: 0xBC_073D,
            unlock_op: 0xE9,
            end: 0xBC_0742,
        },
        Hold {
            step: 0xBC_0750,
            lock_lea: 0xBC_0842,
            before_lock: &[0x88, 0x54, 0x24, 0x22, 0x44, 0x88, 0x44, 0x24, 0x23],
            lock_call: 0xBC_0852,
            unlock_lea: 0xBC_08DA,
            before_unlock: &[],
            unlock_branch: 0xBC_08E1,
            unlock_op: 0xE8,
            end: 0xBC_0A39,
        },
    ];

    const REACHED_FROM: [(usize, u8); 5] =
        [(0xBC_03A6, 0xE8), (0xBC_03B0, 0xE8), (0xBC_03D5, 0xE8), (0xBC_03F4, 0xE8), (0xBC_041E, 0xE9)];

    #[test]
    #[ignore = "requires LARP_TEST_SCARLETT_EXE pointing to the retail Scarlett PE binary"]
    fn every_step_slot_ensure_locks_takes_the_same_lock_the_detour_holds() {
        let exe = std::env::var("LARP_TEST_SCARLETT_EXE").expect("set LARP_TEST_SCARLETT_EXE");
        let image = std::fs::read(exe).expect("read the PE image");
        assert_eq!(blake3::hash(&image).to_hex().as_str(), RETAIL_BUILD);
        let info = larp_pe::ImageInfo::parse(&image).expect("parse the PE image");
        let bytes = |rva: usize, len: usize| -> &[u8] {
            let at = info
                .rva_to_file_offset(u32::try_from(rva).unwrap())
                .unwrap_or_else(|| panic!("rva {rva:#x} outside the image")) as usize;
            &image[at..at + len]
        };
        let rel32 = |rva: usize, len: usize| -> usize {
            let disp = i32::from_le_bytes(bytes(rva + len - 4, 4).try_into().unwrap());
            (rva + len).wrapping_add_signed(disp as isize)
        };
        let branch = |rva: usize, op: u8| -> usize {
            assert_eq!(bytes(rva, 1), [op], "title+{rva:#x} is not a {op:#04x} rel32 branch");
            rel32(rva, 5)
        };
        let lea_rcx = |rva: usize| -> usize {
            assert_eq!(bytes(rva, 3), [0x48, 0x8D, 0x0D], "title+{rva:#x} is not lea rcx,[rip+d]");
            rel32(rva, 7)
        };
        let functions: Vec<(usize, usize)> = {
            let exceptions = larp_pe::layout::data_directory_offset(&image, 3).expect("exception directory");
            let field = |at: usize| larp_pe::layout::read_u32(&image, at).expect("exception directory entry") as usize;
            bytes(field(exceptions), field(exceptions + 4))
                .chunks_exact(12)
                .map(|entry| {
                    let word = |at: usize| u32::from_le_bytes(entry[at..at + 4].try_into().unwrap()) as usize;
                    (word(0), word(4))
                })
                .collect()
        };
        let function_at = |rva: usize| {
            let mut holding = functions.iter().copied().filter(|&(begin, end)| (begin..end).contains(&rva));
            let first = holding.next();
            assert_eq!(holding.next(), None, "title+{rva:#x} lies in more than one function entry");
            first
        };

        let hooks = larp_game::hooks::hooks(RETAIL_BUILD).expect("retail hooks");
        let r = hooks.range_allocator.expect("range allocator offsets");
        let f = r.slot_ensure;
        assert_eq!((f.rva, f.entry.len()), (0xBC_0380, 8));
        assert_eq!(function_at(f.rva), Some((0xBC_0380, 0xBC_0442)));
        assert_eq!(bytes(f.rva, f.entry.len()), f.entry);
        let lock = hooks.spin_fixes.expect("spin fix offsets").critical_lock;
        assert_eq!(r.lock_fn, lock.rva);
        assert_eq!(bytes(lock.rva, lock.entry.len()), lock.entry);
        assert_eq!(bytes(r.unlock_fn, 6), [0x48, 0x8B, 0x01, 0xFF, 0x49, 0x10]);

        for (hold, &(from, op)) in HOLDS.iter().zip(&REACHED_FROM) {
            let step = hold.step;
            assert_eq!(function_at(from), function_at(f.rva), "title+{from:#x} is outside slot_ensure");
            assert_eq!(branch(from, op), step, "slot_ensure does not reach title+{step:#x}");
            assert_eq!(function_at(step), Some((step, hold.end)), "title+{step:#x} is not a function ending at {:#x}", hold.end);
            for site in [hold.lock_lea, hold.lock_call, hold.unlock_lea, hold.unlock_branch, hold.unlock_branch + 4] {
                assert_eq!(function_at(site), function_at(step), "title+{step:#x} holds outside itself at {site:#x}");
            }

            assert_eq!(lea_rcx(hold.lock_lea), r.lock, "title+{step:#x} locks another object");
            assert_eq!(hold.lock_lea + 7 + hold.before_lock.len(), hold.lock_call);
            assert_eq!(bytes(hold.lock_lea + 7, hold.before_lock.len()), hold.before_lock);
            assert_eq!(branch(hold.lock_call, 0xE8), r.lock_fn, "title+{step:#x} does not take the range lock");

            assert!(hold.lock_call < hold.unlock_lea);
            assert_eq!(lea_rcx(hold.unlock_lea), r.lock, "title+{step:#x} unlocks another object");
            assert_eq!(hold.unlock_lea + 7 + hold.before_unlock.len(), hold.unlock_branch);
            assert_eq!(bytes(hold.unlock_lea + 7, hold.before_unlock.len()), hold.before_unlock);
            assert_eq!(
                branch(hold.unlock_branch, hold.unlock_op),
                r.unlock_fn,
                "title+{step:#x} does not release the range lock"
            );
        }
    }
}

#[cfg(test)]
mod sysdep_linked_recheck_tests {
    use super::{job_futex_enabled, sysdep_worker_wait};
    use crate::thread_policy::linked_recheck_enabled;
    use crate::thread_policy::sysdep_fake::{Pool, Worker};

    fn sleeper(linked: &Pool) -> (Pool, Worker) {
        assert!(
            job_futex_enabled() && linked_recheck_enabled(),
            "run with LARP_JOB_FUTEX and LARP_SYSDEP_LINKED_RECHECK unset or 1"
        );
        let local = Pool::new(1);
        local.link_to(Some(linked));
        let worker = Worker::of(Some(&local));
        worker.set_awake(0);
        (local, worker)
    }

    #[test]
    fn a_worker_about_to_sleep_stays_awake_for_a_published_linked_job() {
        let linked = Pool::new(1);
        let (_local, worker) = sleeper(&linked);
        linked.push(1, 0xABC);
        sysdep_worker_wait(worker.at());
        assert_eq!(worker.awake(), 1);
        assert_eq!(linked.pop(1), Some(0xABC));
    }

    #[test]
    fn a_worker_with_only_an_unpublished_linked_slot_goes_to_sleep() {
        let linked = Pool::new(1);
        let (_local, worker) = sleeper(&linked);
        let _pos = linked.reserve(0);
        sysdep_worker_wait(worker.at());
        assert_eq!(worker.awake(), 0);
    }

    #[test]
    fn a_worker_whose_pool_is_unlinked_goes_to_sleep() {
        let linked = Pool::new(1);
        let (local, worker) = sleeper(&linked);
        linked.push(0, 1);
        local.link_to(None);
        sysdep_worker_wait(worker.at());
        assert_eq!(worker.awake(), 0);
    }

    #[test]
    fn ttas_spin_cap_calibrates_intel_pause_and_honors_override() {
        use super::{CS_TTAS_SPIN_CAP_DEFAULT, CS_TTAS_SPIN_CAP_INTEL_DEFAULT, resolve_cs_ttas_spin_cap};
        // AMD / non-hybrid pre-12th-gen Intel keeps 1024.
        assert_eq!(resolve_cs_ttas_spin_cap(None, false), (None, CS_TTAS_SPIN_CAP_DEFAULT));
        assert_eq!(CS_TTAS_SPIN_CAP_DEFAULT, 1024);
        // Intel hybrid / 12th+ gen defaults to 512.
        assert_eq!(resolve_cs_ttas_spin_cap(None, true), (None, CS_TTAS_SPIN_CAP_INTEL_DEFAULT));
        assert_eq!(CS_TTAS_SPIN_CAP_INTEL_DEFAULT, 512);
        // Explicit LARP_TTAS_SPIN_CAP overrides both.
        assert_eq!(resolve_cs_ttas_spin_cap(Some("1024"), true), (Some(1024), 512));
        assert_eq!(resolve_cs_ttas_spin_cap(Some(" 256 "), false), (Some(256), 1024));
        assert_eq!(resolve_cs_ttas_spin_cap(Some("0"), true), (Some(0), 512));
        // Out-of-range or invalid values fall back to the CPU default.
        assert_eq!(resolve_cs_ttas_spin_cap(Some("20000"), true), (None, 512));
        assert_eq!(resolve_cs_ttas_spin_cap(Some("bad"), false), (None, 1024));
    }
}

#[cfg(test)]
mod frame_ring_tests {
    use super::{
        FRAME_RING_MAX_PAGES, FRAME_RING_MAX_POOL_BYTES, FRAME_RING_MIN_PAGES,
        parse_frame_ring_config, resolve_frame_ring_values,
    };

    #[test]
    fn env_parsing_defaults_off_and_clamps_to_safe_bounds() {
        // Unset or zero disables the hook completely.
        assert_eq!(parse_frame_ring_config(None, None), (None, vec![]));
        assert_eq!(parse_frame_ring_config(Some("0"), Some("0")), (None, vec![]));
        assert_eq!(parse_frame_ring_config(Some("off"), Some("false")), (None, vec![]));
        assert_eq!(parse_frame_ring_config(Some(" "), Some("")), (None, vec![]));

        // Valid pages in range.
        let (cfg, warns) = parse_frame_ring_config(Some("255"), None);
        assert!(warns.is_empty());
        let cfg = cfg.expect("active");
        assert_eq!(cfg.pages, Some(255));
        assert_eq!(cfg.pages_clamped_from, None);
        assert_eq!(cfg.page_bytes, None);

        // Pages above 255 clamp to the 8-bit packed quota ceiling (255).
        let (cfg, warns) = parse_frame_ring_config(Some("512"), None);
        assert!(warns.is_empty());
        let cfg = cfg.expect("active");
        assert_eq!(cfg.pages, Some(FRAME_RING_MAX_PAGES));
        assert_eq!(cfg.pages_clamped_from, Some(512));

        // Pages below 32 clamp up to 32.
        let (cfg, warns) = parse_frame_ring_config(Some("8"), None);
        assert!(warns.is_empty());
        let cfg = cfg.expect("active");
        assert_eq!(cfg.pages, Some(FRAME_RING_MIN_PAGES));
        assert_eq!(cfg.pages_clamped_from, Some(8));

        // Page size rounds up to 64 KiB and clamps to 64..=4096 KiB.
        let (cfg, warns) = parse_frame_ring_config(None, Some("200"));
        assert!(warns.is_empty());
        let cfg = cfg.expect("active");
        assert_eq!(cfg.page_bytes, Some(256 * 1024));
        assert_eq!(cfg.page_kb_adjusted_from, Some(200));

        let (cfg, warns) = parse_frame_ring_config(None, Some("8192"));
        assert!(warns.is_empty());
        let cfg = cfg.expect("active");
        assert_eq!(cfg.page_bytes, Some(4096 * 1024));
        assert_eq!(cfg.page_kb_adjusted_from, Some(8192));

        // Invalid values warn without enabling an override.
        let (cfg, warns) = parse_frame_ring_config(Some("bogus"), Some("nope"));
        assert!(cfg.is_none());
        assert_eq!(warns.len(), 2);
    }

    #[test]
    fn resolve_preserves_stock_and_enforces_256_mib_pool_budget() {
        // Stock title values: 216 pages x 128 KiB = 27 MiB.
        let (cfg, _) = parse_frame_ring_config(None, Some("512"));
        let (pages, bytes, capped) = resolve_frame_ring_values(216, 128 * 1024, cfg.unwrap());
        assert_eq!(pages, 216);
        assert_eq!(bytes, 512 * 1024);
        assert!(!capped);
        assert_eq!(u64::from(pages) * u64::from(bytes), 108 * 1024 * 1024);

        // 255 pages x 1024 KiB = 255 MiB fits cleanly under 256 MiB.
        let (cfg, _) = parse_frame_ring_config(Some("255"), Some("1024"));
        let (pages, bytes, capped) = resolve_frame_ring_values(216, 128 * 1024, cfg.unwrap());
        assert_eq!(pages, 255);
        assert_eq!(bytes, 1024 * 1024);
        assert!(!capped);
        assert!(u64::from(pages) * u64::from(bytes) <= FRAME_RING_MAX_POOL_BYTES);

        // 216 pages x 2048 KiB (432 MiB) caps page size down to 64 KiB multiple <= 256 MiB.
        let (cfg, _) = parse_frame_ring_config(None, Some("2048"));
        let (pages, bytes, capped) = resolve_frame_ring_values(216, 128 * 1024, cfg.unwrap());
        assert_eq!(pages, 216);
        assert!(capped);
        assert_eq!(bytes % (64 * 1024), 0);
        assert!(u64::from(pages) * u64::from(bytes) <= FRAME_RING_MAX_POOL_BYTES);
        assert!(u64::from(pages) * u64::from(bytes) < u64::from(u32::MAX));

        // 64 pages x 4096 KiB = 256 MiB exact fit.
        let (cfg, _) = parse_frame_ring_config(Some("64"), Some("4096"));
        let (pages, bytes, capped) = resolve_frame_ring_values(216, 128 * 1024, cfg.unwrap());
        assert_eq!(pages, 64);
        assert_eq!(bytes, 4096 * 1024);
        assert!(!capped);
        assert_eq!(u64::from(pages) * u64::from(bytes), FRAME_RING_MAX_POOL_BYTES);

        // Zero stock fields use the title's FUN_145c5ff00 fallbacks (32 pages, 256 KiB).
        let (cfg, _) = parse_frame_ring_config(Some("128"), None);
        let (pages, bytes, capped) = resolve_frame_ring_values(0, 0, cfg.unwrap());
        assert_eq!(pages, 128);
        assert_eq!(bytes, 256 * 1024);
        assert!(!capped);
    }

}

#[cfg(test)]
mod dyn_compaction_tests {
    use super::{parse_opt_in};

    #[test]
    fn tlas_audit_decodes_the_titles_create_word() {
        let lists = [0x1000u64, 0x2000, 0x3000];
        let word = (2 << 26) | 0x1000_0000 | 4867;
        let create = super::tlas_create(word, 1 << 1, 0x2000, 3, |i| lists[i as usize]);
        assert_eq!(create, super::TlasCreate { scene: Some(1), partition: Some(1), instances: 4867, flags: 0b0110 });
        let unknown = super::tlas_create(0xC000_0001, 0, 0x4000, 3, |i| lists[i as usize]);
        assert_eq!(unknown, super::TlasCreate { scene: None, partition: None, instances: 1, flags: 0b11_0000 });
        let capped = super::tlas_create(1, 1, 0x9999, u32::MAX, |i| u64::from(i) + 0x9999 - 64);
        assert_eq!(capped.scene, None, "the scene search stops at the audit's bound");
    }

    #[test]
    fn opt_in_levers_are_off_unless_asked() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("no")] {
            assert!(!parse_opt_in(off), "{off:?}");
        }
        for on in [Some("1"), Some(" 1 "), Some("true"), Some("ON")] {
            assert!(parse_opt_in(on), "{on:?}");
        }
    }

}
