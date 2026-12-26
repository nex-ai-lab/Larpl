//! Direct startup of a Windows-owned Native-VI image. The hosted executable
//! keeps its own installer and CLI in main.rs.
#![cfg(windows)]

mod advisor;
mod agility;
#[path = "native/async_lend.rs"]
pub(crate) mod async_lend;
#[path = "native/async_order_ring.rs"]
pub(crate) mod async_order_ring;
#[path = "native/audio_cmd_ring.rs"]
mod audio_cmd_ring;
mod buffer_deadline;
mod bench_route;
mod constant_slab;
mod constant_uploads;
#[path = "native/copyback.rs"]
mod copyback;
mod direct;
mod cpu_guard;
#[path = "native/char_graph.rs"]
mod char_graph;
#[path = "native/heap_events.rs"]
mod heap_events;
#[path = "native/hooks.rs"]
mod hooks;
mod frustum;
mod host_name;
#[path = "native/jobpool.rs"]
mod jobpool;
#[path = "native/letterbox.rs"]
mod letterbox;
#[path = "native/loading_guard.rs"]
mod loading_guard;
#[path = "native/mesh_producer.rs"]
mod mesh_producer;
#[path = "native/mips.rs"]
mod mips;
mod mods;
pub mod nvprofile;
mod pc_binds;
mod phone_exposure;
#[path = "native/pieces.rs"]
mod pieces;
#[path = "native/poolfix.rs"]
mod poolfix;
#[path = "native/poolfull.rs"]
mod poolfull;
mod prompt_switch;
mod rain;
#[path = "native/run.rs"]
mod run;
#[cfg(test)]
#[path = "native/flag_child.rs"]
mod flag_child;
#[path = "native/spawn_spot.rs"]
mod spawn_spot;
#[path = "native/subrender.rs"]
mod subrender;
mod thread_policy;
#[path = "native/title_opt.rs"]
mod title_opt;
#[path = "native/tupdate_trace.rs"]
mod tupdate_trace;
#[path = "native/vehfree.rs"]
mod vehfree;
mod vehlock;
#[path = "native/weather.rs"]
mod weather;
#[path = "native/worker_poll.rs"]
mod worker_poll;
mod xbox_rip;

/// The process's global allocator: mimalloc v3 (bundled by `mimalloc`, no
/// CRT `malloc` override) so multi-threaded translation and recording avoid
/// Windows system-heap lock contention (PR #2100).
#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "diagnostics")]
#[global_allocator]
static HEAP: larp_gpu::Counting<mimalloc::MiMalloc> = larp_gpu::Counting(mimalloc::MiMalloc);

// mimalloc v3 reads its large-page option from its .CRT$XLB callback.
const MI_OPTION_ALLOW_LARGE_OS_PAGES: std::ffi::c_int = 6;
const MI_OPTION_ARENA_RESERVE: std::ffi::c_int = 23;

#[cfg(all(windows, target_env = "msvc"))]
unsafe extern "C" {
    fn mi_option_set_default(option: std::ffi::c_int, value: std::ffi::c_long);
}

#[cfg(all(windows, target_env = "msvc"))]
unsafe extern "system" fn large_pages_before_mimalloc(
    _: *mut std::ffi::c_void,
    reason: u32,
    _: *mut std::ffi::c_void,
) {
    const DLL_PROCESS_ATTACH: u32 = 1;
    if reason != DLL_PROCESS_ATTACH {
        return;
    }
    let decision = larp_core::large_pages::decide_mimalloc_before_crt();
    if decision.sets_large_pages() {
        // SAFETY: option 6 is allow_large_os_pages in the pinned v3 ABI.
        // This only writes the option default. An explicit mimalloc env value
        // wins, and mimalloc itself enables the privilege during its OS init.
        unsafe { mi_option_set_default(MI_OPTION_ALLOW_LARGE_OS_PAGES, 1) };
    }
}

// After the CRT's .CRT$XLA sentinel, before mimalloc's .CRT$XLB entry.
// Windows runs this for both a loaded DLL and an executable.
#[cfg(all(windows, target_env = "msvc"))]
#[used]
#[unsafe(link_section = ".CRT$XLAA")]
static LARGE_PAGES_TLS_CALLBACK: unsafe extern "system" fn(*mut std::ffi::c_void, u32, *mut std::ffi::c_void) =
    large_pages_before_mimalloc;

#[cfg(test)]
mod mimalloc_allocator_tests {
    #[test]
    fn mimalloc_global_allocator_round_trips_and_large_pages_default_off() {
        let mut buf: Vec<u64> = Vec::with_capacity(4096);
        for i in 0..4096u64 {
            buf.push(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        }
        assert_eq!(buf[4095], 4095u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        if std::env::var_os("LARP_LARGE_PAGES").is_none()
            && std::env::var_os("LARP_OPT_ACTIVE").is_none()
        {
            assert!(!larp_core::large_pages::is_active());
            assert!(!larp_core::large_pages::status().mimalloc_enabled);
        }
    }
}

const MI_OPTION_PURGE_DELAY: std::ffi::c_int = 15;
const MI_DEFAULT_PURGE_DELAY_MS: std::ffi::c_long = 1000;
const LOW_RAM_PURGE_DELAY_MS: std::ffi::c_long = 10;
const LOW_RAM_MOST_GIB: u64 = 16;
const BIG_RAM_PURGE_DELAY_MS: std::ffi::c_long = 2000;
const BIG_RAM_LEAST_GIB: u64 = 31;

unsafe extern "C" {
    fn mi_option_get(option: std::ffi::c_int) -> std::ffi::c_long;
    fn mi_option_set(option: std::ffi::c_int, value: std::ffi::c_long);
    fn mi_collect(force: bool);
    fn mi_manage_os_memory_ex(
        start: *mut std::ffi::c_void,
        size: usize,
        is_committed: bool,
        is_pinned: bool,
        is_zero: bool,
        numa_node: std::ffi::c_int,
        exclusive: bool,
        arena_id: *mut *mut std::ffi::c_void,
    ) -> bool;
}

fn manage_mimalloc_arena(start: std::ptr::NonNull<u8>, len: usize) -> Option<std::ptr::NonNull<std::ffi::c_void>> {
    let mut arena_id = std::ptr::null_mut();
    let managed = unsafe { mi_manage_os_memory_ex(start.as_ptr().cast(), len, true, true, true, -1, false, &mut arena_id) };
    managed.then_some(std::ptr::NonNull::new(arena_id)).flatten()
}

fn register_mimalloc_arena(start: std::ptr::NonNull<u8>, len: usize) -> bool {
    manage_mimalloc_arena(start, len).is_some()
}

fn explicit_purge_delay() -> Option<String> {
    ["MIMALLOC_PURGE_DELAY", "MIMALLOC_RESET_DELAY"]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok())
        .find(|value| !value.trim().is_empty())
}

fn tuned_purge_delay(explicit: Option<&str>, ram_gib: Option<u64>) -> Option<std::ffi::c_long> {
    match (explicit, ram_gib) {
        (None, Some(gib)) if (1..=LOW_RAM_MOST_GIB).contains(&gib) => Some(LOW_RAM_PURGE_DELAY_MS),
        (None, Some(gib)) if gib >= BIG_RAM_LEAST_GIB => Some(BIG_RAM_PURGE_DELAY_MS),
        _ => None,
    }
}

#[cfg(windows)]
fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullTotalPhys >> 30)
}

#[cfg(not(windows))]
fn total_ram_gib() -> Option<u64> {
    None
}

enum PurgeDelay {
    Tuned { ram_gib: u64, ms: std::ffi::c_long },
    Kept,
    Unexpected { found: std::ffi::c_long },
}

fn tune_mimalloc_purge_delay() -> PurgeDelay {
    let ram_gib = total_ram_gib();
    let Some(ms) = tuned_purge_delay(explicit_purge_delay().as_deref(), ram_gib) else {
        return PurgeDelay::Kept;
    };
    let found = unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) };
    if found != MI_DEFAULT_PURGE_DELAY_MS {
        return PurgeDelay::Unexpected { found };
    }
    unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, ms) };
    PurgeDelay::Tuned { ram_gib: ram_gib.unwrap_or_default(), ms }
}

fn report_mimalloc_purge_delay(tuned: &PurgeDelay) {
    match *tuned {
        PurgeDelay::Tuned { ram_gib, ms } => {
            tracing::info!(ram_gib, purge_delay_ms = ms, "mimalloc: purge_delay tuned for host RAM (MIMALLOC_PURGE_DELAY unset)")
        }
        PurgeDelay::Unexpected { found } => tracing::warn!(
            found,
            expected = MI_DEFAULT_PURGE_DELAY_MS,
            "mimalloc: purge_delay option did not read its default; left unchanged"
        ),
        PurgeDelay::Kept => {}
    }
}

fn report_mimalloc_large() {
    let arena_reserve_kib = unsafe { mi_option_get(MI_OPTION_ARENA_RESERVE) };
    let allow_large_os_pages = unsafe { mi_option_get(MI_OPTION_ALLOW_LARGE_OS_PAGES) };
    let arena = larp_core::large_pages::mimalloc_arena();
    let proof = arena.map_or_else(larp_core::large_pages::LargePageProof::default, |a| {
        larp_core::large_pages::verify_large_page_va(a.base as *const u8, a.len)
    });
    tracing::info!(
        mimalloc_large = larp_core::large_pages::mimalloc_large_decision().label(),
        allow_large_os_pages,
        arena_reserve_kib,
        auto_arena_mib = arena.map_or(0, |a| a.len >> 20),
        auto_arena_large_slots = proof.large_slots,
        auto_arena_sampled_slots = proof.total_4k_slots,
        "mimalloc: large pages (env before the CRT, one bounded arena after it)"
    );
}

type WorkingSetSample = (&'static str, u64);

#[cfg(windows)]
fn private_working_set() -> Option<WorkingSetSample> {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        _page_faults: u32,
        _sizes: [usize; 6],
        pagefile: usize,
        _peak_pagefile: usize,
        _private_usage: usize,
        private_working_set: usize,
        _shared_commit: u64,
    }
    const SHORT_FORM: u32 = 72;
    unsafe extern "system" {
        fn K32GetProcessMemoryInfo(process: windows_sys::Win32::Foundation::HANDLE, counters: *mut Counters, cb: u32) -> i32;
    }
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0;
    if filled && c.private_working_set != 0 {
        return Some(("private_ws", c.private_working_set as u64));
    }
    c = Counters { cb: SHORT_FORM, ..Default::default() };
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, SHORT_FORM) } != 0;
    filled.then_some(("pagefile", c.pagefile as u64))
}

#[cfg(not(windows))]
fn private_working_set() -> Option<WorkingSetSample> {
    None
}

fn comparable_samples(
    before: Option<WorkingSetSample>,
    after: Option<WorkingSetSample>,
) -> Option<(&'static str, u64, u64)> {
    let ((counter, before), (after_counter, after)) = (before?, after?);
    (counter == after_counter).then_some((counter, before, after))
}

fn post_warmup_mimalloc_collect() {
    let before = private_working_set();
    unsafe { mi_collect(true) };
    match comparable_samples(before, private_working_set()) {
        Some((counter, before, after)) => tracing::info!(
            counter,
            ws_before_mb = before >> 20,
            ws_after_mb = after >> 20,
            freed_mb = before.saturating_sub(after) >> 20,
            "mimalloc: post-warmup mi_collect(true)"
        ),
        None => tracing::info!("mimalloc: post-warmup mi_collect(true); working-set samples not comparable"),
    }
}

#[cfg(test)]
mod mimalloc_option_tests {
    use super::*;

    const MI_DEFAULT_ARENA_RESERVE_KIB: std::ffi::c_long = 1024 * 1024;

    #[test]
    fn purge_delay_option_index_reads_its_default_and_round_trips() {
        let original = unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) };
        if explicit_purge_delay().is_none() {
            assert_eq!(original, MI_DEFAULT_PURGE_DELAY_MS);
        }
        unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, 37) };
        assert_eq!(unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) }, 37);
        unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, original) };
        assert_eq!(unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) }, original);
        drop(vec![1u8; 4 << 20]);
        unsafe { mi_collect(true) };
    }

    #[test]
    fn purge_delay_drops_to_10_ms_up_to_16_gib_and_rises_to_2000_ms_from_32_gib() {
        for (explicit, ram, tuned) in [
            (None, Some(8), Some(10)),
            (None, Some(15), Some(10)),
            (None, Some(16), Some(10)),
            (None, Some(17), None),
            (None, Some(23), None),
            (None, Some(30), None),
            (None, Some(31), Some(2000)),
            (None, Some(63), Some(2000)),
            (None, Some(0), None),
            (None, None, None),
            (Some("1000"), Some(15), None),
            (Some("0"), Some(8), None),
            (Some("1000"), Some(31), None),
        ] {
            assert_eq!(tuned_purge_delay(explicit, ram), tuned, "{explicit:?} {ram:?}");
        }
    }

    fn large_page_env_unset() -> bool {
        ["MIMALLOC_ALLOW_LARGE_OS_PAGES", "MIMALLOC_LARGE_OS_PAGES", "LARP_LARGE_PAGES", "LARP_OPT_ACTIVE", "MIMALLOC_ARENA_EAGER_COMMIT"]
            .iter()
            .all(|name| std::env::var_os(name).is_none())
    }

    #[test]
    fn arena_reserve_keeps_its_kib_default_whatever_the_decision() {
        let decision = larp_core::large_pages::mimalloc_large_decision();
        if cfg!(all(windows, target_env = "msvc")) {
            assert_ne!(decision, larp_core::large_pages::MimallocLarge::Undecided);
        }
        let found = unsafe { mi_option_get(MI_OPTION_ARENA_RESERVE) };
        if std::env::var_os("MIMALLOC_ARENA_RESERVE").is_none() {
            assert_eq!(found, MI_DEFAULT_ARENA_RESERVE_KIB, "{decision:?}");
        }
    }

    #[cfg(all(windows, target_env = "msvc"))]
    #[test]
    fn crt_callback_never_probes_or_sets_large_pages_when_the_env_is_unset() {
        if !large_page_env_unset() {
            return;
        }
        assert_eq!(larp_core::large_pages::mimalloc_large_decision(), larp_core::large_pages::MimallocLarge::AutoPending);
        assert!(!larp_core::large_pages::privilege_probed_before_crt());
        assert_eq!(unsafe { mi_option_get(MI_OPTION_ALLOW_LARGE_OS_PAGES) }, 0);
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualQuery,
    };

    unsafe extern "C" {
        fn mi_arena_area(arena_id: *mut std::ffi::c_void, size: *mut usize) -> *mut std::ffi::c_void;
        fn mi_arena_contains(arena_id: *mut std::ffi::c_void, p: *const std::ffi::c_void) -> bool;
        fn mi_heap_new_in_arena(arena_id: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
        fn mi_heap_malloc(heap: *mut std::ffi::c_void, size: usize) -> *mut std::ffi::c_void;
        fn mi_heap_delete(heap: *mut std::ffi::c_void);
        fn mi_free(p: *mut std::ffi::c_void);
        fn mi_reserve_os_memory_ex(
            size: usize,
            commit: bool,
            allow_large: bool,
            exclusive: bool,
            arena_id: *mut *mut std::ffi::c_void,
        ) -> std::ffi::c_int;
    }

    fn normal_region(len: usize) -> std::ptr::NonNull<u8> {
        let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        std::ptr::NonNull::new(p.cast::<u8>()).expect("normal committed region")
    }

    fn query(at: usize) -> MEMORY_BASIC_INFORMATION {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        assert_ne!(n, 0, "VirtualQuery {at:#x}");
        info
    }

    fn committed_in_allocation(at: usize) -> usize {
        let base = query(at).AllocationBase as usize;
        let (mut cursor, mut committed) = (base, 0usize);
        loop {
            let info = query(cursor);
            if info.AllocationBase as usize != base || info.RegionSize == 0 {
                return committed;
            }
            if info.State == MEM_COMMIT {
                committed += info.RegionSize;
            }
            cursor += info.RegionSize;
        }
    }

    #[test]
    fn mimalloc_manages_a_registered_committed_region_as_an_arena() {
        const LEN: usize = 64 << 20;
        let region = normal_region(LEN);
        let id = manage_mimalloc_arena(region, LEN).expect("mi_manage_os_memory_ex accepts a 64 MiB region");
        let mut size = 0usize;
        let area = unsafe { mi_arena_area(id.as_ptr(), &mut size) };
        assert_eq!((area as usize, size), (region.as_ptr() as usize, LEN));
        let heap = unsafe { mi_heap_new_in_arena(id.as_ptr()) };
        assert!(!heap.is_null());
        let block = unsafe { mi_heap_malloc(heap, 1 << 20) };
        assert!(!block.is_null());
        assert!(unsafe { mi_arena_contains(id.as_ptr(), block) });
        assert!((region.as_ptr() as usize..region.as_ptr() as usize + LEN).contains(&(block as usize)));
        unsafe {
            mi_free(block);
            mi_heap_delete(heap);
        }
    }

    #[test]
    fn a_region_mimalloc_refuses_is_released_by_the_arming_path() {
        const SMALL: usize = 1 << 20;
        let granted = || larp_core::large_pages::classify_privilege_outcome(true, 0, larp_core::large_pages::DEFAULT_LARGE_PAGE_BYTES);
        let roomy = || Some((32 * 1024, 16 << 30));
        let base = std::cell::Cell::new(0usize);
        let (decision, arena) = larp_core::large_pages::arm_mimalloc_arena_with(
            larp_core::large_pages::MimallocLarge::AutoPending,
            granted,
            roomy,
            |_| {
                let region = normal_region(SMALL);
                base.set(region.as_ptr() as usize);
                Some(region)
            },
            |start, _| register_mimalloc_arena(start, SMALL),
            |start| unsafe {
                VirtualFree(start.as_ptr().cast(), 0, MEM_RELEASE);
            },
        );
        assert_eq!(decision.label(), "auto-off(register_failed)");
        assert_eq!(arena, None);
        assert_ne!(base.get(), 0);
        assert_eq!(query(base.get()).State, MEM_FREE);
    }

    #[test]
    fn growth_past_eight_arenas_stays_pageable_and_commits_on_demand() {
        if !large_page_env_unset() {
            return;
        }
        assert_eq!(unsafe { mi_option_get(MI_OPTION_ALLOW_LARGE_OS_PAGES) }, 0);
        for _ in 0..9 {
            let mut id = std::ptr::null_mut();
            assert_eq!(unsafe { mi_reserve_os_memory_ex(32 << 20, false, true, true, &mut id) }, 0);
            let mut size = 0usize;
            let area = unsafe { mi_arena_area(id, &mut size) } as usize;
            assert!(size >= 32 << 20);
            assert!(committed_in_allocation(area) < size / 2, "an uncommitted arena stays mostly reserved");
        }
        const BIG: usize = 1100 << 20;
        let layout = std::alloc::Layout::from_size_align(BIG, 1 << 16).unwrap();
        let block = unsafe { std::alloc::alloc(layout) };
        assert!(!block.is_null());
        let committed = committed_in_allocation(block as usize);
        let proof = larp_core::large_pages::verify_large_page_va(block, BIG);
        unsafe { std::alloc::dealloc(block, layout) };
        assert!(committed < BIG + (256 << 20), "arena grown past eight arenas committed {} MiB up front", committed >> 20);
        assert_eq!(proof.large_slots, 0, "{proof:?}");
    }

    #[test]
    fn the_post_warmup_collect_runs_and_reads_the_working_set() {
        let held: Vec<Vec<u8>> = (0..64).map(|i| vec![i as u8; 64 << 10]).collect();
        drop(held);
        post_warmup_mimalloc_collect();
        if cfg!(windows) {
            assert!(private_working_set().is_some_and(|(_, bytes)| bytes > 0));
        }
    }

    #[test]
    fn working_set_samples_compare_only_when_both_read_one_counter() {
        assert_eq!(
            comparable_samples(Some(("private_ws", 900)), Some(("private_ws", 400))),
            Some(("private_ws", 900, 400))
        );
        assert_eq!(comparable_samples(Some(("private_ws", 900)), Some(("pagefile", 400))), None);
        assert_eq!(comparable_samples(Some(("pagefile", 900)), Some(("private_ws", 400))), None);
        assert_eq!(comparable_samples(None, Some(("private_ws", 400))), None);
        assert_eq!(comparable_samples(Some(("private_ws", 900)), None), None);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Console {
    SeriesX,
    SeriesS,
}

const MAX_BUDGET_MB: u64 = 1_048_576;

fn parse_budget_mb(value: &str) -> Result<u64, String> {
    let mb = value
        .parse::<u64>()
        .map_err(|_| format!("budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"))?;
    if (1..=MAX_BUDGET_MB).contains(&mb) {
        Ok(mb)
    } else {
        Err(format!(
            "budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"
        ))
    }
}

fn initialize_process() {
    #[cfg(all(windows, target_env = "msvc"))]
    {
        // Keep the entry live through MSVC linker section GC.
        std::hint::black_box(&LARGE_PAGES_TLS_CALLBACK);
        // SAFETY: mimalloc DLL attach has returned and this is a valid option.
        larp_core::large_pages::record_mimalloc_option(
            unsafe { mi_option_get(MI_OPTION_ALLOW_LARGE_OS_PAGES) } != 0,
        );
    }
    larp_core::large_pages::arm_mimalloc_arena(register_mimalloc_arena);
    let purge_delay = tune_mimalloc_purge_delay();
    larp_core::ram_hooks::register_post_warmup(post_warmup_mimalloc_collect);
    agility::choose();
    larp_core::logging::init();
    larp_gpu::bug_bundle::set_commit(env!("LARP_SOURCE_COMMIT"));
    tracing::info!(
        allocator = if cfg!(feature = "diagnostics") {
            "Counting<mimalloc-v3>"
        } else {
            "mimalloc-v3"
        },
        "global allocator: active"
    );
    tracing::info!(cpu_variant = cpu_guard::host_variant(), "larp: CPU profile");
    report_mimalloc_purge_delay(&purge_delay);
    report_mimalloc_large();
    let _ = larp_core::large_pages::init();
    larp_tracy::thread_name("larp-main");
    larp_tracy::wait_for_profiler();
}

fn collect_host_runtime_meta() -> larp_gpu::bug_bundle::HostRuntimeMeta {
    let (gpu_name, driver_version) = match advisor::detected_gpu() {
        Some((g, d)) => (Some(g), d),
        None => (None, None),
    };
    let driver_outdated = driver_version
        .as_deref()
        .and_then(advisor::parse_nvidia_driver_version)
        .is_some_and(advisor::is_nvidia_driver_outdated);
    #[cfg(windows)]
    let nv_heap_mb = nvprofile::running_heap_mb().flatten();
    #[cfg(not(windows))]
    let nv_heap_mb = None;
    larp_gpu::bug_bundle::HostRuntimeMeta {
        winmm_proxy: mods::winmm_proxy_loaded(),
        mfg_loaded: mods::mfg_loaded(),
        gpu_name,
        driver_version,
        driver_outdated,
        nv_heap_mb,
    }
}
