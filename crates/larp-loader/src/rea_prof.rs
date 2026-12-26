//! Opt-in `--release` REA profiler (`LARP_REA_PROFILE=<output_path>`).
//!
//! Zero overhead when `LARP_REA_PROFILE` is unset (one relaxed atomic check per
//! `Present`, no background thread). When set, runs a high-priority sampler and
//! frame-stall watchdog that captures:
//! - Exact active-CPU RVAs (self + inclusive) inside the guest title image,
//!   `larp.exe`, and host/driver DLLs, weighted by `QueryThreadCycleTime`, split
//!   per thread and per millisecond of the frame after `Present`.
//! - Exact `GAME -> external` call sites whenever CPU time lands inside Larp,
//!   D3D12, NVIDIA driver, or Windows runtime.
//! - Exact critical-path wait chains (`ntdll!NtWaitForSingleObject`,
//!   `ZwWaitForAlertByThreadId`, `NtDelayExecution`, etc.) with unwound guest engine
//!   caller stacks.
//! - Instant full-process stall snapshots whenever a frame exceeds 120 ms,
//!   including physical RAM, working set, commit, and page-fault deltas.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory, RtlLookupFunctionEntry,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE,
    TH32CS_SNAPMODULE32, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId,
    GetThreadDescription, OpenThread, ResumeThread, SetThreadPriority, SuspendThread,
    THREAD_GET_CONTEXT, THREAD_PRIORITY_HIGHEST, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME,
};

use crate::crash::{locate, unwind_copy};

#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[repr(C)]
struct ProcessMemoryCountersEx {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
    private_usage: usize,
}

unsafe extern "system" {
    fn QueryThreadCycleTime(thread_handle: HANDLE, cycle_time: *mut u64) -> i32;
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    fn K32GetProcessMemoryInfo(
        process: HANDLE,
        ppsmem_counters: *mut ProcessMemoryCountersEx,
        cb: u32,
    ) -> i32;
}

#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

#[repr(C, align(16))]
struct AlignedContext(CONTEXT);

static ACTIVE: AtomicBool = AtomicBool::new(false);
static IN_WORLD: AtomicBool = AtomicBool::new(false);
static LAST_PRESENT_NS: AtomicU64 = AtomicU64::new(0);
static FRAME_NUM: AtomicU64 = AtomicU64::new(0);
static LAST_DRAWS: AtomicU32 = AtomicU32::new(0);
static PREV_TOTAL_DRAWS: AtomicU64 = AtomicU64::new(0);
static OW_STREAK: AtomicU32 = AtomicU32::new(0);
static LAST_PAGE_FAULTS: AtomicU32 = AtomicU32::new(0);
static START_INSTANT: OnceLock<Instant> = OnceLock::new();
static FRAME_STATS: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
static LONG_FRAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn now_ns() -> u64 {
    START_INSTANT
        .get_or_init(Instant::now)
        .elapsed()
        .as_nanos() as u64
}

struct MemSnap {
    avail_phys_mb: u64,
    avail_page_mb: u64,
    ws_mb: u64,
    private_mb: u64,
    page_faults: u32,
    pf_delta: u32,
}

fn mem_snapshot() -> MemSnap {
    let mut ms = MemoryStatusEx {
        dw_length: size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let mut pmc = ProcessMemoryCountersEx {
        cb: size_of::<ProcessMemoryCountersEx>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
        private_usage: 0,
    };
    unsafe {
        GlobalMemoryStatusEx(&mut ms);
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb);
    }
    let prev = LAST_PAGE_FAULTS.swap(pmc.page_fault_count, Ordering::Relaxed);
    let pf_delta = if prev == 0 {
        0
    } else {
        pmc.page_fault_count.wrapping_sub(prev)
    };
    MemSnap {
        avail_phys_mb: ms.ull_avail_phys >> 20,
        avail_page_mb: ms.ull_avail_page_file >> 20,
        ws_mb: (pmc.working_set_size as u64) >> 20,
        private_mb: (pmc.private_usage as u64) >> 20,
        page_faults: pmc.page_fault_count,
        pf_delta,
    }
}

/// Called on every `Present` from `larp-gpu`. Zero overhead when profiler is off.
pub fn rea_profiler_frame(interval_us: u32, total_draws: u64) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let t = now_ns();
    LAST_PRESENT_NS.store(t, Ordering::Release);
    let fnum = FRAME_NUM.fetch_add(1, Ordering::Relaxed) + 1;
    let prev = PREV_TOTAL_DRAWS.swap(total_draws, Ordering::Relaxed);
    let draws = total_draws.saturating_sub(prev).min(u64::from(u32::MAX)) as u32;
    LAST_DRAWS.store(draws, Ordering::Relaxed);

    if draws >= 1000 {
        let streak = OW_STREAK.fetch_add(1, Ordering::Relaxed) + 1;
        if streak >= 5 {
            IN_WORLD.store(true, Ordering::Release);
        }
    } else if !IN_WORLD.load(Ordering::Relaxed) {
        OW_STREAK.store(0, Ordering::Relaxed);
    }

    if IN_WORLD.load(Ordering::Relaxed) && interval_us > 0 {
        if let Ok(mut stats) = FRAME_STATS.try_lock() {
            stats.push((interval_us, draws));
        }
        if interval_us >= 120_000 {
            let m = mem_snapshot();
            let line = format!(
                "LONG_FRAME frame={fnum} ms={:.1} draws={draws} avail_phys_mb={} avail_page_mb={} ws_mb={} priv_mb={} pf_delta={} pf_total={}",
                f64::from(interval_us) / 1000.0,
                m.avail_phys_mb,
                m.avail_page_mb,
                m.ws_mb,
                m.private_mb,
                m.pf_delta,
                m.page_faults,
            );
            if let Ok(mut lf) = LONG_FRAMES.try_lock() {
                lf.push(line);
            }
        }
    }
}

/// Starts the REA profiler thread if `LARP_REA_PROFILE` is set.
pub fn start_rea_profiler(title_base: usize, title_size: usize) {
    let Ok(path) = std::env::var("LARP_REA_PROFILE") else {
        return;
    };
    let path = path.trim();
    if path.is_empty() {
        return;
    }
    let out_path = PathBuf::from(path);
    let _ = START_INSTANT.set(Instant::now());
    ACTIVE.store(true, Ordering::Release);
    tracing::info!(path = %out_path.display(), "REA profiler: active (sampling once in open world, stall threshold 120 ms)");

    let _ = std::thread::Builder::new()
        .name("larp-rea-prof".to_owned())
        .spawn(move || profiler_loop(out_path, title_base, title_size));
}

#[derive(Clone)]
struct ModInfo {
    base: usize,
    end: usize,
    name: String,
}

struct WaitStub {
    start: usize,
    end: usize,
    name: &'static str,
}

fn load_wait_stubs() -> Vec<WaitStub> {
    let mut stubs = Vec::new();
    let mut add = |dll: &[u8], sym: &'static [u8], label: &'static str| {
        unsafe {
            let h = GetModuleHandleA(dll.as_ptr());
            if h.is_null() {
                return;
            }
            if let Some(p) = GetProcAddress(h, sym.as_ptr()) {
                let addr = p as usize;
                stubs.push(WaitStub {
                    start: addr,
                    end: addr + 0x30,
                    name: label,
                });
            }
        }
    };
    add(b"ntdll.dll\0", b"NtWaitForSingleObject\0", "ntdll!NtWaitForSingleObject");
    add(b"ntdll.dll\0", b"NtWaitForMultipleObjects\0", "ntdll!NtWaitForMultipleObjects");
    add(b"ntdll.dll\0", b"ZwWaitForAlertByThreadId\0", "ntdll!ZwWaitForAlertByThreadId");
    add(b"ntdll.dll\0", b"NtDelayExecution\0", "ntdll!NtDelayExecution");
    add(b"ntdll.dll\0", b"NtRemoveIoCompletion\0", "ntdll!NtRemoveIoCompletion");
    add(b"ntdll.dll\0", b"NtRemoveIoCompletionEx\0", "ntdll!NtRemoveIoCompletionEx");
    add(b"ntdll.dll\0", b"NtWaitForWorkViaWorkerFactory\0", "ntdll!NtWaitForWorkViaWorkerFactory");
    add(b"ntdll.dll\0", b"NtWaitForKeyedEvent\0", "ntdll!NtWaitForKeyedEvent");
    add(b"ntdll.dll\0", b"NtSignalAndWaitForSingleObject\0", "ntdll!NtSignalAndWaitForSingleObject");
    add(b"ntdll.dll\0", b"RtlEnterCriticalSection\0", "ntdll!RtlEnterCriticalSection");
    add(b"win32u.dll\0", b"NtUserMsgWaitForMultipleObjectsEx\0", "win32u!NtUserMsgWaitForMultipleObjectsEx");
    add(b"win32u.dll\0", b"NtUserGetMessage\0", "win32u!NtUserGetMessage");
    stubs
}

fn snapshot_modules() -> Vec<ModInfo> {
    let mut mods = Vec::new();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, 0);
        if snap == INVALID_HANDLE_VALUE {
            return mods;
        }
        let mut entry: MODULEENTRY32W = std::mem::zeroed();
        entry.dwSize = size_of::<MODULEENTRY32W>() as u32;
        let mut more = Module32FirstW(snap, &mut entry) != 0;
        while more {
            let len = entry
                .szModule
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(entry.szModule.len());
            let name = String::from_utf16_lossy(&entry.szModule[..len]);
            let base = entry.modBaseAddr as usize;
            let end = base.saturating_add(entry.modBaseSize as usize);
            mods.push(ModInfo { base, end, name });
            more = Module32NextW(snap, &mut entry) != 0;
        }
        CloseHandle(snap);
    }
    mods.sort_unstable_by_key(|m| m.base);
    mods
}

struct Resolver {
    title_base: usize,
    title_end: usize,
    larp_base: usize,
    larp_end: usize,
    mods: Vec<ModInfo>,
    wait_stubs: Vec<WaitStub>,
    last_refresh: Instant,
}

impl Resolver {
    fn new(title_base: usize, title_size: usize) -> Self {
        let mods = snapshot_modules();
        let larp_base = unsafe { GetModuleHandleW(std::ptr::null()) as usize };
        let larp_end = mods
            .iter()
            .find(|m| m.base == larp_base)
            .map_or(larp_base, |m| m.end);
        Self {
            title_base,
            title_end: title_base.saturating_add(title_size),
            larp_base,
            larp_end,
            mods,
            wait_stubs: load_wait_stubs(),
            last_refresh: Instant::now(),
        }
    }

    fn maybe_refresh(&mut self) {
        if self.last_refresh.elapsed() >= Duration::from_secs(3) {
            self.mods = snapshot_modules();
            self.last_refresh = Instant::now();
        }
    }

    fn wait_name(&self, pc: usize) -> Option<&'static str> {
        self.wait_stubs
            .iter()
            .find(|w| pc >= w.start && pc < w.end)
            .map(|w| w.name)
    }

    fn is_game(&self, pc: usize) -> bool {
        pc >= self.title_base && pc < self.title_end
    }

    fn game_func_rva(&self, pc: usize) -> Option<usize> {
        if !self.is_game(pc) {
            return None;
        }
        let mut image = 0u64;
        let entry = unsafe { RtlLookupFunctionEntry(pc as u64, &mut image, std::ptr::null_mut()) };
        if !entry.is_null() && image as usize == self.title_base {
            Some(unsafe { (*entry).BeginAddress as usize })
        } else {
            Some(pc - self.title_base)
        }
    }

    fn fmt_pc(&self, pc: usize) -> String {
        if pc >= self.title_base && pc < self.title_end {
            return format!("GAME+{:#x}", pc - self.title_base);
        }
        if pc >= self.larp_base && pc < self.larp_end {
            return format!("LARP+{:#x}", pc - self.larp_base);
        }
        if let Some(w) = self.wait_name(pc) {
            return w.to_owned();
        }
        let idx = self.mods.partition_point(|m| m.base <= pc);
        if idx > 0 {
            let m = &self.mods[idx - 1];
            if pc < m.end {
                return format!("{}+{:#x}", m.name, pc - m.base);
            }
        }
        format!("{pc:#x}")
    }
}

struct ThreadRec {
    tid: u32,
    handle: HANDLE,
    name: String,
    start_loc: String,
    priority: i32,
    last_cycles: u64,
    last_stack: Vec<u64>,
    total_samples: u64,
    active_samples: u64,
    wait_samples: u64,
    total_cycles: u64,
    phase_active: [u32; 48],
    phase_wait: [u32; 48],
    seen_gen: u64,
}

impl Drop for ThreadRec {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { CloseHandle(self.handle) };
        }
    }
}

fn thread_name(thread: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

fn thread_start(thread: HANDLE) -> usize {
    let mut start = 0usize;
    unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        );
    }
    start
}

fn sample_stack(thread: HANDLE, copy_buf: &mut [u8], copy_limit: usize, max_frames: usize, out: &mut Vec<u64>) -> i32 {
    out.clear();
    let mut info = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.teb.is_null() {
        return 0;
    }
    let (high, low) = unsafe { (info.teb.add(1).read(), info.teb.add(2).read()) };
    let mut ctx = AlignedContext(unsafe { std::mem::zeroed() });
    ctx.0.ContextFlags = CONTEXT_FULL_AMD64;
    let mut got = None;
    unsafe {
        if SuspendThread(thread) == u32::MAX {
            return info.priority;
        }
        if GetThreadContext(thread, &mut ctx.0) != 0 {
            let rsp = ctx.0.Rsp as usize;
            let want = high.saturating_sub(rsp).min(copy_limit);
            let mut read = 0usize;
            let ok = rsp >= low
                && want > 0
                && ReadProcessMemory(
                    GetCurrentProcess(),
                    rsp as *const c_void,
                    copy_buf.as_mut_ptr().cast(),
                    want,
                    &mut read,
                ) != 0;
            got = Some(if ok { want } else { read });
        }
        ResumeThread(thread);
    }
    if let Some(len) = got {
        let zero_end = (len + 4096).min(copy_buf.len());
        copy_buf[len..zero_end].fill(0);
        unwind_copy(ctx.0, &copy_buf[..zero_end], len, out);
        if out.len() > max_frames {
            out.truncate(max_frames);
        }
    }
    info.priority
}

fn profiler_loop(out_path: PathBuf, title_base: usize, title_size: usize) {
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    let my_tid = unsafe { GetCurrentThreadId() };
    let my_pid = unsafe { GetCurrentProcessId() };

    let mut events_path = out_path.clone().into_os_string();
    events_path.push(".events.log");
    let events_path = PathBuf::from(events_path);

    let mut resolver = Resolver::new(title_base, title_size);
    let mut threads: HashMap<u32, ThreadRec> = HashMap::new();
    let mut copy_buf = vec![0u8; 132 * 1024];
    let mut scratch_stack = Vec::with_capacity(40);

    // Histograms:
    // self_rip: (tid, pc) -> (samples, cycles)
    let mut self_rip: HashMap<(u32, usize), (u64, u64)> = HashMap::new();
    // incl_pc: (tid, pc) -> (samples, cycles)
    let mut incl_pc: HashMap<(u32, usize), (u64, u64)> = HashMap::new();
    // game_to_ext: (game_rva, ext_pc) -> (samples, cycles)
    let mut game_to_ext: HashMap<(usize, usize), (u64, u64)> = HashMap::new();
    // wait_chains: (tid, top_wait_label, [up to 5 caller PCs]) -> (samples, phase_ms_sum)
    let mut wait_chains: HashMap<(u32, String, Vec<usize>), (u64, u64)> = HashMap::new();

    let mut scan_gen = 0u64;
    let mut tick = 0u64;
    let mut last_thread_scan = Instant::now() - Duration::from_secs(10);
    let mut last_flush = Instant::now();
    let mut stall_frame = 0u64;
    let mut stall_stage = 0usize;
    let stall_thresholds_ms: [u64; 5] = [120, 300, 700, 1500, 3000];
    let mut ow_samples_taken = 0u64;
    let mut seen_uniq: HashSet<usize> = HashSet::with_capacity(32);

    loop {
        std::thread::sleep(Duration::from_millis(5));
        tick += 1;

        if !IN_WORLD.load(Ordering::Acquire) {
            continue;
        }

        // Refresh thread list periodically.
        if last_thread_scan.elapsed() >= Duration::from_millis(300) {
            scan_gen += 1;
            resolver.maybe_refresh();
            unsafe {
                let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
                if snap != INVALID_HANDLE_VALUE {
                    let mut entry: THREADENTRY32 = std::mem::zeroed();
                    entry.dwSize = size_of::<THREADENTRY32>() as u32;
                    let mut more = Thread32First(snap, &mut entry) != 0;
                    while more {
                        if entry.th32OwnerProcessID == my_pid && entry.th32ThreadID != my_tid {
                            let tid = entry.th32ThreadID;
                            if let Some(rec) = threads.get_mut(&tid) {
                                rec.seen_gen = scan_gen;
                                if rec.name.is_empty() {
                                    rec.name = thread_name(rec.handle);
                                }
                            } else {
                                let h = OpenThread(
                                    THREAD_SUSPEND_RESUME
                                        | THREAD_GET_CONTEXT
                                        | THREAD_QUERY_INFORMATION,
                                    0,
                                    tid,
                                );
                                if !h.is_null() {
                                    let mut cyc = 0u64;
                                    QueryThreadCycleTime(h, &mut cyc);
                                    let start = thread_start(h);
                                    let start_loc = resolver.fmt_pc(start);
                                    let name = thread_name(h);
                                    threads.insert(
                                        tid,
                                        ThreadRec {
                                            tid,
                                            handle: h,
                                            name,
                                            start_loc,
                                            priority: 0,
                                            last_cycles: cyc,
                                            last_stack: Vec::new(),
                                            total_samples: 0,
                                            active_samples: 0,
                                            wait_samples: 0,
                                            total_cycles: 0,
                                            phase_active: [0; 48],
                                            phase_wait: [0; 48],
                                            seen_gen: scan_gen,
                                        },
                                    );
                                }
                            }
                        }
                        more = Thread32Next(snap, &mut entry) != 0;
                    }
                    CloseHandle(snap);
                }
            }
            // Keep exited threads only if they already accumulated samples? Better: close handles of dead threads.
            threads.retain(|_, t| t.seen_gen == scan_gen);
            last_thread_scan = Instant::now();
        }

        let now = now_ns();
        let last_p = LAST_PRESENT_NS.load(Ordering::Acquire);
        let cur_frame = FRAME_NUM.load(Ordering::Relaxed);
        let since_present_ms = now.saturating_sub(last_p) / 1_000_000;

        // Stall Watchdog: snapshot all threads immediately when a frame stalls >= 120 ms.
        if cur_frame != stall_frame {
            stall_frame = cur_frame;
            stall_stage = 0;
        }
        if stall_stage < stall_thresholds_ms.len()
            && since_present_ms >= stall_thresholds_ms[stall_stage]
        {
            let thresh = stall_thresholds_ms[stall_stage];
            stall_stage += 1;
            let m = mem_snapshot();
            let draws = LAST_DRAWS.load(Ordering::Relaxed);
            let mut dump = String::with_capacity(16384);
            use std::fmt::Write as _;
            let _ = writeln!(
                dump,
                "\n=== STALL_SNAPSHOT frame={cur_frame} stalled_ms={since_present_ms} (thresh={thresh}) draws={draws} avail_phys_mb={} avail_page_mb={} ws_mb={} priv_mb={} pf_delta={} ===",
                m.avail_phys_mb, m.avail_page_mb, m.ws_mb, m.private_mb, m.pf_delta
            );
            let mut tids: Vec<u32> = threads.keys().copied().collect();
            tids.sort_unstable();
            for tid in tids {
                if let Some(t) = threads.get_mut(&tid) {
                    let mut cyc = 0u64;
                    unsafe { QueryThreadCycleTime(t.handle, &mut cyc) };
                    let delta = cyc.saturating_sub(t.last_cycles);
                    let prio = sample_stack(t.handle, &mut copy_buf, 128 * 1024, 28, &mut scratch_stack);
                    t.priority = prio;
                    let top = scratch_stack.first().copied().unwrap_or(0) as usize;
                    let is_idle_wait = delta < 50_000
                        && resolver
                            .wait_name(top)
                            .is_some_and(|w| w.contains("WorkerFactory") || w.contains("IoCompletion"));
                    if is_idle_wait && t.total_cycles < 5_000_000 {
                        continue;
                    }
                    let _ = writeln!(
                        dump,
                        "  T{tid} \"{}\" start={} prio={} d_cyc={} frames={}",
                        t.name,
                        t.start_loc,
                        prio,
                        delta,
                        scratch_stack.len()
                    );
                    for (i, &pc) in scratch_stack.iter().take(16).enumerate() {
                        let _ = writeln!(dump, "    #{i:<2} {}", resolver.fmt_pc(pc as usize));
                    }
                }
            }
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&events_path) {
                let _ = f.write_all(dump.as_bytes());
                let _ = f.flush();
            }
        }

        // Statistical sampling every 15 ms (~66 Hz).
        if tick % 3 == 0 {
            ow_samples_taken += 1;
            let phase = (since_present_ms as usize).min(47);
            for t in threads.values_mut() {
                let mut cyc = 0u64;
                let ok = unsafe { QueryThreadCycleTime(t.handle, &mut cyc) } != 0;
                if !ok {
                    continue;
                }
                let delta = cyc.saturating_sub(t.last_cycles);
                t.last_cycles = cyc;

                if delta > 0 || t.last_stack.is_empty() {
                    let prio = sample_stack(t.handle, &mut copy_buf, 48 * 1024, 24, &mut scratch_stack);
                    t.priority = prio;
                    t.last_stack.clear();
                    t.last_stack.extend_from_slice(&scratch_stack);
                }

                if t.last_stack.is_empty() {
                    continue;
                }

                t.total_samples += 1;
                t.total_cycles = t.total_cycles.saturating_add(delta);

                let top_pc = t.last_stack[0] as usize;
                let wait_stub = resolver.wait_name(top_pc);
                let is_wait = wait_stub.is_some() || delta < 150_000;

                if !is_wait {
                    t.active_samples += 1;
                    t.phase_active[phase] = t.phase_active[phase].saturating_add(1);

                    let e = self_rip.entry((t.tid, top_pc)).or_insert((0, 0));
                    e.0 += 1;
                    e.1 = e.1.saturating_add(delta);

                    seen_uniq.clear();
                    let mut first_game_rva = None;
                    for &pc64 in &t.last_stack {
                        let pc = pc64 as usize;
                        if seen_uniq.insert(pc) {
                            let ie = incl_pc.entry((t.tid, pc)).or_insert((0, 0));
                            ie.0 += 1;
                            ie.1 = ie.1.saturating_add(delta);
                        }
                        if first_game_rva.is_none() && resolver.is_game(pc) {
                            first_game_rva = Some(pc - resolver.title_base);
                        }
                    }

                    if !resolver.is_game(top_pc)
                        && let Some(grva) = first_game_rva
                    {
                        let ge = game_to_ext.entry((grva, top_pc)).or_insert((0, 0));
                        ge.0 += 1;
                        ge.1 = ge.1.saturating_add(delta);
                    }
                } else {
                    t.wait_samples += 1;
                    t.phase_wait[phase] = t.phase_wait[phase].saturating_add(1);

                    let wait_label = wait_stub
                        .map(str::to_owned)
                        .unwrap_or_else(|| resolver.fmt_pc(top_pc));
                    // Collect up to 6 caller frames, preferring GAME frames if present.
                    let mut callers = Vec::with_capacity(6);
                    for &pc64 in t.last_stack.iter().skip(1) {
                        let pc = pc64 as usize;
                        if resolver.is_game(pc) {
                            callers.push(pc);
                            if callers.len() == 6 {
                                break;
                            }
                        }
                    }
                    if callers.is_empty() {
                        for &pc64 in t.last_stack.iter().skip(1).take(4) {
                            callers.push(pc64 as usize);
                        }
                    }
                    let we = wait_chains
                        .entry((t.tid, wait_label, callers))
                        .or_insert((0, 0));
                    we.0 += 1;
                    we.1 += phase as u64;
                }
            }
        }

        // Flush full summary every 8 seconds.
        if last_flush.elapsed() >= Duration::from_secs(8) && ow_samples_taken > 0 {
            last_flush = Instant::now();
            write_summary(
                &out_path,
                &events_path,
                &resolver,
                &threads,
                &self_rip,
                &incl_pc,
                &game_to_ext,
                &wait_chains,
                ow_samples_taken,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_summary(
    out_path: &PathBuf,
    events_path: &PathBuf,
    resolver: &Resolver,
    threads: &HashMap<u32, ThreadRec>,
    self_rip: &HashMap<(u32, usize), (u64, u64)>,
    incl_pc: &HashMap<(u32, usize), (u64, u64)>,
    game_to_ext: &HashMap<(usize, usize), (u64, u64)>,
    wait_chains: &HashMap<(u32, String, Vec<usize>), (u64, u64)>,
    ticks: u64,
) {
    use std::fmt::Write as _;

    // Also flush any LONG_FRAMES into events_path.
    if let Ok(mut lf) = LONG_FRAMES.lock()
        && !lf.is_empty()
    {
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(events_path) {
            for line in lf.drain(..) {
                let _ = writeln!(f, "{line}");
            }
            let _ = f.flush();
        }
    }

    let mut out = String::with_capacity(65536);
    let m = mem_snapshot();
    let _ = writeln!(out, "=== REA_PROFILE_SUMMARY ticks={ticks} ===");
    let _ = writeln!(
        out,
        "BASES game={:#x}..{:#x} larp={:#x}..{:#x}",
        resolver.title_base, resolver.title_end, resolver.larp_base, resolver.larp_end
    );
    let _ = writeln!(
        out,
        "MEM avail_phys_mb={} avail_page_mb={} ws_mb={} priv_mb={} pf_total={}",
        m.avail_phys_mb, m.avail_page_mb, m.ws_mb, m.private_mb, m.page_faults
    );

    // Frame stats
    if let Ok(stats) = FRAME_STATS.lock()
        && !stats.is_empty()
    {
        let mut ms_list: Vec<f64> = stats.iter().map(|&(us, _)| f64::from(us) / 1000.0).collect();
        let avg_draws: f64 =
            stats.iter().map(|&(_, d)| f64::from(d)).sum::<f64>() / stats.len() as f64;
        let mean = ms_list.iter().sum::<f64>() / ms_list.len() as f64;
        let over100 = ms_list.iter().filter(|&&x| x >= 100.0).count();
        let over150 = ms_list.iter().filter(|&&x| x >= 150.0).count();
        let over500 = ms_list.iter().filter(|&&x| x >= 500.0).count();
        ms_list.sort_by(f64::total_cmp);
        let pct = |p: f64| -> f64 {
            let idx = ((ms_list.len() - 1) as f64 * p).round() as usize;
            ms_list[idx.min(ms_list.len() - 1)]
        };
        let _ = writeln!(
            out,
            "FRAMES n={} mean={mean:.2}ms min={:.2}ms med={:.2}ms p95={:.2}ms p99={:.2}ms max={:.2}ms avg_draws={avg_draws:.0} >100ms={over100} >150ms={over150} >500ms={over500}",
            ms_list.len(),
            pct(0.0),
            pct(0.5),
            pct(0.95),
            pct(0.99),
            pct(1.0)
        );
    }

    // Threads sorted by total_cycles desc
    let mut tlist: Vec<&ThreadRec> = threads.values().collect();
    tlist.sort_by_key(|t| std::cmp::Reverse(t.total_cycles));
    let total_all_cycles: u64 = tlist.iter().map(|t| t.total_cycles).sum::<u64>().max(1);
    let _ = writeln!(out, "\n=== THREADS (sorted by CPU cycles) ===");
    for t in &tlist {
        if t.total_cycles < 1_000_000 && t.active_samples == 0 {
            continue;
        }
        let pct_cyc = t.total_cycles as f64 * 100.0 / total_all_cycles as f64;
        let act_pct = t.active_samples as f64 * 100.0 / t.total_samples.max(1) as f64;
        let _ = writeln!(
            out,
            "T{:<6} cyc_pct={:5.2}% act={:5.1}% ({}/{}) prio={:<2} start={:<26} name=\"{}\"",
            t.tid,
            pct_cyc,
            act_pct,
            t.active_samples,
            t.total_samples,
            t.priority,
            t.start_loc,
            t.name
        );
    }

    // Per-ms frame activity timeline for top 16 threads
    let _ = writeln!(out, "\n=== FRAME_PHASE_TIMELINE (active% per 2ms bin, 0..48ms after Present) ===");
    for t in tlist.iter().take(16) {
        let mut bins = Vec::with_capacity(24);
        for b in 0..24 {
            let a = t.phase_active[b * 2] + t.phase_active[b * 2 + 1];
            let w = t.phase_wait[b * 2] + t.phase_wait[b * 2 + 1];
            let tot = a + w;
            let p = if tot == 0 { 0 } else { (a * 100) / tot };
            bins.push(format!("{p:2}"));
        }
        let _ = writeln!(
            out,
            "T{:<6} ({:<18}) {}",
            t.tid,
            if t.name.is_empty() { &t.start_loc } else { &t.name },
            bins.join(" ")
        );
    }

    // Aggregate self RIP across all threads & per module
    let mut mod_counts: HashMap<String, (u64, u64)> = HashMap::new();
    let mut agg_self: HashMap<usize, (u64, u64, HashMap<u32, u64>)> = HashMap::new();
    for (&(tid, pc), &(cnt, cyc)) in self_rip {
        let e = agg_self.entry(pc).or_insert_with(|| (0, 0, HashMap::new()));
        e.0 += cnt;
        e.1 = e.1.saturating_add(cyc);
        *e.2.entry(tid).or_insert(0) += cnt;

        let loc = resolver.fmt_pc(pc);
        let mname = loc
            .split(['+', '!'])
            .next()
            .unwrap_or("unknown")
            .to_owned();
        let me = mod_counts.entry(mname).or_insert((0, 0));
        me.0 += cnt;
        me.1 = me.1.saturating_add(cyc);
    }
    let mut mlist: Vec<(String, u64, u64)> = mod_counts
        .into_iter()
        .map(|(k, (c, cy))| (k, c, cy))
        .collect();
    mlist.sort_by_key(|x| std::cmp::Reverse(x.2));
    let tot_act_cyc: u64 = mlist.iter().map(|x| x.2).sum::<u64>().max(1);
    let _ = writeln!(out, "\n=== ACTIVE_CPU_BY_MODULE ===");
    for (mname, cnt, cyc) in mlist.iter().take(20) {
        let _ = writeln!(
            out,
            "  {:<28} samples={:<6} cyc_pct={:5.2}%",
            mname,
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64
        );
    }

    // Top 80 GAME functions (grouped by PE .pdata BeginAddress, self CPU)
    let mut gfunc_self: HashMap<usize, (u64, u64, HashMap<u32, u64>)> = HashMap::new();
    for (&(tid, pc), &(cnt, cyc)) in self_rip {
        if let Some(fn_rva) = resolver.game_func_rva(pc) {
            let e = gfunc_self.entry(fn_rva).or_insert_with(|| (0, 0, HashMap::new()));
            e.0 += cnt;
            e.1 = e.1.saturating_add(cyc);
            *e.2.entry(tid).or_insert(0) += cnt;
        }
    }
    let mut gfs: Vec<(usize, u64, u64, Vec<(u32, u64)>)> = gfunc_self
        .into_iter()
        .map(|(rva, (c, cy, tmap))| {
            let mut tv: Vec<(u32, u64)> = tmap.into_iter().collect();
            tv.sort_by_key(|x| std::cmp::Reverse(x.1));
            (rva, c, cy, tv)
        })
        .collect();
    gfs.sort_by_key(|x| std::cmp::Reverse(x.2));
    let _ = writeln!(out, "\n=== TOP_GAME_FUNCTIONS_SELF (grouped by .pdata) ===");
    for (rva, cnt, cyc, tv) in gfs.iter().take(60) {
        let top_t: Vec<String> = tv.iter().take(4).map(|(tid, c)| format!("T{tid}:{c}")).collect();
        let _ = writeln!(
            out,
            "  GAME+{rva:<#10x} samples={:<5} cyc_pct={:5.2}% threads=[{}]",
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64,
            top_t.join(",")
        );
    }

    // Top 80 GAME functions (grouped by PE .pdata BeginAddress, inclusive CPU)
    let mut gfunc_incl: HashMap<usize, (u64, u64, HashMap<u32, u64>)> = HashMap::new();
    for (&(tid, pc), &(cnt, cyc)) in incl_pc {
        if let Some(fn_rva) = resolver.game_func_rva(pc) {
            let e = gfunc_incl.entry(fn_rva).or_insert_with(|| (0, 0, HashMap::new()));
            e.0 += cnt;
            e.1 = e.1.saturating_add(cyc);
            *e.2.entry(tid).or_insert(0) += cnt;
        }
    }
    let mut gfi: Vec<(usize, u64, u64, Vec<(u32, u64)>)> = gfunc_incl
        .into_iter()
        .map(|(rva, (c, cy, tmap))| {
            let mut tv: Vec<(u32, u64)> = tmap.into_iter().collect();
            tv.sort_by_key(|x| std::cmp::Reverse(x.1));
            (rva, c, cy, tv)
        })
        .collect();
    gfi.sort_by_key(|x| std::cmp::Reverse(x.2));
    let _ = writeln!(out, "\n=== TOP_GAME_FUNCTIONS_INCLUSIVE (grouped by .pdata) ===");
    for (rva, cnt, cyc, tv) in gfi.iter().take(60) {
        let top_t: Vec<String> = tv.iter().take(4).map(|(tid, c)| format!("T{tid}:{c}")).collect();
        let _ = writeln!(
            out,
            "  GAME+{rva:<#10x} samples={:<5} cyc_pct={:5.2}% threads=[{}]",
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64,
            top_t.join(",")
        );
    }

    // Top 120 Self RIPs (raw — Python groups by .pdata function start!)
    let mut slist: Vec<(usize, u64, u64, Vec<(u32, u64)>)> = agg_self
        .into_iter()
        .map(|(pc, (c, cy, tmap))| {
            let mut tv: Vec<(u32, u64)> = tmap.into_iter().collect();
            tv.sort_by_key(|x| std::cmp::Reverse(x.1));
            (pc, c, cy, tv)
        })
        .collect();
    slist.sort_by_key(|x| std::cmp::Reverse(x.2));
    let _ = writeln!(out, "\n=== TOP_SELF_RIPS (active CPU) ===");
    for (pc, cnt, cyc, tv) in slist.iter().take(150) {
        let top_t: Vec<String> = tv.iter().take(3).map(|(tid, c)| format!("T{tid}:{c}")).collect();
        let _ = writeln!(
            out,
            "  {:<32} samples={:<5} cyc_pct={:5.2}% threads=[{}]",
            resolver.fmt_pc(*pc),
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64,
            top_t.join(",")
        );
    }

    // Top 150 Inclusive PCs inside GAME & LARP
    let mut agg_incl: HashMap<usize, (u64, u64, HashMap<u32, u64>)> = HashMap::new();
    for (&(tid, pc), &(cnt, cyc)) in incl_pc {
        let e = agg_incl.entry(pc).or_insert_with(|| (0, 0, HashMap::new()));
        e.0 += cnt;
        e.1 = e.1.saturating_add(cyc);
        *e.2.entry(tid).or_insert(0) += cnt;
    }
    let mut ilist: Vec<(usize, u64, u64, Vec<(u32, u64)>)> = agg_incl
        .into_iter()
        .map(|(pc, (c, cy, tmap))| {
            let mut tv: Vec<(u32, u64)> = tmap.into_iter().collect();
            tv.sort_by_key(|x| std::cmp::Reverse(x.1));
            (pc, c, cy, tv)
        })
        .collect();
    ilist.sort_by_key(|x| std::cmp::Reverse(x.2));
    let _ = writeln!(out, "\n=== TOP_INCLUSIVE_PCS (active CPU) ===");
    for (pc, cnt, cyc, tv) in ilist.iter().take(150) {
        let top_t: Vec<String> = tv.iter().take(3).map(|(tid, c)| format!("T{tid}:{c}")).collect();
        let _ = writeln!(
            out,
            "  {:<32} samples={:<5} cyc_pct={:5.2}% threads=[{}]",
            resolver.fmt_pc(*pc),
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64,
            top_t.join(",")
        );
    }

    // Top 80 GAME -> External calls
    let mut gelist: Vec<(usize, usize, u64, u64)> = game_to_ext
        .iter()
        .map(|(&(grva, epc), &(c, cy))| (grva, epc, c, cy))
        .collect();
    gelist.sort_by_key(|x| std::cmp::Reverse(x.3));
    let _ = writeln!(out, "\n=== TOP_GAME_TO_EXTERNAL_CALLS ===");
    for (grva, epc, cnt, cyc) in gelist.iter().take(80) {
        let _ = writeln!(
            out,
            "  GAME+{grva:#x} -> {:<32} samples={:<5} cyc_pct={:5.2}%",
            resolver.fmt_pc(*epc),
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64
        );
    }

    // Top 120 Wait Chains (filtered to genuinely active threads so idle background pools don't drown critical path!)
    let mut wlist: Vec<(u32, &str, &Vec<usize>, u64, u64)> = wait_chains
        .iter()
        .filter(|((tid, _, _), _)| {
            threads
                .get(tid)
                .is_some_and(|t| t.active_samples >= 40)
        })
        .map(|((tid, w, callers), &(c, psum))| (*tid, w.as_str(), callers, c, psum))
        .collect();
    wlist.sort_by_key(|x| std::cmp::Reverse(x.3));
    let _ = writeln!(out, "\n=== TOP_CRITICAL_WAIT_CHAINS (threads with >=40 active samples) ===");
    for (tid, wname, callers, cnt, psum) in wlist.iter().take(120) {
        let tname = threads
            .get(tid)
            .map(|t| {
                if t.name.is_empty() {
                    t.start_loc.as_str()
                } else {
                    t.name.as_str()
                }
            })
            .unwrap_or("?");
        let stack: Vec<String> = callers.iter().map(|&pc| resolver.fmt_pc(pc)).collect();
        let avg_ms = *psum as f64 / (*cnt).max(1) as f64;
        let _ = writeln!(
            out,
            "  T{:<6} ({:<18}) samples={:<5} avg_phase={:4.1}ms | {} | {}",
            tid,
            tname,
            cnt,
            avg_ms,
            wname,
            stack.join(" < ")
        );
    }

    // Per-thread breakdown for top 32 active threads by CPU cycles (plus title-main)
    let _ = writeln!(out, "\n=== PER_THREAD_BREAKDOWN (top 32 active threads) ===");
    for t in tlist.iter().take(32) {
        let _ = writeln!(
            out,
            "THREAD T{} \"{}\" start={} prio={} cyc_pct={:.2}% act={:.1}% ({}/{})",
            t.tid,
            t.name,
            t.start_loc,
            t.priority,
            t.total_cycles as f64 * 100.0 / total_all_cycles as f64,
            t.active_samples as f64 * 100.0 / t.total_samples.max(1) as f64,
            t.active_samples,
            t.total_samples
        );
        let mut t_self: Vec<(usize, u64, u64)> = self_rip
            .iter()
            .filter(|((tid, _), _)| *tid == t.tid)
            .map(|(&(_, pc), &(c, cy))| (pc, c, cy))
            .collect();
        t_self.sort_by_key(|x| std::cmp::Reverse(x.2));
        for (pc, c, cy) in t_self.iter().take(4) {
            let _ = writeln!(
                out,
                "  SELF  {:<32} samples={:<4} cyc_pct={:4.2}%",
                resolver.fmt_pc(*pc),
                c,
                *cy as f64 * 100.0 / tot_act_cyc as f64
            );
        }
        let mut t_incl: Vec<(usize, u64, u64)> = incl_pc
            .iter()
            .filter(|((tid, _), _)| *tid == t.tid)
            .map(|(&(_, pc), &(c, cy))| (pc, c, cy))
            .collect();
        t_incl.sort_by_key(|x| std::cmp::Reverse(x.2));
        for (pc, c, cy) in t_incl.iter().filter(|(pc, _, _)| resolver.is_game(*pc)).take(5) {
            let _ = writeln!(
                out,
                "  INCL  {:<32} samples={:<4} cyc_pct={:4.2}%",
                resolver.fmt_pc(*pc),
                c,
                *cy as f64 * 100.0 / tot_act_cyc as f64
            );
        }
        let mut t_waits: Vec<(&str, &Vec<usize>, u64, u64)> = wait_chains
            .iter()
            .filter(|((tid, _, _), _)| *tid == t.tid)
            .map(|((_, w, callers), &(c, psum))| (w.as_str(), callers, c, psum))
            .collect();
        t_waits.sort_by_key(|x| std::cmp::Reverse(x.2));
        for (w, callers, c, psum) in t_waits.iter().take(5) {
            let stack: Vec<String> = callers.iter().map(|&pc| resolver.fmt_pc(pc)).collect();
            let _ = writeln!(
                out,
                "  WAIT  samples={:<4} avg_phase={:4.1}ms | {} | {}",
                c,
                *psum as f64 / (*c).max(1) as f64,
                w,
                stack.join(" < ")
            );
        }
    }

    let _ = std::fs::write(out_path, out);
    // Keep unused import check happy for `locate` if needed
    let _ = locate;
}
