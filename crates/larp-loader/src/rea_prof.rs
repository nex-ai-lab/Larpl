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

use std::collections::{HashMap, HashSet, VecDeque};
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
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId,
    GetThreadDescription, OpenThread, ResumeThread, SetThreadPriority, SuspendThread,
    THREAD_GET_CONTEXT, THREAD_PRIORITY_HIGHEST, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME,
};

use crate::crash::{locate, unwind_copy};
use crate::rea_full::{self, FullDump, Header, Module, Origin, ScoreStamp, WaitChain};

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
static FRAME_STATS: Mutex<Vec<FrameStat>> = Mutex::new(Vec::new());
static LONG_FRAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());
static FULL_DUMP_BUSY: AtomicBool = AtomicBool::new(false);

pub type ScoreWindowSource = (&'static str, fn() -> (i64, i64));

const SCORE_STAMP_LAG_MS: i64 = 5_000;

#[derive(Clone, Copy)]
struct FrameStat {
    present_qpc: i64,
    interval_us: u32,
    draws: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ScoreMarks {
    source: &'static str,
    start_qpc: i64,
    end_qpc: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TickPlace {
    Before,
    Inside,
    After,
    Straddling,
}

impl ScoreMarks {
    fn observe(&mut self, (start, end): (i64, i64)) {
        if self.start_qpc == 0 && start > 0 {
            self.start_qpc = start;
        }
        if self.start_qpc > 0 && self.end_qpc == 0 && end >= self.start_qpc {
            self.end_qpc = end;
        }
    }

    fn place(self, from_qpc: i64, to_qpc: i64) -> TickPlace {
        if self.start_qpc == 0 || to_qpc <= self.start_qpc {
            TickPlace::Before
        } else if from_qpc >= self.start_qpc && (self.end_qpc == 0 || to_qpc <= self.end_qpc) {
            TickPlace::Inside
        } else if self.end_qpc > 0 && from_qpc >= self.end_qpc {
            TickPlace::After
        } else {
            TickPlace::Straddling
        }
    }

    fn closed(self) -> bool {
        self.end_qpc > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureWindow {
    WholeBoot,
    PreScore(ScoreMarks),
    Score(ScoreMarks),
    PostScore(ScoreMarks),
    LateMarks(ScoreMarks),
}

impl CaptureWindow {
    fn label(self) -> &'static str {
        match self {
            Self::WholeBoot | Self::LateMarks(_) => "whole_boot",
            Self::PreScore(_) => "pre_score",
            Self::Score(_) => "score_window",
            Self::PostScore(_) => "post_score",
        }
    }

    fn marks(self) -> Option<ScoreMarks> {
        match self {
            Self::WholeBoot => None,
            Self::PreScore(marks) | Self::Score(marks) | Self::PostScore(marks) | Self::LateMarks(marks) => Some(marks),
        }
    }

    fn partition(self) -> &'static str {
        if matches!(self, Self::LateMarks(_)) { "late_marks" } else { "exact" }
    }

    fn holds_frame(self, present_qpc: i64) -> bool {
        match self {
            Self::WholeBoot | Self::LateMarks(_) => true,
            Self::PreScore(marks) => present_qpc < marks.start_qpc,
            Self::Score(marks) => (marks.start_qpc..=marks.end_qpc).contains(&present_qpc),
            Self::PostScore(marks) => present_qpc > marks.end_qpc,
        }
    }
}

fn qpc_now() -> i64 {
    let mut count = 0;
    unsafe { QueryPerformanceCounter(&mut count) };
    count
}

fn qpc_frequency() -> i64 {
    let mut frequency = 0;
    unsafe { QueryPerformanceFrequency(&mut frequency) };
    frequency.max(1)
}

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
            stats.push(FrameStat { present_qpc: qpc_now(), interval_us, draws });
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
pub fn start_rea_profiler(
    title_base: usize,
    title_size: usize,
    score_window: Option<ScoreWindowSource>,
) {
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
    tracing::info!(path = %out_path.display(), score_window = score_window.is_some(), "REA profiler: active (sampling once in open world, stall threshold 120 ms)");

    let _ = std::thread::Builder::new()
        .name("larp-rea-prof".to_owned())
        .spawn(move || profiler_loop(out_path, title_base, title_size, score_window));
}

#[derive(Clone)]
struct ModInfo {
    base: usize,
    end: usize,
    name: String,
    path: String,
}

#[derive(Clone)]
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
            let path_len = entry
                .szExePath
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(entry.szExePath.len());
            let path = String::from_utf16_lossy(&entry.szExePath[..path_len]);
            let base = entry.modBaseAddr as usize;
            let end = base.saturating_add(entry.modBaseSize as usize);
            mods.push(ModInfo { base, end, name, path });
            more = Module32NextW(snap, &mut entry) != 0;
        }
        CloseHandle(snap);
    }
    mods.sort_unstable_by_key(|m| m.base);
    mods
}

#[derive(Clone)]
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

    fn is_host(&self, pc: usize) -> bool {
        pc >= self.larp_base && pc < self.larp_end
    }

    fn stub_label(&self, pc: usize) -> Option<&'static str> {
        self.wait_name(pc)
            .filter(|_| !self.is_game(pc) && !self.is_host(pc))
    }

    fn fmt_pc(&self, pc: usize) -> String {
        self.stub_label(pc)
            .map_or_else(|| self.fmt_raw_pc(pc), str::to_owned)
    }

    fn pc_keys(&self, pcs: &[usize]) -> Vec<String> {
        let loci: Vec<String> = pcs.iter().map(|&pc| self.fmt_raw_pc(pc)).collect();
        let mut uses: HashMap<&str, usize> = HashMap::new();
        for locus in &loci {
            *uses.entry(locus).or_insert(0) += 1;
        }
        pcs.iter()
            .zip(&loci)
            .map(|(&pc, locus)| {
                if uses[locus.as_str()] > 1 {
                    format!("{locus}@{pc:#x}")
                } else {
                    locus.clone()
                }
            })
            .collect()
    }

    fn fmt_raw_pc(&self, pc: usize) -> String {
        if self.is_game(pc) {
            return format!("GAME+{:#x}", pc - self.title_base);
        }
        if self.is_host(pc) {
            return format!("LARP+{:#x}", pc - self.larp_base);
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
    boot_cycles: u64,
    phase_active: [u32; 48],
    phase_wait: [u32; 48],
    seen_gen: u64,
}

impl ThreadRec {
    fn take_counts(&mut self) -> Self {
        Self {
            tid: self.tid,
            handle: std::ptr::null_mut(),
            name: self.name.clone(),
            start_loc: self.start_loc.clone(),
            priority: self.priority,
            last_cycles: self.last_cycles,
            last_stack: Vec::new(),
            total_samples: std::mem::take(&mut self.total_samples),
            active_samples: std::mem::take(&mut self.active_samples),
            wait_samples: std::mem::take(&mut self.wait_samples),
            total_cycles: std::mem::take(&mut self.total_cycles),
            boot_cycles: self.boot_cycles,
            phase_active: std::mem::replace(&mut self.phase_active, [0; 48]),
            phase_wait: std::mem::replace(&mut self.phase_wait, [0; 48]),
            seen_gen: self.seen_gen,
        }
    }

    fn add_counts(&mut self, other: &Self) {
        self.total_samples += other.total_samples;
        self.active_samples += other.active_samples;
        self.wait_samples += other.wait_samples;
        self.total_cycles = self.total_cycles.saturating_add(other.total_cycles);
        for (mine, theirs) in [(&mut self.phase_active, &other.phase_active), (&mut self.phase_wait, &other.phase_wait)] {
            for (count, more) in mine.iter_mut().zip(theirs) {
                *count = count.saturating_add(*more);
            }
        }
    }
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

#[derive(Clone, Copy)]
struct HeldSample {
    tid: u32,
    first_frame: usize,
    frames: usize,
    cycles: u64,
}

#[derive(Default)]
struct HeldTick {
    from_qpc: i64,
    to_qpc: i64,
    phase: usize,
    samples: Vec<HeldSample>,
    stacks: Vec<u64>,
}

impl HeldTick {
    fn push(&mut self, tid: u32, stack: &[u64], cycles: u64) {
        self.samples.push(HeldSample { tid, first_frame: self.stacks.len(), frames: stack.len(), cycles });
        self.stacks.extend_from_slice(stack);
    }
}

#[derive(Default)]
struct Bucket {
    self_rip: HashMap<(u32, usize), (u64, u64)>,
    incl_pc: HashMap<(u32, usize), (u64, u64)>,
    game_to_ext: HashMap<(usize, usize), (u64, u64)>,
    wait_chains: HashMap<(u32, String, Vec<usize>), (u64, u64)>,
    ticks: u64,
    samples: u64,
    first_qpc: i64,
    last_qpc: i64,
}

struct Slice {
    bucket: Bucket,
    threads: HashMap<u32, ThreadRec>,
}

impl Slice {
    fn histograms(&self, window: CaptureWindow) -> Histograms<'_> {
        self.bucket.histograms(&self.threads, window)
    }

    fn absorb(&mut self, other: Self) {
        self.bucket.absorb(other.bucket);
        for (tid, thread) in other.threads {
            match self.threads.entry(tid) {
                std::collections::hash_map::Entry::Occupied(mut kept) => kept.get_mut().add_counts(&thread),
                std::collections::hash_map::Entry::Vacant(free) => {
                    free.insert(thread);
                }
            }
        }
    }
}

struct Closed {
    window: CaptureWindow,
    slice: Slice,
    beside: Vec<(CaptureWindow, Slice)>,
}

struct Accumulator {
    marks: Option<ScoreMarks>,
    stamp_lag: i64,
    held: VecDeque<HeldTick>,
    straddling: Vec<HeldTick>,
    spare: Vec<HeldTick>,
    seen_uniq: HashSet<usize>,
    bucket: Bucket,
    pre_score: Option<Slice>,
    score: Option<Slice>,
    closed: Option<Closed>,
}

impl Accumulator {
    fn new(source: Option<&'static str>, stamp_lag: i64) -> Self {
        Self {
            marks: source.map(|source| ScoreMarks { source, ..ScoreMarks::default() }),
            stamp_lag,
            held: VecDeque::new(),
            straddling: Vec::new(),
            spare: Vec::new(),
            seen_uniq: HashSet::with_capacity(32),
            bucket: Bucket::default(),
            pre_score: None,
            score: None,
            closed: None,
        }
    }

    fn observe(&mut self, stamps: (i64, i64)) {
        if let Some(marks) = &mut self.marks {
            marks.observe(stamps);
        }
    }

    fn capture(&self) -> Option<CaptureWindow> {
        match (&self.closed, self.marks) {
            (Some(closed), _) => Some(closed.window),
            (None, Some(marks)) if marks.start_qpc > 0 => None,
            _ => Some(CaptureWindow::WholeBoot),
        }
    }

    fn tick(&mut self, from_qpc: i64, to_qpc: i64, phase: usize) -> HeldTick {
        let mut tick = self.spare.pop().unwrap_or_default();
        tick.samples.clear();
        tick.stacks.clear();
        HeldTick { from_qpc, to_qpc, phase, ..tick }
    }

    fn settle(&mut self, now_qpc: i64, threads: &mut HashMap<u32, ThreadRec>, resolver: &Resolver) {
        let settled = match self.marks {
            Some(marks) if !marks.closed() => now_qpc.saturating_sub(self.stamp_lag),
            _ => i64::MAX,
        };
        if self.closed.is_some() {
            self.spare.extend(self.held.drain(..));
        }
        while self.held.front().is_some_and(|tick| tick.to_qpc <= settled) {
            let Some(tick) = self.held.pop_front() else { break };
            let place = self.marks.map_or(TickPlace::Before, |marks| marks.place(tick.from_qpc, tick.to_qpc));
            if place == TickPlace::Straddling {
                self.straddling.push(tick);
                continue;
            }
            if place != TickPlace::Before {
                self.cut_pre_score(threads);
            }
            if place == TickPlace::After {
                self.cut_score(threads);
            }
            self.commit(&tick, threads, resolver);
            self.spare.push(tick);
        }
        if let Some(marks) = self.marks.filter(|marks| marks.closed() && self.closed.is_none()) {
            self.closed = Some(self.close(marks, threads, resolver));
        }
    }

    fn cut(&mut self, threads: &mut HashMap<u32, ThreadRec>) -> Slice {
        Slice {
            bucket: std::mem::take(&mut self.bucket),
            threads: threads.iter_mut().map(|(&tid, thread)| (tid, thread.take_counts())).collect(),
        }
    }

    fn cut_pre_score(&mut self, threads: &mut HashMap<u32, ThreadRec>) {
        if self.pre_score.is_none() {
            self.pre_score = Some(self.cut(threads));
        }
    }

    fn cut_score(&mut self, threads: &mut HashMap<u32, ThreadRec>) {
        if self.score.is_none() {
            self.score = Some(self.cut(threads));
        }
    }

    fn close(&mut self, marks: ScoreMarks, threads: &mut HashMap<u32, ThreadRec>, resolver: &Resolver) -> Closed {
        self.cut_pre_score(threads);
        self.cut_score(threads);
        let exact = [&self.pre_score, &self.score].map(|slice| slice.as_ref().map(|slice| &slice.bucket));
        let exact = matches!(exact, [Some(before), Some(score)] if score.ticks > 0
            && before.within(i64::MIN, marks.start_qpc)
            && score.within(marks.start_qpc, marks.end_qpc)
            && self.bucket.within(marks.end_qpc, i64::MAX));
        if !exact {
            for tick in std::mem::take(&mut self.straddling) {
                self.commit(&tick, threads, resolver);
            }
        }
        let mut last = self.cut(threads);
        let slices = self.pre_score.take().zip(self.score.take());
        match slices {
            Some((before, score)) if exact => Closed {
                window: CaptureWindow::Score(marks),
                slice: score,
                beside: [(CaptureWindow::PreScore(marks), before), (CaptureWindow::PostScore(marks), last)]
                    .into_iter()
                    .filter(|(_, slice)| slice.bucket.ticks > 0)
                    .collect(),
            },
            slices => {
                if let Some((before, score)) = slices {
                    last.absorb(before);
                    last.absorb(score);
                }
                Closed { window: CaptureWindow::LateMarks(marks), slice: last, beside: Vec::new() }
            }
        }
    }

    fn commit(&mut self, tick: &HeldTick, threads: &mut HashMap<u32, ThreadRec>, resolver: &Resolver) {
        self.bucket.span(tick.from_qpc, tick.to_qpc);
        self.bucket.ticks += 1;
        self.bucket.samples += tick.samples.len() as u64;
        for sample in &tick.samples {
            let stack = &tick.stacks[sample.first_frame..sample.first_frame + sample.frames];
            self.commit_sample(sample, stack, tick.phase, threads.get_mut(&sample.tid), resolver);
        }
    }

    fn commit_sample(
        &mut self,
        sample: &HeldSample,
        stack: &[u64],
        phase: usize,
        thread: Option<&mut ThreadRec>,
        resolver: &Resolver,
    ) {
        let HeldSample { tid, cycles: delta, .. } = *sample;
        let top_pc = stack[0] as usize;
        let wait_stub = resolver.wait_name(top_pc);
        let is_wait = wait_stub.is_some() || delta < 150_000;

        if let Some(t) = thread {
            t.total_samples += 1;
            t.total_cycles = t.total_cycles.saturating_add(delta);
            let (samples, phases) = if is_wait {
                (&mut t.wait_samples, &mut t.phase_wait)
            } else {
                (&mut t.active_samples, &mut t.phase_active)
            };
            *samples += 1;
            phases[phase] = phases[phase].saturating_add(1);
        }

        if !is_wait {
            let e = self.bucket.self_rip.entry((tid, top_pc)).or_insert((0, 0));
            e.0 += 1;
            e.1 = e.1.saturating_add(delta);

            self.seen_uniq.clear();
            let mut first_game_rva = None;
            for &pc64 in stack {
                let pc = pc64 as usize;
                if self.seen_uniq.insert(pc) {
                    let ie = self.bucket.incl_pc.entry((tid, pc)).or_insert((0, 0));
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
                let ge = self.bucket.game_to_ext.entry((grva, top_pc)).or_insert((0, 0));
                ge.0 += 1;
                ge.1 = ge.1.saturating_add(delta);
            }
        } else {
            let wait_label = wait_stub
                .map(str::to_owned)
                .unwrap_or_else(|| resolver.fmt_pc(top_pc));
            // Collect up to 6 caller frames, preferring GAME frames if present.
            let mut callers = Vec::with_capacity(6);
            for &pc64 in stack.iter().skip(1) {
                let pc = pc64 as usize;
                if resolver.is_game(pc) {
                    callers.push(pc);
                    if callers.len() == 6 {
                        break;
                    }
                }
            }
            if callers.is_empty() {
                for &pc64 in stack.iter().skip(1).take(4) {
                    callers.push(pc64 as usize);
                }
            }
            let we = self
                .bucket
                .wait_chains
                .entry((tid, wait_label, callers))
                .or_insert((0, 0));
            we.0 += 1;
            we.1 += phase as u64;
        }
    }

}

fn add_pairs<K: std::hash::Hash + Eq>(into: &mut HashMap<K, (u64, u64)>, from: HashMap<K, (u64, u64)>) {
    for (key, (count, weight)) in from {
        let sum = into.entry(key).or_insert((0, 0));
        sum.0 += count;
        sum.1 = sum.1.saturating_add(weight);
    }
}

impl Bucket {
    fn span(&mut self, from_qpc: i64, to_qpc: i64) {
        (self.first_qpc, self.last_qpc) = if self.ticks == 0 {
            (from_qpc, to_qpc)
        } else {
            (self.first_qpc.min(from_qpc), self.last_qpc.max(to_qpc))
        };
    }

    fn within(&self, from_qpc: i64, to_qpc: i64) -> bool {
        self.ticks == 0 || self.first_qpc >= from_qpc && self.last_qpc <= to_qpc
    }

    fn absorb(&mut self, other: Self) {
        if other.ticks > 0 {
            self.span(other.first_qpc, other.last_qpc);
        }
        self.ticks += other.ticks;
        self.samples += other.samples;
        add_pairs(&mut self.self_rip, other.self_rip);
        add_pairs(&mut self.incl_pc, other.incl_pc);
        add_pairs(&mut self.game_to_ext, other.game_to_ext);
        add_pairs(&mut self.wait_chains, other.wait_chains);
    }

    fn histograms<'a>(&'a self, threads: &'a HashMap<u32, ThreadRec>, window: CaptureWindow) -> Histograms<'a> {
        Histograms { threads, bucket: self, window }
    }
}

fn profiler_loop(
    out_path: PathBuf,
    title_base: usize,
    title_size: usize,
    score_window: Option<ScoreWindowSource>,
) {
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

    let mut samples = Accumulator::new(score_window.map(|(source, _)| source), qpc_frequency() * SCORE_STAMP_LAG_MS / 1000);
    let mut last_tick_qpc = 0i64;
    let mut score_written = false;

    let mut scan_gen = 0u64;
    let mut tick = 0u64;
    let mut last_thread_scan = Instant::now() - Duration::from_secs(10);
    let mut last_flush = Instant::now();
    let mut stall_frame = 0u64;
    let mut stall_stage = 0usize;
    let stall_thresholds_ms: [u64; 5] = [120, 300, 700, 1500, 3000];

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
                                            boot_cycles: 0,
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
                    if is_idle_wait && t.boot_cycles < 5_000_000 {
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
            let phase = (since_present_ms as usize).min(47);
            let closed = samples.closed.is_some();
            let tick_qpc = qpc_now();
            let mut held = samples.tick(last_tick_qpc, tick_qpc, phase);
            last_tick_qpc = tick_qpc;
            for t in threads.values_mut() {
                let mut cyc = 0u64;
                let ok = unsafe { QueryThreadCycleTime(t.handle, &mut cyc) } != 0;
                if !ok {
                    continue;
                }
                let delta = cyc.saturating_sub(t.last_cycles);
                t.last_cycles = cyc;
                t.boot_cycles = t.boot_cycles.saturating_add(delta);
                if closed {
                    continue;
                }

                if delta > 0 || t.last_stack.is_empty() {
                    let prio = sample_stack(t.handle, &mut copy_buf, 48 * 1024, 24, &mut scratch_stack);
                    t.priority = prio;
                    t.last_stack.clear();
                    t.last_stack.extend_from_slice(&scratch_stack);
                }

                if !t.last_stack.is_empty() {
                    held.push(t.tid, &t.last_stack, delta);
                }
            }
            if closed {
                samples.spare.push(held);
            } else {
                samples.held.push_back(held);
            }
        }

        let polled_qpc = qpc_now();
        if let Some((_, poll)) = score_window {
            samples.observe(poll());
        }
        samples.settle(polled_qpc, &mut threads, &resolver);

        let flush_due = last_flush.elapsed() >= Duration::from_secs(8);
        if flush_due {
            last_flush = Instant::now();
            flush_long_frames(&events_path);
        }
        if let Some(closed) = &samples.closed {
            if !score_written && !FULL_DUMP_BUSY.load(Ordering::Acquire) {
                score_written = true;
                write_closed(closed, samples.straddling.len(), &out_path, &events_path, &resolver);
            }
        } else if let Some(window) = samples.capture().filter(|_| flush_due && samples.bucket.ticks > 0) {
            write_summary(&out_path, &events_path, &resolver, &samples.bucket.histograms(&threads, window));
        }
    }
}

fn write_closed(closed: &Closed, straddling_ticks: usize, out_path: &PathBuf, events_path: &PathBuf, resolver: &Resolver) {
    let Closed { window, slice, beside } = closed;
    write_summary(out_path, events_path, resolver, &slice.histograms(*window));
    for (window, slice) in beside {
        let _ = write_text(&beside_path(out_path, *window), resolver, &slice.histograms(*window));
    }
    let marks = window.marks().unwrap_or_default();
    let beside: Vec<_> = beside.iter().map(|(window, slice)| (window.label(), slice.bucket.ticks)).collect();
    let bucket = &slice.bucket;
    if matches!(window, CaptureWindow::LateMarks(_)) {
        tracing::warn!(source = marks.source, score_start_qpc = marks.start_qpc, score_end_qpc = marks.end_qpc,
            first_qpc = bucket.first_qpc, last_qpc = bucket.last_qpc, ticks = bucket.ticks,
            "REA profiler: the score marks came too late to part the samples, the capture is of the whole boot");
        return;
    }
    tracing::info!(source = marks.source, score_start_qpc = marks.start_qpc, score_end_qpc = marks.end_qpc,
        first_qpc = bucket.first_qpc, last_qpc = bucket.last_qpc, ticks = bucket.ticks, samples = bucket.samples,
        ?beside, straddling_ticks, "REA profiler: score window captured");
}

struct Histograms<'a> {
    threads: &'a HashMap<u32, ThreadRec>,
    bucket: &'a Bucket,
    window: CaptureWindow,
}

type Ranked = Vec<(usize, u64, u64, Vec<(u32, u64)>)>;

struct Ranking {
    modules: Vec<(String, u64, u64)>,
    active_cycles: u64,
    game_self: Ranked,
    game_incl: Ranked,
    self_rips: Ranked,
    incl_pcs: Ranked,
}

impl Ranking {
    fn new(resolver: &Resolver, histograms: &Histograms) -> Self {
        let mut mod_counts: HashMap<String, (u64, u64)> = HashMap::new();
        for (&(_, pc), &(cnt, cyc)) in &histograms.bucket.self_rip {
            let loc = resolver.fmt_pc(pc);
            let mname = loc.split(['+', '!']).next().unwrap_or("unknown").to_owned();
            let me = mod_counts.entry(mname).or_insert((0, 0));
            me.0 += cnt;
            me.1 = me.1.saturating_add(cyc);
        }
        let mut modules: Vec<(String, u64, u64)> = mod_counts
            .into_iter()
            .map(|(k, (c, cy))| (k, c, cy))
            .collect();
        modules.sort_by_key(|x| std::cmp::Reverse(x.2));
        let active_cycles = modules.iter().map(|x| x.2).sum::<u64>().max(1);
        let game_function = |pc| resolver.game_func_rva(pc);
        Self {
            modules,
            active_cycles,
            game_self: rank(&histograms.bucket.self_rip, game_function),
            game_incl: rank(&histograms.bucket.incl_pc, game_function),
            self_rips: rank(&histograms.bucket.self_rip, Some),
            incl_pcs: rank(&histograms.bucket.incl_pc, Some),
        }
    }
}

fn rank(
    samples: &HashMap<(u32, usize), (u64, u64)>,
    key: impl Fn(usize) -> Option<usize>,
) -> Ranked {
    let mut grouped: HashMap<usize, (u64, u64, HashMap<u32, u64>)> = HashMap::new();
    for (&(tid, pc), &(cnt, cyc)) in samples {
        if let Some(k) = key(pc) {
            let e = grouped.entry(k).or_insert_with(|| (0, 0, HashMap::new()));
            e.0 += cnt;
            e.1 = e.1.saturating_add(cyc);
            *e.2.entry(tid).or_insert(0) += cnt;
        }
    }
    let mut ranked: Ranked = grouped
        .into_iter()
        .map(|(k, (c, cy, tmap))| {
            let mut tv: Vec<(u32, u64)> = tmap.into_iter().collect();
            tv.sort_by_key(|x| std::cmp::Reverse(x.1));
            (k, c, cy, tv)
        })
        .collect();
    ranked.sort_by_key(|x| std::cmp::Reverse(x.2));
    ranked
}

fn flush_long_frames(events_path: &PathBuf) {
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
}

fn beside_path(out_path: &std::path::Path, window: CaptureWindow) -> PathBuf {
    let mut path = out_path.as_os_str().to_owned();
    path.push(format!(".{}.txt", window.label()));
    PathBuf::from(path)
}

fn write_text(path: &std::path::Path, resolver: &Resolver, histograms: &Histograms) -> Ranking {
    let m = mem_snapshot();
    let frames = FRAME_STATS
        .lock()
        .map(|stats| frames_in(histograms.window, &stats))
        .unwrap_or_default();
    let ranking = Ranking::new(resolver, histograms);
    let _ = std::fs::write(path, render_summary(resolver, histograms, &ranking, &m, &frames));
    ranking
}

fn write_summary(
    out_path: &PathBuf,
    events_path: &PathBuf,
    resolver: &Resolver,
    histograms: &Histograms,
) {
    flush_long_frames(events_path);
    let ranking = write_text(out_path, resolver, histograms);
    if !FULL_DUMP_BUSY.swap(true, Ordering::AcqRel) {
        let snapshot = FullDumpInput::new(resolver, histograms, ranking);
        let path = rea_full::path_for(out_path);
        let spawned = std::thread::Builder::new()
            .name("larp-rea-full".to_owned())
            .spawn(move || {
                let _ = rea_full::write_atomically(&path, &snapshot.render());
                FULL_DUMP_BUSY.store(false, Ordering::Release);
            });
        if spawned.is_err() {
            FULL_DUMP_BUSY.store(false, Ordering::Release);
        }
    }
    // Keep unused import check happy for `locate` if needed
    let _ = locate;
}

fn frames_in(window: CaptureWindow, stats: &[FrameStat]) -> Vec<(u32, u32)> {
    stats
        .iter()
        .filter(|frame| window.holds_frame(frame.present_qpc))
        .map(|frame| (frame.interval_us, frame.draws))
        .collect()
}

fn render_summary(
    resolver: &Resolver,
    histograms: &Histograms,
    ranking: &Ranking,
    m: &MemSnap,
    frames: &[(u32, u32)],
) -> String {
    use std::fmt::Write as _;

    let Histograms { threads, bucket, window } = *histograms;
    let Bucket { self_rip, incl_pc, game_to_ext, wait_chains, ticks, .. } = bucket;
    let mut out = String::with_capacity(65536);
    let _ = writeln!(out, "=== REA_PROFILE_SUMMARY ticks={ticks} window={} ===", window.label());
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
    if let Some(marks) = window.marks() {
        let _ = writeln!(
            out,
            "WINDOW source={} partition={} score_qpc={}..{} ticks_qpc={}..{}",
            marks.source, window.partition(), marks.start_qpc, marks.end_qpc, bucket.first_qpc, bucket.last_qpc
        );
    }

    // Frame stats
    if !frames.is_empty() {
        let mut ms_list: Vec<f64> = frames.iter().map(|&(us, _)| f64::from(us) / 1000.0).collect();
        let avg_draws: f64 =
            frames.iter().map(|&(_, d)| f64::from(d)).sum::<f64>() / frames.len() as f64;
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

    let tot_act_cyc = ranking.active_cycles;
    let _ = writeln!(out, "\n=== ACTIVE_CPU_BY_MODULE ===");
    for (mname, cnt, cyc) in ranking.modules.iter().take(20) {
        let _ = writeln!(
            out,
            "  {:<28} samples={:<6} cyc_pct={:5.2}%",
            mname,
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64
        );
    }

    let _ = writeln!(out, "\n=== TOP_GAME_FUNCTIONS_SELF (grouped by .pdata) ===");
    for (rva, cnt, cyc, tv) in ranking.game_self.iter().take(60) {
        let top_t: Vec<String> = tv.iter().take(4).map(|(tid, c)| format!("T{tid}:{c}")).collect();
        let _ = writeln!(
            out,
            "  GAME+{rva:<#10x} samples={:<5} cyc_pct={:5.2}% threads=[{}]",
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64,
            top_t.join(",")
        );
    }

    let _ = writeln!(out, "\n=== TOP_GAME_FUNCTIONS_INCLUSIVE (grouped by .pdata) ===");
    for (rva, cnt, cyc, tv) in ranking.game_incl.iter().take(60) {
        let top_t: Vec<String> = tv.iter().take(4).map(|(tid, c)| format!("T{tid}:{c}")).collect();
        let _ = writeln!(
            out,
            "  GAME+{rva:<#10x} samples={:<5} cyc_pct={:5.2}% threads=[{}]",
            cnt,
            *cyc as f64 * 100.0 / tot_act_cyc as f64,
            top_t.join(",")
        );
    }

    let _ = writeln!(out, "\n=== TOP_SELF_RIPS (active CPU) ===");
    for (pc, cnt, cyc, tv) in ranking.self_rips.iter().take(150) {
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

    let _ = writeln!(out, "\n=== TOP_INCLUSIVE_PCS (active CPU) ===");
    for (pc, cnt, cyc, tv) in ranking.incl_pcs.iter().take(150) {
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

    out
}

struct FullDumpInput {
    resolver: Resolver,
    ranking: Ranking,
    ticks: u64,
    window: CaptureWindow,
    window_qpc: (i64, i64),
    window_samples: u64,
    active_samples: u64,
    wait_samples: u64,
    sampled_active: u64,
    game_to_ext: HashMap<(usize, usize), (u64, u64)>,
    wait_chains: HashMap<(u32, String, Vec<usize>), (u64, u64)>,
}

impl FullDumpInput {
    fn new(resolver: &Resolver, histograms: &Histograms, ranking: Ranking) -> Self {
        Self {
            resolver: resolver.clone(),
            ranking,
            ticks: histograms.bucket.ticks,
            window: histograms.window,
            window_qpc: (histograms.bucket.first_qpc, histograms.bucket.last_qpc),
            window_samples: histograms.bucket.samples,
            active_samples: histograms.threads.values().map(|t| t.active_samples).sum(),
            wait_samples: histograms.threads.values().map(|t| t.wait_samples).sum(),
            sampled_active: histograms.bucket.self_rip.values().map(|v| v.0).sum(),
            game_to_ext: histograms.bucket.game_to_ext.clone(),
            wait_chains: histograms.bucket.wait_chains.clone(),
        }
    }

    fn render(&self) -> String {
        let resolver = &self.resolver;
        let modules: Vec<Module> = resolver
            .mods
            .iter()
            .map(|m| Module {
                name: m.name.clone(),
                path: m.path.clone(),
                base: m.base,
                size: m.end.saturating_sub(m.base),
            })
            .collect();
        let mut dump = FullDump::new(&Header {
            ticks: self.ticks,
            window: self.window.label(),
            score: self.window.marks().map(|marks| ScoreStamp {
                source: marks.source,
                partition: self.window.partition(),
                start_qpc: marks.start_qpc,
                end_qpc: marks.end_qpc,
            }),
            window_qpc: self.window_qpc,
            window_samples: self.window_samples,
            qpc_frequency: qpc_frequency(),
            active_samples: self.active_samples,
            wait_samples: self.wait_samples,
            sampled_active: self.sampled_active,
            sampled_wait: self.wait_chains.values().map(|v| v.0).sum(),
            active_cycles: self.ranking.active_cycles,
            game: (
                resolver.title_base,
                resolver.title_end - resolver.title_base,
            ),
            host: (resolver.larp_base, resolver.larp_end - resolver.larp_base),
            modules: &modules,
        });
        let origin = |pc: usize| Origin {
            pc,
            symbol: resolver.stub_label(pc),
        };
        for (pc, cnt, cyc, threads) in &self.ranking.self_rips {
            dump.pc_metric(
                "self",
                &resolver.fmt_pc(*pc),
                &origin(*pc),
                *cnt,
                *cyc,
                threads,
            );
        }
        for (kind, ranked) in [
            ("game_self", &self.ranking.game_self),
            ("game_incl", &self.ranking.game_incl),
        ] {
            for (rva, cnt, cyc, threads) in ranked {
                dump.metric(kind, &format!("GAME+{rva:#x}"), *cnt, *cyc, threads);
            }
        }
        let incl = &self.ranking.incl_pcs;
        let pcs: Vec<usize> = incl.iter().map(|row| row.0).collect();
        for ((pc, cnt, cyc, threads), key) in incl.iter().zip(resolver.pc_keys(&pcs)) {
            dump.pc_metric("incl", &key, &origin(*pc), *cnt, *cyc, threads);
        }
        let mut waits: Vec<_> = self.wait_chains.iter().collect();
        waits.sort_by_key(|w| std::cmp::Reverse(w.1.0));
        for ((tid, stub, callers), &(samples, phase_sum)) in waits {
            let stack: Vec<String> = callers.iter().map(|&pc| resolver.fmt_pc(pc)).collect();
            dump.wait(&WaitChain {
                tid: *tid,
                stub,
                stack: &stack,
                samples,
                phase_sum,
            });
        }
        let mut edges: Vec<_> = self.game_to_ext.iter().collect();
        edges.sort_by_key(|e| std::cmp::Reverse(e.1.1));
        for (&(grva, epc), &(samples, cycles)) in edges {
            dump.cpu_edge(
                &format!("GAME+{grva:#x}"),
                &resolver.fmt_pc(epc),
                samples,
                cycles,
            );
        }
        dump.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rea_full::tests::{Json, parse_json};
    use std::collections::{BTreeMap, BTreeSet};

    const GAME: usize = 0x5100_0000_0000;
    const HOST: usize = 0x5200_0000_0000;
    const DRIVER: usize = 0x5300_0000_0000;
    const NTDLL: usize = 0x5400_0000_0000;
    const STRAY: usize = 0x5500_0000_0000;
    const CYCLES: u64 = 1_000_003;
    const SHARED_FN: usize = GAME + 0x9_0000;
    const MEM: MemSnap = MemSnap {
        avail_phys_mb: 40_000,
        avail_page_mb: 60_000,
        ws_mb: 9_000,
        private_mb: 11_000,
        page_faults: 123_456,
        pf_delta: 78,
    };
    const FRAMES: [(u32, u32); 4] = [
        (16_000, 1_200),
        (17_500, 1_300),
        (130_000, 900),
        (16_600, 1_250),
    ];

    struct Fixture {
        resolver: Resolver,
        threads: HashMap<u32, ThreadRec>,
        bucket: Bucket,
    }

    fn thread(tid: u32, name: &str, cycles: u64, active: u64, waits: u64) -> ThreadRec {
        let mut phase_active = [0; 48];
        let mut phase_wait = [0; 48];
        for i in 0..48 {
            phase_active[i] = (i as u32 * tid) % 17;
            phase_wait[i] = (i as u32 + tid) % 11;
        }
        ThreadRec {
            tid,
            handle: std::ptr::null_mut(),
            name: name.to_owned(),
            start_loc: format!("GAME+{:#x}", tid * 0x10),
            priority: 2,
            last_cycles: 0,
            last_stack: Vec::new(),
            total_samples: active + waits,
            active_samples: active,
            wait_samples: waits,
            total_cycles: cycles,
            boot_cycles: cycles,
            phase_active,
            phase_wait,
            seen_gen: 1,
        }
    }

    impl Fixture {
        fn new() -> Self {
            let mut threads = HashMap::new();
            threads.insert(
                101,
                thread(101, "Render\"Thread\\1", 9_000_000_000, 500, 300),
            );
            threads.insert(202, thread(202, "Worker", 7_000_000_000, 300, 200));
            threads.insert(303, thread(303, "", 5_000_000, 0, 50));
            let hot = |i: usize| if i.is_multiple_of(2) { 101 } else { 202 };

            let mut self_rip = HashMap::new();
            let mut incl_pc = HashMap::new();
            for i in 0..130 {
                let pc = GAME + 0x1000 + i * 0x40;
                self_rip.insert((hot(i), pc), (i as u64 % 7 + 1, (i as u64 + 1) * CYCLES));
                incl_pc.insert((hot(i), pc), (i as u64 % 7 + 1, (i as u64 + 1) * CYCLES));
                incl_pc.insert(
                    (hot(i), GAME + 0x8_0000 + i * 0x40),
                    (3, (1_000 + i as u64) * CYCLES),
                );
            }
            for (tid, samples, n) in [(101, 5, 200), (202, 3, 201)] {
                self_rip.insert((tid, SHARED_FN), (samples, n * CYCLES));
                incl_pc.insert((tid, SHARED_FN), (samples, n * CYCLES));
            }
            for i in 0..20 {
                self_rip.insert(
                    (101, HOST + 0x2000 + i * 0x10),
                    (2, (131 + i as u64) * CYCLES),
                );
                incl_pc.insert(
                    (101, HOST + 0x2000 + i * 0x10),
                    (2, (2_000 + i as u64) * CYCLES),
                );
            }
            for i in 0..10 {
                self_rip.insert(
                    (202, DRIVER + 0x300 + i * 0x20),
                    (4, (151 + i as u64) * CYCLES),
                );
            }
            for i in 0..5 {
                self_rip.insert((101, STRAY + i * 0x100), (1, (161 + i as u64) * CYCLES));
            }
            self_rip.insert((202, NTDLL + 0x105), (6, 170 * CYCLES));

            let mut game_to_ext = HashMap::new();
            for i in 0..90 {
                game_to_ext.insert(
                    (0x1000 + i * 0x40, DRIVER + 0x400 + i * 8),
                    (i as u64 % 5 + 1, (3_000 + i as u64) * CYCLES),
                );
            }

            let mut wait_chains = HashMap::new();
            for i in 0..130 {
                let stub = [
                    "ntdll!NtWaitForSingleObject",
                    "win32u!NtUserGetMessage",
                    "ntdll!NtDelayExecution",
                ][i % 3];
                let callers = vec![GAME + 0x8_0000 + i * 0x40, GAME + 0x1000 + (i % 7) * 0x40];
                let samples = 1_000 + i as u64;
                wait_chains.insert(
                    (hot(i), stub.to_owned(), callers),
                    (samples, (i as u64 % 40) * samples),
                );
            }
            for i in 0..10 {
                wait_chains.insert(
                    (
                        303,
                        "ntdll!NtRemoveIoCompletion".to_owned(),
                        vec![HOST + 0x50 + i],
                    ),
                    (5_000 + i as u64, 0),
                );
            }

            let resolver = Resolver {
                title_base: GAME,
                title_end: GAME + 0x100_0000,
                larp_base: HOST,
                larp_end: HOST + 0x10_0000,
                mods: vec![
                    ModInfo {
                        base: DRIVER,
                        end: DRIVER + 0x10_0000,
                        name: "nvwgf2umx.dll".to_owned(),
                        path:
                            r"C:\Windows\System32\DriverStore\FileRepository\nv_dispi\nvwgf2umx.dll"
                                .to_owned(),
                    },
                    ModInfo {
                        base: NTDLL,
                        end: NTDLL + 0x20_0000,
                        name: "ntdll.dll".to_owned(),
                        path: r"C:\Windows\SYSTEM32\ntdll.dll".to_owned(),
                    },
                ],
                wait_stubs: vec![WaitStub {
                    start: NTDLL + 0x100,
                    end: NTDLL + 0x130,
                    name: "ntdll!NtWaitForSingleObject",
                }],
                last_refresh: Instant::now(),
            };
            Self {
                resolver,
                threads,
                bucket: Bucket {
                    self_rip,
                    incl_pc,
                    game_to_ext,
                    wait_chains,
                    ticks: 4_000,
                    samples: 1_350,
                    first_qpc: 70,
                    last_qpc: 7_000,
                },
            }
        }

        fn histograms(&self) -> Histograms<'_> {
            self.bucket.histograms(&self.threads, CaptureWindow::WholeBoot)
        }

        fn summary(&self) -> String {
            let histograms = self.histograms();
            let ranking = Ranking::new(&self.resolver, &histograms);
            render_summary(&self.resolver, &histograms, &ranking, &MEM, &FRAMES)
        }

        fn full_dump(&self) -> Vec<Json> {
            let histograms = self.histograms();
            let ranking = Ranking::new(&self.resolver, &histograms);
            let text = FullDumpInput::new(&self.resolver, &histograms, ranking).render();
            assert!(text.ends_with('\n'));
            text.lines().map(parse_json).collect()
        }
    }

    fn section_rows(text: &str, section: &str) -> usize {
        let header = format!("=== {section} ");
        let mut lines = text.lines().skip_while(|line| !line.starts_with(&header));
        assert!(lines.next().is_some(), "missing {section}");
        lines.take_while(|line| !line.is_empty()).count()
    }

    #[test]
    fn the_text_summary_keeps_its_format_and_caps() {
        let text = Fixture::new().summary();
        for (section, rows) in [
            ("THREADS", 3),
            ("FRAME_PHASE_TIMELINE", 3),
            ("ACTIVE_CPU_BY_MODULE", 9),
            ("TOP_GAME_FUNCTIONS_SELF", 60),
            ("TOP_GAME_FUNCTIONS_INCLUSIVE", 60),
            ("TOP_SELF_RIPS", 150),
            ("TOP_INCLUSIVE_PCS", 150),
            ("TOP_GAME_TO_EXTERNAL_CALLS", 80),
            ("TOP_CRITICAL_WAIT_CHAINS", 120),
        ] {
            assert_eq!(section_rows(&text, section), rows, "{section}");
        }
        assert!(text.starts_with("=== REA_PROFILE_SUMMARY ticks=4000 window=whole_boot ===\n"));
        assert!(text.contains("\nFRAMES n=4 "));
        assert!(text.contains("\n  GAME+0x90000    samples=8     cyc_pct="));
        assert!(text.contains("threads=[T101:5,T202:3]"));
        assert_eq!(
            blake3::hash(text.replacen(" window=whole_boot", "", 1).as_bytes()).to_hex().as_str(),
            "dc29080a85b6e7e33ebb458501c7edb3fe36a708e09e70f1e0e30e978ebd9d9c"
        );
    }

    const LAG: i64 = 50;
    const SOURCE: &str = "BenchEventPageV4";
    const MARKS: ScoreMarks = ScoreMarks { source: SOURCE, start_qpc: 105, end_qpc: 215 };

    fn run_ticks(
        accumulator: &mut Accumulator,
        fixture: &mut Fixture,
        until: i64,
        stamps: impl Fn(i64) -> (i64, i64),
    ) {
        let stack = [(GAME + 0x1000) as u64, (GAME + 0x2000) as u64];
        for now in (10..=until).step_by(10) {
            let mut tick = accumulator.tick(now - 10, now, 3);
            tick.push(101, &stack, CYCLES + now as u64);
            accumulator.held.push_back(tick);
            accumulator.observe(stamps(now));
            accumulator.settle(now, &mut fixture.threads, &fixture.resolver);
        }
    }

    fn stamped_late(now: i64) -> (i64, i64) {
        (if now >= 140 { 105 } else { 0 }, if now >= 250 { 215 } else { 0 })
    }

    fn unprofiled() -> Fixture {
        let mut fixture = Fixture::new();
        for thread in fixture.threads.values_mut() {
            thread.take_counts();
        }
        fixture
    }

    fn assert_holds(bucket: &Bucket, threads: &HashMap<u32, ThreadRec>, first: i64, last: i64) {
        let cycles: u64 = (first..=last).step_by(10).map(|at| CYCLES + at as u64).sum();
        let count = ((last - first) / 10 + 1) as u64;
        assert_eq!((bucket.ticks, bucket.samples), (count, count));
        assert_eq!((bucket.first_qpc, bucket.last_qpc), (first - 10, last));
        assert_eq!(bucket.self_rip, HashMap::from([((101, GAME + 0x1000), (count, cycles))]));
        assert_eq!(
            bucket.incl_pc,
            HashMap::from([
                ((101, GAME + 0x1000), (count, cycles)),
                ((101, GAME + 0x2000), (count, cycles)),
            ])
        );
        let thread = &threads[&101];
        assert_eq!((thread.total_cycles, thread.active_samples), (cycles, count));
        assert_eq!(thread.phase_active[3], count as u32);
    }

    #[test]
    fn a_score_window_counts_exactly_the_ticks_inside_its_stamps() {
        let mut fixture = unprofiled();
        let mut accumulator = Accumulator::new(Some(SOURCE), LAG);
        run_ticks(&mut accumulator, &mut fixture, 400, stamped_late);
        assert_eq!(accumulator.capture(), Some(CaptureWindow::Score(MARKS)));
        assert_parted(&accumulator, MARKS, [(10, 100), (120, 210), (230, 250)]);
        assert_eq!(accumulator.straddling.len(), 2);
    }

    fn assert_parted(accumulator: &Accumulator, marks: ScoreMarks, [before, score, after]: [(i64, i64); 3]) {
        let closed = accumulator.closed.as_ref().unwrap();
        assert_eq!(closed.window, CaptureWindow::Score(marks));
        assert_holds(&closed.slice.bucket, &closed.slice.threads, score.0, score.1);
        let windows: Vec<_> = closed.beside.iter().map(|(window, _)| *window).collect();
        assert_eq!(windows, [CaptureWindow::PreScore(marks), CaptureWindow::PostScore(marks)]);
        for ((_, slice), (first, last)) in closed.beside.iter().zip([before, after]) {
            assert_holds(&slice.bucket, &slice.threads, first, last);
        }
    }

    const LATE: ScoreMarks = ScoreMarks { source: SOURCE, start_qpc: 100, end_qpc: 500 };

    #[test]
    fn an_end_mark_seen_350_ms_late_moves_no_sample_into_the_score() {
        for end_seen in [500, 530, 850, 5_400] {
            let mut fixture = unprofiled();
            let mut accumulator = Accumulator::new(Some(SOURCE), SCORE_STAMP_LAG_MS);
            let stamps = |now| (if now >= 100 { 100 } else { 0 }, if now >= end_seen { 500 } else { 0 });
            run_ticks(&mut accumulator, &mut fixture, 6_000, stamps);
            let closed = accumulator.closed.as_ref().unwrap();
            assert_eq!((closed.window, closed.slice.bucket.ticks, closed.slice.bucket.samples), (CaptureWindow::Score(LATE), 40, 40));
            assert_eq!((closed.slice.bucket.first_qpc, closed.slice.bucket.last_qpc), (100, 500));
            if end_seen > 500 {
                assert_parted(&accumulator, LATE, [(10, 100), (110, 500), (510, end_seen)]);
            }
        }
    }

    #[test]
    fn a_mark_seen_after_its_samples_were_merged_names_no_score_window() {
        const HOLD: i64 = 250;
        for (start_seen, end_seen) in [(100, 850), (400, 520), (450, 900)] {
            let mut fixture = unprofiled();
            let mut accumulator = Accumulator::new(Some(SOURCE), HOLD);
            let stamps = |now| (if now >= start_seen { 100 } else { 0 }, if now >= end_seen { 500 } else { 0 });
            run_ticks(&mut accumulator, &mut fixture, 1_000, stamps);
            let closed = accumulator.closed.as_ref().unwrap();
            assert_eq!(closed.window, CaptureWindow::LateMarks(LATE), "start seen at {start_seen}, end at {end_seen}");
            assert_eq!(closed.window.label(), "whole_boot");
            assert!(closed.beside.is_empty());
            assert_holds(&closed.slice.bucket, &closed.slice.threads, 10, end_seen);
        }
    }

    #[test]
    fn a_tick_across_a_mark_is_in_no_part_and_a_whole_boot_fallback_keeps_it() {
        let marks = ScoreMarks { source: SOURCE, start_qpc: 105, end_qpc: 495 };
        for (hold, window, ticks) in [(1_000, CaptureWindow::Score(marks), 38), (250, CaptureWindow::LateMarks(marks), 85)] {
            let mut fixture = unprofiled();
            let mut accumulator = Accumulator::new(Some(SOURCE), hold);
            let stamps = |now| (if now >= 110 { 105 } else { 0 }, if now >= 850 { 495 } else { 0 });
            run_ticks(&mut accumulator, &mut fixture, 1_000, stamps);
            let closed = accumulator.closed.as_ref().unwrap();
            assert_eq!((closed.window, closed.slice.bucket.ticks), (window, ticks));
        }
    }

    #[test]
    fn a_whole_boot_profile_counts_every_tick_at_once() {
        let mut fixture = unprofiled();
        let mut accumulator = Accumulator::new(None, LAG);
        run_ticks(&mut accumulator, &mut fixture, 400, stamped_late);
        assert_eq!(accumulator.capture(), Some(CaptureWindow::WholeBoot));
        assert!(accumulator.closed.is_none() && accumulator.held.is_empty() && accumulator.pre_score.is_none());
        assert_holds(&accumulator.bucket, &fixture.threads, 10, 400);
    }

    #[test]
    fn a_score_window_that_never_opens_stays_a_whole_boot_capture() {
        let mut fixture = unprofiled();
        let mut accumulator = Accumulator::new(Some(SOURCE), LAG);
        run_ticks(&mut accumulator, &mut fixture, 400, |_| (0, 0));
        assert_eq!(accumulator.capture(), Some(CaptureWindow::WholeBoot));
        assert!(accumulator.closed.is_none() && accumulator.pre_score.is_none());
        assert_holds(&accumulator.bucket, &fixture.threads, 10, 350);
    }

    #[test]
    fn a_score_window_that_never_closes_is_not_named_one() {
        let mut fixture = unprofiled();
        let mut accumulator = Accumulator::new(Some(SOURCE), LAG);
        run_ticks(&mut accumulator, &mut fixture, 400, |now| (stamped_late(now).0, 0));
        assert_eq!(accumulator.capture(), None);
        let before = accumulator.pre_score.as_ref().unwrap();
        assert_holds(&before.bucket, &before.threads, 10, 100);
    }

    #[test]
    fn frame_stats_follow_the_profile_window() {
        let stats: Vec<FrameStat> = (1..=6)
            .map(|i| FrameStat { present_qpc: i * 100, interval_us: i as u32, draws: 1 })
            .collect();
        let intervals = |window| -> Vec<u32> {
            frames_in(window, &stats).into_iter().map(|(interval, _)| interval).collect()
        };
        let marks = ScoreMarks { source: SOURCE, start_qpc: 300, end_qpc: 500 };
        assert_eq!(intervals(CaptureWindow::WholeBoot), [1, 2, 3, 4, 5, 6]);
        assert_eq!(intervals(CaptureWindow::PreScore(marks)), [1, 2]);
        assert_eq!(intervals(CaptureWindow::Score(marks)), [3, 4, 5]);
        assert_eq!(intervals(CaptureWindow::PostScore(marks)), [6]);
        assert_eq!(intervals(CaptureWindow::LateMarks(marks)), [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn both_captures_name_their_window() {
        let fixture = Fixture::new();
        for (window, label, stamps) in [
            (CaptureWindow::WholeBoot, "whole_boot", None),
            (CaptureWindow::PreScore(MARKS), "pre_score", Some("exact")),
            (CaptureWindow::Score(MARKS), "score_window", Some("exact")),
            (CaptureWindow::PostScore(MARKS), "post_score", Some("exact")),
            (CaptureWindow::LateMarks(MARKS), "whole_boot", Some("late_marks")),
        ] {
            let histograms = fixture.bucket.histograms(&fixture.threads, window);
            let ranking = Ranking::new(&fixture.resolver, &histograms);
            let text = render_summary(&fixture.resolver, &histograms, &ranking, &MEM, &FRAMES);
            assert!(text.starts_with(&format!("=== REA_PROFILE_SUMMARY ticks=4000 window={label} ===\nBASES ")));
            let stamped = stamps.map(|partition| {
                format!("\nWINDOW source={SOURCE} partition={partition} score_qpc=105..215 ticks_qpc=70..7000\n")
            });
            assert_eq!(text.contains("\nWINDOW "), stamped.is_some());
            assert!(stamped.is_none_or(|stamped| text.contains(&stamped)));
            let dump = FullDumpInput::new(&fixture.resolver, &histograms, ranking).render();
            let head = parse_json(dump.lines().next().unwrap());
            assert_eq!(head.text("window"), label);
            assert_eq!((head.number("window_start_qpc"), head.number("window_end_qpc")), (70.0, 7_000.0));
            assert_eq!(head.number("window_samples"), 1_350.0);
            assert_eq!(head.number("qpc_frequency"), qpc_frequency() as f64);
            assert_eq!(head.get("score_start_qpc").is_some(), stamps.is_some());
            if let Some(partition) = stamps {
                assert_eq!((head.number("score_start_qpc"), head.number("score_end_qpc")), (105.0, 215.0));
                assert_eq!((head.text("score_mark_source"), head.text("score_partition")), (SOURCE, partition));
            }
        }
    }

    static DUMPING: Mutex<()> = Mutex::new(());
    static MARKED: [std::sync::atomic::AtomicI64; 2] = [const { std::sync::atomic::AtomicI64::new(0) }; 2];

    fn marked() -> (i64, i64) {
        let [start, end] = MARKED.each_ref().map(|mark| mark.load(Ordering::Acquire));
        (start, end)
    }

    #[test]
    fn a_running_profiler_reports_stalls_before_the_score_window_and_then_writes_both_captures() {
        let _dumping = DUMPING.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("rea-score-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let summary = dir.join("rea_profile.txt");
        let pre_score = dir.join("rea_profile.txt.pre_score.txt");
        let _ = START_INSTANT.set(Instant::now());
        IN_WORLD.store(true, Ordering::Release);
        let out = summary.clone();
        std::thread::spawn(move || profiler_loop(out, GAME, 0x100_0000, Some((SOURCE, marked))));
        let events = dir.join("rea_profile.txt.events.log");
        let deadline = Instant::now() + Duration::from_secs(20);
        while !std::fs::read_to_string(&events).is_ok_and(|text| text.contains("=== STALL_SNAPSHOT ")) {
            assert!(Instant::now() < deadline, "no stall snapshot before the score window");
            std::thread::sleep(Duration::from_millis(20));
        }
        for mark in &MARKED {
            std::thread::sleep(Duration::from_millis(700));
            assert!(!summary.exists() && !pre_score.exists());
            mark.store(qpc_now(), Ordering::Release);
        }
        let full = rea_full::path_for(&summary);
        let deadline = Instant::now() + Duration::from_secs(20);
        while !(pre_score.exists() && full.exists()) || FULL_DUMP_BUSY.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "the score window was never written");
            std::thread::sleep(Duration::from_millis(20));
        }
        let first = |path: &std::path::Path| std::fs::read_to_string(path).unwrap().lines().next().unwrap().to_owned();
        assert!(first(&summary).ends_with(" window=score_window ==="));
        assert!(first(&pre_score).ends_with(" window=pre_score ==="));
        let head = parse_json(&first(&full));
        let (start, end) = marked();
        assert_eq!(head.text("window"), "score_window");
        assert_eq!((head.number("score_start_qpc"), head.number("score_end_qpc")), (start as f64, end as f64));
        assert!(head.number("window_start_qpc") >= start as f64 && head.number("window_end_qpc") <= end as f64);
        assert!(head.number("total_ticks") > 1.0);
    }

    #[test]
    fn the_full_dump_keeps_every_sampled_row() {
        let fixture = Fixture::new();
        let rows = fixture.full_dump();
        let head = &rows[0];
        assert_eq!(head.text("type"), "capture");
        assert_eq!(head.number("total_ticks"), 4_000.0);
        assert_eq!(head.number("total_active_samples"), 800.0);
        assert_eq!(head.number("total_wait_samples"), 550.0);
        assert_eq!(head.number("active_cores"), 0.2);
        let Some(Json::List(modules)) = head.get("modules") else {
            panic!("no modules")
        };
        assert_eq!(modules.len(), 2);
        assert_eq!(modules[0].text("path"), fixture.resolver.mods[0].path);

        let mut metrics: BTreeMap<&str, Vec<&Json>> = BTreeMap::new();
        let mut edges: BTreeMap<&str, Vec<&Json>> = BTreeMap::new();
        for row in &rows[1..] {
            match row.text("type") {
                "metric" => metrics
                    .entry(row.text("metric_kind"))
                    .or_default()
                    .push(row),
                "edge" => edges.entry(row.text("source")).or_default().push(row),
                other => panic!("unexpected row type {other}"),
            }
        }
        let count = |kind: &str| metrics.get(kind).map_or(0, Vec::len);
        assert_eq!(count("self"), 167);
        assert_eq!(count("game_self"), 131);
        assert_eq!(count("game_incl"), 261);
        assert_eq!(count("wait"), 140);
        assert_eq!(count("incl"), 281);
        assert_eq!(edges["cpu"].len(), 90);

        let total = |kind: &str| {
            metrics[kind]
                .iter()
                .map(|r| r.number("samples"))
                .sum::<f64>()
        };
        let self_total: u64 = fixture.bucket.self_rip.values().map(|v| v.0).sum();
        let wait_total: u64 = fixture.bucket.wait_chains.values().map(|v| v.0).sum();
        assert_eq!(total("self"), self_total as f64);
        assert_eq!(head.number("sampled_active_samples"), self_total as f64);
        assert_eq!(total("wait"), wait_total as f64);
        assert_eq!(head.number("sampled_wait_samples"), wait_total as f64);
        let pct_sum: f64 = metrics["self"].iter().map(|r| r.number("cyc_pct")).sum();
        assert!((pct_sum - 100.0).abs() < 1e-3, "{pct_sum}");

        let keys: BTreeSet<&str> = metrics["self"].iter().map(|r| r.text("func_key")).collect();
        let expected: BTreeSet<String> = fixture.bucket.self_rip
            .keys()
            .map(|&(_, pc)| fixture.resolver.fmt_pc(pc))
            .collect();
        assert_eq!(keys, expected.iter().map(String::as_str).collect());
        let incl_keys: BTreeSet<&str> =
            metrics["incl"].iter().map(|r| r.text("func_key")).collect();
        let expected_incl: BTreeSet<String> = fixture.bucket.incl_pc
            .keys()
            .map(|&(_, pc)| fixture.resolver.fmt_raw_pc(pc))
            .collect();
        assert_eq!(
            incl_keys,
            expected_incl.iter().map(String::as_str).collect()
        );
        let incl_total: u64 = fixture.bucket.incl_pc.values().map(|v| v.0).sum();
        assert_eq!(total("incl"), incl_total as f64);
        let host_incl = metrics["incl"]
            .iter()
            .filter(|r| r.text("module") == "LARP")
            .count();
        assert_eq!(host_incl, 20);
        assert_eq!(count("incl") - host_incl, count("game_incl"));
        let incl_shared = metrics["incl"]
            .iter()
            .find(|r| r.text("func_key") == "GAME+0x90000")
            .unwrap();
        assert_eq!(incl_shared.number("samples"), 8.0);
        let game_rvas: BTreeSet<u64> = metrics["game_self"]
            .iter()
            .map(|r| r.number("rva") as u64)
            .collect();
        let expected_rvas: BTreeSet<u64> = fixture.bucket.self_rip
            .keys()
            .filter(|&&(_, pc)| fixture.resolver.is_game(pc))
            .map(|&(_, pc)| (pc - GAME) as u64)
            .collect();
        assert_eq!(game_rvas, expected_rvas);
        let shared = metrics["game_self"]
            .iter()
            .find(|r| r.text("func_key") == "GAME+0x90000")
            .unwrap();
        assert_eq!(shared.number("samples"), 8.0);
        assert_eq!(
            shared.get("top_threads_json"),
            Some(&Json::Object(vec![
                ("T101".into(), Json::Number(5.0)),
                ("T202".into(), Json::Number(3.0))
            ]))
        );

        let cpu_edges: BTreeMap<(String, String), f64> = edges["cpu"]
            .iter()
            .map(|r| {
                (
                    (
                        r.text("caller_key").to_owned(),
                        r.text("callee_key").to_owned(),
                    ),
                    r.number("samples"),
                )
            })
            .collect();
        let expected: BTreeMap<(String, String), f64> = fixture.bucket.game_to_ext
            .iter()
            .map(|(&(grva, epc), &(samples, _))| {
                (
                    (format!("GAME+{grva:#x}"), fixture.resolver.fmt_pc(epc)),
                    samples as f64,
                )
            })
            .collect();
        assert_eq!(cpu_edges, expected);
        let edge = edges["cpu"]
            .iter()
            .find(|r| r.text("caller_key") == "GAME+0x1000")
            .unwrap();
        assert_eq!(edge.text("caller_module"), "GAME");
        assert_eq!(edge.number("caller_rva"), f64::from(0x1000));
        assert_eq!(edge.text("callee_module"), "nvwgf2umx.dll");
        assert_eq!(edge.number("callee_rva"), f64::from(0x400));

        let idle: Vec<&&Json> = metrics["wait"]
            .iter()
            .filter(|r| r.text("func_key") == "ntdll!NtRemoveIoCompletion")
            .collect();
        assert_eq!(idle.len(), 10);
        let wait_edge_samples: f64 = edges["wait"]
            .iter()
            .filter(|r| r.text("callee_key") == "ntdll!NtRemoveIoCompletion")
            .map(|r| r.number("samples"))
            .sum();
        assert_eq!(wait_edge_samples, (5_000..5_010).sum::<u64>() as f64);
    }

    #[test]
    fn incl_rows_keep_every_pc_inside_one_wait_stub() {
        let mut fixture = Fixture::new();
        let twin = STRAY + 0x10_0000;
        fixture.resolver.mods.push(ModInfo {
            base: twin,
            end: twin + 0x1000,
            name: "ntdll.dll".to_owned(),
            path: r"C:\Other\ntdll.dll".to_owned(),
        });
        for (tid, pc, samples) in [
            (101, NTDLL + 0x105, 2),
            (202, NTDLL + 0x110, 5),
            (101, NTDLL + 0x200, 3),
            (202, twin + 0x200, 4),
            (101, STRAY + 0x50, 1),
        ] {
            fixture.bucket.incl_pc
                .insert((tid, pc), (samples, samples * CYCLES));
        }
        let resolver = &fixture.resolver;
        assert_eq!(
            resolver.fmt_pc(NTDLL + 0x105),
            resolver.fmt_pc(NTDLL + 0x110)
        );
        assert_eq!(
            resolver.fmt_raw_pc(NTDLL + 0x200),
            resolver.fmt_raw_pc(twin + 0x200)
        );

        let rows = fixture.full_dump();
        let incl: Vec<&Json> = rows[1..]
            .iter()
            .filter(|r| r.text("type") == "metric" && r.text("metric_kind") == "incl")
            .collect();
        let keys: BTreeSet<&str> = incl.iter().map(|r| r.text("func_key")).collect();
        let pcs: BTreeSet<&str> = incl.iter().map(|r| r.text("pc")).collect();
        let expected_pcs: BTreeSet<String> = fixture.bucket.incl_pc
            .keys()
            .map(|&(_, pc)| format!("{pc:#x}"))
            .collect();
        assert_eq!(incl.len(), expected_pcs.len());
        assert_eq!(keys.len(), incl.len());
        assert_eq!(pcs, expected_pcs.iter().map(String::as_str).collect());
        let incl_total: u64 = fixture.bucket.incl_pc.values().map(|v| v.0).sum();
        let sum: f64 = incl.iter().map(|r| r.number("samples")).sum();
        assert_eq!(sum, incl_total as f64);

        let row = |pc: usize| {
            *incl
                .iter()
                .find(|r| r.text("pc") == format!("{pc:#x}"))
                .unwrap()
        };
        for (pc, key, samples) in [
            (NTDLL + 0x105, "ntdll.dll+0x105", 2.0),
            (NTDLL + 0x110, "ntdll.dll+0x110", 5.0),
        ] {
            let stub = row(pc);
            assert_eq!(stub.text("func_key"), key);
            assert_eq!(stub.text("module"), "ntdll.dll");
            assert_eq!(stub.number("rva"), (pc - NTDLL) as f64);
            assert_eq!(stub.text("symbol"), "ntdll!NtWaitForSingleObject");
            assert_eq!(stub.number("samples"), samples);
        }
        assert_eq!(
            row(NTDLL + 0x200).text("func_key"),
            format!("ntdll.dll+0x200@{:#x}", NTDLL + 0x200)
        );
        assert_eq!(
            row(twin + 0x200).text("func_key"),
            format!("ntdll.dll+0x200@{:#x}", twin + 0x200)
        );
        assert_eq!(row(NTDLL + 0x200).get("symbol"), Some(&Json::Null));
        assert_eq!(
            row(STRAY + 0x50).text("func_key"),
            format!("{:#x}", STRAY + 0x50)
        );

        let head = &rows[0];
        let self_total: u64 = fixture.bucket.self_rip.values().map(|v| v.0).sum();
        assert_eq!(head.number("sampled_active_samples"), self_total as f64);
    }

    #[test]
    fn a_flush_writes_the_summary_and_its_full_dump() {
        let _dumping = DUMPING.lock().unwrap_or_else(|e| e.into_inner());
        let fixture = Fixture::new();
        let dir = std::env::temp_dir().join(format!("rea-flush-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let summary = dir.join("rea_profile.txt");
        let events = dir.join("rea_profile.txt.events.log");
        write_summary(&summary, &events, &fixture.resolver, &fixture.histograms());
        let full = dir.join("rea_profile.txt.full.jsonl");
        let deadline = Instant::now() + Duration::from_secs(10);
        while FULL_DUMP_BUSY.load(Ordering::Acquire) || !full.exists() {
            assert!(Instant::now() < deadline, "the full dump never landed");
            std::thread::sleep(Duration::from_millis(5));
        }
        let text = std::fs::read_to_string(&summary).unwrap();
        assert_eq!(section_rows(&text, "TOP_GAME_FUNCTIONS_SELF"), 60);
        let rows: Vec<Json> = std::fs::read_to_string(&full)
            .unwrap()
            .lines()
            .map(parse_json)
            .collect();
        assert_eq!(rows.len(), fixture.full_dump().len());
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["rea_profile.txt", "rea_profile.txt.full.jsonl"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
