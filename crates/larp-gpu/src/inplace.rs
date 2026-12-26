//! Zero-copy fed graphics heap reads (`LARP_INPLACE`, ported from bandaid/jaxe;
//! default OFF to match `launch.ps1`; set `LARP_INPLACE=1`/`on` to read fed sections
//! in place, or `LARP_INPLACE=probe` to probe sections without copying in place).
//!
//! The title's physical pages are sections committed whole (`SEC_COMMIT`) by
//! `larp_hle::modules::xmem` (`XMemAllocatePhysicalPages`), mapped into title
//! addresses via `crate::titleviews`. Each whole section is opened once via
//! `ID3D12Device3::OpenExistingHeapFromFileMapping` and covered by non-overlapping
//! 256 MiB placed buffers (`CreatePlacedResource` with
//! `D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER`). Cache write-back and transient
//! release announcements read directly from title RAM via the GPU copy engine,
//! eliminating ~14 ms/frame of CPU memcpy into upload memory.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// What `LARP_INPLACE` asks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Unset, empty, `0`, or `off` (bare-exe default, matching `launch.ps1`):
    /// CPU staging copies only; nothing of this module runs.
    Off,
    /// `1` or `on`: cache write-backs and transient releases of the fed heap
    /// read directly from title memory via the GPU copy engine.
    On,
    /// `probe`: sections behind the fed heap are probed once at fill; copies as before.
    Probe,
}

fn parse_mode(raw: Option<&str>) -> Mode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "0" | "off" | "false" | "no") => Mode::Off,
        Some("probe") => Mode::Probe,
        Some("1" | "on" | "true" | "yes") => Mode::On,
        Some(other) => {
            tracing::warn!("fed heap in-place: unknown LARP_INPLACE={other}; using off");
            Mode::Off
        }
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(std::env::var("LARP_INPLACE").ok().as_deref());
        tracing::info!(?m, "fed heap in-place copies (LARP_INPLACE)");
        m
    })
}

/// Whether in-place copies or probes need a fully committed section.
pub fn needs_whole_section() -> bool {
    mode() != Mode::Off
}

/// Whether copies read in place ([`Mode::On`]).
#[inline]
pub(crate) fn on() -> bool {
    mode() == Mode::On
}

/// Bytes of a section covered by one placed buffer (non-overlapping windows).
pub(crate) const WINDOW: u64 = 256 << 20;

struct Section {
    size: u64,
    whole: bool,
    heap: Option<Option<ID3D12Heap>>,
    windows: HashMap<u64, Option<ID3D12Resource>>,
}

static SECTIONS: Mutex<BTreeMap<usize, Section>> = Mutex::new(BTreeMap::new());

fn sections() -> std::sync::MutexGuard<'static, BTreeMap<usize, Section>> {
    SECTIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The runtime made section `handle` of `size` bytes (`larp_hle` xmem).
pub fn section_made(handle: usize, size: u64, whole: bool) {
    if mode() == Mode::Off {
        return;
    }
    let old = sections().insert(handle, Section { size, whole, heap: None, windows: HashMap::new() });
    if let Some(old) = old {
        let_go(old);
    }
}

/// Section `handle` is about to be closed: retire its host heap and placed
/// buffers once in-flight submissions complete.
pub fn section_gone(handle: usize) {
    if mode() == Mode::Off {
        return;
    }
    let gone = sections().remove(&handle);
    if let Some(gone) = gone {
        STATS[GONE].fetch_add(1, Ordering::Relaxed);
        let_go(gone);
    }
}

fn let_go(section: Section) {
    let buffers: Vec<ID3D12Resource> = section.windows.into_values().flatten().collect();
    let heap = section.heap.flatten();
    if heap.is_some() || !buffers.is_empty() {
        crate::host::retire_release(0, (buffers, heap));
    }
}

/// Opens section `handle` as a host heap via `OpenExistingHeapFromFileMapping`.
pub(crate) fn open(device: &ID3D12Device, handle: usize) -> windows::core::Result<ID3D12Heap> {
    // SAFETY: `handle` is a live section handle of this process while `SECTIONS` is locked.
    unsafe { device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(HANDLE(handle as *mut std::ffi::c_void)) }
}

/// Places a cross-adapter buffer of `size` bytes at `offset` in `heap`.
pub(crate) fn place(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
        ..Default::default()
    };
    let mut placed: Option<ID3D12Resource> = None;
    // SAFETY: valid buffer description and host heap.
    unsafe { device.CreatePlacedResource(heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

/// Cuts `[offset, offset + len)` of a section of `size` bytes at [`WINDOW`] boundaries:
/// yields `(window_index, offset_in_window, bytes, window_size)`.
pub(crate) fn windows_of(offset: u64, len: u64, size: u64) -> impl Iterator<Item = (u64, u64, u64, u64)> {
    let end = (offset + len).min(size);
    let mut at = offset;
    std::iter::from_fn(move || {
        if at >= end {
            return None;
        }
        let w = at / WINDOW;
        let from = w * WINDOW;
        let stop = end.min(from + WINDOW);
        let piece = (w, at - from, stop - at, size.min(from + WINDOW) - from);
        at = stop;
        Some(piece)
    })
}

/// One piece of a range to copy in place: `len` bytes of title memory at `at`,
/// backed by `buffer` at `offset`.
pub(crate) struct Source {
    pub(crate) at: usize,
    pub(crate) len: u64,
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
}

const NOT_SHOWN: usize = 0;
const NOT_WHOLE: usize = 1;
const HEAP_REFUSED: usize = 2;
const PLACE_REFUSED: usize = 3;
const NO_HOST: usize = 4;
const IN_PLACE: usize = 5;
const IN_PLACE_BYTES: usize = 6;
const SNAPSHOT: usize = 7;
const SNAPSHOT_BYTES: usize = 8;
const HEAPS: usize = 9;
const PLACED: usize = 10;
const GONE: usize = 11;

static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

#[inline]
fn fallback(why: usize, len: usize) -> bool {
    STATS[why].fetch_add(1, Ordering::Relaxed);
    STATS[SNAPSHOT].fetch_add(1, Ordering::Relaxed);
    STATS[SNAPSHOT_BYTES].fetch_add(len as u64, Ordering::Relaxed);
    false
}

#[inline]
pub(crate) fn counted_in_place(len: u64) {
    STATS[IN_PLACE].fetch_add(1, Ordering::Relaxed);
    STATS[IN_PLACE_BYTES].fetch_add(len, Ordering::Relaxed);
}

/// Resolves title range `[at, at + len)` into placed section buffers in address
/// order. Returns `true` if every byte is covered in place, or `false` (leaving
/// `out` empty) so the caller falls back to normal staging copies.
/// Must be called without holding `FEED`.
pub(crate) fn sources(at: usize, len: usize, out: &mut Vec<Source>) -> bool {
    out.clear();
    thread_local!(static RUNS: std::cell::RefCell<Vec<(usize, u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) });
    RUNS.with_borrow_mut(|runs| {
        if !crate::titleviews::runs(at, len, runs) {
            return fallback(NOT_SHOWN, len);
        }
        let Some(host) = crate::host::host() else {
            return fallback(NO_HOST, len);
        };
        let mut sections = sections();
        for &(handle, offset, a, n) in runs.iter() {
            let Some(section) = sections.get_mut(&handle).filter(|s| s.whole) else {
                out.clear();
                return fallback(NOT_WHOLE, len);
            };
            let heap = section.heap.get_or_insert_with(|| match open(&host.device, handle) {
                Ok(heap) => {
                    STATS[HEAPS].fetch_add(1, Ordering::Relaxed);
                    Some(heap)
                }
                Err(error) => {
                    refused_once("a section was not opened as a heap; its ranges fall back to staging", handle, &error);
                    None
                }
            });
            let Some(heap) = heap.clone() else {
                out.clear();
                return fallback(HEAP_REFUSED, len);
            };
            let mut title = a;
            for (w, off, bytes, window) in windows_of(offset, n as u64, section.size) {
                let buffer = section.windows.entry(w).or_insert_with(|| match place(&host.device, &heap, w * WINDOW, window) {
                    Ok(buffer) => {
                        STATS[PLACED].fetch_add(1, Ordering::Relaxed);
                        Some(buffer)
                    }
                    Err(error) => {
                        refused_once("a buffer was not placed in a section's heap; its ranges fall back to staging", handle, &error);
                        None
                    }
                });
                let Some(buffer) = buffer.clone() else {
                    out.clear();
                    return fallback(PLACE_REFUSED, len);
                };
                out.push(Source { at: title, len: bytes, buffer, offset: off });
                title += bytes as usize;
            }
            if title != a + n {
                out.clear();
                return fallback(NOT_WHOLE, len);
            }
        }
        true
    })
}

fn refused_once(what: &str, handle: usize, error: &windows::core::Error) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::warn!(section = format_args!("{handle:#x}"), %error, "fed heap in-place (LARP_INPLACE): {what}");
    }
}

/// Logs per-frame in-place vs fallback stats at debug level.
pub(crate) fn line(frames: f64) {
    if mode() == Mode::Off || !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let s: [f64; 9] = std::array::from_fn(|k| STATS[k].swap(0, Ordering::Relaxed) as f64 / frames);
    let kept: [u64; 3] = [HEAPS, PLACED, GONE].map(|k| STATS[k].load(Ordering::Relaxed));
    tracing::debug!(
        "fed heap in-place (LARP_INPLACE={:?}) per frame: in-place {:.1} ranges ({:.0} KiB); fallback {:.1} ranges ({:.0} KiB) \
         [not_shown={:.1}, not_whole={:.1}, heap_refused={:.1}, place_refused={:.1}, no_host={:.1}]; \
         heaps={} placed={} gone={}",
        mode(),
        s[IN_PLACE],
        s[IN_PLACE_BYTES] / 1024.0,
        s[SNAPSHOT],
        s[SNAPSHOT_BYTES] / 1024.0,
        s[NOT_SHOWN],
        s[NOT_WHOLE],
        s[HEAP_REFUSED],
        s[PLACE_REFUSED],
        s[NO_HOST],
        kept[0],
        kept[1],
        kept[2],
    );
}

/// Probes the sections backing `[start, end)` once when the fed heap is created.
pub(crate) fn probe_heap(device: &ID3D12Device, start: usize, end: usize) {
    if mode() == Mode::Off {
        return;
    }
    let mut runs = Vec::new();
    let shown = crate::titleviews::runs(start, end - start, &mut runs);
    let reached = runs.last().map_or(start, |r| r.2 + r.3);
    let mut by_section: BTreeMap<usize, (u64, u64, usize)> = BTreeMap::new();
    for &(handle, offset, _, n) in &runs {
        let e = by_section.entry(handle).or_insert((offset, 0, 0));
        e.0 = e.0.min(offset);
        e.1 += n as u64;
        e.2 += 1;
    }
    tracing::info!(
        "fed heap in-place probe: {start:#x}..{end:#x} ({} KiB): views show {} ({} KiB reached), {} runs over {} sections",
        (end - start) >> 10,
        if shown { "all" } else { "partial" },
        (reached - start) >> 10,
        runs.len(),
        by_section.len()
    );
    let known: Vec<(usize, Option<(u64, bool)>)> = {
        let s = sections();
        by_section.keys().map(|&h| (h, s.get(&h).map(|s| (s.size, s.whole)))).collect()
    };
    for (handle, about) in known {
        let (low, bytes, n) = by_section[&handle];
        let Some((size, whole)) = about else {
            tracing::info!("fed heap in-place probe: section {handle:#x}: untracked ({} KiB, {n} runs)", bytes >> 10);
            continue;
        };
        let answer = if !whole {
            "not committed whole: fallback".to_string()
        } else {
            match open(device, handle) {
                Err(error) => format!("OpenExistingHeapFromFileMapping refused: {error}"),
                Ok(heap) => {
                    // SAFETY: valid host heap.
                    let d = unsafe { heap.GetDesc() };
                    let w = (low / WINDOW) * WINDOW;
                    let window = size.min(w + WINDOW) - w;
                    let placed = match place(device, &heap, w, window) {
                        Ok(buffer) => {
                            // SAFETY: valid host buffer.
                            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                            format!("placed {} KiB at {w:#x} (gpu {gpu:#x})", window >> 10)
                        }
                        Err(error) => format!("CreatePlacedResource refused: {error}"),
                    };
                    format!("opened ({} KiB, type {}); {placed}", d.SizeInBytes >> 10, d.Properties.Type.0)
                }
            }
        };
        tracing::info!(
            "fed heap in-place probe: section {handle:#x} ({} KiB, {}): {} KiB in {n} runs: {answer}",
            size >> 10,
            if whole { "SEC_COMMIT" } else { "SEC_RESERVE" },
            bytes >> 10
        );
    }
    // SAFETY: valid host device.
    let removed = unsafe { device.GetDeviceRemovedReason() };
    tracing::info!("fed heap in-place probe: done, DeviceRemovedReason={removed:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cut_at_their_bounds() {
        let size = WINDOW + (32 << 20);
        let v: Vec<_> = windows_of(WINDOW - 4096, 8192, size).collect();
        assert_eq!(v, vec![(0, WINDOW - 4096, 4096, WINDOW), (1, 0, 4096, 32 << 20)]);
        let v: Vec<_> = windows_of(10, 20, size).collect();
        assert_eq!(v, vec![(0, 10, 20, WINDOW)]);
        let v: Vec<_> = windows_of(size - 100, 1000, size).collect();
        assert_eq!(v, vec![(1, (32 << 20) - 100, 100, 32 << 20)]);
        assert_eq!(windows_of(size, 10, size).count(), 0);
    }

    #[test]
    fn bare_exe_defaults_inplace_to_off() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("")), Mode::Off);
        assert_eq!(parse_mode(Some("   ")), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some("on")), Mode::On);
        assert_eq!(parse_mode(Some("probe")), Mode::Probe);
        assert_eq!(parse_mode(Some("bogus")), Mode::Off);
    }

    #[test]
    #[ignore = "driver test: needs D3D12 GPU"]
    fn driver_copies_from_a_section_in_place() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, SEC_COMMIT,
            UnmapViewOfFile,
        };

        let size: u64 = WINDOW + (32 << 20);
        unsafe {
            let handle = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                (size >> 32) as u32,
                size as u32,
                std::ptr::null(),
            );
            assert!(!handle.is_null(), "CreateFileMappingW");
            let view = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, size as usize);
            assert!(!view.Value.is_null(), "MapViewOfFile");
            let bytes = std::slice::from_raw_parts_mut(view.Value as *mut u8, size as usize);
            let pattern = |i: usize, salt: u8| (i as u8).wrapping_mul(31).wrapping_add(salt) ^ (i >> 12) as u8;
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = pattern(i, 1);
            }

            let mut device: Option<ID3D12Device> = None;
            windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let opened = std::time::Instant::now();
            let heap = open(&device, handle as usize).expect("OpenExistingHeapFromFileMapping");
            let d = heap.GetDesc();
            println!(
                "heap opened in {:?}: {} KiB, type {}, page property {}, pool {}, flags {:#x}",
                opened.elapsed(),
                d.SizeInBytes >> 10,
                d.Properties.Type.0,
                d.Properties.CPUPageProperty.0,
                d.Properties.MemoryPoolPreference.0,
                d.Flags.0
            );
            let w0 = place(&device, &heap, 0, WINDOW).expect("placed at window 0");
            let w1 = place(&device, &heap, WINDOW, size - WINDOW).expect("placed at window 1");

            let buffer = |kind: D3D12_HEAP_TYPE, len: u64, state: D3D12_RESOURCE_STATES| {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: len,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let props = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
                let mut r: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r).unwrap();
                r.unwrap()
            };
            const N: u64 = 14 << 20;
            let card = buffer(D3D12_HEAP_TYPE_DEFAULT, 2 * N, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(D3D12_HEAP_TYPE_READBACK, 2 * N, D3D12_RESOURCE_STATE_COPY_DEST);

            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }).unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let list_of = |record: &dyn Fn(&ID3D12GraphicsCommandList)| {
                let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).unwrap();
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None).unwrap();
                record(&list);
                list.Close().unwrap();
                (alloc, list)
            };
            let run = |list: &ID3D12GraphicsCommandList, value: u64| {
                let since = std::time::Instant::now();
                queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
                queue.Signal(&fence, value).unwrap();
                fence.SetEventOnCompletion(value, HANDLE::default()).unwrap();
                since.elapsed()
            };

            let a = WINDOW - N - 4096;
            let b = 4096u64;
            let (_k1, first) = list_of(&|l| {
                l.CopyBufferRegion(&card, 0, &w0, a, N);
                l.CopyBufferRegion(&card, N, &w1, b, N);
            });
            for i in a as usize..(a + N) as usize {
                bytes[i] = pattern(i, 7);
            }
            for i in (WINDOW + b) as usize..(WINDOW + b + N) as usize {
                bytes[i] = pattern(i, 7);
            }
            let took = run(&first, 1);
            println!("{} MiB copied in place in {took:?}", (2 * N) >> 20);
            let (_k2, second) = list_of(&|l| l.CopyBufferRegion(&back, 0, &card, 0, 2 * N));
            run(&second, 2);

            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            let got = std::slice::from_raw_parts(p as *const u8, (2 * N) as usize);
            let want_a = &bytes[a as usize..(a + N) as usize];
            let want_b = &bytes[(WINDOW + b) as usize..(WINDOW + b + N) as usize];
            assert!(got[..N as usize] == *want_a, "window 0 bytes differ");
            assert!(got[N as usize..] == *want_b, "window 1 bytes differ");
            back.Unmap(0, None);
            assert!(device.GetDeviceRemovedReason().is_ok(), "device removed");

            drop((w0, w1, heap));
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view.Value });
            CloseHandle(handle);
        }
    }
}
