//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::E_POINTER;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_LAYOUT_COMMON, D3D12_MIP_REGION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_STATES,
    ID3D12Device, ID3D12Device10, ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

/// Sentinel state asking `shim.cpp` to place the texture via `CreatePlacedResource2`
/// in `D3D12_BARRIER_LAYOUT_COMMON` (Enhanced Barriers zero-transition COMMON layout).
pub(crate) const STATE_COMMON_LAYOUT: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(-1);


type PlaceCommonFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    u64,
    *const D3D12_RESOURCE_DESC,
    *mut *mut c_void,
) -> HRESULT;

unsafe extern "C" fn place_common(
    device: *mut c_void,
    heap: *mut c_void,
    offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out`, `device`, `heap`, and `desc` are valid pointers supplied by `made_at`.
    unsafe {
        *out = std::ptr::null_mut();
        if device.is_null() || heap.is_null() || desc.is_null() {
            return E_POINTER;
        }
        let Some(device_ref) = ID3D12Device::from_raw_borrowed(&device) else { return E_POINTER };
        let Some(heap) = ID3D12Heap::from_raw_borrowed(&heap) else { return E_POINTER };
        let owned_d10;
        let device10: &ID3D12Device10 = if let Some(host) = crate::host::host_if_initialized()
            && host.device.as_raw() == device
            && let Some(d10) = host.device10()
        {
            d10
        } else {
            let Ok(casted) = device_ref.cast::<ID3D12Device10>() else {
                return windows::Win32::Foundation::E_NOINTERFACE;
            };
            owned_d10 = casted;
            &owned_d10
        };
        let d = *desc;
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: d.Dimension,
            Alignment: d.Alignment,
            Width: d.Width,
            Height: d.Height,
            DepthOrArraySize: d.DepthOrArraySize,
            MipLevels: d.MipLevels,
            Format: d.Format,
            SampleDesc: d.SampleDesc,
            Layout: d.Layout,
            Flags: d.Flags,
            SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
        };
        let mut made: Option<ID3D12Resource> = None;
        match device10.CreatePlacedResource2(heap, offset, &desc1, D3D12_BARRIER_LAYOUT_COMMON, None, None, &mut made) {
            Ok(()) => match made {
                Some(tex) => {
                    *out = tex.into_raw();
                    windows::Win32::Foundation::S_OK
                }
                None => windows::Win32::Foundation::E_FAIL,
            },
            Err(e) => e.code(),
        }
    }
}

unsafe extern "C" {
    fn larp_d3d12ma_set_narrow_search(enabled: i32);
    fn larp_d3d12ma_set_place_common(cb: PlaceCommonFn);
    #[cfg(test)]
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, track: i32, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_create_ramped(
        device: *mut c_void,
        adapter: *mut c_void,
        block: u64,
        track: i32,
        ramp: i32,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_set_credit(heaps: *mut c_void, credit: extern "C" fn(u64));
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        persistent: i32,
        ledger: *const LarpLedger,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64, spare: *mut u64);
    fn larp_d3d12ma_empty_bytes(heaps: *mut c_void) -> u64;
    fn larp_d3d12ma_oldest_empty_ms(heaps: *mut c_void) -> u64;
    fn larp_d3d12ma_keep_empty(heaps: *mut c_void, max_bytes: u64, idle_ms: u64) -> u64;
    fn larp_d3d12ma_best_fit() -> i32;
    fn larp_d3d12ma_where(heaps: *mut c_void, texture: *mut c_void, heap: *mut u64, taken: *mut u64, size: *mut u64);
    fn larp_d3d12ma_sparse(heaps: *mut c_void, most: u64, sparse: *mut u64, cap: u64, count: *mut u64, free: *mut u64);
    fn larp_d3d12ma_relocate(
        heaps: *mut c_void,
        device: *mut c_void,
        old: *mut c_void,
        state: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
    ) -> HRESULT;
}

/// The size of a heap of the pools': textures of up to this are cut from
/// such heaps (the allocator's own default size for its heaps).
pub(crate) const BLOCK: u64 = 64 << 20;
pub(crate) const SMALL_CARD_BLOCK: u64 = 32 << 20;
pub(crate) const TINY_CARD_BLOCK: u64 = 16 << 20;
const SMALL_CARD: u64 = 10 << 30;

const MID_CARD: u64 = 16 << 30;
const RAMP_CARD: u64 = 6656 << 20;
const OVER_BUDGET_IDLE_MS: u64 = 1_000;

pub(crate) fn block_for(dedicated: u64) -> u64 {
    block_for_with(dedicated, crate::cardmem::mid_tier())
}

fn block_for_with(dedicated: u64, mid: bool) -> u64 {
    match dedicated {
        0 => BLOCK,
        d if d < crate::heaps::TINY_CARD => TINY_CARD_BLOCK,
        d if d < SMALL_CARD => SMALL_CARD_BLOCK,
        d if mid && d < MID_CARD => SMALL_CARD_BLOCK,
        _ => BLOCK,
    }
}

pub(crate) fn small_card(dedicated: u64) -> bool {
    dedicated != 0 && dedicated < SMALL_CARD
}

fn compaction_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_on(&ON, "LARP_TEXHEAP_COMPACT", "sparse placed-texture heaps emptied into fuller ones")
}

fn compacting_tier(dedicated: u64) -> bool {
    compacting_card_with(dedicated, crate::cardmem::mid_tier(), compaction_asked())
}

fn compacting_card_with(dedicated: u64, mid: bool, asked: bool) -> bool {
    asked && (small_card(dedicated) || dedicated >= MID_CARD || mid && dedicated != 0)
}

fn ramping_card(dedicated: u64) -> bool {
    dedicated != 0 && dedicated <= RAMP_CARD
}

pub(crate) fn card_vram() -> Option<u64> {
    crate::host::host_if_initialized().map(|h| h.adapter_memory()).filter(|&v| v > 0)
}

pub(crate) fn compacting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    card_vram().is_some_and(|dedicated| *ON.get_or_init(|| compacting_tier(dedicated)))
}

static CHOSEN: AtomicU64 = AtomicU64::new(BLOCK);

pub(crate) fn block() -> u64 {
    CHOSEN.load(Ordering::Relaxed)
}

#[repr(C)]
struct LarpLedger {
    ctx: *mut c_void,
    reserve: extern "C" fn(*mut c_void, u64) -> i32,
    settle: extern "C" fn(*mut c_void, u64),
}

const LEDGER_WITHIN: i32 = 1;
const LEDGER_PAST: i32 = 2;
const LEDGER_TRACKED: i32 = 4;
const HOW_REFUSED: u32 = 32;

struct Growth {
    need: crate::cardmem::Need,
    held: Option<crate::cardmem::Reservation>,
    refused: bool,
    trim_wanted: bool,
}

impl Growth {
    fn new(need: crate::cardmem::Need) -> Self {
        Self { need, held: None, refused: false, trim_wanted: false }
    }

    fn ledger(&mut self) -> LarpLedger {
        LarpLedger { ctx: (self as *mut Self).cast(), reserve: growth_reserve, settle: growth_settle }
    }
}

const PRESSURE_TRIM_COOLDOWN_MS: u64 = 500;
static LAST_PRESSURE_TRIM_MS: AtomicU64 = AtomicU64::new(0);

fn should_trim_for_pressure(now_ms: u64, last_trim_ms: &AtomicU64, alias_draining: bool) -> bool {
    if alias_draining {
        return false;
    }
    let now = now_ms.max(1);
    loop {
        let prev = last_trim_ms.load(Ordering::Relaxed);
        if prev != 0 && now.saturating_sub(prev) < PRESSURE_TRIM_COOLDOWN_MS {
            return false;
        }
        if last_trim_ms.compare_exchange_weak(prev, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            return true;
        }
    }
}

extern "C" fn growth_reserve(ctx: *mut c_void, bytes: u64) -> i32 {
    let growth = unsafe { &mut *ctx.cast::<Growth>() };
    growth.held = None;
    let reserved = crate::cardmem::reserve(bytes, growth.need);
    if growth.need == crate::cardmem::Need::Required
        && reserved.as_ref().is_none_or(|held| held.past_target())
        && should_trim_for_pressure(
            crate::host::now_ms(),
            &LAST_PRESSURE_TRIM_MS,
            crate::poolheap::has_replaced(),
        )
    {
        growth.trim_wanted = true;
    }
    match reserved {
        Some(held) => {
            let bits = if held.past_target() { LEDGER_PAST } else { LEDGER_WITHIN }
                | if held.tracked() { LEDGER_TRACKED } else { 0 };
            growth.held = Some(held);
            bits
        }
        None => {
            growth.refused = true;
            0
        }
    }
}

extern "C" fn growth_settle(ctx: *mut c_void, grown: u64) {
    let growth = unsafe { &mut *ctx.cast::<Growth>() };
    if let Some(held) = growth.held.take() {
        held.commit(grown);
    }
}

extern "C" fn credit_released(bytes: u64) {
    crate::cardmem::credit(bytes);
}

const STREAMED: i32 = 0;

#[cfg(test)]
extern "C" fn test_within(_: *mut c_void, _: u64) -> i32 {
    LEDGER_WITHIN
}

#[cfg(test)]
extern "C" fn test_settle(_: *mut c_void, _: u64) {}

#[cfg(test)]
const TEST_LEDGER: LarpLedger = LarpLedger { ctx: std::ptr::null_mut(), reserve: test_within, settle: test_settle };

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use windows::Win32::Foundation::E_FAIL;
    use windows::Win32::Graphics::{Direct3D::D3D_FEATURE_LEVEL_11_0, Direct3D12::*, Dxgi::Common::*};

    unsafe extern "C" {
        fn larp_d3d12ma_test_tlsf_best_fit() -> HRESULT;
    }

    #[test]
    fn tlsf_checks_the_request_bucket_when_the_larger_bucket_misses() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::tlsf_checks_the_request_bucket_when_the_larger_bucket_misses"),
            None,
            || {
                for narrow in [0, 1] {
                    // SAFETY: this child owns the switch, and the case uses only virtual allocations.
                    unsafe {
                        larp_d3d12ma_set_narrow_search(narrow);
                        larp_d3d12ma_test_tlsf_best_fit().ok().unwrap();
                    }
                }
            },
        );
    }

    fn device_and_adapter() -> windows::core::Result<(ID3D12Device, IDXGIAdapter)> {
        // SAFETY: each call receives a valid output pointer or a live COM handle.
        unsafe {
            let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let mut device: Option<ID3D12Device> = None;
            let adapter: IDXGIAdapter = match D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) {
                Ok(()) => factory.EnumAdapterByLuid(device.as_ref().expect("default D3D12 device").GetAdapterLuid())?,
                Err(_) => {
                    let warp: IDXGIAdapter = factory.EnumWarpAdapter()?;
                    D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut device)?;
                    warp
                }
            };
            Ok((device.expect("D3D12 device"), adapter))
        }
    }

    #[test]
    fn texture_heap_reuse_skips_budget_query() -> windows::core::Result<()> {
        static QUERIES: AtomicU32 = AtomicU32::new(0);
        extern "C" fn count_growth(_: *mut c_void, _: u64) -> i32 {
            QUERIES.fetch_add(1, Relaxed);
            LEDGER_WITHIN
        }
        let count_growth = LarpLedger { ctx: std::ptr::null_mut(), reserve: count_growth, settle: test_settle };

        // SAFETY: each call receives valid COM handles, descriptions and out pointers.
        unsafe {
            let (device, adapter) = device_and_adapter()?;
            let mut heaps = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK, 0, &mut heaps).ok()?;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 512, Height: 512, DepthOrArraySize: 1, MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let make = |desc: &D3D12_RESOURCE_DESC| -> windows::core::Result<(ID3D12Resource, u32, u64)> {
                let (mut texture, mut bytes, mut how, mut saved) = (std::ptr::null_mut(), 0, 0, 0);
                larp_d3d12ma_texture(heaps, device.as_raw(), desc, D3D12_RESOURCE_STATE_COMMON.0, 0,
                    &count_growth, &mut texture, &mut bytes, &mut how, &mut saved).ok()?;
                assert!(!texture.is_null());
                Ok((ID3D12Resource::from_raw(texture), how, bytes))
            };
            let (_first, first_flags, first_bytes) = make(&desc)?;
            assert_eq!(first_flags & (8 | 16), 0);
            assert_eq!(QUERIES.load(Relaxed), 1);
            let (_second, second_flags, second_bytes) = make(&desc)?;
            assert_eq!(second_flags & (8 | 16), 8 | 16);
            assert_eq!(QUERIES.load(Relaxed), 1);
            assert_eq!(first_bytes, second_bytes);
            let other = D3D12_RESOURCE_DESC { MipLevels: 2, ..desc };
            let (_third, third_flags, third_bytes) = make(&other)?;
            assert_eq!(third_flags & 16, 0);
            assert!(third_bytes > first_bytes);
            let small = D3D12_RESOURCE_DESC { Width: 32, Height: 32, ..desc };
            let (_small, small_flags, small_bytes) = make(&small)?;
            let (_same, hit_flags, hit_bytes) = make(&small)?;
            assert_ne!(hit_flags & 16, 0);
            assert_eq!(small_flags & 4, hit_flags & 4);
            assert_eq!(small_bytes, hit_bytes);
        }
        Ok(())
    }

    #[test]
    fn tlsf_refuses_fragmented_fullest_heaps_and_reuses_room_in_the_next_heap() -> windows::core::Result<()> {
        const HEAPS: u64 = 8;

        let (device, adapter) = device_and_adapter()?;
        let mut heaps = std::ptr::null_mut();
        // SAFETY: live device and adapter, with a valid output pointer.
        unsafe { larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), TINY_CARD_BLOCK, 0, &mut heaps) }.ok()?;
        let small = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let large = D3D12_RESOURCE_DESC { Width: 1024, ..small };
        let create = |desc| -> windows::core::Result<(ID3D12Resource, u32, u64)> {
            let (mut texture, mut bytes, mut how, mut saved) = (std::ptr::null_mut(), 0, 0, 0);
            // SAFETY: the allocator and device are live, with a valid description and outputs.
            unsafe {
                larp_d3d12ma_texture(heaps, device.as_raw(), desc, D3D12_RESOURCE_STATE_COMMON.0, 0,
                    &TEST_LEDGER, &mut texture, &mut bytes, &mut how, &mut saved).ok()?;
                assert!(!texture.is_null());
                Ok((ID3D12Resource::from_raw(texture), how, bytes))
            }
        };
        let block_count = || {
            let (mut count, mut bytes, mut spare) = (0, 0, 0);
            // SAFETY: the allocator is live and the outputs are ours.
            unsafe { larp_d3d12ma_blocks(heaps, &mut count, &mut bytes, &mut spare) };
            count
        };
        // SAFETY: a plain query of a valid description.
        let large_bytes = unsafe { device.GetResourceAllocationInfo(0, &[large]) }.SizeInBytes;
        let (first, _, small_bytes) = create(&small)?;
        let slots = TINY_CARD_BLOCK / small_bytes;
        assert!(slots >= 8 && small_bytes < large_bytes && (slots / 2 - 1) * small_bytes >= large_bytes);
        let mut textures = vec![first];
        for _ in 1..HEAPS * slots {
            textures.push(create(&small)?.0);
        }
        assert_eq!(block_count(), HEAPS);

        // Every original heap has enough total space but only isolated holes
        // smaller than the large texture. Keep the last slot next to the tail.
        let held = textures.into_iter().enumerate().filter_map(|(i, texture)| {
            let slot = i as u64 % slots;
            (slot % 2 != 0 || slot == slots - 1).then_some(texture)
        }).collect::<Vec<_>>();
        let (first_large, how, _) = create(&large)?;
        assert_eq!(how & 8, 0, "all fragmented heaps refuse the large texture");
        assert_eq!(block_count(), HEAPS + 1);
        drop(first_large);
        for _ in 0..64 {
            let (_, how, _) = create(&large)?;
            assert_ne!(how & 8, 0, "a later heap has room");
        }
        assert_eq!(block_count(), HEAPS + 1);
        drop(held);
        // SAFETY: all test resources have been released and the allocator is live.
        unsafe { larp_d3d12ma_keep_empty(heaps, 0, u64::MAX) };
        assert_eq!(block_count(), 0);
        Ok(())
    }

    struct Recorded {
        answer: i32,
        asked: Vec<u64>,
        settled: Vec<u64>,
    }

    impl Recorded {
        fn answering(answer: i32) -> Self {
            Self { answer, asked: Vec::new(), settled: Vec::new() }
        }

        fn ledger(&mut self) -> LarpLedger {
            LarpLedger { ctx: (self as *mut Self).cast(), reserve: recorded_reserve, settle: recorded_settle }
        }
    }

    extern "C" fn recorded_reserve(ctx: *mut c_void, bytes: u64) -> i32 {
        let recorded = unsafe { &mut *ctx.cast::<Recorded>() };
        recorded.asked.push(bytes);
        recorded.answer
    }

    extern "C" fn recorded_settle(ctx: *mut c_void, grown: u64) {
        let recorded = unsafe { &mut *ctx.cast::<Recorded>() };
        recorded.settled.push(grown);
    }

    fn texture_desc(side: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(side), Height: side, DepthOrArraySize: 1, MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        }
    }

    fn place_recorded(
        heaps: *mut c_void,
        device: &ID3D12Device,
        desc: &D3D12_RESOURCE_DESC,
        persistent: i32,
        recorded: &mut Recorded,
    ) -> (HRESULT, Option<ID3D12Resource>, u32) {
        let ledger = recorded.ledger();
        let (mut texture, mut bytes, mut how, mut saved) = (std::ptr::null_mut(), 0, 0, 0);
        let made = unsafe {
            larp_d3d12ma_texture(heaps, device.as_raw(), desc, D3D12_RESOURCE_STATE_COMMON.0, persistent,
                &ledger, &mut texture, &mut bytes, &mut how, &mut saved)
        };
        let texture = (!texture.is_null()).then(|| unsafe { ID3D12Resource::from_raw(texture) });
        (made, texture, how)
    }

    fn blocks_of(heaps: *mut c_void) -> [u64; 3] {
        let (mut count, mut bytes, mut spare) = (0, 0, 0);
        unsafe { larp_d3d12ma_blocks(heaps, &mut count, &mut bytes, &mut spare) };
        [count, bytes, spare]
    }

    #[test]
    fn a_refused_growth_makes_nothing_and_an_admitted_one_settles_the_heap_it_made() -> windows::core::Result<()> {
        let (device, adapter) = device_and_adapter()?;
        let mut heaps = std::ptr::null_mut();
        unsafe { larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), TINY_CARD_BLOCK, 0, &mut heaps) }.ok()?;
        let desc = texture_desc(512);
        let mut refused = Recorded::answering(0);
        let (made, texture, how) = place_recorded(heaps, &device, &desc, 0, &mut refused);
        assert!(made.is_err() && texture.is_none());
        assert_ne!(how & HOW_REFUSED, 0);
        assert_eq!((refused.asked, refused.settled), (vec![TINY_CARD_BLOCK], vec![]));
        assert_eq!(blocks_of(heaps)[0], 0, "a refused growth makes no heap");

        let mut admitted = Recorded::answering(LEDGER_WITHIN | LEDGER_TRACKED);
        let (made, first, how) = place_recorded(heaps, &device, &desc, 0, &mut admitted);
        made.ok()?;
        assert!(first.is_some());
        assert_eq!(how & (HOW_REFUSED | 8 | 1), 0);
        assert_eq!((admitted.asked, admitted.settled), (vec![TINY_CARD_BLOCK], vec![TINY_CARD_BLOCK]));

        let mut reused = Recorded::answering(0);
        let (made, second, how) = place_recorded(heaps, &device, &desc, 0, &mut reused);
        made.ok()?;
        assert!(second.is_some());
        assert_ne!(how & 8, 0);
        assert!(reused.asked.is_empty() && reused.settled.is_empty(), "room in a heap asks the ledger nothing");

        let mut past = Recorded::answering(LEDGER_PAST);
        let big = texture_desc(2048);
        let (made, _third, how) = place_recorded(heaps, &device, &big, 0, &mut past);
        made.ok()?;
        assert_eq!(how & 3, 1, "admitted past the target");
        Ok(())
    }

    #[test]
    fn a_texture_larger_than_a_heap_is_ledgered_and_credited_when_it_goes() -> windows::core::Result<()> {
        static CREDITED: AtomicU64 = AtomicU64::new(0);
        extern "C" fn credited(bytes: u64) {
            CREDITED.fetch_add(bytes, Ordering::Relaxed);
        }
        let (device, adapter) = device_and_adapter()?;
        let mut heaps = std::ptr::null_mut();
        unsafe {
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), TINY_CARD_BLOCK, 0, &mut heaps).ok()?;
            larp_d3d12ma_set_credit(heaps, credited);
        }
        let desc = texture_desc(4096);
        let mut refused = Recorded::answering(0);
        let (made, texture, how) = place_recorded(heaps, &device, &desc, 0, &mut refused);
        assert!(made.is_err() && texture.is_none() && how & HOW_REFUSED != 0);
        assert!(refused.settled.is_empty());

        let mut tracked = Recorded::answering(LEDGER_WITHIN | LEDGER_TRACKED);
        let (made, texture, how) = place_recorded(heaps, &device, &desc, 0, &mut tracked);
        made.ok()?;
        assert_eq!(how & 3, 2, "a heap of its own");
        let size = tracked.asked[0];
        assert!(size > TINY_CARD_BLOCK);
        assert_eq!(tracked.settled, vec![size]);
        assert_eq!(CREDITED.load(Ordering::Relaxed), 0);
        drop(texture);
        assert_eq!(CREDITED.load(Ordering::Relaxed), size, "credited when its heap goes");

        let mut untracked = Recorded::answering(LEDGER_WITHIN);
        let (made, texture, _) = place_recorded(heaps, &device, &desc, 0, &mut untracked);
        made.ok()?;
        drop(texture);
        assert_eq!(CREDITED.load(Ordering::Relaxed), size, "an untracked heap credits nothing");
        Ok(())
    }

    #[test]
    fn a_ramped_allocator_grows_an_eighth_a_quarter_a_half_then_whole_heaps() -> windows::core::Result<()> {
        const MIB: u64 = 1 << 20;
        let (device, adapter) = device_and_adapter()?;
        let mut heaps = std::ptr::null_mut();
        unsafe { larp_d3d12ma_create_ramped(device.as_raw(), adapter.as_raw(), TINY_CARD_BLOCK, 0, 1, &mut heaps) }.ok()?;
        let desc = texture_desc(512);
        let mut recorded = Recorded::answering(LEDGER_WITHIN | LEDGER_TRACKED);
        let mut textures = Vec::new();
        while recorded.settled.len() < 5 {
            let (made, texture, _) = place_recorded(heaps, &device, &desc, 0, &mut recorded);
            made.ok()?;
            textures.push(texture.expect("a placed texture"));
            assert!(textures.len() < 256, "the ramp never reached whole heaps");
        }
        assert_eq!(recorded.settled, vec![2 * MIB, 4 * MIB, 8 * MIB, 16 * MIB, 16 * MIB]);
        assert_eq!(recorded.asked, recorded.settled);
        assert_eq!(blocks_of(heaps)[..2], [5, 46 * MIB]);
        drop(textures);
        assert_eq!(unsafe { larp_d3d12ma_empty_bytes(heaps) }, 46 * MIB);
        assert_eq!(unsafe { larp_d3d12ma_keep_empty(heaps, 0, u64::MAX) }, 46 * MIB);
        assert_eq!(blocks_of(heaps), [0, 0, 0]);
        Ok(())
    }

    #[test]
    fn idle_empty_heaps_go_back_whatever_the_ceiling_and_are_counted() -> windows::core::Result<()> {
        let (device, adapter) = device_and_adapter()?;
        let mut heaps = std::ptr::null_mut();
        unsafe { larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), TINY_CARD_BLOCK, 0, &mut heaps) }.ok()?;
        let mut recorded = Recorded::answering(LEDGER_WITHIN | LEDGER_TRACKED);
        let (made, texture, _) = place_recorded(heaps, &device, &texture_desc(512), 0, &mut recorded);
        made.ok()?;
        drop(texture);
        assert_eq!(blocks_of(heaps), [1, TINY_CARD_BLOCK, 1]);
        assert_eq!(unsafe { larp_d3d12ma_keep_empty(heaps, u64::MAX, u64::MAX) }, 0, "under the ceiling and never idle enough");
        assert_eq!(blocks_of(heaps)[0], 1);
        assert_eq!(unsafe { larp_d3d12ma_keep_empty(heaps, u64::MAX, 0) }, TINY_CARD_BLOCK, "idle long enough");
        assert_eq!(blocks_of(heaps), [0, 0, 0]);
        Ok(())
    }

    #[test]
    fn a_persistent_texture_has_heaps_of_its_own_and_is_never_moved() -> windows::core::Result<()> {
        let (device, adapter) = device_and_adapter()?;
        let mut heaps = std::ptr::null_mut();
        unsafe { larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), TINY_CARD_BLOCK, 1, &mut heaps) }.ok()?;
        let desc = texture_desc(512);
        let mut recorded = Recorded::answering(LEDGER_WITHIN | LEDGER_TRACKED);
        let (made, streamed, _) = place_recorded(heaps, &device, &desc, 0, &mut recorded);
        made.ok()?;
        let (made, stays, _) = place_recorded(heaps, &device, &desc, 1, &mut recorded);
        made.ok()?;
        let (streamed, stays) = (streamed.expect("streamed"), stays.expect("persistent"));
        let heap_of = |texture: &ID3D12Resource| {
            let (mut heap, mut taken, mut size) = (0, 0, 0);
            unsafe { larp_d3d12ma_where(heaps, texture.as_raw(), &mut heap, &mut taken, &mut size) };
            assert_eq!(size, TINY_CARD_BLOCK);
            heap
        };
        assert_ne!(heap_of(&streamed), heap_of(&stays), "a heap of each lifetime");
        assert_eq!(recorded.settled, vec![TINY_CARD_BLOCK, TINY_CARD_BLOCK]);
        let (mut moved, mut bytes) = (std::ptr::null_mut(), 0);
        let refused = unsafe {
            larp_d3d12ma_relocate(heaps, device.as_raw(), stays.as_raw(), D3D12_RESOURCE_STATE_COMMON.0, &mut moved, &mut bytes)
        };
        assert!(refused.is_err() && moved.is_null(), "a persistent texture is not moved");
        let mut sparse = [0u64; 8];
        let (mut count, mut free) = (0, 0);
        unsafe { larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 8, &mut count, &mut free) };
        assert!(!sparse[..count as usize].contains(&heap_of(&stays)), "never a heap to move from");
        Ok(())
    }

    #[test]
    fn allocator_retries_after_a_full_cooldown_and_publishes_success() {
        let allocator = OnceLock::new();
        let failure = Mutex::new(None);
        let start = Instant::now();
        let delay = retry_delay(None);
        assert_eq!(delay, Duration::from_secs(5));
        assert_eq!(retry_delay(Some("invalid")), delay);
        assert_eq!(retry_delay(Some(" 50 ")), Duration::from_millis(50));

        let attempt = |now, create: fn() -> windows::core::Result<Allocator>| {
            allocator_with(&allocator, &failure, || delay, || now, create)
        };
        assert!(attempt(start, || Err(E_FAIL.into())).is_none());
        assert!(allocator.get().is_none());
        assert!(attempt(start + delay - Duration::from_millis(1), || panic!("still cooling down")).is_none());
        assert!(attempt(start + delay, || Err(E_FAIL.into())).is_none());
        assert!(attempt(start + delay * 2 - Duration::from_millis(1), || panic!("still cooling down")).is_none());

        // The test only publishes the value. No allocator operation dereferences it.
        let published = attempt(start + delay * 2, || Ok(Allocator(std::ptr::null_mut()))).unwrap();
        assert!(std::ptr::eq(published, allocator.get().unwrap()));
        assert!(failure.lock().unwrap().is_none());
        let again = attempt(start + delay * 2, || panic!("already initialized")).unwrap();
        assert!(std::ptr::eq(published, again));
    }

    #[test]
    fn zero_retry_delay_keeps_the_first_failure_sticky() {
        let allocator = OnceLock::new();
        let failure = Mutex::new(None);
        let start = Instant::now();
        let delay = || retry_delay(Some("0"));
        assert!(allocator_with(&allocator, &failure, delay, || start, || Err(E_FAIL.into())).is_none());
        let later = || start + Duration::from_secs(3600);
        assert!(allocator_with(&allocator, &failure, delay, later, || panic!("retry disabled")).is_none());
        assert!(allocator.get().is_none());
        assert_eq!(*failure.lock().unwrap(), Some(start));
    }

    #[test]
    fn a_texture_caller_can_fall_back_while_another_caller_creates_the_allocator() {
        let allocator = OnceLock::new();
        let failure = Mutex::new(None);
        let init_in_flight = failure.lock().unwrap();
        let (sent, received) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let got = allocator_with(&allocator, &failure, || retry_delay(None), Instant::now, || {
                    panic!("a caller must not attempt a second initialization")
                });
                sent.send(got.is_none()).unwrap();
            });
            let result = received.recv_timeout(Duration::from_secs(5));
            drop(init_in_flight);
            assert_eq!(result, Ok(true));
        });
    }
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Allocator> = OnceLock::new();
static LAST_INIT_FAILURE: Mutex<Option<Instant>> = Mutex::new(None);

fn retry_delay(raw: Option<&str>) -> Duration {
    // Zero preserves the single-attempt behavior.
    Duration::from_millis(raw.and_then(|value| value.trim().parse().ok()).unwrap_or(5000))
}

/// The most bytes of empty heaps a look found since the last line
/// ([`empty_bytes`], [`empty_since_line`]).
static EMPTY_MOST: AtomicU64 = AtomicU64::new(0);
/// The ceiling last said to [`keep_empty`].
static EMPTY_CEILING: AtomicU64 = AtomicU64::new(0);

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    static RETRY_DELAY: OnceLock<Duration> = OnceLock::new();
    allocator_with(
        &ALLOCATOR,
        &LAST_INIT_FAILURE,
        || *RETRY_DELAY.get_or_init(|| retry_delay(std::env::var("LARP_TEXHEAP_RETRY_MS").ok().as_deref())),
        Instant::now,
        || create_allocator(host),
    )
}

fn allocator_with<'a>(
    allocator: &'a OnceLock<Allocator>,
    last_failure: &Mutex<Option<Instant>>,
    retry_delay: impl FnOnce() -> Duration,
    now: impl Fn() -> Instant,
    create: impl FnOnce() -> windows::core::Result<Allocator>,
) -> Option<&'a Allocator> {
    if let Some(allocator) = allocator.get() {
        return Some(allocator);
    }
    // Only one caller tries creation. Other texture callers can fall back
    // while the device calls are in flight.
    let mut last_failure = match last_failure.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return allocator.get(),
    };
    if let Some(allocator) = allocator.get() {
        return Some(allocator);
    }
    if let Some(failed_at) = *last_failure {
        let delay = retry_delay();
        if delay.is_zero() || now().saturating_duration_since(failed_at) < delay {
            return None;
        }
    }
    match create() {
        Ok(made) => {
            *last_failure = None;
            Some(allocator.get_or_init(|| made))
        }
        Err(error) => {
            let first = last_failure.is_none();
            *last_failure = Some(now());
            drop(last_failure);
            if first {
                tracing::error!(%error, "placed textures: could not create the host texture allocator");
            } else {
                tracing::debug!(%error, "placed textures: retry to create the host texture allocator failed");
            }
            None
        }
    }
}

fn create_allocator(host: &crate::host::Host) -> windows::core::Result<Allocator> {
    // SAFETY: plain queries and object creation. The allocator holds the
    // device and adapter it is given.
    let dedicated = host.adapter_memory();
    let block = block_for(dedicated);
    let track = i32::from(compacting_tier(dedicated));
    let ramp = i32::from(ramping_card(dedicated));
    let allocator = unsafe {
        let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
            .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
        larp_d3d12ma_set_narrow_search(i32::from(crate::perf_flags::texheap_fast_search()));
        larp_d3d12ma_set_place_common(place_common);
        let mut allocator = std::ptr::null_mut();
        larp_d3d12ma_create_ramped(host.device.as_raw(), adapter.as_raw(), block, track, ramp, &mut allocator).ok()?;
        larp_d3d12ma_set_credit(allocator, credit_released);
        Allocator(allocator)
    };
    CHOSEN.store(block, Ordering::Relaxed);
    tracing::info!(
        // SAFETY: a plain query of the shim's packing choice.
        best_fit = unsafe { larp_d3d12ma_best_fit() } != 0,
        vram_mb = dedicated >> 20,
        "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
         layer's pools, a heap made while the card's budget allows",
        block >> 20
    );
    Ok(allocator)
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    let allocator = allocator(host)?;
    let place = |need| {
        let mut growth = Growth::new(need);
        let ledger = growth.ledger();
        let mut texture = std::ptr::null_mut();
        let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
        // SAFETY: the allocator and the device are live; `desc` is a whole
        // description the caller holds; the out pointers are ours.
        let made = unsafe {
            larp_d3d12ma_texture(
                allocator.0,
                host.device.as_raw(),
                desc,
                state.0,
                STREAMED,
                &ledger,
                &mut texture,
                &mut bytes,
                &mut how,
                &mut saved,
            )
        };
        (made, texture, bytes, how, saved, growth.refused, growth.trim_wanted)
    };
    let (mut made, mut texture, mut bytes, mut how, mut saved, mut refused, trim_wanted) =
        place(crate::cardmem::Need::Required);
    if trim_wanted {
        crate::mips::try_trim_for_pressure();
        if refused && how & HOW_REFUSED != 0 {
            (made, texture, bytes, how, saved, refused, _) = place(crate::cardmem::Need::Required);
        }
    }
    if refused && how & HOW_REFUSED != 0 {
        crate::cardmem::relieve();
        (made, texture, bytes, how, saved, _, _) = place(crate::cardmem::Need::Emergency);
    } else if (made.is_err() || texture.is_null()) && crate::cardmem::commit::is_oom_hresult(made) {
        let mut first = Some(made);
        let retry = crate::cardmem::commit::retry_once_with(
            crate::cardmem::commit::give_back_on(),
            "streamed texture heap",
            bytes,
            |hr: &HRESULT| crate::cardmem::commit::is_oom_hresult(*hr),
            crate::cardmem::commit::reclaim_emergency,
            || {
                if let Some(hr) = first.take() {
                    return Err(hr);
                }
                let (hr, tex, b, h, sv, _, _) = place(crate::cardmem::Need::Emergency);
                if hr.is_ok() && !tex.is_null() {
                    Ok((hr, tex, b, h, sv))
                } else {
                    Err(if hr.is_err() { hr } else { windows::Win32::Foundation::E_OUTOFMEMORY })
                }
            },
        );
        if let Ok((hr, tex, b, h, sv)) = retry {
            (made, texture, bytes, how, saved) = (hr, tex, b, h, sv);
        }
    }
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 8 != 0 {
        crate::cardmem::add(crate::cardmem::REUSED_HEAP, 1);
    }
    if how & 16 != 0 {
        crate::cardmem::add(crate::cardmem::REUSED_ALLOCATION_INFO, 1);
    }
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, the bytes of all the
/// allocator's heaps (the rest are heaps of one texture), and how many of
/// the pools' heaps are empty and kept; `None` before the first texture. A
/// pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 4]> {
    let allocator = ALLOCATOR.get()?;
    let (mut count, mut pooled, mut spare, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled, &mut spare);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all, spare])
}

#[derive(Default)]
pub(crate) struct VramSnapshot {
    pub(crate) blocks: u64,
    pub(crate) pooled_bytes: u64,
    pub(crate) backing_bytes: u64,
    pub(crate) taken: u64,
    pub(crate) empty: u64,
    pub(crate) oldest_empty_ms: u64,
}

pub(crate) fn vram_snapshot() -> VramSnapshot {
    let Some(allocator) = ALLOCATOR.get() else {
        return VramSnapshot::default();
    };
    let mut snapshot = VramSnapshot::default();
    // SAFETY: the allocator is live for the run. Each query releases its locks.
    unsafe {
        larp_d3d12ma_bytes(allocator.0, &mut snapshot.backing_bytes, &mut snapshot.taken);
        larp_d3d12ma_blocks(allocator.0, &mut snapshot.blocks, &mut snapshot.pooled_bytes, &mut snapshot.empty);
        snapshot.oldest_empty_ms = larp_d3d12ma_oldest_empty_ms(allocator.0);
    }
    snapshot
}

/// The bytes of the pools' empty heaps together, 0 before the first
/// texture. A count the pools keep as heaps empty and fill, not a pass over
/// the heaps: said once a frame.
pub(crate) fn empty_bytes() -> u64 {
    let Some(allocator) = ALLOCATOR.get() else {
        return 0;
    };
    // SAFETY: the allocator is live for the run.
    let empty = unsafe { larp_d3d12ma_empty_bytes(allocator.0) };
    EMPTY_MOST.fetch_max(empty, Ordering::Relaxed);
    empty
}

/// Gives the pools' empty heaps back to the driver until they hold `most`
/// bytes or fewer together, the heap empty the longest first, whichever
/// pool holds it. The ceiling is `crate::cardmem::spare_bytes`'s, said once
/// a frame. Trims are serialized so two callers cannot both release heaps
/// counted in the same empty reserve.
pub(crate) fn keep_empty(most: u64) {
    EMPTY_CEILING.store(most, Ordering::Relaxed);
    let state = crate::cardmem::look_state();
    if holds_empty_heaps(state, crate::cardmem::large_card_now()) {
        return;
    }
    release_empty(most, idle_release_ms(state, crate::cardmem::large_card_now()));
}

fn idle_release_ms(state: crate::cardmem::LookState, large: bool) -> u64 {
    if !large && state == crate::cardmem::LookState::PastBudget { OVER_BUDGET_IDLE_MS } else { u64::MAX }
}

pub(crate) fn drain_spare(most: u64) -> u64 {
    release_empty(most, u64::MAX)
}

fn holds_empty_heaps(state: crate::cardmem::LookState, large: bool) -> bool {
    !large && state == crate::cardmem::LookState::UnderTarget
}

fn release_empty(most: u64, idle_ms: u64) -> u64 {
    static TRIM: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let Some(allocator) = ALLOCATOR.get() else {
        return 0;
    };
    let _trim = TRIM.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: the allocator is live for the run.
    let released = unsafe { larp_d3d12ma_keep_empty(allocator.0, most, idle_ms) };
    crate::cardmem::credit(released);
    released
}

/// For the budget's line: the most bytes of empty heaps a look found since
/// the last line, the ceiling said last, and how long the heap empty the
/// longest has been empty, in ms; `None` before the first texture.
pub(crate) fn empty_since_line() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?;
    // SAFETY: the allocator is live for the run.
    let oldest = unsafe { larp_d3d12ma_oldest_empty_ms(allocator.0) };
    Some([
        EMPTY_MOST.swap(0, Ordering::Relaxed),
        EMPTY_CEILING.load(Ordering::Relaxed),
        oldest,
    ])
}

pub(crate) fn heap_of(texture: &ID3D12Resource) -> Option<u64> {
    if !compacting() {
        return None;
    }
    let allocator = ALLOCATOR.get()?;
    let (mut heap, mut taken, mut size) = (0u64, 0u64, 0u64);
    unsafe { larp_d3d12ma_where(allocator.0, texture.as_raw(), &mut heap, &mut taken, &mut size) };
    (heap != 0).then_some(heap)
}

pub(crate) fn sparse(most_milli: u64, cap: usize) -> Option<(Vec<u64>, u64)> {
    if !compacting() {
        return None;
    }
    let allocator = ALLOCATOR.get()?;
    let mut heaps = vec![0u64; cap];
    let (mut count, mut free) = (0u64, 0u64);
    unsafe { larp_d3d12ma_sparse(allocator.0, most_milli, heaps.as_mut_ptr(), cap as u64, &mut count, &mut free) };
    heaps.truncate(count as usize);
    Some((heaps, free))
}

pub(crate) fn relocate(
    host: &crate::host::Host,
    old: &ID3D12Resource,
    common_layout: bool,
) -> Option<(ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST;
    if !compacting() {
        return None;
    }
    let allocator = ALLOCATOR.get()?;
    let mut texture = std::ptr::null_mut();
    let mut bytes = 0u64;
    let state = if common_layout { STATE_COMMON_LAYOUT.0 } else { D3D12_RESOURCE_STATE_COPY_DEST.0 };
    let made = unsafe {
        larp_d3d12ma_relocate(
            allocator.0,
            host.device.as_raw(),
            old.as_raw(),
            state,
            &mut texture,
            &mut bytes,
        )
    };
    if made.is_err() || texture.is_null() {
        return None;
    }
    crate::made::at("texture moved to a fuller heap", bytes);
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

static COMPACT_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn compaction_hysteresis(heaps: u64, taken: u64, block: u64, over_target: bool) -> bool {
    let next = compaction_step_with(
        COMPACT_ACTIVE.load(Ordering::Relaxed),
        heaps,
        taken,
        block,
        over_target,
        || {
            crate::cardmem::look_state() == crate::cardmem::LookState::PastBudget
                || crate::cardmem::figures_readonly(false).is_some_and(|f| f.over_budget())
        },
    );
    COMPACT_ACTIVE.store(next, Ordering::Relaxed);
    next
}

pub(crate) fn compaction_cool_down() {
    COMPACT_ACTIVE.store(false, Ordering::Relaxed);
}

#[cfg(test)]
fn compaction_step(active: bool, heaps: u64, taken: u64, block: u64, over_target: bool) -> bool {
    compaction_step_with(active, heaps, taken, block, over_target, || false)
}

fn compaction_step_with(
    active: bool,
    heaps: u64,
    taken: u64,
    block: u64,
    over_target: bool,
    over_budget: impl FnOnce() -> bool,
) -> bool {
    if block == 0 || heaps == 0 {
        return false;
    }
    let slack = if roomy(block, over_target) { ROOMY_SLACK } else { PRESSED_SLACK };
    let free = heaps.saturating_sub(taken);
    if active {
        return free >= block * slack.stop_blocks && (over_target || free * slack.stop_share >= heaps);
    }
    if free < block * slack.stop_blocks {
        return false;
    }
    if free >= block * slack.enter_blocks {
        return over_target || free * slack.enter_share >= heaps;
    }
    // Narrow [2*block, 3*block) band: query budget only when over_target.
    over_target && over_budget()
}

struct Slack {
    enter_blocks: u64,
    enter_share: u64,
    stop_blocks: u64,
    stop_share: u64,
}

const PRESSED_SLACK: Slack = Slack { enter_blocks: 3, enter_share: 5, stop_blocks: 2, stop_share: 8 };
const ROOMY_SLACK: Slack = Slack { enter_blocks: 8, enter_share: 8, stop_blocks: 4, stop_share: 16 };

pub(crate) fn roomy(block: u64, over_target: bool) -> bool {
    block >= BLOCK && !over_target
}

#[cfg(test)]
mod compaction_tests {
    use super::*;

    const B: u64 = 32 << 20;

    #[test]
    fn hysteresis_enters_at_a_fifth_and_three_heaps_and_leaves_under_an_eighth_or_two_heaps() {
        let cases: [(bool, u64, u64, bool, bool); 14] = [
            (false, 20 * B, 20 * B, false, false),
            (false, 20 * B, 19 * B, false, false),
            (false, 15 * B, 12 * B, false, true),
            (false, 16 * B, 13 * B, false, false),
            (false, 15 * B, 13 * B, false, false),
            (false, 37 * B, 16 * B, false, true),
            (false, 40 * B, 37 * B, false, false),
            (false, 40 * B, 37 * B, true, true),
            (false, 40 * B, 38 * B, true, false),
            (true, 16 * B, 14 * B, false, true),
            (true, 17 * B, 15 * B, false, false),
            (true, 40 * B, 38 * B, true, true),
            (true, 40 * B, 39 * B, true, false),
            (true, 40 * B, 35 * B, false, true),
        ];
        for (i, (active, heaps, taken, over, want)) in cases.into_iter().enumerate() {
            assert_eq!(compaction_step(active, heaps, taken, B, over), want, "case {i}");
        }
        assert!(!compaction_step(false, 0, 0, B, true));
        assert!(!compaction_step(true, 10 * B, 0, 0, true));
    }

    #[test]
    fn two_blocks_of_slack_enter_compaction_only_when_over_budget() {
        let enter = |free, over_budget| compaction_step_with(false, 40 * B, 40 * B - free, B, true, || over_budget);
        assert!(!enter(2 * B - 1, true));
        assert!(enter(2 * B, true));
        assert!(!enter(2 * B, false));
        assert!(!enter(3 * B - 1, false));
        assert!(enter(3 * B - 1, true));
        assert!(enter(3 * B, false));
        // Outside the [2*B, 3*B) + over_target band, over_budget is not queried.
        assert!(!compaction_step_with(false, 8 * B, 6 * B, B, false, || unreachable!()));
        assert!(compaction_step_with(false, 12 * B, 9 * B, B, false, || unreachable!()));
        assert!(!compaction_step_with(false, 40 * B, 39 * B, B, true, || unreachable!()));
        assert!(compaction_step_with(true, 40 * B, 38 * B, B, true, || unreachable!()));
    }

    #[test]
    fn the_stateful_hysteresis_holds_between_the_bars_and_cools_down() {
        compaction_cool_down();
        assert!(!compaction_hysteresis(16 * B, 14 * B, B, false));
        assert!(compaction_hysteresis(15 * B, 12 * B, B, false));
        assert!(compaction_hysteresis(16 * B, 14 * B, B, false));
        compaction_cool_down();
        assert!(!compaction_hysteresis(16 * B, 14 * B, B, false));
        assert!(compaction_hysteresis(15 * B, 12 * B, B, false));
        assert!(!compaction_hysteresis(17 * B, 15 * B, B, false));
        assert!(!compaction_hysteresis(16 * B, 14 * B, B, false));
        compaction_cool_down();
    }

    #[test]
    fn a_roomy_card_waits_for_half_a_gib_and_an_eighth_and_stops_at_a_quarter_gib() {
        const MIB: u64 = 1 << 20;
        let step = |active, pooled: u64, free: u64, over| compaction_step(active, pooled * MIB, (pooled - free) * MIB, BLOCK, over);
        for (pooled, free, want) in [(2048, 511, false), (2048, 512, true), (4096, 512, true), (4160, 512, false), (8192, 1023, false), (8192, 1024, true)] {
            assert_eq!(step(false, pooled, free, false), want, "enter {pooled} {free}");
        }
        for (pooled, free, want) in [(2048, 255, false), (2048, 256, true), (4096, 256, true), (4160, 256, false), (8192, 512, true)] {
            assert_eq!(step(true, pooled, free, false), want, "stay {pooled} {free}");
        }
        assert!(step(false, 8192, 192, true), "past the target it enters as a small card does");
        assert!(step(true, 8192, 128, true));
        assert!(!step(true, 8192, 127, true));
        assert!(roomy(BLOCK, false) && !roomy(BLOCK, true) && !roomy(SMALL_CARD_BLOCK, false));
    }

    #[test]
    fn every_known_card_compacts_but_ten_to_sixteen_gib_with_the_mid_tier_off() {
        for dedicated in [6 << 30, 8 << 30, (10 << 30) - 1, 16 << 30, 20 << 30, 24 << 30, 32 << 30, 96 << 30] {
            for mid in [false, true] {
                assert!(compacting_card_with(dedicated, mid, true), "{dedicated} {mid}");
            }
        }
        for dedicated in [10 << 30, 12 << 30, (16 << 30) - 1] {
            assert!(compacting_card_with(dedicated, true, true), "{dedicated}");
            assert!(!compacting_card_with(dedicated, false, true), "{dedicated}");
        }
        for mid in [false, true] {
            assert!(!compacting_card_with(0, mid, true), "a card of unknown memory");
            for dedicated in [0, 6 << 30, 12 << 30, 16 << 30, 32 << 30] {
                assert!(!compacting_card_with(dedicated, mid, false), "{dedicated}: switched off");
            }
        }
        for (dedicated, small) in [(0, false), (6 << 30, true), ((10 << 30) - 1, true), (10 << 30, false), (32 << 30, false)] {
            assert_eq!(small_card(dedicated), small, "{dedicated}");
        }
    }

    #[test]
    fn the_mid_tier_has_32_mib_heaps_below_16_gib_only() {
        const MIB: u64 = 1 << 20;
        for dedicated in [10 << 30, 12 << 30, 16_048 * MIB, 16_376 * MIB, (16 << 30) - 1] {
            assert_eq!(block_for_with(dedicated, true), SMALL_CARD_BLOCK, "{dedicated}");
            assert_eq!(block_for_with(dedicated, false), BLOCK, "{dedicated}");
        }
        for dedicated in [0, 16 << 30, 19_968 * MIB, 24 << 30, 32 << 30, 96 << 30] {
            assert_eq!(block_for_with(dedicated, true), BLOCK, "{dedicated}");
        }
        for dedicated in [6 << 30, 8 << 30, (10 << 30) - 1] {
            for mid in [false, true] {
                assert_eq!(block_for_with(dedicated, mid), block_for_with(dedicated, !mid));
            }
        }
    }

    #[test]
    fn only_a_card_of_six_and_a_half_gib_or_less_ramps_its_heaps() {
        const MIB: u64 = 1 << 20;
        assert!(!ramping_card(0));
        assert!(ramping_card(4 << 30));
        assert!(ramping_card(6 << 30));
        assert!(ramping_card(6656 * MIB));
        assert!(!ramping_card(6656 * MIB + 1));
        assert!(!ramping_card(8 << 30));
        assert!(!ramping_card(32 << 30));
    }

    #[test]
    fn the_anti_thrash_law_holds_empty_heaps_only_under_the_target_on_a_smaller_card() {
        use crate::cardmem::LookState;
        assert!(holds_empty_heaps(LookState::UnderTarget, false));
        for state in [LookState::Unknown, LookState::PastTarget, LookState::PastBudget] {
            assert!(!holds_empty_heaps(state, false), "{state:?}");
        }
        for state in [LookState::Unknown, LookState::UnderTarget, LookState::PastTarget, LookState::PastBudget] {
            assert!(!holds_empty_heaps(state, true), "{state:?}");
        }
    }

    #[test]
    fn only_a_smaller_card_past_its_budget_releases_blocks_idle_for_a_second() {
        use crate::cardmem::LookState;
        assert_eq!(idle_release_ms(LookState::PastBudget, false), OVER_BUDGET_IDLE_MS);
        for state in [LookState::Unknown, LookState::UnderTarget, LookState::PastTarget] {
            assert_eq!(idle_release_ms(state, false), u64::MAX, "{state:?}");
        }
        for state in [LookState::Unknown, LookState::UnderTarget, LookState::PastTarget, LookState::PastBudget] {
            assert_eq!(idle_release_ms(state, true), u64::MAX, "{state:?}");
        }
    }

    #[test]
    fn heap_size_steps_down_at_ten_and_seven_gib() {
        let block_for = |d| block_for_with(d, false);
        assert_eq!(block_for(0), BLOCK);
        assert_eq!(block_for(32 << 30), BLOCK);
        assert_eq!(block_for(10 << 30), BLOCK);
        assert_eq!(block_for((10 << 30) - 1), SMALL_CARD_BLOCK);
        assert_eq!(block_for(8 << 30), SMALL_CARD_BLOCK);
        assert_eq!(block_for(7 << 30), SMALL_CARD_BLOCK);
        assert_eq!(block_for((7 << 30) - 1), TINY_CARD_BLOCK);
        assert_eq!(block_for(6 << 30), TINY_CARD_BLOCK);
        assert_eq!(block_for(1), TINY_CARD_BLOCK);
        assert_eq!((BLOCK, SMALL_CARD_BLOCK, TINY_CARD_BLOCK), (64 << 20, 32 << 20, 16 << 20));
        assert_eq!(SMALL_CARD_BLOCK % (64 << 10), 0);
        assert_eq!(TINY_CARD_BLOCK % (64 << 10), 0);
    }
}

#[cfg(test)]
mod relocate_tests {
    use super::*;
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    const SIDE: u32 = 1024;

    fn side_desc() -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(SIDE),
            Height: SIDE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(host: &crate::host::Host, kind: D3D12_HEAP_TYPE, len: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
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
        let mut made: Option<ID3D12Resource> = None;
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut made,
                )
                .expect("CreateCommittedResource");
        }
        made.expect("buffer")
    }

    fn mapped(buffer: &ID3D12Resource) -> *mut u8 {
        let mut at = std::ptr::null_mut();
        unsafe { buffer.Map(0, None, Some(&mut at)) }.expect("Map");
        at.cast()
    }

    fn footprint(host: &crate::host::Host, texture: &ID3D12Resource) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u64) {
        let mut row = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        unsafe {
            host.device.GetCopyableFootprints(&texture.GetDesc(), 0, 1, 0, Some(&mut row), None, None, Some(&mut total));
        }
        (row, total)
    }

    fn placed(buffer: &ID3D12Resource, row: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: row },
        }
    }

    fn whole(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        }
    }

    fn on_own_queue(host: &crate::host::Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        unsafe {
            let allocator: ID3D12CommandAllocator =
                host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
                .expect("CreateCommandList");
            record(&list);
            list.Close().expect("close");
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("CreateCommandQueue");
            queue.ExecuteCommandLists(&[Some(list.cast().expect("cast"))]);
            let done: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            queue.Signal(&done, 1).expect("Signal");
            let event = CreateEventW(None, false, false, None).expect("CreateEventW");
            done.SetEventOnCompletion(1, event).expect("SetEventOnCompletion");
            let waited = WaitForSingleObject(event, 10_000);
            let _ = CloseHandle(event);
            assert_eq!(waited, WAIT_OBJECT_0, "the queue never finished");
            host.device.GetDeviceRemovedReason().expect("device removed");
        }
    }

    fn rows_of(at: *const u8, row: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> Vec<u8> {
        let tight = SIDE as usize * 4;
        let pitch = row.Footprint.RowPitch as usize;
        (0..SIDE as usize)
            .flat_map(|y| unsafe { std::slice::from_raw_parts(at.add(row.Offset as usize + y * pitch), tight) }.to_vec())
            .collect()
    }

    fn fill(host: &crate::host::Host, texture: &ID3D12Resource, pattern: &[u8]) {
        let (row, total) = footprint(host, texture);
        let upload = buffer(host, D3D12_HEAP_TYPE_UPLOAD, total, D3D12_RESOURCE_STATE_GENERIC_READ);
        let at = mapped(&upload);
        let (tight, pitch) = (SIDE as usize * 4, row.Footprint.RowPitch as usize);
        for (y, line) in pattern.chunks_exact(tight).enumerate() {
            unsafe { std::ptr::copy_nonoverlapping(line.as_ptr(), at.add(row.Offset as usize + y * pitch), tight) };
        }
        unsafe { upload.Unmap(0, None) };
        on_own_queue(host, |l| unsafe {
            l.CopyTextureRegion(&whole(texture), 0, 0, 0, &placed(&upload, row), None);
            l.ResourceBarrier(&[crate::host::transition(
                texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        });
    }

    fn copied_and_read(host: &crate::host::Host, from: &ID3D12Resource, into: &ID3D12Resource) -> Vec<u8> {
        let (row, total) = footprint(host, into);
        let readback = buffer(host, D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST);
        on_own_queue(host, |l| unsafe {
            l.CopyResource(into, from);
            l.ResourceBarrier(&[crate::host::transition(
                into,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            l.CopyTextureRegion(&placed(&readback, row), 0, 0, 0, &whole(into), None);
        });
        let bytes = rows_of(mapped(&readback), row);
        unsafe { readback.Unmap(0, None) };
        bytes
    }

    struct Own(*mut c_void);

    impl Own {
        fn new(host: &crate::host::Host, block: u64) -> Self {
            let adapter: IDXGIAdapter = unsafe {
                CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                    .and_then(|f| f.EnumAdapterByLuid(host.device.GetAdapterLuid()))
            }
            .expect("the host's adapter");
            let mut heaps = std::ptr::null_mut();
            unsafe { larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), block, 1, &mut heaps) }.ok().expect("an allocator");
            Self(heaps)
        }

        fn place(&self, host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
            self.placed(host, desc).0
        }

        fn placed(&self, host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> (ID3D12Resource, u32) {
            self.placed_as(host, desc, 0)
        }

        fn placed_as(&self, host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, persistent: i32) -> (ID3D12Resource, u32) {
            let (mut texture, mut bytes, mut how, mut saved) = (std::ptr::null_mut(), 0u64, 0u32, 0u64);
            unsafe {
                larp_d3d12ma_texture(self.0, host.device.as_raw(), desc, D3D12_RESOURCE_STATE_COPY_DEST.0, persistent,
                    &TEST_LEDGER, &mut texture, &mut bytes, &mut how, &mut saved)
            }
            .ok()
            .expect("a placed texture");
            assert_eq!(how & 3, 0, "pooled, within the budget");
            (unsafe { ID3D12Resource::from_raw(texture) }, how)
        }

        fn heap_of(&self, texture: &ID3D12Resource) -> u64 {
            let (mut heap, mut taken, mut size) = (0u64, 0u64, 0u64);
            unsafe { larp_d3d12ma_where(self.0, texture.as_raw(), &mut heap, &mut taken, &mut size) };
            assert_ne!(heap, 0, "a tracked piece");
            heap
        }

        fn blocks(&self) -> [u64; 3] {
            let (mut count, mut bytes, mut spare) = (0u64, 0u64, 0u64);
            unsafe { larp_d3d12ma_blocks(self.0, &mut count, &mut bytes, &mut spare) };
            [count, bytes, spare]
        }

        fn card_bytes(&self) -> u64 {
            let (mut all, mut taken) = (0u64, 0u64);
            unsafe { larp_d3d12ma_bytes(self.0, &mut all, &mut taken) };
            all
        }

        fn relocate(&self, host: &crate::host::Host, old: &ID3D12Resource) -> ID3D12Resource {
            self.try_relocate(host, old).expect("a piece in a fuller heap")
        }

        fn try_relocate(&self, host: &crate::host::Host, old: &ID3D12Resource) -> windows::core::Result<ID3D12Resource> {
            let (mut texture, mut bytes) = (std::ptr::null_mut(), 0u64);
            unsafe {
                larp_d3d12ma_relocate(self.0, host.device.as_raw(), old.as_raw(), D3D12_RESOURCE_STATE_COPY_DEST.0,
                    &mut texture, &mut bytes)
            }
            .ok()?;
            assert!(bytes > 0 && !texture.is_null());
            Ok(unsafe { ID3D12Resource::from_raw(texture) })
        }

        fn two_heaps(&self, host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> (Vec<ID3D12Resource>, ID3D12Resource, u64, u64) {
            let mut ours: Vec<(ID3D12Resource, u64)> = Vec::new();
            let (lone, sparse_heap) = loop {
                let made = self.place(host, desc);
                let heap = self.heap_of(&made);
                if self.blocks()[0] == 2 {
                    break (made, heap);
                }
                ours.push((made, heap));
                assert!(ours.len() < 8192, "a second heap was never made");
            };
            assert!(ours.len() >= 3, "a heap holds at least three textures");
            let dense_heap = ours[0].1;
            assert!(ours.iter().all(|&(_, heap)| heap == dense_heap), "the first heap fills before the second is made");
            assert_ne!(dense_heap, sparse_heap);
            drop(ours.pop());
            (ours.into_iter().map(|(t, _)| t).collect(), lone, dense_heap, sparse_heap)
        }

        fn sparse(&self) -> Vec<u64> {
            let mut heaps = vec![0u64; 64];
            let (mut count, mut free) = (0u64, 0u64);
            unsafe { larp_d3d12ma_sparse(self.0, 500, heaps.as_mut_ptr(), 64, &mut count, &mut free) };
            heaps.truncate(count as usize);
            heaps
        }
    }

    #[test]
    #[ignore = "requires D3D12"]
    fn d3d12_spill_trim_keeps_two_reusable_small_card_blocks() {
        let host = crate::host::host().expect("a D3D12 device");
        let own = Own::new(host, SMALL_CARD_BLOCK);
        let desc = D3D12_RESOURCE_DESC { Width: 2048, Height: 2048, ..side_desc() };
        let mut textures = Vec::new();
        while own.blocks()[0] < 8 {
            textures.push(own.place(host, &desc));
            assert!(textures.len() < 64, "eight small blocks were never made");
        }
        drop(textures);
        assert_eq!(own.blocks(), [8, 8 * SMALL_CARD_BLOCK, 8]);

        let floor = crate::cardmem::spare_least_for(SMALL_CARD_BLOCK);
        for _ in 0..2 {
            unsafe { larp_d3d12ma_keep_empty(own.0, floor, u64::MAX) };
            assert_eq!(own.blocks(), [2, 2 * SMALL_CARD_BLOCK, 2]);
        }
        let (_texture, how) = own.placed(host, &desc);
        assert_ne!(how & 8, 0, "the allocation reuses a kept block");
        assert_eq!(own.blocks(), [2, 2 * SMALL_CARD_BLOCK, 1]);
    }

    #[test]
    #[ignore = "requires D3D12"]
    fn d3d12_texheap_relocate_preserves_pixels_and_frees_sparse_block() {
        larp_core::logging::init();
        let host = crate::host::host().expect("a D3D12 device");
        let own = Own::new(host, TINY_CARD_BLOCK);
        let desc = side_desc();
        assert_eq!(own.blocks(), [0, 0, 0], "an allocator of the test's own");
        let (ours, lone, dense_heap, sparse_heap) = own.two_heaps(host, &desc);
        assert_eq!(own.blocks(), [2, 2 * TINY_CARD_BLOCK, 0]);
        assert_eq!(own.sparse(), vec![sparse_heap], "the lone texture's heap is the one sparse heap");

        let pattern: Vec<u8> = (0..SIDE as usize * SIDE as usize * 4).map(|i| (i as u8).wrapping_mul(29).wrapping_add(7)).collect();
        fill(host, &lone, &pattern);

        let moved = own.relocate(host, &lone);
        assert_eq!(own.heap_of(&moved), dense_heap, "moved into the dense heap, never the one it leaves");
        assert_eq!(copied_and_read(host, &lone, &moved), pattern, "every pixel survives the move");

        drop(lone);
        assert_eq!(own.blocks(), [2, 2 * TINY_CARD_BLOCK, 1], "the sparse heap is empty and kept");
        assert!(own.sparse().is_empty(), "an empty heap is never a sparse one to move from");
        let card = own.card_bytes();
        unsafe { larp_d3d12ma_keep_empty(own.0, 0, u64::MAX) };
        assert_eq!(own.blocks(), [1, TINY_CARD_BLOCK, 0], "the empty heap goes back to the driver");
        assert_eq!(own.card_bytes(), card - TINY_CARD_BLOCK, "its memory leaves the card");
        drop((moved, ours));
        unsafe { larp_d3d12ma_keep_empty(own.0, 0, u64::MAX) };
        assert_eq!(own.blocks(), [0, 0, 0]);
        assert_eq!(own.card_bytes(), 0);
    }

    #[test]
    #[ignore = "requires D3D12"]
    fn d3d12_texheap_relocates_a_4k_placed_texture_and_refuses_with_nowhere_denser() {
        larp_core::logging::init();
        let host = crate::host::host().expect("a D3D12 device");
        let small = D3D12_RESOURCE_DESC { Width: 32, Height: 32, ..side_desc() };

        let own = Own::new(host, TINY_CARD_BLOCK);
        let (first, how) = own.placed(host, &small);
        assert_ne!(how & 4, 0, "placed on 4 KiB");
        let before = (own.blocks(), own.card_bytes());
        assert!(own.try_relocate(host, &first).is_err(), "no other heap to move into");
        assert_eq!((own.blocks(), own.card_bytes()), before, "a refused move makes and frees nothing");
        drop(first);

        let own = Own::new(host, TINY_CARD_BLOCK);
        let (ours, lone, dense_heap, sparse_heap) = own.two_heaps(host, &small);
        assert_eq!(own.sparse(), vec![sparse_heap]);
        let moved = own.relocate(host, &lone);
        assert_eq!(own.heap_of(&moved), dense_heap, "a 4 KiB texture moves into its own pool's denser heap");
        drop(lone);
        assert_eq!(own.blocks(), [2, 2 * TINY_CARD_BLOCK, 1]);
        unsafe { larp_d3d12ma_keep_empty(own.0, 0, u64::MAX) };
        assert_eq!(own.blocks(), [1, TINY_CARD_BLOCK, 0], "the 4 KiB pool's sparse heap is released");
        drop((moved, ours));
    }

    fn read_back(host: &crate::host::Host, texture: &ID3D12Resource) -> Vec<u8> {
        let (row, total) = footprint(host, texture);
        let readback = buffer(host, D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST);
        on_own_queue(host, |l| unsafe { l.CopyTextureRegion(&placed(&readback, row), 0, 0, 0, &whole(texture), None) });
        let bytes = rows_of(mapped(&readback), row);
        unsafe { readback.Unmap(0, None) };
        bytes
    }

    #[test]
    #[ignore = "requires D3D12"]
    fn d3d12_relocation_reads_back_byte_exact_while_the_old_piece_is_read_and_releases_its_block() {
        larp_core::logging::init();
        let host = crate::host::host().expect("a D3D12 device");
        let own = Own::new(host, TINY_CARD_BLOCK);
        let desc = side_desc();
        let (ours, lone, dense_heap, sparse_heap) = own.two_heaps(host, &desc);
        assert_eq!(own.sparse(), vec![sparse_heap]);
        let pattern: Vec<u8> = (0..SIDE as usize * SIDE as usize * 4).map(|i| (i as u8).wrapping_mul(53).wrapping_add(11)).collect();
        fill(host, &lone, &pattern);

        let moved = own.relocate(host, &lone);
        assert_eq!(own.heap_of(&moved), dense_heap);
        let (from_old, into_new) = std::thread::scope(|scope| {
            let reader = scope.spawn(|| (0..4).map(|_| read_back(host, &lone)).collect::<Vec<_>>());
            let mover = scope.spawn(|| copied_and_read(host, &lone, &moved));
            (reader.join().expect("the old piece's readback"), mover.join().expect("the copy"))
        });
        for (i, read) in from_old.iter().enumerate() {
            assert!(read == &pattern, "readback {i} of the relocated_from piece is byte-exact");
        }
        assert!(into_new == pattern, "the moved texture is byte-exact");
        assert!(read_back(host, &moved) == pattern, "and reads back byte-exact on its own");

        let card = own.card_bytes();
        assert_eq!(own.blocks()[0], 2, "the old block stays while relocated_from holds it");
        drop(lone);
        assert_eq!(own.blocks(), [2, 2 * TINY_CARD_BLOCK, 1]);
        let released = unsafe { larp_d3d12ma_keep_empty(own.0, 0, u64::MAX) };
        assert_eq!(released, TINY_CARD_BLOCK, "the old block is released and counted");
        assert_eq!(own.blocks(), [1, TINY_CARD_BLOCK, 0]);
        assert_eq!(own.card_bytes(), card - TINY_CARD_BLOCK);
        assert!(read_back(host, &moved) == pattern, "the moved texture outlives the old block");
        drop((moved, ours));
    }

    #[test]
    fn pressure_trim_respects_cooldown_and_alias_drain() {
        let last = AtomicU64::new(0);
        // Suppressed while a replaced alias pool is draining; does not consume cooldown.
        assert!(!should_trim_for_pressure(1_000, &last, true));
        assert_eq!(last.load(Ordering::Relaxed), 0);

        // Fires once normal pressure is observed, then enforces the 500 ms cooldown.
        assert!(should_trim_for_pressure(1_000, &last, false));
        assert!(!should_trim_for_pressure(1_000, &last, false));
        assert!(!should_trim_for_pressure(1_499, &last, false));

        // Fires again once the cooldown expires, unless an alias pool is draining.
        assert!(!should_trim_for_pressure(1_500, &last, true));
        assert!(should_trim_for_pressure(1_500, &last, false));
        assert!(!should_trim_for_pressure(1_999, &last, false));
        assert!(should_trim_for_pressure(2_000, &last, false));
    }
}
