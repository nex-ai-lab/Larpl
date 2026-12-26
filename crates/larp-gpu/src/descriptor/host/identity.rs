use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::*;
use windows::core::Interface;
use crate::pc_bindless::{
    DEFAULT_BLOCK, FALLBACK_SLOTS, HeapConfig, INVALID_NULL_SRV, LOOP_REPORT_UAV, MESH_REPORT_UAV,
    MaterialBook, NVAPI_OP98_MARKER_UAV, PORTABLE_VIEWS, PcDescriptorHeap, PcMaterialRecords, PcViewHandle, ResourceDeps,
    TitleViewCensus, ViewKind, ViewShape, watch,
};
use larp_shader_abi::pc;

#[cfg(test)]
pub(crate) mod rig;
#[cfg(test)]
mod tests;

fn material_record_dwords() -> u32 {
    record_dwords_for(std::env::var("LARP_PC_RECORD_MIB").ok().as_deref(), crate::pc_bindless::native_emit())
}

fn record_dwords_for(asked_mib: Option<&str>, native_emit: bool) -> u32 {
    match asked_mib.and_then(|v| v.trim().parse::<u32>().ok()) {
        Some(mib) => mib.clamp(16, 256) << 18,
        None if native_emit => 1 << 25,
        None => 1 << 24,
    }
}
const VIEWS: D3D12_DESCRIPTOR_HEAP_TYPE = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
const LIST_SLOTS: u32 = 64;
const WINDOW_STEP: u64 = crate::pc_bindless::SLOT_WINDOWS[0];
const WINDOW_BYTES: u64 = crate::pc_bindless::SLOT_WINDOWS[1];
pub(crate) const SIDE_SHIFT: u8 = 1;
pub(crate) const SIDE_STRIDE: u8 = 2;

struct SlotWords {
    buffer: ID3D12Resource,
    card: *mut u32,
    held: Box<[AtomicU32]>,
}
unsafe impl Send for SlotWords {}
unsafe impl Sync for SlotWords {}

impl SlotWords {
    fn new(host: &crate::host::Host, name: &'static str) -> Option<Self> {
        let (buffer, card) = zeroed_words(host, name, PORTABLE_VIEWS)?;
        Some(Self { buffer, card, held: (0..PORTABLE_VIEWS).map(|_| AtomicU32::new(0)).collect() })
    }

    fn set(&self, slot: u32, word: u32) {
        let Some(held) = self.held.get(slot as usize) else { return };
        if held.load(Ordering::Acquire) != word && held.swap(word, Ordering::AcqRel) != word {
            unsafe { self.card.add(slot as usize).write_volatile(word) };
        }
    }

    fn get(&self, slot: u32) -> u32 {
        self.held.get(slot as usize).map_or(0, |held| held.load(Ordering::Acquire))
    }

    fn mapped(&self, slot: u32) -> Option<u32> {
        ((slot as usize) < self.held.len()).then(|| unsafe { self.card.add(slot as usize).read_volatile() })
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    fn test_flip_mapped(&self, slot: u32) {
        let word = !self.mapped(slot).unwrap();
        unsafe { self.card.add(slot as usize).write_volatile(word) };
    }

    fn view(&self, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        write_raw_srv_at(at, &self.buffer, 0, u64::from(PORTABLE_VIEWS) * 4);
    }
}

#[derive(Clone, Copy)]
enum StaticLoss {
    Bounds,
    Unmade,
    Bias,
}

const STATIC_LOSSES: usize = StaticLoss::Bias as usize + 1;
static STATIC_LOST: [AtomicU64; STATIC_LOSSES] = [const { AtomicU64::new(0) }; STATIC_LOSSES];

pub(crate) fn static_view_losses() -> [u64; STATIC_LOSSES] {
    STATIC_LOST.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// GPU-visible 12-byte/slot residency & kind metadata table (`PtSlotMeta`) for Full-Bindless PT.
struct PtSlotMetaTable {
    buffer: ID3D12Resource,
    card: *mut u32,
    gpu: u64,
    count: u32,
}
unsafe impl Send for PtSlotMetaTable {}
unsafe impl Sync for PtSlotMetaTable {}

impl PtSlotMetaTable {
    fn new(host: &crate::host::Host) -> Option<Self> {
        let count = PORTABLE_VIEWS;
        let dwords = count.checked_mul(3)?;
        let (buffer, card) = zeroed_words(host, "pt slot residency metadata", dwords)?;
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if gpu == 0 {
            return None;
        }
        Some(Self { buffer, card, gpu, count })
    }

    fn set(&self, slot: u32, meta: crate::pt::PtSlotMeta) {
        if slot >= self.count {
            return;
        }
        let base = (slot as usize) * 3;
        unsafe {
            // Clear resident bit first, write bias/length, then publish word0 with release barrier.
            self.card.add(base).write_volatile(0);
            self.card.add(base + 1).write_volatile(meta.raw_bias);
            self.card.add(base + 2).write_volatile(meta.byte_length);
            std::sync::atomic::fence(Ordering::Release);
            self.card.add(base).write_volatile(meta.word0);
        }
    }
}

const PT_MATERIAL_RAW_MAX: u64 = 512 << 20;

struct PtMaterialBinding {
    handle: PcViewHandle,
    resource: ID3D12Resource,
    start: u64,
    bytes: u64,
    raw_bias: u32,
    pool: Arc<PcDescriptorHeap>,
}

impl Drop for PtMaterialBinding {
    fn drop(&mut self) {
        let _ = self.pool.retire_direct_slot(self.handle, crate::pc_bindless::QueueFences::NONE);
    }
}

struct SlotBatches {
    free: Mutex<Vec<u32>>,
}

struct SlotBatch {
    home: Arc<SlotBatches>,
    start: u32,
}

impl Drop for SlotBatch {
    fn drop(&mut self) {
        self.home.free.lock().unwrap_or_else(PoisonError::into_inner).push(self.start);
    }
}

#[derive(Default)]
pub(crate) struct ListSlots {
    next: u32,
    end: u32,
    recent: [usize; 8],
    pub(crate) unread_words: u8,
    pub(crate) raw_hits: u64,
    pub(crate) raw_creates: u64,
    pub(crate) raw_persistent: u64,
    pub(crate) raw_misses: [u64; RAW_MISSES],
    pub(crate) dedupes: u64,
    pub(crate) addrefs: u64,
    pub(crate) words_skipped: u64,
    pub(crate) words_written: u64,
}

pub(crate) const RAW_MISSES: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RawMiss {
    Offset,
    Evict,
    Serial,
}

// The source of CopyDescriptorsSimple must be CPU-only. A thread can overwrite
// its own cache immediately: each list gets an independent, fence-held copy.
const RAW_WAYS: usize = 4;
const RAW_SETS: usize = 2048;
const RAW_SLOTS: usize = RAW_SETS * RAW_WAYS;
const SCRATCH_PINS: usize = 16;

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct RawKey {
    buffer: usize,
    generation: RawGeneration,
    offset: u64,
    bytes: u64,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum RawGeneration {
    Shadow(u64),
    Scratch(u64),
}

fn way_after(tree: u8, used: usize) -> u8 {
    let (half, side) = (used >> 1, used & 1);
    let kept = tree & !(1 | 2 << half);
    kept | (half ^ 1) as u8 | ((side ^ 1) as u8) << (1 + half)
}

fn oldest_way(tree: u8) -> usize {
    let half = usize::from(tree & 1);
    half << 1 | usize::from(tree >> (1 + half) & 1)
}

struct RawStore {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    keys: Box<[[Option<RawKey>; RAW_WAYS]]>,
    older: Box<[u8]>,
    evicted: Box<[u32]>,
    scratch: [Option<(ID3D12Resource, u64)>; SCRATCH_PINS],
    serial: u64,
}

thread_local! {
    static RAW_STORE: std::cell::RefCell<Option<RawStore>> = const { std::cell::RefCell::new(None) };
}

impl RawStore {
    fn new(device: &ID3D12Device) -> Option<Self> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: VIEWS, NumDescriptors: RAW_SLOTS as u32, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0,
        };
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.ok()?;
        let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let step = unsafe { device.GetDescriptorHandleIncrementSize(VIEWS) } as usize;
        Some(Self {
            _heap: heap, start, step, keys: vec![[None; RAW_WAYS]; RAW_SETS].into_boxed_slice(),
            older: vec![0; RAW_SETS].into_boxed_slice(), evicted: vec![0; RAW_SLOTS].into_boxed_slice(),
            scratch: Default::default(), serial: 0,
        })
    }

    fn scratch_id(&mut self, buffer: &ID3D12Resource) -> (u64, bool) {
        if let Some((_, serial)) = self.scratch.iter().flatten().find(|(held, _)| held.as_raw() == buffer.as_raw()) {
            return (*serial, false);
        }
        self.serial += 1;
        let slot = self.serial as usize % self.scratch.len();
        self.scratch[slot] = Some((buffer.clone(), self.serial));
        (self.serial, true)
    }

    fn hash(key: &RawKey) -> u64 {
        use std::hash::BuildHasher;
        crate::host::FastHash::default().hash_one(key)
    }

    fn mark(hash: u64) -> (usize, u32) {
        ((hash >> 16) as usize & (RAW_SLOTS - 1), (hash >> 32) as u32 | 1)
    }

    fn place(&mut self, key: RawKey) -> (usize, Option<RawMiss>) {
        let hash = Self::hash(&key);
        let set = hash as usize & (RAW_SETS - 1);
        let ways = &mut self.keys[set];
        if let Some(way) = ways.iter().position(|held| *held == Some(key)) {
            self.older[set] = way_after(self.older[set], way);
            return (set * RAW_WAYS + way, None);
        }
        let way = ways.iter().position(Option::is_none).unwrap_or(oldest_way(self.older[set]));
        self.older[set] = way_after(self.older[set], way);
        if let Some(gone) = ways[way].replace(key) {
            let (at, mark) = Self::mark(Self::hash(&gone));
            self.evicted[at] = mark;
        }
        let (at, mark) = Self::mark(hash);
        let miss = if self.evicted[at] == mark { RawMiss::Evict } else { RawMiss::Offset };
        (set * RAW_WAYS + way, Some(miss))
    }

    fn copy(
        &mut self, device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE, buffer: &ID3D12Resource, key: RawKey,
    ) -> Option<RawMiss> {
        let (index, miss) = self.place(key);
        let src = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + index * self.step };
        if miss.is_some() {
            write_raw_srv_at(src, buffer, key.offset, key.bytes);
        }
        // SAFETY: a live buffer, a private CPU descriptor, and a fresh list slot.
        unsafe { device.CopyDescriptorsSimple(1, at, src, VIEWS) };
        miss
    }
}

impl ListSlots {
    pub(crate) fn keep(&mut self, list: &crate::host::HostList, buffer: &ID3D12Resource) {
        // The list owns the reference. A collision just falls through to its
        // complete set. ListSlots is discarded at every recording boundary.
        let ptr = buffer.as_raw() as usize;
        let recent = &mut self.recent[(ptr >> 6) & 7];
        if *recent == ptr {
            self.dedupes += 1;
            return;
        }
        if list.keep_once(buffer) {
            self.addrefs += 1;
        } else {
            self.dedupes += 1;
        }
        *recent = ptr;
    }

    pub(super) fn srv(
        &mut self, list: &crate::host::HostList, at: D3D12_CPU_DESCRIPTOR_HANDLE,
        buffer: &ID3D12Resource, generation: Option<u64>, offset: u64, bytes: u64,
    ) {
        self.keep(list, buffer);
        let stored = RAW_STORE.try_with(|store| {
            let mut cache = store.try_borrow_mut().ok()?;
            let device = &host()?.device;
            if cache.is_none() {
                *cache = RawStore::new(device);
            }
            let cache = cache.as_mut()?;
            let (generation, renamed) = match generation {
                Some(id) => (RawGeneration::Shadow(id), false),
                None => {
                    let (serial, renamed) = cache.scratch_id(buffer);
                    (RawGeneration::Scratch(serial), renamed)
                }
            };
            let key = RawKey { buffer: buffer.as_raw() as usize, generation, offset, bytes };
            let miss = cache.copy(device, at, buffer, key);
            Some(miss.map(|miss| if renamed { RawMiss::Serial } else { miss }))
        }).ok().flatten();
        let miss = stored.unwrap_or_else(|| {
            write_raw_srv_at(at, buffer, offset, bytes);
            Some(RawMiss::Offset)
        });
        match miss {
            None => self.raw_hits += 1,
            Some(miss) => {
                self.raw_creates += 1;
                self.raw_misses[miss as usize] += 1;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Window {
    pub(crate) handle: PcViewHandle,
    pub(crate) bytes: u64,
}

fn window_spans(width: u64) -> impl Iterator<Item = (u64, u64)> {
    (0..width.div_ceil(WINDOW_STEP)).map(move |at| {
        let start = at * WINDOW_STEP;
        (start, WINDOW_BYTES.min(width - start) & !3)
    })
}

fn zeroed_words(host: &crate::host::Host, name: &'static str, dwords: u32) -> Option<(ID3D12Resource, *mut u32)> {
    let bytes = u64::from(dwords) * 4;
    let (buffer, data) = host
        .card_mapped_buffer(crate::hostmem::Pool::Bind, bytes)
        .or_else(|| host.upload_buffer(crate::hostmem::Pool::Bind, bytes))?;
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    crate::host::name(&buffer, || name.to_owned());
    Some((buffer, data.cast()))
}

const STATIC_SLICES: usize = 256;
const STATIC_LEN: u32 = pc::PC_STATIC_VIEW_COUNT as u32;
const STATIC_START: u32 = pc::PC_PERSISTENT_POOL_END - STATIC_SLICES as u32 * STATIC_LEN;

#[derive(Default)]
struct StaticSlices([AtomicU64; STATIC_SLICES / 64]);

pub(crate) struct StaticSlice {
    pool: Arc<StaticSlices>,
    index: usize,
}

impl StaticSlice {
    pub(crate) fn start(&self) -> u32 {
        STATIC_START + self.index as u32 * STATIC_LEN
    }
}

impl Drop for StaticSlice {
    fn drop(&mut self) {
        self.pool.0[self.index / 64].fetch_and(!(1 << (self.index % 64)), Ordering::Release);
    }
}

pub(crate) struct IdentityHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    _store: ID3D12DescriptorHeap,
    store: usize,
    step: usize,
    title_records: u32,
    census: TitleViewCensus,
    pool: Arc<PcDescriptorHeap>,
    batches: Arc<SlotBatches>,
    windows: OnceLock<Box<[Option<Window>]>>,
    store_windows: OnceLock<Box<[Option<Window>]>>,
    book: Arc<MaterialBook>,
    strides: SlotWords,
    shifts: SlotWords,
    material_base: u64,
    records: Arc<PcMaterialRecords>,
    disagreements: AtomicU64,
    published: crate::pc_bindless::emit::PublishedViews,
    records_window: Option<Window>,
    static_slices: Arc<StaticSlices>,
    raw_identity: u32,
    pub(super) raw_record_tags: Arc<[AtomicU32]>,
    pub(super) raw_page_links: Box<[AtomicU64]>,
    pt_slot_meta: OnceLock<PtSlotMetaTable>,
    pt_material_view: Mutex<Option<PtMaterialBinding>>,
}

pub(crate) struct PcView {
    pub(crate) id: u32,
    pub(crate) raw_bias: u32,
    pub(crate) byte_length: u32,
    pub(crate) stride: u32,
    pub(crate) word: u32,
    pub(crate) view: Option<View>,
    pub(crate) held: Option<ID3D12Resource>,
    pub(crate) lease: Option<Arc<crate::directslab::DirectLease>>,
}

impl PcView {
    pub(crate) fn hold(&self, list: &crate::host::HostList) {
        if let Some(held) = &self.held {
            list.keep(held);
        }
        if let Some(lease) = &self.lease {
            list.hold(Box::new(Arc::clone(lease)));
        }
    }
}

impl IdentityHeap {
    pub(super) fn new(census: TitleViewCensus, title_records: u32) -> Option<Self> {
        let refused = |why: String| tracing::warn!(title_records, why, "pc identity heap: not made");
        let pool = HeapConfig::identity(title_records)
            .map(|mut config| {
                config.persistent_views = config.persistent_views.saturating_sub(STATIC_SLICES as u32 * STATIC_LEN);
                config
            })
            .and_then(|config| PcDescriptorHeap::with_tracker(config, crate::draw::native_view_tracker().clone()))
            .map(Arc::new)
            .map_err(|e| refused(e.to_string()))
            .ok()?;
        let host = host()?;
        let make = |count, flags| {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: VIEWS, NumDescriptors: count, Flags: flags, NodeMask: 0 };
            unsafe { host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&desc) }
                .map_err(|e| refused(e.to_string()))
                .ok()
        };
        let heap = make(PORTABLE_VIEWS, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?;
        let store_count = PORTABLE_VIEWS + ViewKind::ALL.len() as u32;
        let store = make(store_count, D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?;
        let (cpu, gpu, store_cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                heap.GetGPUDescriptorHandleForHeapStart().ptr,
                store.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(VIEWS) as usize,
            )
        };
        for (start, count) in [(cpu, PORTABLE_VIEWS), (store_cpu, store_count)] {
            fill_null_slots(VIEWS, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start }, step, count)
                .map_err(|e| refused(e.to_string()))
                .ok()?;
        }
        let record_dwords = material_record_dwords();
        let (record_buffer, card) = zeroed_words(host, "pc material records", record_dwords)?;
        let material_base = unsafe { record_buffer.GetGPUVirtualAddress() };
        if material_base == 0 || !material_base.is_multiple_of(256) {
            return None;
        }
        let records_shown = record_buffer.clone();
        let records = unsafe { PcMaterialRecords::over_card(card, material_base, record_dwords, Box::new(record_buffer)) };
        crate::pc_bindless::records::watch_usage(&records);
        let transient = pool.layout().transient.clone();
        let starts = transient.step_by(LIST_SLOTS as usize).filter(|start| pool.layout().transient.contains(&(start + LIST_SLOTS - 1)));
        let batches = Arc::new(SlotBatches { free: Mutex::new(starts.rev().collect()) });
        static NEXT_RAW_IDENTITY: AtomicU32 = AtomicU32::new(1);
        let raw_identity = NEXT_RAW_IDENTITY.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1)).ok()?;
        let raw_record_tags = pool.layout().persistent.clone().map(|_| AtomicU32::new(0)).collect();
        let raw_page_links = pool.layout().persistent.clone().map(|_| AtomicU64::new(0)).collect();
        let mut made = Self {
            heap,
            cpu,
            gpu,
            _store: store,
            store: store_cpu,
            step,
            title_records,
            census,
            book: MaterialBook::over(Arc::clone(&pool), Arc::clone(&records)),
            pool,
            batches,
            windows: OnceLock::new(),
            store_windows: OnceLock::new(),
            strides: SlotWords::new(host, "pc element strides by view heap slot")?,
            shifts: SlotWords::new(host, "pc raw view shifts by view heap slot")?,
            material_base,
            records,
            disagreements: AtomicU64::new(0),
            published: crate::pc_bindless::emit::PublishedViews::new(if crate::pc_bindless::native_emit() { title_records } else { 0 }),
            records_window: None,
            static_slices: Arc::default(),
            raw_identity,
            raw_record_tags,
            raw_page_links,
            pt_slot_meta: crate::pt::bindless_hit_scene_needed()
                .then(|| PtSlotMetaTable::new(host))
                .flatten()
                .map_or_else(OnceLock::new, OnceLock::from),
            pt_material_view: Mutex::new(None),
        };
        made.write_fixed_views();
        for kind in ViewKind::ALL {
            null_typed(kind, made.static_null(kind));
        }
        made.open_windows();
        if crate::pc_bindless::native_emit() {
            made.records_window = made.window_over(&records_shown, ViewKind::RawBuffer, 0, made.records.capacity_bytes());
        }
        if crate::perf_flags::pc_material_cut3() {
            watch::open(title_records);
        }
        if let Some(index) = census.index_of(census.null_constant) {
            null_of_kind(NULL_KIND_CBV, made.stored(index));
            made.copy_to(index, made.at(index));
        }
        tracing::info!(title_records, record_mib = made.records.capacity_bytes() >> 20, "pc identity heap: made");
        Some(made)
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn another(&self) -> Option<Self> {
        Self::new(self.census, self.title_records)
    }

    fn write_fixed_views(&self) {
        for entry in self.pool.nulls().entries() {
            null_typed(entry.kind, self.at(entry.slot));
        }
        for plane in self.pool.layout().planes.clone() {
            null_typed(ViewKind::Tex2DArray, self.at(plane));
        }
        self.strides.view(self.at(pc::PC_SLOT_GLOBAL_STRIDE_SRV));
        self.shifts.view(self.at(pc::PC_SLOT_GLOBAL_SHIFT_SRV));
        null_typed(ViewKind::RawBuffer, self.at(pc::PC_SLOT_GLOBAL_DIRECTORY_SRV));
        for marker in [pc::PC_SLOT_GLOBAL_FAULT_UAV, LOOP_REPORT_UAV, MESH_REPORT_UAV, NVAPI_OP98_MARKER_UAV] {
            null_typed(ViewKind::UavRawBuffer, self.at(marker));
        }
        debug_assert!(DEFAULT_BLOCK.contains(&INVALID_NULL_SRV) && DEFAULT_BLOCK.contains(&FALLBACK_SLOTS.start));
    }

    pub(crate) fn title_records(&self) -> u32 {
        self.title_records
    }

    pub(crate) fn material_va(&self, dword: u32) -> u64 {
        debug_assert!(dword < self.records.dwords() && dword.is_multiple_of(64));
        self.material_base + u64::from(dword) * 4
    }

    pub(crate) fn records(&self) -> &Arc<PcMaterialRecords> {
        &self.records
    }

    pub(crate) fn published(&self) -> &crate::pc_bindless::emit::PublishedViews {
        &self.published
    }

    pub(crate) fn pool(&self) -> &PcDescriptorHeap {
        &self.pool
    }

    pub(super) fn shared_pool(&self) -> Arc<PcDescriptorHeap> {
        Arc::clone(&self.pool)
    }

    pub(super) fn note_raw(&self, slot: u32, shift: u32) {
        self.shifts.set(slot, shift);
        self.strides.set(slot, 1);
    }

    pub(crate) fn records_place(&self, gpu: u64) -> Option<(Window, u32)> {
        let window = self.records_window?;
        let past = gpu.checked_sub(self.material_base).filter(|past| *past < window.bytes)?;
        Some((window, u32::try_from(past).ok()?))
    }

    pub(crate) fn book(&self) -> &Arc<MaterialBook> {
        &self.book
    }

    pub(crate) fn title_handle(&self, index: u32) -> u64 {
        self.census.heap_base + u64::from(index) * crate::pc_bindless::TITLE_RECORD_BYTES
    }

    pub(crate) fn gpu_handle(&self, slot: u32) -> u64 {
        self.gpu + u64::from(slot) * self.step as u64
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn hold_shared_locks(&self) -> impl Sized + '_ {
        let batches = self.batches.free.lock().unwrap_or_else(PoisonError::into_inner);
        (batches, self.book.hold_pages(), self.records.hold_space())
    }

    #[cfg(test)]
    pub(crate) fn disagreements(&self) -> u64 {
        self.disagreements.load(Ordering::Relaxed)
    }

    pub(crate) fn holds(&self, index: u32) -> bool {
        index < self.title_records
    }

    pub(super) fn at(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(slot < PORTABLE_VIEWS);
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + slot as usize * self.step }
    }

    pub(super) fn stored(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(self.holds(index));
        self.store_at(index)
    }

    fn store_at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.store + index as usize * self.step }
    }

    pub(crate) fn raw_identity(&self) -> u32 {
        self.raw_identity
    }

    pub(crate) fn census(&self) -> TitleViewCensus {
        self.census
    }

    pub(crate) fn shared_pool_arc(&self) -> Arc<PcDescriptorHeap> {
        self.shared_pool()
    }

    /// Allocates one persistent view for PT directly from the live persistent pool
    /// (strictly below the live pool limit, never assuming a hardcoded slot base or adjacency).
    pub(crate) fn alloc_pt_view(
        &self,
        kind: ViewKind,
        write: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
    ) -> Result<PcViewHandle, crate::pc_bindless::HeapError> {
        let mut mag = self.pool().magazine();
        let handle = self.pool().alloc_direct_published(&mut mag, kind, 0, |slot| {
            debug_assert!(slot < self.pool().layout().persistent.end);
            write(self.at(slot));
        })?;
        debug_assert!(handle.index() < self.pool().layout().persistent.end);
        Ok(handle)
    }

    /// Allocates a batch of persistent PT views, rolling back any partial allocations on failure.
    #[allow(dead_code)]
    pub(crate) fn alloc_pt_views<const N: usize>(
        &self,
        kinds: [ViewKind; N],
        mut write: impl FnMut(usize, D3D12_CPU_DESCRIPTOR_HANDLE),
    ) -> Result<[PcViewHandle; N], crate::pc_bindless::HeapError> {
        let mut mag = self.pool().magazine();
        let mut out: Vec<PcViewHandle> = Vec::with_capacity(N);
        for (i, kind) in kinds.into_iter().enumerate() {
            match self.pool().alloc_direct_published(&mut mag, kind, 0, |slot| {
                debug_assert!(slot < self.pool().layout().persistent.end);
                write(i, self.at(slot));
            }) {
                Ok(h) => out.push(h),
                Err(err) => {
                    for h in out {
                        let _ = self.pool().retire_direct_slot(h, crate::pc_bindless::QueueFences::NONE);
                    }
                    let _ = self.pool().reclaim(&crate::pc_bindless::QueueFences::NONE);
                    return Err(err);
                }
            }
        }
        Ok(out.try_into().expect("exact N views allocated"))
    }

    pub(crate) fn bind_pt_heap(&self, list: &crate::host::HostList) {
        list.hold(Box::new(self.pool().tracker().begin()));
        list.keep(&self.heap);
        unsafe {
            list.list().SetDescriptorHeaps(&[Some(self.heap.clone())]);
        }
        list.note_views_bound(None);
    }

    pub(crate) fn pt_slot_meta_gpu(&self) -> Option<u64> {
        self.pt_slot_meta.get().map(|table| table.gpu)
    }

    #[inline]
    pub(crate) fn has_pt_slot_meta(&self) -> bool {
        self.pt_slot_meta.get().is_some()
    }

    pub(crate) fn set_pt_slot_meta(&self, slot: u32, meta: crate::pt::PtSlotMeta) {
        if let Some(table) = self.pt_slot_meta.get() {
            table.set(slot, meta);
        }
    }

    /// Publishes or reuses a persistent `RawBuffer` SRV in the main Identity heap over the
    /// resolved title material table shadow (`*[0x75df140]`), updates its `PtSlotMeta` entry,
    /// keeps both backing buffers alive on `list`, and returns `(material_slot, meta_gpu, meta_count)`.
    pub(crate) fn read_pt_slot_meta(&self, slot: u32) -> Option<crate::pt::PtSlotMeta> {
        let table = self.pt_slot_meta.get()?;
        if slot >= table.count {
            return None;
        }
        let base = (slot as usize) * 3;
        unsafe {
            let word0 = table.card.add(base).read_volatile();
            let raw_bias = table.card.add(base + 1).read_volatile();
            let byte_length = table.card.add(base + 2).read_volatile();
            Some(crate::pt::PtSlotMeta { word0, raw_bias, byte_length })
        }
    }

    pub(crate) fn bind_pt_slot_meta(&self, list: &crate::host::HostList) -> Option<(u64, u32)> {
        let table = self.pt_slot_meta.get()?;
        list.keep(&table.buffer);
        Some((table.gpu, table.count))
    }

    pub(crate) fn ensure_pt_material_view(
        &self,
        list: &crate::host::HostList,
        shadow: &Arc<crate::shadow::Shadow>,
        title_va: u64,
        byte_len: u64,
    ) -> Option<(u32, u64, u32)> {
        static LOGGED_PT_MAT_LEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let table = self.pt_slot_meta.get()?;
        let offset = shadow.buffer_offset(title_va);
        let raw_bias = (offset % 16) as u32;
        let start = offset.checked_sub(u64::from(raw_bias))?;
        let shadow_left = shadow.left(title_va);
        let avail = shadow_left.min(byte_len).min(PT_MATERIAL_RAW_MAX);
        let len = (avail & !3).min(u64::from(u32::MAX - raw_bias));
        if len < 4 {
            return None;
        }
        let total = len + u64::from(raw_bias);
        let buf_raw = shadow.buffer.as_raw();

        let slot = {
            let mut guard = self.pt_material_view.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(ref cur) = *guard
                && cur.resource.as_raw() == buf_raw
                && cur.start == start
                && cur.bytes == total
                && cur.raw_bias == raw_bias
            {
                cur.handle.index()
            } else {
                let handle = self
                    .alloc_pt_view(ViewKind::RawBuffer, |cpu| {
                        write_raw_srv_at(cpu, &shadow.buffer, start, total);
                    })
                    .ok()?;
                let idx = handle.index();
                table.set(
                    idx,
                    crate::pt::PtSlotMeta::new(
                        crate::pt::scene::PT_SLOT_KIND_RAW_BUFFER,
                        true,
                        (self.raw_identity & 0xFFFF) as u16,
                        raw_bias,
                        len as u32,
                    ),
                );
                if !LOGGED_PT_MAT_LEN.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        slot = idx,
                        mat_len = len,
                        shadow_left,
                        raw_bias,
                        cap = PT_MATERIAL_RAW_MAX,
                        "PT material table bound in Identity heap"
                    );
                }
                let prev = guard.replace(PtMaterialBinding {
                    handle,
                    resource: shadow.buffer.clone(),
                    start,
                    bytes: total,
                    raw_bias,
                    pool: self.shared_pool(),
                });
                if let Some(old) = prev {
                    table.set(old.handle.index(), crate::pt::PtSlotMeta::invalid());
                    drop(old);
                }
                idx
            }
        };
        list.keep(&shadow.buffer);
        if let Some(lease) = shadow.direct() {
            list.hold(Box::new(Arc::clone(lease)));
        }
        list.keep(&table.buffer);
        Some((slot, table.gpu, table.count))
    }

    pub(crate) fn alloc_static_slice(&self) -> Option<StaticSlice> {
        if self.title_records > STATIC_START {
            return None;
        }
        for (at, word) in self.static_slices.0.iter().enumerate() {
            let mut taken = word.load(Ordering::Relaxed);
            while taken != u64::MAX {
                let bit = (!taken).trailing_zeros();
                match word.compare_exchange_weak(taken, taken | (1 << bit), Ordering::Acquire, Ordering::Relaxed) {
                    Ok(_) => return Some(StaticSlice { pool: Arc::clone(&self.static_slices), index: at * 64 + bit as usize }),
                    Err(now) => taken = now,
                }
            }
        }
        None
    }

    fn static_null(&self, kind: ViewKind) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.store_at(PORTABLE_VIEWS + kind as u32)
    }

    pub(super) fn copy_to_static(&self, dst: u32, index: Option<u32>, kind: ViewKind) -> bool {
        let Some(host) = host() else { return false };
        let source = index.map_or_else(|| self.static_null(kind), |at| self.stored(at));
        unsafe { host.device.CopyDescriptorsSimple(1, self.at(dst), source, VIEWS) };
        true
    }

    #[cold]
    fn lose_static(&self, why: StaticLoss, dst: u32, kind: ViewKind) -> bool {
        STATIC_LOST[why as usize].fetch_add(1, Ordering::Relaxed);
        self.copy_to_static(dst, None, kind)
    }

    pub(crate) fn copy_raw_to_static(&self, dst: u32, index: u32) -> Option<()> {
        if self.holds(index) || index >= PORTABLE_VIEWS {
            return None;
        }
        self.copy_stored(index, dst);
        Some(())
    }

    fn copy_stored(&self, source: u32, dest: u32) {
        let Some(host) = host() else { return };
        unsafe { host.device.CopyDescriptorsSimple(1, self.at(dest), self.store_at(source), VIEWS) };
    }

    pub(super) fn publish_raw_srv(&self, index: u32, buffer: &ID3D12Resource, start: u64, bytes: u64) {
        write_raw_srv_at(self.store_at(index), buffer, start, bytes);
        self.copy_stored(index, index);
    }

    pub(crate) fn is_raw_srv(view: &View) -> bool {
        view.is_buffer() && pc_view_kind(view) == Some(ViewKind::RawBuffer)
    }

    /// Materialize a legacy view directly into a list-owned static table.
    pub(crate) fn make_static_view(
        &self, list: &crate::host::HostList, slots: &mut ListSlots, dst: u32,
        kind: ViewKind, view: &View, copy: Option<&crate::shadow::Shadow>, raw_bounds: Option<[u32; 2]>,
    ) -> bool {
        if raw_bounds.is_some_and(|[_, length]| !Self::is_raw_srv(view) || view_bytes(view) != length) {
            return self.lose_static(StaticLoss::Bounds, dst, kind);
        }
        let at = self.at(dst);
        let (made, lease) = crate::directslab::capture_view_lease(|| match copy {
            Some(copy) => make_over(view, copy, at, list, slots),
            None => make(view, at),
        });
        let Some((held, bias)) = made else { return self.lose_static(StaticLoss::Unmade, dst, kind) };
        if raw_bounds.is_some_and(|[packed_bias, _]| packed_bias != bias) {
            return self.lose_static(StaticLoss::Bias, dst, kind);
        }
        if let Some(held) = &held {
            list.keep(held);
        }
        if let Some(lease) = lease {
            list.hold(Box::new(lease));
        }
        true
    }

    fn copy_to(&self, index: u32, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let Some(host) = host() else { return };
        unsafe { host.device.CopyDescriptorsSimple(1, at, self.stored(index), VIEWS) };
    }

    pub(super) fn publish(&self, index: u32, legacy: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let _changing = watch::changing_record(index);
        self.copy_to(index, legacy);
        self.copy_to(index, self.at(index));
    }

    pub(super) fn set_stride(&self, index: u32, word: u32) {
        if self.holds(index) && self.strides.get(index) != word {
            let _changing = watch::changing_record(index);
            self.strides.set(index, word);
            self.published.altered(index);
        }
    }

    pub(super) fn set_shift(&self, index: u32, shift: u32) {
        if self.holds(index) && self.shifts.get(index) != shift {
            let _changing = watch::changing_record(index);
            self.shifts.set(index, shift);
            self.published.altered(index);
        }
    }

    pub(crate) fn stride_word(&self, slot: u32) -> u32 {
        self.strides.get(slot)
    }

    pub(crate) fn shift(&self, slot: u32) -> u32 {
        self.shifts.get(slot)
    }

    /// The shift and stride words shaders read for `slot` now, from the mapped tables themselves.
    pub(crate) fn mapped_side_words(&self, slot: u32) -> Option<[u32; 2]> {
        Some([self.shifts.mapped(slot)?, self.strides.mapped(slot)?])
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn test_flip_mapped_side_word(&self, slot: u32, side: usize) {
        [&self.shifts, &self.strides][side].test_flip_mapped(slot);
    }

    pub(super) fn verify(&self, index: u32, handle: u64) {
        if self.census.agrees(handle, index) {
            return;
        }
        if self.disagreements.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                index,
                index_base = format_args!("{:#x}", self.census.index_base),
                "pc identity heap: the title counts this view at another index"
            );
        }
    }

    pub(crate) fn transient(
        &self,
        list: &crate::host::HostList,
        slots: &mut ListSlots,
        view: &View,
        copy: Option<&crate::shadow::Shadow>,
    ) -> Option<PcView> {
        let kind = pc_view_kind(view)?;
        let facts = [view_bytes(view), view_stride(view).unwrap_or(0), view_kind(view)];
        let make = |at, slots: &mut ListSlots| match copy {
            Some(copy) => make_over(view, copy, at, list, slots),
            None => make(view, at),
        };
        self.transient_by(list, slots, facts, kind == ViewKind::RawBuffer, make, |at| null_for(view, at))
    }

    /// [`Self::transient`] of a texture's view, also one without a description (the texture's
    /// own), which names no [`ViewKind`]: for a pass of the layer's own, which knows what it is.
    pub(crate) fn transient_texture(&self, list: &crate::host::HostList, slots: &mut ListSlots, view: &View) -> Option<PcView> {
        self.transient_by(list, slots, [0; 3], false, |at, _| make(view, at), |at| null_for(view, at))
    }

    pub(crate) fn transient_placed(
        &self,
        list: &crate::host::HostList,
        slots: &mut ListSlots,
        view: PlacedSrv,
        copy: &crate::shadow::Shadow,
    ) -> Option<PcView> {
        let elements = view.elements();
        let bytes = u32::try_from(view.range().1).unwrap_or(u32::MAX);
        let facts = [bytes, view_stride_elements(elements), view_kind_elements(elements)];
        let make = |at, slots: &mut ListSlots| make_words_over(view.extent(), false, view.words, copy, at, list, slots);
        let (stride, raw, format) = elements;
        self.transient_by(list, slots, facts, raw || stride > 0 || format == 0, make, |at| null_for(&view.view(), at))
    }

    fn transient_by(
        &self,
        list: &crate::host::HostList,
        slots: &mut ListSlots,
        [byte_length, stride, kind]: [u32; 3],
        raw_srv: bool,
        make: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE, &mut ListSlots) -> Option<(Kept, u32)>,
        null: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
    ) -> Option<PcView> {
        let id = self.list_slot(list, slots)?;
        let at = if raw_srv { self.store_at(id) } else { self.at(id) };
        let (kept, lease) = crate::directslab::capture_view_lease(|| make(at, slots));
        if kept.is_none() {
            null(at);
        }
        if raw_srv {
            self.copy_stored(id, id);
        }
        let (held, raw_bias) = kept.unwrap_or_default();
        let word = stride | kind;
        self.note_words(slots, id, raw_bias, word);
        Some(PcView { id, raw_bias, byte_length, stride, word, view: None, held, lease })
    }

    fn note_words(&self, slots: &mut ListSlots, id: u32, shift: u32, stride: u32) {
        let unread = slots.unread_words;
        slots.words_skipped += u64::from((unread & (SIDE_SHIFT | SIDE_STRIDE)).count_ones());
        self.write_words(slots, id, shift, stride, !unread);
    }

    #[cfg(all(test, feature = "runtime-shader-compiler"))]
    pub(crate) fn side_words(&self, id: u32) -> [u32; 2] {
        [&self.shifts, &self.strides].map(|words| words.held[id as usize].load(Ordering::Acquire))
    }

    pub(crate) fn write_words(&self, slots: &mut ListSlots, id: u32, shift: u32, stride: u32, which: u8) {
        for (side, words, word) in [(SIDE_SHIFT, &self.shifts, shift), (SIDE_STRIDE, &self.strides, stride)] {
            if which & side != 0 {
                words.set(id, word);
                slots.words_written += 1;
            }
        }
    }

    pub(crate) fn transient_raw(
        &self,
        list: &crate::host::HostList,
        slots: &mut ListSlots,
        (buffer, offset, generation): (&ID3D12Resource, u64, Option<u64>),
        bytes: u32,
        writes: bool,
    ) -> Option<PcView> {
        let raw_bias = (offset % 16) as u32;
        let id = self.list_slot(list, slots)?;
        let (start, length) = (offset - u64::from(raw_bias), u64::from(bytes) + u64::from(raw_bias));
        if writes {
            slots.keep(list, buffer);
            write_raw_uav_at(self.at(id), buffer, start, length);
        } else {
            slots.srv(list, self.store_at(id), buffer, generation, start, length);
            self.copy_stored(id, id);
        }
        self.note_words(slots, id, raw_bias, 1);
        Some(PcView { id, raw_bias, byte_length: bytes, stride: 1, word: 1, view: None, held: None, lease: None })
    }

    pub(crate) fn transient_structure(&self, list: &crate::host::HostList, slots: &mut ListSlots, gpu: u64) -> Option<u32> {
        let id = self.list_slot(list, slots)?;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: gpu },
            },
        };
        unsafe { host()?.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), self.at(id)) };
        Some(id)
    }

    pub(crate) fn window_at(offset: u64) -> (usize, u32) {
        ((offset / WINDOW_STEP) as usize, (offset % WINDOW_STEP) as u32)
    }

    pub(crate) fn open_windows(&self) {
        if self.windows.get().is_none()
            && let Some(fed) = crate::heapfeed::fed_copy()
        {
            let over = |kind| {
                window_spans(fed.resource_width()).map(|(start, bytes)| self.window_over(&fed.buffer, kind, start, bytes)).collect()
            };
            if crate::pc_bindless::native_emit() && fed.host_shape().1.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
                self.store_windows.get_or_init(|| over(ViewKind::UavRawBuffer));
            }
            self.windows.get_or_init(|| over(ViewKind::RawBuffer));
        }
    }

    fn window_over(&self, buffer: &ID3D12Resource, kind: ViewKind, start: u64, bytes: u64) -> Option<Window> {
        let made = self.pool.create_resource().and_then(|resource| {
            self.pool.magazine().alloc(kind, 0, ResourceDeps::of(resource), |slot| {
                if kind.is_uav() {
                    write_raw_uav_at(self.at(slot), buffer, start, bytes);
                } else {
                    self.publish_raw_srv(slot, buffer, start, bytes);
                }
            })
        });
        let handle = made.map_err(|error| tracing::warn!(%error, start, "pc identity heap: no raw window")).ok()?;
        Some(Window { handle, bytes })
    }

    #[inline]
    pub(crate) fn fed_window(&self, at: usize) -> Option<Window> {
        *self.windows.get()?.get(at)?
    }

    #[inline]
    pub(crate) fn store_window(&self, at: usize) -> Option<Window> {
        *self.store_windows.get()?.get(at)?
    }

    fn list_slot(&self, list: &crate::host::HostList, slots: &mut ListSlots) -> Option<u32> {
        if slots.next == slots.end {
            let start = self.batches.free.lock().unwrap_or_else(PoisonError::into_inner).pop();
            let Some(start) = start else {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!("pc identity heap: every slot for lists' own views is in use"));
                return None;
            };
            list.hold(Box::new(SlotBatch { home: Arc::clone(&self.batches), start }));
            slots.next = start;
            slots.end = start + LIST_SLOTS;
        }
        slots.next += 1;
        Some(slots.next - 1)
    }
}

impl HostHeap {
    pub(in crate::descriptor) fn attach_identity(&mut self, start: u64) {
        if self.sampler || !crate::pc_bindless::identity_mode() {
            return;
        }
        let Some((census, title_records)) = crate::pc_bindless::title_census().filter(|(c, _)| c.heap_base == start)
        else {
            return;
        };
        if title_records > self.count {
            tracing::warn!(title_records, mirrored = self.count, "pc identity heap: not every title record is mirrored");
            return;
        }
        self.identity = IdentityHeap::new(census, title_records).map(Box::new);
    }

    pub(crate) fn identity(&self) -> Option<&IdentityHeap> {
        self.identity.as_deref()
    }

    pub(super) fn title_cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        match &self.identity {
            Some(pc) if pc.holds(index) => pc.stored(index),
            _ => self.cpu(index),
        }
    }

    pub(super) fn publish_title(&self, index: u32) {
        if let Some(pc) = &self.identity
            && pc.holds(index)
        {
            pc.publish(index, self.cpu(index));
        }
    }

    pub(in crate::descriptor) fn record_pt_slot_meta(&self, host: &crate::host::Host) {
        let Some(pc) = &self.identity else { return };
        if pc.has_pt_slot_meta() {
            return;
        }
        let Some(table) = PtSlotMetaTable::new(host) else { return };
        if pc.pt_slot_meta.set(table).is_err() {
            return;
        }
        self.finish_slots_being_made();
        for index in 0..pc.title_records() {
            self.note_made_pt_slot(index);
        }
    }

    #[inline]
    pub(super) fn note_pt_slot_meta(
        &self,
        index: u32,
        view: Option<&View>,
        shift: u32,
        host_bytes: Option<u32>,
        is_structure: bool,
    ) {
        const R32_UINT: u32 = 42;
        const R16_UINT: u32 = 57;
        let Some(pc) = &self.identity else { return };
        if !pc.has_pt_slot_meta() || !pc.holds(index) {
            return;
        }
        let meta = match view {
            Some(View::Constant(..)) => crate::pt::PtSlotMeta::invalid(),
            Some(v) if !is_structure => {
                if v.is_buffer() {
                    let bytes = host_bytes.unwrap_or_else(|| view_bytes(v));
                    let typed = super::typed_buffer_stride(v);
                    let kind = if bytes == 0 {
                        crate::pt::scene::PT_SLOT_KIND_INVALID
                    } else {
                        match typed {
                            None => crate::pt::scene::PT_SLOT_KIND_RAW_BUFFER,
                            Some(_) if matches!(super::view_elements(v), Some((_, _, R16_UINT | R32_UINT))) => {
                                crate::pt::scene::PT_SLOT_KIND_TYPED_UINT
                            }
                            Some(_) => crate::pt::scene::PT_SLOT_KIND_INVALID,
                        }
                    };
                    crate::pt::PtSlotMeta::new(
                        kind,
                        kind != crate::pt::scene::PT_SLOT_KIND_INVALID,
                        (pc.raw_identity() & 0xFFFF) as u16,
                        typed.unwrap_or(shift),
                        bytes,
                    )
                } else {
                    crate::pt::PtSlotMeta::new(
                        crate::pt::scene::PT_SLOT_KIND_TEX2D,
                        true,
                        (pc.raw_identity() & 0xFFFF) as u16,
                        0,
                        0,
                    )
                }
            }
            _ => crate::pt::PtSlotMeta::invalid(),
        };
        pc.set_pt_slot_meta(index, meta);
    }

    pub(crate) fn title_pc_view(&self, index: u32, record: u64, read: &mut RecordRead<'_>) -> Option<PcView> {
        let pc = self.identity().filter(|pc| pc.holds(index))?;
        let (mirrored, view) = self.mirror_with_key(index, pc.title_handle(index), read);
        if mirrored != record {
            return None;
        }
        let (raw_bias, byte_length, stride) = match &view {
            Some(view) if view.is_buffer() => {
                let raw_bias = pc.shift(index);
                if !self.shows_record(index, record) {
                    return None;
                }
                (raw_bias, view_bytes(view), view_stride(view).unwrap_or(0))
            }
            _ => (0, 0, 0),
        };
        Some(PcView { id: index, raw_bias, byte_length, stride, word: 0, view, held: None, lease: None })
    }
}

#[cfg(test)]
pub(crate) fn title_view(handle: u64) -> Option<View> {
    let [tag, entry, generation] = super::super::read_record::<3>(handle);
    (tag == VIEW_TAG).then(|| view_at(entry, generation)).flatten()
}

/// The bytes `view` reads and its element's: what a draw is told of a view of the list's own.
pub(crate) fn view_extent(view: &View) -> [u32; 2] {
    [view_bytes(view), view_stride(view).unwrap_or(0)]
}

pub(super) fn view_bytes_of(view: &View) -> u32 {
    view_bytes(view)
}

fn view_bytes(view: &View) -> u32 {
    buffer_range(view).map_or(0, |(_, bytes)| u32::try_from(bytes).unwrap_or(u32::MAX))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TitleCbv {
    va: u64,
    bytes: u32,
    exact: bool,
}

impl TitleCbv {
    pub(crate) fn new(va: u64, bytes: u32) -> Option<Self> {
        (va != 0 && (1..=pc::PC_CBV_MAX_BYTES).contains(&bytes)
            && va.checked_add(u64::from(bytes.next_multiple_of(16))).is_some())
            .then_some(Self { va, bytes, exact: false })
    }

    /// A promoted root has no descriptor bounds. Copy only the bytes the
    /// producer actually supplied and zero any remainder of the final row.
    pub(crate) fn for_bank(mut self, promoted: bool) -> Self {
        self.exact = promoted;
        self
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "no title draw states its blocks yet"))]
    pub(crate) fn material_block(va: u64, bytes: u16) -> Option<Self> {
        Self::new(va, u32::from(bytes))
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "no title draw states its blocks yet"))]
    pub(crate) fn effect_words(va: u64, dwords: u8) -> Option<Self> {
        Self::new(va, u32::from(dwords) * 4)
    }

    pub(crate) fn va(self) -> u64 {
        self.va
    }

    pub(crate) fn bytes(self) -> u32 {
        if self.exact { self.bytes } else { self.bytes.next_multiple_of(16) }
    }

    pub(crate) fn view_bytes(self) -> u32 {
        self.bytes().next_multiple_of(pc::PC_CBV_ALIGNMENT_BYTES)
    }
}

fn typed_format(component: pc::PcComponentType) -> DXGI_FORMAT {
    match component {
        pc::PcComponentType::U32 => DXGI_FORMAT_R32_UINT,
        pc::PcComponentType::I32 => DXGI_FORMAT_R32_SINT,
        _ => DXGI_FORMAT_R32_FLOAT,
    }
}

fn null_typed(kind: ViewKind, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let raw = matches!(kind, ViewKind::RawBuffer | ViewKind::UavRawBuffer);
    let structured = matches!(kind, ViewKind::StructuredBuffer | ViewKind::UavStructuredBuffer);
    let format = match () {
        () if raw => DXGI_FORMAT_R32_TYPELESS,
        () if structured => DXGI_FORMAT_UNKNOWN,
        () => typed_format(kind.component()),
    };
    let stride = if structured { 4 } else { 0 };
    let null = if kind.is_uav() {
        let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: format, ..Default::default() };
        match kind.shape() {
            ViewShape::Tex1D => desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D,
            ViewShape::Tex1DArray => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { ArraySize: 1, ..Default::default() };
            }
            ViewShape::Tex2DArray => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: 1, ..Default::default() };
            }
            ViewShape::Tex3D => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_UAV { WSize: u32::MAX, ..Default::default() };
            }
            ViewShape::Buffer => {
                desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                    NumElements: 1,
                    StructureByteStride: stride,
                    Flags: if raw { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
                    ..Default::default()
                };
            }
            _ => desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        }
        NullDesc::Unordered(desc)
    } else {
        let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        match kind.shape() {
            ViewShape::Tex1D => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                desc.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() };
            }
            ViewShape::Tex1DArray => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() };
            }
            ViewShape::Tex2D => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                desc.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() };
            }
            ViewShape::Tex2DArray => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() };
            }
            ViewShape::Tex2DMS => desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS,
            ViewShape::Tex2DMSArray => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
                desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { ArraySize: 1, ..Default::default() };
            }
            ViewShape::Tex3D => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                desc.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() };
            }
            ViewShape::TexCube => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                desc.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() };
            }
            ViewShape::TexCubeArray => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                desc.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: 1, ..Default::default() };
            }
            ViewShape::Buffer => {
                desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                    NumElements: 1,
                    StructureByteStride: stride,
                    Flags: if raw { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                    ..Default::default()
                };
            }
            ViewShape::AccelerationStructure => {
                desc.Format = DXGI_FORMAT_UNKNOWN;
                desc.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
                desc.Anonymous.RaytracingAccelerationStructure =
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: 0 };
            }
        }
        NullDesc::Shader(desc)
    };
    write_null(&null, at);
}

pub(super) fn pc_view_kind(view: &View) -> Option<ViewKind> {
    use pc::{PcComponentType as C, PcResourceShape as S, PcTypedView, PcViewKind as K};
    if super::super::structure_address(view).is_some() {
        return None;
    }
    let uav = match view {
        View::Constant(..) => return Some(ViewKind::RawBuffer),
        View::Sampler(_) | View::ConsoleSampler(_) => return None,
        View::Shader(..) | View::Placed(false, ..) => false,
        View::Unordered(..) | View::Placed(true, ..) => true,
    };
    let component = |integer: u32| match integer {
        0 => C::None,
        larp_shader::emit::VIEW_INTEGER => C::U32,
        _ => C::I32,
    };
    if let Some(elements) = view_elements(view) {
        let (stride, raw, format) = elements;
        if stride > 0 || raw || format == 0 {
            return Some(if uav { ViewKind::UavRawBuffer } else { ViewKind::RawBuffer });
        }
        let class = if uav { K::TypedUav } else { K::TypedSrv };
        return ViewKind::from_abi(PcTypedView::new(class, S::BufferTyped), component(view_kind_elements(elements)));
    }
    let (dimension, format) = match view {
        View::Shader(_, desc) | View::Unordered(_, _, desc) => desc.as_ref().map(|d| (d[1], d[0]))?,
        View::Placed(_, resource, desc) => (desc[1], if desc[0] == 0 { resource[8] } else { desc[0] }),
        _ => return None,
    };
    let shape = match (dimension, uav) {
        (2, false) => S::Texture1D,
        (3, false) => S::Texture1DArray,
        (4, _) => S::Texture2D,
        (5, _) => S::Texture2DArray,
        (6, false) => S::Texture2DMS,
        (7, false) => S::Texture2DMSArray,
        (8, _) => S::Texture3D,
        (9, false) => S::TextureCube,
        (10, false) => S::TextureCubeArray,
        (2, true) => S::Texture1D,
        (3, true) => S::Texture1DArray,
        _ => return None,
    };
    let class = if uav { K::TextureUav } else { K::TextureSrv };
    let view = PcTypedView::new(class, shape);
    ViewKind::from_abi(view, component(view_kind_elements((0, false, format)))).or_else(|| ViewKind::from_abi(view, C::None))
}

#[test]
fn raw_store_ways_give_way_in_turn_and_never_the_last_used() {
    let mut tree = 0;
    let filled: Vec<_> = (0..RAW_WAYS).map(|_| {
        let way = oldest_way(tree);
        tree = way_after(tree, way);
        way
    }).collect();
    assert!((0..RAW_WAYS).all(|way| filled.contains(&way)), "{filled:?}");
    for tree in 0..8 {
        for way in 0..RAW_WAYS {
            assert_ne!(oldest_way(way_after(tree, way)), way);
        }
    }
}

#[cfg(test)]
mod record_size_tests {
    use super::*;

    #[test]
    fn the_record_buffer_holds_128_mib_with_native_emit_and_follows_the_switch() {
        let mib = |raw, native| u64::from(record_dwords_for(raw, native)) * 4 >> 20;
        for unset in [None, Some(""), Some("x"), Some("-1"), Some("64.5")] {
            assert_eq!((mib(unset, true), mib(unset, false)), (128, 64), "{unset:?}");
        }
        for (raw, want) in [("16", 16), (" 48 ", 48), ("128", 128), ("256", 256), ("0", 16), ("15", 16), ("257", 256), ("4294967295", 256)] {
            assert_eq!((mib(Some(raw), true), mib(Some(raw), false)), (want, want), "{raw}");
        }
    }
}
