//! Standing PC-memory slabs for small (< 1 MiB) mirrored title buffer copies
//! (`LARP_COPY_SLABS`, on by default) and single-maker deduplication
//! (`LARP_ONE_MAKER`, on by default) in `crate::shadow::lookup`.
//!
//! - **Standing slabs:** Pre-places and maps 64 KiB..960 KiB buffers in 4 MiB
//!   Write-Back L0 custom heaps on a background worker (`larp-copy-slabs`),
//!   avoiding 100-420 ms frame-thread kernel `CreateCommittedResource` stalls.
//!   Returned pieces wait until every external COM reference is gone and every
//!   in-flight GPU submission finishes (`crate::host::retire`), and are then
//!   zeroed before reuse so unwritten reads see zeros just like committed
//!   buffers.
//! - **One maker:** Prevents 2-8 recording threads from racing to allocate
//!   identical host copies for the same newly touched title buffer
//!   simultaneously, with a TLS re-entrancy guard and 200 ms timeout.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

const STEP: u64 = 64 << 10;
/// Size classes 1..=15 (64 KiB to 960 KiB), index = class - 1.
const CLASSES: usize = 15;
/// Target bytes per standing PC slab heap.
const HEAP_TARGET: u64 = 4 << 20;

fn class_of(size: u64) -> Option<usize> {
    if size == 0 || !size.is_multiple_of(STEP) {
        return None;
    }
    let c = (size / STEP) as usize;
    (1..=CLASSES).contains(&c).then_some(c - 1)
}

fn class_bytes(i: usize) -> u64 {
    (i as u64 + 1) * STEP
}

fn pieces_per_heap(i: usize) -> u64 {
    (HEAP_TARGET / class_bytes(i)).max(4)
}

// ------------------------------------------------------------ switches

/// `LARP_COPY_SLABS` (on by default; `0`/`off`/`false`/`no` disables).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_COPY_SLABS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            bound_mb = bound() >> 20,
            "copy slabs: standing PC heaps for small (<1 MiB) mirrored buffer copies (LARP_COPY_SLABS)"
        );
        on
    })
}

fn bound() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("LARP_COPY_SLABS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
            .clamp(16, 4096)
            << 20
    })
}

/// `LARP_ONE_MAKER` (on by default; `0`/`off`/`false`/`no` disables).
pub(crate) fn one_maker_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_ONE_MAKER").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "one maker: deduplicate concurrent host copy creation in shadow::lookup (LARP_ONE_MAKER)"
        );
        on
    })
}

// ------------------------------------------------------------ standing PC slabs

struct Piece {
    resource: ID3D12Resource,
    data: *mut u8,
    heap: usize,
    /// Stamped by the worker when this piece enters the zeroed free stock.
    free_since: Instant,
}
// SAFETY: D3D12 resources are free-threaded; `data` is a persistent CPU mapping
// of `resource` that remains valid for its lifetime.
unsafe impl Send for Piece {}

struct SlabHeap {
    _heap: ID3D12Heap,
    /// Successfully placed and mapped pieces (creation may stop partway).
    pieces: usize,
}

struct Class {
    /// An index is reused only after all pieces at that index are destroyed.
    heaps: Vec<Option<SlabHeap>>,
    free: Vec<Piece>,
    dirty: Vec<Piece>,
    parked: Vec<Piece>,
}

struct Slabs {
    classes: Vec<Mutex<Class>>,
    bytes: AtomicU64,
    heaps_released: AtomicU64,
    wake: Condvar,
    wake_lock: Mutex<bool>,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Slabs {}
// SAFETY: as above.
unsafe impl Sync for Slabs {}

static SLABS: OnceLock<Option<Slabs>> = OnceLock::new();

fn slabs() -> Option<&'static Slabs> {
    if !on() {
        return None;
    }
    SLABS.get_or_init(|| {
        // Require a live D3D12 host before spawning the background worker.
        let _host = crate::host::host()?;
        let s = Slabs {
            classes: (0..CLASSES)
                .map(|_| Mutex::new(Class { heaps: Vec::new(), free: Vec::new(), dirty: Vec::new(), parked: Vec::new() }))
                .collect(),
            bytes: AtomicU64::new(0),
            heaps_released: AtomicU64::new(0),
            wake: Condvar::new(),
            wake_lock: Mutex::new(false),
        };
        let spawned = std::thread::Builder::new().name("larp-copy-slabs".into()).spawn(worker);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "LARP_COPY_SLABS: failed to spawn worker; staying off");
            return None;
        }
        Some(s)
    })
    .as_ref()
}

fn nudge(s: &Slabs) {
    *s.wake_lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
    s.wake.notify_one();
}

fn make_heap(s: &Slabs, i: usize) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let piece = class_bytes(i);
    let n = pieces_per_heap(i);
    let size = piece * n;
    if s.bytes.load(Relaxed) + size > bound() {
        return false;
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), size, "LARP_COPY_SLABS: standing heap creation failed (said once)");
        });
        return false;
    };
    crate::host::name(&heap, || format!("copy slabs, class {} KiB", piece >> 10));
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    let mut pieces = Vec::with_capacity(n as usize);
    let now = Instant::now();
    for k in 0..n {
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: piece,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: placed in a disjoint 64 KiB-aligned slice of our standing heap.
        let placed = unsafe {
            host.device
                .CreatePlacedResource(&heap, k * piece, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
        };
        let Some(r) = placed.ok().and(r) else { break };
        let mut data = std::ptr::null_mut();
        // SAFETY: live write-back buffer mapped persistently for the run.
        if unsafe { r.Map(0, None, Some(&mut data)) }.is_err() {
            break;
        }
        pieces.push(Piece { resource: r, data: data.cast(), heap: 0, free_since: now });
    }
    if pieces.is_empty() {
        return false;
    }
    let mut class = s.classes[i].lock().unwrap_or_else(|e| e.into_inner());
    let index = class.heaps.iter().position(Option::is_none).unwrap_or(class.heaps.len());
    let heap = Some(SlabHeap { _heap: heap, pieces: pieces.len() });
    if index == class.heaps.len() {
        class.heaps.push(heap);
    } else {
        class.heaps[index] = heap;
    }
    let now = Instant::now();
    for p in &mut pieces {
        p.heap = index;
        p.free_since = now;
    }
    s.bytes.fetch_add(size, Relaxed);
    class.free.extend(pieces);
    true
}

/// A heap is fully idle only if every mapped piece is in the zeroed
/// free list. The last piece to enter it starts the heap's idle hold.
fn surplus_heaps(
    pieces_by_heap: impl Iterator<Item = usize>,
    free_pieces: impl Iterator<Item = (usize, Instant)>,
    minimum_stock: usize,
    now: Instant,
    ttl: Duration,
) -> Vec<usize> {
    let mut heaps_left = 0;
    let mut stock: Vec<_> = pieces_by_heap
        .map(|total| {
            heaps_left += usize::from(total > 0);
            (total, 0, None)
        })
        .collect();
    if heaps_left <= 1 {
        return Vec::new();
    }
    let mut free_stock = 0;
    for (heap, since) in free_pieces {
        let (_, free, empty_since) = &mut stock[heap];
        *free += 1;
        *empty_since = (*empty_since).max(Some(since));
        free_stock += 1;
    }
    let mut released = Vec::new();
    for (index, (total, free, empty_since)) in stock.into_iter().enumerate() {
        if heaps_left <= 1 {
            break;
        }
        if total == free
            && free_stock - free >= minimum_stock
            && empty_since.is_some_and(|since| now.saturating_duration_since(since) >= ttl)
        {
            released.push(index);
            free_stock -= free;
            heaps_left -= 1;
        }
    }
    released
}

fn trim_idle(s: &Slabs, now: Instant) {
    let ttl = crate::heaps::idle_pool_ttl();
    for (i, class) in s.classes.iter().enumerate() {
        let n = pieces_per_heap(i);
        let (pieces, heaps) = {
            let mut class = class.lock().unwrap_or_else(|e| e.into_inner());
            if class.heaps.iter().flatten().take(2).count() < 2 {
                continue;
            }
            let mut ids = surplus_heaps(
                class.heaps.iter().map(|heap| heap.as_ref().map_or(0, |heap| heap.pieces)),
                class.free.iter().map(|p| (p.heap, p.free_since)),
                2 * (n as usize / 4 + 1),
                now,
                ttl,
            );
            if ids.is_empty() {
                continue;
            }
            // A free piece normally has only our resource reference.
            // Keep the heap if a violated reference invariant is detected.
            let mut referenced = BTreeSet::new();
            for p in &class.free {
                if ids.binary_search(&p.heap).is_ok() && crate::host::references(&p.resource) != 1 {
                    referenced.insert(p.heap);
                }
            }
            ids.retain(|id| !referenced.contains(id));
            if ids.is_empty() {
                continue;
            }
            let pieces: Vec<_> = class.free.extract_if(.., |p| ids.binary_search(&p.heap).is_ok()).collect();
            let heaps: Vec<_> = ids.into_iter().filter_map(|id| class.heaps[id].take()).collect();
            (pieces, heaps)
        };
        let count = heaps.len() as u64;
        // Free placed resources before their heaps, outside the queue lock.
        drop(pieces);
        drop(heaps);
        s.bytes.fetch_sub(count * n * class_bytes(i), Relaxed);
        s.heaps_released.fetch_add(count, Relaxed);
    }
}

/// Heap count, committed and limit bytes, pieces in use or pending reuse,
/// and heap releases since startup.
pub(crate) fn summary() -> (usize, u64, u64, usize, u64) {
    let Some(s) = SLABS.get().and_then(Option::as_ref) else { return (0, 0, bound(), 0, 0) };
    let mut heaps = 0;
    let mut occupied = 0;
    for class in &s.classes {
        let class = class.lock().unwrap_or_else(|e| e.into_inner());
        heaps += class.heaps.iter().flatten().count();
        let pieces: usize = class.heaps.iter().flatten().map(|heap| heap.pieces).sum();
        occupied += pieces - class.free.len();
    }
    (heaps, s.bytes.load(Relaxed), bound(), occupied, s.heaps_released.load(Relaxed))
}

fn zero(p: &Piece, bytes: u64) {
    // SAFETY: `p.data` is valid for `bytes` and no copy or GPU submission holds `p`.
    unsafe { std::ptr::write_bytes(p.data, 0, bytes as usize) };
}

fn worker() {
    // Below frame threads.
    // SAFETY: plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let s = loop {
        if let Some(s) = slabs() {
            break s;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    for i in 0..CLASSES {
        make_heap(s, i);
    }
    if tracing::enabled!(tracing::Level::DEBUG) {
        let (heaps, bytes, ..) = summary();
        tracing::debug!(mb = bytes >> 20, heaps, "LARP_COPY_SLABS: initial standing PC heaps ready");
    }
    let mut trimmed_at = Instant::now();
    loop {
        {
            let mut woken = s.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
            if !*woken {
                woken = s
                    .wake
                    .wait_timeout(woken, Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            *woken = false;
        }
        for i in 0..CLASSES {
            let mut dirty = std::mem::take(&mut s.classes[i].lock().unwrap_or_else(|e| e.into_inner()).dirty);
            if !dirty.is_empty() {
                for p in &dirty {
                    zero(p, class_bytes(i));
                }
                let now = Instant::now();
                for p in &mut dirty {
                    p.free_since = now;
                }
                s.classes[i].lock().unwrap_or_else(|e| e.into_inner()).free.extend(dirty);
            }
            let free_again: Vec<Piece> = {
                let mut c = s.classes[i].lock().unwrap_or_else(|e| e.into_inner());
                let (go, stay): (Vec<Piece>, Vec<Piece>) = std::mem::take(&mut c.parked)
                    .into_iter()
                    .partition(|p| crate::host::references(&p.resource) == 1);
                c.parked = stay;
                go
            };
            for p in free_again {
                crate::host::retire(Back { piece: Some(p), class: i });
            }
            let stock = {
                let c = s.classes[i].lock().unwrap_or_else(|e| e.into_inner());
                (c.free.len() + c.dirty.len()) as u64
            };
            if stock < pieces_per_heap(i) / 4 + 1 {
                make_heap(s, i);
            }
        }
        if trimmed_at.elapsed() >= Duration::from_secs(1) {
            trimmed_at = Instant::now();
            trim_idle(s, trimmed_at);
        }
    }
}

struct Back {
    piece: Option<Piece>,
    class: usize,
}

impl Drop for Back {
    fn drop(&mut self) {
        let Some(p) = self.piece.take() else { return };
        let Some(s) = slabs() else { return };
        let mut c = s.classes[self.class].lock().unwrap_or_else(|e| e.into_inner());
        if crate::host::references(&p.resource) != 1 {
            c.parked.push(p);
            return;
        }
        c.dirty.push(p);
    }
}

/// A standing slab piece owned by a `Shadow` copy.
pub(crate) struct Slab {
    piece: Option<Piece>,
    class: usize,
}

impl Slab {
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.piece.as_ref().expect("slab holds piece until give_back").resource
    }

    pub(crate) fn data(&self) -> *mut u8 {
        self.piece.as_ref().map_or(std::ptr::null_mut(), |p| p.data)
    }
}

/// Starts the standing slab worker proactively before gameplay begins.
pub(crate) fn warm() {
    let _ = slabs();
}

/// Hands out a zeroed, mapped PC slab of `size` bytes (a 64 KiB multiple under
/// 1 MiB) if one is available; `None` falls back to `Host::shared_buffer`.
pub(crate) fn take(size: u64) -> Option<Slab> {
    let i = class_of(size)?;
    let s = slabs()?;
    let bytes = class_bytes(i);
    let piece = loop {
        let (p, here) = {
            let mut c = s.classes[i].lock().unwrap_or_else(|e| e.into_inner());
            match c.free.pop() {
                Some(p) => (Some(p), false),
                None => (c.dirty.pop(), true),
            }
        };
        let Some(p) = p else { break None };
        if here {
            zero(&p, bytes);
        }
        if crate::host::references(&p.resource) != 1 {
            tracing::error!("LARP_COPY_SLABS: piece still referenced at hand-out; re-parking until refs drop");
            // Re-park instead of `mem::forget` so the COM ref and its 4 MiB heap
            // can be reclaimed safely once external references finish.
            s.classes[i].lock().unwrap_or_else(|e| e.into_inner()).parked.push(p);
            nudge(s);
            continue;
        }
        break Some(p);
    };
    let Some(piece) = piece else {
        nudge(s);
        return None;
    };
    if s.classes[i].lock().unwrap_or_else(|e| e.into_inner()).free.len() as u64 <= pieces_per_heap(i) / 4 {
        nudge(s);
    }
    Some(Slab { piece: Some(piece), class: i })
}

/// Parks a dropped `Shadow`'s slab piece so the worker retires, zeroes, and
/// recycles it once all COM references and in-flight GPU submissions finish.
pub(crate) fn give_back(mut slab: Slab) {
    let Some(piece) = slab.piece.take() else { return };
    let Some(s) = slabs() else { return };
    s.classes[slab.class].lock().unwrap_or_else(|e| e.into_inner()).parked.push(piece);
    nudge(s);
}

// ------------------------------------------------------------ one maker

type MakeKey = (u64, u64, usize, bool);

struct Making {
    keys: Mutex<HashMap<MakeKey, u32>>,
    done: Condvar,
}

fn making() -> &'static Making {
    static M: OnceLock<Making> = OnceLock::new();
    M.get_or_init(|| Making { keys: Mutex::new(HashMap::new()), done: Condvar::new() })
}

thread_local! {
    /// Keys this thread is already making (prevents nested self-deadlock).
    static MINE: RefCell<Vec<MakeKey>> = const { RefCell::new(Vec::new()) };
}

pub(crate) struct MakerGuard {
    key: MakeKey,
}

impl Drop for MakerGuard {
    fn drop(&mut self) {
        let m = making();
        {
            let mut keys = m.keys.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(n) = keys.get_mut(&self.key) {
                *n -= 1;
                if *n == 0 {
                    keys.remove(&self.key);
                }
            }
        }
        MINE.with(|v| {
            let mut v = v.borrow_mut();
            if let Some(at) = v.iter().rposition(|k| *k == self.key) {
                v.remove(at);
            }
        });
        m.done.notify_all();
    }
}

pub(crate) enum Turn {
    Make(Option<MakerGuard>),
    Waited,
}

/// Deduplicates concurrent `shadow::lookup` copy creation for `(start, end, object, in_class)`.
pub(crate) fn turn(start: u64, end: u64, object: usize, in_class: bool) -> Turn {
    if !one_maker_on() {
        return Turn::Make(None);
    }
    let key = (start, end, object, in_class);
    if MINE.with(|v| v.borrow().contains(&key)) {
        return Turn::Make(None);
    }
    let m = making();
    let mut keys = m.keys.lock().unwrap_or_else(|e| e.into_inner());
    if keys.contains_key(&key) {
        let began = Instant::now();
        let most = Duration::from_millis(200);
        while keys.contains_key(&key) {
            let left = most.saturating_sub(began.elapsed());
            if left.is_zero() {
                break;
            }
            keys = m.done.wait_timeout(keys, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        if !keys.contains_key(&key) {
            return Turn::Waited;
        }
    }
    *keys.entry(key).or_insert(0) += 1;
    drop(keys);
    MINE.with(|v| v.borrow_mut().push(key));
    Turn::Make(Some(MakerGuard { key }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_release_requires_full_idle_hold_and_headroom() {
        let start = Instant::now();
        let ttl = Duration::from_secs(60);
        let now = start + ttl;
        let minimum = 2 * (8 / 4 + 1);
        let free = |heap, n| (0..n).map(move |_| (heap, start));

        assert!(surplus_heaps([8].into_iter(), free(0, 8), minimum, now, ttl).is_empty());
        let low_stock = free(0, 8).chain(free(1, 5));
        assert!(surplus_heaps([8, 8].into_iter(), low_stock, minimum, now, ttl).is_empty());

        let checked_out = free(0, 7).chain(free(1, 7));
        assert!(surplus_heaps([8, 8].into_iter(), checked_out, minimum, now, ttl).is_empty());

        let just_returned = free(0, 7).chain([(0, now)]).chain(free(1, 6));
        assert!(surplus_heaps([8, 8].into_iter(), just_returned, minimum, now, ttl).is_empty());

        let surplus = free(0, 8).chain(free(1, 8));
        assert!(surplus_heaps([8, 8].into_iter(), surplus.clone(), minimum, now - Duration::from_millis(1), ttl).is_empty());
        assert_eq!(surplus_heaps([8, 8].into_iter(), surplus, minimum, now, ttl), [0]);

        // A partial heap must account for every successfully placed piece.
        let partial = free(0, 3).chain(free(1, 6));
        assert_eq!(surplus_heaps([3, 8].into_iter(), partial, minimum, now, ttl), [0]);
    }

    #[test]
    fn slab_release_rechecks_headroom_after_releasing_the_first_of_three_heaps() {
        let start = Instant::now();
        let ttl = Duration::from_secs(60);
        let free = |heap, n| (0..n).map(move |_| (heap, start));
        let stock = free(0, 8).chain(free(1, 8)).chain(free(2, 5));
        let minimum = 2 * (8 / 4 + 1);
        assert_eq!(surplus_heaps([8, 8, 8].into_iter(), stock, minimum, start + ttl, ttl), [0]);
    }

    #[test]
    fn size_classes_cover_64k_to_960k_only() {
        assert_eq!(class_of(0), None);
        assert_eq!(class_of(4096), None);
        assert_eq!(class_of(64 << 10), Some(0));
        assert_eq!(class_of(960 << 10), Some(14));
        assert_eq!(class_of(1 << 20), None);
        assert_eq!(class_bytes(0), 64 << 10);
        assert_eq!(class_bytes(14), 960 << 10);
        assert!(pieces_per_heap(0) >= 64);
        assert!(pieces_per_heap(14) >= 4);
    }

    #[test]
    fn one_maker_deduplicates_and_avoids_self_deadlock() {
        let Turn::Make(guard) = turn(0x1000, 0x2000, 0, false) else {
            panic!("first caller should make");
        };
        assert!(guard.is_some());
        // Nested call on the same thread proceeds immediately without deadlocking.
        let Turn::Make(nested) = turn(0x1000, 0x2000, 0, false) else {
            panic!("nested same-thread call must not wait");
        };
        assert!(nested.is_none());
        // Another thread waits until `guard` drops, then gets `Turn::Waited`.
        let handle = std::thread::spawn(|| matches!(turn(0x1000, 0x2000, 0, false), Turn::Waited));
        std::thread::sleep(Duration::from_millis(15));
        drop(guard);
        assert!(handle.join().unwrap(), "second thread should observe Turn::Waited");
    }
}
