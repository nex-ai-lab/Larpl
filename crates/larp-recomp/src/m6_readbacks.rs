//! M6.2. Consumer-side readbacks for the hash in m6_2_readbacks_detours.json.
//!
//! Install the host before enabling the *whole* manifest. scarlett-gut emits E9,
//! never E8. Extract {schema_version:1, patches:[.[].call_patches[]?]} with jq
//! for --byte-patches alongside --detours. Interior detours are tail calls or
//! landing pads inside replaced functions, never jumps out of a live stack frame.
//! Retail keeps the producer setup, TLS, branches and postprocessing.
//!
//! M6.3 must join all producer queues before copying DEFAULT to a dedicated
//! D3D12_HEAP_TYPE_READBACK buffer and signal **after** that copy. Fence values
//! are local to a timeline. A title age/ready bit alone is never sufficient.
//! No guest backing, UPLOAD reads, or mutable views of the mapping.

#![cfg(any(windows, test))]
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Site {
    /// 752eb/293831 via 51aaa0: owner +68, first eight bytes.
    Qword,
    /// +3c8/+3d0, after 3a086f6 -> 52dd400 when dirty.
    Rows,
    /// +160, before the base-relative header and the offset view escape.
    Format,
    /// b9702f -> 52dd400 when dirty. Three independent b96aa0 results.
    Scalar,
    Parameters,
    Vector,
    /// +5d8 + 0x20*i, after 13a0d6a -> 52dd400 when dirty.
    Snapshot,
    /// 524dbf0 selection, selected member's last GPU write, then copy.
    Volume,
    /// Same selection. Seed the next DEFAULT generation only after CPU use.
    Vfx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub site: Site,
    pub owner: usize,
    pub resource: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    pub source: Source,
    /// Allocation/owner incarnation. Reusing an address must change this.
    pub instance: u64,
    pub generation: u64,
    pub timeline: u64,
    pub fence: u64,
}

/// An owned pin. Drop retires the CPU reader even on rejection or early exit.
/// bytes() is called only after completion. Its address, contents and layout
/// must remain stable until drop, including when another generation completes.
pub trait Mapping: Send + Sync {
    fn ticket(&self) -> Ticket;
    fn pitch(&self) -> u32;
    fn bytes(&self) -> &[u8];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Candidate {
    Latest,
    LastReadyBefore(u64),
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub size: u32,
    pub pitch: u32,
    pub depth_pitch: u32,
}

/// Host callbacks must be thread safe. Serialize calls for each title record.
/// Retail snapshot readers keep raw pointers independent of the mapping pin.
/// Keep a pin valid through its final use, even if the GPU laps the CPU.
/// Uploads synchronously consume CPU bytes and schedule a separate transfer.
/// Never interpret the token in an embedded record as a writable address.
pub trait ReadbackHost: Send + Sync {
    fn pin(&self, source: Source, candidate: Candidate) -> Option<Box<dyn Mapping>>;
    fn completed(&self, timeline: u64) -> Option<u64>;
    fn wait(&self, timeline: u64, fence: u64) -> bool;
    /// Check exact owner incarnation, member and pinned generation, not just VA.
    fn valid(&self, ticket: Ticket) -> bool;
    /// Same frame and TLS +12d8 & 6 predicate as a9cef0 / 524db23.
    fn clock(&self) -> (u32, bool);
    fn layout(&self, source: Source) -> Option<Layout>;
    fn upload_format(&self, source: Source, mode: u8, bytes: &[u8]);
    fn upload_seed_next_gen(&self, previous: Ticket, bytes: &[u8]);
}

/// Only constructed by acquire. No mutable dereference or mutable pointer API.
pub struct ReadbackSlice {
    pin: Box<dyn Mapping>,
    ticket: Ticket,
}

impl ReadbackSlice {
    pub fn bytes(&self) -> &[u8] {
        self.pin.bytes()
    }

    pub fn pitch(&self) -> u32 {
        self.pin.pitch()
    }

    pub fn ticket(&self) -> Ticket {
        self.ticket
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Wait,
    TryLastReady,
}

pub fn acquire(host: &dyn ReadbackHost, source: Source, policy: Policy) -> Option<ReadbackSlice> {
    if source.resource == 0 {
        return None;
    }
    let mut candidate = Candidate::Latest;
    let mut instance = None;
    loop {
        let pin = host.pin(source, candidate)?;
        let t = pin.ticket();
        if t.source != source
            || t.fence == 0
            || t.fence == u64::MAX
            || instance.is_some_and(|i| i != t.instance)
            || matches!(candidate, Candidate::LastReadyBefore(g) if t.generation >= g)
            || !host.valid(t)
        {
            return None;
        }
        let ready = || {
            host.completed(t.timeline)
                .is_some_and(|n| n != u64::MAX && n >= t.fence)
        };
        if !ready() {
            if policy == Policy::TryLastReady {
                if candidate != Candidate::Latest {
                    return None;
                }
                candidate = Candidate::LastReadyBefore(t.generation);
                instance = Some(t.instance);
                continue;
            }
            if !host.wait(t.timeline, t.fence) || !ready() {
                return None;
            }
        }
        return host.valid(t).then_some(ReadbackSlice { pin, ticket: t });
    }
}

fn qword(host: &dyn ReadbackHost, resource: usize) -> u64 {
    let source = Source {
        site: Site::Qword,
        owner: resource,
        resource,
    };
    acquire(host, source, Policy::Wait)
        .and_then(|v| Some(u64::from_le_bytes(v.bytes().get(..8)?.try_into().ok()?)))
        .unwrap_or(0)
}

/// Validate the last row before touching even the first output byte.
fn rows(view: &ReadbackSlice, width: usize, height: usize, dst: &mut [u8]) -> Option<()> {
    let pitch = view.pitch() as usize;
    let last = pitch.checked_mul(height.checked_sub(1)?)?;
    let src = view.bytes();
    if pitch < width
        || last.checked_add(width)? > src.len()
        || dst.len() != width.checked_mul(height)?
    {
        return None;
    }
    for (y, out) in dst.chunks_exact_mut(width).enumerate() {
        out.copy_from_slice(&src[y * pitch..y * pitch + width]);
    }
    Some(())
}

const GRID: usize = 0x100;
const GRID_OWNER: usize = 0x9588ae0;
const GRID_SLOTS: usize = GRID_OWNER + 0x256d88;
const WRITE_INDEX: usize = 0x6b4e148;
const PRIMARY: usize = 0x9ff00f0;
const OPTIONAL: usize = 0x9ff82c0;
const VFX: usize = 0x909a410;

// 12bce62/64/67 and 12bce83/85/88 independently toggle the write and
// read (@877dee0) indices. 503139a..d2 clamps both coordinates to 0xff.
// 203344b/6f and 50313c0 hard-code the *CPU* pitch even for padded copies.
// Retail readers keep raw pointers past unlock. Each slot rotates through
// four process-lifetime slabs. Neither clear nor a rejected copy advances
// the cursor. Readers must finish before the fourth subsequent publication
// to that same slot (eight updates under the retail alternating cadence).
const SLABS: usize = 4;
struct SnapshotSlot {
    slabs: [Box<[u8]>; SLABS],
    next: usize,
}

impl Default for SnapshotSlot {
    fn default() -> Self {
        Self {
            slabs: std::array::from_fn(|_| vec![0; GRID * GRID].into_boxed_slice()),
            next: 0,
        }
    }
}

#[derive(Default)]
struct Snapshots([SnapshotSlot; 2]);

impl Snapshots {
    fn replace(
        &mut self,
        index: usize,
        view: Option<&ReadbackSlice>,
        publish: impl FnOnce(usize),
    ) -> bool {
        let Some(slot) = self.0.get_mut(index) else {
            return false;
        };
        let bytes = &mut slot.slabs[slot.next];
        if view.and_then(|v| rows(v, GRID, GRID, bytes)).is_none() {
            publish(0);
            return false;
        }
        slot.next = (slot.next + 1) % SLABS;
        publish(bytes.as_ptr() as usize);
        true
    }
}

fn mode(flags: u32) -> u8 {
    if flags & 8 != 0 {
        4
    } else if flags & 16 != 0 {
        5
    } else if flags & 2 == 0 {
        1
    } else {
        2 | (flags as u8 & 1)
    }
}

struct Format {
    // Retain the host lease through upload, including destructor teardown.
    view: ReadbackSlice,
    source: Source,
    flags: u32,
    // The escaped +1b0 view always belongs to CPU memory. Align the base
    // for the aligned vectors at +60/+70. Only writable modes publish.
    data: Box<[u128]>,
    len: usize,
}

impl Format {
    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: initialized integer storage, size rounded up to 16.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_mut_ptr().cast(), self.len) }
    }

    fn open(
        host: &dyn ReadbackHost,
        source: Source,
        flags: u32,
        len: usize,
        header: bool,
    ) -> Option<Self> {
        if len == 0 || (header && len < 0x80) {
            return None;
        }
        let view = acquire(host, source, Policy::Wait)?;
        let mut result = Self {
            view,
            source,
            flags,
            data: vec![0; len.div_ceil(16)].into_boxed_slice(),
            len,
        };
        // No proven full-discard callers. Even a headerless lock can edit
        // just one channel through +1b0, leaving the rest of the buffer live.
        let dst = unsafe { std::slice::from_raw_parts_mut(result.data.as_mut_ptr().cast(), len) };
        dst.copy_from_slice(result.view.bytes().get(..len)?);
        Some(result)
    }

    fn close(mut self, host: &dyn ReadbackHost) {
        // 43a4bbc..bd7 gives modifiers precedence over the access bits.
        // 15db948 and 56da386 use 9 for a borrowed view. Unlocking it
        // does not authorize an upload. Require the explicit write bit.
        if self.flags & 2 != 0 {
            host.upload_format(self.source, mode(self.flags), self.bytes());
        }
    }
}

// 516db00 jump tables 676702c and 6767068: raw 16 -> class 5, 38 -> 14.
// For type 5, 15dbd20 copies +60,+70, then selects a vector by min(+6c,2).
fn header(bytes: &[u8], type5: bool, class14: bool, out: &mut [u8]) {
    const VECTORS: [[u8; 16]; 3] = [
        [8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15],
        [4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    ];
    if type5 {
        out[..32].copy_from_slice(&bytes[0x60..0x80]);
        let index = u32::from_le_bytes(bytes[0x6c..0x70].try_into().unwrap());
        out[32..48].copy_from_slice(&VECTORS[index.min(2) as usize]);
    }
    if class14 {
        out[48..52].copy_from_slice(&bytes[0x7c..0x80]);
    }
}

fn vfx_update(
    view: &ReadbackSlice,
    stride: usize,
    mirror: &mut [u8],
    bits: &[u32],
    results: &mut [u32],
) {
    // 3365846..587e scans for the highest set bit; it does NOT mask holes.
    let Some(last) = bits.iter().rposition(|&w| w != 0) else {
        return;
    };
    let count = last * 32 + (32 - bits[last].leading_zeros()) as usize;
    if stride < 4 {
        return;
    }
    for ((gpu, cpu), result) in view
        .bytes()
        .chunks_exact(stride)
        .zip(mirror.chunks_exact_mut(stride))
        .zip(results)
        .take(count)
    {
        let word = u32::from_le_bytes(gpu[..4].try_into().unwrap());
        let old = u32::from_le_bytes(cpu[..4].try_into().unwrap());
        if word & 0x8000_0000 != 0 && (word ^ old) & 0x7000_0000 == 0 {
            *result = word & 0x0fff_ffff;
            cpu[..4].copy_from_slice(&(old & 0xf000_0000 | *result).to_le_bytes());
        }
    }
}

fn seed_stamp(frame: u32, stamp: &mut u32) {
    let shift = (frame & 1) * 16;
    *stamp = (*stamp & !(0xffff << shift)) | ((frame & 0xffff) << shift);
}

// Only the native adapter handles title pointers. The readback interface
// above has no operation for writing into a pin.
pub mod native {
    use super::*;
    use std::sync::Arc;

    struct RingPin {
        view: ReadbackSlice,
        ring: usize,
        cursor: u32,
        stamp: u32,
        len: usize,
    }

    struct Layer<'a> {
        host: &'a dyn ReadbackHost,
        base: usize,
        locks: Mutex<HashMap<usize, ReadbackSlice>>,
        rings: Mutex<HashMap<usize, Arc<RingPin>>>,
        formats: Mutex<HashMap<usize, Format>>,
        slots: Mutex<Snapshots>,
    }

    static GLOBAL: OnceLock<Layer<'static>> = OnceLock::new();

    /// # Safety
    /// Install once before making any entry reachable. base must identify the
    /// validated, relocated image with all paired call patches. The host must
    /// guarantee title lifetimes and serialization as documented by ReadbackHost,
    /// the original TLS mode for 524dbf0, and stable CPU-readable pins on all
    /// calling threads. Drain records before destroying their owners.
    pub unsafe fn install(base: usize, host: &'static dyn ReadbackHost) -> bool {
        base != 0 && GLOBAL.set(Layer::new(base, host)).is_ok()
    }

    fn layer() -> &'static Layer<'static> {
        GLOBAL
            .get()
            .expect("install M6.2 before enabling its detours")
    }

    // Private to this module. Each call operates on a field of the validated
    // retail objects described by install and the Win64 manifest.
    unsafe fn get<T: Copy>(addr: usize) -> T {
        unsafe { (addr as *const T).read_unaligned() }
    }
    unsafe fn put<T: Copy>(addr: usize, value: T) {
        unsafe { (addr as *mut T).write_unaligned(value) }
    }

    fn eligible(flags: u32, stamp: u32, frame: u32, worker: bool) -> bool {
        flags & 10 != 0
            || (stamp & 1 != 0
                && frame.wrapping_mul(2).wrapping_sub(stamp).wrapping_add(1)
                    >= if worker { 4 } else { 6 })
    }

    unsafe fn member(ring: usize) -> (usize, u32, u32, u32) {
        unsafe {
            let flags = get::<u32>(ring + 0x54);
            let cursor = get::<u32>(ring + 0x4c);
            let i = if flags & 8 == 0 {
                cursor as usize % 3
            } else {
                0
            };
            (get(ring + i * 8), cursor, get(ring + 0x40 + i * 4), flags)
        }
    }

    impl<'a> Layer<'a> {
        fn new(base: usize, host: &'a dyn ReadbackHost) -> Self {
            Self {
                base,
                host,
                locks: Mutex::default(),
                rings: Mutex::default(),
                formats: Mutex::default(),
                slots: Mutex::default(),
            }
        }

        unsafe fn retain(&self, record: usize, view: ReadbackSlice, address: usize, pitch: u32) {
            unsafe {
                put(record, address);
                put(record + 8, pitch);
                put(record + 0x10, 0usize);
            }
            let old = self.locks.lock().unwrap().insert(record, view);
            drop(old);
        }

        unsafe fn close(&self, record: usize) {
            unsafe {
                put(record, 0usize);
            }
            let old = self.locks.lock().unwrap().remove(&record);
            drop(old);
        }

        unsafe fn texture(&self, record: usize, owner: usize) -> Option<()> {
            let resource = unsafe { get(record + 0x30) };
            let view = acquire(
                self.host,
                Source {
                    site: Site::Rows,
                    owner,
                    resource,
                },
                Policy::Wait,
            )?;
            let dst = unsafe { std::slice::from_raw_parts_mut((owner + 0x400) as *mut u8, 0x400) };
            rows(&view, 32, 32, dst)?;
            let addr = view.bytes().as_ptr() as usize;
            let pitch = view.pitch();
            unsafe {
                self.retain(record, view, addr, pitch);
            }
            Some(())
        }

        // b96f50 still submits the conditional copy and constructs the record.
        // b9705f is a true tail call with the caller's return address intact.
        unsafe fn result(&self, record: usize, owner: usize) -> Option<()> {
            unsafe {
                // b97045 passes the wrapper from RDI in RDX. Replay the
                // displaced subresource store. Never infer a site by resource
                // equality: two wrappers can point at the same allocation.
                put(record + 0x38, 0u32);
                let resource = get::<usize>(record + 0x30);
                let (site, min) = match owner.checked_sub(self.base + 0x7659808)? {
                    0x88 | 0xa8 => (Site::Scalar, 8),
                    0xc8 | 0xe8 => (Site::Parameters, 0xd0),
                    0x108 | 0x128 => (Site::Vector, 16),
                    _ => return None,
                };
                let view = acquire(
                    self.host,
                    Source {
                        site,
                        owner,
                        resource,
                    },
                    Policy::Wait,
                )?;
                let addr = view.bytes().get(..min)?.as_ptr() as usize;
                let pitch = view.pitch();
                self.retain(record, view, addr, pitch);
                Some(())
            }
        }

        unsafe fn publish_slot(&self, index: usize, addr: usize) {
            use std::sync::atomic::{AtomicUsize, Ordering};
            // Both pointer fields are naturally aligned. Publish only after
            // populating the entire slab. The retail x64 readers use MOV.
            debug_assert!(index < 2);
            let slot = (self.base + GRID_SLOTS + 8 * index) as *mut usize;
            unsafe { AtomicUsize::from_ptr(slot).store(addr, Ordering::Release) };
        }

        unsafe fn snapshot(&self, record: usize) -> bool {
            let index = unsafe { get::<u32>(self.base + WRITE_INDEX) } as usize;
            if index >= 2 {
                return false;
            }
            let owner = self.base + GRID_OWNER;
            let resource = unsafe { get(record + 0x30) };
            let view = acquire(
                self.host,
                Source {
                    site: Site::Snapshot,
                    owner,
                    resource,
                },
                Policy::Wait,
            );
            let mut addr = 0;
            let ok = self
                .slots
                .lock()
                .unwrap()
                .replace(index, view.as_ref(), |p| {
                    addr = p;
                    unsafe {
                        self.publish_slot(index, p);
                    }
                });
            if let Some(view) = view.filter(|_| ok) {
                unsafe {
                    self.retain(record, view, addr, GRID as u32);
                }
            }
            ok
        }

        unsafe fn clear(&self, index: usize) {
            self.slots.lock().unwrap().replace(index, None, |p| unsafe {
                self.publish_slot(index, p);
            });
        }

        unsafe fn format(&self, owner: usize, flags: u32) -> bool {
            unsafe {
                let resource = get::<usize>(owner + 0x160);
                if resource == 0 {
                    return false;
                }
                let desc = get::<usize>(resource + 0x40); // 53e4d40
                if desc == 0 {
                    return false;
                }
                let offset = get::<u32>(desc) as usize;
                let code = get::<u8>(desc + 0x104);
                let type5 = code == 16;
                let class14 =
                    std::slice::from_raw_parts((desc + 0x120) as *const u8, 24).contains(&38);
                let bpe = if (code as i8) > 0 {
                    get::<u32>(self.base + 0x61ed5b8 + (code as usize - 1) * 4)
                } else {
                    0
                };
                let m = mode(flags);
                let record = owner + 0x168;
                if self.formats.lock().unwrap().contains_key(&record) {
                    return false;
                }
                put(record + 0x30, resource);
                put(record + 0x38, 0u32);
                put(record + 0x3c, m);
                put(owner + 0x1a8, flags);
                put(owner + 0x1b8, u8::from(bpe & !7 == 0x40));
                put(record, 0usize);
                put(record + 0x10, 0usize);
                put(owner + 0x1b0, offset);
                let source = Source {
                    site: Site::Format,
                    owner,
                    resource,
                };
                let Some(layout) = self.host.layout(source) else {
                    return false;
                };
                if offset >= layout.size as usize {
                    return false;
                }
                let Some(mut f) = Format::open(
                    self.host,
                    source,
                    flags,
                    layout.size as usize,
                    type5 || class14,
                ) else {
                    return false;
                };
                let bytes = f.bytes();
                let ptr = bytes.as_mut_ptr() as usize;
                put(record, ptr);
                put(record + 8, layout.pitch);
                put(record + 12, layout.depth_pitch);
                put(record + 0x18, layout.size);
                put(owner + 0x1b0, ptr + offset);
                header(
                    bytes,
                    type5,
                    class14,
                    std::slice::from_raw_parts_mut((owner + 0x120) as *mut u8, 52),
                );
                self.formats.lock().unwrap().insert(record, f);
                true
            }
        }

        unsafe fn end_format(&self, owner: usize) {
            let record = owner + 0x168;
            let f = self.formats.lock().unwrap().remove(&record);
            unsafe {
                // 5f0b850 and 15db809..80f skip the unlock for a plain
                // borrowed view. Always drop our staging, including reads.
                let flags = get::<u32>(owner + 0x1a8);
                if flags & 0x1b != 1 {
                    if let Some(f) = f {
                        f.close(self.host);
                    } else if get::<usize>(record + 0x10) != 0 {
                        // A live retail mapping created outside 43a4ba0.
                        let unlock: unsafe extern "win64" fn(usize) =
                            std::mem::transmute(self.base + 0x4e8abe0);
                        unlock(record);
                    }
                }
                put(record, 0usize);
                put(owner + 0x1b0, 0usize);
                put(owner + 0x1b8, 0u8);
                put(owner + 0x1a8, 0u32);
            }
        }

        unsafe fn destroy_format(&self, owner: usize) {
            unsafe {
                // 43a4b70 handles optional deletion after this base dtor.
                put(owner, self.base + 0x65f4440);
                if get::<u32>(owner + 0x1a8) != 0 {
                    self.end_format(owner);
                } else {
                    // Flags zero reports unlocked to retail, even if a
                    // mode-1 open with zero flags allocated staging.
                    self.formats.lock().unwrap().remove(&(owner + 0x168));
                }
            }
        }

        // The record holds an opaque non-null marker. Even the old memcpy at
        // 1f4c70 must resolve it against the same owner, member and generation.
        unsafe fn open_ring(
            &self,
            owner: usize,
            site: Site,
            ring: usize,
            record: usize,
        ) -> Option<Arc<RingPin>> {
            unsafe {
                if ring == 0 || get::<usize>(record) != 0 {
                    return None;
                }
                let (resource, cursor, stamp, flags) = member(ring);
                let (frame, worker) = self.host.clock();
                if !eligible(flags, stamp, frame, worker) {
                    return None;
                }
                let first = get::<usize>(ring);
                if first == 0 {
                    return None;
                }
                let len =
                    (get::<u16>(first + 12) as u32 & 0xfff).checked_mul(get::<u32>(first + 8))?;
                let source = Source {
                    site,
                    owner,
                    resource,
                };
                let view = acquire(self.host, source, Policy::TryLastReady)?;
                if len == 0 || view.bytes().len() < len as usize {
                    return None;
                }
                let pin = Arc::new(RingPin {
                    view,
                    ring,
                    cursor,
                    stamp,
                    len: len as usize,
                });
                let old = self.rings.lock().unwrap().insert(record, Arc::clone(&pin));
                drop(old);
                put(record, record);
                put(record + 8, len);
                put(record + 12, len);
                put(record + 0x10, 0usize);
                put(record + 0x30, resource);
                put(record + 0x38, 0u32);
                put(record + 0x3c, 1u8);
                Some(pin)
            }
        }

        unsafe fn checked(&self, record: usize, site: Site) -> Option<Arc<RingPin>> {
            let pin = self.rings.lock().unwrap().get(&record).cloned()?;
            let t = pin.view.ticket;
            let owner = t.source.owner;
            unsafe {
                if t.source.site != site || get::<usize>(record) != record || !self.host.valid(t) {
                    return None;
                }
                match site {
                    Site::Volume
                        if (owner == self.base + PRIMARY
                            || owner == get::<usize>(self.base + OPTIONAL))
                            && get::<usize>(owner + 0x130) == pin.ring => {}
                    Site::Vfx if owner == get::<usize>(self.base + VFX) => {}
                    _ => return None,
                }
                let (resource, cursor, stamp, _) = member(pin.ring);
                (resource == t.source.resource && cursor == pin.cursor && stamp == pin.stamp)
                    .then_some(pin)
            }
        }

        unsafe fn copy_volume(&self, record: usize, dst: &mut [u8]) -> bool {
            let Some(pin) = (unsafe { self.checked(record, Site::Volume) }) else {
                return false;
            };
            if dst.len() != pin.len {
                return false;
            }
            dst.copy_from_slice(&pin.view.bytes()[..pin.len]);
            true
        }

        unsafe fn take_ring(&self, record: usize) {
            unsafe {
                put(record, 0usize);
            }
            let old = self.rings.lock().unwrap().remove(&record);
            drop(old);
        }

        unsafe fn update_vfx(&self, owner: usize, pin: &RingPin) {
            unsafe {
                let n = get::<i32>(self.base + VFX + 0x30);
                let bits = get::<usize>(self.base + VFX + 0x28);
                if n <= 0 || bits == 0 {
                    return;
                }
                let stride = get::<u32>(owner + 0x80) as usize;
                let count = get::<u32>(owner + 0x84) as usize;
                let mirror = get::<usize>(owner + 0x78);
                if stride < 4 || mirror == 0 || count > pin.len / stride {
                    return;
                }
                let words = std::slice::from_raw_parts(bits as *const u32, n as usize);
                let cpu = std::slice::from_raw_parts_mut(mirror as *mut u8, count * stride);
                let dst = std::slice::from_raw_parts_mut(
                    (self.base + VFX + 0x38) as *mut u32,
                    count.min(n as usize * 32),
                );
                vfx_update(&pin.view, stride, cpu, words, dst);
            }
        }

        unsafe fn finish_vfx(&self, owner: usize) {
            let record = owner + 0x90;
            unsafe {
                if let Some(pin) = self.checked(record, Site::Vfx) {
                    let count = get::<u32>(owner + 0x84);
                    let stride = get::<u32>(owner + 0x80);
                    let mirror = get::<usize>(owner + 0x78);
                    if let Some(len) = count
                        .checked_mul(stride)
                        .filter(|&n| n as usize <= pin.len && mirror != 0)
                    {
                        let cpu = std::slice::from_raw_parts(mirror as *const u8, len as usize);
                        let mut stamp = get::<u32>(owner + 0xe0);
                        seed_stamp(self.host.clock().0, &mut stamp);
                        put(owner + 0xe0, stamp);
                        self.host.upload_seed_next_gen(pin.view.ticket(), cpu);
                    }
                }
                // Consume the close here. 1db911 now skips 1db925 and the
                // unconditional clear at 1db92a is idempotent.
                self.take_ring(record);
            }
        }

        unsafe fn select(&self, ring: usize) {
            // 524dbf0 only advances +4c using frame age. No lock or mapping.
            let select: unsafe extern "win64" fn(usize) =
                unsafe { std::mem::transmute(self.base + 0x524dbf0) };
            unsafe {
                select(ring);
            }
        }
    }

    // Native functions operate exclusively on the validated retail ABI.
    macro_rules! entry {
        ($index:literal, $name:ident($($arg:ident:$ty:ty),*) -> $ret:ty $body:block) => {
            /// # Safety
            /// Only call with live retail objects per install and the manifest.
            pub unsafe extern "win64" fn $name($($arg:$ty),*) -> $ret {
                crate::m6_bridge::entry($index, || $body)
            }
        };
    }

    entry!(11, m6_read_51aab0(resource:usize) -> u64 { qword(layer().host,resource) });
    entry!(12, m6_rows_3a08719(record:usize,owner:usize) -> u8 {
        unsafe { layer().texture(record,owner).is_some() as u8 }
    });
    entry!(15, m6_result_b9705f(record:usize,owner:usize) -> u8 {
        unsafe { layer().result(record,owner).is_some() as u8 }
    });
    entry!(13, m6_snapshot_13a0dbd(record:usize) -> u8 {
        unsafe { layer().snapshot(record) as u8 }
    });
    entry!(14, m6_clear_15d673c(owner:usize,index:u32) -> () {
        if owner == layer().base+GRID_OWNER {unsafe { layer().clear(index as usize); }}
    });
    entry!(16, m6_close_b97080(_wrapper:usize,_context:usize,record:usize) -> () {
        // All five callers are mode 1. The retail mode 2/3 upload branch
        // b970a4..b970b8 is unreachable from these records.
        unsafe { layer().close(record); }
    });
    entry!(20, m6_format_43a4ba0(owner:usize,flags:u32) -> u8 {
        unsafe { layer().format(owner,flags) as u8 }
    });
    entry!(17, m6_destroy_format_15db7f0(owner:usize) -> () {
        unsafe { layer().destroy_format(owner); }
    });
    entry!(21, m6_end_format_5f0b800(owner:usize) -> () {
        unsafe { layer().end_format(owner); }
    });
    entry!(8, m6_volume_3dc0a0(owner:usize) -> () {
        let s = layer();
        unsafe {
            if owner == 0 || (owner != s.base+PRIMARY && owner != get::<usize>(s.base+OPTIONAL)) {return;}
            let ring = get::<usize>(owner+0x130);
            let record = owner+0x138;
            if ring != 0 && get::<usize>(record)==0 {
                s.select(ring);
                let _ = s.open_ring(owner,Site::Volume,ring,record);
            }
        }
    });
    // M6.1 CachedVolume adapters pass token = object + 0x138 as record
    // (reorder the copy arguments). The paired patches cover unfused retail.
    entry!(9, m6_volume_copy_1f4c70(dst:*mut u8,record:usize,len:usize) -> u8 {
        if dst.is_null() || len > u32::MAX as usize {return 0;}
        unsafe { layer().copy_volume(record,std::slice::from_raw_parts_mut(dst,len)) as u8 }
    });
    entry!(10, m6_volume_close_1f4c78(record:usize) -> () {
        // Also reached via the null destination branch at 1f4c57.
        unsafe {layer().take_ring(record);}
    });
    entry!(19, m6_vfx_33657f0() -> () {
        let s = layer();
        unsafe {
            let owner = get::<usize>(s.base+VFX);
            if owner == 0 {return;}
            let record = owner+0x90;
            if get::<usize>(record)==0 {
                s.select(owner);
                let _ = s.open_ring(owner,Site::Vfx,owner,record);
            }
            if let Some(pin) = s.checked(record,Site::Vfx) { s.update_vfx(owner,&pin); }
        }
    });
    entry!(18, m6_seed_1f79b60(owner:usize) -> () {
        if owner != 0 { unsafe { layer().finish_vfx(owner); } }
    });

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};

        struct Guard(Vec<u8>);
        impl std::ops::Deref for Guard {
            type Target = [u8];
            fn deref(&self) -> &[u8] {
                &self.0
            }
        }
        impl std::ops::DerefMut for Guard {
            fn deref_mut(&mut self) -> &mut [u8] {
                panic!("write to READBACK")
            }
        }

        struct MockPin {
            bytes: Guard,
            original: Vec<u8>,
            ticket: Ticket,
            pitch: u32,
            completed: Arc<AtomicU64>,
            drops: Arc<AtomicUsize>,
        }
        impl Mapping for MockPin {
            fn ticket(&self) -> Ticket {
                self.ticket
            }
            fn pitch(&self) -> u32 {
                self.pitch
            }
            fn bytes(&self) -> &[u8] {
                assert!(self.completed.load(SeqCst) >= self.ticket.fence);
                &self.bytes
            }
        }
        impl Drop for MockPin {
            fn drop(&mut self) {
                // Also catch a raw address write that bypassed DerefMut.
                assert_eq!(&*self.bytes, self.original.as_slice());
                self.drops.fetch_add(1, SeqCst);
            }
        }

        struct Mock {
            data: Vec<u8>,
            pitch: u32,
            completed: Arc<AtomicU64>,
            instance: AtomicU64,
            waits: AtomicUsize,
            drops: Arc<AtomicUsize>,
            uploads: Mutex<Vec<(u8, Vec<u8>)>>,
            allow_wait: bool,
            previous: bool,
        }
        impl Mock {
            fn new(data: Vec<u8>, pitch: u32) -> Self {
                Self {
                    data,
                    pitch,
                    completed: Arc::new(AtomicU64::new(9)),
                    instance: AtomicU64::new(3),
                    waits: AtomicUsize::new(0),
                    drops: Arc::default(),
                    uploads: Mutex::default(),
                    allow_wait: true,
                    previous: false,
                }
            }
        }
        impl ReadbackHost for Mock {
            fn pin(&self, source: Source, c: Candidate) -> Option<Box<dyn Mapping>> {
                let mut data = self.data.clone();
                let generation = match c {
                    Candidate::Latest => 9,
                    Candidate::LastReadyBefore(9) if self.previous => {
                        data.fill(7);
                        7
                    }
                    _ => return None,
                };
                Some(Box::new(MockPin {
                    bytes: Guard(data.clone()),
                    original: data,
                    pitch: self.pitch,
                    ticket: Ticket {
                        source,
                        instance: self.instance.load(SeqCst),
                        generation,
                        timeline: 42,
                        fence: generation,
                    },
                    completed: self.completed.clone(),
                    drops: self.drops.clone(),
                }))
            }
            fn completed(&self, t: u64) -> Option<u64> {
                assert_eq!(t, 42);
                Some(self.completed.load(SeqCst))
            }
            fn wait(&self, t: u64, f: u64) -> bool {
                assert_eq!((t, f), (42, 9));
                self.waits.fetch_add(1, SeqCst);
                if self.allow_wait {
                    self.completed.store(f, SeqCst);
                }
                true // the consumer must recheck even after a successful wait
            }
            fn valid(&self, t: Ticket) -> bool {
                t.instance == self.instance.load(SeqCst)
            }
            fn clock(&self) -> (u32, bool) {
                (0x12345, false)
            }
            fn layout(&self, _: Source) -> Option<Layout> {
                Some(Layout {
                    size: self.data.len() as u32,
                    pitch: self.pitch,
                    depth_pitch: 0,
                })
            }
            fn upload_format(&self, _: Source, m: u8, bytes: &[u8]) {
                self.uploads.lock().unwrap().push((m, bytes.to_vec()));
            }
            fn upload_seed_next_gen(&self, t: Ticket, bytes: &[u8]) {
                assert_eq!(t.source.site, Site::Vfx);
                assert_eq!(self.drops.load(SeqCst), 0);
                assert_eq!(t.generation, 9);
                self.uploads.lock().unwrap().push((0, bytes.to_vec()));
            }
        }

        #[test]
        #[should_panic(expected = "write to READBACK")]
        fn immutable_guard_traps_mutation() {
            Guard(vec![0])[0] = 1;
        }

        #[test]
        fn qword_wait_recheck_failure_and_short_read() {
            let mut h = Mock::new(vec![1, 2, 3, 4, 5, 6, 7, 8, 9], 9);
            h.completed.store(1, SeqCst);
            assert_eq!(qword(&h, 1), 0x0807060504030201);
            assert_eq!(h.waits.load(SeqCst), 1);
            h.completed.store(2, SeqCst);
            h.allow_wait = false;
            assert_eq!(qword(&h, 1), 0);
            h.completed.store(9, SeqCst);
            h.data.truncate(7);
            assert_eq!(qword(&h, 1), 0);
            assert_eq!(qword(&h, 0), 0);
            assert_eq!(h.drops.load(SeqCst), 3);
        }

        #[test]
        fn try_lock_latest_previous_no_result_and_age() {
            let mut h = Mock::new(vec![9; 8], 8);
            let source = Source {
                site: Site::Volume,
                resource: 7,
                owner: 1,
            };
            h.completed.store(8, SeqCst);
            assert!(acquire(&h, source, Policy::TryLastReady).is_none());
            h.previous = true;
            let v = acquire(&h, source, Policy::TryLastReady).unwrap();
            assert_eq!(v.ticket.generation, 7);
            h.completed.store(9, SeqCst);
            assert_eq!(v.bytes(), [7; 8]);
            assert_eq!(
                acquire(&h, source, Policy::TryLastReady).unwrap().bytes(),
                [9; 8]
            );
            assert_eq!(h.waits.load(SeqCst), 0);
            assert!(!eligible(0, 17, 10, false));
            assert!(eligible(0, 17, 10, true));
            assert!(eligible(0, 17, 11, false));
            assert!(!eligible(0, 16, 11, false));
            assert!(eligible(2, 0, 0, false) && eligible(8, 0, 0, false));
        }

        #[test]
        fn texture_32_vectors_keep_padding_out_and_fail_atomically() {
            const P: usize = 256;
            let mut data = vec![0xff; 31 * P + 32];
            let expected: Vec<_> = (0..1024).map(|i| (i / 32 * 7 + i % 32) as u8).collect();
            for y in 0..32 {
                data[y * P..y * P + 32].copy_from_slice(&expected[y * 32..y * 32 + 32]);
            }
            let mut h = Mock::new(data, P as u32);
            let mut obj = [0xa5u8; 0x810];
            let owner = obj.as_mut_ptr() as usize;
            let mut rec = [0usize; 8];
            rec[6] = 1;
            let r = rec.as_mut_ptr() as usize;
            unsafe {
                let s = Layer::new(0, &h);
                s.texture(r, owner).unwrap();
                assert_eq!(&obj[0x400..0x800], expected);
                assert_eq!(
                    (obj[0x3ff], obj[0x800], get::<u32>(r + 8)),
                    (0xa5, 0xa5, 256)
                );
                s.close(r);
                assert_eq!(h.drops.load(SeqCst), 1);
                drop(s);
                h.data.pop();
                obj.fill(7);
                assert!(Layer::new(0, &h).texture(r, owner).is_none());
                assert_eq!(obj, [7; 0x810]);
            }
        }

        #[test]
        fn three_result_views_and_independent_failed_opens() {
            let h = Mock::new((0..0xd0).collect(), 0xd0);
            let s = Layer::new(0, &h);
            let mut rec = [0usize; 8];
            let r = rec.as_mut_ptr() as usize;
            for index in [0, 0x20] {
                for (offset, fields) in [
                    (0x88, &[4][..]),
                    (
                        0xc8,
                        &[0, 4, 8, 0x80, 0x84, 0x88, 0x8c, 0xc0, 0xc4, 0xc8, 0xcc][..],
                    ),
                    (0x108, &[0, 4, 8, 12][..]),
                ] {
                    let owner = 0x7659808 + index + offset;
                    unsafe {
                        put(r + 0x30, 1usize);
                        s.result(r, owner).unwrap();
                        for &i in fields {
                            assert_eq!(get::<[u8; 4]>(rec[0] + i), h.data[i..i + 4]);
                        }
                        s.close(r);
                        put(r + 0x30, 0usize);
                        assert!(s.result(r, owner).is_none());
                        assert_eq!(rec[0], 0);
                    }
                }
            }
            assert_eq!(h.drops.load(SeqCst), 6);
        }

        #[test]
        fn snapshot_survives_nominal_unlock_both_slots_and_clear_paths() {
            let pitch = 512;
            let mut bytes = vec![0xdd; pitch * 256];
            for y in 0..256 {
                for x in 0..256 {
                    bytes[y * pitch + x] = (x ^ y) as u8;
                }
            }
            let h = Mock::new(bytes, pitch as u32);
            let mut slots = Snapshots::default();
            let mut published = [0usize; 2];
            let source = Source {
                site: Site::Snapshot,
                owner: 1,
                resource: 2,
            };
            for i in 0..2 {
                let view = acquire(&h, source, Policy::Wait).unwrap();
                assert!(slots.replace(i, Some(&view), |p| published[i] = p));
                assert_ne!(published[i], view.bytes().as_ptr() as usize);
                drop(view);
                let image = unsafe { std::slice::from_raw_parts(published[i] as *const u8, 65536) };
                assert!(
                    image
                        .iter()
                        .enumerate()
                        .all(|(n, &v)| v == (n ^ (n >> 8)) as u8)
                );
                assert_eq!(0x80u8.wrapping_sub(image[0xff]), 0x81);
            }
            assert!(!slots.replace(2, None, |_| panic!("index escaped")));
            assert!(!slots.replace(0, None, |p| published[0] = p));
            assert_ne!(published[1], 0);
            assert!(!slots.replace(1, None, |p| published[1] = p));
            assert_eq!(published, [0, 0]);
            assert_eq!(h.drops.load(SeqCst), 2);
        }

        #[test]
        fn prior_snapshot_survives_replacement_and_clear_until_slab_reuse() {
            use std::sync::atomic::Ordering::{Acquire, Release};
            let mut slots = Snapshots::default();
            let current = AtomicUsize::new(0);
            let publish = |p| current.store(p, Release);
            let source = Source {
                site: Site::Snapshot,
                owner: 1,
                resource: 2,
            };
            let mut addresses = [0; SLABS];
            for n in 0..SLABS {
                let h = Mock::new(vec![n as u8 + 1; GRID * GRID], GRID as u32);
                let view = acquire(&h, source, Policy::Wait).unwrap();
                assert!(slots.replace(0, Some(&view), publish));
                addresses[n] = current.load(Acquire);
                drop(view);
                if n == 0 {
                    continue;
                }
                assert!(!addresses[..n].contains(&addresses[n]));
                let old =
                    unsafe { std::slice::from_raw_parts(addresses[0] as *const u8, GRID * GRID) };
                assert!(old.iter().all(|&b| b == 1));
                assert!(!slots.replace(0, None, publish));
                assert_eq!(current.load(Acquire), 0);
                assert!(old.iter().all(|&b| b == 1));
                let last =
                    unsafe { std::slice::from_raw_parts(addresses[n] as *const u8, GRID * GRID) };
                assert!(last.iter().all(|&b| b == n as u8 + 1));
            }
            let h = Mock::new(vec![99; GRID * GRID], GRID as u32);
            let view = acquire(&h, source, Policy::Wait).unwrap();
            assert!(slots.replace(0, Some(&view), publish));
            assert_eq!(current.load(Acquire), addresses[0]);
        }

        #[test]
        fn published_addresses_survive_close_then_clear_on_failure_or_explicit_release() {
            let h = Mock::new(vec![0x81; 65536], 256);
            // Only touch the writer index and the two publication slots.
            let mut globals = vec![0usize; (GRID_SLOTS + 16 - WRITE_INDEX) / 8];
            let s = Layer::new(globals.as_mut_ptr() as usize - WRITE_INDEX, &h);
            let mut rec = [0usize; 8];
            let r = rec.as_mut_ptr() as usize;
            unsafe {
                for index in 0..2 {
                    put(s.base + WRITE_INDEX, index as u32);
                    put(r + 0x30, 1usize);
                    assert!(s.snapshot(r));
                    let address = get::<usize>(s.base + GRID_SLOTS + index * 8);
                    assert_eq!(address, get::<usize>(r));
                    s.close(r);
                    assert_eq!(get::<u8>(address + 65535), 0x81);
                }
                assert_eq!(h.drops.load(SeqCst), 2);
                put(r + 0x30, 0usize);
                assert!(!s.snapshot(r));
                assert_eq!(get::<usize>(s.base + GRID_SLOTS + 8), 0);
                assert_ne!(get::<usize>(s.base + GRID_SLOTS), 0);
                s.clear(0);
                assert_eq!(get::<usize>(s.base + GRID_SLOTS), 0);
                put(s.base + WRITE_INDEX, 2u32);
                assert!(!s.snapshot(r));
                s.clear(2);
            }
        }

        #[test]
        fn format_all_modes_and_header_paths() {
            let mut bytes: Vec<u8> = (0..=255).collect();
            bytes[0x6c..0x70].copy_from_slice(&1u32.to_le_bytes());
            let h = Mock::new(bytes, 128);
            let mut bpe = [0u32; 128];
            bpe[15] = 67;
            let s = Layer::new(bpe.as_mut_ptr() as usize - 0x61ed5b8, &h);
            let mut obj = [0u8; 0x1c0];
            let mut res = [0usize; 10];
            let mut desc = [0u8; 0x140];
            let owner = obj.as_mut_ptr() as usize;
            desc[0] = 0x90;
            desc[0x104] = 16;
            desc[0x137] = 38;
            res[8] = desc.as_mut_ptr() as usize;
            unsafe {
                put(owner + 0x160, res.as_mut_ptr() as usize);
                for (flags, m) in [(0, 1), (1, 1), (2, 2), (3, 3), (8, 4), (0x1b, 4), (0x13, 5)] {
                    assert!(s.format(owner, flags));
                    assert_eq!(obj[0x1a4], m);
                    assert_eq!(get::<u32>(owner + 0x1a8), flags);
                    assert_eq!(obj[0x1b8], 1);
                    assert_eq!(&obj[0x120..0x140], &h.data[0x60..0x80]);
                    assert_eq!(
                        &obj[0x140..0x150],
                        &[4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15]
                    );
                    assert_eq!(&obj[0x150..0x154], &h.data[0x7c..0x80]);
                    let base = get::<usize>(owner + 0x168);
                    assert_eq!(get::<usize>(owner + 0x1b0), base + 0x90);
                    if flags & 2 != 0 {
                        put(base + 0x90, 0x55u8);
                    }
                    s.end_format(owner);
                    assert_eq!(get::<usize>(owner + 0x1b0), 0);
                    if flags & 2 != 0 {
                        let (actual, bytes) = h.uploads.lock().unwrap().pop().unwrap();
                        assert_eq!((actual, bytes[0x90]), (m, 0x55));
                    }
                    assert!(h.uploads.lock().unwrap().is_empty());
                }
                put(res[8] + 0x104, 0u8);
                put(res[8] + 0x137, 0u8);
                // Headerless modes must still preserve untouched channels.
                for (flags, expected_mode, writable) in [
                    (0x09, 4, false),
                    (0x0b, 4, true),
                    (0x11, 5, false),
                    (0x13, 5, true),
                    (0x1b, 4, true),
                    (0x02, 2, true),
                    (0x08, 4, false),
                    (0x10, 5, false),
                    (0x03, 3, true),
                    (0x01, 1, false),
                ] {
                    let before = h.drops.load(SeqCst);
                    assert!(s.format(owner, flags));
                    assert_eq!(h.drops.load(SeqCst), before, "retain the exact format lease");
                    assert_eq!(get::<u8>(owner + 0x1a4), expected_mode);
                    let ptr = get::<usize>(owner + 0x168);
                    assert_eq!(
                        std::slice::from_raw_parts(ptr as *const u8, h.data.len()),
                        h.data
                    );
                    let mut expected = h.data.clone();
                    if writable {
                        put(get::<usize>(owner + 0x1b0) + 1, 0x66u8);
                        expected[0x91] = 0x66;
                    }
                    s.end_format(owner);
                    assert_eq!(h.drops.load(SeqCst), before + 1, "release once at close");
                    let mut uploads = h.uploads.lock().unwrap();
                    if writable {
                        assert_eq!(uploads.pop(), Some((expected_mode, expected)));
                    }
                    assert!(uploads.is_empty());
                }
            }
            let mut out = [0xa5; 52];
            let mut data = [0u8; 128];
            for (i, first) in [(0u32, 8), (1, 4), (2, 0), (u32::MAX, 0)] {
                data[0x6c..0x70].copy_from_slice(&i.to_le_bytes());
                header(&data, true, false, &mut out);
                assert_eq!((out[32], out[48]), (first, 0xa5));
            }
        }

        #[test]
        fn win64_destructor_releases_staging_and_allows_same_stack_address() {
            static HOST: OnceLock<Mock> = OnceLock::new();
            let host = HOST.get_or_init(|| Mock::new(vec![0x77; 256], 128));
            // Format code zero avoids reading the image bits-per-element table.
            let base = 0x140000000;
            let mut obj = [0usize; 0x1c0 / 8];
            let owner = obj.as_mut_ptr() as usize;
            let mut res = [0usize; 10];
            let mut desc = [0u8; 0x140];
            unsafe {
                assert!(install(base, host));
                assert_eq!(m6_format_43a4ba0(owner, 1), 0);
                let resource = res.as_mut_ptr() as usize;
                put(owner + 0x160, resource);
                assert_eq!(m6_format_43a4ba0(owner, 1), 0);
                put(resource + 0x40, desc.as_mut_ptr() as usize);
                // Unlocked construction only reinstalls the vptr.
                put(owner + 0x1b0, 0x55usize);
                m6_destroy_format_15db7f0(owner);
                assert_eq!(get::<usize>(owner), base + 0x65f4440);
                assert_eq!(get::<usize>(owner + 0x1b0), 0x55);
                for flags in [2, 1, 9, 0x11, 0x13] {
                    assert_eq!(m6_format_43a4ba0(owner, flags), 1);
                    put(owner, 0usize);
                    put(owner + 0x1b8, 1u8);
                    if flags & 2 != 0 {
                        put(get::<usize>(owner + 0x1b0), 0x4du8);
                    }
                    m6_destroy_format_15db7f0(owner);
                    assert_eq!(get::<usize>(owner), base + 0x65f4440);
                    assert_eq!(get::<usize>(owner + 0x1b0), 0);
                    assert_eq!(get::<u8>(owner + 0x1b8), 0);
                    assert_eq!(get::<u32>(owner + 0x1a8), 0);
                    assert!(layer().formats.lock().unwrap().is_empty());
                    m6_destroy_format_15db7f0(owner);
                    let mut uploads = host.uploads.lock().unwrap();
                    if flags & 2 != 0 {
                        let mut expected = host.data.clone();
                        expected[0] = 0x4d;
                        assert_eq!(uploads.pop(), Some((mode(flags), expected)));
                    }
                    assert!(uploads.is_empty());
                }
                assert_eq!(m6_format_43a4ba0(owner, 1), 1);
                m6_end_format_5f0b800(owner);
                m6_destroy_format_15db7f0(owner);
                assert!(layer().formats.lock().unwrap().is_empty());
            }
        }

        unsafe fn ring(r: usize, member: usize, len: u32) {
            unsafe {
                put(r, member);
                put(r + 0x54, 8u32);
                put(member + 8, len);
                put(member + 12, 0xf001u16);
            }
        }

        #[test]
        fn both_volume_owners_copy_or_close_and_reject_reuse() {
            let h = Mock::new(vec![9, 8, 7, 6, 5, 4, 3, 2], 8);
            let mut globals = vec![0usize; 0x8300 / 8];
            let primary = globals.as_mut_ptr() as usize;
            let mut second = [0usize; 0x200 / 8];
            let optional = second.as_mut_ptr() as usize;
            let s = Layer::new(primary - PRIMARY, &h);
            let mut ring_obj = [0usize; 16];
            let mut desc = [0usize; 3];
            let r = ring_obj.as_mut_ptr() as usize;
            unsafe {
                ring(r, desc.as_mut_ptr() as usize, 8);
                put(s.base + OPTIONAL, optional);
                for owner in [primary, optional] {
                    let record = owner + 0x138;
                    put(owner + 0x130, r);
                    s.open_ring(owner, Site::Volume, r, record).unwrap();
                    assert_eq!(get::<u32>(owner + 0x144), 8);
                    let mut dst = [0u8; 8];
                    assert!(s.copy_volume(record, &mut dst));
                    assert_eq!(dst, h.data.as_slice());
                    put(r + 0x4c, 1u32);
                    assert!(!s.copy_volume(record, &mut dst));
                    put(r + 0x4c, 0u32);
                    if owner == optional {
                        put(s.base + OPTIONAL, 0usize);
                        assert!(!s.copy_volume(record, &mut dst));
                        put(s.base + OPTIONAL, optional);
                    }
                    h.instance.fetch_add(1, SeqCst);
                    assert!(!s.copy_volume(record, &mut dst));
                    s.take_ring(record);
                    // 1f4c57 jumps directly to the common close.
                    s.open_ring(owner, Site::Volume, r, record).unwrap();
                    let before = h.drops.load(SeqCst);
                    s.take_ring(record);
                    assert_eq!(h.drops.load(SeqCst), before + 1);
                    assert_eq!(get::<usize>(record), 0);
                }
            }
            assert_eq!(h.drops.load(SeqCst), 4);
        }

        #[test]
        fn mixed_vfx_seed_writes_only_the_next_generation() {
            let gpu = [
                0x91234567u32,
                0xfabcdef0,
                0x00000012,
                0x8aaaaaaa,
                0x8bbbbbbb,
            ];
            let h = Mock::new(gpu.into_iter().flat_map(u32::to_le_bytes).collect(), 20);
            let mut globals = [0usize; 16];
            let s = Layer::new(globals.as_mut_ptr() as usize - VFX, &h);
            let mut obj = [0usize; 32];
            let owner = obj.as_mut_ptr() as usize;
            let mut desc = [0usize; 3];
            let mut mirror = [0x10000001u32, 2, 3, 4, 5];
            let bits = [8u32];
            unsafe {
                ring(owner, desc.as_mut_ptr() as usize, 20);
                put(s.base + VFX, owner);
                put(s.base + VFX + 0x28, bits.as_ptr() as usize);
                put(s.base + VFX + 0x30, 1i32);
                put(owner + 0x78, mirror.as_mut_ptr() as usize);
                put(owner + 0x80, 4u32);
                put(owner + 0x84, 5u32);
                put(owner + 0xe0, 0xdeadbeefu32);
                let pin = s.open_ring(owner, Site::Vfx, owner, owner + 0x90).unwrap();
                s.update_vfx(owner, &pin);
                assert_eq!(mirror, [0x11234567, 2, 3, 0x0aaaaaaa, 5]);
                assert_eq!(
                    get::<[u32; 5]>(s.base + VFX + 0x38),
                    [0x01234567, 0, 0, 0x0aaaaaaa, 0]
                );
                assert_eq!(pin.view.bytes(), h.data);
                drop(pin);
                s.finish_vfx(owner);
                assert_eq!(get::<usize>(owner + 0x90), 0);
                assert_eq!(get::<u32>(owner + 0xe0), 0x2345beef);
                s.finish_vfx(owner);
            }
            assert_eq!(h.drops.load(SeqCst), 1);
            let expected: Vec<_> = mirror.into_iter().flat_map(u32::to_le_bytes).collect();
            assert_eq!(*h.uploads.lock().unwrap(), [(0, expected)]);
        }
    }
}
