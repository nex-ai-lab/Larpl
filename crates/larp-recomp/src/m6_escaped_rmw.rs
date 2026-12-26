#![cfg(any(windows, test))]
//! Open/close staging for the Scarlett packed records and per-view masks.
//!
//! Both spans have holes. 4f69c60 can reserve a record and return without
//! writing it. 501ea20 initializes only +a0..+5c0, and 527ad90 leaves holes
//! in that initialized tail. Its prefix stores are all-or-none. Leave
//! inactive prefixes on the GPU for taken UAVs. A full upload instead
//! requires an authoritative seed, never a previous CPU generation.

use std::{collections::HashMap, ptr, slice, sync::Mutex};

const PACKED_STRIDE: usize = 0x54;
const VIEW_COUNT: usize = 0x80;
const VIEW_STRIDE: usize = 0x5c0;
const VIEW_BYTES: usize = VIEW_COUNT * VIEW_STRIDE;
const FIRST_VIEW_BYTES: usize = 0x1770;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Span {
    PackedRecords,
    ViewRecords,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Error {
    Busy,
    Absent,
    Allocation,
    Lock,
    Layout,
    Seed,
    Workers,
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Block([u8; 32]);

struct Staging {
    storage: Vec<Block>,
    len: usize,
}

// Close may run on a different worker. Never hold this lock across a
// seed, guest callback, or copy. Both streams initialize every live byte.
static SPARES: Mutex<Vec<Vec<Block>>> = Mutex::new(Vec::new());
impl Drop for Staging {
    fn drop(&mut self) {
        let mut spares = SPARES.lock().unwrap();
        if spares.len() < 8 && self.storage.capacity() <= (2 << 20) / 32 {
            spares.push(std::mem::take(&mut self.storage));
        }
    }
}

impl Staging {
    fn new(len: usize) -> Result<Self, Error> {
        let blocks = len.div_ceil(32);
        let mut storage = {
            let mut spares = SPARES.lock().unwrap();
            spares
                .iter()
                .position(|v| v.len() == blocks)
                .map(|i| spares.swap_remove(i))
                .unwrap_or_default()
        };
        storage
            .try_reserve_exact(blocks - storage.len())
            .map_err(|_| Error::Allocation)?;
        storage.resize(blocks, Block([0; 32]));
        Ok(Self { storage, len })
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.storage.as_mut_ptr().cast()
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: Block has no padding, and len is bounded by the allocation.
        unsafe { slice::from_raw_parts_mut(self.as_mut_ptr(), self.len) }
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: The caller has joined the title work using this allocation.
        unsafe { slice::from_raw_parts(self.storage.as_ptr().cast(), self.len) }
    }

    fn seeded(len: usize, seed: impl FnOnce(&mut [u8]) -> bool) -> Result<Self, Error> {
        let mut staging = Self::new(len)?;
        if len != 0 && !seed(staging.bytes_mut()) {
            return Err(Error::Seed);
        }
        Ok(staging)
    }
}

// A lease exposes only a destination operation. The pointer is never turned
// into a Rust reference, a readable slice, or a seed source.
struct WriteLease {
    destination: usize,
    capacity: usize,
}

impl WriteLease {
    fn publish(&self, bytes: &[u8]) -> Result<(), Error> {
        if bytes.len() > self.capacity || (self.destination == 0 && !bytes.is_empty()) {
            return Err(Error::Layout);
        }
        if !bytes.is_empty() {
            // SAFETY: The retail lease covers the destination. Staging is
            // independently allocated and cannot overlap this mapping.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), self.destination as *mut u8, bytes.len());
            }
        }
        // Both staged and neighboring direct stores must retire before unlock.
        unsafe { std::arch::x86_64::_mm_sfence() };
        Ok(())
    }

    #[cfg(test)]
    fn read(&self) -> ! {
        panic!("CPU read from write-only GPU lease");
    }
}

/// The host owns a snapshot of the precise backing selected at open.
/// Worker jobs only modify the initialized tail, so the read can finish
/// at the join rather than blocking the open job.
pub trait ViewSeed: Send {
    fn completed(&self) -> Option<&[u8]>;
}

/// Only the pinned retail host can replace the normal whole-buffer unlock.
pub trait ViewWriter: Send {
    fn valid(&self) -> bool;
    /// # Safety
    /// The caller owns this restored lock through the retail unlock.
    unsafe fn unlock(&self, record: usize, bytes: &[u8], spans: &[(usize, usize)]) -> bool;
}

pub enum ViewPlan {
    Full(Box<dyn ViewSeed>),
    Partial(Box<dyn ViewWriter>),
}

// All exits before 527af2c leave the prefix alone. From there through
// 527b1ba the stores cover [0,a0) without branching or loading from RSI.
// 527b061 unconditionally stores 1.0 at +3c on that path. Open clears
// the staging prefix and workers only touch the tail. This is a write
// witness, independent of the prior GPU value, even if it was also 1.0.
fn view_spans(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(VIEW_COUNT);
    for (i, row) in bytes.chunks_exact(VIEW_STRIDE).enumerate() {
        let base = i * VIEW_STRIDE;
        let active = row[0x3c..0x40] == 1f32.to_le_bytes();
        if active && let Some(last) = spans.last_mut() {
            last.1 = base + VIEW_STRIDE;
        } else {
            let skip = if active { 0 } else { 0xa0 };
            spans.push((base + skip, base + VIEW_STRIDE));
        }
    }
    spans
}

struct Window {
    pending: Option<ViewPlan>,
    staging: Staging,
    lease: WriteLease,
}

impl Window {
    fn finish_seed(&mut self) -> Result<(), Error> {
        if let Some(ViewPlan::Full(seed)) = &self.pending {
            let src = seed
                .completed()
                .filter(|s| s.len() == VIEW_BYTES)
                .ok_or(Error::Seed)?;
            // 3afac8 writes +c0 and 3afc54 advances to +1c0 for the
            // mask. Only the fallback whole-buffer upload needs prior bytes.
            for (record, prior) in self
                .staging
                .bytes_mut()
                .chunks_exact_mut(VIEW_STRIDE)
                .zip(src.chunks_exact(VIEW_STRIDE))
            {
                record[..0xa0].copy_from_slice(&prior[..0xa0]);
            }
        }
        Ok(())
    }
}

struct Entry {
    rings: [usize; 3],
    window: Option<Window>,
}

#[derive(Default)]
struct Windows(Mutex<HashMap<usize, Entry>>);

impl Windows {
    fn reserve(&self, owner: usize, rings: [usize; 3]) -> Result<(), Error> {
        let mut active = self.0.lock().unwrap();
        if active.contains_key(&owner)
            || rings.iter().enumerate().any(|(i, &ring)| {
                ring != 0
                    && (rings[..i].contains(&ring)
                        || active.values().any(|entry| entry.rings.contains(&ring)))
            })
        {
            return Err(Error::Busy);
        }
        active.try_reserve(1).map_err(|_| Error::Allocation)?;
        active.insert(
            owner,
            Entry {
                rings,
                window: None,
            },
        );
        Ok(())
    }

    fn publish(&self, owner: usize, window: Window) {
        self.0.lock().unwrap().get_mut(&owner).unwrap().window = Some(window);
    }

    fn take(&self, owner: usize) -> Result<Window, Error> {
        self.0
            .lock()
            .unwrap()
            .get_mut(&owner)
            .and_then(|entry| entry.window.take())
            .ok_or(Error::Absent)
    }

    fn release(&self, owner: usize) {
        self.0.lock().unwrap().remove(&owner);
    }
}

// Match 501eb50..501ebe2. SIMD source constants come from the pinned image.
fn init_view(record: &mut [u8], rng: &mut u64, vector: &[u8; 32], one: [u8; 4]) {
    *rng = (*rng as u32 as u64) * 0x5cdc_faa7 + (*rng >> 32);
    record[0xa0..0xa8].fill(0);
    record[0xa8..0xac].copy_from_slice(&(*rng as u32).to_le_bytes());
    record[0xac..0xb0].fill(0xff);
    record[0xb0..0xb4].fill(0);
    record[0xb4..0xb8].fill(0xff);
    record[0xb8..0xd8].copy_from_slice(vector);
    for word in record[0xd8..0x1c0].chunks_exact_mut(4) {
        word.copy_from_slice(&one);
    }
    record[0x1c0..VIEW_STRIDE].fill(0);
}

#[cfg(any(windows, test))]
mod native {
    use super::*;
    use std::sync::{
        OnceLock,
        atomic::{AtomicI32, Ordering},
    };

    const VIEW_TABLE: usize = 0xab1a688;
    const VIEW_LOCK: usize = 0xab1a6c8;
    const VIEW_OBJECTS: usize = 0xaaf4228;
    const LOCK_RVA: usize = 0x4db7900;
    const UNLOCK_RVA: usize = 0x4e8abd0;
    const MEMBERS: [(usize, usize, usize); 3] = [
        (0x20, 8, PACKED_STRIDE),
        (0x78, 0x18, 0x20),
        (0xd0, 0x28, 0x10),
    ];

    /// Host prerequisites for opting into the offline detour set.
    #[repr(C)]
    pub struct Host {
        pub title_base: usize,
        /// Save untouched allocation seeds before Map invalidates zero provenance.
        pub prepare: Option<unsafe extern "win64" fn(usize)>,
        /// Refresh the packed CPU mirror before unlocking the selected member.
        pub published: Option<unsafe extern "win64" fn(usize, u32, *const u8, usize)>,
        /// Copy exactly len bytes of the selected resource/subresource and
        /// logical lock span into dst from completed cacheable storage. The
        /// resource is the lock record's +30, not the ring wrapper. No CPU
        /// access to a WC mapping is permitted, including on a cache miss.
        /// The UAV can require a fence-complete readback of the same backing.
        pub seed: unsafe extern "win64" fn(Span, usize, u32, *mut u8, usize) -> u8,
        /// Confirm the graph has joined all producers using the published
        /// view pointers before either view lease is closed.
        pub view_workers_joined: unsafe extern "win64" fn() -> u8,
        /// Rust-only host hook, never stored in the HAL ABI table.
        pub capture_view: Option<unsafe fn(usize, u32, usize, usize) -> Option<ViewPlan>>,
    }

    struct Runtime {
        host: Host,
        windows: Windows,
    }

    static RUNTIME: OnceLock<Runtime> = OnceLock::new();

    /// Register the host for all four detours.
    ///
    /// # Safety
    /// Install before any entry is reachable, for the exact input image in
    /// the manifest. The host must synchronize GPU retirement, supply
    /// authoritative bytes for the selected backing including on its first
    /// use, and guarantee the retail producer happens-before relationships.
    /// Distinct ring wrappers must not refer to concurrently leased backing.
    /// The title image and callbacks must remain valid for the process.
    pub unsafe fn install(host: Host) -> Result<(), Host> {
        RUNTIME
            .set(Runtime {
                host,
                windows: Windows::default(),
            })
            .map_err(|runtime| runtime.host)
    }

    unsafe fn load<T: Copy>(addr: usize) -> T {
        // SAFETY: The caller supplies the address of an initialized title field.
        unsafe { ptr::read_unaligned(addr as *const T) }
    }

    unsafe fn store<T>(addr: usize, value: T) {
        // SAFETY: The caller owns this live title field for this write.
        unsafe { ptr::write_unaligned(addr as *mut T, value) }
    }

    struct Mapped<'a> {
        runtime: &'a Runtime,
        record: usize,
        lease: WriteLease,
        // The raw title record stays in place. Only global view +0 is
        // temporarily overridden, and Drop restores it before retail unlock.
        local_unlock: bool,
    }

    impl Mapped<'_> {
        fn keep(self) {
            std::mem::forget(self);
        }
    }

    impl Drop for Mapped<'_> {
        fn drop(&mut self) {
            // SAFETY: Each Mapped owns one successfully acquired retail lock.
            unsafe {
                store(self.record, self.lease.destination);
                self.runtime.unlock(self.record, self.local_unlock);
            }
        }
    }

    impl Runtime {
        fn addr(&self, rva: usize) -> usize {
            self.host.title_base + rva
        }

        unsafe fn call<F: Copy>(&self, rva: usize) -> F {
            // SAFETY: Each call site supplies the pinned callee's Win64 ABI.
            unsafe { std::mem::transmute_copy(&self.addr(rva)) }
        }

        unsafe fn unlock(&self, record: usize, local_copy: bool) {
            // SAFETY: Caller owns the lock record. 1ccd50 passes a 0x40-byte
            // local copy. 527ace0 passes the global lock record directly.
            unsafe {
                let unlock: unsafe extern "win64" fn(usize) = self.call(UNLOCK_RVA);
                if local_copy {
                    let mut copy = [std::mem::MaybeUninit::<Block>::uninit(); 2];
                    ptr::copy_nonoverlapping(record as *const u8, copy.as_mut_ptr().cast(), 0x40);
                    unlock(copy.as_mut_ptr() as usize);
                } else {
                    unlock(record);
                }
            }
        }

        unsafe fn map(
            &self,
            ring: usize,
            record: usize,
            local_unlock: bool,
        ) -> Result<Mapped<'_>, Error> {
            // SAFETY: ring and record are the same inputs as the paired title open.
            unsafe {
                let lock: unsafe extern "win64" fn(usize, usize) -> u8 = self.call(LOCK_RVA);
                if ring == 0 || lock(ring, record) == 0 {
                    return Err(Error::Lock);
                }
                let descriptor = load::<usize>(ring);
                if descriptor == 0 {
                    self.unlock(record, local_unlock);
                    return Err(Error::Layout);
                }
                let capacity =
                    (load::<u16>(descriptor + 0xc) as u32 & 0xfff)
                        .wrapping_mul(load::<u32>(descriptor + 8));
                store(record + 8, capacity);
                store(record + 12, capacity);
                Ok(Mapped {
                    runtime: self,
                    record,
                    lease: WriteLease {
                        destination: load(record),
                        capacity: capacity as usize,
                    },
                    local_unlock,
                })
            }
        }

        unsafe fn staged(&self, span: Span, map: &Mapped<'_>, len: usize) -> Result<Window, Error> {
            if len > map.lease.capacity || (len != 0 && map.lease.destination == 0) {
                return Err(Error::Layout);
            }
            // SAFETY: The callback inspects only live lock metadata. The WC
            // destination is never a seed or the source of a GPU upload.
            let wrapper = unsafe { load(map.record + 0x30) };
            let sub = unsafe { load(map.record + 0x38) };
            let (staging, pending) = if let (Span::ViewRecords, Some(capture)) =
                (span, self.host.capture_view)
            {
                let seed = unsafe { capture(wrapper, sub, map.record, len) }.ok_or(Error::Seed)?;
                let mut staging = Staging::new(len)?;
                for record in staging.bytes_mut().chunks_exact_mut(VIEW_STRIDE) {
                    record[..0xa0].fill(0);
                }
                (staging, Some(seed))
            } else {
                let staging = Staging::seeded(len, |bytes| unsafe {
                    (self.host.seed)(span, wrapper, sub, bytes.as_mut_ptr(), bytes.len()) != 0
                })?;
                (staging, None)
            };
            Ok(Window {
                staging,
                pending,
                lease: WriteLease {
                    destination: map.lease.destination,
                    capacity: map.lease.capacity,
                },
            })
        }

        unsafe fn packed_open(&self, owner: usize) -> Result<(), Error> {
            // SAFETY: Pinned 1cc900 layout, exclusively owned by this caller.
            unsafe {
                let layout = load::<usize>(owner);
                let rings = MEMBERS.map(|(_, offset, _)| load(layout + offset));
                self.windows.reserve(owner, rings)?;
                let result = (|| {
                    let mut maps = Vec::with_capacity(3);
                    for ((slot, ring_offset, stride), ring) in MEMBERS.into_iter().zip(rings) {
                        let link = layout + ring_offset;
                        let limit = load::<u32>(link + 8);
                        store(owner + slot + 8, 0u32);
                        store(owner + slot + 0xc, limit);
                        store(owner + slot + 0x50, link);
                        // Only the first packed stream is CPU read-modify-write.
                        // The other streams are write-only and view UAVs need
                        // the current GPU generation, never a CPU snapshot.
                        if slot == 0x20
                            && ring != 0
                            && let Some(prepare) = self.host.prepare
                        {
                            prepare(ring);
                        }
                        let map = self.map(ring, owner + slot + 0x10, true)?;
                        let len = record_len(limit, stride)?;
                        if len > map.lease.capacity || (len != 0 && map.lease.destination == 0) {
                            return Err(Error::Layout);
                        }
                        maps.push(map);
                    }
                    let len = record_len(load(owner + 0x2c), PACKED_STRIDE)?;
                    let mut window = self.staged(Span::PackedRecords, &maps[0], len)?;
                    let staging = window.staging.as_mut_ptr() as usize;
                    self.windows.publish(owner, window);
                    store(owner + 0x20, staging);
                    store(owner + 0x78, maps[1].lease.destination);
                    store(owner + 0xd0, maps[2].lease.destination);
                    for map in maps {
                        map.keep();
                    }
                    Ok(())
                })();
                if result.is_err() {
                    for (slot, _, _) in MEMBERS {
                        store(owner + slot, 0usize);
                    }
                    self.windows.release(owner);
                }
                result
            }
        }

        unsafe fn packed_close(&self, owner: usize, context: usize) -> Result<(), Error> {
            // SAFETY: The retail caller has finished all uses of this owner.
            unsafe {
                let window = self.windows.take(owner)?;
                let active = record_len(load(owner + 0x28), PACKED_STRIDE);
                let result = active.and_then(|len| {
                    let bytes = window.staging.bytes().get(..len).ok_or(Error::Layout)?;
                    window.lease.publish(bytes)?;
                    if let Some(publish) = self.host.published {
                        publish(
                            load(owner + 0x60),
                            load(owner + 0x68),
                            bytes.as_ptr(),
                            bytes.len(),
                        );
                    }
                    Ok(())
                });
                if result.is_err() {
                    std::arch::x86_64::_mm_sfence();
                }
                for (slot, _, _) in MEMBERS {
                    let link = load::<usize>(owner + slot + 0x50);
                    store(link + 12, load::<u32>(owner + slot + 8));
                    self.unlock(owner + slot + 0x10, true);
                    store(owner + slot, 0usize);
                    if result.is_ok() {
                        self.packed_transition(load(link), context);
                    }
                }
                self.windows.release(owner);
                result
            }
        }

        unsafe fn packed_transition(&self, ring: usize, context: usize) {
            // SAFETY: Same member selection and transition as 1ccd87..1ccdab.
            unsafe {
                let select: unsafe extern "win64" fn(usize) -> u32 = self.call(0x4e6cf90);
                let resource = load::<usize>(ring + select(ring) as usize * 8);
                if resource != 0
                    && load::<u16>(resource + 0x12).wrapping_sub(1)
                        < load::<u16>(self.addr(0xa943ab8))
                {
                    let transition: unsafe extern "win64" fn(usize, u8, usize, *const u16, u16) =
                        self.call(0x4dbce00);
                    store(context + 0x121a4, 1u8);
                    transition(context, 0, resource, [u16::MAX; 3].as_ptr(), 0x103);
                }
            }
        }

        unsafe fn view_open(&self) -> Result<(), Error> {
            // SAFETY: The title graph grants exclusive access to the global
            // descriptors until the pointers are published to its workers.
            unsafe {
                let first = self.addr(VIEW_TABLE);
                let owner = self.addr(VIEW_LOCK);
                let first_ring = load(self.addr(0xab1a5c0));
                let second_ring = load(self.addr(0xab1a5b8));
                self.windows.reserve(owner, [first_ring, second_ring, 0])?;
                let result = (|| {
                    let predicate: unsafe extern "win64" fn() -> u8 = self.call(0x4f7b6a0);
                    let scale = if load::<u8>(self.addr(0xabbe2e0)) == 0
                        && predicate() == 0
                        && load::<u8>(self.addr(0xabbe2e1)) != 1
                    {
                        load::<u32>(self.addr(0xabbef4c))
                    } else {
                        0
                    };
                    store(self.addr(0xab2b928), scale);
                    let old_count = self.exchange_zero(0xab1a5fc);
                    store(first, 0usize);
                    store(owner, 0usize);
                    for rva in [0xab1a620, 0xab1a648, 0xab1a670] {
                        store(self.addr(rva), 0u128);
                    }
                    store(self.addr(0xab1a680), 0u32);
                    let reset: unsafe extern "win64" fn(i32) = self.call(0x164480);
                    reset(old_count);

                    let first_map = self.map(first_ring, first, false)?;
                    if first_map.lease.destination == 0
                        || first_map.lease.capacity < FIRST_VIEW_BYTES
                    {
                        return Err(Error::Layout);
                    }
                    let second_map = self.map(second_ring, owner, false)?;
                    let mut window = self.staged(Span::ViewRecords, &second_map, VIEW_BYTES)?;
                    ptr::write_bytes(
                        first_map.lease.destination as *mut u8,
                        0xff,
                        FIRST_VIEW_BYTES,
                    );

                    let initialize: unsafe extern "win64" fn(usize) = self.call(0x501ec70);
                    let vector = load(self.addr(0x6176060));
                    let one = load(self.addr(0x5fc6ed8));
                    for (index, record) in window
                        .staging
                        .bytes_mut()
                        .chunks_exact_mut(VIEW_STRIDE)
                        .enumerate()
                    {
                        let mut rng = load(self.addr(0x90a2c60));
                        init_view(record, &mut rng, &vector, one);
                        store(self.addr(0x90a2c60), rng);
                        initialize(load(self.addr(VIEW_OBJECTS) + index * 8));
                    }
                    let aggregate: unsafe extern "win64" fn() = self.call(0x501ed40);
                    aggregate();
                    let next = 1u32.wrapping_sub(load(self.addr(0xab02ff8)));
                    if next > 1 {
                        return Err(Error::Layout);
                    }
                    store(self.addr(0xab02ff8), next);
                    self.exchange_zero(0xaaf6ddc + next as usize * 0x2008);
                    self.exchange_zero(0xaafadec + next as usize * 0x4108);

                    let staging = window.staging.as_mut_ptr() as usize;
                    self.windows.publish(owner, window);
                    store(owner, staging);
                    first_map.keep();
                    second_map.keep();
                    Ok(())
                })();
                if result.is_err() {
                    store(first, 0usize);
                    store(owner, 0usize);
                    self.windows.release(owner);
                }
                result
            }
        }

        unsafe fn exchange_zero(&self, rva: usize) -> i32 {
            // SAFETY: These aligned title counters are shared through atomic xchg.
            unsafe { AtomicI32::from_ptr(self.addr(rva) as *mut i32).swap(0, Ordering::SeqCst) }
        }

        unsafe fn view_close(&self) -> Result<(), Error> {
            // SAFETY: Check the host's join before reading or retiring staging.
            unsafe {
                if (self.host.view_workers_joined)() == 0 {
                    return Err(Error::Workers);
                }
                let first = self.addr(VIEW_TABLE);
                let owner = self.addr(VIEW_LOCK);
                let mut window = self.windows.take(owner)?;
                std::arch::x86_64::_mm_sfence();
                self.unlock(first, false);
                store(first, 0usize);

                // Never run the normal whole-buffer unlock on a failed
                // snapshot or a retired target. Its wrapper may already
                // name a replacement. This void ABI fails fatally.
                let fail = |error| {
                    store(owner, 0usize);
                    self.windows.release(owner);
                    Err(error)
                };
                if let Err(error) = window.finish_seed() {
                    return fail(error);
                }
                let finalize: unsafe extern "win64" fn(usize, *mut u8) = self.call(0x527ad90);
                let staging = window.staging.as_mut_ptr();
                for index in 0..VIEW_COUNT {
                    finalize(
                        load(self.addr(VIEW_OBJECTS) + index * 8),
                        staging.add(index * VIEW_STRIDE),
                    );
                }
                let bytes = window.staging.bytes();
                let destination = window.lease.destination;
                let result = if let Some(ViewPlan::Partial(writer)) = &window.pending {
                    // Revalidate after the final guest call, before writing
                    // even one byte or dereferencing the restored lock.
                    if !writer.valid() {
                        return fail(Error::Seed);
                    }
                    // staged() validated the whole lease. Publish the same
                    // spans to title memory and the separate, GPU-owned copy.
                    let spans = view_spans(bytes);
                    for &(start, end) in &spans {
                        ptr::copy_nonoverlapping(
                            bytes.as_ptr().add(start),
                            (destination as *mut u8).add(start),
                            end - start,
                        );
                    }
                    std::arch::x86_64::_mm_sfence();
                    store(owner, destination);
                    writer
                        .unlock(owner, bytes, &spans)
                        .then_some(())
                        .ok_or(Error::Seed)
                } else {
                    let result = window.lease.publish(bytes);
                    store(owner, destination);
                    self.unlock(owner, false);
                    result
                };
                store(owner, 0usize);
                if result.is_err() {
                    self.windows.release(owner);
                    return result;
                }

                for rva in [0x445780, 0x446940, 0x445800, 0x445c00] {
                    let finish: unsafe extern "win64" fn() = self.call(rva);
                    finish();
                }
                let start = load::<usize>(self.addr(0xab1a670));
                if start != 0 {
                    let count =
                        load::<u32>(self.addr(0xab1a680)).wrapping_add(load(self.addr(0xab1a67c)));
                    let finish: unsafe extern "win64" fn(usize, usize, usize) =
                        self.call(0x39e29f0);
                    finish(start, start + count as usize * 8, count as usize);
                }
                self.windows.release(owner);
                Ok(())
            }
        }
    }

    fn runtime() -> &'static Runtime {
        RUNTIME
            .get()
            .unwrap_or_else(|| crate::m6_bridge::fatal("missing escaped host"))
    }

    fn require(result: Result<(), Error>) {
        // These void title entries offer no status branch. Returning after a
        // failed open would allow the next retail producer to dereference a
        // cleared pointer. Each partial open releases acquired mappings first.
        if let Err(error) = result {
            crate::m6_bridge::fatal(format_args!("escaped staging {error:?}"));
        }
    }

    /// ABI mirrors 1cc900. The host must be installed and the owner valid.
    pub unsafe extern "win64" fn m6_escaped_rmw_1cc900(owner: usize) {
        crate::m6_bridge::entry(4, || {
            require(unsafe { runtime().packed_open(owner) });
        });
    }

    /// ABI mirrors 1ccd50. owner is open and context is the live command context.
    pub unsafe extern "win64" fn m6_escaped_rmw_1ccd50(owner: usize, context: usize) {
        crate::m6_bridge::entry(5, || {
            require(unsafe { runtime().packed_close(owner, context) });
        });
    }

    /// ABI mirrors 501ea20. The retail open job must own the globals.
    pub unsafe extern "win64" fn m6_escaped_rmw_501ea20() {
        crate::m6_bridge::entry(6, || {
            require(unsafe { runtime().view_open() });
        });
    }

    /// ABI mirrors 527ace0. The host must verify completion of all producers.
    pub unsafe extern "win64" fn m6_escaped_rmw_527ace0() {
        crate::m6_bridge::entry(7, || {
            require(unsafe { runtime().view_close() });
        });
    }
    #[cfg(all(test, any(target_os = "linux", windows)))]
    mod tests {
        use super::*;

        const IMAGE_LEN: usize = 0x0ac0_0000;
        const PACKED_RMW_PREFIX: &[u8] = &[
            0x41, 0x54, 0x56, 0x41, 0x56, // push r12, rsi, r14
            0x49, 0x89, 0xcc, 0x48, 0x89, 0xd6, 0x45, 0x89, 0xc6, 0xba, 0, 0, 0xf0,
            0xff, // edx = fff00000
        ];
        const PACKED_RMW_ADAPTER_RVA: usize = 0xeb095 - PACKED_RMW_PREFIX.len();

        thread_local! {
            static SORT_ARGS: std::cell::Cell<Option<[usize; 3]>> = const { std::cell::Cell::new(None) };
        }

        struct Oracle(usize);

        impl Oracle {
            fn retail() -> Option<Self> {
                #[cfg(windows)]
                let path = r"C:\fixtures\re-db\scarlett.exe";
                #[cfg(target_os = "linux")]
                let path = "./fixtures/re-db/scarlett.exe";
                let pe = match std::fs::read(path) {
                    Ok(pe) => pe,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        eprintln!("Scarlett oracle fixture unavailable at {path}");
                        return None;
                    }
                    Err(error) => panic!("Scarlett oracle fixture: {error}"),
                };
                assert_eq!(pe.len(), 120181760);
                assert_eq!(
                    &pe[0x501ea20 - 0xc00..0x501ea20 - 0xc00 + 9],
                    &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28]
                );

                // SAFETY: The test owns the anonymous memory and all copied spans.
                unsafe {
                    let image = Self(oracle_memory::allocate());
                    for (begin, end) in [
                        (0x1cc900, 0x1cca1e),
                        (0x1ccd50, 0x1ccf05),
                        (0x2921920, 0x29223b7),
                        (0x501ea20, 0x501ec6c),
                        (0x527ace0, 0x527b37c),
                        (0x3afd0d, 0x3afd3a),
                    ] {
                        image.code(begin, &pe[begin - 0xc00..end - 0xc00]);
                    }
                    for (begin, len) in [
                        (0x6176060, 32),
                        (0x5fc6ed8, 4),
                        (0x6159c90, 16),
                        (0x6759904, 16),
                    ] {
                        let off = begin - 0x5f41000 + 0x5f3fe00;
                        image.code(begin, &pe[off..off + len]);
                    }
                    // Win64 adapters for the captured interior instruction slices.
                    image.code(PACKED_RMW_ADAPTER_RVA, PACKED_RMW_PREFIX);
                    image.code(0xeb095, &pe[0xeb095 - 0xc00..0xeb0ae - 0xc00]);
                    image.code(0xeb0ae, &[0x41, 0x5e, 0x5e, 0x41, 0x5c, 0xc3]);
                    let bitset_prefix = [
                        0x57, 0x49, 0x89, 0xca, 0x4c, 0x89, 0xc7, 0x41, 0x89, 0xd0, 0xba, 1, 0, 0,
                        0, 0xc4, 0xe2, 0x39, 0xf7, 0xd2, // shlx edx,edx,r8d
                        0x41, 0xc1, 0xe8, 5, 0x45, 0x89, 0xc1,
                    ];
                    image.code(0x3afd0d - bitset_prefix.len(), &bitset_prefix);
                    image.code(0x3afd3a, &[0x5f, 0xc3]);

                    image.jump(LOCK_RVA, mock_lock as *const () as usize);
                    image.jump(UNLOCK_RVA, mock_unlock as *const () as usize);
                    image.jump(0x5f40580, mock_memset as *const () as usize);
                    for rva in [
                        0x4f7b6a0, 0x164480, 0x501ec70, 0x501ed40, 0x4ee1290, 0x4e6cf90,
                    ] {
                        image.code(rva, &[0x31, 0xc0, 0xc3]);
                    }
                    for rva in [0x445780, 0x446940, 0x445800] {
                        image.code(rva, &[0xc3]);
                    }
                    // Poison volatile R8 before the sort call in both close paths.
                    image.code(0x445c00, &[0x45, 0x31, 0xc0, 0xc3]);
                    image.jump(0x39e29f0, record_sort as *const () as usize);
                    // Simulate the downstream object lookup succeeding. 527ad90
                    // and its first handle checks still execute the retail bytes.
                    image.code(0x527b390, &[0xb8, 1, 0, 0, 0, 0xc3]);
                    Some(image)
                }
            }

            fn runtime(&self) -> Runtime {
                Runtime {
                    host: Host {
                        title_base: self.0,
                        prepare: None,
                        published: None,
                        seed: mock_seed,
                        view_workers_joined: joined,
                        capture_view: Some(mock_capture_view),
                    },
                    windows: Windows::default(),
                }
            }

            unsafe fn code(&self, rva: usize, bytes: &[u8]) {
                assert!(rva + bytes.len() <= IMAGE_LEN);
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), (self.0 + rva) as *mut u8, bytes.len())
                }
            }

            unsafe fn jump(&self, rva: usize, destination: usize) {
                let mut thunk = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                thunk[6..].copy_from_slice(&destination.to_le_bytes());
                unsafe { self.code(rva, &thunk) }
            }

            unsafe fn put<T>(&self, rva: usize, value: T) {
                unsafe { store(self.0 + rva, value) }
            }
        }

        impl Drop for Oracle {
            fn drop(&mut self) {
                unsafe { oracle_memory::free(self.0) }
            }
        }

        mod oracle_memory {
            use super::*;

            #[cfg(windows)]
            pub unsafe fn allocate() -> usize {
                use windows_sys::Win32::System::Memory::{
                    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
                };
                let addr = unsafe {
                    VirtualAlloc(
                        ptr::null(),
                        IMAGE_LEN,
                        MEM_COMMIT | MEM_RESERVE,
                        PAGE_EXECUTE_READWRITE,
                    )
                };
                assert!(!addr.is_null());
                addr as usize
            }

            #[cfg(windows)]
            pub unsafe fn free(addr: usize) {
                use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
                assert_ne!(unsafe { VirtualFree(addr as *mut _, 0, MEM_RELEASE) }, 0);
            }

            #[cfg(target_os = "linux")]
            unsafe extern "C" {
                fn mmap(
                    addr: usize,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: isize,
                ) -> usize;
                fn munmap(addr: usize, len: usize) -> i32;
            }

            #[cfg(target_os = "linux")]
            pub unsafe fn allocate() -> usize {
                let addr = unsafe { mmap(0, IMAGE_LEN, 7, 0x22, -1, 0) };
                assert_ne!(addr, usize::MAX);
                addr
            }

            #[cfg(target_os = "linux")]
            pub unsafe fn free(addr: usize) {
                assert_eq!(unsafe { munmap(addr, IMAGE_LEN) }, 0);
            }
        }

        struct Buffer {
            descriptor: Box<[usize; 12]>,
            wrapper: Box<[usize; 7]>,
            gpu: Vec<u8>,
            seed: Vec<u8>,
        }

        impl Buffer {
            fn new(stride: usize, count: usize, bytes: u8) -> Self {
                let mut gpu = vec![bytes; stride * count];
                let seed = gpu.clone();
                let mut descriptor = Box::new([0; 12]);
                descriptor[1] = count | stride << 32;
                descriptor[7] = gpu.as_mut_ptr() as usize;
                descriptor[8] = seed.as_ptr() as usize;
                let mut wrapper = Box::new([0; 7]);
                wrapper[0] = descriptor.as_ptr() as usize;
                Self {
                    descriptor,
                    wrapper,
                    gpu,
                    seed,
                }
            }

            fn ring(&self) -> usize {
                self.wrapper.as_ptr() as usize
            }

            fn reset(&mut self, seed: u8) {
                self.gpu.fill(seed);
                self.seed.fill(seed);
            }
        }

        unsafe extern "win64" fn mock_lock(ring: usize, record: usize) -> u8 {
            unsafe {
                let mut descriptor = load::<usize>(ring);
                if descriptor == 0 {
                    descriptor = load(ring + 8);
                }
                if descriptor == 0 || load::<usize>(descriptor + 0x50) != 0 {
                    return 0;
                }
                store(record, load::<usize>(descriptor + 0x38));
                store(record + 0x30, descriptor);
                store(descriptor + 0x58, load::<usize>(descriptor + 0x58) + 1);
                1
            }
        }

        unsafe extern "win64" fn mock_unlock(record: usize) {
            unsafe {
                let descriptor = load::<usize>(record + 0x30);
                store(descriptor + 0x58, load::<usize>(descriptor + 0x58) - 1);
            }
        }

        struct TestView(Vec<u8>);
        impl ViewSeed for TestView {
            fn completed(&self) -> Option<&[u8]> {
                Some(&self.0)
            }
        }
        fn mock_capture_view(resource: usize, sub: u32, _: usize, len: usize) -> Option<ViewPlan> {
            let mut bytes = vec![0; len];
            let ok =
                unsafe { mock_seed(Span::ViewRecords, resource, sub, bytes.as_mut_ptr(), len) };
            (ok != 0).then(|| ViewPlan::Full(Box::new(TestView(bytes))))
        }

        unsafe extern "win64" fn mock_seed(
            _: Span,
            resource: usize,
            _: u32,
            out: *mut u8,
            len: usize,
        ) -> u8 {
            unsafe {
                let seed = load::<usize>(resource + 0x40);
                assert_ne!(seed, load::<usize>(resource + 0x38));
                if seed == 0 {
                    return 0;
                }
                ptr::copy_nonoverlapping(seed as *const u8, out, len);
                1
            }
        }

        unsafe extern "win64" fn mock_memset(dest: *mut u8, value: u8, len: usize) -> *mut u8 {
            unsafe { ptr::write_bytes(dest, value, len) };
            dest
        }

        unsafe extern "win64" fn joined() -> u8 {
            1
        }
        unsafe extern "win64" fn final_object(object: usize) -> usize {
            unsafe { load(object + 0x18) }
        }

        extern "win64" fn record_sort(start: usize, end: usize, count: usize) {
            SORT_ARGS.set(Some([start, end, count]));
        }

        fn packed_layout(buffers: &[Buffer; 3]) -> Box<[usize; 8]> {
            let mut layout = Box::new([0; 8]);
            for (index, buffer) in buffers.iter().enumerate() {
                layout[1 + index * 2] = buffer.ring();
                layout[2 + index * 2] = 8;
            }
            layout
        }

        unsafe fn packed_producers(runtime: &Runtime, owner: usize, high: u32) {
            unsafe {
                let records = load::<usize>(owner + 0x20);
                let links = load::<usize>(owner + 0x78);
                let tail = load::<usize>(owner + 0xd0);
                // Valid records at 0, 1, 3 with a reserved but unwritten
                // record at 2. Initial stores are whole 0x54-byte records.
                for (index, low) in [(0, 0), (1, 0xfffff), (3, 2)] {
                    ptr::write_bytes(
                        (records + index * PACKED_STRIDE) as *mut u8,
                        index as u8 + 42,
                        PACKED_STRIDE,
                    );
                    store(records + index * PACKED_STRIDE + 0x44, high | low);
                }
                store(owner + 0x28, 4u32);
                store(owner + 0x80, 3u32);
                store(owner + 0xd8, 1u32);
                ptr::write_bytes(links as *mut u8, 0xff, 3 * 0x20);
                ptr::write_bytes(tail as *mut u8, 0x73, 0x10);
                let rmw: unsafe extern "win64" fn(usize, usize, u32) = runtime.call(PACKED_RMW_ADAPTER_RVA);
                rmw(owner, 1, 1);
                // Both nearest vertical neighbors share the current high
                // bits, and point to distinct, valid record and link indices.
                let mut grid = vec![0xdeadu32; 0xd18];
                let mut current = [high | 1, 7, 6];
                for (row, index) in [(6usize, 0u32), (8, 3)] {
                    let cell = 1 + (row * 0x344 + 6 * 0x34) / 4;
                    grid[cell..cell + 3].copy_from_slice(&[high | index, row as u32, 6]);
                }
                let neighbor: unsafe extern "win64" fn(*mut u32, *mut u32, usize, usize) =
                    runtime.call(0x2921920);
                neighbor(grid.as_mut_ptr(), current.as_mut_ptr(), records, links);
                assert_eq!(load::<u32>(records + PACKED_STRIDE + 0x44), high | 1);
                assert_eq!(load::<u32>(links + 0x20), 0);
                assert_eq!(load::<u32>(links + 0x20 + 4), 3);
            }
        }

        #[test]
        fn packed_retail_neighbors_and_partial_open() {
            let Some(image) = Oracle::retail() else {
                return;
            };
            let runtime = image.runtime();
            let mut a = [
                Buffer::new(0x54, 8, 0x27),
                Buffer::new(0x20, 8, 0x11),
                Buffer::new(0x10, 8, 0x12),
            ];
            let mut b = [
                Buffer::new(0x54, 8, 0x27),
                Buffer::new(0x20, 8, 0x11),
                Buffer::new(0x10, 8, 0x12),
            ];
            let mut la = packed_layout(&a);
            let mut lb = packed_layout(&b);
            let mut oa = [0usize; 0x128 / 8];
            let mut ob = [0usize; 0x128 / 8];
            oa[0] = la.as_mut_ptr() as usize;
            ob[0] = lb.as_mut_ptr() as usize;
            let ap = oa.as_mut_ptr() as usize;
            let bp = ob.as_mut_ptr() as usize;
            unsafe {
                b[2].descriptor[10] = 1;
                assert_eq!(runtime.packed_open(bp), Err(Error::Lock));
                assert_eq!(b.each_ref().map(|x| x.descriptor[11]), [0; 3]);
                assert_eq!(ob[4], 0);
                b[2].descriptor[10] = 0;
                let seed = b[0].descriptor[8];
                b[0].descriptor[8] = 0;
                assert_eq!(runtime.packed_open(bp), Err(Error::Seed));
                assert_eq!(b.each_ref().map(|x| x.descriptor[11]), [0; 3]);
                b[0].descriptor[8] = seed;

                let open: unsafe extern "win64" fn(usize) = runtime.call(0x1cc900);
                let close: unsafe extern "win64" fn(usize, usize) = runtime.call(0x1ccd50);
                for generation in 0..2 {
                    // Model alternation with a different physical member and
                    // cacheable seed for each generation.
                    let next_a = Buffer::new(0x54, 8, 0x27 + generation);
                    let next_b = Buffer::new(0x54, 8, 0x27 + generation);
                    assert_ne!(a[0].descriptor[7], next_a.descriptor[7]);
                    assert_ne!(b[0].descriptor[7], next_b.descriptor[7]);
                    store(oa[0] + 8, next_a.ring());
                    store(ob[0] + 8, next_b.ring());
                    a[0] = next_a;
                    b[0] = next_b;
                    open(ap);
                    runtime.packed_open(bp).unwrap();
                    assert_ne!(ob[4], b[0].gpu.as_ptr() as usize);
                    packed_producers(&runtime, ap, 0x1230_0000 + (generation as u32) * 0x100000);
                    packed_producers(&runtime, bp, 0x1230_0000 + (generation as u32) * 0x100000);
                    close(ap, 0);
                    runtime.packed_close(bp, 0).unwrap();
                    for (retail, staged) in a.iter().zip(&b) {
                        assert_eq!(retail.gpu, staged.gpu);
                    }
                    assert_eq!(lb[2] >> 32, 4);
                    assert_eq!(ob[4], 0);
                }
                runtime.packed_open(bp).unwrap();
                runtime.packed_close(bp, 0).unwrap();
                assert_eq!(b[0].gpu, a[0].gpu);
            }
        }

        #[test]
        fn deferred_view_restores_only_prefixes_and_rejects_a_short_snapshot() {
            let mut window = Window {
                staging: Staging::new(VIEW_BYTES).unwrap(),
                pending: Some(ViewPlan::Full(Box::new(TestView(vec![
                    0xab;
                    VIEW_BYTES - 1
                ])))),
                lease: WriteLease {
                    destination: 0,
                    capacity: VIEW_BYTES,
                },
            };
            window.staging.bytes_mut().fill(0x69);
            assert_eq!(window.finish_seed(), Err(Error::Seed));
            assert!(window.staging.bytes().iter().all(|&b| b == 0x69));
            window.pending = Some(ViewPlan::Full(Box::new(TestView(vec![0xab; VIEW_BYTES]))));
            window.finish_seed().unwrap();
            for row in window.staging.bytes().chunks_exact(VIEW_STRIDE) {
                assert!(row[..0xa0].iter().all(|&b| b == 0xab));
                assert!(row[0xa0..].iter().all(|&b| b == 0x69));
            }
        }

        struct PartialView(bool);
        impl ViewWriter for PartialView {
            fn valid(&self) -> bool {
                self.0
            }

            unsafe fn unlock(&self, record: usize, bytes: &[u8], spans: &[(usize, usize)]) -> bool {
                let descriptor = unsafe { load::<usize>(record + 0x30) };
                let dest = unsafe { load::<usize>(descriptor + 0x38) };
                assert_eq!(unsafe { load::<usize>(record) }, dest);
                for (i, row) in bytes.chunks_exact(VIEW_STRIDE).enumerate() {
                    let start = i * VIEW_STRIDE;
                    let covered = |at| spans.iter().any(|&(a, b)| a <= at && at < b);
                    for j in [0, 0x3c, 0x9f, 0xa0, VIEW_STRIDE - 1] {
                        assert_eq!(covered(start + j), i % 2 == 0 || j >= 0xa0);
                    }
                    assert_eq!(
                        row[0x3c..0x40],
                        (if i % 2 == 0 { 1f32 } else { 0f32 }).to_le_bytes()
                    );
                }
                unsafe { mock_unlock(record) };
                true
            }
        }

        #[test]
        fn m6_slot7_spans_merge_adjacent_writes_and_preserve_every_hole() {
            let mut bytes = vec![0; VIEW_BYTES];
            let inactive = view_spans(&bytes);
            assert_eq!(inactive.len(), VIEW_COUNT);
            for (i, &(a, b)) in inactive.iter().enumerate() {
                assert_eq!((a, b), (i * VIEW_STRIDE + 0xa0, (i + 1) * VIEW_STRIDE));
            }
            for row in bytes.chunks_exact_mut(VIEW_STRIDE) {
                row[0x3c..0x40].copy_from_slice(&1f32.to_le_bytes());
            }
            assert_eq!(view_spans(&bytes), [(0, VIEW_BYTES)]);
        }

        #[test]
        fn view_retail_initialization_lanes_and_final_writes() {
            let Some(image) = Oracle::retail() else {
                return;
            };
            let runtime = image.runtime();
            let mut first = Buffer::new(4, FIRST_VIEW_BYTES / 4, 0x93);
            let mut second = Buffer::new(VIEW_STRIDE, VIEW_COUNT, 0x59);
            let mut objects = vec![[0u128; 0x16f0 / 16]; VIEW_COUNT];
            let mut handle_table = [0usize; 7];
            let mut record = [0u128; 16];
            let mut object = [0usize; 4];
            let mut vtable = [0usize; 0x118 / 8];
            let mut final_obj = [0usize; 0x3f0 / 8];
            let mut linked = [0u32; 30];
            let mut sort_list = [0usize; 41];
            let sort_start = sort_list.as_mut_ptr() as usize;
            let source = [0u32, 0, 0, 0x89abcd];
            let handle_flags = 0u32;
            let bitmap = 0u32;
            let rec = record.as_mut_ptr() as usize;
            let obj = object.as_mut_ptr() as usize;
            let final_addr = final_obj.as_mut_ptr() as usize;
            unsafe {
                vtable[0x110 / 8] = final_object as *const () as usize;
                store(obj, vtable.as_ptr() as usize);
                store(obj + 0x18, final_addr);
                store(rec + 0x28, obj);
                store(rec + 0x40, [1.0f32, 0.0, 0.0, 0.0]);
                store(rec + 0x50, [0.0f32, 1.0, 0.0, 0.0]);
                store(rec + 0x60, [0.0f32, 0.0, 1.0, 0.0]);
                store(rec + 0x70, [2.0f32, 8.0, 32.0, 1.0]);
                handle_table[0] = rec;
                handle_table[1] = 0x100;
                handle_table[5] = &handle_flags as *const u32 as usize;
                image.put(0xabbe7c0, handle_table.as_ptr() as usize);
                image.put(0xab75fb0, &bitmap as *const u32 as usize);
                for (i, view) in objects.iter_mut().enumerate() {
                    let addr = view.as_mut_ptr() as usize;
                    image.put(VIEW_OBJECTS + i * 8, addr);
                    store(addr + 0x140c, if i % 2 == 0 { 0u32 } else { 0x1ffff });
                    store(addr + 0x1414, 0x1234u32);
                    store(addr + 0x16b0, [1.0f32, 2.0, 3.0, 4.0]);
                    store(addr + 0x16c0, [9.0f32, 12.0, 15.0, 18.0]);
                }
                store(final_addr + 0x3e0, 1u32);
                store(final_addr + 0x3e4, 0x4567u32);
                store(final_addr + 0x3c0, source.as_ptr() as usize);
                store(final_addr + 0x3c8, linked.as_mut_ptr() as usize);
                image.put(0xab1a5b8, second.ring());
                image.put(0xab1a5c0, first.ring());
                second.descriptor[10] = 1;
                assert_eq!(runtime.view_open(), Err(Error::Lock));
                assert_eq!(first.descriptor[11], 0);
                assert_eq!(load::<usize>(image.0 + VIEW_TABLE), 0);
                assert_eq!(load::<usize>(image.0 + VIEW_LOCK), 0);
                second.descriptor[10] = 0;

                // The lock can select slot 1 even when slot 0 has no descriptor.
                second.wrapper.swap(0, 1);
                assert_eq!(runtime.view_open(), Err(Error::Layout));
                assert_eq!(first.descriptor[11], 0);
                assert_eq!(second.descriptor[11], 0);
                assert_eq!(load::<usize>(image.0 + VIEW_LOCK), 0);
                second.wrapper.swap(0, 1);

                image.put(0xab02ff8, 2u32);
                assert_eq!(runtime.view_open(), Err(Error::Layout));
                assert_eq!(load::<u32>(image.0 + 0xab02ff8), 2);
                assert_eq!(first.descriptor[11], 0);
                assert_eq!(second.descriptor[11], 0);
                assert_eq!(load::<usize>(image.0 + VIEW_TABLE), 0);
                assert_eq!(load::<usize>(image.0 + VIEW_LOCK), 0);

                let open: unsafe extern "win64" fn() = runtime.call(0x501ea20);
                let close: unsafe extern "win64" fn() = runtime.call(0x527ace0);
                let or_bit: unsafe extern "win64" fn(usize, u32, usize) =
                    runtime.call(0x3afd0d - 27);
                for generation in 0..2 {
                    let seed = 0x59 + generation;
                    let next = Buffer::new(VIEW_STRIDE, VIEW_COUNT, seed);
                    assert_ne!(second.descriptor[7], next.descriptor[7]);
                    image.put(0xab1a5b8, next.ring());
                    second = next;
                    let mut expected = Vec::new();
                    for path in 0..3 {
                        let staged = path != 0;
                        let mut runtime = image.runtime();
                        first.reset(0x93);
                        second.reset(seed);
                        // Vary every prior byte across rows and generations.
                        for (j, byte) in second.gpu.iter_mut().enumerate() {
                            *byte = seed.wrapping_add((j ^ (j >> 8)) as u8);
                        }
                        second.seed.copy_from_slice(&second.gpu);
                        if path == 2 {
                            // No seed or readback available on this path.
                            second.descriptor[8] = 0;
                            runtime.host.capture_view = Some(|_, _, _, _| {
                                Some(ViewPlan::Partial(Box::new(PartialView(true))))
                            });
                        }
                        image.put(0x90a2c60, 0x1234_5678_abcd_ef00u64 + generation as u64);
                        image.put(0xab02ff8, generation as u32);
                        if staged {
                            runtime.view_open().unwrap()
                        } else {
                            open()
                        }
                        let base = load::<usize>(image.0 + VIEW_LOCK);
                        assert_eq!(base != second.gpu.as_ptr() as usize, staged);
                        assert_eq!(first.gpu.as_slice(), &[0xff; FIRST_VIEW_BYTES]);
                        for index in [0, VIEW_COUNT - 1] {
                            for row in [0, 63] {
                                let mask = base + index * VIEW_STRIDE + 0x1c0 + row * 16;
                                for lane in 0..4 {
                                    or_bit(mask, lane * 32 + lane + 1, image.0 + 0x6759904);
                                    or_bit(mask, lane * 32 + 31, image.0 + 0x6759904);
                                }
                            }
                        }
                        image.put(0xab1a648, linked.as_ptr() as usize);
                        let tail_count = 16 + u32::from(generation) * 8;
                        let count = (17 + tail_count) as usize;
                        image.put(0xab1a670, sort_start);
                        image.put(0xab1a67c, 17u32);
                        image.put(0xab1a680, tail_count);
                        SORT_ARGS.set(None);
                        if staged {
                            runtime.view_close().unwrap()
                        } else {
                            close()
                        }
                        assert_eq!(
                            SORT_ARGS.take(),
                            Some([sort_start, sort_start + count * 8, count])
                        );
                        assert_eq!(load::<usize>(image.0 + VIEW_LOCK), 0);
                        assert_eq!(linked[5], 0x89abcd);
                        for (index, view) in second.gpu.chunks_exact(VIEW_STRIDE).enumerate() {
                            assert_eq!(
                                view[0xa0..0xa4],
                                if index % 2 == 0 { 0x4567u32 } else { 0 }.to_le_bytes()
                            );
                            if index % 2 != 0 {
                                let start = index * VIEW_STRIDE;
                                assert_eq!(view[..0xa0], second.seed[start..start + 0xa0]);
                            }
                            assert_eq!(view[0x1d0..0x1e0], [0; 16]);
                        }
                        for lane in 0..4 {
                            let offset = 0x1c0 + lane * 4;
                            assert_eq!(
                                second.gpu[offset..offset + 4],
                                (0x8000_0000u32 | 1 << (lane + 1)).to_le_bytes()
                            );
                        }
                        if staged {
                            assert_eq!(second.gpu, expected)
                        } else {
                            expected = second.gpu.clone()
                        }
                    }
                }
                // A retired lease cannot be safely unlocked via the normal
                // hook. That would schedule a stale whole-member upload.
                let mut retired = image.runtime();
                retired.host.capture_view =
                    Some(|_, _, _, _| Some(ViewPlan::Partial(Box::new(PartialView(false)))));
                retired.view_open().unwrap();
                let before = second.gpu.clone();
                assert_eq!(retired.view_close(), Err(Error::Seed));
                assert_eq!(second.gpu, before);
                assert_eq!(second.descriptor[11], 1, "stale wrapper was unlocked");
                assert_eq!(load::<usize>(image.0 + VIEW_LOCK), 0);
                assert!(retired.windows.0.lock().unwrap().is_empty());
            }
        }
    }
}

fn record_len(count: u32, stride: usize) -> Result<usize, Error> {
    if count > i32::MAX as u32 {
        return Err(Error::Layout);
    }
    (count as usize).checked_mul(stride).ok_or(Error::Layout)
}

#[cfg(any(windows, test))]
pub use native::*;

#[cfg(test)]
mod lease_tests {
    use super::*;

    #[test]
    #[should_panic(expected = "CPU read from write-only GPU lease")]
    fn gpu_lease_read_guard() {
        WriteLease {
            destination: 0,
            capacity: 0,
        }
        .read();
    }

    #[test]
    fn independent_owners_hold_their_ring_reservations_through_close() {
        let windows = Windows::default();
        let opened = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for owner in 1..=2 {
                let opened = &opened;
                let windows = &windows;
                scope.spawn(move || {
                    let ring = owner + 10;
                    windows.reserve(owner, [ring, 0, 0]).unwrap();
                    let mut gpu = [0u8; 4];
                    let window = Window {
                        pending: None,
                        staging: Staging::seeded(4, |bytes| {
                            bytes.fill(owner as u8);
                            true
                        })
                        .unwrap(),
                        lease: WriteLease {
                            destination: gpu.as_mut_ptr() as usize,
                            capacity: gpu.len(),
                        },
                    };
                    windows.publish(owner, window);
                    opened.wait();
                    let window = windows.take(owner).unwrap();
                    assert_eq!(windows.reserve(owner, [90, 0, 0]), Err(Error::Busy));
                    assert_eq!(windows.reserve(owner + 200, [ring, 0, 0]), Err(Error::Busy));
                    window.lease.publish(window.staging.bytes()).unwrap();
                    assert_eq!(gpu, [owner as u8; 4]);
                    windows.release(owner);
                    windows.reserve(owner, [ring, 0, 0]).unwrap();
                    windows.release(owner);
                });
            }
        });
    }
}
