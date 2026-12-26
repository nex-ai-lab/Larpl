//! The title's functions that give a buffer object its GPU address or read
//! one, replaced whole at their boundary, the title's lines in the title's
//! order, with a piece of the layer's buffers where the title had the
//! buffer's memory (`larp_gpu::pieces`, whose comment says what a piece
//! is, when it is made, filled and released).
//!
//! On the console a buffer's memory is the GPU's too, and the title gives
//! the GPU a buffer's memory address moved from its CPU window to its GPU
//! window. Here a buffer whose memory lies in the streaming arena is read
//! by the card in a piece, at the piece's address:
//! - `gbuf_create_resource` (the one writer of +0x18 and +0x38 for created
//!   and placed buffers): +0x38 is the piece's address for memory in the
//!   arena, the memory's own otherwise; given a piece's address as the
//!   memory (the compute graph's constants, below), +0x18 is the piece's
//!   system copy. The resource object, a constant-view record (bind & 4)
//!   and every view the title's callers make are made from +0x38. The
//!   write-combined heap's events of a creation (`larp_gpu::wcheap`)
//!   are told inside, as its detour told them.
//! - `gctx_set_root_srv`, `cctx_set_root_srv`: the address stored as given
//!   (no window move), and passed on with its size
//!   (`larp_gpu::rootsize`).
//! - The thirteen loads of +0x18 that feed the two setters read +0x38
//!   (`larp_game::hooks::Load`): each is followed by a compare with the
//!   context's stored address through the same register, and the size the
//!   site passes is the buffer's count x stride.
//! - `xmem_bvh_title_geometry_from_drawable_q`: the vertex buffer, index
//!   buffer and packed index object are taken from +0x38.
//! - `gbuf_uav_alias_slot_create_q`: the new buffer's memory is the source
//!   object's piece (found by object), in place of its +0x18.
//! - `tex_lock`: a buffer with no resource object is pointed at +0x18 (with
//!   the offset the title adds), not at +0x38 moved back. Its texture and
//!   format-44 paths keep the title's window tests; the write-combined
//!   heap's event of a lock that succeeded is told inside.
//!
//! The table's entries are compared first, and any that differs stops the
//! run before anything is written: half of these would bind a piece's
//! address where the title reads memory, or memory where a piece is.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use larp_game::hooks::Pieces;

/// The table of the build and where the image is.
pub(crate) struct At {
    pub(crate) p: Pieces,
    pub(crate) base: usize,
}

pub(crate) static AT: OnceLock<At> = OnceLock::new();

fn at() -> &'static At {
    AT.get().expect("set before the replacements are placed")
}

/// Whether the write-combined heap's events of a lock and of a creation
/// are told (`crate::hooks::wcheap_final` placed the detours they go with).
static WCHEAP_LOCKS: AtomicBool = AtomicBool::new(false);
static WCHEAP_CREATES: AtomicBool = AtomicBool::new(false);

/// The write-combined heap's release and unlock are hooked: the lock's
/// event is told; with the ring fill hooked too, the creation's.
pub fn wcheap_hooked(creates: bool) {
    WCHEAP_LOCKS.store(true, Ordering::Relaxed);
    WCHEAP_CREATES.store(creates, Ordering::Relaxed);
}

/// A value of `T` at `at` (title memory, any alignment).
///
/// # Safety
/// `at` is readable for `T`.
unsafe fn get<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

/// # Safety
/// `at` is writable for `T`.
unsafe fn put<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

impl At {
    fn f(&self, rva: usize) -> usize {
        self.base + rva
    }
    /// A title global's value.
    fn global(&self, rva: usize) -> u64 {
        // SAFETY: a global of the title's image, eight bytes.
        unsafe { get::<u64>(self.base + rva) }
    }
    /// The pager's windows: A's base, their size, B's base.
    fn windows(&self) -> (u64, u64, u64) {
        let g = &self.p.globals;
        (self.global(g.window_a), self.global(g.window_size), self.global(g.window_b))
    }
    /// `x` moved from window B to window A where it lies in B, as the title's
    /// texture paths of `tex_lock` move it.
    fn b_to_a(&self, x: u64) -> u64 {
        let (a, size, b) = self.windows();
        if x >= b && x < b.wrapping_add(size) { x - b + a } else { x }
    }
    /// `rdev_check_hresult_fatal_q(hr)`.
    fn check(&self, hr: i32) {
        // SAFETY: the title's function of one argument.
        let f: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(self.f(self.p.calls.check_hresult)) };
        f(hr as u32 as u64);
    }
}

/// In place of `gbuf_create_resource(buf, init) -> byte`.
///
/// The buffer (`title_gpu_buffer`): +8 the count (dword), +0xC the stride
/// (low 12 bits), +0xE the bind, +0x10 mem_flags (cpu_kind bits 0-1, owned
/// bit 2, gpu_kind bits 3-4), +0x18 the memory, +0x20 the resource object,
/// +0x38 the GPU address or record. `init` (`title_buffer_init_data`): +0 a
/// source, +8 its bytes, +0x10 memory to make the buffer at.
pub(crate) extern "system" fn create(buf: usize, init: usize) -> u64 {
    create_in(at(), buf, init)
}

fn create_in(a: &At, buf: usize, init: usize) -> u64 {
    let wcheap = WCHEAP_CREATES.load(Ordering::Relaxed);
    let _create_scope = larp_hle::wcdemand::enter_create_scope();
    // SAFETY: the buffer the title passed, alive for this call, and its
    // initial data if not null.
    let (allocates, data) =
        if init == 0 { (true, false) } else { unsafe { (get::<u64>(init + 0x10) == 0, get::<u64>(init) != 0) } };
    if wcheap {
        // SAFETY: as above; its bind and mem_flags are set before the call.
        let before = unsafe { crate::hooks::resource_at(buf as *const u8) };
        larp_hle::wcheap::creating(before.bind, before.mem_flags, allocates, data);
    }
    // SAFETY: as above.
    let ok = unsafe { create_buffer(a, buf, init) };
    if wcheap {
        if ok {
            // SAFETY: as above.
            let resource = unsafe { crate::hooks::resource_at(buf as *const u8) };
            if allocates {
                larp_hle::wcheap::created(resource, data);
            } else {
                larp_hle::wcheap::created_borrowed(resource);
            }
        }
        larp_hle::wcheap::create_ended(ok);
    }
    u64::from(ok)
}

fn owned_request(bind: u16, size: u32, supplied: u64) -> Option<(u64, u64)> {
    (supplied == 0).then_some((u64::from(size), if bind & 4 != 0 { 256 } else { 16 }))
}

#[test]
fn constant_birth_preserves_size_and_given_addresses() {
    for bind in [0, 1, 2, 4, 5, 7, 0x80] {
        for bytes in [0, 1, 241, 255, 256, 257] {
            let alignment = if matches!(bind, 4 | 5 | 7) { 256 } else { 16 };
            assert_eq!(owned_request(bind, bytes, 0), Some((u64::from(bytes), alignment)));
            assert_eq!(owned_request(bind, bytes, 0x4010), None);
        }
    }
}

fn heap_request(size: u32, mem_flags: u8) -> usize {
    if mem_flags >> 3 & 1 != 0 { (size as usize).next_multiple_of(128) } else { size as usize }
}

/// The title's `gbuf_create_resource`, with the GPU address taken from
/// where it is (a piece's for memory in the arena).
///
/// # Safety
/// `buf` is a live buffer object; `init` null or its initial data.
unsafe fn create_buffer(a: &At, buf: usize, init: usize) -> bool {
    let c = &a.p.calls;
    // SAFETY: by the contract, throughout.
    unsafe {
        let bind = get::<u16>(buf + 0xE);
        let size = get::<u32>(buf + 8).wrapping_mul(u32::from(get::<u16>(buf + 0xC) & 0xFFF));
        let rounded = if bind & 4 != 0 || bind & 3 != 0 { size.wrapping_add(15) & !15 } else { size };
        // The description (64 bytes, as the title lays it out): a buffer of
        // `rounded` bytes, one high, deep and mip; the format, samples and
        // layout from the title's qword (twice); its flags from the bind
        // (0x80 unordered access, 0x10 the console's 0x20000).
        let mut desc = [0u8; 64];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[16..24].copy_from_slice(&u64::from(rounded).to_le_bytes());
        desc[24..32].copy_from_slice(&0x1_0001_0000_0001u64.to_le_bytes());
        let shape = a.global(a.p.globals.buffer_desc);
        desc[32..40].copy_from_slice(&shape.to_le_bytes());
        desc[40..48].copy_from_slice(&shape.to_le_bytes());
        let flags = ((u32::from(bind) >> 5) | (u32::from(bind) << 13)) & 0x20004;
        desc[48..52].copy_from_slice(&flags.to_le_bytes());
        let supplied = if init == 0 { 0 } else { get::<u64>(init + 0x10) };
        let memory = if let Some((bytes, alignment)) = owned_request(bind, size, supplied) {
            let mem_flags_u16 = get::<u16>(buf + 0x10);
            let mem_flags = mem_flags_u16 as u8;
            let has_initial_data = init != 0 && get::<u64>(init) != 0;
            // SAFETY: the title's allocator, four integer arguments.
            let alloc: extern "system" fn(u64, u64, u64, u64) -> u64 = std::mem::transmute(a.f(c.alloc_gpu_memory));
            let deferral = if WCHEAP_CREATES.load(Ordering::Relaxed)
                && larp_hle::wcdemand::lazy_taken_enabled()
                && larp_hle::wcheap::lazy_taken_preeligible(bind, mem_flags_u16, true, has_initial_data)
            {
                Some(larp_hle::wcdemand::arm_alloc_defer(heap_request(size, mem_flags)))
            } else {
                None
            };
            let memory = alloc(u64::from(mem_flags >> 3 & 3), u64::from(mem_flags & 3), bytes, alignment);
            if let Some(deferral) = deferral {
                deferral.returned(memory as usize);
            }
            if memory == 0 {
                return false;
            }
            put::<u8>(buf + 0x10, get::<u8>(buf + 0x10) | 4);
            if init != 0 && get::<u64>(init) != 0 {
                std::ptr::copy_nonoverlapping(get::<u64>(init) as *const u8, memory as *mut u8, get::<u64>(init + 8) as usize);
            }
            memory
        } else {
            supplied
        };
        // Where the GPU reads the bytes, and where the CPU has them.
        let mut piece = None;
        let (gpu, system) = if larp_hle::pieces::holds(memory, 1) {
            (memory, larp_hle::pieces::system(memory).unwrap_or(memory))
        } else {
            piece = larp_hle::pieces::make(buf, get::<usize>(buf), memory as usize, size as usize, bind);
            (piece.unwrap_or(memory), memory)
        };
        if gpu != memory {
            larp_hle::wcdemand::reject_pending();
        }
        let undo = |object: usize| {
            if WCHEAP_CREATES.load(Ordering::Relaxed) {
                larp_hle::wcheap::create_ended(false);
            }
            if object != 0 {
                let release: extern "system" fn(usize) -> u32 = std::mem::transmute(get::<usize>(get::<usize>(object) + 0x10));
                release(object);
                put::<u64>(buf + 0x20, 0);
            }
            let mem_flags = get::<u16>(buf + 0x10);
            if mem_flags & 4 != 0 {
                // SAFETY: the title's free, two arguments.
                let free: extern "system" fn(u64, u64) -> u64 = std::mem::transmute(a.f(c.free_gpu_memory));
                free(u64::from(mem_flags & 3), memory);
            }
            if let Some(piece) = piece {
                larp_hle::pieces::unmade(piece);
            }
        };
        // SAFETY: the title's test, one argument.
        let wants: extern "system" fn(usize) -> u64 = std::mem::transmute(a.f(c.wants_d3d_resource));
        if wants(buf) & 0xff != 0 {
            let device = a.global(a.p.globals.device) as usize;
            // SAFETY: the title's device object; its method +0x428 makes a
            // resource at an address (device, address, description,
            // layout, clear value, interface, out).
            let make: extern "system" fn(usize, u64, *const u8, u32, usize, usize, usize) -> i32 =
                std::mem::transmute(get::<usize>(get::<usize>(device) + 0x428));
            let hr = make(device, gpu, desc.as_ptr(), u32::MAX, 0, a.f(a.p.globals.resource_iid), buf + 0x20);
            a.check(hr);
            if hr < 0 {
                undo(0);
                return false;
            }
        } else {
            larp_hle::wcdemand::reject_pending();
            put::<u64>(buf + 0x20, 0);
        }
        if !larp_hle::wcdemand::creation_committed() {
            undo(get::<usize>(buf + 0x20));
            return false;
        }
        put::<u64>(buf + 0x18, system);
        put::<u64>(buf + 0x38, gpu);
        if bind & 4 != 0 {
            let mut slot = [0u64; 7];
            // SAFETY: the title's pool, one argument (room for its result).
            let alloc: extern "system" fn(*mut u64) -> u64 = std::mem::transmute(a.f(c.view_pool_alloc));
            alloc(slot.as_mut_ptr());
            let record = slot[0];
            put::<u64>(buf + 0x38, record);
            let main = a.global(a.p.globals.device_main) as usize;
            if record == 0 {
                return true;
            }
            if get::<u8>(main + 0x18) != 0 {
                let view: [u64; 2] = [gpu, u64::from(rounded)];
                // SAFETY: the title's main device; its method +0x88 writes a
                // constant view of {address, size} into the record.
                let write: extern "system" fn(usize, *const u64, u64) -> u64 =
                    std::mem::transmute(get::<usize>(get::<usize>(main) + 0x88));
                write(main, view.as_ptr(), record);
            } else {
                put::<u64>(record as usize, gpu.wrapping_add(1 << 52));
                put::<u64>(record as usize + 8, ((u64::from(rounded) + 15) >> 4) | 0x2_403C_0000_0000);
            }
        }
        true
    }
}

/// In place of `gctx_set_root_srv(context, address, size) -> size`: the
/// context's transient page reference let go, then the address stored as
/// given and its size (a dword), the view marked dirty.
pub(crate) extern "system" fn graphics_root_view(context: usize, address: u64, size: u64) -> u64 {
    let a = at();
    let p = &a.p;
    // SAFETY: the title's recording context, alive for this call.
    unsafe {
        let page = get::<u64>(context + p.graphics_page_at);
        put::<u64>(context + p.graphics_page_at, 0);
        if page != 0 {
            // SAFETY: the title's function, two arguments.
            let release: extern "system" fn(usize, u64) -> u64 =
                std::mem::transmute(a.f(p.calls.transient_page_release));
            release(context, page);
        }
        let size = u64::from(size as u32);
        put::<u64>(context + p.graphics_address_at, address);
        put::<u64>(context + p.graphics_size_at, size);
        put::<u8>(context + p.graphics_dirty_at, get::<u8>(context + p.graphics_dirty_at) | 0x10);
        larp_hle::rootsize::learned(false, address, size);
        size
    }
}

/// In place of `cctx_set_root_srv(context, address, size) -> size`.
pub(crate) extern "system" fn compute_root_view(context: usize, address: u64, size: u64) -> u64 {
    let p = &at().p;
    // SAFETY: the title's recording context, alive for this call.
    unsafe {
        let size = u64::from(size as u32);
        put::<u64>(context + p.compute_address_at, address);
        put::<u64>(context + p.compute_size_at, size);
        put::<u8>(context + p.compute_dirty_at, get::<u8>(context + p.compute_dirty_at) | 0x10);
        larp_hle::rootsize::learned(true, address, size);
        size
    }
}

fn bvh_index_count(packed: usize, ib: usize, read_count: impl FnOnce(usize) -> u32) -> u32 {
    if packed != 0 {
        (read_count(packed + 0xA) & 0x7F_FFFF) * 3
    } else if ib != 0 {
        read_count(ib + 8)
    } else {
        0
    }
}

#[cfg(test)]
#[test]
fn bvh_indices_follow_the_available_source() {
    assert_eq!(bvh_index_count(0, 0, |_| panic!("no source to read")), 0);
    let packed = |at| {
        assert_eq!(at, 0x100A);
        0xFF80_0007
    };
    assert_eq!(bvh_index_count(0x1000, 0, packed), 21);
    assert_eq!(bvh_index_count(0x1000, 0x2000, packed), 21);
    assert_eq!(bvh_index_count(0, 0x2000, |at| {
        assert_eq!(at, 0x2008);
        17
    }), 17);
}

/// In place of `xmem_bvh_title_geometry_from_drawable_q(out, geometry,
/// opaque, own_format)`: the 48-byte geometry `out` from the drawable's
/// `geometry` (+8 the vertex buffer, whose +0x40 is its format; +0x10 the
/// index buffer; +0x40 the packed index object, if any, whose +0 is a
/// buffer and +0xA its dword index count in the low 23 bits, in
/// triangles).
pub(crate) extern "system" fn bvh_geometry(out: usize, geometry: usize, opaque: u64, own_format: u64) -> u64 {
    // SAFETY: the title's objects, alive for this call.
    unsafe {
        let packed = get::<usize>(geometry + 0x40);
        let vb = get::<usize>(geometry + 8);
        let ib = get::<usize>(geometry + 0x10);
        let indices = bvh_index_count(packed, ib, |at| get::<u32>(at));
        let format = get::<usize>(vb + 0x40);
        let flags = ((opaque as u8).wrapping_add(opaque as u8) | (get::<u8>(out) & 0xF8)).wrapping_add(1);
        put::<u8>(out, flags);
        put::<u64>(out + 8, get::<u64>(vb + 0x38));
        put::<u8>(out + 0x18, 6);
        put::<u16>(out + 0x1A, 12);
        put::<u32>(out + 0x24, get::<u32>(format));
        put::<u32>(out + 0x1C, get::<u32>(format + 0x138) >> 10);
        put::<u32>(out + 0x20, indices);
        if packed != 0 || ib == 0 {
            put::<u64>(out + 0x10, 0);
            put::<u8>(out + 0x19, 0x39);
        } else {
            put::<u64>(out + 0x10, get::<u64>(ib + 0x38));
            put::<u8>(out + 0x19, if get::<u16>(ib + 0xC) & 0xFFF == 2 { 0x39 } else { 0x2A });
        }
        put::<u64>(out + 0x28, 0);
        if own_format as u8 != 0 {
            put::<u8>(out + 0x18, get::<u8>(format + 0x104));
            put::<u16>(out + 0x1A, u16::from(get::<u8>(format + 0xD0)));
        }
        if packed != 0 {
            put::<u64>(out + 0x10, get::<u64>(get::<usize>(packed) + 0x38));
            put::<u8>(out + 0x19, 0x35);
        }
        put::<u64>(out + 0x28, 0);
    }
    0
}

/// In place of `gbuf_uav_alias_slot_create_q(slot, key, source) -> byte`:
/// an unordered-access buffer of `source+0x28` bytes (format 57, two bytes
/// an element, bind 0x88) over the source's buffer (`source+0x10`), at its
/// piece's address, or over a copy of `source+0x18`; its two views in the
/// slot (+0x18, +0x20), the slot keyed (+0) and counted (+8) on success.
pub(crate) extern "system" fn uav_alias(slot: usize, key: u64, source: usize) -> u64 {
    let a = at();
    let c = &a.p.calls;
    // SAFETY: the title's slot and source, alive for this call; the
    // functions are the title's, with their arguments.
    unsafe {
        let size = get::<u32>(source + 0x28);
        let buffer = get::<usize>(source + 0x10);
        let mut init = [0u8; 0x28];
        if buffer != 0 {
            let memory = larp_hle::pieces::alias_source(buffer, u64::from(size)).unwrap_or(get::<u64>(buffer + 0x18));
            init[0x10..0x18].copy_from_slice(&memory.to_le_bytes());
            init[0x18..0x20].copy_from_slice(&u64::from(size).to_le_bytes());
        } else {
            let from = get::<u64>(source + 0x18);
            if from == 0 {
                return 0;
            }
            init[0..8].copy_from_slice(&from.to_le_bytes());
            init[8..0x10].copy_from_slice(&u64::from(size).to_le_bytes());
        }
        let bits: extern "system" fn(u64) -> u64 = std::mem::transmute(a.f(c.bits_per_element));
        let stride = (bits(0x39) as u32) >> 3;
        let new_rw: extern "system" fn(u64, u64, u64, *const u8, u64, u64, u64, u64, u64) -> usize =
            std::mem::transmute(a.f(c.new_rw));
        let made = new_rw(u64::from(size >> 1), u64::from(stride), 0, init.as_ptr(), 0x88, 0, 0xFF, 0x39, 0);
        put::<usize>(slot + 0x10, made);
        let views_release: extern "system" fn(usize) -> u64 = std::mem::transmute(a.f(c.alias_views_release));
        let counted = &*((slot + 8) as *const std::sync::atomic::AtomicU32);
        if made == 0 {
            put::<u64>(slot, 0);
            counted.swap(0, Ordering::SeqCst);
            views_release(slot + 0x18);
            put::<usize>(slot + 0x10, 0);
            return 0;
        }
        let make_views: extern "system" fn(usize, usize) -> u64 = std::mem::transmute(a.f(c.alias_make_views));
        make_views(slot + 0x18, made);
        if get::<u64>(slot + 0x18) == 0 || get::<u64>(slot + 0x20) == 0 {
            views_release(slot + 0x18);
            let release: extern "system" fn(usize) -> u64 = std::mem::transmute(a.f(c.buffer_release));
            release(get::<usize>(slot + 0x10));
            put::<u64>(slot, 0);
            counted.swap(0, Ordering::SeqCst);
            put::<usize>(slot + 0x10, 0);
            return 0;
        }
        put::<u64>(slot, key);
        counted.swap(1, Ordering::SeqCst);
        1
    }
}

/// In place of `tex_lock(lock) -> byte`: the title's four paths (a texture,
/// a format-44 buffer with memory, a buffer with no resource object, a
/// buffer with one), the third pointed at +0x18; a lock that succeeded is
/// told to the write-combined heap.
pub(crate) extern "system" fn lock(lock: usize) -> u64 {
    // SAFETY: the lock the title passed and its resource, alive for this
    // call.
    let ok = unsafe { lock_resource(lock) };
    if ok && WCHEAP_LOCKS.load(Ordering::Relaxed) {
        // SAFETY: as above.
        if !larp_hle::wcheap::locked(unsafe { crate::hooks::lock_at(lock as *const u8) }) {
            unsafe { take_back_lock(lock) };
            return 0;
        }
    }
    u64::from(ok)
}

unsafe fn take_back_lock(lock: usize) {
    unsafe {
        let mapped = get::<usize>(lock + 0x10);
        if mapped != 0 {
            let texture = get::<u16>(get::<usize>(lock + 0x30) + 0x10) & 0x1F80 == 0x980;
            let subresource = if texture { 0 } else { get::<u32>(lock + 0x38) };
            let unmap: extern "system" fn(usize, u32, usize) = std::mem::transmute(get::<usize>(get::<usize>(mapped) + 0x48));
            unmap(mapped, subresource, 0);
        }
        put::<u64>(lock, 0);
        put::<u64>(lock + 0x10, 0);
        put::<u32>(lock + 0x18, 0);
    }
}

/// The title's `tex_lock`.
///
/// # Safety
/// `lock` is a live lock whose resource (+0x30) is live.
unsafe fn lock_resource(lock: usize) -> bool {
    let a = at();
    // SAFETY: by the contract, throughout; the functions are the title's.
    unsafe {
        let r = get::<usize>(lock + 0x30);
        let mem_flags = get::<u16>(r + 0x10);
        let kind = mem_flags & 0x1F80;
        let bytes = get::<u32>(r + 8).wrapping_mul(u32::from(get::<u16>(r + 0xC) & 0xFFF));
        let added = if mem_flags & 0x2040 != 0 { u64::from(get::<u32>(r + 0x14)) } else { 0 };
        // A texture: the subresource's range of its plane's layout, mapped.
        if kind == 0x980 {
            let sub = get::<u32>(lock + 0x38);
            let mips = u32::from(get::<u8>(r + 0x42));
            let resource = get::<usize>(r + 0x20);
            let mip = sub % mips;
            let format = get::<u8>(r + 0x3F);
            let planes = if format == 0x14 || format == 0x76 { 2 } else { 1 };
            let slice = sub / mips / planes;
            let arrays = if get::<u8>(r + 0x3E) != 3 { u32::from(get::<u16>(r + 0x3C)) } else { 1 };
            let plane = sub / arrays.wrapping_mul(mips);
            let swizzle = (mem_flags & 0xFF00) | ((mem_flags & 0xFF) >> 3 & 3);
            let mut layout = [0u64; 0x6D0 / 8];
            let plane_layout: extern "system" fn(*mut u64, usize, u64, u64, u64) -> u64 =
                std::mem::transmute(a.f(a.p.calls.plane_layout));
            plane_layout(layout.as_mut_ptr(), r + 0x38, u64::from(get::<u16>(r + 0xE)), u64::from(swizzle), u64::from(plane));
            let bytes_of = |at: usize| get::<u64>(layout.as_ptr() as usize + at);
            let level = 0x38 + 0x70 * mip as usize;
            let offset = u64::from(slice).wrapping_mul(bytes_of(0x10)).wrapping_add(bytes_of(level + 8));
            let size = bytes_of(level);
            let pitch = get::<u32>(layout.as_ptr() as usize + level + 0x1C);
            let slice_pitch = bytes_of(level + 0x10) as u32;
            let range: [u64; 2] = [u64::from(offset as u32), u64::from((size as u32).wrapping_add(offset as u32))];
            let map: extern "system" fn(usize, u32, *const u64, usize) -> i32 =
                std::mem::transmute(get::<usize>(get::<usize>(resource) + 0x40));
            let hr = map(resource, 0, range.as_ptr(), lock);
            a.check(hr);
            if hr < 0 {
                return false;
            }
            put::<u32>(lock + 8, pitch);
            put::<u32>(lock + 0xC, slice_pitch);
            put::<u32>(lock + 0x18, size as u32);
            put::<usize>(lock + 0x10, resource);
            put::<u64>(lock, a.b_to_a(u64::from(offset as u32).wrapping_add(get::<u64>(lock))));
            return true;
        }
        // Format 44 with memory: its memory and the subresource's offset.
        if kind == 0x1600 && get::<u64>(r + 0x18) != 0 {
            let memory = a.b_to_a(get::<u64>(r + 0x18));
            put::<u64>(lock, memory.wrapping_add(u64::from(get::<u32>(lock + 0x38))));
            put::<u64>(lock + 8, 0);
            put::<u32>(lock + 0x18, bytes);
            put::<u64>(lock + 0x10, 0);
            return true;
        }
        let resource = get::<usize>(r + 0x20);
        // No resource object: its memory, where the CPU has the bytes.
        if resource == 0 {
            put::<u64>(lock, get::<u64>(r + 0x18).wrapping_add(added));
            put::<u64>(lock + 8, 0);
            put::<u32>(lock + 0x18, bytes);
            put::<u64>(lock + 0x10, 0);
            return true;
        }
        // A resource object: the whole buffer mapped.
        let range: [u64; 2] = [0, u64::from(bytes)];
        let map: extern "system" fn(usize, u32, *const u64, usize) -> i32 =
            std::mem::transmute(get::<usize>(get::<usize>(resource) + 0x40));
        let hr = map(resource, get::<u32>(lock + 0x38), range.as_ptr(), lock);
        a.check(hr);
        if hr < 0 {
            return false;
        }
        put::<u64>(lock + 8, 0);
        put::<u32>(lock + 0x18, bytes);
        put::<usize>(lock + 0x10, resource);
        put::<u64>(lock, get::<u64>(lock).wrapping_add(added));
        true
    }
}

#[cfg(test)]
mod lazy_commit_tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn the_heap_is_asked_for_whole_128_byte_blocks_of_gpu_kinds_with_the_low_bit() {
        for (size, mem_flags, asked) in [
            (0x5000, 0x01, 0x5000),
            (0x5004, 0x01, 0x5004),
            (0x5004, 0x05, 0x5004),
            (0x5004, 0x09, 0x5080),
            (0x5080, 0x09, 0x5080),
            (0x5081, 0x1D, 0x5100),
            (0x5004, 0x11, 0x5004),
        ] {
            assert_eq!(heap_request(size, mem_flags), asked, "{size:#x} {mem_flags:#x}");
        }
    }

    static UNMAPPED: Mutex<Vec<(usize, u32, usize)>> = Mutex::new(Vec::new());

    extern "system" fn unmap(resource: usize, subresource: u32, written: usize) {
        UNMAPPED.lock().unwrap().push((resource, subresource, written));
    }

    #[test]
    fn a_lock_taken_back_is_unmapped_and_hands_out_nothing() {
        let mut vtable = [0usize; 10];
        vtable[9] = unmap as *const () as usize;
        let resource = [vtable.as_ptr() as usize];
        let mapped = resource.as_ptr() as usize;
        for (mem_flags, object, unmapped) in
            [(0x05u16, mapped, vec![(mapped, 3, 0)]), (0x980, mapped, vec![(mapped, 0, 0)]), (0x05, 0, vec![])]
        {
            UNMAPPED.lock().unwrap().clear();
            let mut title_resource = [0u64; 8];
            let mut lock = [0u64; 8];
            let at = lock.as_mut_ptr() as usize;
            unsafe {
                put::<u16>(title_resource.as_mut_ptr() as usize + 0x10, mem_flags);
                put::<u64>(at, 0x1234_5000);
                put::<usize>(at + 0x10, object);
                put::<u32>(at + 0x18, 0x4000);
                put::<usize>(at + 0x30, title_resource.as_ptr() as usize);
                put::<u32>(at + 0x38, 3);
                take_back_lock(at);
                assert_eq!((get::<u64>(at), get::<u64>(at + 0x10), get::<u32>(at + 0x18)), (0, 0, 0));
            }
            assert_eq!(*UNMAPPED.lock().unwrap(), unmapped);
        }
    }
}

#[cfg(test)]
mod creation_rollback_tests {
    use super::*;
    use larp_hle::{wcdemand, wcheap};
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    const PAGE: usize = 4096;
    const RESERVED_PAGES: usize = 4;
    const DECLARED_PAGES: usize = 16;
    const ALLOCATOR: usize = 0xDEAD_BEEF;
    const TITLE_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
    const IN_CHILD: &str = "LARP_TEST_CREATION_ROLLBACK_CHILD";
    const ONE_SAMPLE_ROW_MAJOR: u64 = 1 << 32;

    static DEVICE_IID: [u8; 16] =
        [0xf1, 0x19, 0x98, 0x18, 0xb6, 0x1d, 0x57, 0x4b, 0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7];
    static RESOURCE_IID: [u8; 16] =
        [0xbe, 0x42, 0x64, 0x69, 0x2e, 0xa7, 0x59, 0x40, 0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad];
    static BUFFER_SHAPE: [u64; 1] = [ONE_SAMPLE_ROW_MAJOR];
    static DEVICE: AtomicUsize = AtomicUsize::new(0);
    static MEMORY: AtomicUsize = AtomicUsize::new(0);
    static FREES: AtomicUsize = AtomicUsize::new(0);
    static SUCCESSOR_MADE: AtomicBool = AtomicBool::new(false);
    static SUCCESSOR: OnceLock<TitleBuffer> = OnceLock::new();

    struct TitleBuffer([AtomicU64; 12]);

    impl TitleBuffer {
        fn of(bytes: usize) -> Self {
            let (count, stride, bind, mem_flags) = (bytes as u64 / 4, 4u64, 0x80u64, 0x09);
            let buffer = Self([const { AtomicU64::new(0) }; 12]);
            buffer.0[1].store(count | stride << 32 | bind << 48, Ordering::Relaxed);
            buffer.0[2].store(mem_flags, Ordering::Relaxed);
            buffer
        }

        fn at(&self) -> usize {
            self.0.as_ptr() as usize
        }
    }

    extern "system" fn alloc(gpu_kind: u64, _cpu_kind: u64, size: u64, _align: u64) -> u64 {
        let memory = MEMORY.load(Ordering::Acquire);
        let asked = heap_request(size as u32, (gpu_kind as u8) << 3);
        if wcdemand::allocated(ALLOCATOR, memory, asked) { memory as u64 } else { 0 }
    }

    extern "system" fn free(cpu_kind: u64, memory: u64) -> u64 {
        wcheap::released(memory as usize, cpu_kind as u8);
        wcdemand::freeing(ALLOCATOR, memory as usize);
        if FREES.fetch_add(1, Ordering::AcqRel) == 0 {
            std::thread::spawn(|| {
                let successor = SUCCESSOR.get_or_init(|| TitleBuffer::of(RESERVED_PAGES * PAGE));
                SUCCESSOR_MADE.store(create_in(&title(), successor.at(), 0) == 1, Ordering::Release);
            })
            .join()
            .unwrap();
        }
        0
    }

    extern "system" fn wants_resource(_buf: usize) -> u64 {
        1
    }

    extern "system" fn no_check(_hr: u64) -> u64 {
        0
    }

    fn title() -> At {
        let mut p = larp_game::hooks::hooks(TITLE_BUILD).and_then(|hooks| hooks.pieces).expect("the build has a table");
        p.calls.alloc_gpu_memory = alloc as *const () as usize;
        p.calls.free_gpu_memory = free as *const () as usize;
        p.calls.wants_d3d_resource = wants_resource as *const () as usize;
        p.calls.check_hresult = no_check as *const () as usize;
        p.globals.device = DEVICE.as_ptr() as usize;
        p.globals.resource_iid = RESOURCE_IID.as_ptr() as usize;
        p.globals.buffer_desc = BUFFER_SHAPE.as_ptr() as usize;
        At { p, base: 0 }
    }

    fn arm_a_heap_whose_padding_cannot_be_committed() {
        let base = unsafe { VirtualAlloc(std::ptr::null(), RESERVED_PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        MEMORY.store(base, Ordering::Release);
        wcheap_hooked(true);
        wcdemand::wire_lazy_taken();
        wcdemand::arm(ALLOCATOR);
        wcdemand::reserved(base, DECLARED_PAGES * PAGE, PAGE_READWRITE);
        larp_gpu::regions::reserved(base, DECLARED_PAGES * PAGE, 0x2000_3000, 0x283, 0x2404, false);
        assert!(wcdemand::lazy_taken_enabled());

        let version = larp_gpu::device::CHECKED_VERSION;
        let mut device = std::ptr::null();
        assert_eq!(larp_gpu::device::create(std::ptr::null(), &version, &DEVICE_IID, &mut device), 0);
        DEVICE.store(device as usize, Ordering::Release);
    }

    fn a_refused_creation_keeps_its_successor_intact() {
        arm_a_heap_whose_padding_cannot_be_committed();
        let refused = TitleBuffer::of(5 * PAGE - 64);
        assert_eq!(create_in(&title(), refused.at(), 0), 0, "a buffer whose padding was refused was handed out");
        assert_eq!(FREES.load(Ordering::Acquire), 1);
        assert_eq!(unsafe { get::<u64>(refused.at() + 0x20) }, 0);

        assert!(SUCCESSOR_MADE.load(Ordering::Acquire), "the freed address was not usable again");
        let successor = unsafe { crate::hooks::resource_at(SUCCESSOR.get().unwrap().at() as *const u8) };
        assert_eq!(successor.memory, MEMORY.load(Ordering::Acquire));
        assert_eq!(successor.len, RESERVED_PAGES * PAGE);
        assert!(wcheap::is_taken(&successor), "the refused creation detached its successor from the GPU");
    }

    #[test]
    fn a_creation_rolled_back_lets_go_before_its_memory_can_be_reused() {
        if std::env::var_os(IN_CHILD).is_some() {
            a_refused_creation_keeps_its_successor_intact();
            return;
        }
        let name = std::thread::current().name().expect("a test thread is named").to_owned();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name.as_str(), "--exact", "--nocapture", "--test-threads=1"])
            .env(IN_CHILD, "1")
            .env_remove("LARP_WCDEMAND_LAZY_TAKEN")
            .env_remove("LARP_UMA_HARVEST")
            .env_remove("LARP_WRITE_WINDOW_CHECK")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&child.stdout);
        assert!(
            child.status.success() && said.contains("1 passed"),
            "{said}\n{}",
            String::from_utf8_lossy(&child.stderr)
        );
    }
}
