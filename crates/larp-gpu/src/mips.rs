//! Streamed mip levels held on the card only, under handles.
//!
//! The title's mip streaming kept the address of a range of its memory in a
//! texture's memory field (+0x18) and in a job entry, read the levels' bytes
//! into that range and made its views at the address. Its functions that did
//! so are replaced whole (`apps/larp` `mips.rs`) and ask this module for a
//! handle where they asked the pager for a range: the levels' bytes pass
//! through a buffer of this module's for the time of their read, are detiled
//! into upload memory and copied into a host texture, and the title's views
//! of the texture are host views of the handle's texture.
//!
//! A mip handle is one range of the title's: a level set the title loads whole
//! into a range of its own ([`Kind::Whole`]: one handle per load), or a
//! texture's in-place memory from its first in-place residency to its
//! release ([`Kind::InPlace`]: the handle stays while the level set changes
//! under it, [`set_levels`]). A piece of a range is named by its offset from
//! the value the title's memory field held for the range; nothing is added
//! to a handle.
//!
//! Every function here may be called on any thread and takes no lock of the
//! title's; none calls into the title. The title's mip functions call them
//! on the stream tick's thread under `g_tex_mip_lock`, the view writers on
//! whatever thread makes or views a texture.
//!
//! **Handles.** Bit 62 ([`HANDLE`]), a generation of 16 bits and an index of
//! 24 bits (bits 24-39 and 0-23); the bits between are 0, as a view's
//! record carries the 40 below them where a placed view has its address
//! (`crate::descriptor` `MIP`). An index goes back to the end of a queue at
//! its handle's release and its generation moves on (never to 0), so a
//! handle used after its release names no record (counted), and generation
//! 0 names none ever: a value of another shape is recorded so.
//!
//! **Changes.** A handle's level set changes only through a change: the
//! hand-out's (the levels from `first`), or one [`set_levels`] opens. Each
//! has a host texture of its own (`crate::texevents::Hosted`, made by the
//! first that needs it) of the levels from its first on, and the new levels
//! (those the handle did not hold before it: all of a hand-out's). A read
//! of the change ([`read_into`]) gets a buffer of the read's size; when all
//! its bytes have landed, the levels of the change whose bytes lie whole in
//! it (by the class layout's offsets, slice after slice) are detiled into
//! upload memory and their uploads into the change's texture queued, on the
//! thread that landed the last bytes. A change is complete when it was
//! [`issued`] and all its buffers are detiled, and the changes of a handle
//! complete in the order they were opened (the first waits for none; a
//! later one for the one before): at completion the levels it keeps are
//! copied on the card from the texture the handle shows (the one before
//! it), its texture becomes the handle's (the registry's entry at the
//! handle, `crate::texevents::handle_shows`), and the slots showing the
//! handle are made again at the next drain, after its copies.
//!
//! A texture per change, where the console mapped pages into one range: a
//! host texture whose levels come and go in place would be a reserved
//! (tiled) one, which Direct3D 12 guarantees at this layer's floor only for
//! a single 2D texture (an array or cube with a full chain needs tier 4, a
//! volume tier 3; vkd3d-proton refuses the same). One path serves every
//! kind. The bytes are detiled on the CPU: detiling on the card would save
//! the CPU's second pass over them, not the buffer.
//!
//! **Completion.** A buffer's bytes land in pieces (a read is cut into
//! requests that finish on several workers in any order): each request
//! that names memory in a buffer says so when it ends ([`landed`], with the
//! bytes of its destination), and the buffer is complete when every byte of
//! it has landed. A byte two requests bring (requests that overlap, or one
//! said twice) counts once, and is said: the sizes said adding up to the
//! buffer's is no completion, as bytes no request has written yet would be
//! detiled. The storage queue writes a request's status entry after that
//! call, so a change is complete, and its copies queued, before the title's
//! poll can see its reads done.
//!
//! **Order.** The uploads, card copies and exchanges are one list in the
//! order they were queued (`Host::texture_send`, ahead of the submission's
//! lists): a change's uploads come before its completion, which comes after
//! the completion of the change before it, so a card copy follows its
//! source's uploads. Until the drain that sends a new texture's copies, a
//! making of a slot showing the handle finds the texture before it
//! (`crate::texevents::handle_shows`), whose copies are ahead of every list
//! sent since; a slot made again is held on its old texture until the
//! new one's copies run before every list that can read it
//! (`crate::texevents::hold`).
//!
//! **Locks.** One lock over the handles and their buffers, taken before the
//! registry's and the upload queue's, never under either. The detiling runs
//! with no lock; what it made is queued under the handles' lock, with the
//! completion that may follow.
//!
//! **Release.** The record goes, and the entry with it
//! (`crate::texevents::handle_released`): the slots showing its texture keep
//! it until their lists have finished (`crate::texevents::linger`), and the
//! texture is retired when no list, slot or queued copy holds it
//! (`crate::host::retire`). Buffers of a released handle are kept until
//! their bytes have landed, and dropped then.
//!
//! A buffer's memory is not dropped with the buffer: what holds it is the
//! buffer (until every byte has landed) and each storage request that names
//! memory in it, from the request's enqueue, where its destination is asked
//! ([`destination`], a [`Hold`]), to its end ([`landed`], or the request
//! dropped unrun). It is freed with the last of them, so a request still to
//! start or still writing never writes memory that is gone, whatever the
//! bytes said landed; and while a request holds it no other buffer is made
//! at its address, so a request's end names its own buffer.
//!
//! **Kept textures.** A mip handle's texture is named by its content
//! ([`Name`]): the hash of its mip file's path (the file record's +36), the
//! texinfo's index in that file, and the first title level it holds; what
//! names the bytes of a level set for the whole run.
//! Not the file's index or the texinfo's address (reused
//! after an unregister), not the texture's key alone (two files may hold
//! it). The name has no kind: a level's texels on the card are the same
//! whichever read brought them, whole or in place, shifted or not (the
//! host texture of a description and first level is one shape,
//! `crate::texevents::handle_shape`; the kind and `shifted` change only
//! where the read's bytes lie, which the detiling undoes). That is a
//! premise, checked by `LARP_KEPT_CHECK` ([`kept_check`]).
//!
//! The store ([`Store`], under the handles' lock) indexes every complete
//! such texture on the card by its name, with its users: the handles that
//! show it and the open changes that took it. A texture enters it when a
//! change that made it completes with every piece of its levels in it (its
//! own reads and the card copies of the levels it keeps, from a texture
//! that was whole too); one of a name whose texture a handle shows already
//! is shown, not indexed, and retired as before. A texture whose users are
//! gone is kept (the kept side): where it was retired before, at its
//! handle's release and when a completed change puts another texture in
//! its place. One the host never made is not kept; one the title's CPU
//! reads (`cpu_read`) is never named. Loaded handles have no name.
//!
//! Where a change is opened ([`hand_out`], [`set_levels`]) the store is
//! asked for the name at the change's first level. Found (shown, or kept:
//! the kept one goes back to the shown side), the change takes that
//! texture as a user: no buffer, no read, no detiling, no upload, no card
//! copy, and it is complete when it is [`issued`] (in its turn among the
//! handle's changes, as a drop in place is). The front end asks
//! ([`wants_reads`]) and makes no storage read for such a change; the
//! job's stamp, lists and the pool's count stay the title's. Not found, the
//! change is as before.
//!
//! The order that makes a found texture safe to show: a texture is in the
//! store only once the change that made it completed, and that change
//! queued every op that writes the texture (its uploads, the card copies
//! into it) before its own exchange, under the queue's lock; nothing writes
//! a texture after that. The found change's exchange is queued after them,
//! so the drain sends the texture's copies (if they are still queued: a
//! texture shown, or kept, before its first drain) ahead of the exchange
//! and of the slots it makes again; the texture's `sent` is its first
//! drain's, kept (`crate::texevents::Hosted::set_sent`), so a slot made
//! to show a texture drained long ago is not held, and one drained in the
//! same submission is held until that submission's lists are behind it, as
//! any new texture. A texture shown by two handles is two registry entries
//! of one `Hosted` (`crate::texevents::handle_shows`): the `Arc` is the
//! card resource and its drain state, shared; what is per entry (its
//! slots, their holds and lingers) is the registry's, by handle.
//!
//! **The limit.** The kept textures are a cache of the card's budget
//! (`crate::cardmem`): they may hold what the target leaves. While the
//! card's use is far under the target nothing is dropped, and the host
//! textures' heaps grow as they fill (`crate::texheap`). Near it they stop
//! growing, and the kept side is dropped least recently kept first until
//! the heaps' free space is the budget's reserve and what the use is past
//! the target less the reserve: `free >= use + reserve - target`, so that
//! what is in use and not free space fits under the target with the
//! reserve, which the next textures take. With the use past the target
//! from other pools that asks for more free space than the reserve, down
//! to nothing kept: a heap all of whose textures went is given back to the
//! system by the allocator. The measure is the heaps' free space and not
//! the system's figure alone, because a dropped texture's piece goes back
//! to its heap and the heap stays while a texture is in it: the memory in
//! use does not fall at once, and dropping while it is above a limit
//! emptied the store (in a driven run with a limit of 15 GB, 3.4 GB of kept
//! textures went in six seconds with the use unchanged, and nothing was
//! kept after). Looked
//! at once a frame, where a texture is kept or a submission is sent
//! ([`submission`]); the bytes dropped count as free until their textures
//! can have gone. Nothing a user holds is dropped. The title's pool count never holds a kept texture: the release
//! counts as before.
//!
//! **Loaded handles.** A third kind beside the two above: a loaded
//! texture's (one whose place constructor is `tex_init_loaded_q`, replaced
//! whole in the front end), from its place to its release. Its bytes come
//! with its resource's physical chunk, read into the arena before the place,
//! so the handle is handed out with them ([`hand_out_loaded`]): they are
//! detiled there, on the placing thread, by the full layout of the
//! description, its upload queued with the handle's exchange, and the handle
//! is complete at once and never changes its level set (the mip handles'
//! calls refuse it, counted). Its views are the handle's as for the other
//! kinds. Its texture rests in the shader-read and copy-source states
//! (`crate::texevents::Hosted::for_loaded`): a view and a copy out of it
//! both read it there with no move.
//!
//! The handle lives while the texture's memory field or a resource object
//! of the layer's names it: the field by the front end's word
//! ([`field_names`]: once `tex_create_d3d_resource` returned, and at the
//! replaced `tex_release`), an object from its making at the handle
//! ([`object_asked`], `crate::resource` `at_handle`: its texture is the
//! handle's, which a list moves for a use its resting state does not hold
//! and back before it closes, `HostList::own_use`) to its last Release
//! ([`object_gone`]). One that nothing names when the field is first said
//! is released there, counted.
//!
//! A CPU reader's image of a level ([`level_image`]) is made when it
//! asks, since which textures are read is known only then: from the
//! upload memory while the upload has not gone to the queue, else by a copy
//! on the card into a read-back buffer that the asking thread waits for. A
//! texture with an object is refused there (said): its state between lists
//! is the title's lists' to change.
//!
//! The arena pages that hold nothing but loaded textures' bytes are given
//! up at the end of the place ([`placed_pages`], `crate::streamed::placed`):
//! the ranges handed out on the placing thread are noted until then.
//!
//! **Premises.** What the design takes from the title and could be wrong is
//! counted and said once per kind in every build, with the counts in the
//! periodic line ([`line`]): a handle not known, or used after its release;
//! a view or object of another description than the handle's; bytes
//! landing past a buffer, at a handle, or twice in a buffer (requests that
//! overlap); a buffer never completed (a view naming levels whose
//! reads have not landed, a release with reads still to land, a read that
//! failed); a level's place in the layout disagreeing with a read's or a
//! loaded texture's bytes or size; a read with no change open; a handle of
//! one kind used as the other; an object at a loaded handle in a layout
//! that writes, or mapped; a texture view or object in a resource's chunk
//! of the streaming arena;
//! a CPU reader's texture with an object; a level not read back; pages the
//! system would not take back; of the kept textures: a mip texture with no
//! name; a name found with another description than the change's (the name
//! does not name one texture); a read made for a change answered from the
//! store; levels detiled again that differ from what filled the found
//! texture (`LARP_KEPT_CHECK`); no budget reported for the card.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;
use crate::texevents::{Hosted, Shape};

/// The bit every handle has set and no address has.
pub const HANDLE: u64 = 1 << 62;

/// Whether `value`, read where the title keeps a texture's memory, is a
/// handle (of this module's making or not: [`view`] and the others count one
/// they do not know).
pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

/// Bits of a handle's index, and of its generation above it.
const INDEX_BITS: u32 = 24;
const GENERATION_BITS: u32 = 16;
/// The bits of a handle a view's record carries (`crate::descriptor`).
pub(crate) const RECORD_BITS: u32 = INDEX_BITS + GENERATION_BITS;
const RECORD_MASK: u64 = (1 << RECORD_BITS) - 1;

fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | u64::from(generation) << INDEX_BITS | u64::from(index)
}

pub(crate) fn any_generation(address: u64) -> u64 {
    parts(address).map_or(address, |(index, _)| handle_of(index, 0))
}

/// The index and generation of `value`, if it has a handle's shape.
fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    Some(((value & ((1 << INDEX_BITS) - 1)) as u32, (value >> INDEX_BITS) as u16))
}

/// The bits a view's record carries for `value` (a handle where a view's
/// address was): a value of another shape is recorded with generation 0,
/// which no handle has.
pub(crate) fn to_record(value: u64) -> u64 {
    match parts(value) {
        Some(_) => value & RECORD_MASK,
        None => value & ((1 << INDEX_BITS) - 1),
    }
}

/// The handle a view's record names by [`to_record`]'s bits.
pub(crate) fn from_record(bits: u64) -> u64 {
    HANDLE | bits & RECORD_MASK
}

/// What a handle stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A level set read whole into a range of its own (the title's fresh
    /// range): the levels from `first` on, laid out from offset 0.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, per slice, of which the levels from `first` on are resident.
    InPlace,
}

/// A range the title asks for.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    /// The title's texinfo (its address: a name for the diagnostics).
    pub texinfo: usize,
    /// The class's key (the class table entry's first qword).
    pub class: u64,
    /// The console description of the class's full texture, as the title's
    /// `tex_desc_to_d3d_desc_thunk(class + 8, bind 8, allow_swizzle 1)`
    /// writes it and as the title's views of the texture carry it.
    pub desc: [u32; 14],
    /// The first title level (of `desc`'s levels) the range will hold when
    /// its reads have landed.
    pub first: u32,
    /// The bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads this texture's finest level
    /// ([`cpu_image`]): a plain image of level 0 is kept when it is detiled.
    pub cpu_read: bool,
    /// A whole range whose bytes are the image of the description shifted
    /// to start at `first` (width and height halved `first` times, `first`
    /// levels fewer), not a prefix of the full description's image: the
    /// title's cube view of a whole range (`desc_rewrite_texture_srv_mip_range`
    /// 0x144ECC6C6), whose faces lie one such image apart.
    pub shifted: bool,
    /// What names its content but the first level ([`Name`]); none where
    /// the front end found no file record for the texinfo.
    pub content: Option<Content>,
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path (the file record's +36) and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

/// What names a mip handle's texture: its content and the first title level
/// it holds (module comment, "Kept textures").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Name {
    path: u32,
    index: u32,
    first: u32,
}

/// With [`kept_check`]: a hash of the detiled bytes of each (level, slice)
/// piece of a texture, with the kind and `shifted` of the handle whose read
/// brought it.
type Hashes = BTreeMap<(u32, u32), (u64, Kind, bool)>;

/// A change of a handle's level set ([`hand_out`], [`set_levels`]).
struct Change {
    /// Its number in the handle's changes.
    id: u64,
    /// The first title level the handle holds once it is complete.
    first: u32,
    /// The title levels it brings, `[from, to)`: those the handle did not
    /// hold before it (none for a drop).
    new: (u32, u32),
    /// The texture of its levels; none where the layout library does not
    /// know the description, or the host makes no such texture.
    shape: Option<Arc<Shape>>,
    hosted: Option<Arc<Hosted>>,
    /// Its buffers not yet landed and detiled.
    open: u32,
    issued: bool,
    /// The new levels' pieces detiled from its buffers, (level, slice).
    done: BTreeSet<(u32, u32)>,
    /// The name of its texture, if the handle's content has one.
    name: Option<Name>,
    /// Its texture was found in the store ([`Store::find`]): the change is
    /// one of its users and reads nothing (but with [`kept_check`]); with
    /// the texture's hashes.
    found: bool,
    found_hashes: Option<Arc<Hashes>>,
    /// With [`kept_check`]: the hashes of the pieces its reads brought.
    hashes: Hashes,
}

/// A handle's record.
struct Record {
    range: Range,
    /// `range.desc` as the views' descriptions are compared
    /// (`crate::resource::placed_desc_key`).
    key: [u32; 14],
    /// The texture the handle shows (the registry's entry at the handle):
    /// its first title level, shape and texture. None before the first
    /// change is complete.
    shown: Option<(u32, Arc<Shape>, Arc<Hosted>)>,
    /// The name under which the store has the texture shown, if it is the
    /// store's (the handle is one of its users); whether it holds every
    /// piece of its levels; with [`kept_check`], its pieces' hashes.
    shown_name: Option<Name>,
    shown_whole: bool,
    shown_hashes: Option<Arc<Hashes>>,
    /// The first level of the last change opened.
    target: u32,
    /// Changes not complete, oldest first.
    changes: VecDeque<Change>,
    next_change: u64,
    /// With `range.cpu_read`: level 0's slices detiled so far, and the
    /// image once they all are.
    cpu_slices: BTreeMap<u32, Vec<u8>>,
    cpu_image: Option<CpuImage>,
    /// A loaded handle's own ([`hand_out_loaded`]); none for a mip handle.
    /// A loaded handle's `range` is its texture as one load: the texture
    /// object for the texinfo, no class, kind [`Kind::Whole`] from level 0,
    /// its bytes' size; it has no changes, and shows its one texture from
    /// its hand-out on.
    loaded: Option<Box<Loading>>,
}

/// A transient buffer: the destination of one read of a handle.
struct Buffer {
    handle: u64,
    /// The change it was asked for; none: its bytes are dropped (a handle
    /// not known, or with no change open).
    change: Option<u64>,
    /// Its place in the range's image (from the value of the memory field).
    offset: u64,
    /// Its bytes: the map's reference, given up when every byte has landed
    /// (module comment, "Release").
    memory: Arc<Memory>,
    /// The pieces said landed ([`landed`]): disjoint ranges from its start,
    /// start to end, those that meet or touch joined; the bytes they cover;
    /// whether a request into it failed.
    landed: BTreeMap<usize, usize>,
    covered: usize,
    failed: bool,
    /// With [`kept_check`], a read of a change answered from the store:
    /// what its bytes are compared with.
    check: Option<Box<Check>>,
}

/// A transient buffer's bytes, freed with the last reference to them: the
/// map's, and one per storage request that names memory in them, from the
/// request's enqueue to its end ([`Hold`]).
///
/// With the pool (`LARP_MIPS_READ_POOL`, default on) the bytes are a block of
/// a power-of-two size class, taken from blocks earlier buffers gave back where
/// there is one, and given back at the end (up to [`POOL_BYTES`]). Fresh and reused
/// blocks both skip clearing. The storage queue writes every byte of a request's
/// destination, zeroing any tail its decode does not reach (`larp_hle` dstorage
/// `into_destination`), and a buffer is read only once every byte has landed
/// from requests that did not fail. Allocated outside `with_mips` so the
/// handles' lock is never held across page faults or zeroing.
struct Memory {
    at: *mut u8,
    len: usize,
    /// The block's size: a class's ([`class_of`]) for a pooled one, else `len.max(1)`.
    cap: usize,
    pooled: bool,
    txp: std::sync::OnceLock<Arc<crate::ttpf_packs::Claim>>,
}

// SAFETY: plain heap memory, written by the storage workers through their
// requests' destinations (each request its own bytes) and read by the
// detiling once every byte has landed.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

/// The alignment of a buffer's bytes.
const MEMORY_ALIGN: usize = 64;
/// The smallest size class of the pool: 4 KiB.
const POOL_MIN_SHIFT: u32 = 12;
/// The classes, 4 KiB to 128 MiB ([`POOL_BYTES`]); any larger buffer bypasses
/// the pool so large reads never over-allocate power-of-two blocks.
const POOL_CLASSES: usize = 16;
/// The most bytes the pool keeps for later buffers.
const POOL_BYTES: usize = 128 << 20;

/// The class of a buffer of `len` bytes and its block's size; `None` past
/// [`POOL_BYTES`].
fn class_of(len: usize) -> Option<(usize, usize)> {
    if len > POOL_BYTES {
        return None;
    }
    let cap = len.max(1).checked_next_power_of_two()?.max(1 << POOL_MIN_SHIFT);
    if cap > POOL_BYTES {
        return None;
    }
    let class = (cap.trailing_zeros() - POOL_MIN_SHIFT) as usize;
    (class < POOL_CLASSES).then_some((class, cap))
}

/// Idle blocks by class, ordered by return time, and their bytes.
struct Pool {
    free: [VecDeque<(usize, std::time::Instant)>; POOL_CLASSES],
    bytes: usize,
    trimmed: u64,
}

impl Pool {
    const fn new() -> Pool {
        Pool { free: [const { VecDeque::new() }; POOL_CLASSES], bytes: 0, trimmed: 0 }
    }

    /// A block of `class` given back before.
    fn take(&mut self, class: usize, cap: usize) -> Option<usize> {
        let (at, _) = self.free.get_mut(class)?.pop_back()?;
        self.bytes -= cap;
        Some(at)
    }

    /// Keeps the block at `at` of `class` for a later buffer; false (the
    /// caller frees it) when the pool holds [`POOL_BYTES`] already.
    fn give(&mut self, class: usize, cap: usize, at: usize) -> bool {
        self.give_at(class, cap, at, std::time::Instant::now())
    }

    fn give_at(&mut self, class: usize, cap: usize, at: usize, now: std::time::Instant) -> bool {
        if self.bytes + cap > POOL_BYTES {
            return false;
        }
        let Some(free) = self.free.get_mut(class) else { return false };
        free.push_back((at, now));
        self.bytes += cap;
        true
    }

    fn expired(&mut self, now: std::time::Instant, ttl: std::time::Duration) -> Vec<(usize, usize)> {
        let mut expired = Vec::new();
        for (class, free) in self.free.iter_mut().enumerate() {
            let cap = 1 << (POOL_MIN_SHIFT as usize + class);
            // Keep at most one warm block for small classes (<= 1 MiB); release
            // all expired multi-MiB blocks so idle large buffers don't pin ~128 MiB.
            let min_keep = usize::from(cap <= (1 << 20));
            while free.len() > min_keep
                && free.front().is_some_and(|(_, at)| now.saturating_duration_since(*at) >= ttl)
            {
                let (at, _) = free.pop_front().expect("nonempty size class");
                self.bytes -= cap;
                self.trimmed += 1;
                expired.push((at, cap));
            }
        }
        expired
    }
}

static POOL: Mutex<Pool> = Mutex::new(Pool::new());
/// Buffers given a block from the pool, and given one of their own (diagnostics).
static POOL_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_MISSES: AtomicU64 = AtomicU64::new(0);

/// Runs on the reaper so returning these pages never decommits on submit.
pub(crate) fn trim_idle(now: std::time::Instant, ttl: std::time::Duration) {
    if !crate::perf_flags::mips_read_pool() {
        return;
    }
    let expired = POOL.lock().unwrap_or_else(|e| e.into_inner()).expired(now, ttl);
    for (at, cap) in expired {
        let layout = std::alloc::Layout::from_size_align(cap, MEMORY_ALIGN).expect("a class's layout");
        // SAFETY: the pool owned this idle allocation, made with this class's layout.
        unsafe { std::alloc::dealloc(at as *mut u8, layout) };
    }
}

/// Idle blocks, idle bytes and blocks trimmed since startup.
pub(crate) fn read_pool_summary() -> (usize, usize, u64) {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    (pool.free.iter().map(VecDeque::len).sum(), pool.bytes, pool.trimmed)
}

#[cfg(test)]
mod read_pool_idle_tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn idle_trim_keeps_the_newest_block_and_accounts_for_each_class() {
        let mut pool = Pool::new();
        let start = Instant::now();
        let ttl = Duration::from_secs(60);
        let (small, small_cap) = class_of(4096).unwrap();
        let (large, large_cap) = class_of(8192).unwrap();
        assert!(pool.give_at(small, small_cap, 1, start));
        assert!(pool.give_at(small, small_cap, 2, start));
        assert!(pool.give_at(large, large_cap, 3, start));
        assert!(pool.expired(start + ttl - Duration::from_millis(1), ttl).is_empty());

        assert_eq!(pool.take(small, small_cap), Some(2));
        assert_eq!(pool.bytes, small_cap + large_cap);
        assert!(pool.give_at(small, small_cap, 2, start + ttl));
        assert_eq!(pool.expired(start + ttl, ttl), [(1, small_cap)]);
        assert_eq!(pool.bytes, small_cap + large_cap);
        assert_eq!(pool.trimmed, 1);
        assert!(pool.expired(start + ttl * 2, ttl).is_empty());
        assert_eq!(pool.take(small, small_cap), Some(2));
        assert_eq!(pool.take(large, large_cap), Some(3));
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn idle_trim_releases_all_expired_multi_mib_blocks() {
        let mut pool = Pool::new();
        let start = Instant::now();
        let ttl = Duration::from_secs(60);
        let (big, big_cap) = class_of(4 << 20).unwrap();
        assert!(pool.give_at(big, big_cap, 99, start));
        assert!(pool.expired(start + ttl - Duration::from_millis(1), ttl).is_empty());
        assert_eq!(pool.expired(start + ttl, ttl), [(99, big_cap)]);
        assert_eq!(pool.bytes, 0);
        assert_eq!(pool.trimmed, 1);
    }
}

impl Memory {
    /// `len` bytes (not 0) for a read, holding anything until it lands: a
    /// pooled block (`LARP_MIPS_READ_POOL`), or zeroed bytes of their own.
    /// Call with no lock of this module's held.
    fn for_read(len: usize) -> Arc<Memory> {
        if crate::perf_flags::mips_read_pool()
            && let Some((class, cap)) = class_of(len)
        {
            let reused = POOL.lock().unwrap_or_else(|e| e.into_inner()).take(class, cap);
            let at = match reused {
                Some(at) => {
                    POOL_HITS.fetch_add(1, Relaxed);
                    at as *mut u8
                }
                None => {
                    POOL_MISSES.fetch_add(1, Relaxed);
                    let layout = std::alloc::Layout::from_size_align(cap, MEMORY_ALIGN).expect("a class's layout");
                    // SAFETY: a layout of non-zero size.
                    let at = unsafe { std::alloc::alloc(layout) };
                    if at.is_null() {
                        std::alloc::handle_alloc_error(layout);
                    }
                    at
                }
            };
            let n = POOL_HITS.load(Relaxed) + POOL_MISSES.load(Relaxed);
            if n.is_power_of_two() && n >= 1024 {
                tracing::debug!(
                    hits = POOL_HITS.load(Relaxed),
                    misses = POOL_MISSES.load(Relaxed),
                    "mips: read buffers from the pool"
                );
            }
            return Arc::new(Memory { at, len, cap, pooled: true, txp: Default::default() });
        }
        Memory::zeroed(len)
    }

    /// `len` zeroed bytes.
    fn zeroed(len: usize) -> Arc<Memory> {
        let cap = len.max(1);
        let layout = std::alloc::Layout::from_size_align(cap, MEMORY_ALIGN).expect("a buffer's layout");
        // SAFETY: a layout of non-zero size.
        let at = unsafe { std::alloc::alloc_zeroed(layout) };
        if at.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Arc::new(Memory { at, len, cap, pooled: false, txp: Default::default() })
    }

    /// The bytes, to read.
    ///
    /// # Safety
    /// Every byte has landed: no request writes them but one that brings
    /// bytes already landed again (said, [`OUTSIDE`]).
    unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: the allocation lives as long as `self`. The caller guarantees completion.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // No request holds the bytes any more (this was the last reference):
        // a pooled block goes back for a later buffer.
        if self.pooled
            && let Some((class, cap)) = class_of(self.len)
            && POOL.lock().unwrap_or_else(|e| e.into_inner()).give(class, cap, self.at as usize)
        {
            return;
        }
        let layout = std::alloc::Layout::from_size_align(self.cap, MEMORY_ALIGN).expect("a buffer's layout");
        // SAFETY: the block `for_read` or `zeroed` allocated with this layout,
        // freed only here.
        unsafe { std::alloc::dealloc(self.at, layout) };
    }
}

/// What a storage request whose destination lies in a transient buffer
/// holds, from its enqueue ([`destination`]) to its end ([`landed`], or the
/// request dropped unrun): the buffer's memory, and the bytes of it the
/// request writes, `[from, from + len)` from its start.
pub struct Hold {
    memory: Arc<Memory>,
    from: usize,
    len: usize,
}

impl Hold {
    pub(crate) fn txp(&self) -> &std::sync::OnceLock<Arc<crate::ttpf_packs::Claim>> {
        &self.memory.txp
    }
    pub(crate) fn from(&self) -> usize {
        self.from
    }
}

/// A read made only for [`kept_check`]: the found texture and what filled
/// it, and what the read brings had the change not been found.
struct Check {
    name: Name,
    key: [u32; 14],
    kind: Kind,
    shifted: bool,
    first: u32,
    new: (u32, u32),
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    expected: Option<Arc<Hashes>>,
}

/// An index of handles: its next handle's generation and its record.
struct Slot {
    generation: u16,
    record: Option<Record>,
}

#[derive(Default)]
struct Mips {
    slots: Vec<Slot>,
    free: VecDeque<u32>,
    /// By the address of their bytes.
    buffers: BTreeMap<usize, Buffer>,
    store: Store,
}

static MIPS: Mutex<Option<Mips>> = Mutex::new(None);

thread_local! {
    static HELD_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct HeldHere(bool);

impl HeldHere {
    fn mark() -> Self {
        Self(HELD_HERE.with(|h| h.replace(true)))
    }
}

impl Drop for HeldHere {
    fn drop(&mut self) {
        HELD_HERE.with(|h| h.set(self.0));
    }
}

pub(crate) fn held_here() -> bool {
    HELD_HERE.with(std::cell::Cell::get)
}

fn lock_mips() -> (std::sync::MutexGuard<'static, Option<Mips>>, HeldHere) {
    let g = MIPS.lock().unwrap_or_else(|e| e.into_inner());
    (g, HeldHere::mark())
}

fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    let (mut g, held) = lock_mips();
    let m = g.get_or_insert_with(Mips::default);
    let released = drain_sent(m);
    let result = f(m);
    drop(g);
    drop(held);
    drop(released);
    result
}

pub(crate) fn trim_kept_now() {
    let mut g = match MIPS.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    let _held = HeldHere::mark();
    if let Some(m) = g.as_mut()
        && !m.store.kept.is_empty()
    {
        m.store.trim_forced();
    }
}

/// Buffers registered and not landed: with none, a request's destination
/// is title memory, with no look at the map ([`destination`]).
static BUFFERS: AtomicU64 = AtomicU64::new(0);

/// What a drain puts on the queue for the handles (`Host::texture_send`),
/// in the order queued.
pub(crate) enum Op {
    /// Detiled levels into a change's texture: per subresource, the
    /// footprint of its bytes in `buffer`.
    Upload {
        into: Arc<Hosted>,
        buffer: Arc<crate::host::PooledUpload>,
        copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        direct_guard: Option<crate::texevents::DirectWriteGuard>,
    },
    /// Host-owned streaming data converted to copy footprints on the direct list.
    #[cfg(feature = "runtime-shader-compiler")]
    Untile { into: Arc<Hosted>, batch: crate::untile_sw4kb::Batch },
    /// Out-of-band background `COMPUTE` untile into a `COMMON` texture, gated by `into.untile_ready`.
    #[cfg_attr(not(any(test, feature = "runtime-shader-compiler")), allow(dead_code, reason = "background completion is exercised by queue tests"))]
    BgUntile { into: Arc<Hosted> },
    Storage { into: Arc<Hosted> },
    /// Levels a change keeps, from the texture the handle showed into the
    /// change's: (source subresource, destination subresource).
    Copy { from: Arc<Hosted>, into: Arc<Hosted>, subresources: Vec<(u32, u32)> },
    /// `hosted` is the handle's texture from now on: the copies before
    /// this go ahead of the submission whose drain has it, and the slots
    /// showing the handle are made again after them.
    Shows { handle: u64, hosted: Arc<Hosted> },
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Op {}

impl Op {
    #[inline]
    fn awaits_untile(&self, completed: u64) -> bool {
        match self {
            #[cfg(feature = "runtime-shader-compiler")]
            Op::Untile { into, .. } => !into.untile_ready(completed),
            Op::Upload { into, .. } | Op::BgUntile { into } | Op::Storage { into } => !into.untile_ready(completed),
            Op::Copy { from, into, .. } => !from.untile_ready(completed) || !into.untile_ready(completed),
            Op::Shows { hosted, .. } => !hosted.untile_ready(completed),
        }
    }
}

struct OpQueue {
    ops: Mutex<Vec<Op>>,
    pending: AtomicBool,
    fresh: AtomicBool,
    trimmed: AtomicU64,
}

impl OpQueue {
    const fn new() -> Self {
        Self {
            ops: Mutex::new(Vec::new()),
            pending: AtomicBool::new(false),
            fresh: AtomicBool::new(false),
            trimmed: AtomicU64::new(u64::MAX),
        }
    }

    fn publish(&self, ops: impl IntoIterator<Item = Op>, show: impl FnOnce()) {
        let mut queued = self.ops.lock().unwrap_or_else(|e| e.into_inner());
        // Advertise before the registry can expose the new handle. A drain
        // that sees true takes this lock and gets the entire exchange.
        self.fresh.store(true, Release);
        self.pending.store(true, Release);
        show();
        queued.extend(ops);
    }

    fn take_ready(&self, completed: u64) -> Vec<Op> {
        let mut queued = self.ops.lock().unwrap_or_else(|e| e.into_inner());
        if queued.is_empty() {
            self.pending.store(false, Release);
            return Vec::new();
        }
        let first_blocked = if completed == u64::MAX {
            None
        } else {
            queued.iter().position(|op| op.awaits_untile(completed))
        };
        let Some(first) = first_blocked else {
            let ops = std::mem::take(&mut *queued);
            self.pending.store(false, Release);
            return ops;
        };
        let tail = queued.split_off(first);
        let mut ready = std::mem::take(&mut *queued);
        let mut deferred = Vec::with_capacity(tail.len());
        let mut blocked_textures = crate::host::FastSet::default();
        let mut blocked_handles = crate::host::FastSet::default();
        let tex_key = |h: &Arc<Hosted>| Arc::as_ptr(h) as usize;
        for op in tail {
            let blocked = match &op {
                #[cfg(feature = "runtime-shader-compiler")]
                Op::Untile { into, .. } => {
                    if !into.untile_ready(completed) || blocked_textures.contains(&tex_key(into)) {
                        blocked_textures.insert(tex_key(into));
                        true
                    } else {
                        false
                    }
                }
                Op::Upload { into, .. } | Op::BgUntile { into } | Op::Storage { into } => {
                    if !into.untile_ready(completed) || blocked_textures.contains(&tex_key(into)) {
                        blocked_textures.insert(tex_key(into));
                        true
                    } else {
                        false
                    }
                }
                Op::Copy { from, into, .. } => {
                    let (fk, ik) = (tex_key(from), tex_key(into));
                    if !from.untile_ready(completed)
                        || !into.untile_ready(completed)
                        || blocked_textures.contains(&fk)
                        || blocked_textures.contains(&ik)
                    {
                        blocked_textures.insert(fk);
                        blocked_textures.insert(ik);
                        true
                    } else {
                        false
                    }
                }
                Op::Shows { handle, hosted } => {
                    let hk = tex_key(hosted);
                    if !hosted.untile_ready(completed)
                        || blocked_textures.contains(&hk)
                        || blocked_handles.contains(handle)
                    {
                        blocked_textures.insert(hk);
                        blocked_handles.insert(*handle);
                        true
                    } else {
                        false
                    }
                }
            };
            if blocked {
                deferred.push(op);
            } else {
                ready.push(op);
            }
        }
        *queued = deferred;
        self.pending.store(!queued.is_empty(), Release);
        ready
    }

    #[cfg(test)]
    fn submission(&self, fast: bool, frame: u64, trim: impl FnOnce(), compact: impl FnOnce()) -> Vec<Op> {
        self.submission_ready(fast, frame, u64::MAX, trim, compact)
    }

    fn submission_ready(
        &self,
        fast: bool,
        frame: u64,
        completed: u64,
        trim: impl FnOnce(),
        compact: impl FnOnce(),
    ) -> Vec<Op> {
        let has_fresh = self.fresh.swap(false, std::sync::atomic::Ordering::AcqRel);
        let need_trim = !fast || self.trimmed.load(Acquire) != frame || has_fresh;
        if need_trim {
            trim();
            self.trimmed.store(frame, Release);
        }
        compact();
        if !need_trim && !self.pending.load(Acquire) {
            Vec::new()
        } else {
            self.take_ready(completed)
        }
    }
}

static OPS: OpQueue = OpQueue::new();

/// Help the drain resolve large bursts without waiting for a single
/// thread to create every texture. The drain visits ops front to back,
/// so helpers work from the back. `Hosted::texture` uses a `OnceLock`.
/// The drain still resolves every reference and owns the command order.
/// Upload buffer and relocated texture release.
pub(crate) fn prepare_burst(ops: &[Op]) {
    const MIN_BATCH: usize = 64;
    if ops.len() < MIN_BATCH {
        return;
    }
    let mut seen = crate::host::FastSet::default();
    let mut pending = Vec::new();
    let mut note = |h: &Arc<Hosted>| {
        if h.made().is_none() && !h.unmade() && seen.insert(Arc::as_ptr(h) as usize) {
            pending.push(h.clone());
        }
    };
    for op in ops.iter().rev() {
        match op {
            Op::Copy { from, into, .. } => {
                note(into);
                note(from);
            }
            #[cfg(feature = "runtime-shader-compiler")]
            Op::Untile { into, .. } => note(into),
            Op::Upload { into, .. } | Op::BgUntile { into } | Op::Storage { into } => note(into),
            Op::Shows { hosted, .. } => note(hosted),
        }
    }
    if pending.len() < MIN_BATCH {
        return;
    }

    // One bounded queue per helper. On a small CPU, a full queue or a
    // failed thread start, normal inline resolution covers the remainder.
    static HELPERS: std::sync::OnceLock<Vec<std::sync::mpsc::SyncSender<Vec<Arc<Hosted>>>>> = std::sync::OnceLock::new();
    let helpers = HELPERS.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        (0..burst_workers(cpus))
            .filter_map(|_| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Arc<Hosted>>>(1);
                std::thread::Builder::new()
                    .name("larp-mips-burst".into())
                    .spawn(move || {
                        crate::host::frame_thread();
                        for batch in rx {
                            for h in batch {
                                let _ = h.texture(crate::texevents::Maker::Drain);
                            }
                        }
                    })
                    .ok()
                    .map(|_| tx)
            })
            .collect()
    });
    if helpers.is_empty() {
        return;
    }
    let share = pending.len().div_ceil(helpers.len() + 1);
    for (helper, chunk) in helpers.iter().zip(pending.chunks(share)) {
        let _ = helper.try_send(chunk.to_vec());
    }
}

fn burst_workers(cpus: usize) -> usize {
    (cpus / 2).saturating_sub(1).min(3)
}

#[test]
fn burst_workers_leave_capacity_for_gameplay_and_the_drain() {
    assert_eq!(burst_workers(1), 0);
    assert_eq!(burst_workers(2), 0);
    assert_eq!(burst_workers(4), 1);
    assert_eq!(burst_workers(6), 2);
    assert_eq!(burst_workers(12), 3);
    assert_eq!(burst_workers(64), 3);
}

/// What waits for the submission about to start, in order.
#[cfg(test)]
pub(crate) fn take() -> Vec<Op> {
    OPS.take_ready(u64::MAX)
}

/// The record of `handle`, or the premise its use breaks: not of a
/// handle's shape or never handed out ([`UNKNOWN`]), released ([`STALE`]).
fn record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record_in(&mut m.slots, handle)
}

/// [`record`], in the handles' slots alone (beside the store).
fn record_in(slots: &mut [Slot], handle: u64) -> Result<&mut Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = slots.get_mut(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_mut().ok_or(STALE)
}

/// Opens a change of `r` to the levels from `first` on, bringing `new`:
/// with the store's texture of its name if it has one (no read), else a
/// texture of its own.
fn open_change(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32)) {
    let shape = crate::texevents::handle_shape(&r.key, first);
    open_change_of(store, r, first, new, shape);
}

fn open_change_of(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32), shape: Option<Arc<Shape>>) {
    let name = r.range.content.filter(|_| !r.range.cpu_read).map(|c| Name { path: c.path, index: c.index, first });
    let found = match (&shape, name) {
        (Some(_), Some(name)) => store.find(name, &r.key, r.range.texinfo),
        _ => None,
    };
    let (hosted, found, found_hashes) = match found {
        Some((hosted, hashes)) => (Some(hosted), true, hashes),
        None => (shape.as_deref().and_then(Hosted::for_handle), false, None),
    };
    if shape.is_none() {
        premise(PLACE, || {
            format!(
                "the layout library knows no console layout of texinfo {:#x}'s description (class {:#x}): its levels \
                 are not uploaded",
                r.range.texinfo, r.range.class
            )
        });
    }
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        shape,
        hosted,
        open: 0,
        issued: false,
        done: BTreeSet::new(),
        name,
        found,
        found_hashes,
        hashes: Hashes::new(),
    });
}

/// The levels of `r`'s description.
fn levels_of(r: &Record) -> u32 {
    crate::texevents::handle_shape(&r.key, 0).map_or(0, |s| s.layout().desc.mips)
}

/// A handle for `range`, with a host texture of its levels being filled: the
/// change is open until [`issued`]. Never 0.
pub fn hand_out(range: &Range) -> u64 {
    hand_out_wanting(range).0
}

/// [`hand_out`], with what [`wants_reads`] says of the handle's change.
pub fn hand_out_wanting(range: &Range) -> (u64, bool) {
    add(if range.kind == Kind::Whole { HANDED_WHOLE } else { HANDED_IN_PLACE }, 1);
    let key = crate::resource::placed_desc_key(&range.desc);
    if range.content.is_none() && !range.cpu_read {
        let texinfo = range.texinfo;
        premise(KEPT_UNNAMED, || format!("texinfo {texinfo:#x} handed out with no name: its textures are not kept"));
    }
    let mut record = Record {
        range: *range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: None,
    };
    let shape = crate::texevents::handle_shape(&key, range.first);
    let mips = shape.as_ref().map_or(0, |s| s.layout().desc.mips);
    with_mips(|m| {
        open_change_of(&mut m.store, &mut record, range.first, (range.first, mips.max(range.first)), shape);
        let wants = open_change_wants_reads(&record);
        (insert(m, record), wants)
    })
}

/// `record` under a handle of its own: [`HANDLE`] (no record's) when every
/// index is in use.
fn insert(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.slots.len() < 1 << INDEX_BITS => {
            m.slots.push(Slot { generation: 1, record: None });
            m.slots.len() as u32 - 1
        }
        None => {
            premise(UNKNOWN, || "every handle index is in use: a handle of no record is handed out".into());
            let_go(&mut m.store, &record);
            return HANDLE;
        }
    };
    let slot = &mut m.slots[index as usize];
    slot.record = Some(record);
    handle_of(index, slot.generation)
}

/// The record of a mip handle, or the premise its use breaks ([`record`]'s,
/// or [`OTHER_KIND`] for a loaded handle).
fn mip_record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record(m, handle).and_then(|r| if r.loaded.is_some() { Err(OTHER_KIND) } else { Ok(r) })
}

/// `handle`'s record goes and its index is free: a handle used from now on
/// names no record. Its registry entry leaves with it
/// (`crate::texevents::handle_released`, under the handles' lock: a change
/// that completes on a worker finds the record gone, and shows nothing at
/// the handle again).
fn free(m: &mut Mips, handle: u64) {
    let Some((index, _)) = parts(handle) else { return };
    let Some(slot) = m.slots.get_mut(index as usize) else { return };
    slot.record = None;
    slot.generation = slot.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    crate::texevents::handle_released(handle);
}

// A volume read must supply the entire suffix if a failed or queued change
// could leave a gap between the requested delta and the shown levels.
fn level_delta(r: &Record, first: u32) -> (u32, u32) {
    let before = r.target;
    if first < before
        && r.key[0] == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 as u32
        && (!r.shown_whole
            || r.shown.as_ref().is_none_or(|(base, ..)| *base > before)
            || r.changes.iter().any(|c| c.first > before))
    {
        return (first, levels_of(r).max(first));
    }
    (first, before.max(first))
}

// A complete, unshifted 2D read can replace missing retained mips or slices.
// Keep the normal delta until all replacement pieces have landed.
fn read_levels(r: &Record, c: &Change, shape: &Shape, offset: u64, len: usize) -> (u32, u32) {
    let layout = shape.layout();
    if offset == 0
        && len as u64 >= layout.size
        && r.range.kind == Kind::InPlace
        && !r.range.shifted
        && !c.found
        && c.new.0 < c.new.1
        && c.new.1 < layout.desc.mips
        && layout.desc.dimension == larp_formats::texture::Dimension::Tex2d
        && (!r.shown_whole
            || r.shown.as_ref().is_none_or(|(base, ..)| *base > c.new.1)
            || r.changes.front().is_some_and(|front| front.id != c.id))
    {
        return (c.first, layout.desc.mips);
    }
    c.new
}

fn missing_pieces(done: &BTreeSet<(u32, u32)>, (first, end): (u32, u32), slices: u32) -> usize {
    (first..end)
        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
        .filter(|p| !done.contains(p))
        .count()
}

fn record_pieces(c: &mut Change, new: (u32, u32), slices: u32, pieces: Vec<(u32, u32)>) {
    c.done.extend(pieces);
    if new.1 > c.new.1 && missing_pieces(&c.done, new, slices) == 0 {
        c.new = new;
    }
}

/// The in-place handle's level set becomes the levels from `first` on
/// (fewer than it holds: a growth, whose new levels' reads follow; more: a
/// drop, with no read). The change is open until [`issued`]; the handle
/// shows its levels as before until the change is complete. A change may be
/// opened while an earlier one of the handle still waits for its reads: they
/// complete in the order they were opened.
/// Gives what [`wants_reads`] says of the change.
pub fn set_levels(handle: u64, first: u32) -> bool {
    with_mips(|m| {
        open_levels(m, handle, first);
        mip_record(m, handle).map_or(true, |r| open_change_wants_reads(r))
    })
}

/// [`set_levels`] of a change that makes no read, then its [`issued`].
pub fn set_levels_issued(handle: u64, first: u32) {
    with_mips(|m| {
        open_levels(m, handle, first);
        issue(m, handle);
    });
}

fn open_levels(m: &mut Mips, handle: u64, first: u32) {
    if let Err(kind) = mip_record(m, handle).map(|_| ()) {
        return premise(kind, || format!("set_levels({handle:#x}, {first})"));
    }
    let Ok(r) = record_in(&mut m.slots, handle) else { return };
    let before = r.target;
    add(if first < before { GROWN } else { SHRUNK }, 1);
    let delta = level_delta(r, first);
    open_change(&mut m.store, r, first, delta);
}

/// Whether the front end makes the storage reads of the handle's open
/// change: not for one whose texture was found in the store (but with
/// [`kept_check`], which reads it to compare). A handle not known reads, as
/// before ([`read_into`] counts it).
pub fn wants_reads(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => open_change_wants_reads(r),
        Err(_) => true,
    })
}

fn open_change_wants_reads(r: &Record) -> bool {
    kept_check() || !r.changes.back().is_some_and(|c| !c.issued && c.found)
}

/// The front end made no read of `len` bytes for a change answered from
/// the store (counted).
pub fn not_read(len: u64) {
    add(READS_SAVED, 1);
    add(READ_BYTES_SAVED, len);
}

/// The destination of one read of the handle's open change: real memory of
/// `len` bytes, for the bytes the title's memory held from `offset` (from
/// the value of the memory field) on. The title's read is issued with this
/// address; the bytes that land in it are this module's. Never null: for a
/// handle not known, or with no open change, the bytes are dropped when they
/// have landed (counted, said once).
pub fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    read_then(handle, offset, len, |_| ())
}

/// [`read_into`] of a change's only read, then its [`issued`]: the change
/// still waits for the read to land.
pub fn read_into_issued(handle: u64, offset: u64, len: u64) -> *mut u8 {
    if len == 0 {
        issued(handle);
    }
    read_then(handle, offset, len, |m| issue(m, handle))
}

fn read_then(handle: u64, offset: u64, len: u64, then: impl FnOnce(&mut Mips)) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    add(READS, 1);
    add(READ_BYTES, len);
    // Made before the handles' lock is taken: other threads wait for that.
    let memory = Memory::for_read(len as usize);
    with_mips(|m| {
        let mut check = None;
        let change = match mip_record(m, handle) {
            Err(kind) => {
                premise(kind, || format!("read_into({handle:#x}, {offset:#x}, {len:#x})"));
                None
            }
            Ok(r) => {
                if offset.saturating_add(len) > r.range.size {
                    let size = r.range.size;
                    premise(PLACE, || {
                        format!("a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range of {size:#x} bytes")
                    });
                }
                let (key, kind, shifted) = (r.key, r.range.kind, r.range.shifted);
                match r.changes.back_mut().filter(|c| !c.issued) {
                    // A change answered from the store: read only for the
                    // check, which the change does not wait for.
                    Some(c) if c.found => {
                        if let (true, Some(name), Some(shape), Some(hosted)) =
                            (kept_check(), c.name, c.shape.clone(), c.hosted.clone())
                        {
                            check = Some(Box::new(Check {
                                name,
                                key,
                                kind,
                                shifted,
                                first: c.first,
                                new: c.new,
                                shape,
                                hosted,
                                expected: c.found_hashes.clone(),
                            }));
                        } else {
                            premise(KEPT_READ, || {
                                format!("read_into({handle:#x}, {offset:#x}, {len:#x}) of a change answered from the store")
                            });
                        }
                        None
                    }
                    Some(c) => {
                        c.open += 1;
                        Some(c.id)
                    }
                    None => {
                        premise(NO_CHANGE, || format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open"));
                        None
                    }
                }
            }
        };
        let at = memory.at;
        m.buffers.insert(
            at as usize,
            Buffer { handle, change, offset, memory, landed: BTreeMap::new(), covered: 0, failed: false, check },
        );
        BUFFERS.fetch_add(1, Relaxed);
        then(m);
        at
    })
}

/// Every read of the handle's open change has been asked for
/// ([`read_into`]): the change is complete when they have all landed, at
/// once if there is none.
pub fn issued(handle: u64) {
    with_mips(|m| issue(m, handle));
}

fn issue(m: &mut Mips, handle: u64) {
    if let Err(kind) = mip_record(m, handle).map(|_| ()) {
        return premise(kind, || format!("issued({handle:#x})"));
    }
    let Ok(r) = record_in(&mut m.slots, handle) else { return };
    match r.changes.iter_mut().rev().find(|c| !c.issued) {
        Some(c) => c.issued = true,
        None => return premise(NO_CHANGE, || format!("issued({handle:#x}) with no change open")),
    }
    advance(&mut m.store, handle, r);
}

/// Runs a pass over many handles on this thread: what it lets go goes to the
/// reaper together, at its end.
pub fn pass<R>(work: impl FnOnce() -> R) -> R {
    crate::host::retire_together(work)
}

/// Whether a read into the handle is still to land (the title's question
/// before it releases or drops: `tex_mip_release_ready_q`,
/// `tex_mip_drop_ready_q` are true when this is false).
pub fn reads_pending(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

/// The handle is the title's no longer. Its texture is freed when no
/// submission in flight can read it and no slot shows it.
pub fn release(handle: u64) {
    with_mips(|m| {
        let pending = match mip_record(m, handle) {
            Ok(r) => r.changes.iter().any(|c| c.open > 0),
            Err(kind) => return premise(kind, || format!("release({handle:#x})")),
        };
        if pending {
            premise(UNLANDED, || format!("handle {handle:#x} released with reads still to land (dropped as they land)"));
        }
        add(RELEASED, 1);
        if let Ok(r) = record_in(&mut m.slots, handle) {
            let_go(&mut m.store, r);
        }
        free(m, handle);
    });
}

/// The store's textures `r` uses (its found changes', the one it shows) are
/// let go: those no other user holds are kept ([`Store::release`]).
fn let_go(store: &mut Store, r: &Record) {
    for c in r.changes.iter().filter(|c| c.found) {
        if let (Some(name), Some(hosted)) = (c.name, &c.hosted) {
            store.release(name, hosted);
        }
    }
    if let (Some(name), Some((_, _, hosted))) = (r.shown_name, &r.shown) {
        store.release(name, hosted);
    }
}

/// The title's view write for a texture whose memory field is a handle: the
/// arguments of the console's device method 0x230 as the title's view writer
/// built them (`resource` the texture's description, `desc` the view's, with
/// the handle where the address was: words 10 and 11), and the slot. The
/// slot is made at the next submission after the texture's copies; a handle
/// with no texture yet, or not known, gets a null slot.
///
/// # Safety
/// `resource` and `desc` are readable for the call; `slot` is a descriptor
/// slot the title owns, or 0.
pub unsafe extern "system" fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    if resource.is_null() || desc.is_null() {
        premise(UNKNOWN, || "a view of a handle with no description".into());
        return;
    }
    // SAFETY: the caller's descriptions.
    let (resource, desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    view_of(&resource, &desc, slot, false);
}

/// [`view`], also for device method 0x230 called with a handle
/// (`via_device`: a view writer the front end does not replace; counted).
pub(crate) fn view_of(resource: &[u32; 14], desc: &[u32; 16], slot: u64, via_device: bool) {
    let _zone = larp_tracy::zone_fine!("mips: a view of a handle");
    let handle = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    add(if via_device { VIEWS_DEVICE } else { VIEWS }, 1);
    let first = crate::resource::first_mip(desc);
    with_mips(|m| match record(m, handle) {
        Err(kind) => premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}")),
        Ok(r) => {
            if crate::resource::placed_desc_key(resource) != r.key {
                let (texinfo, class) = (r.range.texinfo, r.range.class);
                premise(OTHER_DESC, || {
                    format!(
                        "a view of handle {handle:#x} (texinfo {texinfo:#x}, class {class:#x}) with description \
                         {resource:x?}, not the handle's {:x?}",
                        r.key
                    )
                });
            }
            // Levels below those shown that a change still on its way
            // brings: the title swapped them in before their reads landed.
            if let Some((shown, ..)) = r.shown
                && first < shown
                && r.changes.iter().any(|c| c.first <= first)
            {
                premise(UNLANDED, || {
                    format!("a view of handle {handle:#x} from level {first}, whose reads have not all landed (shown from {shown})")
                });
            }
        }
    });
    if slot != 0 {
        crate::descriptor::write_mip_view(slot, View::placed(false, *resource, *desc));
    }
}


/// Where a storage request's destination `[at, at + len)` lies.
pub enum Destination {
    /// In title memory (none of this module's).
    Title,
    /// Inside a transient buffer ([`read_into`]): written there, in the
    /// memory the hold keeps until the request has ended ([`landed`]).
    Buffer(Hold),
    /// At a handle, or partly inside a buffer: no memory to write (counted,
    /// said once).
    Refused,
}

/// Where the storage queue writes a request's bytes, asked when the request
/// is enqueued and kept with it to its end (`larp_hle` dstorage
/// `enqueue_request`, `into_destination`, [`landed`]): from then on the
/// request names the memory, so a buffer's memory is held from then on.
pub fn destination(at: usize, len: usize) -> Destination {
    if is_handle(at as u64) {
        premise(OUTSIDE, || format!("a read names {at:#x}+{len:#x}: a handle, as its destination"));
        return Destination::Refused;
    }
    if BUFFERS.load(Relaxed) == 0 {
        return Destination::Title;
    }
    let end = at.saturating_add(len);
    let found = with_mips(|m| {
        let before = m.buffers.range(..=at).next_back().filter(|&(&a, b)| a + b.memory.len > at);
        let after = m.buffers.range(at..end).next().filter(|&(&a, _)| a > at);
        match (before, after) {
            (Some((&a, b)), None) if end <= a + b.memory.len => {
                Some(Destination::Buffer(Hold { memory: b.memory.clone(), from: at - a, len }))
            }
            (None, None) => Some(Destination::Title),
            _ => None,
        }
    });
    found.unwrap_or_else(|| {
        premise(OUTSIDE, || format!("a read into {at:#x}+{len:#x} runs past a mip handle's buffer"));
        Destination::Refused
    })
}

/// Adds `[from, to)` to `landed` (a buffer's pieces landed: disjoint ranges,
/// start to end), joined with those it meets or touches: the bytes it adds
/// to those covered, and whether it meets bytes already landed.
fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> (usize, bool) {
    let joined: Vec<(usize, usize)> =
        landed.range(..=to).rev().take_while(|&(_, &end)| end >= from).map(|(&s, &e)| (s, e)).collect();
    let (mut start, mut end, mut before, mut twice) = (from, to, 0, false);
    for (s, e) in joined {
        landed.remove(&s);
        twice |= s < to && e > from;
        before += e - s;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    (end - start - before, twice)
}

/// A storage request into `into` ended, `ok` or failed (`larp_hle`
/// dstorage, on the worker, before the status entry after it is written).
/// If that lies in a transient buffer, the bytes it names are landed; the
/// buffer whose every byte has then landed is detiled here and its uploads
/// queued, and the changes this completes are completed here. The request's
/// hold on the buffer's memory goes at the end.
pub fn landed(into: Destination, ok: bool) {
    let Destination::Buffer(hold) = into else { return };
    if hold.len == 0 {
        return;
    }
    // The buffer, once all its bytes have landed, with what its change
    // needs for the detiling (or, a read for the check, the found texture).
    enum Work {
        Change { id: u64, shape: Arc<Shape>, hosted: Arc<Hosted>, new: (u32, u32), cpu: bool, image: Image, origin: (Kind, bool) },
        Check(Box<Check>, Image),
    }
    type Image = Option<(Option<larp_formats::texture::Layout>, u32)>;
    let complete = with_mips(|m| {
        // The hold keeps the memory, so no other buffer starts at its
        // address: the entry there, if any, is the hold's buffer. None: every
        // byte of it had landed before, all this request's among them.
        let start = hold.memory.at as usize;
        let (from, len) = (hold.from, hold.len);
        let Some(b) = m.buffers.get_mut(&start) else {
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of a buffer at {start:#x} landed after all its bytes had")
            });
            return None;
        };
        let size = b.memory.len;
        if from + len > size {
            // (Not by `destination`, which refuses it: its bytes are not
            // counted.)
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} runs past it")
            });
            return None;
        }
        let (added, twice) = cover(&mut b.landed, from, from + len);
        b.covered += added;
        b.failed |= !ok;
        if twice {
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} brings bytes \
                     that had landed (requests that overlap): counted once"
                )
            });
        }
        if b.covered < size {
            return None;
        }
        let mut b = m.buffers.remove(&start)?;
        BUFFERS.fetch_sub(1, Relaxed);
        let handle = b.handle;
        if b.failed {
            premise(UNLANDED, || format!("a read into handle {handle:#x}'s buffer failed: its levels are not uploaded"));
        }
        // A read for the check alone: compared whether the handle lives or
        // not, with no change to wait for it.
        if let Some(check) = b.check.take() {
            if b.failed {
                return None;
            }
            let image = (check.shifted && check.first > 0).then(|| (shifted_layout(&check.key, check.first), check.first));
            return Some((b, Work::Check(check, image)));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return None };
        let id = b.change?;
        let cpu = r.range.cpu_read;
        let origin = (r.range.kind, r.range.shifted);
        let i = r.changes.iter().position(|c| c.id == id)?;
        let c = &r.changes[i];
        if let (Some(shape), Some(hosted), false) = (c.shape.clone(), c.hosted.clone(), b.failed) {
            let image = (r.range.shifted && c.first > 0).then(|| (shifted_layout(&r.key, c.first), c.first));
            let new = read_levels(r, c, &shape, b.offset, b.memory.len);
            return Some((b, Work::Change { id, shape, hosted, new, cpu, image, origin }));
        }
        // (Nothing to detile: the change goes on without it.)
        r.changes[i].open -= 1;
        advance(&mut m.store, handle, r);
        None
    });
    let Some((b, work)) = complete else { return };
    let handle = b.handle;
    let shifted_image = |image: Image| match image {
        Some((Some(layout), first)) => Some((layout, first)),
        Some((None, first)) => {
            premise(PLACE, || {
                format!(
                    "the layout library knows no console layout of handle {handle:#x}'s description shifted to level \
                     {first}: its read is detiled by the full one"
                )
            });
            None
        }
        None => None,
    };
    // SAFETY: every byte of it has landed.
    let bytes = unsafe { b.memory.bytes() };
    let (id, d, shape, new, origin) = match work {
        Work::Check(check, image) => {
            let image = shifted_image(image);
            let d = detile(&check.shape, &check.hosted, check.new, b.offset, bytes, false, image.as_ref(), DETILED_BYTES, true, false);
            // (Its upload is not queued: the found texture stays as it is.)
            compare(&check, handle, &d.hashes);
            return;
        }
        Work::Change { id, shape, hosted, new, cpu, image, origin } => {
            let image = shifted_image(image);
            let d = detile(&shape, &hosted, new, b.offset, bytes, cpu, image.as_ref(), DETILED_BYTES, kept_check(), true);
            if (d.upload.is_some() || d.untile.is_some()) && mips_precreate_enabled() {
                let _ = hosted.texture(crate::texevents::Maker::Thread);
            }
            (id, d, shape, new, origin)
        }
    };
    if d.misplaced {
        let (offset, size) = (b.offset, b.memory.len);
        premise(PLACE, || {
            format!(
                "a read {offset:#x}+{size:#x} of handle {handle:#x} does not hold whole the levels {}..{} it brings where \
                 the layout puts them (size {:#x}, slice size {:#x}, {} slices, {:?}, thick {}, {} samples): what it \
                 does not hold whole is not uploaded",
                new.0,
                new.1,
                shape.layout().size,
                shape.layout().slice_size,
                shape.layout().slices,
                shape.layout().desc.dimension,
                shape.layout().thick,
                shape.layout().desc.samples,
            )
        });
    }
    if let (Some(claim), Some(Op::Upload { copies, .. })) = (b.memory.txp.get(), &d.upload) {
        crate::ttpf_packs::audit_stock(claim, &d.done, copies, d.base);
    }
    // The buffer goes here, its bytes in upload memory: the map's reference
    // to its memory with it, which the memory outlives while a request still
    // holds it.
    drop(b);
    with_mips(|m| {
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        // Queued under the handles' lock, before a completion it allows.
        if d.upload.is_some() || d.untile.is_some() {
            OPS.publish(d.upload.into_iter().chain(d.untile), || {});
        }
        for (slice, image) in d.cpu {
            r.cpu_slices.insert(slice, image);
        }
        if r.range.cpu_read && r.cpu_image.is_none() {
            r.cpu_image = cpu_image_of(r, &shape);
        }
        let Some(c) = r.changes.iter_mut().find(|c| c.id == id) else { return };
        let layout = shape.layout();
        let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
        record_pieces(c, new, slices, d.done);
        c.hashes.extend(d.hashes.into_iter().map(|(piece, hash)| (piece, (hash, origin.0, origin.1))));
        c.open -= 1;
        advance(&mut m.store, handle, r);
    });
}

pub(crate) struct TxpTarget {
    handle: u64,
    id: u64,
    memory: Arc<Memory>,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    pub(crate) new: (u32, u32),
    pub(crate) slices: u32,
    pub(crate) cpu_read: bool,
    pub(crate) offset: u64,
}

pub(crate) fn txp_target(hold: &Hold) -> Option<TxpTarget> {
    if hold.len == 0 || kept_check() {
        return None;
    }
    let start = hold.memory.at as usize;
    with_mips(|m| {
        let b = m.buffers.get(&start)?;
        if !Arc::ptr_eq(&b.memory, &hold.memory) || b.covered != 0 || b.failed || b.check.is_some() {
            return None;
        }
        let (id, handle, offset) = (b.change?, b.handle, b.offset);
        let r = record_in(&mut m.slots, handle).ok()?;
        let c = r.changes.iter().find(|c| c.id == id)?;
        if c.found || c.open != 1 || !c.done.is_empty() || (r.range.shifted && c.first > 0) {
            return None;
        }
        let (shape, hosted) = (c.shape.clone()?, c.hosted.clone()?);
        let layout = shape.layout();
        let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
        let len = hold.memory.len as u64;
        let whole = offset == 0 && len >= layout.size;
        if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
            return None;
        }
        let new = (c.new.0, c.new.1.min(layout.desc.mips));
        let slices = if three_d { 1 } else { layout.slices };
        if new.0 >= new.1 {
            return None;
        }
        let end = offset.checked_add(len)?;
        let held = whole
            || (new.0..new.1).all(|level| {
                (0..slices).all(|slice| {
                    let (a, z) = place(layout, level, slice);
                    a >= offset && z <= end
                })
            });
        held.then(|| TxpTarget {
            handle,
            id,
            memory: hold.memory.clone(),
            shape,
            hosted,
            new,
            slices,
            cpu_read: r.range.cpu_read,
            offset,
        })
    })
}

impl TxpTarget {
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        self.shape.layout()
    }
    pub(crate) fn fresh(&self) -> Option<Arc<Hosted>> {
        let fresh = Hosted::for_storage(&self.shape)?;
        fresh.texture(crate::texevents::Maker::Thread)?;
        Some(fresh)
    }
    pub(crate) fn subresource(&self, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
        subresource(&self.shape, hosted, level, slice)
    }
    pub(crate) fn cpu_rows(&self) -> Option<(u32, u32)> {
        let layout = self.shape.layout();
        let m = layout.mips.first()?;
        Some((m.width * layout.desc.element_bytes, m.height))
    }
    pub(crate) fn publish(&self, fresh: &Arc<Hosted>, cpu: Vec<(u32, Vec<u8>)>) -> bool {
        with_mips(|m| {
            let start = self.memory.at as usize;
            let Some(b) = m.buffers.get(&start) else { return false };
            if b.handle != self.handle || !Arc::ptr_eq(&b.memory, &self.memory)
                || b.covered != 0 || b.failed || b.change != Some(self.id)
            {
                return false;
            }
            let Ok(r) = record_in(&mut m.slots, self.handle) else { return false };
            let Some(c) = r.changes.iter_mut().find(|c| c.id == self.id) else { return false };
            if c.found || c.open != 1 || !c.done.is_empty() || !c.issued
                || !c.hosted.as_ref().is_some_and(|h| Arc::ptr_eq(h, &self.hosted))
            {
                return false;
            }
            c.hosted = Some(fresh.clone());
            let slices = self.slices;
            c.done.extend((self.new.0..self.new.1).flat_map(|level| (0..slices).map(move |slice| (level, slice))));
            c.open = 0;
            for (slice, image) in cpu {
                r.cpu_slices.insert(slice, image);
            }
            if r.range.cpu_read && r.cpu_image.is_none() {
                r.cpu_image = cpu_image_of(r, &self.shape);
            }
            m.buffers.remove(&start);
            BUFFERS.fetch_sub(1, Relaxed);
            OPS.publish(std::iter::once(Op::Storage { into: fresh.clone() }), || {});
            let r = record_in(&mut m.slots, self.handle).expect("validated under mip lock");
            advance(&mut m.store, self.handle, r);
            true
        })
    }
}

/// Whole-texture 2D metadata for a streamed mip buffer eligible for `NVTEX1`
/// request-log recording (`LARP_NVTEX_RECORD`) or zero-detile store bypass
/// (`LARP_NVTEX_STORE`).
#[derive(Debug, Clone, Copy)]
#[cfg(feature = "runtime-shader-compiler")]
pub struct NvTexBufferMeta {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub swizzle_mode: u32,
    pub tiled_size: u64,
    pub cpu_read: bool,
}

/// Inspects a DirectStorage `Hold` into a transient mip buffer and returns its
/// 2D whole-texture metadata if eligible for `NVTEX1` record/bypass.
///
/// Callers should gate this behind `crate::nvtex_store::is_active()` so
/// default-OFF runs take zero locks.
#[cfg(feature = "runtime-shader-compiler")]
pub fn nvtex_buffer_meta(hold: &Hold) -> Option<NvTexBufferMeta> {
    if hold.from != 0 || hold.len == 0 || hold.len != hold.memory.len {
        return None;
    }
    let start = hold.memory.at as usize;
    with_mips(|m| {
        let b = m.buffers.get(&start)?;
        if b.offset != 0 || b.covered != 0 || b.failed || b.check.is_some() {
            return None;
        }
        let id = b.change?;
        let r = record_in(&mut m.slots, b.handle).ok()?;
        let c = r.changes.iter().find(|c| c.id == id)?;
        let shape = c.shape.as_ref()?;
        let hosted = c.hosted.as_ref()?;
        let format = hosted.desc().Format.0 as u32;
        if larp_formats::texture::format(format).is_none() {
            return None;
        }
        let layout = if r.range.shifted && c.first > 0 {
            shifted_layout(&r.key, c.first)?
        } else {
            shape.layout().clone()
        };
        if layout.desc.dimension != larp_formats::texture::Dimension::Tex2d
            || layout.slices != 1
            || layout.desc.samples != 1
            || layout.thick
            || !layout.addressable()
            || (b.memory.len as u64) < layout.size
        {
            return None;
        }
        Some(NvTexBufferMeta {
            format,
            width: layout.desc.width,
            height: layout.desc.height,
            mips: layout.mips.len() as u32,
            swizzle_mode: layout.desc.swizzle.0,
            tiled_size: layout.size,
            cpu_read: r.range.cpu_read,
        })
    })
}

/// Attempts to satisfy a whole-texture streamed mip buffer directly from the
/// active `NVTEX1` store (`LARP_NVTEX_STORE`), bypassing archive read, zlib
/// inflate, BCPack decode, and Xbox `Layout::detile` / `untile_sw4kb`.
///
/// Returns `true` iff every requested mip level was verified, copied into D3D12
/// upload memory, and published on `OPS` (completing the transient buffer
/// identically to [`landed`]). Returns `false` on miss, disabled store,
/// footprint mismatch, or any integrity error — leaving `m.buffers` completely
/// untouched so the caller fails closed cleanly to the stock Xbox path.
#[cfg(feature = "runtime-shader-compiler")]
pub fn try_land_from_nvtex(
    hold: &Hold,
    key: &crate::nvtex_store::TextureKey,
    had_bcpack: bool,
) -> bool {
    let Some(store) = crate::nvtex_store::global_store() else {
        return false;
    };
    if hold.from != 0 || hold.len == 0 || hold.len != hold.memory.len || kept_check() {
        return false;
    }
    let start = hold.memory.at as usize;

    // Phase 1: brief metadata snapshot without mutating `m.buffers`.
    let candidate = with_mips(|m| {
        let b = m.buffers.get(&start)?;
        if b.offset != 0 || b.covered != 0 || b.failed || b.check.is_some() {
            return None;
        }
        let handle = b.handle;
        let id = b.change?;
        let r = record_in(&mut m.slots, handle).ok()?;
        if r.range.cpu_read {
            return None;
        }
        let c = r.changes.iter().find(|c| c.id == id)?;
        let (shape, hosted) = (c.shape.clone()?, c.hosted.clone()?);
        let (layout, shift) = if r.range.shifted && c.first > 0 {
            (shifted_layout(&r.key, c.first)?, c.first)
        } else {
            (shape.layout().clone(), 0)
        };
        if layout.desc.dimension != larp_formats::texture::Dimension::Tex2d
            || layout.slices != 1
            || layout.desc.samples != 1
            || layout.thick
            || !layout.addressable()
            || (b.memory.len as u64) < layout.size
        {
            return None;
        }
        Some((handle, id, shape, hosted, c.new, layout, shift))
    });
    let Some((handle, id, shape, hosted, new, layout, shift)) = candidate else {
        return false;
    };

    // Phase 2: lock-free NVTEX1 lookup, BLAKE3 verification, footprint check,
    // and direct copy into D3D12 upload memory.
    let (entry, linear) = match store.lookup_verified(key) {
        crate::nvtex_store::LookupResult::Miss => {
            crate::nvtex_store::record_miss();
            return false;
        }
        crate::nvtex_store::LookupResult::CorruptOrUnsupported(reason) => {
            crate::nvtex_store::record_corrupt_fallback(&reason);
            return false;
        }
        crate::nvtex_store::LookupResult::Hit { entry, linear } => (entry, linear),
    };

    let levels_start = new.0.max(shift);
    let levels_end = new.1.min(layout.desc.mips + shift);
    if levels_start >= levels_end {
        crate::nvtex_store::record_miss();
        return false;
    }

    let mut parts = Vec::with_capacity((levels_end - levels_start) as usize);
    let mut total = 0u64;
    for level in levels_start..levels_end {
        let mip_in_store = level - shift;
        let Some(fp) = entry.footprints.get(mip_in_store as usize) else {
            crate::nvtex_store::record_corrupt_fallback("missing NVTEX1 mip footprint");
            return false;
        };
        let Some(sub) = subresource(&shape, &hosted, level, 0) else {
            crate::nvtex_store::record_miss();
            return false;
        };
        let Some((mut f, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
            crate::nvtex_store::record_miss();
            return false;
        };
        if fp.mip_level != mip_in_store
            || fp.height_blocks != rows
            || u64::from(fp.width_blocks) * u64::from(layout.desc.element_bytes) != row_bytes
        {
            crate::nvtex_store::record_corrupt_fallback("NVTEX1 mip footprint disagrees with host D3D12 texture");
            return false;
        }
        total = total.next_multiple_of(PLACEMENT);
        f.Offset = total;
        total += n;
        parts.push((level, sub, f, rows, row_bytes, n, *fp));
    }

    let Some((buffer, at, data)) = crate::texevents::upload_memory(total) else {
        crate::nvtex_store::record_miss();
        return false;
    };

    let mut copies = Vec::with_capacity(parts.len());
    let mut done = Vec::with_capacity(parts.len());
    let mut bytes_served = 0u64;
    for &(level, sub, mut f, rows, row_bytes, n, ref fp) in &parts {
        // SAFETY: `upload_memory(total)` allocated `data` for `total` bytes and
        // `f.Offset + n <= total`.
        let copied = unsafe {
            crate::nvtex_store::copy_mip_into_upload(
                fp,
                linear.as_ref(),
                data.add(f.Offset as usize),
                f.Footprint.RowPitch,
                rows,
                row_bytes,
                n,
            )
        };
        let Ok(copied) = copied else {
            crate::nvtex_store::record_corrupt_fallback("NVTEX1 copy_mip_into_upload validation failed");
            return false;
        };
        bytes_served += copied;
        done.push((level, 0u32));
        f.Offset += at;
        copies.push((sub, f));
    }

    if mips_precreate_enabled() {
        let _ = hosted.texture(crate::texevents::Maker::Thread);
    }
    let direct_guard = crate::untile_sw4kb::background_enabled()
        .then(|| crate::texevents::Hosted::begin_direct_write(&hosted));
    let upload_op = Op::Upload {
        into: hosted,
        buffer,
        copies,
        direct_guard,
    };

    // Phase 3: atomically retire the transient buffer and publish `Op::Upload`.
    let committed = with_mips(|m| {
        if !m
            .buffers
            .get(&start)
            .is_some_and(|b| b.covered == 0 && !b.failed && b.change == Some(id))
        {
            return false;
        }
        let Some(_b) = m.buffers.remove(&start) else {
            return false;
        };
        BUFFERS.fetch_sub(1, Relaxed);
        if let Ok(r) = record_in(&mut m.slots, handle) {
            OPS.publish(std::iter::once(upload_op), || {});
            if let Some(c) = r.changes.iter_mut().find(|c| c.id == id) {
                c.done.extend(done);
                c.open -= 1;
                advance(&mut m.store, handle, r);
            }
        }
        true
    });

    if committed {
        crate::nvtex_store::record_hit(bytes_served, had_bcpack);
    } else {
        crate::nvtex_store::record_miss();
    }
    committed
}

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;

/// What a buffer's detiling made.
struct Detiled {
    upload: Option<Op>,
    untile: Option<Op>,
    /// The upload memory's mapping, from the start of its buffer (the
    /// footprints' offsets are from there): null with no upload.
    base: *const u8,
    /// The pieces detiled, (level, slice).
    done: Vec<(u32, u32)>,
    /// A level the change brings lies partly in the buffer, or none whole.
    misplaced: bool,
    /// Level 0's slices as plain images, for [`cpu_image`].
    cpu: Vec<(u32, Vec<u8>)>,
    /// Asked for ([`kept_check`]): a hash of each piece detiled, (level,
    /// slice).
    hashes: Vec<((u32, u32), u64)>,
}

/// A hash of a piece detiled into upload memory at `data` (its footprint's
/// offset from there): the bytes of its rows, not the rows' padding.
///
/// # Safety
/// `data` holds the footprint.
unsafe fn piece_hash(data: *const u8, f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, rows: u32, row_bytes: u64) -> u64 {
    let mut h = blake3::Hasher::new();
    let (rows, pitch) = (rows as usize, f.Footprint.RowPitch as usize);
    for row in 0..f.Footprint.Depth as usize * rows {
        // SAFETY: the caller's.
        h.update(unsafe { std::slice::from_raw_parts(data.add(f.Offset as usize + row * pitch), row_bytes as usize) });
    }
    let bytes = h.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The console layout of the description `key` shifted to start at level
/// `first`, as the title shifts it (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC6C6: the width and the height shifted right by `first`, `first`
/// levels fewer).
fn shifted_layout(key: &[u32; 14], first: u32) -> Option<larp_formats::texture::Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    crate::resource::placed_layout(&k)
}

/// Where the layout puts level `level` of slice `slice` in the range's
/// image: `[start, end)`.
fn place(layout: &larp_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

/// The subresource of `hosted` (of `shape`) that holds title level `level`
/// of slice `slice`, if it holds it.
fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let d = hosted.desc();
    let mips = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

/// The footprint of subresource `sub` of a texture of description `d`, its
/// rows, the bytes of a row with no padding, and its bytes.
fn footprint(d: &D3D12_RESOURCE_DESC, sub: u32) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> {
    let host = crate::host::host()?;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0u32, 0u64, 0u64);
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            sub,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        );
    }
    (bytes != u64::MAX && bytes > 0).then_some((footprint, rows, row_bytes, bytes))
}

/// `layout` with the levels `pieces` names of slice `slice` placed where they
/// lie in a buffer that holds the range's image from `offset`, `len` bytes:
/// one slice of the buffer's size, those levels at their offsets in it (the
/// others at 0, never detiled from it). Its detiling of a level reads the
/// level's bytes where the full layout's would read them in the image.
fn relocated(
    layout: &larp_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> larp_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) { place(layout, level as u32, slice).0 - offset } else { 0 };
    }
    r
}

/// Detiles the levels of `new` whose bytes lie whole in a buffer holding the
/// range's image from `offset` (`bytes`) into upload memory, as uploads into
/// `hosted`, of `shape`. A buffer that holds the whole image is detiled by
/// the layout as it is, whatever its kind (a volume's one level set, read
/// whole). A buffer that holds a part of it is cut by the levels' places,
/// for which the layout's slices must be the title's: one after the other,
/// every level of a slice in it (not 3D, thick or several samples).
///
/// `image`: the layout the range's bytes are in and the title level its
/// level 0 is, where that is not the texture's own ([`Range::shifted`]).
/// The bytes detiled are counted in `count`. With `hashes`, each piece
/// detiled is hashed ([`Detiled::hashes`]).
#[allow(clippy::too_many_arguments)]
fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(larp_formats::texture::Layout, u32)>,
    count: usize,
    hashes: bool,
    _streamed: bool,
) -> Detiled {
    let _zone = larp_tracy::zone!("mips: detile a read");
    let mut d = Detiled {
        upload: None,
        untile: None,
        base: std::ptr::null(),
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
        hashes: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            } else if a < end && b > offset {
                d.misplaced = true;
            }
        }
    }
    if pieces.is_empty() {
        d.misplaced = true;
        return d;
    }
    // Each piece's footprint in the upload memory, from its start.
    let mut parts = Vec::with_capacity(pieces.len());
    for &(level, slice) in &pieces {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            d.misplaced = true;
            continue;
        };
        let Some((f, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
            d.misplaced = true;
            continue;
        };
        parts.push((level, slice, sub, f, rows, row_bytes, n));
    }
    #[cfg(feature = "runtime-shader-compiler")]
    let untile_mode = if _streamed { crate::untile_sw4kb::mode() } else { crate::untile_sw4kb::Mode::Off };
    #[cfg(feature = "runtime-shader-compiler")]
    let untile_enabled = untile_mode != crate::untile_sw4kb::Mode::Off;
    #[cfg(feature = "runtime-shader-compiler")]
    if untile_enabled && !cpu && !hashes {
        match untile_mode {
            crate::untile_sw4kb::Mode::Background if hosted.common_layout() => {
                let plans = parts.iter().filter_map(|&(level, slice, sub, f, rows, row_bytes, _)| {
                    crate::untile_sw4kb::plan_mip(layout, level - shift, slice, offset, bytes.len(), sub, f, rows, row_bytes)
                }).collect();
                if let Some(ready) = crate::untile_sw4kb::submit_background(bytes, plans, hosted) {
                    let ready: BTreeSet<_> = ready.into_iter().collect();
                    parts.retain(|&(level, slice, sub, f, rows, _, _)| {
                        if !ready.contains(&sub) {
                            return true;
                        }
                        d.done.push((level, slice));
                        add(count, u64::from(f.Footprint.RowPitch) * u64::from(rows));
                        false
                    });
                    d.untile = Some(Op::BgUntile { into: hosted.clone() });
                }
            }
            crate::untile_sw4kb::Mode::Background => {}
            crate::untile_sw4kb::Mode::Direct => {
                let plans = parts.iter().filter_map(|&(level, slice, sub, f, rows, row_bytes, _)| {
                    crate::untile_sw4kb::Mip::new(layout, level - shift, slice, offset, bytes.len(), sub, f, rows, row_bytes)
                }).collect();
                if let Some(batch) = crate::untile_sw4kb::Batch::prepare(bytes, plans) {
                    let ready: BTreeSet<_> = batch.copies().map(|(subresource, _)| subresource).collect();
                    parts.retain(|&(level, slice, sub, f, rows, _, _)| {
                        if !ready.contains(&sub) {
                            return true;
                        }
                        d.done.push((level, slice));
                        add(count, u64::from(f.Footprint.RowPitch) * u64::from(rows));
                        false
                    });
                    hosted.lock_for_direct();
                    d.untile = Some(Op::Untile { into: hosted.clone(), batch });
                }
            }
            crate::untile_sw4kb::Mode::Off => {}
        }
    }
    if parts.is_empty() {
        return d;
    }
    let mut total = 0u64;
    for part in &mut parts {
        total = total.next_multiple_of(PLACEMENT);
        part.3.Offset = total;
        total += part.6;
    }
    let Some((buffer, at, data)) = crate::texevents::upload_memory(total) else {
        add(NO_UPLOAD, 1);
        return d;
    };
    let mut copies = Vec::with_capacity(parts.len());
    let slices: BTreeSet<u32> = parts.iter().map(|p| p.1).collect();
    for slice in slices {
        // (The title's slice in the layout as it is; the one slice of a
        // relocated one.)
        // Whole reads already use the full layout. Borrow it instead of
        // cloning its mip metadata once per array/cube slice.
        let relocated_layout;
        let (r, in_layout) = if whole {
            (layout, slice)
        } else {
            relocated_layout = relocated(layout, slice, offset, len, &pieces, shift);
            (&relocated_layout, 0)
        };
        let these: Vec<_> =
            parts.iter().filter(|p| p.1 == slice).collect();
        let detile_parts: Vec<crate::texture::Part> = these
            .iter()
            .map(|&&(mip, _, _, footprint, rows, _, _)| crate::texture::Part { mip: mip - shift, slice: in_layout, footprint, rows })
            .collect();
        if !crate::texture::detile_into(r, bytes, data, &detile_parts) {
            add(NOT_DETILED, 1);
            continue;
        }
        for &&(level, slice, sub, f, rows, row_bytes, _) in &these {
            d.done.push((level, slice));
            if hashes {
                // SAFETY: the upload memory holds the footprint, written by
                // the detiling just now.
                d.hashes.push(((level, slice), unsafe { piece_hash(data, &f, rows, row_bytes) }));
            }
            add(count, u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth));
            let mut f = f;
            f.Offset += at;
            copies.push((sub, f));
        }
        // The title's CPU reads level 0: a plain image of it, tight rows.
        if cpu && these.iter().any(|p| p.0 == 0) {
            let m = &layout.mips[0];
            let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
            let mut image = vec![0u8; row_bytes * m.height as usize];
            let slice_bytes = image.len();
            if r.detile(bytes, 0, in_layout, &mut image, row_bytes, slice_bytes).is_ok() {
                d.cpu.push((slice, image));
            }
        }
    }
    if !copies.is_empty() {
        #[cfg(feature = "runtime-shader-compiler")]
        let direct_guard = (_streamed && crate::untile_sw4kb::background_enabled()).then(|| crate::texevents::Hosted::begin_direct_write(hosted));
        #[cfg(feature = "runtime-shader-compiler")]
        if untile_enabled {
            crate::untile_sw4kb::cpu_mips(copies.len() as u64);
        }
        #[cfg(not(feature = "runtime-shader-compiler"))]
        let direct_guard = None;
        d.upload = Some(Op::Upload { into: hosted.clone(), buffer, copies, direct_guard });
        d.base = data.wrapping_sub(at as usize).cast_const();
    }
    d
}

/// The plain image of level 0 of `r` (of `shape`'s layout), once each of its
/// slices was detiled.
fn cpu_image_of(r: &mut Record, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (r.cpu_slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let slices = std::mem::take(&mut r.cpu_slices);
    let bytes: Vec<u8> = slices.into_values().flatten().collect();
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}

/// Completes `r`'s changes that are complete, oldest first: each only once
/// the one before it is.
fn advance(store: &mut Store, handle: u64, r: &mut Record) {
    while r.changes.front().is_some_and(|c| c.issued && c.open == 0) {
        let Some(c) = r.changes.pop_front() else { break };
        complete(store, handle, r, c, exchange);
    }
}

/// The change `c` of `handle` is complete: the levels it keeps are copied on
/// the card from the texture the handle shows into its own, which the
/// handle shows from now on, and the drain makes the slots showing the
/// handle again after those copies. Its texture enters the store if it
/// holds every piece of its levels; the texture shown before is let go
/// ([`Store::release`]). A change found in the store shows its texture with
/// no copy (module comment, "Kept textures": the order).
fn complete(
    store: &mut Store,
    handle: u64,
    r: &mut Record,
    c: Change,
    show: impl FnOnce(u64, [u32; 14], u32, Arc<Shape>, Arc<Hosted>, Vec<Op>),
) {
    let (Some(shape), Some(hosted)) = (c.shape, c.hosted) else { return };
    if c.found {
        let Some(name) = c.name else { return };
        // The texture it shows already: the change's hold is let go.
        if r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &hosted)) {
            store.release(name, &hosted);
            return;
        }
        show(handle, r.key, c.first, shape.clone(), hosted.clone(), Vec::new());
        if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
            store.release(old_name, old);
        }
        r.shown = Some((c.first, shape, hosted));
        (r.shown_name, r.shown_whole, r.shown_hashes) = (Some(name), true, c.found_hashes);
        return;
    }
    let layout = shape.layout();
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let missing = missing_pieces(&c.done, (c.new.0, c.new.1.min(layout.desc.mips)), slices);
    if missing > 0 {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: {missing} of the (level, slice) pieces of levels {}..{} it brings were in no read \
                 whole: not uploaded",
                c.new.0, c.new.1
            )
        });
    }
    // The levels it holds already, with nothing brought: no change.
    if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|(first, ..)| *first == c.first) {
        return;
    }
    // Whether it will hold every piece of its levels, and their hashes.
    let mut whole = missing == 0;
    let mut hashes = c.hashes;
    let mut copy = None;
    let kept: Vec<u32> = (c.first..layout.desc.mips).filter(|l| !(c.new.0..c.new.1).contains(l)).collect();
    if !kept.is_empty() {
        match &r.shown {
            Some((_, old_shape, old)) => {
                whole &= r.shown_whole;
                let mut subresources = Vec::new();
                let mut lacking = 0;
                for &level in &kept {
                    for slice in 0..slices {
                        match (subresource(old_shape, old, level, slice), subresource(&shape, &hosted, level, slice)) {
                            (Some(from), Some(to)) => {
                                subresources.push((from, to));
                                if let Some(&h) = r.shown_hashes.as_ref().and_then(|h| h.get(&(level, slice))) {
                                    hashes.insert((level, slice), h);
                                }
                            }
                            _ => lacking += 1,
                        }
                    }
                }
                if lacking > 0 {
                    whole = false;
                    premise(PLACE, || format!("handle {handle:#x}: {lacking} pieces of the levels it keeps are not in its texture"));
                }
                if !subresources.is_empty() {
                    copy = Some((old, subresources));
                }
            }
            None => {
                whole = false;
                premise(PLACE, || {
                    format!("handle {handle:#x} keeps levels {kept:?} it never held (its first change brought none): not uploaded")
                });
            }
        }
    }
    // Preserve the complete source for later retained copies if this
    // growth missed a level or slice. Initial 2D uploads can still show.
    if (three_d || r.shown_whole) && (!whole || c.first >= layout.desc.mips) {
        target_the_shown_base(r);
        return;
    }
    let mut ops = Vec::new();
    if let Some((old, subresources)) = copy {
        add(CARD_COPIES, subresources.len() as u64);
        #[cfg(feature = "diagnostics")]
        add(CARD_BYTES, subresources.iter().map(|&(_, to)| footprint(hosted.desc(), to).map_or(0, |f| f.3)).sum());
        hosted.lock_for_direct();
        hosted.inherit_bg_wait(old);
        ops.push(Op::Copy { from: old.clone(), into: hosted.clone(), subresources });
    }
    show(handle, r.key, c.first, shape.clone(), hosted.clone(), ops);
    let hashes = kept_check().then(|| Arc::new(hashes));
    let indexed = match c.name {
        Some(name) if whole => store.enter(name, r.key, &hosted, hashes.clone()).then_some(name),
        _ => None,
    };
    if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
        store.release(old_name, old);
    }
    r.shown = Some((c.first, shape, hosted));
    (r.shown_name, r.shown_whole, r.shown_hashes) = (indexed, whole, hashes);
}

fn target_the_shown_base(r: &mut Record) {
    if r.changes.is_empty()
        && let Some((base, ..)) = &r.shown
    {
        r.target = *base;
    }
}

/// `hosted` (of `shape`, from title level `first`) is `handle`'s texture
/// from now on, after `ops`: the registry's entry and the ops under the
/// queue's lock, so a drain takes both or neither (its making of the
/// handle's slots finds the new entry). A texture no drain has sent waits
/// behind the handle's entry until the drain that takes these ops has
/// sent them (`crate::texevents::handle_shows`, `handle_sent`): that drain
/// finds it waiting, as the registry has it before the ops are queued.
pub(crate) fn exchange(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>, mut ops: Vec<Op>) {
    ops.push(Op::Shows { handle, hosted: hosted.clone() });
    add(EXCHANGED, 1);
    OPS.publish(ops, || crate::texevents::handle_shows(handle, key, first, shape, hosted));
}

#[cfg(test)]
mod recovery_tests {
    use super::*;

    fn texture(slices: u32) -> Record {
        // RGBA8 with seven mip levels, SW_64KB_S.
        let key = [3, 0, 0, 0, 64, 0, 64, (7 << 16) | slices, 28, 1, 0, 0x109, 0, 0];
        let layout = crate::resource::placed_layout(&key).unwrap();
        Record {
            range: Range {
                kind: Kind::InPlace,
                texinfo: 0,
                class: 0,
                desc: key,
                first: 2,
                size: layout.size,
                cpu_read: false,
                shifted: false,
                content: Some(Content { path: 3, index: 2 }),
            },
            key,
            shown: None,
            shown_name: None,
            shown_whole: false,
            shown_hashes: None,
            target: 2,
            changes: VecDeque::new(),
            next_change: 0,
            cpu_slices: BTreeMap::new(),
            cpu_image: None,
            loaded: None,
        }
    }

    fn publish(store: &mut Store, r: &mut Record) {
        let change = r.changes.pop_front().unwrap();
        complete(store, HANDLE, r, change, |_, _, _, _, _, ops| assert!(ops.is_empty()));
    }

    #[test]
    fn a_full_in_place_read_repairs_an_incomplete_or_coarser_texture() {
        for (slices, partial) in [(1, true), (2, true), (1, false)] {
            let mut store = Store::default();
            let mut r = texture(slices);
            let levels = levels_of(&r);
            open_change(&mut store, &mut r, 2, (2, levels));
            let initial = r.changes.front_mut().unwrap();
            initial.done.extend((2..levels).flat_map(|l| (0..slices).map(move |s| (l, s))));
            if partial {
                initial.done.remove(&(levels - 1, slices - 1));
            }
            publish(&mut store, &mut r);
            assert_eq!(r.shown.as_ref().unwrap().0, 2);
            assert_eq!(r.shown_whole, !partial);
            if !partial {
                // A failed growth left the previous target ahead of the shown base.
                r.target = 1;
            }

            let delta = level_delta(&r, 0);
            open_change(&mut store, &mut r, 0, delta);
            let c = r.changes.front().unwrap();
            let shape = c.shape.clone().unwrap();
            let bytes = shape.layout().size as usize;
            assert_eq!(read_levels(&r, c, &shape, 0, bytes - 1), delta);
            let new = read_levels(&r, c, &shape, 0, bytes);
            assert_eq!(new, (0, levels));

            let mut pieces: Vec<_> = (0..levels)
                .flat_map(|l| (0..slices).map(move |s| (l, s)))
                .collect();
            let last = pieces.pop().unwrap();
            let c = r.changes.front_mut().unwrap();
            record_pieces(c, new, slices, pieces);
            assert_eq!(c.new, delta);
            record_pieces(c, new, slices, vec![last]);
            assert_eq!(c.new, new);

            publish(&mut store, &mut r);
            assert!(r.shown_whole);
            assert_eq!(r.shown.as_ref().unwrap().0, 0);
        }
    }

    #[test]
    fn incomplete_growth_keeps_the_complete_texture_and_its_store_entry() {
        let mut store = Store::default();
        let mut r = texture(2);
        let levels = levels_of(&r);
        open_change(&mut store, &mut r, 2, (2, levels));
        r.changes.front_mut().unwrap().done.extend((2..levels).flat_map(|l| [(l, 0), (l, 1)]));
        publish(&mut store, &mut r);
        let old = r.shown.as_ref().unwrap().2.clone();
        let name = r.shown_name.unwrap();

        let delta = level_delta(&r, 1);
        assert_eq!(delta, (1, 2));
        open_change(&mut store, &mut r, 1, delta);
        r.changes.front_mut().unwrap().done.insert((1, 0));
        let growth = r.changes.pop_front().unwrap();
        complete(&mut store, HANDLE, &mut r, growth, |_, _, _, _, _, _| panic!("published partial growth"));

        assert!(r.shown_whole && Arc::ptr_eq(&r.shown.as_ref().unwrap().2, &old));
        assert_eq!(r.shown_name, Some(name));
        assert_eq!(store.by_name[&name].users, 1);
    }

    fn pieces(levels: std::ops::Range<u32>, slices: u32) -> Vec<(u32, u32)> {
        levels.flat_map(|l| (0..slices).map(move |s| (l, s))).collect()
    }

    fn shown_from_four(store: &mut Store, slices: u32) -> Record {
        let mut r = texture(slices);
        let levels = levels_of(&r);
        open_change(store, &mut r, 4, (4, levels));
        r.changes.front_mut().unwrap().done.extend(pieces(4..levels, slices));
        publish(store, &mut r);
        assert!(r.shown_whole);
        assert_eq!(r.shown.as_ref().unwrap().0, 4);
        r
    }

    fn refuse_growth_to_two(store: &mut Store, r: &mut Record, slices: u32) -> std::sync::Weak<Hosted> {
        let delta = level_delta(r, 2);
        assert_eq!(delta, (2, 4));
        open_change(store, r, 2, delta);
        let c = r.changes.front_mut().unwrap();
        c.done.extend(pieces(2..4, slices));
        c.done.remove(&(3, slices - 1));
        let candidate = Arc::downgrade(c.hosted.as_ref().unwrap());
        let growth = r.changes.pop_front().unwrap();
        complete(store, HANDLE, r, growth, |_, _, _, _, _, _| panic!("published an incomplete growth"));
        assert_eq!(r.shown.as_ref().unwrap().0, 4);
        candidate
    }

    fn grow_whole(store: &mut Store, r: &mut Record, first: u32, slices: u32) {
        let delta = level_delta(r, first);
        open_change(store, r, first, delta);
        r.changes.front_mut().unwrap().done.extend(pieces(delta.0..delta.1, slices));
        let change = r.changes.pop_front().unwrap();
        let mut shown = None;
        complete(store, HANDLE, r, change, |_, _, at, _, _, ops| {
            assert!(ops.iter().any(|op| matches!(op, Op::Copy { .. })));
            shown = Some(at);
        });
        assert_eq!(shown, Some(first));
        assert!(r.shown_whole);
        assert_eq!(r.shown.as_ref().unwrap().0, first);
    }

    #[test]
    fn a_growth_after_a_refused_one_brings_the_levels_between_it_and_the_shown_base() {
        for slices in [1, 2] {
            let mut store = Store::default();
            let mut r = shown_from_four(&mut store, slices);
            let candidate = refuse_growth_to_two(&mut store, &mut r, slices);
            assert!(candidate.upgrade().is_none(), "the refused candidate's texture is let go");
            assert_eq!(r.target, 4);
            assert_eq!(level_delta(&r, 1), (1, 4));
            grow_whole(&mut store, &mut r, 1, slices);
            let shown = r.shown.as_ref().unwrap();
            for (level, slice) in pieces(1..levels_of(&r), slices) {
                assert!(subresource(&shown.1, &shown.2, level, slice).is_some(), "level {level} slice {slice} is shown");
            }
        }
    }

    #[test]
    fn a_retry_at_the_refused_base_asks_for_its_levels_again() {
        let mut store = Store::default();
        let mut r = shown_from_four(&mut store, 1);
        refuse_growth_to_two(&mut store, &mut r, 1);
        assert_eq!(level_delta(&r, 2), (2, 4));
        grow_whole(&mut store, &mut r, 2, 1);
    }

    #[test]
    fn a_refusal_with_a_newer_change_queued_keeps_the_newer_request_until_it_completes() {
        let mut store = Store::default();
        let mut r = shown_from_four(&mut store, 1);
        let delta = level_delta(&r, 2);
        open_change(&mut store, &mut r, 2, delta);
        let delta = level_delta(&r, 1);
        assert_eq!(delta, (1, 2));
        open_change(&mut store, &mut r, 1, delta);
        let growth = r.changes.pop_front().unwrap();
        complete(&mut store, HANDLE, &mut r, growth, |_, _, _, _, _, _| panic!("published an incomplete growth"));
        assert_eq!(r.target, 1);
        let queued = r.changes.pop_front().unwrap();
        complete(&mut store, HANDLE, &mut r, queued, |_, _, _, _, _, _| panic!("published over a gap"));
        assert_eq!(r.target, 4);
        assert_eq!(level_delta(&r, 1), (1, 4));
    }

    #[test]
    fn closing_after_a_refused_growth_lets_the_shown_texture_go() {
        let mut store = Store::default();
        let mut r = shown_from_four(&mut store, 1);
        let name = r.shown_name.unwrap();
        refuse_growth_to_two(&mut store, &mut r, 1);
        assert_eq!(store.by_name[&name].users, 1);
        let_go(&mut store, &r);
        assert_eq!(store.by_name.get(&name).map_or(0, |s| s.users), 0);
    }
}

/// A plain image of a texture's level ([`cpu_image`]: level 0;
/// [`level_image`]: the level asked for): tight rows (of blocks for a
/// block-compressed format), slices in order.
#[derive(Clone, Debug)]
pub struct CpuImage {
    pub bytes: std::sync::Arc<[u8]>,
    /// The level's width and height in texels, and its depth (a volume's)
    /// or slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The bytes of one row (of blocks) in `bytes`, and the rows of a slice.
    pub row_bytes: u32,
    pub rows: u32,
}

/// The plain image of level 0 kept for a handle handed out with
/// [`Range::cpu_read`]; none while level 0 has not been detiled for it.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

// ---------------------------------------------------------------------------
// Kept textures (module comment).

/// Frames after a drop when its bytes are taken to be free space of the
/// heaps by the allocator's own count: the slots that showed the texture keep it for up to
/// `crate::texevents`' two frames of linger, and its memory goes when the
/// submissions running at the drop have finished (`crate::host::retire`).
const GOING_FRAMES: u64 = 3;

fn going_at(finished: u64, frame: u64, started: u64, at: u64) -> bool {
    finished < started || frame < at + GOING_FRAMES
}

fn free_block_bytes(
    large: bool, bytes: impl FnOnce() -> Option<[u64; 2]>, empty: impl FnOnce() -> u64,
) -> Option<u64> {
    if large { bytes().map(|[heaps, taken]| heaps.saturating_sub(taken)) } else { Some(empty()) }
}

fn kept_deficit(asked: u64, going: u64, empty: u64) -> u64 {
    asked.saturating_sub(going.saturating_add(empty))
}

#[cfg(test)]
mod ledger_credit_tests {
    use super::*;

    #[test]
    fn holes_in_used_blocks_are_not_credited_as_free() {
        let gib = 1u64 << 30;
        let asked = 64 << 20;
        assert_eq!(kept_deficit(asked, 0, 0), asked);
        assert_eq!(kept_deficit(asked, 16 << 20, 0), 48 << 20);
        assert_eq!(kept_deficit(asked, 16 << 20, 48 << 20), 0);
        assert_eq!(kept_deficit(asked, gib, gib), 0);
        assert_eq!(kept_deficit(asked, u64::MAX, 1), 0);
    }

    #[test]
    fn a_large_card_keeps_crediting_holes_and_a_smaller_one_only_empty_blocks() {
        let heaps_and_taken = || Some([512 << 20, 448 << 20]);
        assert_eq!(free_block_bytes(true, heaps_and_taken, || 32 << 20), Some(64 << 20));
        assert_eq!(free_block_bytes(false, heaps_and_taken, || 32 << 20), Some(32 << 20));
        assert_eq!(free_block_bytes(true, || None, || 32 << 20), None);
        assert_eq!(free_block_bytes(false, || None, || 32 << 20), Some(32 << 20));
    }

    #[test]
    fn going_bytes_follow_the_queue_and_prune_from_the_front() {
        let mut store = Store::default();
        store.push_going(10, 100, 4 << 20);
        store.push_going(11, 101, 8 << 20);
        store.push_going(12, 103, 16 << 20);
        assert_eq!(store.going_bytes, 28 << 20);
        store.prune_going(9, 200);
        assert_eq!((store.going.len(), store.going_bytes), (3, 28 << 20));
        store.prune_going(11, 104);
        assert_eq!((store.going.len(), store.going_bytes), (1, 16 << 20));
        store.prune_going(12, 106);
        assert_eq!((store.going.len(), store.going_bytes), (0, 0));
        store.prune_going(12, 106);
        assert_eq!(store.going_bytes, 0);
    }

    #[test]
    fn going_bytes_stay_equal_to_the_sum_of_what_is_going() {
        let mut store = Store::default();
        for i in 0..1_000u64 {
            store.push_going(i, i, (i % 7 + 1) << 20);
            if i % 3 == 0 {
                store.prune_going(i / 2, i);
            }
            assert_eq!(store.going_bytes, store.going.iter().map(|g| g.2).sum::<u64>());
        }
    }

    #[test]
    fn compaction_moves_only_what_the_destination_holds() {
        assert!(destination_fits(64 << 20, Some(64 << 20)));
        assert!(!destination_fits(64 << 20, Some((64 << 20) + 1)));
        assert!(!destination_fits(64 << 20, None));
        assert!(!destination_fits(0, Some(1)));
    }

    #[test]
    fn the_handles_lock_marks_its_thread_and_restores_on_release() {
        assert!(!held_here());
        with_mips(|_| assert!(held_here()));
        assert!(!held_here());
        hold_telemetry_lock_for_test(|| {
            assert!(held_here());
            std::thread::scope(|s| {
                s.spawn(|| {
                    assert!(!held_here());
                    trim_kept_now();
                });
            });
        });
        assert!(!held_here());
    }
}

#[cfg(test)]
#[test]
fn dropped_mips_count_until_age_and_submission_have_both_passed() {
    assert!(!going_at(42, 103, 42, 100));
    assert!(going_at(41, 103, 42, 100));
    assert!(going_at(42, 102, 42, 100));
}

/// A texture of the store.
struct Stored {
    hosted: Arc<Hosted>,
    /// The description it is of: a name found with another is not taken.
    key: [u32; 14],
    /// The handles that show it and the open changes that took it; none:
    /// kept, at `since` in [`Store::kept`], of `bytes`.
    users: u32,
    since: u64,
    bytes: u64,
    /// Packed `crate::host::moment()` when this texture became kept (`users == 0`).
    kept_moment: u64,
    /// True if this kept texture was previously evicted by proactive trim and re-requested.
    back: bool,
    /// With [`kept_check`]: its pieces' hashes.
    hashes: Option<Arc<Hashes>>,
}

static KEPT_BYTES_APPROX: AtomicU64 = AtomicU64::new(0);
const TRIMMED_RECENT_CAP: usize = 2048;

/// Every complete mip texture on the card by its name (module comment,
/// "Kept textures"). Under the handles' lock.
#[derive(Default)]
struct Store {
    by_name: HashMap<Name, Stored>,
    /// The kept side, least recently kept first: by when, the name.
    kept: BTreeMap<u64, Name>,
    tick: u64,
    kept_bytes: u64,
    /// Recently proactively-trimmed kept textures (`Name -> trimmed_moment`)
    /// for `made_again` thrash-backoff feedback.
    trimmed_recent: HashMap<Name, u64>,
    /// Bytes dropped that the system may count still: submissions started
    /// and the frame at the drop, the bytes.
    going: VecDeque<(u64, u64, u64)>,
    going_bytes: u64,
    /// The frame of the last look at the card's memory ([`Store::trim`]).
    looked: Option<u64>,
    recheck: bool,
    /// The kept-side ceiling at that look (zero without a budget).
    limit: u64,
    again: crate::keptagain::Guard,
    passes: (u64, usize),
}

impl Store {
    /// The texture of `name` for a change of a handle of description `key`
    /// (texinfo `texinfo`, for the premise), now one of its users, with its
    /// hashes; none: not on the card (counted).
    fn find(&mut self, name: Name, key: &[u32; 14], texinfo: usize) -> Option<(Arc<Hosted>, Option<Arc<Hashes>>)> {
        let Some(s) = self.by_name.get_mut(&name) else {
            add(NOT_FOUND, 1);
            if let Some(trimmed_at) = self.trimmed_recent.remove(&name) {
                crate::cardmem::trim::made_again(crate::cardmem::trim::Kind::Mips, trimmed_at);
                self.trimmed_recent.insert(name, 0);
            }
            if self.again.active() {
                let limit = crate::keptagain::limit(self.kept.len());
                self.again.asked((name.path, name.index, name.first), crate::keptagain::now_ms(), limit);
            }
            return None;
        };
        if s.key != *key {
            let other = s.key;
            premise(KEPT_OTHER_DESC, || {
                format!("{name:?} (texinfo {texinfo:#x}) asked for with description {key:x?}; the store's is of {other:x?}")
            });
            add(NOT_FOUND, 1);
            return None;
        }
        if s.hosted.unmade() {
            add(NOT_FOUND, 1);
            return None;
        }
        if s.users == 0 {
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            KEPT_BYTES_APPROX.store(self.kept_bytes, Relaxed);
            add(FROM_KEPT, 1);
        } else {
            add(FROM_SHOWN, 1);
        }
        s.users += 1;
        let found = (s.hosted.clone(), s.hashes.clone());
        if self.again.active() {
            self.again.found((name.path, name.index, name.first), crate::keptagain::now_ms());
        }
        self.hold_share();
        Some(found)
    }

    /// `hosted`, a complete texture of `name` that a handle shows from now
    /// on, made by a change that was not found: the store's, with that
    /// handle its user, unless a texture of the name has users already (it
    /// was read again while another was on its way: shown, not indexed). A
    /// kept one of the name is dropped for it.
    fn enter(&mut self, name: Name, key: [u32; 14], hosted: &Arc<Hosted>, hashes: Option<Arc<Hashes>>) -> bool {
        if let Some(s) = self.by_name.get(&name) {
            if s.users > 0 {
                add(NOT_INDEXED, 1);
                return false;
            }
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            KEPT_BYTES_APPROX.store(self.kept_bytes, Relaxed);
            add(SUPERSEDED, 1);
        }
        let back = match self.trimmed_recent.remove(&name) {
            Some(0) => true,
            Some(trimmed_at) => {
                crate::cardmem::trim::made_again(crate::cardmem::trim::Kind::Mips, trimmed_at);
                true
            }
            None => false,
        };
        self.by_name.insert(name, Stored { hosted: hosted.clone(), key, users: 1, since: 0, bytes: 0, kept_moment: 0, back, hashes });
        self.hold_share();
        true
    }

    /// One user of `name`'s texture `hosted` lets it go (a handle released,
    /// another texture shown in its place, a found change discarded). With
    /// none left it is kept, if the host made it; else it leaves the store.
    fn release(&mut self, name: Name, hosted: &Arc<Hosted>) {
        let Some(s) = self.by_name.get_mut(&name).filter(|s| Arc::ptr_eq(&s.hosted, hosted)) else { return };
        s.users = s.users.saturating_sub(1);
        if s.users > 0 {
            return;
        }
        let Some(bytes) = s.hosted.bytes() else {
            self.by_name.remove(&name);
            return;
        };
        self.tick += 1;
        (s.since, s.bytes, s.kept_moment) = (self.tick, bytes, crate::host::moment());
        self.kept.insert(self.tick, name);
        self.kept_bytes += bytes;
        KEPT_BYTES_APPROX.store(self.kept_bytes, Relaxed);
        add(KEPT_ENTERED, 1);
        self.trim();
    }

    /// Drops kept textures, least recently kept first, until the host
    /// textures' heaps have the free space the card's budget asks for
    /// (module comment, "The limit"; the bytes dropped whose textures may
    /// not have gone yet count as free). With no budget reported, nothing
    /// is kept. The card is queried once a frame. The ceiling is enforced
    /// at every keep because a frame can release tens of textures.
    fn trim(&mut self) {
        self.trim_inner(false);
    }

    fn trim_forced(&mut self) {
        self.trim_inner(true);
    }

    fn trim_inner(&mut self, force: bool) {
        if self.kept.is_empty() {
            return;
        }
        let frame = crate::frame::current();
        if self.again.active() {
            self.hold_share();
            crate::keptagain::HOLDING.store(self.again.holding() as u64, Relaxed);
        }
        let ram_limited = self.limit == KEPT_LARGE_CARD && kept_cap().is_none() && !kept_large_card_ram_ok();
        if should_skip_look(force, self.looked, frame, ram_limited) {
            self.trim_to_limit(frame);
            return;
        }
        self.looked = Some(frame);
        let finished = crate::host::finished();
        self.prune_going(finished, frame);
        let Some(f) = crate::cardmem::figures() else {
            premise(KEPT_NO_BUDGET, || "the system reports no budget for the card's memory: nothing is kept".into());
            self.limit = 0;
            self.trim_to_limit(frame);
            return;
        };
        self.recheck = crate::cardmem::empty_trim_pending();
        let dedicated = crate::heaps::host_vram().unwrap_or(0);
        self.limit = kept_limit(
            f.target(), kept_cap(), crate::heaps::large_card(dedicated) && kept_large_card_ram_ok(), dedicated,
        );
        self.trim_to_limit(frame);
        let asked = f.used.saturating_add(f.reserve()).saturating_sub(f.target());
        if asked == 0 {
            return;
        }
        let large = crate::heaps::large_card(dedicated);
        let Some(free) = free_block_bytes(large, crate::texheap::bytes, crate::texheap::empty_bytes) else { return };
        let short = kept_deficit(asked, self.going_bytes, free);
        let floor = kept_floor().min(self.limit);
        self.drop_for(frame, short, floor);
    }

    fn drop_for(&mut self, frame: u64, mut short: u64, floor: u64) -> u64 {
        let mut dropped = 0;
        while short > 0 && self.kept_bytes > floor {
            let Some(bytes) = self.drop_oldest(frame) else { break };
            short = short.saturating_sub(bytes);
            dropped += bytes;
        }
        dropped
    }

    fn prune_going(&mut self, finished: u64, frame: u64) {
        while let Some(&(started, at, bytes)) = self.going.front()
            && !going_at(finished, frame, started, at)
        {
            self.going.pop_front();
            self.going_bytes = self.going_bytes.saturating_sub(bytes);
        }
    }

    fn push_going(&mut self, started: u64, frame: u64, bytes: u64) {
        self.going.push_back((started, frame, bytes));
        self.going_bytes = self.going_bytes.saturating_add(bytes);
    }

    fn owes_a_look(&self) -> bool {
        !self.kept.is_empty() && (self.recheck || self.looked != Some(crate::frame::current()))
    }

    fn trim_after_drain(&mut self) {
        if std::mem::take(&mut self.recheck) {
            self.looked = None;
        }
        self.trim();
    }

    fn trim_to_limit(&mut self, frame: u64) {
        while self.limit == 0 || self.kept_bytes > self.limit {
            if self.drop_oldest(frame).is_none() {
                break;
            }
        }
    }

    fn drop_where(&mut self, frame: u64, which: impl Fn(&Stored) -> bool) -> Vec<Stored> {
        let picked: Vec<u64> = self
            .kept
            .iter()
            .filter(|(_, name)| self.by_name.get(name).is_some_and(&which))
            .map(|(&since, _)| since)
            .collect();
        let mut dropped = Vec::with_capacity(picked.len());
        let now = crate::keptagain::now_ms();
        for since in picked {
            if let Some(name) = self.kept.remove(&since)
                && let Some(s) = self.take_named(frame, name)
            {
                if self.again.active() {
                    self.again.dropped((name.path, name.index, name.first), now);
                }
                dropped.push(s);
            }
        }
        self.hold_share();
        dropped
    }

    /// The least recently kept texture leaves the store (counted): its
    /// bytes, none with nothing kept.
    fn drop_oldest(&mut self, frame: u64) -> Option<u64> {
        let (&since, &name) = self.kept.first_key_value()?;
        if self.again.active() && self.pass_over(name, since, frame) {
            return Some(0);
        }
        let (_, name) = self.kept.pop_first()?;
        let bytes = self.drop_named(frame, name)?;
        if self.again.active() {
            self.again.dropped((name.path, name.index, name.first), crate::keptagain::now_ms());
            self.hold_share();
        }
        Some(bytes)
    }

    fn hold_share(&mut self) {
        if self.again.active() {
            self.again.hold_to(crate::keptagain::limit(self.kept.len()));
        }
    }

    fn pass_over(&mut self, name: Name, since: u64, frame: u64) -> bool {
        if self.limit == 0 {
            return false;
        }
        if self.passes.0 != frame {
            self.passes = (frame, 0);
        }
        if self.passes.1 >= self.kept.len() {
            return false;
        }
        self.hold_share();
        let Some(bytes) = self.by_name.get(&name).map(|s| s.bytes) else {
            return false;
        };
        if !self.again.pass_over((name.path, name.index, name.first), bytes, crate::keptagain::now_ms()) {
            return false;
        }
        self.passes.1 += 1;
        self.kept.remove(&since);
        self.tick += 1;
        let tick = self.tick;
        if let Some(s) = self.by_name.get_mut(&name) {
            s.since = tick;
        }
        self.kept.insert(tick, name);
        true
    }

    fn drop_named(&mut self, frame: u64, name: Name) -> Option<u64> {
        self.take_named(frame, name).map(|s| s.bytes)
    }

    fn take_named(&mut self, frame: u64, name: Name) -> Option<Stored> {
        let s = self.by_name.remove(&name)?;
        self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
        KEPT_BYTES_APPROX.store(self.kept_bytes, Relaxed);
        self.push_going(crate::host::started(), frame, s.bytes);
        add(DROPPED, 1);
        add(DROPPED_BYTES, s.bytes);
        crate::cardmem::add(crate::cardmem::KEPT_DROPPED, 1);
        crate::cardmem::add(crate::cardmem::KEPT_DROPPED_BYTES, s.bytes);
        Some(s)
    }

    fn trim_offer(&self, ms: u64, frames: u64, out: &mut Vec<crate::cardmem::trim::Candidate>) {
        for (&since, &name) in &self.kept {
            let Some(s) = self.by_name.get(&name) else { continue };
            if s.users != 0 || s.bytes == 0 || !crate::host::long_ago(s.kept_moment, ms, frames) {
                continue;
            }
            let held = Arc::strong_count(&s.hosted) > 1 || s.hosted.is_busy();
            out.push(crate::cardmem::trim::Candidate {
                kind: crate::cardmem::trim::Kind::Mips,
                key: [since, s.hosted.heap()],
                used: s.kept_moment,
                bytes: s.bytes,
                held,
                back: s.back,
            });
        }
    }

    fn trim_let_go(&mut self, chosen: &[crate::cardmem::trim::Candidate], frame: u64, now: u64) -> Vec<Stored> {
        let mut evicted = Vec::new();
        for c in chosen {
            let since = c.key[0];
            let Some(&name) = self.kept.get(&since) else { continue };
            let eligible = self.by_name.get(&name).is_some_and(|s| {
                s.users == 0
                    && s.bytes == c.bytes
                    && s.kept_moment == c.used
                    && Arc::strong_count(&s.hosted) == 1
                    && !s.hosted.is_busy()
            });
            if !eligible {
                continue;
            }
            self.kept.remove(&since);
            if let Some(s) = self.take_named(frame, name) {
                if self.trimmed_recent.len() >= TRIMMED_RECENT_CAP {
                    self.trimmed_recent.clear();
                }
                self.trimmed_recent.insert(name, now);
                if self.again.active() {
                    self.again.dropped((name.path, name.index, name.first), crate::keptagain::now_ms());
                }
                evicted.push(s);
            }
        }
        self.hold_share();
        evicted
    }
}

static KEPT_RAM_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn kept_ram_gate_enabled() -> bool {
    static GATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool_default_on(&GATE, "LARP_KEPT_RAM_GATE", "gate the large kept mip cache on RAM and commit")
}

fn kept_large_card_ram_ok() -> bool {
    !kept_ram_gate_enabled() || KEPT_RAM_OK.load(std::sync::atomic::Ordering::Acquire)
}

fn kept_ram_hysteresis(was_healthy: bool, physical: u64, available: u64, commit: u64) -> bool {
    let (ram_floor, commit_floor) = if was_healthy { (6 << 30, 256 << 20) } else { (8 << 30, 512 << 20) };
    physical > 30 << 30 && available >= ram_floor && commit >= commit_floor
}

/// Samples outside MIPS. One caller owns the sample until publication.
fn sample_kept_ram() {
    use std::sync::atomic::Ordering::{Acquire, Release};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let next = NEXT.load(Relaxed);
    if now < next || kept_cap().is_some() || !kept_ram_gate_enabled()
        || NEXT.compare_exchange(next, u64::MAX, Acquire, Relaxed).is_err()
    {
        return;
    }
    if !crate::heaps::host_vram().is_some_and(crate::heaps::large_card) {
        NEXT.store(now + 250, Release);
        return;
    }
    // SAFETY: zeroed status with the structure's length, filled by Windows.
    let mut memory: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    memory.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    let before = KEPT_RAM_OK.load(Relaxed);
    let ok = unsafe { GlobalMemoryStatusEx(&mut memory) } != 0
        && kept_ram_hysteresis(before, memory.ullTotalPhys, memory.ullAvailPhys, memory.ullAvailPageFile);
    KEPT_RAM_OK.store(ok, Release);
    NEXT.store(now + 250, Release);
    if before != ok {
        tracing::info!(
            large_kept_limit = ok, physical_mib = memory.ullTotalPhys >> 20,
            available_mib = memory.ullAvailPhys >> 20, commit_mib = memory.ullAvailPageFile >> 20,
            "kept mip levels: host memory tier changed"
        );
    }
}

/// An explicit launch limit takes precedence over the target-based ceiling.
fn kept_limit(target: u64, cap: Option<u64>, large_card: bool, dedicated: u64) -> u64 {
    cap.unwrap_or_else(|| {
        if large_card {
            KEPT_LARGE_CARD
        } else if dedicated != 0 && dedicated < crate::heaps::TINY_CARD {
            TINY_CARD_KEPT_LIMIT
        } else {
            (target / 24).clamp(128 << 20, 512 << 20)
        }
    })
}

const KEPT_LARGE_CARD: u64 = 768 << 20;
const TINY_CARD_KEPT_LIMIT: u64 = 192 << 20;

/// `LARP_MIPS_PRECREATE` (default ON): pre-create host D3D12 textures for
/// mip handles and loaded handles on the detiling worker (`dstorage` / placing
/// thread) with no locks held, instead of synchronously on `Host::submit`
/// (`mips_send`).
fn mips_precreate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_precreate_flag(std::env::var("LARP_MIPS_PRECREATE").ok().as_deref()))
}

fn parse_precreate_flag(value: Option<&str>) -> bool {
    value
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
        .unwrap_or(true)
}

/// `LARP_KEPT_MIPS_MB=<n>`: an optional override of [`kept_limit`], in MiB.
fn kept_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_kept_cap(std::env::var("LARP_KEPT_MIPS_MB").ok().as_deref());
        if let Some(bytes) = cap {
            tracing::info!(mb = bytes >> 20, "kept mip levels: no more than this kept (LARP_KEPT_MIPS_MB)");
        }
        cap
    })
}

fn parse_kept_cap(value: Option<&str>) -> Option<u64> {
    let mb: u64 = value?.trim().parse().ok()?;
    Some(mb.min(1 << 20) << 20)
}

/// Minimum kept mip textures retained even while over the VRAM target
/// (`LARP_KEPT_FLOOR_MB`, default `0` MiB — full cache eviction under VRAM
/// pressure; previously `384` MiB >= `kept_limit` on 8-10 GB cards, which
/// disabled over-budget eviction completely).
fn kept_floor() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        let bytes = parse_kept_floor(std::env::var("LARP_KEPT_FLOOR_MB").ok().as_deref());
        if bytes > 0 {
            tracing::info!(
                mb = bytes >> 20,
                "kept mip levels: over-budget retention floor (LARP_KEPT_FLOOR_MB)"
            );
        }
        bytes
    })
}

fn parse_kept_floor(value: Option<&str>) -> u64 {
    let mb = value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    mb.min(1 << 20) << 20
}

#[cfg(test)]
mod kept_cap_tests {
    use super::{kept_limit, parse_kept_cap, parse_kept_floor, parse_precreate_flag};

    #[test]
    fn large_kept_limit_requires_ram_and_commit_with_hysteresis() {
        use super::kept_ram_hysteresis as healthy;
        let ram = 32 << 30;
        let enter = (8 << 30, 512 << 20);
        let stay = (6 << 30, 256 << 20);
        assert!(!healthy(false, 30 << 30, enter.0, enter.1));
        assert!(!healthy(false, ram, enter.0 - 1, enter.1));
        assert!(!healthy(false, ram, enter.0, enter.1 - 1));
        assert!(healthy(false, ram, enter.0, enter.1));
        assert!(!healthy(false, ram, stay.0, stay.1));
        assert!(healthy(true, ram, stay.0, stay.1));
        assert!(!healthy(true, ram, stay.0 - 1, stay.1));
        assert!(!healthy(true, ram, stay.0, stay.1 - 1));
        let has_room = healthy(false, ram, enter.0, enter.1);
        let dedicated = 24 << 30;
        assert_eq!(kept_limit(20 << 30, None, has_room, dedicated), 768 << 20);
        assert_eq!(kept_limit(20 << 30, None, !has_room, dedicated), 512 << 20);
    }

    #[test]
    fn kept_floor_defaults_to_zero_so_over_budget_eviction_drains_on_all_cards() {
        assert_eq!(parse_kept_floor(None), 0);
        assert_eq!(parse_kept_floor(Some("0")), 0);
        assert_eq!(parse_kept_floor(Some(" 256 ")), 256 << 20);
        assert_eq!(parse_kept_floor(Some("invalid")), 0);
        // 8 GB and 10 GB cards must have a positive evictable window under target/24.
        let limit_8g = kept_limit(6750 << 20, None, false, 8 << 30);
        let limit_10g = kept_limit(8532 << 20, None, false, 10 << 30);
        assert!(parse_kept_floor(None) < limit_8g, "8 GB floor must not disable eviction");
        assert!(parse_kept_floor(None) < limit_10g, "10 GB floor must not disable eviction");
    }

    #[test]
    fn mips_precreate_flag_defaults_on_and_respects_disable() {
        assert!(parse_precreate_flag(None));
        assert!(parse_precreate_flag(Some("1")));
        assert!(parse_precreate_flag(Some("true")));
        assert!(!parse_precreate_flag(Some("0")));
        assert!(!parse_precreate_flag(Some(" false ")));
        assert!(!parse_precreate_flag(Some("OFF")));
        assert!(!parse_precreate_flag(Some("no")));
    }

    #[test]
    fn the_mip_ceiling_scales_with_the_target_and_honours_explicit_limits() {
        assert_eq!(kept_limit(0, None, false, 0), 128 << 20);
        assert_eq!(kept_limit(7680 << 20, None, false, 0), 320 << 20);
        assert_eq!(kept_limit(u64::MAX, None, false, 0), 512 << 20);
        assert_eq!(kept_limit(7680 << 20, Some(0), false, 0), 0);
        assert_eq!(kept_limit(7680 << 20, Some(1024 << 20), false, 0), 1024 << 20);
        assert_eq!(kept_limit(14 << 30, None, true, 0), 768 << 20);
        assert_eq!(kept_limit(0, None, true, 0), 768 << 20);
        assert_eq!(kept_limit(14 << 30, parse_kept_cap(Some("2048")), true, 32 << 30), 2048 << 20);
        assert_eq!(kept_limit(14 << 30, Some(512 << 20), true, 0), 512 << 20);
        assert_eq!(kept_limit(14 << 30, Some(0), true, 0), 0);
    }

    #[test]
    fn cards_under_seven_gib_keep_at_most_192_mib_unless_a_cap_is_set() {
        assert_eq!(kept_limit(4830 << 20, None, false, 6 << 30), 192 << 20);
        assert_eq!(kept_limit(4830 << 20, None, false, (7 << 30) - 1), 192 << 20);
        assert_eq!(kept_limit(6750 << 20, None, false, 7 << 30), (6750u64 << 20) / 24);
        assert_eq!(kept_limit(4830 << 20, None, false, 0), (4830u64 << 20) / 24);
        assert_eq!(kept_limit(2048 << 20, None, false, 0), 128 << 20);
        assert_eq!(kept_limit(4830 << 20, Some(64 << 20), false, 6 << 30), 64 << 20);
        assert_eq!(kept_limit(4830 << 20, Some(0), false, 6 << 30), 0);
    }

    #[test]
    fn the_cap_is_megabytes_and_unset_or_unreadable_is_no_cap() {
        assert_eq!(parse_kept_cap(None), None);
        assert_eq!(parse_kept_cap(Some("")), None);
        assert_eq!(parse_kept_cap(Some("lots")), None);
        assert_eq!(parse_kept_cap(Some("-1")), None);
        assert_eq!(parse_kept_cap(Some(" 512 ")), Some(512 << 20));
        assert_eq!(parse_kept_cap(Some("0")), Some(0));
        // Never overflows.
        assert_eq!(parse_kept_cap(Some("18446744073709551615")), Some(1 << 40));
    }
}
/// The bytes of the kept textures (`crate::hostmem`'s line), under the
/// handles' lock.
pub(crate) fn kept_bytes() -> u64 {
    with_mips(|m| m.store.kept_bytes)
}

/// Lock-free approximate kept mip bytes for background trimmer diagnostics.
pub(crate) fn kept_bytes_approx() -> u64 {
    KEPT_BYTES_APPROX.load(Relaxed)
}

/// Offers cold kept mip textures to the proactive VRAM trimmer (`Kind::Mips`).
/// Strictly non-blocking (`MIPS.try_lock()`).
pub(crate) fn trim_offer(ms: u64, frames: u64, out: &mut Vec<crate::cardmem::trim::Candidate>) {
    let Ok(g) = MIPS.try_lock() else { return };
    if let Some(m) = g.as_ref() {
        m.store.trim_offer(ms, frames, out);
    }
}

/// Evicts chosen cold kept mip textures and returns their `Arc<Hosted>`
/// payloads for fence-gated retirement strictly outside `MIPS` lock.
pub(crate) fn trim_let_go(chosen: &[crate::cardmem::trim::Candidate]) -> crate::cardmem::trim::Gone {
    let mut gone = crate::cardmem::trim::Gone::none();
    let frame = crate::frame::current();
    let now = crate::host::moment().max(1);
    let evicted = {
        let Ok(mut g) = MIPS.try_lock() else { return gone };
        let Some(m) = g.as_mut() else { return gone };
        m.store.trim_let_go(chosen, frame, now)
    };
    for s in evicted {
        gone.push(s.bytes, s.hosted);
    }
    gone
}

#[derive(Default)]
pub(crate) struct VramSnapshot {
    pub(crate) kept: u64,
    pub(crate) shown: u64,
    pub(crate) going: u64,
}

/// Bytes of cached complete mip textures and recent drops, read under MIPS alone.
pub(crate) fn vram_snapshot() -> VramSnapshot {
    let (mut mips, _held) = lock_mips();
    let Some(mips) = mips.as_mut() else { return VramSnapshot::default() };
    let store = &mut mips.store;
    store.prune_going(crate::host::finished(), crate::frame::current());
    VramSnapshot {
        kept: store.kept_bytes,
        shown: store.by_name.values().filter(|s| s.users != 0).map(|s| s.bytes).sum(),
        going: store.going_bytes,
    }
}

#[cfg(test)]
pub(crate) fn hold_telemetry_lock_for_test(f: impl FnOnce()) {
    let _mips = lock_mips();
    f();
}

fn should_skip_look(force: bool, looked: Option<u64>, frame: u64, ram_limited: bool) -> bool {
    !force && looked == Some(frame) && !ram_limited
}

/// Periodic 1 Hz sweep hook (`host::sweep`): trims kept mip textures when
/// VRAM approaches or exceeds the card budget target, even if no mip handle
/// was released since the last frame.
pub(crate) fn trim_if_needed() {
    sample_kept_ram();
    crate::keptagain::second();
    compaction_line();
    trim_kept_if_tight();
    crate::cardmem::run_deferred_trims();
}

pub(crate) fn trim_kept_if_tight() {
    crate::cardmem::look_then_drain();
    let tight = crate::cardmem::figures().is_some_and(|f| f.used.saturating_add(f.reserve()) >= f.target());
    let ram_limited = kept_cap().is_none() && !kept_large_card_ram_ok()
        && crate::heaps::host_vram().is_some_and(crate::heaps::large_card);
    if !tight && !ram_limited {
        return;
    }
    with_mips(|m| {
        if !m.store.kept.is_empty() && (tight || m.store.limit == KEPT_LARGE_CARD) {
            let _ = std::mem::take(&mut m.store.recheck);
            m.store.trim_forced();
        }
    });
}

/// Non-blocking pressure trim invoked before growing texture heaps over budget.
/// Uses `try_lock` on `MIPS` so it can never deadlock regardless of caller lock order.
pub(crate) fn try_trim_for_pressure() {
    let mut guard = match MIPS.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    let _held = HeldHere::mark();
    if let Some(m) = guard.as_mut()
        && !m.store.kept.is_empty()
    {
        m.store.trim_forced();
    }
}

/// Keep the first submission's budget check each frame. Store::release
/// still trims every addition to the kept set. Compaction counts even
/// submissions with no work, independently of the budget check.
pub(crate) fn submission() -> Vec<Op> {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fast = crate::perf_flags::env_bool(&FAST, "LARP_MIPS_FAST_EMPTY_DRAIN", "skip idle mip drains");
    let trim = || {
        sample_kept_ram();
        if with_mips(|m| m.store.owes_a_look()) {
            crate::cardmem::look_then_drain();
        }
        with_mips(|m| m.store.trim_after_drain());
    };
    #[cfg(feature = "runtime-shader-compiler")]
    let completed = if crate::untile_sw4kb::background_enabled() {
        crate::untile_sw4kb::poll_completed()
    } else {
        u64::MAX
    };
    #[cfg(not(feature = "runtime-shader-compiler"))]
    let completed = u64::MAX;
    let ops = OPS.submission_ready(fast, crate::frame::current(), completed, trim, || {
        if crate::texheap::compacting() && COMPACT_LOOKS.fetch_add(1, Relaxed).is_multiple_of(COMPACT_EVERY) {
            compact_soon();
        }
    });
    crate::cardmem::run_deferred_trims();
    ops
}

#[test]
fn op_queue_defers_dependent_ops_and_preserves_handle_order_without_blocking_peers() {
    let queue = OpQueue::new();
    let (h1, h2) = (0x8000_0001u64, 0x8000_0002u64);
    let t1_a = Hosted::for_test(0);
    t1_a.set_untile_ticket(10);
    let t1_b = Hosted::for_test(0); // dependent swap-in copying from t1_a, ready on its own
    let t2 = Hosted::for_test(0);
    t2.set_untile_ticket(5);

    // Batch 1: h1 starts ticket 10 (not ready at fence=5), h2 starts ticket 5 (ready at fence=5),
    // and h1 immediately queues a follow-up Copy(t1_a -> t1_b) + Shows(h1, t1_b) whose target
    // t1_b has ticket=0. Neither Copy nor the second Shows on h1 may overtake ticket 10!
    queue.publish([
        Op::BgUntile { into: t1_a.clone() },
        Op::Shows { handle: h1, hosted: t1_a.clone() },
        Op::BgUntile { into: t2.clone() },
        Op::Shows { handle: h2, hosted: t2.clone() },
        Op::Copy { from: t1_a.clone(), into: t1_b.clone(), subresources: vec![(0, 0)] },
        Op::Shows { handle: h1, hosted: t1_b.clone() },
    ], || {});

    // At fence=5: ONLY h2 drains; h1's BgUntile, first Shows, dependent Copy, and second Shows all stay queued.
    let ready_at_5 = queue.take_ready(5);
    assert_eq!(ready_at_5.len(), 2);
    assert!(matches!(&ready_at_5[0], Op::BgUntile { into } if Arc::ptr_eq(into, &t2)));
    assert!(matches!(&ready_at_5[1], Op::Shows { handle, hosted } if *handle == h2 && Arc::ptr_eq(hosted, &t2)));
    assert!(queue.pending.load(Acquire), "deferred h1 ops must keep queue.pending == true");

    // Also verify a subsequent ready Shows on h1 (t1_c, ticket=0) cannot overtake h1's deferred Shows!
    let t1_c = Hosted::for_test(0);
    queue.publish([Op::Shows { handle: h1, hosted: t1_c.clone() }], || {});
    assert!(queue.take_ready(9).is_empty());
    assert!(queue.pending.load(Acquire));

    // Once fence reaches 10: all deferred h1 ops drain in exact FIFO publication order.
    let ready_at_10 = queue.take_ready(10);
    assert_eq!(ready_at_10.len(), 5);
    assert!(matches!(&ready_at_10[0], Op::BgUntile { into } if Arc::ptr_eq(into, &t1_a)));
    assert!(matches!(&ready_at_10[1], Op::Shows { handle, hosted } if *handle == h1 && Arc::ptr_eq(hosted, &t1_a)));
    assert!(matches!(&ready_at_10[2], Op::Copy { from, into, .. } if Arc::ptr_eq(from, &t1_a) && Arc::ptr_eq(into, &t1_b)));
    assert!(matches!(&ready_at_10[3], Op::Shows { handle, hosted } if *handle == h1 && Arc::ptr_eq(hosted, &t1_b)));
    assert!(matches!(&ready_at_10[4], Op::Shows { handle, hosted } if *handle == h1 && Arc::ptr_eq(hosted, &t1_c)));
    assert!(!queue.pending.load(Acquire));
}

#[test]
fn empty_mip_drain_observes_registry_publication_and_frame_changes() {
    let queue = OpQueue::new();
    let trims = std::cell::Cell::new(0);
    let checks = std::cell::Cell::new(0);
    let submit = |fast, frame| queue.submission(fast, frame, || trims.set(trims.get() + 1), || checks.set(checks.get() + 1));
    assert!(submit(true, 7).is_empty());
    assert!(submit(true, 7).is_empty());
    assert_eq!(trims.get(), 1);
    let published = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            queue.publish([Op::Shows { handle: 17, hosted: Hosted::for_test(0) }], || {
                published.wait();
                published.wait();
            });
        });
        published.wait();
        // Enter the actual drain while show() still holds the queue lock.
        // Only let the publisher append once the drain has checked pending.
        let ops = queue.submission(true, 7, || trims.set(trims.get() + 1), || {
            checks.set(checks.get() + 1);
            let locked = queue.ops.try_lock().is_err();
            published.wait();
            assert!(locked);
        });
        assert!(matches!(&ops[..], [Op::Shows { handle: 17, .. }]));
    });
    assert!(submit(true, 7).is_empty());
    assert_eq!(trims.get(), 2);
    assert!(submit(true, 8).is_empty());
    assert!(submit(false, 8).is_empty());
    assert_eq!(trims.get(), 4);
    assert_eq!(checks.get(), 6);
}

static COMPACT_DUE: Mutex<bool> = Mutex::new(false);
static COMPACT_TOLD: std::sync::Condvar = std::sync::Condvar::new();

fn compact_soon() {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-mip-compaction".into()).spawn(|| {
            loop {
                {
                    let mut due = COMPACT_DUE.lock().unwrap_or_else(|e| e.into_inner());
                    while !*due {
                        due = COMPACT_TOLD.wait(due).unwrap_or_else(|e| e.into_inner());
                    }
                    *due = false;
                }
                compact_look();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "kept mip levels: no thread for the heaps' compaction; none is done");
        }
    });
    *COMPACT_DUE.lock().unwrap_or_else(|e| e.into_inner()) = true;
    COMPACT_TOLD.notify_one();
}

struct CompactPace {
    textures: usize,
    bytes: u64,
    emptied: usize,
    rest_after_moves: u64,
    rest_after_none: u64,
}

const PRESSED_PACE: CompactPace =
    CompactPace { textures: 48, bytes: 32 << 20, emptied: COMPACT_HEAPS, rest_after_moves: 0, rest_after_none: 0 };
const ROOMY_PACE: CompactPace =
    CompactPace { textures: 16, bytes: 16 << 20, emptied: 8, rest_after_moves: 96, rest_after_none: 480 };

const COMPACT_HEAPS: usize = 64;
const SPARSE_MILLI: u64 = 500;
const COMPACT_EVERY: u64 = 24;
const COMPACT_MOST_REFUSED: u32 = 4;
const COMPACT_HEAP_COOLDOWN: u64 = 120;

static COMPACT_LOOKS: AtomicU64 = AtomicU64::new(0);
static COMPACT_RESTS_UNTIL: AtomicU64 = AtomicU64::new(0);
static COMPACTED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn single_plane_subresources(desc: &D3D12_RESOURCE_DESC) -> Option<u32> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    const PLANES: [DXGI_FORMAT; 13] = [
        DXGI_FORMAT_R32G8X24_TYPELESS,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        DXGI_FORMAT_NV12,
        DXGI_FORMAT_P010,
        DXGI_FORMAT_P016,
        DXGI_FORMAT_420_OPAQUE,
        DXGI_FORMAT_NV11,
    ];
    if PLANES.contains(&desc.Format) || desc.SampleDesc.Count != 1 {
        return None;
    }
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    Some(u32::from(desc.MipLevels) * slices)
}

struct Group {
    rank: usize,
    hosted: Arc<Hosted>,
    name: Option<Name>,
    handles: Vec<u64>,
}

#[derive(Default)]
struct CompactLook {
    moved: usize,
    bytes: u64,
    refused: u32,
}

impl CompactLook {
    fn done(&self, pace: &CompactPace) -> bool {
        self.moved >= pace.textures || self.bytes >= pace.bytes || self.refused >= COMPACT_MOST_REFUSED
    }

    fn takes(&self, pace: &CompactPace, bytes: u64) -> bool {
        self.moved == 0 || self.bytes.saturating_add(bytes) <= pace.bytes
    }

    fn rest(&self, pace: &CompactPace) -> u64 {
        if self.moved == 0 { pace.rest_after_none } else { pace.rest_after_moves }
    }

    fn cooling(cooled: &HashMap<u64, u64>, heap: u64, now: u64) -> bool {
        heap != 0 && cooled.get(&heap).is_some_and(|&until| until > now)
    }

    fn refuse(&mut self, cooled: &mut HashMap<u64, u64>, heap: u64, now: u64) {
        self.refused += 1;
        COMPACTED[3].fetch_add(1, Relaxed);
        if heap != 0 {
            cooled.insert(heap, now.saturating_add(COMPACT_HEAP_COOLDOWN));
        }
    }

    fn futile(&self) -> bool {
        self.moved == 0 && self.refused > 0
    }
}

fn compact_look() {
    let Some(host) = crate::host::host_if_initialized() else { return };
    let now = crate::host::started();
    if now < COMPACT_RESTS_UNTIL.load(Relaxed) {
        return;
    }
    let Some((sparse, free, pace)) = sparse_heaps() else { return };
    let look = empty_sparse_heaps(host, &sparse, free, pace, now);
    COMPACT_RESTS_UNTIL.store(now.saturating_add(look.rest(pace)), Relaxed);
}

fn empty_sparse_heaps(host: &crate::host::Host, sparse: &[u64], free: u64, pace: &CompactPace, now: u64) -> CompactLook {
    static COOLDOWN: std::sync::LazyLock<Mutex<HashMap<u64, u64>>> = std::sync::LazyLock::new(Default::default);
    let (order, dropped) = with_mips(|m| compact(m, sparse, pace.emptied));
    drop(dropped);
    if order.is_empty() {
        return CompactLook::default();
    }
    let mut cooled = COOLDOWN.lock().unwrap_or_else(|e| e.into_inner());
    cooled.retain(|_, &mut until| until > now);
    let mut look = CompactLook::default();
    let mut placed = Vec::new();
    let mut destination_free = free;
    for g in order {
        if look.done(pace) {
            break;
        }
        let heap = g.hosted.heap();
        if CompactLook::cooling(&cooled, heap, now) {
            continue;
        }
        let Some(old) = g.hosted.made() else { continue };
        let bytes = g.hosted.bytes();
        if !destination_fits(destination_free, bytes) || !bytes.is_some_and(|bytes| look.takes(pace, bytes)) {
            continue;
        }
        let Some(count) = single_plane_subresources(g.hosted.desc()) else { continue };
        let Some((texture, size)) = crate::texheap::relocate(host, old, g.hosted.common_layout()) else {
            look.refuse(&mut cooled, heap, now);
            continue;
        };
        destination_free = destination_free.saturating_sub(size);
        let new = g.hosted.moved(texture, size);
        look.moved += 1;
        look.bytes += size;
        placed.push((g, new, count, size));
    }
    drop(cooled);
    if look.futile() {
        crate::texheap::compaction_cool_down();
    }
    if placed.is_empty() {
        return look;
    }
    let (moved, bytes, owners) = with_mips(|m| {
        let (mut moved, mut bytes) = (0u64, 0u64);
        let mut owners = Vec::with_capacity(placed.len());
        for (g, new, count, size) in placed {
            if still_movable(m, &g) {
                relocate_shown(m, &g, &new, count);
                moved += 1;
                bytes += size;
            }
            owners.push((g, new));
        }
        (moved, bytes, owners)
    });
    drop(owners);
    COMPACTED[0].fetch_add(moved, Relaxed);
    COMPACTED[1].fetch_add(bytes, Relaxed);
    look
}

fn relocate_shown(m: &mut Mips, g: &Group, new: &Arc<Hosted>, count: u32) {
    let mut ops = vec![Op::Copy { from: g.hosted.clone(), into: new.clone(), subresources: (0..count).map(|i| (i, i)).collect() }];
    for &handle in &g.handles {
        let Ok(r) = record_in(&mut m.slots, handle) else { continue };
        let Some((first, shape, _)) = r.shown.clone() else { continue };
        if let Some(l) = r.loaded.as_mut() {
            l.relocating(g.hosted.clone());
        }
        exchange(handle, r.key, first, shape.clone(), new.clone(), std::mem::take(&mut ops));
        r.shown = Some((first, shape, new.clone()));
    }
    if let Some(s) = g.name.and_then(|name| m.store.by_name.get_mut(&name))
        && Arc::ptr_eq(&s.hosted, &g.hosted)
    {
        s.hosted = new.clone();
    }
}

fn still_movable(m: &mut Mips, g: &Group) -> bool {
    let all_show = g.handles.iter().all(|&handle| {
        record_in(&mut m.slots, handle).is_ok_and(|r| {
            r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &g.hosted)) && movable(r, &g.hosted)
        })
    });
    all_show && users_all_shown(&m.store, g)
}

fn movable(r: &Record, hosted: &Hosted) -> bool {
    movable_parts(
        !r.changes.is_empty(),
        hosted.settled(),
        r.loaded.as_deref().map(|l| (l.objects, l.unsent.is_some(), l.sent && l.relocated_from.is_none())),
    )
}

fn movable_parts(changing: bool, settled: bool, loaded: Option<(u32, bool, bool)>) -> bool {
    !changing && settled && loaded.is_none_or(|(objects, unsent, sent)| objects == 0 && !unsent && sent)
}

fn users_all_shown(store: &Store, g: &Group) -> bool {
    match g.name {
        Some(name) => store
            .by_name
            .get(&name)
            .is_some_and(|s| Arc::ptr_eq(&s.hosted, &g.hosted) && s.users as usize == g.handles.len()),
        None => g.handles.len() == 1,
    }
}

fn destination_fits(destination_free: u64, bytes: Option<u64>) -> bool {
    bytes.is_some_and(|bytes| bytes <= destination_free)
}

fn sparse_heaps() -> Option<(Vec<u64>, u64, &'static CompactPace)> {
    if !crate::texheap::compacting() {
        return None;
    }
    let (Some([_, pooled, all, _]), Some([_, taken_all])) = (crate::texheap::blocks(), crate::texheap::bytes()) else {
        return None;
    };
    let taken = taken_all.saturating_sub(all.saturating_sub(pooled));
    let over_target = crate::cardmem::figures().is_some_and(|f| f.used > f.target());
    if !crate::texheap::compaction_hysteresis(pooled, taken, crate::texheap::block(), over_target) {
        return None;
    }
    let (sparse, free) = crate::texheap::sparse(SPARSE_MILLI, COMPACT_HEAPS)?;
    let pace = if crate::texheap::roomy(crate::texheap::block(), over_target) { &ROOMY_PACE } else { &PRESSED_PACE };
    (!sparse.is_empty() && free != 0).then_some((sparse, free, pace))
}

fn compact(m: &mut Mips, sparse: &[u64], emptied: usize) -> (Vec<Group>, Vec<Stored>) {
    let rank = |heap: u64| sparse.iter().position(|&h| h == heap);
    let dropped = m.store.drop_where(crate::frame::current(), |s| rank(s.hosted.heap()).is_some_and(|at| at < emptied));
    COMPACTED[2].fetch_add(dropped.len() as u64, Relaxed);
    (shown_in(m, rank), dropped)
}

fn shown_in(m: &Mips, rank: impl Fn(u64) -> Option<usize>) -> Vec<Group> {
    let mut groups: HashMap<*const Hosted, Group> = HashMap::new();
    let mut blocked: HashSet<*const Hosted> = HashSet::new();
    for (index, slot) in m.slots.iter().enumerate() {
        let Some(r) = slot.record.as_ref() else { continue };
        let Some((_, _, hosted)) = r.shown.as_ref() else { continue };
        let Some(at) = rank(hosted.heap()) else { continue };
        let key = Arc::as_ptr(hosted);
        if !movable(r, hosted) {
            blocked.insert(key);
            continue;
        }
        groups
            .entry(key)
            .or_insert_with(|| Group { rank: at, hosted: hosted.clone(), name: r.shown_name, handles: Vec::new() })
            .handles
            .push(handle_of(index as u32, slot.generation));
    }
    let mut order: Vec<Group> = groups
        .into_iter()
        .filter(|(key, g)| !blocked.contains(key) && users_all_shown(&m.store, g))
        .map(|(_, g)| g)
        .collect();
    order.sort_by_key(|g| g.rank);
    order
}

pub(crate) fn compacted() -> [u64; 4] {
    std::array::from_fn(|i| COMPACTED[i].load(Relaxed))
}

fn compaction_line() {
    if !crate::texheap::compacting() {
        return;
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let t = last.get_or_insert_with(std::time::Instant::now);
        if t.elapsed() < std::time::Duration::from_secs(30) {
            return;
        }
        *t = std::time::Instant::now();
    }
    let [moved, moved_bytes, dropped, refused] = compacted();
    if moved + dropped + refused == 0 {
        return;
    }
    tracing::info!(
        moved,
        moved_mb = moved_bytes >> 20,
        kept_dropped = dropped,
        refused,
        "texture heaps' compaction since the start: textures moved out of sparse heaps, kept ones dropped there, moves \
         refused for room"
    );
}

#[cfg(test)]
mod compaction_tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn desc(format: DXGI_FORMAT, samples: u32, dimension: D3D12_RESOURCE_DIMENSION, depth: u16, levels: u16) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: dimension,
            Width: 256,
            Height: 256,
            DepthOrArraySize: depth,
            MipLevels: levels,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        }
    }

    #[test]
    fn several_plane_and_multisampled_textures_are_never_moved() {
        let d2 = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        for format in [
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            DXGI_FORMAT_R24G8_TYPELESS,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            DXGI_FORMAT_R32G8X24_TYPELESS,
            DXGI_FORMAT_NV12,
            DXGI_FORMAT_P010,
        ] {
            assert_eq!(single_plane_subresources(&desc(format, 1, d2, 1, 1)), None, "{format:?}");
        }
        assert_eq!(single_plane_subresources(&desc(DXGI_FORMAT_R8G8B8A8_UNORM, 4, d2, 1, 1)), None);
        assert_eq!(single_plane_subresources(&desc(DXGI_FORMAT_BC7_UNORM, 2, d2, 1, 1)), None);
        assert_eq!(single_plane_subresources(&desc(DXGI_FORMAT_BC7_UNORM, 1, d2, 6, 9)), Some(54));
        assert_eq!(single_plane_subresources(&desc(DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_DIMENSION_TEXTURE3D, 32, 6)), Some(6));
        assert_eq!(single_plane_subresources(&desc(DXGI_FORMAT_D32_FLOAT, 1, d2, 1, 1)), Some(1));
    }

    #[test]
    fn a_texture_a_layer_object_holds_or_a_change_is_on_is_never_moved() {
        assert!(movable_parts(false, true, None));
        assert!(movable_parts(false, true, Some((0, false, true))));
        assert!(!movable_parts(false, true, Some((1, false, true))));
        assert!(!movable_parts(false, true, Some((3, false, true))));
        assert!(!movable_parts(false, true, Some((0, true, true))));
        assert!(!movable_parts(false, true, Some((0, false, false))));
        assert!(!movable_parts(true, true, None));
        assert!(!movable_parts(false, false, None));
    }

    #[test]
    fn a_relocated_loaded_handle_reads_its_old_texture_until_the_copy_is_sent() {
        let old = Hosted::for_test(1);
        let new = Hosted::for_test(2);
        let mut l = Loading { field: false, told: false, objects: 0, row_prefix: None, unsent: None, sent: true, relocated_from: None };
        assert!(Arc::ptr_eq(&l.card_source(&old).unwrap(), &old));
        l.relocating(old.clone());
        assert!(Arc::ptr_eq(&l.card_source(&new).unwrap(), &old), "queued relocation");
        let third = Hosted::for_test(3);
        l.relocating(new.clone());
        assert!(Arc::ptr_eq(&l.card_source(&third).unwrap(), &old), "a second exchange before the send keeps the readable one");
        assert!(!movable_parts(false, true, Some((l.objects, l.unsent.is_some(), l.sent && l.relocated_from.is_none()))));
        assert!(Arc::ptr_eq(&l.card_source(&new).unwrap(), &old), "WDDM-deferred send");
        let (_, released) = l.mark_sent();
        let released = released.expect("the old texture is handed back once sent");
        assert!(Arc::ptr_eq(&released, &old));
        assert!(Arc::ptr_eq(&l.card_source(&new).unwrap(), &new));
        assert!(movable_parts(false, true, Some((l.objects, l.unsent.is_some(), l.sent && l.relocated_from.is_none()))));
        l.sent = false;
        assert!(l.card_source(&new).is_none());
    }

    fn relocated_loaded_record(from: Arc<Hosted>) -> Record {
        Record {
            range: Range {
                kind: Kind::Whole,
                texinfo: 0,
                class: 0,
                desc: [0; 14],
                first: 0,
                size: 0,
                cpu_read: false,
                shifted: false,
                content: None,
            },
            key: [0; 14],
            shown: None,
            shown_name: None,
            shown_whole: false,
            shown_hashes: None,
            target: 0,
            changes: VecDeque::new(),
            next_change: 0,
            cpu_slices: BTreeMap::new(),
            cpu_image: None,
            loaded: Some(Box::new(Loading {
                field: false,
                told: false,
                objects: 0,
                row_prefix: None,
                unsent: None,
                sent: false,
                relocated_from: Some(from),
            })),
        }
    }

    fn is_sent(m: &mut Mips, handle: u64) -> bool {
        record(m, handle).unwrap().loaded.as_ref().unwrap().sent
    }

    #[test]
    fn sent_returns_while_the_handles_lock_is_held_and_the_next_holder_applies_it() {
        let handle = with_mips(|m| insert(m, relocated_loaded_record(Hosted::for_test(1))));
        let (done, returned) = std::sync::mpsc::channel();
        {
            let (mut g, _held) = lock_mips();
            let submit = std::thread::spawn(move || {
                sent(&[handle]);
                done.send(()).unwrap();
            });
            let finished = returned.recv_timeout(std::time::Duration::from_secs(5));
            if finished.is_err() {
                drop(g);
                submit.join().unwrap();
                panic!("sent waited for the handles' lock");
            }
            submit.join().unwrap();
            assert!(!is_sent(g.as_mut().unwrap(), handle), "applied only under the handles' lock");
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !MIPS.lock().unwrap_or_else(|e| e.into_inner()).as_mut().is_some_and(|m| is_sent(m, handle)) {
            assert!(std::time::Instant::now() < deadline, "the drainer applied the queued exchange");
            std::thread::yield_now();
        }
        with_mips(|m| free(m, handle));
    }

    #[test]
    fn a_drained_exchange_releases_its_old_texture_only_after_the_handles_lock() {
        let old = Hosted::for_test(1);
        let gone = Arc::downgrade(&old);
        let handle = with_mips(|m| insert(m, relocated_loaded_record(old)));
        let (mut g, held) = lock_mips();
        let m = g.as_mut().unwrap();
        queue_sent(&[handle]);
        let released = drain_sent(m);
        assert!(is_sent(m, handle));
        drop(g);
        drop(held);
        assert!(gone.upgrade().is_some(), "the old texture outlives the handles' lock");
        drop(released);
        assert!(gone.upgrade().is_none());
        with_mips(|m| free(m, handle));
    }

    #[test]
    fn a_look_ends_after_four_refusals_and_each_refused_heap_cools_down() {
        let mut cooled = HashMap::new();
        let mut look = CompactLook::default();
        let now = 1_000;
        for heap in 1..=COMPACT_MOST_REFUSED as u64 {
            assert!(!look.done(&PRESSED_PACE), "refusal {heap}");
            assert!(!CompactLook::cooling(&cooled, heap, now));
            look.refuse(&mut cooled, heap, now);
        }
        assert!(look.done(&PRESSED_PACE));
        assert!(look.futile());
        assert_eq!(cooled.len(), COMPACT_MOST_REFUSED as usize);
        assert!(CompactLook::cooling(&cooled, 1, now + COMPACT_HEAP_COOLDOWN - 1));
        assert!(!CompactLook::cooling(&cooled, 1, now + COMPACT_HEAP_COOLDOWN));
        assert!(!CompactLook::cooling(&cooled, 9, now));
        look.refuse(&mut cooled, 0, now);
        assert!(!CompactLook::cooling(&cooled, 0, now));
        assert_eq!(cooled.len(), COMPACT_MOST_REFUSED as usize);

        let moved = CompactLook { moved: 1, bytes: 0, refused: COMPACT_MOST_REFUSED };
        assert!(!moved.futile());
        for pace in [&PRESSED_PACE, &ROOMY_PACE] {
            assert!(moved.done(pace));
            assert!(CompactLook { moved: pace.textures, ..Default::default() }.done(pace));
            assert!(CompactLook { bytes: pace.bytes, ..Default::default() }.done(pace));
            assert!(!CompactLook { moved: pace.textures - 1, bytes: pace.bytes - 1, refused: COMPACT_MOST_REFUSED - 1 }.done(pace));
        }
    }

    #[test]
    fn a_look_copies_no_more_than_its_pace_or_one_texture() {
        const MIB: u64 = 1 << 20;
        for (pace, most) in [(&PRESSED_PACE, 32 * MIB), (&ROOMY_PACE, 16 * MIB)] {
            let mut look = CompactLook::default();
            assert!(look.takes(pace, 64 * MIB), "a texture larger than the pace moves alone");
            for size in [5 * MIB, 11 * MIB, 3 * MIB, 22 * MIB, MIB, 7 * MIB, 6 * MIB].repeat(4) {
                if !look.done(pace) && look.takes(pace, size) {
                    look.moved += 1;
                    look.bytes += size;
                }
            }
            assert!(look.done(pace) && look.bytes == most, "{}", look.bytes);
            assert!(!look.takes(pace, 1));
        }
    }

    #[test]
    fn only_a_roomy_card_rests_between_looks_and_longest_after_an_idle_one() {
        let (idle, moved) = (CompactLook::default(), CompactLook { moved: 1, ..Default::default() });
        assert_eq!((idle.rest(&PRESSED_PACE), moved.rest(&PRESSED_PACE)), (0, 0));
        assert!(COMPACT_EVERY < moved.rest(&ROOMY_PACE) && moved.rest(&ROOMY_PACE) < idle.rest(&ROOMY_PACE));
    }

    #[test]
    fn a_look_drops_kept_textures_in_the_sparsest_heaps_only() {
        let kept_after = |emptied| {
            with_mips(|m| {
                let held = std::mem::take(&mut m.store);
                for path in 1..=4 {
                    stored(&mut m.store, Name { path, index: 0, first: 0 }, 900 + u64::from(path), 0, 1 << 20);
                }
                let (_, dropped) = compact(m, &[903, 901, 902], emptied);
                let mut left: Vec<_> = m.store.kept.values().map(|name| name.path).collect();
                left.sort_unstable();
                m.store = held;
                (dropped.len(), left)
            })
        };
        assert_eq!(kept_after(0), (0, vec![1, 2, 3, 4]));
        assert_eq!(kept_after(1), (1, vec![1, 2, 4]));
        assert_eq!(kept_after(2), (2, vec![2, 4]));
        assert_eq!(kept_after(PRESSED_PACE.emptied), (3, vec![4]));
    }

    fn stored(store: &mut Store, name: Name, heap: u64, users: u32, bytes: u64) -> Arc<Hosted> {
        let hosted = Hosted::for_test(heap);
        store.tick += 1;
        let since = if users == 0 { store.tick } else { 0 };
        store.by_name.insert(name, Stored { hosted: hosted.clone(), key: [0; 14], users, since, bytes, kept_moment: 0, back: false, hashes: None });
        if users == 0 {
            store.kept.insert(since, name);
            store.kept_bytes += bytes;
        }
        hosted
    }

    #[test]
    fn kept_textures_in_sparse_heaps_are_dropped_and_shown_ones_stay_for_the_copy() {
        let mut store = Store::default();
        let n = |path| Name { path, index: 0, first: 0 };
        stored(&mut store, n(1), 7, 0, 1 << 20);
        stored(&mut store, n(2), 8, 0, 2 << 20);
        let shown = stored(&mut store, n(3), 7, 2, 0);
        stored(&mut store, n(4), 7, 0, 4 << 20);
        let dropped = store.drop_where(0, |s| s.hosted.heap() == 7);
        assert_eq!(dropped.len(), 2);
        assert!(!store.by_name.contains_key(&n(1)));
        assert!(!store.by_name.contains_key(&n(4)));
        assert!(store.by_name.contains_key(&n(2)));
        assert!(Arc::ptr_eq(&store.by_name[&n(3)].hosted, &shown));
        assert_eq!(store.kept.values().copied().collect::<Vec<_>>(), vec![n(2)]);
        assert_eq!(store.kept_bytes, 2 << 20);

        let g = |handles: usize| Group { rank: 0, hosted: shown.clone(), name: Some(n(3)), handles: vec![0; handles] };
        assert!(users_all_shown(&store, &g(2)));
        assert!(!users_all_shown(&store, &g(1)));
        let other = Group { rank: 0, hosted: Hosted::for_test(7), name: Some(n(3)), handles: vec![0; 2] };
        assert!(!users_all_shown(&store, &other));
    }

    #[test]
    fn protections_shrink_with_the_kept_textures_a_find_takes_out() {
        let mut store = Store { again: crate::keptagain::Guard::forced(true), ..Store::default() };
        let n = |path| Name { path, index: 0, first: 0 };
        for path in 0..8 {
            stored(&mut store, n(path), 1, 0, 1 << 20);
            store.again.dropped((path, 0, 0), 0);
            store.again.asked((path, 0, 0), 1, crate::keptagain::limit(8));
        }
        assert_eq!(store.again.holding(), 6);
        for path in 0..4 {
            assert!(store.find(n(path), &[0; 14], 0).is_some());
            assert!(store.again.holding() <= crate::keptagain::limit(store.kept.len()));
        }
        assert_eq!(store.kept.len(), 4);
        assert_eq!(store.again.holding(), 3);
    }

    #[test]
    fn a_compaction_drop_ends_protection_and_counts_as_a_drop() {
        let mut store = Store { again: crate::keptagain::Guard::forced(true), ..Store::default() };
        let n = |path| Name { path, index: 0, first: 0 };
        for path in 0..4 {
            stored(&mut store, n(path), if path < 2 { 7 } else { 8 }, 0, 1 << 20);
            store.again.dropped((path, 0, 0), 0);
            store.again.asked((path, 0, 0), 1, crate::keptagain::limit(4));
        }
        assert_eq!(store.again.holding(), 3);
        let dropped = store.drop_where(0, |s| s.hosted.heap() == 7);
        assert_eq!(dropped.iter().map(|s| s.bytes).sum::<u64>(), 2 << 20);
        assert_eq!(store.kept.len(), 2);
        assert_eq!(store.again.holding(), 1, "the dropped ones lose protection and the share follows two kept");
        store.again.asked((0, 0, 0), 2, 10);
        assert_eq!(store.again.holding(), 2, "a compaction drop is remembered: asked again soon, it is protected");
    }

    #[test]
    fn mips_trim_offer_and_let_go_enforce_age_held_toctou_and_made_again() {
        let mut store = Store { again: crate::keptagain::Guard::forced(false), ..Store::default() };
        let n = |path| Name { path, index: 0, first: 0 };
        // Ensure host::moment() is ahead of our synthetic kept_moment timestamps.
        let now = crate::host::moment().max((10_000u64 << 32) | 10_000);
        let old_ts = 0u64;

        let h_cold = stored(&mut store, n(1), 7, 0, 4 << 20);
        let h_held = stored(&mut store, n(2), 7, 0, 4 << 20);
        let h_toctou = stored(&mut store, n(3), 7, 0, 4 << 20);
        let _h_shown = stored(&mut store, n(4), 7, 1, 4 << 20);

        // Set timestamps so all three kept entries look arbitrarily old, and release our local clone of h_cold & h_toctou.
        for path in [1u32, 2, 3] {
            store.by_name.get_mut(&n(path)).unwrap().kept_moment = old_ts;
        }
        drop(h_cold);
        drop(h_toctou);
        // Keep `h_held` alive so Arc::strong_count == 2 -> held!

        let mut offered = Vec::new();
        // Zero threshold tests candidate collection & held tagging directly.
        store.trim_offer(0, 0, &mut offered);
        assert_eq!(offered.len(), 3, "only kept (users==0) textures are offered, never shown");
        let c_cold = offered.iter().find(|c| store.kept.get(&c.key[0]) == Some(&n(1))).copied().unwrap();
        let c_held = offered.iter().find(|c| store.kept.get(&c.key[0]) == Some(&n(2))).copied().unwrap();
        let c_toctou = offered.iter().find(|c| store.kept.get(&c.key[0]) == Some(&n(3))).copied().unwrap();
        assert!(!c_cold.held);
        assert!(c_held.held, "extra Arc reference must mark kept mip candidate held");
        assert!(!c_toctou.held);

        // Mutate TOCTOU entry's kept_moment before trim_let_go.
        store.by_name.get_mut(&n(3)).unwrap().kept_moment = now;

        let evicted = store.trim_let_go(&[c_cold, c_held, c_toctou], 100, now);
        assert_eq!(evicted.len(), 1, "only cold, unheld, untouched kept mip may be evicted");
        assert!(!store.by_name.contains_key(&n(1)));
        assert!(store.by_name.contains_key(&n(2)), "held kept mip must survive");
        assert!(store.by_name.contains_key(&n(3)), "TOCTOU-touched kept mip must survive");
        assert!(store.trimmed_recent.contains_key(&n(1)));

        // Re-requesting the evicted mip records made_again and marks re-entered Stored `back = true`.
        let before = crate::cardmem::trim::stats().made_again[crate::cardmem::trim::Kind::Mips as usize];
        assert!(store.find(n(1), &[0; 14], 0).is_none());
        let after = crate::cardmem::trim::stats().made_again[crate::cardmem::trim::Kind::Mips as usize];
        assert_eq!(after, before + 1);
        let re_hosted = Hosted::for_test(7);
        assert!(store.enter(n(1), [0; 14], &re_hosted, None));
        assert!(store.by_name[&n(1)].back, "re-entered trimmed mip must carry back=true protection");
        drop(h_held);
    }

    #[test]
    fn trim_forced_bypasses_same_frame_look_skip_and_try_trim_is_non_blocking() {
        let frame = crate::frame::current();
        assert!(should_skip_look(false, Some(frame), frame, false));
        assert!(!should_skip_look(true, Some(frame), frame, false));
        assert!(!should_skip_look(false, Some(frame.wrapping_sub(1)), frame, false));
        assert!(!should_skip_look(false, Some(frame), frame, true));

        let mut store = Store {
            again: crate::keptagain::Guard::forced(false),
            limit: 16 << 20,
            looked: Some(frame),
            ..Store::default()
        };
        let n = Name { path: 99, index: 0, first: 0 };
        let h = stored(&mut store, n, 7, 0, 4 << 20);
        drop(h);

        // Normal same-frame trim skips card re-check and respects existing limit.
        store.trim();
        assert_eq!(store.limit, 16 << 20);
        assert!(store.by_name.contains_key(&n), "same-frame unforced trim must skip card re-check");

        // try_trim_for_pressure must never block if MIPS is already held.
        let _guard = MIPS.lock().unwrap_or_else(|e| e.into_inner());
        try_trim_for_pressure();
    }

    #[test]
    fn protected_kept_textures_never_pass_three_quarters_and_one_pass_over_each_a_frame() {
        let mut store = Store { again: crate::keptagain::Guard::forced(true), ..Store::default() };
        store.limit = 64 << 20;
        let n = |path| Name { path, index: 0, first: 0 };
        for path in 0..8 {
            let key = (path, 0, 0);
            store.again.dropped(key, 0);
            store.again.asked(key, 1, crate::keptagain::limit(8));
        }
        assert_eq!(store.again.holding(), 6);
        assert!(store.again.holding() * crate::keptagain::PROTECTED_SHARE.1 <= 8 * crate::keptagain::PROTECTED_SHARE.0);
        for path in 0..8 {
            stored(&mut store, n(path), 1, 0, 1 << 20);
        }
        let frame = 5;
        let mut passes = 0;
        let mut drops = 0;
        while drops < 8 {
            let Some(bytes) = store.drop_oldest(frame) else { break };
            if bytes == 0 {
                passes += 1;
            } else {
                drops += 1;
            }
            assert!(passes <= 8, "pass-overs a frame are bounded by the kept count");
            assert!(store.again.holding() <= crate::keptagain::limit(store.kept.len()), "the share follows the kept count");
        }
        assert!(store.kept.is_empty());
        assert!(passes <= 8);
        assert_eq!(drops, 8);
    }
}

/// Diagnostics builds with `LARP_KEPT_CHECK=1` (read once): a change
/// answered from the store is still read and detiled as before, and the
/// hash of each piece it detiles is compared with the hash of what filled
/// the found texture there ([`Stored::hashes`], made at its fill and
/// carried through the card copies of the levels a change keeps). The
/// found texture is the one shown all the same.
fn kept_check() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LARP_KEPT_CHECK").is_some_and(|v| v == "1"))
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// How many differences [`compare`] says, each with its piece.
const DIFFERENCES_SAID: u64 = 8;
static DIFFERENCES: AtomicU64 = AtomicU64::new(0);

/// The pieces a read for the check detiled (`hashes`) against what filled
/// the found texture: counted compared and different, the first few said.
fn compare(check: &Check, handle: u64, hashes: &[((u32, u32), u64)]) {
    for &((level, slice), hash) in hashes {
        let Some(&(expected, kind, shifted)) = check.expected.as_ref().and_then(|e| e.get(&(level, slice))) else {
            add(CHECK_UNCOMPARED, 1);
            continue;
        };
        add(CHECK_COMPARED, 1);
        if expected == hash {
            continue;
        }
        add(CHECK_DIFFERENT, 1);
        let what = || {
            format!(
                "{:?}: level {level} slice {slice} read by handle {handle:#x} ({:?}, shifted {}) differs from what filled \
                 the found texture there (read by a handle {kind:?}, shifted {shifted})",
                check.name, check.kind, check.shifted
            )
        };
        if DIFFERENCES.fetch_add(1, Relaxed) < DIFFERENCES_SAID {
            tracing::debug!("kept mip textures: the check: {}", what());
        }
        premise(KEPT_DIFFERENT, what);
    }
}

// ---------------------------------------------------------------------------
// Loaded handles.

/// A loaded texture at its place (`tex_init_loaded_q`, replaced whole in
/// the front end): what [`hand_out_loaded`] takes.
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// The title's texture object (its address: a name for the
    /// diagnostics).
    pub texture: usize,
    /// The console description as it stands when the title creates the
    /// texture's resource (the level count cut to what its bytes hold).
    pub desc: [u32; 14],
    /// The texture's bytes in title memory, whole there (a resource's
    /// chunks are read before its place), and their size.
    pub memory: usize,
    pub size: u64,
    /// Maximum prefix the title's CPU row reader can address for this width.
    pub row_prefix_len: usize,
}

/// A loaded handle's own part of its record.
struct Loading {
    /// The texture's memory field names the handle ([`field_names`]), and
    /// whether the front end has said so once (before that the handle lives
    /// whatever names it: the title is creating its resource).
    field: bool,
    told: bool,
    /// The layer's resource objects at the handle that live
    /// (`crate::resource` `at_handle`).
    objects: u32,
    /// Original bytes, including tile padding that no GPU readback can supply.
    /// Discarded when a resource object can start changing the texture.
    row_prefix: Option<Arc<[u8]>>,
    /// Its upload while the drain has not sent it ([`sent`]): where
    /// [`level_image`] reads its levels; and whether the drain has sent its
    /// upload and exchange (its texture is in its resting state from then).
    unsent: Option<Unsent>,
    sent: bool,
    relocated_from: Option<Arc<Hosted>>,
}

impl Loading {
    fn relocating(&mut self, from: Arc<Hosted>) {
        self.relocated_from.get_or_insert(from);
    }

    fn mark_sent(&mut self) -> (Option<Unsent>, Option<Arc<Hosted>>) {
        let unsent = self.unsent.take();
        self.sent = true;
        (unsent, self.relocated_from.take())
    }

    fn card_source(&self, shown: &Arc<Hosted>) -> Option<Arc<Hosted>> {
        self.sent.then(|| self.relocated_from.clone().unwrap_or_else(|| shown.clone()))
    }
}

/// A loaded handle's upload memory, kept until its upload is on the queue.
struct Unsent {
    /// Keeps the memory mapped.
    buffer: Arc<crate::host::PooledUpload>,
    /// The mapping's start: the footprints' offsets are from there.
    base: *const u8,
    copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: detiling finishes before publication. The upload allocation is
// dedicated or cut from an append-only arena, and the card only reads it.
unsafe impl Send for Unsent {}

thread_local! {
    /// The loaded textures handed out on this thread since its last place
    /// ended ([`placed_pages`]): handle, memory, bytes.
    static NOTES: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A handle for loaded texture `l`, its texture complete at once: the bytes
/// at `l.memory` are detiled here, on the calling thread, into upload
/// memory by the full layout of `l.desc` (the levels and places the texture
/// events take for the description, `crate::texevents::handle_shape`), and
/// their upload is queued for the next submission's drain; the handle shows
/// that texture from now on, and its level set never changes. The texture
/// rests in the shader-read and copy-source states
/// (`crate::texevents::Hosted::for_loaded`). Its range is noted for this
/// thread's place ([`placed_pages`]). Never 0.
pub fn hand_out_loaded(l: &Loaded) -> u64 {
    let _zone = larp_tracy::zone!("mips: a loaded texture handed out");
    add(LOADED_HANDED, 1);
    let key = crate::resource::placed_desc_key(&l.desc);
    let shape = crate::texevents::handle_shape(&key, 0);
    let hosted = shape.as_deref().and_then(Hosted::for_loaded);
    let texture = l.texture;
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled this range before placement.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix_len = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix_len != 0).then(|| Arc::from(&bytes[..prefix_len]));
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let mut record = Record {
        range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: 0,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: Some(Box::new(Loading { field: false, told: false, objects: 0, row_prefix, unsent: None, sent: false, relocated_from: None })),
    };
    let mut ops = Vec::new();
    match (&shape, &hosted) {
        (Some(shape), Some(hosted)) if !bytes.is_empty() => {
            let mips = shape.layout().desc.mips;
            let d = detile(shape, hosted, (0, mips), 0, bytes, false, None, LOADED_BYTES, false, false);
            if d.upload.is_some() && mips_precreate_enabled() {
                let _ = hosted.texture(crate::texevents::Maker::Thread);
            }
            let layout = shape.layout();
            let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
            let missing = (mips * slices) as usize - d.done.len().min((mips * slices) as usize);
            if d.misplaced || missing > 0 {
                premise(PLACE, || {
                    format!(
                        "loaded texture {texture:#x}: {missing} of its (level, slice) pieces are not in its {:#x} bytes \
                         where the layout puts them (size {:#x}): not uploaded",
                        l.size, layout.size
                    )
                });
            }
            if let Some(Op::Upload { buffer, copies, .. }) = &d.upload
                && let Some(loading) = record.loaded.as_mut()
            {
                loading.unsent = Some(Unsent { buffer: buffer.clone(), base: d.base, copies: copies.clone() });
            }
            ops.extend(d.upload);
            ops.push(Op::Shows { handle: 0, hosted: hosted.clone() });
            record.shown = Some((0, shape.clone(), hosted.clone()));
        }
        _ => premise(PLACE, || {
            format!(
                "the layout library knows no console layout of loaded texture {texture:#x}'s description, or it has \
                 no bytes: it is not uploaded"
            )
        }),
    }
    let handle = with_mips(|m| {
        let handle = insert(m, record);
        if handle == HANDLE {
            return handle;
        }
        // The entry and the ops under the queue's lock, as at a change's
        // completion: a drain takes both or neither.
        if let (Some(shape), Some(hosted)) = (&shape, &hosted)
            && let Some(Op::Shows { handle: h, .. }) = ops.last_mut()
        {
            *h = handle;
            OPS.publish(ops, || crate::texevents::handle_shows(handle, key, 0, shape.clone(), hosted.clone()));
        }
        handle
    });
    if handle != HANDLE {
        NOTES.with(|n| n.borrow_mut().push((handle, l.memory, l.size as usize)));
    }
    handle
}

/// Whether `handle` is a loaded handle that lives.
pub fn is_loaded(handle: u64) -> bool {
    with_mips(|m| record(m, handle).is_ok_and(|r| r.loaded.is_some()))
}

/// Whether the texture's memory field names loaded handle `handle`: true
/// when `tex_create_d3d_resource` has returned and kept it there, false
/// when it has not (it kept 0, or took a committed way) and from the
/// replaced `tex_release`. The handle is released when neither the field
/// nor an object of the layer's names it any more; one that nothing names
/// when the front end first says is counted. Idempotent; a handle of the
/// other kind, or one not known, is left alone.
pub fn field_names(handle: u64, names: bool) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        let first = !l.told;
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return;
        }
        if first {
            add(UNNAMED, 1);
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The answer to an object asked for at a handle (`crate::resource`
/// `create_at_address`, device method 0x428).
pub(crate) enum AtHandle {
    /// A mip handle, or one not known: success with no object, as before.
    Mip,
    /// A loaded handle: an object whose texture is this one, in this
    /// resting state (a host resource state).
    Loaded(ID3D12Resource, u32),
    /// Refused (said).
    Refused,
}

/// An object of description `words` in initial layout `layout` (the title's
/// barrier layout) asked for at `handle`. At a loaded handle the object
/// names the handle from here until [`object_gone`] (also when its texture
/// cannot be made: then it is gone here).
pub(crate) fn object_asked(handle: u64, words: &[u32; 14], layout: u32) -> AtHandle {
    let hosted = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                add(OBJECTS_ASKED, 1);
                premise(kind, || format!("a resource object asked for at {handle:#x}"));
                return Err(AtHandle::Mip);
            }
        };
        if r.loaded.is_none() {
            add(OBJECTS_ASKED, 1);
            return Err(AtHandle::Mip);
        }
        let texinfo = r.range.texinfo;
        // The description's layout word (11) names how the memory at the
        // address is tiled. The title leaves it 0 where the place named
        // one, in the place's own tracked path (`tex_create_d3d_resource`,
        // its description made with no swizzle allowed, 0x14193E066) and in
        // the promotion of a placed texture
        // (`tex_ensure_d3d_resource_at_address` 0x1456F7FC0): the object is
        // of the same texels, which the handle's texture holds detiled, so
        // a 0 there is the handle's own.
        let mut asked = crate::resource::placed_desc_key(words);
        if asked[11] == 0 {
            asked[11] = r.key[11];
        }
        if asked != r.key {
            premise(OTHER_DESC, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) with description \
                     {words:x?}, not the handle's {:x?}: refused",
                    r.key
                )
            });
            return Err(AtHandle::Refused);
        }
        // The layouts that write: render target, unordered access, depth
        // write, copy and resolve destination, and the queue-specific
        // unordered access and copy destination ones.
        const WRITES: [u32; 9] = [2, 3, 4, 8, 10, 20, 23, 26, 29];
        if WRITES.contains(&layout) {
            premise(LAYOUT, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) in layout {layout}, \
                     which writes"
                )
            });
        }
        let Some((_, _, hosted)) = r.shown.clone() else {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, which has no texture: refused"));
            return Err(AtHandle::Refused);
        };
        if let Some(l) = r.loaded.as_mut() {
            l.objects += 1;
        }
        Ok(hosted)
    });
    let hosted = match hosted {
        Ok(hosted) => hosted,
        Err(answer) => return answer,
    };
    // Made outside the handles' lock (the object names the handle already,
    // so it lives meanwhile).
    match hosted.texture(crate::texevents::Maker::Slot) {
        Some(texture) => {
            // The reference acquired above pins the record. Invalidate before
            // publishing the object, even if it starts in a read-only layout.
            with_mips(|m| {
                if let Ok(r) = record(m, handle)
                    && let Some(l) = r.loaded.as_mut()
                {
                    l.row_prefix = None;
                }
            });
            add(OBJECTS_MADE, 1);
            AtHandle::Loaded(texture.clone(), hosted.rest().0 as u32)
        }
        None => {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, whose texture the host did not make: refused"));
            object_gone(handle);
            AtHandle::Refused
        }
    }
}

/// The layer's object at loaded handle `handle` is gone (the title's last
/// Release landed, or the object was refused): it names the handle no
/// more.
pub(crate) fn object_gone(handle: u64) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        l.objects = l.objects.saturating_sub(1);
        if !l.told || l.field || l.objects > 0 {
            return;
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The title mapped the layer's object at loaded handle `handle`: it is
/// given the handle, which faults where it is used as an address.
pub(crate) fn object_mapped(handle: u64) {
    premise(MAPPED, || format!("the resource object at loaded handle {handle:#x} was mapped: given the handle"));
}

/// A texture view (`view`) or object of the title's, of description `desc`,
/// at `address` in the streaming arena. A resource's texture there is a
/// loaded texture, at its handle; the title's kind-3 external allocations
/// are in the arena too and hold textures of their own at their address
/// (the video planes, the composed sets, the render targets made in them),
/// which no place
/// covers. So the premise is broken by a texture in a resource's physical
/// chunk: one already placed (a streamed final range,
/// `crate::streamed::placed`), or one this thread's place is making, which
/// is known only at its end ([`placed_arena_textures`]): the texture is
/// noted for this thread until then.
pub(crate) fn arena_texture(address: u64, view: bool, desc: &[u32; 14]) {
    if crate::finals::in_class(crate::finals::Class::Streamed, address as usize) {
        in_chunk(address, view, desc);
        return;
    }
    ARENA_NOTES.with(|n| {
        let mut n = n.borrow_mut();
        if n.len() == ARENA_NOTED {
            n.pop_front();
        }
        n.push_back((address, view, *desc));
    });
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's physical chunks): the arena textures noted on this thread
/// since its last place that lie in one of them break the premise; the
/// notes go, whatever they were.
pub(crate) fn placed_arena_textures(chunks: &[(usize, usize)]) {
    let notes = ARENA_NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    for (address, view, desc) in notes {
        let at = address as usize;
        if chunks.iter().any(|&(c, n)| at >= c && at - c < n) {
            in_chunk(address, view, &desc);
        }
    }
}

/// A texture of the title's in a resource's chunk ([`arena_texture`]).
/// Beside the premise's count, each kind and description is said the first
/// time it is seen, so a run names what the title makes there (the first
/// [`ARENA_SAID`] of them).
fn in_chunk(address: u64, view: bool, desc: &[u32; 14]) {
    let kind = if view { "view" } else { "object" };
    premise(ARENA, || format!("a texture {kind} at {address:#x}, in a resource's chunk, of description {desc:x?}"));
    let mut seen = ARENA_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < ARENA_SAID && seen.insert((view, *desc)) {
        tracing::debug!(
            "mip handles: a texture {kind} in a resource's chunk of a description not seen there before \
             (number {} of at most {ARENA_SAID} said): at {address:#x}, description {desc:x?}",
            seen.len()
        );
    }
}

/// How many distinct textures in a resource's chunk [`in_chunk`] says.
const ARENA_SAID: usize = 64;
static ARENA_SEEN: Mutex<BTreeSet<(bool, [u32; 14])>> = Mutex::new(BTreeSet::new());

/// The arena textures a thread notes at most until its next place ends:
/// the oldest go first (a thread that never places, a view writer, holds
/// no more).
const ARENA_NOTED: usize = 256;

thread_local! {
    /// The arena textures not in a placed chunk made on this thread since
    /// its last place ended ([`arena_texture`]): address, view, description.
    static ARENA_NOTES: std::cell::RefCell<VecDeque<(u64, bool, [u32; 14])>> =
        const { std::cell::RefCell::new(VecDeque::new()) };
}

type Released = Vec<(Option<Unsent>, Option<Arc<Hosted>>)>;

static SENT_QUEUE: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static SENT_PENDING: AtomicBool = AtomicBool::new(false);

fn queue_sent(handles: &[u64]) {
    let mut q = SENT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    q.extend_from_slice(handles);
    SENT_PENDING.store(true, Release);
}

fn drain_sent(m: &mut Mips) -> Released {
    if !SENT_PENDING.load(Acquire) {
        return Vec::new();
    }
    let handles = {
        let mut q = SENT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        SENT_PENDING.store(false, Relaxed);
        std::mem::take(&mut *q)
    };
    let mut released = Vec::new();
    for handle in handles {
        if let Ok(r) = record(m, handle)
            && let Some(l) = r.loaded.as_mut()
        {
            let pair = l.mark_sent();
            if pair.0.is_some() || pair.1.is_some() {
                released.push(pair);
            }
        }
    }
    released
}

fn try_drain_sent() -> bool {
    let mut g = match MIPS.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    let held = HeldHere::mark();
    let released = drain_sent(g.get_or_insert_with(Mips::default));
    drop(g);
    drop(held);
    drop(released);
    true
}

fn wake_sent_drainer() {
    static WAKE: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = std::sync::OnceLock::new();
    let wake = WAKE.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
        std::thread::Builder::new()
            .name("larp-mip-sent".into())
            .spawn(move || {
                for () in rx {
                    with_mips(|_| ());
                }
            })
            .ok()
            .map(|_| tx)
    });
    match wake {
        Some(tx) => {
            let _ = tx.try_send(());
        }
        None => with_mips(|_| ()),
    }
}

pub(crate) fn sent(handles: &[u64]) {
    if handles.is_empty() {
        return;
    }
    queue_sent(handles);
    if !try_drain_sent() {
        wake_sent_drainer();
    }
}

/// A reader's plain image of title level `level` of loaded handle
/// `handle`'s texture: tight rows (of blocks), slices in order. From its
/// upload memory while the drain has not sent its upload; else copied on
/// the card into a read-back buffer by a list of the layer's own on the
/// graphics queue, behind the upload, with a fence of its own, which this
/// thread waits for (`Host::read_now`). The texture is in its resting
/// state, which a copy reads, as no list moves a texture with no object.
/// None, with the premise said: not a live loaded handle, a texture with a
/// resource object (its state is the title's lists'), a level not held.
pub fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    let _zone = larp_tracy::zone!("mips: a loaded level's image");
    enum Got {
        Upload(Arc<crate::host::PooledUpload>, *const u8, Plan),
        Card(Arc<Hosted>, Plan),
    }
    let got = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || format!("level_image({handle:#x}, {level})"));
                return None;
            }
        };
        let texinfo = r.range.texinfo;
        let Some(l) = r.loaded.as_ref() else {
            premise(OTHER_KIND, || format!("level_image({handle:#x}, {level}) of a mip handle"));
            return None;
        };
        if l.objects > 0 {
            premise(READ_OBJECT, || {
                format!("level {level} of loaded texture {texinfo:#x} (handle {handle:#x}) asked for: it has a resource object")
            });
            return None;
        }
        let Some((_, shape, shown)) = r.shown.clone() else {
            premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it has no texture"));
            return None;
        };
        let hosted = l.card_source(&shown).unwrap_or(shown);
        let Some(mut plan) = plan(&shape, &hosted, level) else {
            premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it does not hold it"));
            return None;
        };
        match &l.unsent {
            Some(u) => {
                if let Err(sub) = upload_footprints(&mut plan.parts, &u.copies) {
                    premise(NOT_READ, || {
                        format!("level {level} of loaded handle {handle:#x} asked for: subresource {sub} was not detiled")
                    });
                    return None;
                }
                Some(Got::Upload(u.buffer.clone(), u.base, plan))
            }
            None if l.sent => Some(Got::Card(hosted, plan)),
            None => {
                premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it had no upload memory"));
                None
            }
        }
    })?;
    let (hosted, plan) = match got {
        Got::Upload(buffer, base, plan) => {
            // SAFETY: the cloned resource keeps the mapping alive even if
            // the handle is sent or released. The footprints name an
            // immutable upload cut; the drain can read it concurrently.
            let bytes = unsafe { tight(base, &plan.parts, plan.rows, plan.row_bytes) };
            drop(buffer);
            add(IMAGES_UPLOAD, 1);
            return Some(plan.image(bytes));
        }
        Got::Card(hosted, plan) => (hosted, plan),
    };
    let began = std::time::Instant::now();
    let read = crate::host::host()
        .zip(hosted.made())
        .and_then(|(host, texture)| host.read_now(texture, &plan.parts, plan.total));
    add(WAIT_US, began.elapsed().as_micros() as u64);
    let Some(bytes) = read else {
        premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} could not be read back from the card"));
        return None;
    };
    add(IMAGES_CARD, 1);
    // SAFETY: the read-back buffer's bytes hold each footprint.
    let bytes = unsafe { tight(bytes.as_ptr(), &plan.parts, plan.rows, plan.row_bytes) };
    Some(plan.image(bytes))
}

/// Share the original row prefix if it covers the request (or the entire
/// placement, for a short texture). A resource object permanently invalidates
/// this snapshot even after its last Release. Readers keep their own reference.
pub fn placed_row_prefix(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    with_mips(|m| {
        let r = record(m, handle).ok()?;
        let bytes = r.loaded.as_ref()?.row_prefix.as_ref()?;
        (bytes.len() >= len.min(r.range.size as usize)).then(|| bytes.clone())
    })
}

/// The first `len` bytes of loaded handle `handle`'s memory as the title
/// placed them (fewer where the texture is smaller), for title code that
/// reads a texture's memory itself, with no layout object (`apps/larp`
/// `mips.rs` `rows_from_memory`): the plain images ([`level_image`]) of the
/// levels that begin there, each put back by the layout the bytes came in
/// (`larp_formats::texture::Layout::tile`). What the layout leaves
/// between levels is zero. None, with the premise said: not a live loaded
/// handle, a level's image not to be had, a layout with no address for an
/// element.
pub fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    let _zone = larp_tracy::zone!("mips: a loaded texture's memory rebuilt");
    let layout = with_mips(|m| match record(m, handle) {
        Ok(r) if r.loaded.is_some() => r.shown.as_ref().map(|(_, shape, _)| shape.layout().clone()),
        _ => None,
    });
    let Some(layout) = layout else {
        premise(NOT_READ, || format!("the memory of loaded handle {handle:#x} asked for: it has no texture"));
        return None;
    };
    let len = len.min(layout.size as usize);
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let mut tiled = vec![0u8; layout.size as usize];
    for level in 0..layout.desc.mips.min(layout.mips.len() as u32) {
        let mut image = None;
        for slice in 0..slices {
            if place(&layout, level, slice).0 >= len as u64 {
                continue;
            }
            if image.is_none() {
                image = Some(level_image(handle, level)?);
            }
            let i = image.as_ref()?;
            let slice_bytes = i.row_bytes as usize * i.rows as usize;
            let rows = if three_d { i.bytes.get(..) } else { i.bytes.get(slice as usize * slice_bytes..) };
            let put = rows.map(|rows| layout.tile(&mut tiled, level, slice, rows, i.row_bytes as usize, slice_bytes));
            if !matches!(put, Some(Ok(()))) {
                premise(NOT_READ, || {
                    format!("the memory of loaded handle {handle:#x} asked for: level {level} of slice {slice} is not put back by its layout ({put:?})")
                });
                return None;
            }
        }
    }
    tiled.truncate(len);
    Some(tiled)
}

/// A level's subresources, one per slice, and their footprints packed in a
/// read-back buffer of `total` bytes; the rows of each depth slice of a
/// subresource and the bytes of a row with no padding; the level's size.
struct Plan {
    parts: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    total: u64,
    rows: u32,
    row_bytes: u32,
    width: u32,
    height: u32,
    depth: u32,
}

impl Plan {
    fn image(&self, bytes: Vec<u8>) -> CpuImage {
        CpuImage {
            bytes: bytes.into(),
            width: self.width,
            height: self.height,
            depth: self.depth,
            row_bytes: self.row_bytes,
            rows: self.rows,
        }
    }
}

/// The [`Plan`] of title level `level` of `hosted` (of `shape`).
fn plan(shape: &Shape, hosted: &Hosted, level: u32) -> Option<Plan> {
    let host = crate::host::host()?;
    let d = hosted.desc();
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let (base, _) = shape.levels();
    let mut parts = Vec::with_capacity(slices as usize);
    let (mut total, mut rows, mut row_bytes) = (0u64, 0u32, 0u64);
    for slice in 0..slices {
        let sub = subresource(shape, hosted, level, slice)?;
        let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0u64;
        total = total.next_multiple_of(PLACEMENT);
        // SAFETY: outputs for one subresource.
        unsafe {
            host.device.GetCopyableFootprints(d, sub, 1, total, Some(&mut f), Some(&mut rows), Some(&mut row_bytes), Some(&mut bytes));
        }
        if bytes == u64::MAX || bytes == 0 {
            return None;
        }
        total += bytes;
        parts.push((sub, f));
    }
    let host_level = level.checked_sub(base)?;
    let depth = if three_d { (u32::from(d.DepthOrArraySize) >> host_level).max(1) } else { slices };
    Some(Plan {
        parts,
        total,
        rows,
        row_bytes: u32::try_from(row_bytes).ok()?,
        width: u32::try_from((d.Width >> host_level).max(1)).ok()?,
        height: (d.Height >> host_level).max(1),
        depth,
    })
}

/// Substitute the detiler's offsets and pitches without changing slice order.
fn upload_footprints(
    parts: &mut [(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    copies: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
) -> Result<(), u32> {
    for (sub, footprint) in parts {
        *footprint = copies.iter().find(|c| c.0 == *sub).ok_or(*sub)?.1;
    }
    Ok(())
}

/// The pieces `parts` (footprints from `base`) as one plain image: per
/// piece, per depth slice, `rows` rows of `row_bytes`.
///
/// # Safety
/// `base` holds every footprint.
unsafe fn tight(base: *const u8, parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)], rows: u32, row_bytes: u32) -> Vec<u8> {
    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let mut out = Vec::with_capacity(parts.iter().map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes).sum());
    for (_, f) in parts {
        let pitch = f.Footprint.RowPitch as usize;
        for row in 0..f.Footprint.Depth as usize * rows {
            // SAFETY: the caller's.
            let from = unsafe { std::slice::from_raw_parts(base.add(f.Offset as usize + row * pitch), row_bytes) };
            out.extend_from_slice(from);
        }
    }
    out
}

#[cfg(test)]
mod upload_image_tests {
    use super::*;

    #[test]
    fn unsent_image_uses_upload_footprints_in_level_order() {
        let footprint = |offset, pitch| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { RowPitch: pitch, Depth: 1, ..Default::default() },
        };
        let mut level = [(2, footprint(0, 2)), (6, footprint(4, 2))];
        let copies = [(6, footprint(0, 3)), (2, footprint(8, 4))];
        upload_footprints(&mut level, &copies).unwrap();

        let mapped = [21, 22, 0, 23, 24, 0, 0, 0, 11, 12, 0, 0, 13, 14];
        // SAFETY: both remapped footprints are within `mapped`.
        let image = unsafe { tight(mapped.as_ptr(), &level, 2, 2) };
        assert_eq!(image, [11, 12, 13, 14, 21, 22, 23, 24]);
        assert_eq!(upload_footprints(&mut level, &copies[..1]), Err(2));
    }
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's chunks, title addresses and bytes): the 4 KiB pages of the
/// streaming arena that lie wholly inside the ranges of the loaded
/// textures handed out on this thread since its last place, ranges that
/// touch taken as one, sorted and apart. A range is taken only while its
/// handle lives and when it lies inside one of the chunks and the arena;
/// the thread's notes go here whatever they were.
pub(crate) fn placed_pages(chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    const SMALL: usize = 4096;
    let notes = NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if notes.is_empty() {
        return Vec::new();
    }
    let live: Vec<bool> = with_mips(|m| notes.iter().map(|&(h, ..)| record(m, h).is_ok_and(|r| r.loaded.is_some())).collect());
    let mut ranges = Vec::with_capacity(notes.len());
    for (&(_, at, len), live) in notes.iter().zip(live) {
        if !crate::pager::in_arena(at, len.max(1)) {
            add(OUTSIDE_ARENA, 1);
            add(OUTSIDE_BYTES, len as u64);
            continue;
        }
        if !live || !chunks.iter().any(|&(c, n)| at >= c && at + len <= c + n) {
            add(NOTES_UNUSED, 1);
            continue;
        }
        ranges.push((at, at + len));
    }
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let noted: usize = merged.iter().map(|&(a, b)| b - a).sum();
    let pages: Vec<(usize, usize)> = merged
        .into_iter()
        .filter_map(|(a, b)| {
            let (a, b) = (a.next_multiple_of(SMALL), b / SMALL * SMALL);
            (a < b).then_some((a, b))
        })
        .collect();
    let given: usize = pages.iter().map(|&(a, b)| b - a).sum();
    add(SHARED_BYTES, (noted - given) as u64);
    pages
}

/// Bytes of loaded textures' pages given up since the start ([`given_up`]),
/// in every build.
static GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// The pages [`placed_pages`] gave were given up to the system: `discarded`
/// bytes by `DiscardVirtualMemory`, `reset` by `MEM_RESET`, `refused` by
/// neither (said once).
pub(crate) fn given_up(discarded: u64, reset: u64, refused: u64) {
    GIVEN_UP.fetch_add(discarded + reset, Relaxed);
    add(DISCARDED_BYTES, discarded);
    add(RESET_BYTES, reset);
    if refused > 0 {
        premise(NOT_GIVEN, || format!("{refused:#x} bytes of loaded textures' pages the system would not take back"));
    }
}

/// [`GIVEN_UP`].
pub(crate) fn given_up_bytes() -> u64 {
    GIVEN_UP.load(Relaxed)
}

/// The premises ([`premise`]): a handle not known (not of a handle's
/// shape, or never handed out); used after its release; a view or object
/// of another description than the handle's; bytes landing past a
/// buffer, at a handle, or twice in a buffer (requests that overlap); a
/// buffer never completed; a level's place in the layout disagreeing with a read
/// or a loaded texture's bytes; a read or issue with no change open; a
/// handle of one kind used as the other; an object at a loaded handle in a
/// layout that writes; a loaded handle's object mapped; a texture view or
/// object in the streaming arena; a CPU reader's texture with an object; a
/// level not read back; pages the system would not take back; of the kept
/// textures (module comment): a mip texture with no name; a name found
/// with another description; a read of a change answered from the store; a
/// piece detiled again that differs from what filled the found texture; no
/// budget reported for the card.
const UNKNOWN: usize = 0;
const STALE: usize = 1;
const OTHER_DESC: usize = 2;
const OUTSIDE: usize = 3;
const UNLANDED: usize = 4;
const PLACE: usize = 5;
const NO_CHANGE: usize = 6;
const OTHER_KIND: usize = 7;
const LAYOUT: usize = 8;
const MAPPED: usize = 9;
const ARENA: usize = 10;
const READ_OBJECT: usize = 11;
const NOT_READ: usize = 12;
const NOT_GIVEN: usize = 13;
const KEPT_UNNAMED: usize = 14;
const KEPT_OTHER_DESC: usize = 15;
const KEPT_READ: usize = 16;
const KEPT_DIFFERENT: usize = 17;
const KEPT_NO_BUDGET: usize = 18;
const PREMISES: usize = 19;
const PREMISE_NAMES: [&str; PREMISES] = [
    "a handle not known",
    "a handle used after its release",
    "a view or an object of another description than the handle's",
    "bytes landing past a transient buffer, at a handle, or twice in a buffer",
    "a buffer never completed (a view of levels whose reads have not landed, a release with reads to land, a failed read)",
    "a level's place in the layout disagreeing with a read's or a loaded texture's bytes or size",
    "a read or an issue with no change open",
    "a handle of one kind used as the other (a mip handle's call with a loaded handle, or the reverse)",
    "a resource object at a loaded handle asked for in a layout that writes",
    "a loaded handle's resource object mapped",
    "a texture view or object in a resource's chunk of the streaming arena (must be none: loaded textures are at their handles)",
    "a CPU reader's loaded texture with a resource object (its state is the title's lists')",
    "a loaded texture's level not read back",
    "loaded textures' pages the system would not take back",
    "a mip texture with no name (no file record for its texinfo, or the texinfo before its file's table): never kept",
    "a name found in the store with another description than the change's (the name does not name one texture)",
    "a read made for a change answered from the store",
    "a piece of a found texture detiled again differs from what filled it (LARP_KEPT_CHECK; expected 0)",
    "no budget reported for the card's memory (nothing is kept)",
];
/// Since the start, in every build.
static WRONG: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];

/// A premise of the design found wrong: counted, said once per kind (with
/// `what`), in every build.
fn premise(kind: usize, what: impl FnOnce() -> String) {
    if WRONG[kind].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "mip handles: a premise is wrong: {}: {} (said once; counted in the line \"mip handles: premises\")",
            PREMISE_NAMES[kind],
            what()
        );
    }
}

// Per-frame counts (diagnostics builds).
const HANDED_WHOLE: usize = 0;
const HANDED_IN_PLACE: usize = 1;
const GROWN: usize = 2;
const SHRUNK: usize = 3;
const RELEASED: usize = 4;
const READS: usize = 5;
const READ_BYTES: usize = 6;
const DETILED_BYTES: usize = 7;
const CARD_COPIES: usize = 8;
#[cfg(feature = "diagnostics")]
const CARD_BYTES: usize = 9;
const VIEWS: usize = 10;
const VIEWS_DEVICE: usize = 11;
const EXCHANGED: usize = 12;
const SLOTS_REMADE: usize = 13;
const OBJECTS_ASKED: usize = 14;
const NO_UPLOAD: usize = 15;
const NOT_DETILED: usize = 16;
const LOADED_HANDED: usize = 17;
const LOADED_RELEASED: usize = 18;
const LOADED_BYTES: usize = 19;
const UNNAMED: usize = 20;
const OBJECTS_MADE: usize = 21;
const IMAGES_UPLOAD: usize = 22;
const IMAGES_CARD: usize = 23;
const WAIT_US: usize = 24;
const DISCARDED_BYTES: usize = 25;
const RESET_BYTES: usize = 26;
const SHARED_BYTES: usize = 27;
const OUTSIDE_ARENA: usize = 28;
const OUTSIDE_BYTES: usize = 29;
const NOTES_UNUSED: usize = 30;
const FROM_SHOWN: usize = 31;
const FROM_KEPT: usize = 32;
const NOT_FOUND: usize = 33;
const READS_SAVED: usize = 34;
const READ_BYTES_SAVED: usize = 35;
const KEPT_ENTERED: usize = 36;
const DROPPED: usize = 37;
const DROPPED_BYTES: usize = 38;
const SUPERSEDED: usize = 39;
const NOT_INDEXED: usize = 40;
const CHECK_COMPARED: usize = 41;
const CHECK_DIFFERENT: usize = 42;
const CHECK_UNCOMPARED: usize = 43;
const COUNTS: usize = 44;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The drain made `n` slots showing a handle again (`Host::texture_send`).
pub(crate) fn remade(n: u64) {
    add(SLOTS_REMADE, n);
}

/// The periodic line, beside the allocator's (`crate::host`): in a
/// diagnostics build the handles' counts per frame; in every build the
/// premises found wrong since the start, when one of the counts moved since
/// the line last said them.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
        let mb = |i: usize| c[i] / 1e6;
        if c.iter().any(|&n| n > 0.0) {
            let (live, buffers) = with_mips(|m| (m.slots.iter().filter(|s| s.record.is_some()).count(), m.buffers.len()));
            tracing::debug!(
                "mip handles per frame: handed out {:.2} whole, {:.2} in place; level sets grown {:.2}, shrunk {:.2}; \
                 released {:.2}; reads into transient buffers {:.2}, {:.2} MB; detiled {:.2} MB (reads with no upload \
                 memory {:.2}, slices not detiled {:.2}); card copies {:.1} subresources, {:.2} MB; views of handles \
                 {:.1}, through device 0x230 {:.2}; textures exchanged {:.2}, slots made again {:.1}; resource \
                 objects asked for at a handle {:.2}; now {live} handles, {buffers} buffers waiting for bytes",
                c[HANDED_WHOLE],
                c[HANDED_IN_PLACE],
                c[GROWN],
                c[SHRUNK],
                c[RELEASED],
                c[READS],
                mb(READ_BYTES),
                mb(DETILED_BYTES),
                c[NO_UPLOAD],
                c[NOT_DETILED],
                c[CARD_COPIES],
                mb(CARD_BYTES),
                c[VIEWS],
                c[VIEWS_DEVICE],
                c[EXCHANGED],
                c[SLOTS_REMADE],
                c[OBJECTS_ASKED],
            );
            let images = c[IMAGES_CARD].max(f64::MIN_POSITIVE);
            tracing::debug!(
                "loaded handles per frame: handed out {:.2}, released {:.2} ({:.2} named by nothing when made); detiled at the place {:.2} MB; resource objects made at a handle {:.2}; level images from upload memory {:.2}, read back from the card {:.2} (waited {:.3} ms each); pages given up {:.3} MB (discarded {:.3}, reset {:.3}); texture bytes on shared pages {:.3} MB; textures outside the arena {:.2} ({:.3} MB); noted textures not taken (released, or outside the place's chunks) {:.2}",
                c[LOADED_HANDED],
                c[LOADED_RELEASED],
                c[UNNAMED],
                mb(LOADED_BYTES),
                c[OBJECTS_MADE],
                c[IMAGES_UPLOAD],
                c[IMAGES_CARD],
                c[WAIT_US] / 1e3 / images,
                mb(DISCARDED_BYTES) + mb(RESET_BYTES),
                mb(DISCARDED_BYTES),
                mb(RESET_BYTES),
                mb(SHARED_BYTES),
                c[OUTSIDE_ARENA],
                mb(OUTSIDE_BYTES),
                c[NOTES_UNUSED],
            );
        }
        let (kept, kept_bytes, stored) = with_mips(|m| (m.store.kept.len(), m.store.kept_bytes, m.store.by_name.len()));
        let found = [FROM_SHOWN, FROM_KEPT, NOT_FOUND, KEPT_ENTERED, DROPPED, CHECK_COMPARED, CHECK_UNCOMPARED];
        if kept > 0 || found.iter().any(|&i| c[i] > 0.0) {
            let card = crate::cardmem::figures().map_or("not reported".to_owned(), |f| {
                let heaps = crate::texheap::bytes().map_or(String::new(), |[heaps, taken]| {
                    format!(
                        "; the host textures' heaps: {} MB, {} MB of them free ({} MB asked free by the budget now)",
                        heaps >> 20,
                        heaps.saturating_sub(taken) >> 20,
                        (f.used + f.reserve()).saturating_sub(f.target()) >> 20
                    )
                });
                format!(
                    "{} MB in use against a target of {} MB (a budget of {} MB, the reserve {} MB){heaps}",
                    f.used >> 20,
                    f.target() >> 20,
                    f.budget >> 20,
                    f.reserve() >> 20
                )
            });
            tracing::debug!(
                "kept mip textures per frame: changes answered from a shown texture {:.2}, from a kept one {:.2}, not \
                 found {:.2}; reads not made {:.2}, {:.2} MB; textures kept {:.2}, dropped for the limit {:.2} ({:.2} \
                 MB), kept ones replaced by a new texture of their name {:.2}, new textures of a name shown elsewhere \
                 (not indexed) {:.2}; the check: pieces compared {:.1}, different {:.2} (expected 0), with nothing to \
                 compare {:.1}; now {kept} kept textures, {:.1} MB, {} shown; the card: {card}",
                c[FROM_SHOWN],
                c[FROM_KEPT],
                c[NOT_FOUND],
                c[READS_SAVED],
                mb(READ_BYTES_SAVED),
                c[KEPT_ENTERED],
                c[DROPPED],
                mb(DROPPED_BYTES),
                c[SUPERSEDED],
                c[NOT_INDEXED],
                c[CHECK_COMPARED],
                c[CHECK_DIFFERENT],
                c[CHECK_UNCOMPARED],
                kept_bytes as f64 / 1e6,
                stored - kept,
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
    // Said when a count moved since the line last said them: the counts
    // only rise, so their sum tells.
    static SAID: AtomicU64 = AtomicU64::new(0);
    let wrong: [u64; PREMISES] = std::array::from_fn(|i| WRONG[i].load(Relaxed));
    let sum: u64 = wrong.iter().sum();
    if sum != SAID.swap(sum, Relaxed) {
        let all: Vec<String> =
            wrong.iter().zip(PREMISE_NAMES).filter(|(n, _)| **n > 0).map(|(n, name)| format!("{name} {n}")).collect();
        tracing::warn!("mip handles: premises found wrong since the start (each said once): {}", all.join("; "));
    }
}

#[cfg(test)]
mod read_pool_tests {
    use super::{POOL_BYTES, POOL_CLASSES, Pool, class_of};

    #[test]
    fn a_read_takes_the_power_of_two_class_that_holds_it() {
        assert_eq!(class_of(1), Some((0, 4096)));
        assert_eq!(class_of(4096), Some((0, 4096)));
        assert_eq!(class_of(4097), Some((1, 8192)));
        assert_eq!(class_of(3 << 20), Some((10, 4 << 20)));
        assert_eq!(class_of(POOL_BYTES), Some((POOL_CLASSES - 1, POOL_BYTES)));
        assert_eq!(class_of(POOL_BYTES + 1), None);
        assert_eq!(class_of(600 << 20), None);
    }

    #[test]
    fn blocks_given_back_are_taken_again_by_their_class_up_to_the_cap() {
        let mut pool = Pool::new();
        assert_eq!(pool.take(3, 32 << 10), None);
        assert!(pool.give(3, 32 << 10, 0x1000));
        assert!(pool.give(3, 32 << 10, 0x2000));
        assert_eq!(pool.bytes, 64 << 10);
        // Another class has none.
        assert_eq!(pool.take(4, 64 << 10), None);
        assert_eq!(pool.take(3, 32 << 10), Some(0x2000));
        assert_eq!(pool.take(3, 32 << 10), Some(0x1000));
        assert_eq!(pool.take(3, 32 << 10), None);
        assert_eq!(pool.bytes, 0);
        // Past the cap, the caller frees the block.
        let big = POOL_BYTES / 2;
        assert!(pool.give(15, big, 0x10_0000));
        assert!(pool.give(15, big, 0x20_0000));
        assert!(!pool.give(0, 4096, 0x3000));
        assert_eq!(pool.bytes, POOL_BYTES);
    }

    /// A buffer's bytes outlive the map's reference while a request holds
    /// them, and go back to the pool only with the last.
    #[test]
    fn a_pooled_block_goes_back_with_its_last_reference() {
        let memory = super::Memory::for_read(10_000);
        assert_eq!(memory.len, 10_000);
        let held = memory.clone();
        drop(memory);
        // SAFETY: the held reference keeps the block; it is ours to write.
        unsafe { std::ptr::write_bytes(held.at, 0x5A, held.len) };
        drop(held);
        // A second buffer of the class works whether it reuses the block or not.
        let next = super::Memory::for_read(9_000);
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(next.at, 0, next.len) };
        assert!(next.cap >= next.len);
    }
}

#[cfg(test)]
mod one_lock_tests {
    use super::*;

    const LEN: u64 = 64;

    fn unnamed(kind: Kind, first: u32) -> Range {
        Range {
            kind,
            texinfo: 0x2000,
            class: 0,
            desc: [0; 14],
            first,
            size: LEN,
            cpu_read: true,
            shifted: false,
            content: None,
        }
    }

    type Seen = (u32, u64, Vec<(u64, u32, (u32, u32), u32, bool)>);

    fn seen(handle: u64) -> Seen {
        with_mips(|m| {
            let r = mip_record(m, handle).unwrap_or_else(|_| panic!("a live handle"));
            (r.target, r.next_change, r.changes.iter().map(|c| (c.id, c.first, c.new, c.open, c.issued)).collect())
        })
    }

    fn land(at: *mut u8) {
        landed(destination(at as usize, LEN as usize), false);
    }

    #[test]
    fn a_load_in_one_call_waits_for_its_read_as_the_separate_calls_do() {
        let apart = hand_out(&unnamed(Kind::Whole, 1));
        let wants = wants_reads(apart);
        let apart_read = read_into(apart, 0, LEN);
        issued(apart);
        let (at_once, wants_at_once) = hand_out_wanting(&unnamed(Kind::Whole, 1));
        let at_once_read = read_into_issued(at_once, 0, LEN);

        assert_eq!(wants, wants_at_once);
        assert_eq!(seen(apart), seen(at_once));
        assert_eq!(seen(at_once).2.len(), 1);
        assert!(reads_pending(at_once));
        land(apart_read);
        land(at_once_read);
        assert_eq!(seen(apart), seen(at_once));
        assert!(seen(at_once).2.is_empty());
        release(apart);
        release(at_once);
    }

    #[test]
    fn a_drop_in_one_call_queues_behind_an_open_read_as_the_separate_calls_do() {
        let handles = [0, 1].map(|_| hand_out(&unnamed(Kind::InPlace, 1)));
        let reads = handles.map(|h| read_into_issued(h, 0, LEN));
        set_levels(handles[0], 3);
        issued(handles[0]);
        set_levels_issued(handles[1], 3);
        assert_eq!(seen(handles[0]), seen(handles[1]));
        assert_eq!((seen(handles[1]).0, seen(handles[1]).2.len()), (3, 2));
        reads.into_iter().for_each(land);
        assert_eq!(seen(handles[0]), seen(handles[1]));
        assert!(seen(handles[1]).2.is_empty());
        handles.into_iter().for_each(release);
    }
}

#[cfg(test)]
mod wddm_spill_tests {
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::Duration;

    use super::*;

    const SPILLING_16G: [u64; 3] = [16_048 << 20, 15 << 30, (15 << 30) + (256 << 20)];
    const SPILLING_8G: [u64; 3] = [8_017 << 20, 6_860 << 20, 7_116 << 20];
    const PROMPTLY: Duration = Duration::from_secs(2);

    fn spill_one_look_short(card: [u64; 3]) {
        let _ = crate::host::host();
        crate::cardmem::spill_one_look_short(card);
        assert_eq!(crate::cardmem::spill_state(), (false, false));
    }

    fn keep(bytes: u64) -> Name {
        let name = Name { path: 1, index: 0, first: 0 };
        with_mips(|m| {
            m.store.again = crate::keptagain::Guard::forced(false);
            m.store.tick += 1;
            let since = m.store.tick;
            let stored = Stored { hosted: Hosted::for_test(0), key: [0; 14], users: 0, since, bytes, kept_moment: 0, back: false, hashes: None };
            m.store.by_name.insert(name, stored);
            m.store.kept.insert(since, name);
            m.store.kept_bytes += bytes;
        });
        name
    }

    fn promptly<R: Send + 'static>(what: &str, f: impl FnOnce() -> R + Send + 'static) -> R {
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(f());
        });
        match finished.recv_timeout(PROMPTLY) {
            Ok(r) => r,
            Err(RecvTimeoutError::Timeout) => panic!("{what}: still blocked after {PROMPTLY:?}"),
            Err(RecvTimeoutError::Disconnected) => panic!("{what}: panicked"),
        }
    }

    #[test]
    fn a_submission_as_the_spill_guard_trips_returns_and_runs_the_spill_trim() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::a_submission_as_the_spill_guard_trips_returns_and_runs_the_spill_trim"),
            None,
            || {
                spill_one_look_short(SPILLING_16G);
                keep(1 << 20);
                promptly("a submission under a sustained WDDM spill", submission);
                assert_eq!(crate::cardmem::spill_state(), (true, false));
            },
        );
    }

    #[test]
    fn the_card_figures_under_the_handles_lock_never_take_it_again() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::the_card_figures_under_the_handles_lock_never_take_it_again"),
            Some("8017"),
            || {
                spill_one_look_short(SPILLING_8G);
                keep(1 << 20);
                let looked = promptly("the card's figures under the handles' lock", || {
                    with_mips(|_| crate::cardmem::figures().is_some())
                });
                assert!(looked);
                assert_eq!(crate::cardmem::spill_state(), (true, true));
                promptly("the spill trim", crate::cardmem::run_deferred_trims);
                assert_eq!(crate::cardmem::spill_state(), (true, false));
            },
        );
    }

    const ROOMY_32G: [u64; 3] = [32 << 30, 31 << 30, 4 << 30];
    const SENTINEL_CEILING: u64 = 3 * (1 << 20) + 4096;

    const SMALL_4G: [u64; 3] = [4 << 30, 4 << 30, 1 << 30];
    const MIDDLING_4G: [u64; 3] = [4 << 30, 4 << 30, 3 << 30];
    const FILLER_SIDE: u32 = 1024;
    const FILLER_BYTES: u64 = FILLER_SIDE as u64 * FILLER_SIDE as u64 * 4;

    fn placed_texture(host: &crate::host::Host) -> ID3D12Resource {
        texture_of(host, 256)
    }

    fn texture_of(host: &crate::host::Host, side: u32) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(side),
            Height: side,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        crate::texheap::texture(host, &desc, D3D12_RESOURCE_STATE_COMMON).expect("a texture from the global allocator").0
    }

    fn empty_ceiling() -> u64 {
        crate::texheap::empty_since_line().expect("the global allocator")[1]
    }

    #[test]
    fn the_card_figures_under_the_handles_lock_leave_the_empty_heap_trim_to_the_drain() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::the_card_figures_under_the_handles_lock_leave_the_empty_heap_trim_to_the_drain"),
            None,
            || {
                let host = crate::host::host().expect("D3D12 host");
                crate::cardmem::use_test_card(MIDDLING_4G);
                let _texture = placed_texture(host);
                assert_eq!(crate::cardmem::spare_least(), 2 * crate::texheap::block());
                crate::cardmem::run_deferred_trims();
                crate::texheap::keep_empty(SENTINEL_CEILING);
                assert_eq!(empty_ceiling(), SENTINEL_CEILING);
                assert!(!crate::cardmem::empty_trim_asked());
                let answers = promptly("the card's figures, growth and placement under the handles' lock", || {
                    with_mips(|_| {
                        let mut answers = Vec::new();
                        for _ in 0..3 {
                            crate::frame::begin_next();
                            answers.push(crate::cardmem::figures().is_some());
                            crate::frame::begin_next();
                            answers.push(crate::cardmem::may_grow(1 << 20));
                            crate::frame::begin_next();
                            answers.push(crate::cardmem::may_place(1 << 20));
                        }
                        answers
                    })
                });
                assert!(answers.iter().all(|&a| a), "{answers:?}");
                assert!(crate::cardmem::empty_trim_asked());
                assert_eq!(empty_ceiling(), SENTINEL_CEILING, "no empty-heap trim ran on the caller's thread");
                let f = crate::cardmem::figures().expect("test figures");
                let empty = crate::texheap::empty_bytes();
                promptly("the empty-heap drain", crate::cardmem::run_deferred_trims);
                assert!(!crate::cardmem::empty_trim_asked());
                let drained = empty_ceiling();
                assert_eq!(drained, crate::cardmem::spare_bytes(Some(f), empty), "the drain keeps the look's ceiling");
                assert!(crate::cardmem::spare_least() < drained && drained < crate::cardmem::SPARE_MOST, "{drained}");
                crate::texheap::keep_empty(SENTINEL_CEILING);
                crate::cardmem::ask_empty_trim_again_for_test();
                promptly("a second drain of the same look", crate::cardmem::run_deferred_trims);
                assert_eq!(empty_ceiling(), SENTINEL_CEILING, "one look's empty-heap trim applies once");
            },
        );
    }

    #[test]
    fn the_sweep_drains_the_empty_heap_trim_with_no_submission() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::the_sweep_drains_the_empty_heap_trim_with_no_submission"),
            None,
            || {
                let host = crate::host::host().expect("D3D12 host");
                crate::cardmem::use_test_card(ROOMY_32G);
                let _texture = placed_texture(host);
                crate::cardmem::run_deferred_trims();
                crate::texheap::keep_empty(SENTINEL_CEILING);
                crate::frame::begin_next();
                assert!(with_mips(|_| crate::cardmem::figures().is_some()));
                assert!(crate::cardmem::empty_trim_asked());
                assert_eq!(empty_ceiling(), SENTINEL_CEILING);
                promptly("the 1 Hz sweep's mip trim", trim_if_needed);
                let drained = empty_ceiling();
                assert_ne!(drained, SENTINEL_CEILING, "the sweep ran the empty-heap trim");
                assert!((crate::cardmem::spare_least()..=crate::cardmem::SPARE_MOST).contains(&drained), "{drained}");
            },
        );
    }

    #[test]
    fn the_sweep_drains_the_spill_trim_with_no_submission() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::the_sweep_drains_the_spill_trim_with_no_submission"),
            None,
            || {
                spill_one_look_short(SPILLING_16G);
                let name = keep(8 << 30);
                assert!(with_mips(|_| crate::cardmem::figures().is_some()));
                assert_eq!(crate::cardmem::spill_state(), (true, true));
                promptly("the 1 Hz sweep's mip trim", trim_if_needed);
                assert_eq!(crate::cardmem::spill_state(), (true, false));
                assert!(with_mips(|m| !m.store.by_name.contains_key(&name) && m.store.kept.is_empty()));
            },
        );
    }

    struct Tight {
        empty: u64,
        free: u64,
        used: u64,
        budget: u64,
    }

    fn tight_until_the_looks_release(host: &crate::host::Host) -> Tight {
        crate::cardmem::run_deferred_trims();
        crate::texheap::keep_empty(u64::MAX);
        let block = crate::texheap::block();
        let least_empty = (4 * block).max(256 << 20) + block;
        let fillers = (least_empty + block) / FILLER_BYTES;
        drop((0..fillers).map(|_| texture_of(host, FILLER_SIDE)).collect::<Vec<_>>());
        let empty = crate::texheap::empty_bytes();
        assert!(empty >= least_empty, "{empty} < {least_empty}");
        let free = empty;
        crate::frame::begin_next();
        let f0 = crate::cardmem::figures().expect("test figures");
        let used = f0.target() + free - f0.reserve();
        crate::cardmem::use_test_card([SMALL_4G[0], SMALL_4G[1], used]);
        crate::frame::begin_next();
        Tight { empty, free, used, budget: f0.budget }
    }

    fn kept_trim_after_the_looks_release(name: &str, trim: fn()) {
        crate::cardmem::isolated_gpu_test_env(
            name,
            None,
            &[("LARP_KEPT_MIPS_MB", None), ("LARP_KEPT_FLOOR_MB", None)],
            move || {
                let host = crate::host::host().expect("D3D12 host");
                crate::cardmem::use_test_card(SMALL_4G);
                let _texture = placed_texture(host);
                let Tight { empty, free, used, budget } = tight_until_the_looks_release(host);
                let block = crate::texheap::block();
                let name = keep(1 << 20);
                promptly("the kept trim", trim);
                let f = crate::cardmem::figures().expect("test figures");
                assert_eq!((f.budget, f.used), (budget, used));
                assert_eq!(f.used + f.reserve() - f.target(), free);
                assert!(crate::cardmem::spare_bytes(Some(f), empty) + block <= empty);
                assert!(crate::texheap::empty_bytes() < empty, "the look's empty-heap trim ran before the kept trim");
                assert!(
                    with_mips(|m| !m.store.by_name.contains_key(&name)),
                    "the kept trim measured the heaps before the look's release"
                );
            },
        );
    }

    #[test]
    fn the_sweeps_kept_trim_sees_the_heaps_after_the_looks_release() {
        kept_trim_after_the_looks_release(
            concat!(module_path!(), "::the_sweeps_kept_trim_sees_the_heaps_after_the_looks_release"),
            trim_kept_if_tight,
        );
    }

    #[test]
    fn the_submissions_kept_trim_sees_the_heaps_after_the_looks_release() {
        kept_trim_after_the_looks_release(
            concat!(module_path!(), "::the_submissions_kept_trim_sees_the_heaps_after_the_looks_release"),
            || drop(submission()),
        );
    }

    #[test]
    fn a_submission_with_nothing_kept_leaves_the_card_unlooked() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::a_submission_with_nothing_kept_leaves_the_card_unlooked"),
            None,
            || {
                let host = crate::host::host().expect("D3D12 host");
                crate::cardmem::use_test_card(MIDDLING_4G);
                let _texture = placed_texture(host);
                crate::cardmem::run_deferred_trims();
                crate::texheap::keep_empty(SENTINEL_CEILING);
                assert!(with_mips(|m| m.store.kept.is_empty()));
                crate::frame::begin_next();
                promptly("a submission with nothing kept", || drop(submission()));
                assert!(!crate::cardmem::empty_trim_asked());
                assert_eq!(empty_ceiling(), SENTINEL_CEILING, "no look and no empty-heap trim");
            },
        );
    }

    #[test]
    fn a_release_whose_look_leaves_the_empty_heap_trim_pending_is_trimmed_again_after_the_drain() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::a_release_whose_look_leaves_the_empty_heap_trim_pending_is_trimmed_again_after_the_drain"
            ),
            None,
            &[("LARP_KEPT_MIPS_MB", None), ("LARP_KEPT_FLOOR_MB", None)],
            || {
                let host = crate::host::host().expect("D3D12 host");
                crate::cardmem::use_test_card(SMALL_4G);
                let name = Name { path: 2, index: 0, first: 0 };
                let hosted = Hosted::for_test(0).moved(placed_texture(host), 1 << 20);
                with_mips(|m| {
                    m.store.again = crate::keptagain::Guard::forced(false);
                    let stored = Stored { hosted: hosted.clone(), key: [0; 14], users: 1, since: 0, bytes: 0, kept_moment: 0, back: false, hashes: None };
                    m.store.by_name.insert(name, stored);
                });
                let Tight { empty, .. } = tight_until_the_looks_release(host);
                with_mips(|m| m.store.release(name, &hosted));
                drop(hosted);
                assert!(crate::cardmem::empty_trim_asked(), "the release made the frame's look");
                assert!(with_mips(|m| m.store.kept.values().any(|&kept| kept == name)));
                promptly("the submission after the release", || drop(submission()));
                assert!(crate::texheap::empty_bytes() < empty, "the look's empty-heap trim ran");
                assert!(
                    with_mips(|m| !m.store.by_name.contains_key(&name)),
                    "the frame's later kept trim kept the heaps measured before the look's release"
                );
            },
        );
    }

    #[test]
    fn the_kept_trim_owes_a_recheck_while_an_empty_heap_trim_is_pending_or_running() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::the_kept_trim_owes_a_recheck_while_an_empty_heap_trim_is_pending_or_running"
            ),
            None,
            &[("LARP_KEPT_MIPS_MB", None), ("LARP_KEPT_FLOOR_MB", None)],
            || {
                let host = crate::host::host().expect("D3D12 host");
                crate::cardmem::use_test_card(ROOMY_32G);
                let _texture = placed_texture(host);
                crate::cardmem::run_deferred_trims();
                crate::frame::begin_next();
                keep(1 << 20);
                let frame = crate::frame::current();
                with_mips(|m| m.store.trim());
                assert!(crate::cardmem::empty_trim_asked());
                assert_eq!(with_mips(|m| (m.store.looked, m.store.recheck)), (Some(frame), true), "an empty-heap trim pending");
                crate::cardmem::run_deferred_trims();
                with_mips(|m| m.store.trim());
                assert!(with_mips(|m| m.store.recheck), "a release's trim leaves the recheck to a trim after a drain");
                crate::cardmem::hold_drain_for_test(|| with_mips(|m| m.store.trim_after_drain()));
                assert!(with_mips(|m| m.store.recheck), "a drain running");
                with_mips(|m| m.store.trim_after_drain());
                assert_eq!(with_mips(|m| (m.store.looked, m.store.recheck)), (Some(frame), false));
            },
        );
    }

    #[test]
    fn a_submission_after_the_frames_kept_trim_leaves_the_card_unlooked() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::a_submission_after_the_frames_kept_trim_leaves_the_card_unlooked"),
            None,
            &[("LARP_KEPT_MIPS_MB", None), ("LARP_KEPT_FLOOR_MB", None)],
            || {
                let host = crate::host::host().expect("D3D12 host");
                crate::cardmem::use_test_card(ROOMY_32G);
                let _texture = placed_texture(host);
                crate::cardmem::run_deferred_trims();
                crate::frame::begin_next();
                let name = keep(1 << 20);
                with_mips(|m| m.store.trim());
                crate::cardmem::run_deferred_trims();
                with_mips(|m| m.store.trim_after_drain());
                assert_eq!(with_mips(|m| (m.store.looked, m.store.recheck)), (Some(crate::frame::current()), false));
                crate::texheap::keep_empty(SENTINEL_CEILING);
                std::thread::sleep(Duration::from_millis(120));
                promptly("a submission after the frame's kept trim", || drop(submission()));
                assert!(!crate::cardmem::empty_trim_asked());
                assert_eq!(empty_ceiling(), SENTINEL_CEILING, "no second look and no empty-heap trim");
                assert!(with_mips(|m| m.store.by_name.contains_key(&name)));
            },
        );
    }

    #[test]
    fn a_drain_already_running_leaves_the_requests_for_the_next() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::a_drain_already_running_leaves_the_requests_for_the_next"),
            None,
            || {
                spill_one_look_short(SPILLING_16G);
                assert!(crate::cardmem::figures().is_some());
                assert_eq!(crate::cardmem::spill_state(), (true, true));
                assert!(crate::cardmem::empty_trim_asked());
                crate::cardmem::hold_drain_for_test(|| {
                    for contender in ["a contending drain", "a second contending drain"] {
                        promptly(contender, crate::cardmem::run_deferred_trims);
                        assert_eq!(crate::cardmem::spill_state(), (true, true), "{contender}");
                        assert!(crate::cardmem::empty_trim_asked(), "{contender}");
                    }
                });
                promptly("the next drain", crate::cardmem::run_deferred_trims);
                assert_eq!(crate::cardmem::spill_state(), (true, false));
            },
        );
    }

    #[test]
    fn concurrent_submissions_and_budget_looks_finish_during_eight_gib_spill() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::concurrent_submissions_and_budget_looks_finish_during_eight_gib_spill"),
            Some("8017"),
            || {
                spill_one_look_short(SPILLING_8G);
                let name = keep(8 << 30);
                promptly("concurrent mip submissions and card-memory looks", || {
                    const FRAMES: usize = 128;
                    let frame = std::sync::Barrier::new(5);
                    std::thread::scope(|scope| {
                        for worker in 0..4 {
                            let frame = &frame;
                            scope.spawn(move || {
                                for _ in 0..FRAMES {
                                    frame.wait();
                                    match worker {
                                        0 => assert!(with_mips(|_| crate::cardmem::figures().is_some())),
                                        1 => assert!(crate::cardmem::figures().is_some()),
                                        _ => drop(submission()),
                                    }
                                    frame.wait();
                                }
                            });
                        }
                        for _ in 0..FRAMES {
                            frame.wait();
                            frame.wait();
                            drop(submission());
                            assert!(!crate::cardmem::spill_state().1);
                            crate::frame::begin_next();
                        }
                    });
                });
                assert!(with_mips(|m| !m.store.by_name.contains_key(&name)));
                let next_trim = (0..64).any(|_| {
                    crate::frame::begin_next();
                    assert!(crate::cardmem::figures().is_some());
                    crate::cardmem::spill_state().1
                });
                assert!(next_trim);
                drop(submission());
                assert_eq!(crate::cardmem::spill_state(), (true, false));
            },
        );
    }

    #[test]
    fn a_sustained_spill_outside_the_handles_lock_drops_the_kept_textures() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::a_sustained_spill_outside_the_handles_lock_drops_the_kept_textures"),
            None,
            || {
                spill_one_look_short(SPILLING_16G);
                let name = keep(8 << 30);
                assert!(crate::cardmem::figures().is_some());
                assert_eq!(crate::cardmem::spill_state(), (true, true));
                assert!(with_mips(|m| m.store.by_name.contains_key(&name)));
                promptly("the spill trim", crate::cardmem::run_deferred_trims);
                assert_eq!(crate::cardmem::spill_state(), (true, false));
                assert!(with_mips(|m| !m.store.by_name.contains_key(&name) && m.store.kept.is_empty()));
            },
        );
    }

    #[test]
    fn a_stalled_submission_trims_the_kept_textures_on_a_thread_of_its_own_once_at_a_time() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::a_stalled_submission_trims_the_kept_textures_on_a_thread_of_its_own_once_at_a_time"),
            None,
            || {
                spill_one_look_short(SPILLING_16G);
                assert!(crate::cardmem::figures().is_some());
                promptly("the spill trim", crate::cardmem::run_deferred_trims);
                assert_eq!(crate::cardmem::spill_state(), (true, false));
                let name = keep(8 << 30);
                let (first, second) = with_mips(|_| (crate::cardmem::trim_spill_now(), crate::cardmem::trim_spill_now()));
                assert_eq!(first, crate::cardmem::SpillTrim::Started);
                assert_eq!(second, crate::cardmem::SpillTrim::StillRunning);
                promptly("the stalled submission's trim", || {
                    while crate::cardmem::spill_trim_running() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                });
                assert!(with_mips(|m| !m.store.by_name.contains_key(&name) && m.store.kept.is_empty()));
                assert_eq!(crate::cardmem::spill_state(), (true, false));
                assert_eq!(crate::cardmem::trim_spill_now(), crate::cardmem::SpillTrim::Started);
                promptly("the next stalled submission's trim", || {
                    while crate::cardmem::spill_trim_running() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                });
            },
        );
    }
}
