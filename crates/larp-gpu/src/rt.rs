//! Host ray-tracing structures, the only ones the title's structures are made as.
//!
//! The title builds its structures through `XboxBvhBuilder.dll` ([`crate::bvh`] hooks the
//! calls). The DLL's prebuild, build, rehydrate and copy are not called: the prebuild is
//! answered with the host device's, and each other call is recorded on the host list of the
//! title's list as host D3D12 work in its place:
//!
//! - **prebuild** ([`prebuild`]): the host's sizes of the same inputs, translated as the build
//!   translates them ([`header`], [`describe`]: levels, counts, formats, flags, which buffers
//!   are present; no buffer is read, as D3D12's prebuild reads none). Every size the title has
//!   for a structure and its scratch comes from this call, so its arena, budget and caps count
//!   the host's bytes. Inputs the layer does not build by their description (procedural, a
//!   format or layout it does not take) are answered 0, the title's own word for no
//!   structure: it allocates and builds nothing for them;
//! - **build**: a bottom level from the call's geometry descriptions (vertex and index
//!   buffers from their host copies, each geometry's 3x4 transform as the title's bytes at the
//!   call ([`Job::transforms`]); the console's packed index format 53, as 16-bit indices, and
//!   its quantised vertex format 16 decoded by passes of ours first), a top level from its
//!   instance descriptions with every prebuilt bottom level's title address replaced by its
//!   host structure's (a pass of ours; an instance naming no host structure gets mask 0 and no
//!   structure, and is counted). An update needs the structure it updates; without one it is
//!   a full build, counted. Its scratch is the range of the title's scratch buffer the call
//!   names ([`title_scratch`]);
//! - **rehydrate**: a full build from the call's geometry descriptions (the build does not
//!   read the dehydrated bytes; diagnostics builds count their leaves' opaque bits), with
//!   scratch of the layer's own (the title gives a rehydrate none);
//! - **copy**: a clone of the source's host structure, or a compaction of it (below).
//!
//! **The title's structure memory is the layer's buffers.** Every block of it the title asks
//! for (`xmem_alloc_wc_256_or_break`: its arena's block, each top level's, the cube's and the
//! quad's) is a host buffer in the structures' state (reserved, below), and the title is
//! given its card address ([`block`]); the title's own allocator hands out ranges of the
//! arena's block as offsets from that address. So a structure the title allocates is named
//! by its card address: a build's or a copy's destination is used as it is, inside the block
//! it lies in, and an update is in place. A build or copy is refused, and counted, when the host's size is
//! larger than the range the title gave it (the arena's size entry for a range it handed out,
//! the block's size for a block) or when the address is in no such range ([`range_at`]). The
//! title's free (`xmem_free_bvh`, [`freed`]) of an arena range ends the layer's record of the
//! structure there and lets the arena have it back; of a block, releases the buffer once the
//! submissions in flight have run, and every record in it ends. The title's order (the fills
//! it waits before a free, its barriers) keeps a range from being written while a list that
//! reads what was there may run, as on the console.
//!
//! **Prebuilt structures** (a rehydrate's: the console builder's output inside a drawable's
//! streamed resource) are the one kind named by a title address, an address of streamed
//! memory. Each lies in a range on 256 bytes of a buffer of the layer's that several share
//! ([`Slab`], [`Lease`]); a rehydrate at a mapped address builds into the same range when it
//! is large enough, else into a new one. One ends when the streamed memory its address lies
//! in is taken back ([`released`]), as on the console, where it is bytes of that memory; its
//! range is free again once no top level built while it was alive can name it ([`Lease`]).
//! No buffer of the layer's that holds structures has a card range that meets streamed
//! memory's address range ([`structure_buffer`]), so a name is one kind or the other.
//!
//! The layer's record of a structure ([`Structure`], [`MAP`], by its name) says what it built
//! there: its level and flags (an update and a compaction need them), where the card writes
//! its compacted size, its copy of positions, and the buffer it lies in (held by the lists that
//! use it). Lifetime: a buffer is released only when the title frees it (a block) or its last
//! range goes (a slab), and no top level built from it and no list that used it (until that
//! list is reset) holds it. A top level holds the buffers its bottom levels lie in ([`Holds`]):
//! the arena's block and the slabs.
//!
//! Translated programs that query a structure view (`larp_shader::emit::sites`) are bound
//! the host top level of the view's address ([`structure`]), or an empty top level of ours
//! when none was built there (on AMD and Intel they are dropped until it is, [`drops_unbuilt`]).
//!
//! The title's compacted-size asks are answered from the host structure's own post-build
//! information (emitted into a layer buffer at the build, copied into the title's destination
//! on the same list, which the layer puts back into title memory after the submission), and a
//! compaction copy compacts the host structure to the size in that layer buffer. Without host
//! ray tracing ([`ready`]: no hooks, or a device below tier 1.1) the calls make nothing, the
//! prebuild is the console library's own and the title's memory functions run as they were
//! ([`crate::bvh`]).
//!
//! Each host bottom level also has a copy of its triangles' positions in one pool buffer
//! ([`Range`]), written by a pass of ours ([`TRIANGLES`]) from the inputs its build reads, and
//! each host top level an array of one dword an instance: the pool offset of the copy of the
//! bottom level the instance names, or [`NONE`]. A replacement shader that declares them
//! (`shader_replace`, `positions` in its `.views`) reads both through root UAVs
//! ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
//!
//! **Memory where it is used.** The blocks of the title's structure memory and the positions'
//! pool are named by addresses that must not change, and are used in a small part of their
//! size: each is a reserved buffer whose memory is mapped chunk by chunk where it is used
//! (`crate::sparse`), made whole where that cannot be. What names bytes of one holds the span
//! of those bytes for as long as it does, so a chunk is not unmapped under it: a structure's
//! record ([`Structure`]), the top levels built over it ([`Holds`]), every list that builds into
//! it, copies from or into it, or binds a top level (the list's holds, until its reset), and a
//! view-heap slot that shows a top level ([`Shown`]); a range of the pool, which its holders
//! hold ([`Range`]). A list recorded before a fill's builds and run behind them traces
//! structures it holds no span of ([`structure`] binds the record of the build before): such a
//! list is of the frame of that fill, and the title gives a structure's memory back two fills
//! after its last request at the earliest,
//! so by then it has been submitted, and an unmapping goes behind everything
//! submitted. A chunk mapped again holds anything: every taker writes its bytes before anything
//! reads them (a build, a structure copy, the passes that write a copy of positions or an
//! instance array).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

use crate::askwhy::{Ask, Who};
use crate::host::{HostList, QueueFence, host, transition};
use crate::sparse::{Class, Span, Sparse};

pub(crate) mod async_blas;
mod opt;
mod ptlas;
mod scratch;

pub(crate) fn log_shutdown_stats() {
    ptlas::log_shutdown();
    async_blas::log_shutdown();
}

/// The pool's size, `LARP_RT_POSITIONS_MB` (MiB, 1 to 4095: a pool offset is a dword),
/// default [`POOL_MB`]. The triangles alive are not known before a run counts them; the report
/// says the pool's most used.
fn pool_bytes() -> u64 {
    let mb = std::env::var("LARP_RT_POSITIONS_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or(POOL_MB);
    mb << 20
}

/// [`pool_bytes`] by default. Not measured: the triangles alive (a copy is 36 bytes a
/// triangle). Host structures were 144.1 MB in one run and 229.4 MB in another.
const POOL_MB: u64 = 512;

/// The pool's chunk where it is a reserved buffer ([`Sparse`]): its ranges are taken first fit
/// ([`Runs`]), so what is in use lies low, and a chunk of several tiles is mapped in one go.
const POOL_CHUNK: u64 = 1 << 20;

/// A chunk of a block of the title's structure memory where it is a reserved buffer: one tile
/// (where the title's allocators put a structure in a block was not read).
const BLOCK_CHUNK: u64 = 64 << 10;

/// The root UAV `u<SLOT_POOL> space1` of a replacement that declares positions: the pool
/// ([`Range`]), read only.
pub(crate) const SLOT_POOL: u8 = 254;
/// The root UAV `u<SLOT_INSTANCES + k> space1`: the instance array of the top level bound at
/// `t<SLOT_RTAS + k>` (in the pool, read only), beside the structure view `k`.
pub(crate) const SLOT_INSTANCES: u8 = larp_shader::emit::sites::SLOT_RTAS;

/// The structure view whose instance array root UAV `slot` is.
pub(crate) fn ptlas_invalidate_shadow_upload(
    guest_from: u64,
    guest_to: u64,
    gpu_from: u64,
    gpu_to: u64,
) -> u64 {
    ptlas::invalidate_shadow_upload(guest_from, guest_to, gpu_from, gpu_to)
}

pub(crate) fn instances_view(slot: u8) -> Option<usize> {
    let k = slot.checked_sub(SLOT_INSTANCES)?;
    (k < larp_shader::emit::sites::RTAS_VIEWS).then_some(usize::from(k))
}

/// Whether root UAV `slot` is one of the positions' ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
pub(crate) fn is_positions_slot(slot: u8) -> bool {
    slot == SLOT_POOL || instances_view(slot).is_some()
}

/// An instance array's dword for an instance whose bottom level has no copy.
const NONE: u32 = u32::MAX;

/// What the host side needs, made once: the device's ray-tracing interface, our passes,
/// the empty top level and the counters' buffer.
struct Ready {
    device: ID3D12Device5,
    decode: Pass,
    refusals: DecodeRefusals,
    positions: Pass,
    /// The empty top level (built and run before anything could bind it),
    /// and its cached GPU virtual address.
    empty: ID3D12Resource,
    empty_gpu: u64,
    /// Persistent TLAS (`LARP_PTLAS=1`) layer-owned inert stand-in BLAS (`None` when off).
    ptlas_inert_blas: Option<(ID3D12Resource, u64)>,
    /// The sites' counters (`larp_shader::emit::sites::RT_COUNTS` dwords), then the
    /// instance misses: written by shaders, read here, plus its cached GPU address.
    counts: ID3D12Resource,
    counts_gpu: u64,
    #[cfg(feature = "diagnostics")]
    counts_data: usize,
    copies: Copies,
}

/// The positions' pool and passes.
struct Copies {
    /// The pool, held for the process's life (the passes and binds use `gpu`): a reserved
    /// buffer mapped where its ranges lie ([`Range`]), or one made whole.
    _pool: ID3D12Resource,
    gpu: u64,
    /// Our pass that writes a bottom level's copy ([`TRIANGLES`]).
    triangles: Pass,
    /// Coalesced fast-path [`TRIANGLES_F32_I16_NOTF`] sharing `triangles.root`.
    triangles_fast: Option<Pass>,
    /// Our pass that copies a range of the pool to another ([`COPY`]).
    copy: Pass,
    /// [`INSTANCES`], which also writes the instance array.
    instances: Pass,
    /// [`ptlas::INSTANCES_PTLAS`], compiled only when `LARP_PTLAS=1`.
    instances_ptlas: Option<Pass>,
}

impl Ready {
    /// Returns the PTLAS instance-translation pass and its non-null inert stand-in BLAS GPU VA
    /// when `LARP_PTLAS=1` is enabled and both initialized cleanly.
    #[inline]
    fn ptlas_instances_pass(&self) -> Option<(&Pass, &ID3D12Resource, u64)> {
        if !ptlas::enabled() {
            return None;
        }
        let pass = self.copies.instances_ptlas.as_ref()?;
        let (res, gpu) = self.ptlas_inert_blas.as_ref()?;
        ptlas::can_activate(true, Some(*gpu)).then_some((pass, res, *gpu))
    }
}

// SAFETY: D3D12 objects are free-threaded; `counts_data` is a persistent mapping only read.
unsafe impl Send for Ready {}
// SAFETY: as above.
unsafe impl Sync for Ready {}

static READY: OnceLock<Option<Ready>> = OnceLock::new();

/// [`Ready`], made at the first ask (from a builder hook, the prebuild's or the structure
/// memory's detour: no lock of the layer is held there, and making it runs a list of ours);
/// `None` without the builder's hooks or below ray-tracing tier 1.1.
fn ready() -> Option<&'static Ready> {
    if !crate::bvh::hooked() {
        return None;
    }
    READY
        .get_or_init(|| {
            let r = make_ready();
            if r.is_none() && larp_shader::emit::sites::rays_miss() {
                tracing::warn!(
                    "host ray tracing: off, every ray of the title's misses (LARP_RT_MISS); its indirect light is \
                     estimated from the picture (LARP_AMBIENT)"
                );
            } else if r.is_none() {
                tracing::warn!(
                    "host ray tracing: off, the title's build, rehydrate and copy calls make no structures, and the \
                     dispatches of the programs translated with host queries are dropped"
                );
            }
            r
        })
        .as_ref()
}

/// Whether the title's rays can find anything (`crate::ambient`): the host traces them, or walks
/// were asked for in place of misses (`LARP_RT_MISS=0`).
pub(crate) fn rays_found() -> bool {
    !larp_shader::emit::sites::rays_miss()
}

/// [`Ready`] if it is made, without making it.
fn made() -> Option<&'static Ready> {
    READY.get().and_then(Option::as_ref)
}

fn make_ready() -> Option<Ready> {
    crate::nvapi::qualify_rt_positions();
    let _zone = larp_tracy::zone!("ray tracing: set-up");
    let host = host()?;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    let tier = if asked.is_ok() { options.RaytracingTier.0 } else { 0 };
    TIER.store(tier as u64, Ordering::Relaxed);
    tracing::info!(tier = format_args!("{}.{}", tier / 10, tier % 10), "host ray tracing: the device's ray-tracing tier");
    if tier < D3D12_RAYTRACING_TIER_1_1.0 {
        tracing::warn!("host ray tracing: needs tier 1.1 (inline ray queries, the tier-1.1 vertex formats)");
        return None;
    }
    if larp_shader::emit::sites::rays_miss() {
        tracing::warn!("host ray tracing: not used, as on a card without it (LARP_SOFTWARE_RT)");
        return None;
    }
    let device = host.device.cast::<ID3D12Device5>().ok()?;
    let decode = pass(&host.device, "packed indices", DECODE, &DECODE_ROOT)?;
    let positions = pass(&host.device, "quantised positions", POSITIONS, &POSITIONS_ROOT)?;
    let refusals = DecodeRefusals::new(host)?;
    let size = pool_bytes();
    let Some(copies) = make_copies(&host.device, size) else {
        tracing::warn!(
            mb = size >> 20,
            "host ray tracing: the positions' pool or passes could not be made (its size: LARP_RT_POSITIONS_MB)"
        );
        return None;
    };
    tracing::info!(mb = size >> 20, "host ray tracing: on, the triangles' positions are copied into a pool");
    #[cfg(feature = "diagnostics")]
    let (counts, counts_data) = match counts_heap_for(true) {
        CountsHeap::CpuShared => {
            let (counts, data) = host.shared_buffer(crate::hostmem::Pool::RayTracing, COUNTS_BYTES)?;
            // SAFETY: the mapping of a buffer of that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, COUNTS_BYTES as usize) };
            (counts, data as usize)
        }
        CountsHeap::DeviceLocal => unreachable!(),
    };
    #[cfg(not(feature = "diagnostics"))]
    let counts = match counts_heap_for(false) {
        CountsHeap::DeviceLocal => host.uav_buffer(crate::hostmem::Pool::RayTracing, COUNTS_BYTES)?,
        CountsHeap::CpuShared => unreachable!(),
    };
    crate::host::name(&counts, || "host ray tracing counts".into());
    let empty = make_empty(host, &device)?;
    let ptlas_inert_blas = if ptlas::enabled() {
        let built = ptlas::build_inert_blas(host, &device);
        if built.is_none() {
            tracing::warn!("host ray tracing: failed to build PTLAS inert stand-in BLAS; LARP_PTLAS will fail closed");
        }
        built
    } else {
        None
    };
    // SAFETY: live buffers owned by `Ready` for the process lifetime.
    let empty_gpu = unsafe { empty.GetGPUVirtualAddress() };
    let counts_gpu = unsafe { counts.GetGPUVirtualAddress() };
    Some(Ready {
        device,
        decode,
        refusals,
        positions,
        empty,
        empty_gpu,
        ptlas_inert_blas,
        counts,
        counts_gpu,
        #[cfg(feature = "diagnostics")]
        counts_data,
        copies,
    })
}

/// The pool (in unordered access for good: it is written on some lists and read on others,
/// on both queues, and no list knows at its recording what state another left it in; a buffer
/// is promoted to it from the common state at its first use in a list) and its passes. The
/// pool is a reserved buffer ([`Sparse`], chunks of [`POOL_CHUNK`]): a run uses what its
/// triangles need of it, and its offsets stay where they are. Where one cannot be made it is
/// made whole.
fn make_copies(device: &ID3D12Device, size: u64) -> Option<Copies> {
    let triangles = pass(device, "triangle positions", TRIANGLES, &TRIANGLES_ROOT)?;
    let triangles_fast = pass_with_root(device, "triangle positions (fast)", TRIANGLES_F32_I16_NOTF, &triangles.root);
    let copy = pass(device, "copies of positions", COPY, &COPY_ROOT)?;
    let instances = pass(device, "instances with their copies", INSTANCES, &INSTANCES_ROOT)?;
    let instances_ptlas = if ptlas::enabled() {
        let compiled = pass(device, "PTLAS instances with inert stand-in", ptlas::INSTANCES_PTLAS, &INSTANCES_PTLAS_ROOT);
        if compiled.is_none() {
            tracing::warn!("host ray tracing: failed to compile INSTANCES_PTLAS pass; LARP_PTLAS will fail closed");
        }
        compiled
    } else {
        None
    };
    const WHAT: &str = "ray tracing positions' pool";
    let sparse = Sparse::new(size, POOL_CHUNK, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, Class::Positions);
    let pool = match &sparse {
        Some(s) => {
            crate::host::note_buffer(WHAT, s.resource(), size);
            s.resource().clone()
        }
        None => {
            crate::sparse::whole(Class::Positions);
            buffer(size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, WHAT)?
        }
    };
    crate::host::name(&pool, || "host ray tracing: the positions' pool".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { pool.GetGPUVirtualAddress() };
    *ranges() = Some(Pool::new(size, sparse));
    Some(Copies { _pool: pool, gpu, triangles, triangles_fast, copy, instances, instances_ptlas })
}

/// The first dwords of the counts buffer: the sites' counters, the instance misses, then the
/// samples of the committed hits (`larp_shader::emit::sites::SAMPLES_AT`).
const COUNT_DWORDS: u32 = larp_shader::emit::sites::SAMPLES_AT + larp_shader::emit::sites::SAMPLES;

/// The counts buffer has [`POSITION_COUNTS`] dwords from here: what a
/// replacement that reads positions counts (`shaders/replace/README.md`, "Ray tracing"): per
/// block b (0 to 3) at 3b lanes at the block's position test, lanes with positions, normals of
/// length 0; at 12 lanes at the facing test, lanes passing it. The replacement writes them at
/// byte 4 x this (34000), which its sources state (`RT_COUNTS_AT`); the dwords between
/// [`COUNT_DWORDS`] and it are unused.
pub(crate) const POSITION_COUNTS_AT: u32 = 34000 / 4;
const POSITION_COUNTS: u32 = 16;
const _: () = assert!(COUNT_DWORDS <= POSITION_COUNTS_AT);

/// Dwords of the counts buffer.
const COUNTS_DWORDS: u32 = POSITION_COUNTS_AT + POSITION_COUNTS;

/// Byte size of the counts buffer (`u252`).
const COUNTS_BYTES: u64 = (COUNTS_DWORDS as u64) * 4;

/// Heap selection for `Ready::counts` (`u252`).
///
/// Only `diagnostics` builds read `counts_data` on the CPU. Release builds bind
/// `counts` exclusively as a GPU root UAV, so allocating it in device-local
/// `DEFAULT` VRAM avoids PCIe L0 atomic serialization on RT `InterlockedAdd`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CountsHeap {
    DeviceLocal,
    CpuShared,
}

const fn counts_heap_for(diagnostics: bool) -> CountsHeap {
    if diagnostics {
        CountsHeap::CpuShared
    } else {
        CountsHeap::DeviceLocal
    }
}

// ---- the pool ----

/// A range of the pool: a bottom level's copy of its triangles' positions, or a top level's
/// instance array. Its bytes go back to the pool when the last holder lets it go: the host
/// structure it belongs to, the top levels built while it was alive, and each list that wrote
/// or bound it (until that list is reset), as for a structure's buffer. Those are every list
/// that names its bytes (a pass that writes it, a copy from or into it, a bind of the top level
/// whose array it is or whose instances' copies it holds), so the range holds the span of its
/// bytes in a reserved pool ([`Span`]): they are mapped while it lives. A pass writes a copy or
/// an array before anything reads it, so a chunk mapped anew holds nothing that is read.
///
/// A copy: dword 0 the geometries G, dwords 1 to G the first triangle of each geometry, dword
/// G + 1 the triangles; from byte 4 (G + 2) 36 bytes a triangle, its three vertices' float3 in
/// the order of its indices, after the geometry's Transform3x4 (the bottom level's space). An
/// array: one dword an instance, in the top level's instance order: the pool offset of the
/// copy of the bottom level the instance names, or [`NONE`].
pub(crate) struct Range {
    at: u64,
    len: u64,
    /// A copy's triangles; 0 for an array.
    triangles: u64,
    array: bool,
    /// Its bytes' memory in a reserved pool ([`allocate`]); `None` in a whole one.
    span: Option<Span>,
    /// Number of live [`Structure`] owners currently referencing this range.
    /// Separates actual multi-structure sharing (COW after [`copied`]) from
    /// read-only keep-alive `Arc<Range>` clones in [`Live`], TLASes, and lists.
    owners: AtomicUsize,
}

/// Exclusive/shared ownership handle of a [`Range`] stored in [`Structure::range`].
pub(super) struct RangeOwner(Arc<Range>);

impl Clone for RangeOwner {
    fn clone(&self) -> Self {
        self.share()
    }
}

impl RangeOwner {
    fn new(range: Arc<Range>) -> Self {
        range.owners.fetch_add(1, Ordering::AcqRel);
        Self(range)
    }

    fn share(&self) -> Self {
        Self::new(self.0.clone())
    }

    pub(super) fn arc(&self) -> Arc<Range> {
        self.0.clone()
    }

    fn as_ptr(&self) -> *const Range {
        Arc::as_ptr(&self.0)
    }

    fn is_exclusive(&self) -> bool {
        self.0.owners.load(Ordering::Acquire) == 1
    }
}

impl std::ops::Deref for RangeOwner {
    type Target = Range;

    fn deref(&self) -> &Range {
        &self.0
    }
}

impl Drop for RangeOwner {
    fn drop(&mut self) {
        self.0.owners.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(p) = ranges().as_mut() {
            p.give(self);
        }
    }
}

/// Free runs of a range of bytes, taken first fit: offset to length, none touching another. The
/// positions' pool ([`Pool`]) and each buffer of the prebuilt structures ([`Slab`]) are one.
struct Runs {
    free: BTreeMap<u64, u64>,
    /// All runs strictly before `resume` are at most `prefix_max` bytes.
    resume: u64,
    prefix_max: u64,
}

impl Runs {
    /// `len` bytes, all free.
    fn new(len: u64) -> Runs {
        Runs { free: BTreeMap::from([(0, len)]), resume: 0, prefix_max: 0 }
    }

    /// The first free run of `len` bytes.
    fn take(&mut self, len: u64) -> Option<u64> {
        if self.free.len() <= 1 {
            self.resume = 0;
            self.prefix_max = 0;
            let entry = self.free.first_entry()?;
            let (&at, &free) = (entry.key(), entry.get());
            if free < len {
                return None;
            }
            if len != 0 || free == 0 {
                entry.remove();
                if free > len {
                    self.free.insert(at + len, free - len);
                }
            }
            return Some(at);
        }

        if len <= self.prefix_max {
            self.resume = 0;
            self.prefix_max = 0;
        }
        let (&at, &free) = self.free.range(self.resume..).find(|&(&at, &free)| {
            if free >= len {
                return true;
            }
            self.resume = at.saturating_add(1);
            self.prefix_max = self.prefix_max.max(free);
            false
        })?;
        self.resume = at;
        self.free.remove(&at);
        if free > len {
            self.free.insert(at + len, free - len);
        }
        Some(at)
    }

    /// `len` bytes at `at` free again, joined with the free runs beside them.
    fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.free.range(..at).next_back()
            && before + l == at
        {
            self.free.remove(&before);
            from = before;
            n += l;
        }
        if let Some(l) = self.free.remove(&(at + len)) {
            n += l;
        }
        // A coalesce can grow a skipped run from its old start, which can be
        // earlier than the returned allocation. Keep the bound on the prefix
        // that we can still skip.
        if from < self.resume && n > self.prefix_max {
            self.resume = from;
        }
        self.free.insert(from, n);
    }
}

/// The pool's ranges: free ones by offset, and what is in use (for the report).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Pool {
    size: u64,
    /// The pool's buffer where it is reserved.
    sparse: Option<Arc<Sparse>>,
    free: Runs,
    used: u64,
    most: u64,
    copies: u64,
    copy_bytes: u64,
    triangles: u64,
    arrays: u64,
    array_bytes: u64,
}

impl Pool {
    fn new(size: u64, sparse: Option<Arc<Sparse>>) -> Pool {
        Pool {
            size,
            sparse,
            free: Runs::new(size),
            used: 0,
            most: 0,
            copies: 0,
            copy_bytes: 0,
            triangles: 0,
            arrays: 0,
            array_bytes: 0,
        }
    }

    /// The first free range of `len` bytes (a multiple of 16).
    fn take(&mut self, len: u64, triangles: u64, array: bool) -> Option<Range> {
        let at = self.free.take(len)?;
        self.used += len;
        self.most = self.most.max(self.used);
        if array {
            self.arrays += 1;
            self.array_bytes += len;
        } else {
            self.copies += 1;
            self.copy_bytes += len;
            self.triangles += triangles;
        }
        Some(Range { at, len, triangles, array, span: None, owners: AtomicUsize::new(0) })
    }

    /// `r`'s bytes free again, joined with the free ranges beside them.
    fn give(&mut self, r: &Range) {
        self.free.give(r.at, r.len);
        self.used -= r.len;
        if r.array {
            self.arrays -= 1;
            self.array_bytes -= r.len;
        } else {
            self.copies -= 1;
            self.copy_bytes -= r.len;
            self.triangles -= r.triangles;
        }
    }
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// The pool's ranges (taken inside [`map`]'s lock where both are held, never the reverse; the
/// reserved pool's lock, `crate::sparse`, is taken after this one, never before).
fn ranges() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A range of `len` bytes (on 16), or `None` when the pool has no room. In a reserved pool the
/// range takes the span of its bytes now (memory for its chunks that have none): where no heap
/// memory can be had it is refused as with no room.
fn allocate(len: u64, triangles: u64, array: bool) -> Option<Arc<Range>> {
    let len = len.max(16).next_multiple_of(16);
    let (taken, sparse) = {
        let mut p = ranges();
        let p = p.as_mut()?;
        (p.take(len, triangles, array), p.sparse.clone())
    };
    // (a range refused here drops, outside the pool's lock, and gives its bytes back)
    let r = taken.and_then(|mut r| {
        if let Some(s) = &sparse {
            r.span = Some(s.span(r.at, r.len)?);
        }
        Some(Arc::new(r))
    });
    if r.is_none() {
        POS[if array { X_ARRAYS_REFUSED } else { X_REFUSED }].fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// The triangles of a geometry as the host builds it (D3D12's primitive indices run below it).
fn triangles_of(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: triangle descriptions (`geometry` makes only those).
    let t = unsafe { d.Anonymous.Triangles };
    if t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0 {
        0
    } else if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
        t.VertexCount / 3
    } else {
        t.IndexCount / 3
    }
}

/// The bytes of a copy of `geometries`, with their triangles.
fn copy_len(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (u64, u64) {
    let triangles: u64 = geometries.iter().map(|g| u64::from(triangles_of(g))).sum();
    (4 * (geometries.len() as u64 + 2) + 36 * triangles, triangles)
}

/// Positions' counts ([`POS`]): copies written (and of them in their own range again), their
/// triangles, copies refused (no room), copies of a copy, instance arrays written, arrays
/// refused (no room: the top level gets no host structure), and (diagnostics builds, counted
/// on the CPU from the instance descriptions the call read) instances whose bottom level has a
/// copy and instances whose bottom level has a host structure without one.
const X_WRITTEN: usize = 0;
const X_IN_PLACE: usize = 1;
const X_TRIANGLES: usize = 2;
const X_REFUSED: usize = 3;
const X_COPIED: usize = 4;
const X_ARRAYS: usize = 5;
const X_ARRAYS_REFUSED: usize = 6;
#[cfg(feature = "diagnostics")]
const X_WITH: usize = 7;
#[cfg(feature = "diagnostics")]
const X_WITHOUT: usize = 8;
/// Instance arrays made anew at another place for a top level that had one ([`instance_array`]).
const X_ARRAYS_MOVED: usize = 9;
static POS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The empty top level, built on a list of ours and run now.
fn make_empty(host: &'static crate::host::Host, device: &ID3D12Device5) -> Option<ID3D12Resource> {
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs, no descriptions.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let structure = buffer(
        info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        "ray tracing structure",
    )?;
    let scratch =
        buffer(info.ScratchDataSizeInBytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing scratch")?;
    crate::host::name(&structure, || "host ray tracing: the empty top level".into());
    let list = host.new_list().ok()?;
    let l4 = list.list().cast::<ID3D12GraphicsCommandList4>().ok()?;
    list.mark_work();
    // SAFETY: an open list of ours and live buffers.
    unsafe {
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: structure.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        l4.BuildRaytracingAccelerationStructure(&desc, None);
    }
    list.keep(&scratch);
    list.close();
    host.execute(&[&list]);
    Some(structure)
}

/// A device-local buffer that shaders may write, starting in `state`; `what` it is for, as
/// `crate::host::note_buffer` logs it. Counted as ray tracing's (`crate::hostmem`): every
/// caller is.
#[track_caller]
fn buffer(size: u64, state: D3D12_RESOURCE_STATES, what: &'static str) -> Option<ID3D12Resource> {
    buffer_in(size, state, what, crate::heaps::Kind::Card)
}

fn buffer_in(size: u64, state: D3D12_RESOURCE_STATES, what: &'static str, kind: crate::heaps::Kind) -> Option<ID3D12Resource> {
    let host = host()?;
    // A piece of a heap of ours (`crate::heaps`): a build writes its
    // structure and uses its scratch as it likes, and the decoded inputs and
    // instance arrays are written before the build reads them.
    if let Some(made) = crate::heaps::buffer(
        &host.device,
        kind,
        crate::hostmem::Pool::RayTracing,
        size.max(256).next_multiple_of(256),
        state,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        crate::host::note_buffer(what, &made, size);
        return Some(made);
    }
    crate::made::at(what, size);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256).next_multiple_of(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer.
    let r = unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
    };
    match r {
        Ok(()) => made.inspect(|b| {
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, b);
            // Match `heaps::Kind::Card*` priority so large committed RT buffers
            // (BLAS/TLAS/scratch/positions fallback) do not spill to shared RAM
            // ahead of cold streamed textures under VRAM pressure (#87).
            crate::residency::set_resource(&host.device, b, crate::residency::Priority::Critical);
            crate::host::note_buffer(what, b, size);
        }),
        Err(e) => {
            C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, size, "host ray tracing: no buffer");
            None
        }
    }
}

/// Reusable transient UAV buffer pooled across RT recording calls (`LARP_RT_TRANSIENT_POOL`).
/// Returned to its spare pool on drop (after the GPU list holding it resets).
struct PooledUav {
    resource: Option<ID3D12Resource>,
    gpu: u64,
    cap: u64,
    srv_decay: bool,
    poolable: bool,
}
// SAFETY: D3D12 resources are free-threaded; returned to pool only after GPU completion.
unsafe impl Send for PooledUav {}
// SAFETY: as above.
unsafe impl Sync for PooledUav {}

impl PooledUav {
    #[inline]
    fn resource(&self) -> &ID3D12Resource {
        self.resource.as_ref().expect("PooledUav live until drop")
    }
}

struct SpareUav {
    resource: ID3D12Resource,
    gpu: u64,
    cap: u64,
}
// SAFETY: D3D12 resources are free-threaded; spare buffers are idle.
unsafe impl Send for SpareUav {}

const TRANSIENT_SPARES_MAX: usize = 32;
const TRANSIENT_SPARES_MAX_BYTES: u64 = 64 << 20;
static TRANSIENT_SRV_SPARES: Mutex<(Vec<SpareUav>, u64)> = Mutex::new((Vec::new(), 0));
static TRANSIENT_UAV_SPARES: Mutex<(Vec<SpareUav>, u64)> = Mutex::new((Vec::new(), 0));

impl Drop for PooledUav {
    fn drop(&mut self) {
        let Some(resource) = self.resource.take() else { return };
        if !self.poolable {
            drop(resource);
            return;
        }
        let pool = if self.srv_decay { &TRANSIENT_SRV_SPARES } else { &TRANSIENT_UAV_SPARES };
        let excess = {
            let mut g = pool.lock().unwrap_or_else(|e| e.into_inner());
            if g.0.len() < TRANSIENT_SPARES_MAX && g.1.saturating_add(self.cap) <= TRANSIENT_SPARES_MAX_BYTES {
                g.1 += self.cap;
                g.0.push(SpareUav { resource, gpu: self.gpu, cap: self.cap });
                None
            } else {
                Some(resource)
            }
        };
        drop(excess);
    }
}

/// Acquires a transient GPU buffer for RT instances, decoded inputs (`srv_decay = true`,
/// transitions `UAV -> NON_PIXEL_SHADER_RESOURCE` and decays to `COMMON` after execute),
/// or build scratch (`srv_decay = false`, remains `UNORDERED_ACCESS`).
fn take_transient_uav(size: u64, srv_decay: bool, what: &'static str) -> Option<PooledUav> {
    let need = size.max(256).next_multiple_of(256);
    if !crate::perf_flags::rt_transient_pool() {
        let res = buffer(need, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, what)?;
        // SAFETY: live buffer.
        let gpu = unsafe { res.GetGPUVirtualAddress() };
        return Some(PooledUav { resource: Some(res), gpu, cap: need, srv_decay, poolable: false });
    }
    let max_cap = need.saturating_mul(4).max(256 << 10);
    let pool = if srv_decay { &TRANSIENT_SRV_SPARES } else { &TRANSIENT_UAV_SPARES };
    let reused = {
        let mut g = pool.lock().unwrap_or_else(|e| e.into_inner());
        let idx = g
            .0
            .iter()
            .enumerate()
            .filter(|(_, s)| s.cap >= need && s.cap <= max_cap)
            .min_by_key(|(_, s)| s.cap)
            .map(|(i, _)| i);
        idx.map(|i| {
            let s = g.0.swap_remove(i);
            g.1 = g.1.saturating_sub(s.cap);
            s
        })
    };
    if let Some(s) = reused {
        return Some(PooledUav { resource: Some(s.resource), gpu: s.gpu, cap: s.cap, srv_decay, poolable: true });
    }
    let poolable = need <= (32 << 20);
    let cap = if poolable { need.next_power_of_two().max(64 << 10) } else { need };
    let initial = if srv_decay { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
    let res = buffer(cap, initial, what)?;
    // SAFETY: live buffer.
    let gpu = unsafe { res.GetGPUVirtualAddress() };
    Some(PooledUav { resource: Some(res), gpu, cap, srv_decay, poolable })
}

// ---- counts ----

static TIER: AtomicU64 = AtomicU64::new(0);

const C_BUILDS: usize = 0;
const C_UPDATES: usize = 1;
const C_REHYDRATES: usize = 2;
const C_COPIES: usize = 3;
const C_UPDATE_WITHOUT: usize = 4;
const C_TOPS: usize = 5;
const C_FREED: usize = 6;
const C_FREED_OTHER: usize = 7;
const C_COPY_WITHOUT: usize = 8;
const C_NO_MEMORY: usize = 9;
const C_NO_LIST: usize = 10;
const C_IN_PLACE: usize = 11;
const C_DECODED: usize = 12;
/// Geometries of vertex format 16 decoded, and their vertices.
const C_POSITIONS: usize = 13;
const C_POSITION_VERTICES: usize = 14;
/// The title's build, rehydrate and copy calls.
const C_CALL_BUILDS: usize = 15;
const C_CALL_REHYDRATES: usize = 16;
const C_CALL_COPIES: usize = 17;
/// Copies in the compacting mode made as host compactions, and their bytes before
/// and after; such copies made as clones because the source was built without
/// ALLOW_COMPACTION, or because its compacted size was not read back yet; copies of a mode
/// other than clone and compact (made as clones).
const C_COMPACTED: usize = 18;
const C_COMPACTED_FROM: usize = 19;
const C_COMPACTED_TO: usize = 20;
const C_COMPACT_UNFLAGGED: usize = 21;
const C_COMPACT_UNREAD: usize = 22;
const C_COPY_OTHER_MODE: usize = 23;
/// The title's post-build asks for a compacted size, the ones given (copied into
/// its destination), the ones of a structure built without ALLOW_COMPACTION, the ones whose
/// destination has no copy the title reads back (none, the GPU's own memory, a buffer
/// object's upload); asks of another info type.
const C_POST_ASKED: usize = 24;
const C_POST_GIVEN: usize = 25;
const C_POST_UNFLAGGED: usize = 26;
const C_POST_NO_COPY: usize = 27;
const C_POST_OTHER_TYPE: usize = 28;
/// Compacted-size asks of a structure built with ALLOW_COMPACTION whose call's
/// post-build buffer could not be made.
const C_POST_NO_BUFFER: usize = 29;
/// Geometry transforms put in lists' upload memory at the title's call ([`place_transforms`]).
const C_TRANSFORMS: usize = 30;
/// The title's prebuilds answered with the host's sizes, of a bottom level and of a top level;
/// answered by the console library (no host ray tracing); given a stream description.
const C_PREBUILD_BOTTOM: usize = 31;
const C_PREBUILD_TOP: usize = 32;
const C_PREBUILD_NO_HOST: usize = 33;
const C_PREBUILD_STREAM: usize = 34;
/// Structures ended with the streamed memory their title address lies in ([`released`]), and
/// of them those that lay in no [`Slab`] (made by no rehydrate: none is expected there);
/// rehydrates at an address where a structure stands ([`rehydrated`]); instances of a top-level
/// build naming a structure ended with its memory (diagnostics builds, [`count_instances`]);
/// [`Slab`]s made and released.
const C_ENDED_WITH_MEMORY: usize = 35;
const C_ENDED_UNLEASED: usize = 36;
const C_REHYDRATE_OVER: usize = 37;
#[cfg(feature = "diagnostics")]
const C_NAMED_ENDED: usize = 38;
const C_SLABS_MADE: usize = 39;
const C_SLABS_RELEASED: usize = 40;
/// The title's structure memory ([`block`], [`freed`]): blocks made as host buffers,
/// released at the title's free, made by the title's own function (no buffer could be made);
/// builds and copies refused because the host's size is larger than the range the title gave
/// them, and because their address is in no range the title handed out of a block of ours;
/// frees of an address that is neither a range the arena handed out nor a block; buffers kept
/// aside for meeting streamed memory's range.
const C_BLOCKS_MADE: usize = 41;
const C_BLOCKS_RELEASED: usize = 42;
const C_BLOCKS_TITLE: usize = 43;
const C_LARGER: usize = 44;
const C_UNPLACED: usize = 45;
const C_FREED_NEITHER: usize = 46;
const C_ASIDE: usize = 47;
/// Builds refused for their scratch ([`title_scratch`]): the description names none, the
/// address is in no memory the card owns, the range is smaller than the host's need, the host
/// address is not on 256 bytes.
const C_SCRATCH_NONE: usize = 48;
const C_SCRATCH_NOT_OWNED: usize = 49;
const C_SCRATCH_SHORT: usize = 50;
const C_SCRATCH_UNALIGNED: usize = 51;
/// Updates of a structure whose update before left another compacted size than its full
/// build's ([`Structure::resized`]).
const C_UPDATE_RESIZED: usize = 52;
/// Builds with `ALLOW_COMPACTION`.
const C_POST_COMPACTABLE: usize = 53;
/// Updates given no compacted size: their structure is not compacted again and the title asks
/// none ([`takes_size`]).
const C_UPDATE_UNSIZED: usize = 54;
/// Refusals of a build by [`Refusal`], from here; then prebuilds answered 0, by [`Refusal`],
/// from [`C_PREBUILD_ZERO`].
const C_REFUSED: usize = 55;
/// Structure buffers made before streamed memory's range was reserved that meet it
/// ([`window_opened`]; a total, not a count since the last report).
static MET_AT_OPEN: AtomicU64 = AtomicU64::new(0);
const C_PREBUILD_ZERO: usize = C_REFUSED + Refusal::ALL.len();
static C: [AtomicU64; C_PREBUILD_ZERO + Refusal::ALL.len()] = [const { AtomicU64::new(0) }; C_PREBUILD_ZERO + Refusal::ALL.len()];

const DRIVING: [usize; 7] = [
    C_BUILDS, C_UPDATES, C_REHYDRATES, C_COMPACTED, C_SLABS_MADE, C_DECODED, C_COMPACT_UNFLAGGED,
];
static REPORTED: [AtomicU64; DRIVING.len()] = [const { AtomicU64::new(0) }; DRIVING.len()];
static REPORTING: Mutex<()> = Mutex::new(());

/// Lock-free cumulative RT compaction count for per-present flight-recorder deltas
/// (avoids acquiring `REPORTING` mutex on the present hot path).
#[inline]
pub(crate) fn compacted_count() -> u64 {
    C[DRIVING[3]].load(Ordering::Relaxed) + REPORTED[3].load(Ordering::Relaxed)
}

pub(crate) fn driving_counts() -> [u64; 9] {
    let [answered, missed, evicted] = opt::memo_counts();
    let reporting = REPORTING.lock().unwrap_or_else(|e| e.into_inner());
    let [builds, updates, rehydrates, compacted, slabs, decoded] =
        std::array::from_fn(|k| C[DRIVING[k]].load(Ordering::Relaxed) + REPORTED[k].load(Ordering::Relaxed));
    drop(reporting);
    [builds, updates, rehydrates, compacted, slabs, decoded, answered, missed, evicted]
}

/// Per program of the site table (`larp_shader::emit::sites::program`): its structure
/// views bound to a host top level, to the empty one, its dispatches dropped before the host
/// side was ready, and its dispatches bound with its walks.
const P_BOUND_HOST: usize = 0;
const P_BOUND_EMPTY: usize = 1;
const P_DROPPED: usize = 2;
const P_WALKS_BOUND: usize = 3;
static P: [[AtomicU64; 4]; crate::pipeline::sites::PROGRAMS] =
    [const { [const { AtomicU64::new(0) }; 4] }; crate::pipeline::sites::PROGRAMS];

/// The same counts (the first three) for each program outside the table whose structure
/// views its replacement declares (`shader_replace`, `<hash>.<stage>.views`), by hash, since
/// the last report.
#[cfg(feature = "diagnostics")]
static DECLARED: Mutex<Vec<(String, [u64; 3])>> = Mutex::new(Vec::new());

/// Counts `what` for the program with this hash (as logs name it): in [`P`] if it is in the
/// table, else (diagnostics builds) in [`DECLARED`]: a structure slot outside the table is
/// one a replacement declares.
fn count(hash: &str, what: usize) {
    if let Some(k) = u64::from_str_radix(hash, 16).ok().and_then(crate::pipeline::sites::program) {
        P[k][what].fetch_add(1, Ordering::Relaxed);
        return;
    }
    #[cfg(feature = "diagnostics")]
    if what < 3 {
        let mut d = DECLARED.lock().unwrap_or_else(|e| e.into_inner());
        match d.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1[what] += 1,
            None => {
                let mut n = [0; 3];
                n[what] = 1;
                d.push((hash.to_owned(), n));
            }
        }
    }
}
/// Bytes of the layer's own scratch (a rehydrate call's builds) of one call, the most.
static SCRATCH_MOST: AtomicU64 = AtomicU64::new(0);

/// Why a structure gets no host structure. Those [`header`] and [`describe`] find (a format, a
/// stride, procedural, the layout, a description that cannot be read) are of the description
/// alone, and the prebuild answers 0 for them; the others only a build's buffers show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    VertexFormat,
    IndexFormat,
    /// A stride that is not a multiple of the vertex format's component (the description), or
    /// a buffer's host address that is not on its element's size (the build).
    Alignment,
    /// A vertex, index or instance buffer with no host copy.
    NoCopy,
    Procedural,
    /// Descriptions through an array of pointers.
    Layout,
    /// A description that cannot be read.
    Unreadable,
    /// Vertex format 16 whose header (the 32 bytes before the vertex buffer) is not readable
    /// title memory.
    Header,
}

impl Refusal {
    const ALL: [Refusal; 8] = [
        Refusal::VertexFormat,
        Refusal::IndexFormat,
        Refusal::Alignment,
        Refusal::NoCopy,
        Refusal::Procedural,
        Refusal::Layout,
        Refusal::Unreadable,
        Refusal::Header,
    ];

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Refusal::VertexFormat => "vertex format",
            Refusal::IndexFormat => "index format",
            Refusal::Alignment => "alignment",
            Refusal::NoCopy => "no host copy",
            Refusal::Procedural => "procedural",
            Refusal::Layout => "array of pointers",
            Refusal::Unreadable => "unreadable",
            Refusal::Header => "format 16 header",
        }
    }

    fn index(self) -> usize {
        Refusal::ALL.iter().position(|r| *r == self).unwrap_or(0)
    }

    /// A build refused.
    fn count(self) {
        C[C_REFUSED + self.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// A prebuild answered 0.
    fn zero(self) {
        C[C_PREBUILD_ZERO + self.index()].fetch_add(1, Ordering::Relaxed);
    }
}

// ---- the map ----

/// Cache key for one format-53 packed index buffer decoded for an `ALLOW_UPDATE` BLAS.
#[derive(Clone, Copy, PartialEq, Eq)]
struct DecodedIbKey {
    geom: usize,
    ib: u64,
    indices: u32,
    swap: bool,
    header: [u32; 2],
}

/// Decoded format-53 index buffers cached across `ALLOW_UPDATE` -> `PERFORM_UPDATE` builds.
struct CachedDecodedIbs {
    resource: ID3D12Resource,
    gpu: u64,
    entries: Vec<(DecodedIbKey, u64)>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for CachedDecodedIbs {}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Sync for CachedDecodedIbs {}

fn decoded_ibs_match(entries: &[(DecodedIbKey, u64)], keys: &[DecodedIbKey]) -> bool {
    entries.len() == keys.len() && entries.iter().zip(keys).all(|((e, _), k)| e == k)
}

static NEXT_STRUCT_GEN: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_struct_gen() -> u64 {
    NEXT_STRUCT_GEN.fetch_add(1, Ordering::Relaxed)
}

/// The layer's record of a host structure, by its name in [`MAP`].
struct Structure {
    /// The buffer it lies in: the [`Block`] of the title's structure memory its name lies in, or
    /// its [`Slab`]'s ([`lease`](Structure::lease)).
    resource: ID3D12Resource,
    /// Its card address: its name for one the title allocates, its range's for a prebuilt one.
    gpu: u64,
    /// The host's size of it.
    size: u64,
    /// Its range of a [`Slab`]: a prebuilt structure's (made by a rehydrate). `None`: one the
    /// title allocates.
    lease: Option<Arc<Lease>>,
    /// One the title allocates in a reserved [`Block`]: the span of its bytes ([`placed`]), held
    /// by the record, the top levels built over it ([`Holds`]) and every list and heap slot that
    /// names it. `None` in a slab or a block made whole.
    span: Option<Arc<Span>>,
    top: bool,
    /// Built with `ALLOW_UPDATE`.
    updatable: bool,
    /// Host build flags (without `PERFORM_UPDATE`) used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE`.
    build_flags: u32,
    /// Stable signature of the geometry/instance layout used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE`.
    geom_sig: u64,
    /// A top level: the bottom levels alive when it was built (what its instances may name).
    holds: Option<Arc<Holds>>,
    /// Previous top-level `holds` kept alive while an in-place rebuild is recorded
    /// but has not finished on the GPU yet, cleared by [`SwapShown::drop`] or [`Remake::drop`].
    prev_holds: Option<Arc<Holds>>,
    /// Previous top-level `span` kept alive while an in-place rebuild is pending.
    prev_span: Option<Arc<Span>>,
    /// Monotonic generation of the build that last updated this record, matched
    /// by [`SwapShown::drop`] and [`Remake::drop`] before clearing `prev_holds`/`prev_span`.
    build_gen: u64,
    /// A bottom level's copy of its positions, a top level's instance
    /// array (none for a bottom level whose copy was refused, or with no triangles).
    range: Option<RangeOwner>,
    /// A top level: the copies of the bottom levels alive when it was built.
    ranges: Option<Arc<LiveRanges>>,
    /// Built with `ALLOW_COMPACTION` (a clone keeps the flag; a compacted structure is not
    /// compacted again).
    compactable: bool,
    /// True only when this entry was queued into `compact_candidates` for owned compaction,
    /// so `post.producer` will be populated on queue submission.
    own_compact_tracked: bool,
    /// Where the card writes the compacted size of the full build it stands on (a [`PostBuild`]
    /// and its qword), kept through its updates: the size the title is given (only a full build
    /// asks) and sizes a compaction copy's destination from.
    compacted: Option<(Arc<PostBuild>, u32)>,
    /// An updated structure: where the card writes its newest update's compacted size.
    updated: Option<(Arc<PostBuild>, u32)>,
    /// Decoded format-53 index buffers cached across `ALLOW_UPDATE` -> `PERFORM_UPDATE` builds.
    decoded_ibs: Option<Arc<CachedDecodedIbs>>,
    pt_build: (u64, u32),
    /// An earlier top-level build at this GPU address has already been submitted.
    built_before: bool,
    /// Unique monotonic generation assigned to every created/copied structure so two distinct
    /// RT copies (`record_id == 0`) can never alias during concurrent update/refusal checks.
    struct_gen: u64,
    /// Monotonic recording batch ID that installed this provisional entry (0 for copy-compact).
    record_id: u64,
    /// Shared submission flag for the recording that installed this entry (`true` once submitted,
    /// or `true` immediately for committed copy-compact entries). Independent recordings cannot
    /// select an entry as an in-place update/refit source while `false`.
    submitted: Arc<std::sync::atomic::AtomicBool>,
}

/// Monotonic counter for [`Structure::build_gen`].
static BUILD_GEN: AtomicU64 = AtomicU64::new(1);
static STRUCTURE_EPOCH: AtomicU64 = AtomicU64::new(1);

pub(crate) fn structure_epoch() -> u64 {
    STRUCTURE_EPOCH.load(Ordering::Acquire)
}

#[cfg(test)]
thread_local! {
    static TEST_TOP: std::cell::RefCell<Option<(ID3D12Resource, u64, u64)>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn test_top(top: Option<(ID3D12Resource, u64, u64)>) {
    TEST_TOP.set(top);
    top_changed();
}

fn top_changed() {
    STRUCTURE_EPOCH.fetch_add(1, Ordering::Release);
}

static NEXT_RECORD_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_record_id() -> u64 {
    NEXT_RECORD_ID.fetch_add(1, Ordering::Relaxed).max(1)
}

fn committed_flag() -> Arc<std::sync::atomic::AtomicBool> {
    static COMMITTED: OnceLock<Arc<std::sync::atomic::AtomicBool>> = OnceLock::new();
    COMMITTED.get_or_init(|| Arc::new(std::sync::atomic::AtomicBool::new(true))).clone()
}

fn is_update_source_ready(source_record_id: u64, source_submitted: bool, current_record_id: u64) -> bool {
    source_submitted || (current_record_id != 0 && source_record_id == current_record_id)
}

/// Attached to a recording's deferred host work; if the command list is reset, released, or
/// dropped without ever being submitted, cancels provisional `MAP`, `REFITS`, `SLOTS`, and
/// `HEAP_SLOTS.pending` entries still owned by this recording, restoring any previously committed
/// predecessor mapping and preserving newer owners.
struct UnsubmittedCancel {
    submitted: Arc<std::sync::atomic::AtomicBool>,
    record_id: u64,
    dests: Vec<u64>,
    refit_dests: Vec<u64>,
    pending_tokens: Vec<(u64, u64)>,
    post_slots: Vec<(u64, usize)>,
    restore_committed: Mutex<HashMap<u64, (Structure, Option<Refit>, Option<ptlas::Slot>)>>,
}

impl UnsubmittedCancel {
    fn mark_submitted(&self) {
        self.submitted.store(true, Ordering::Release);
        let prevs = std::mem::take(&mut *self.restore_committed.lock().unwrap_or_else(|e| e.into_inner()));
        if !prevs.is_empty() {
            crate::host::retire(prevs);
        }
    }
}

impl Drop for UnsubmittedCancel {
    fn drop(&mut self) {
        if self.submitted.load(Ordering::Acquire) {
            return;
        }
        let restore = std::mem::take(&mut *self.restore_committed.lock().unwrap_or_else(|e| e.into_inner()));
        cancel_unsubmitted_recording(
            self.record_id,
            &self.dests,
            &self.refit_dests,
            &self.pending_tokens,
            &self.post_slots,
            restore,
        );
    }
}

fn cancel_unsubmitted_recording(
    record_id: u64,
    dests: &[u64],
    refit_dests: &[u64],
    pending_tokens: &[(u64, u64)],
    post_slots: &[(u64, usize)],
    mut restore_committed: HashMap<u64, (Structure, Option<Refit>, Option<ptlas::Slot>)>,
) {
    if !dests.is_empty() {
        let mut dropped = Vec::new();
        {
            let mut m = map();
            if let Some(m) = m.as_mut() {
                for &dest in dests {
                    if m.get(&dest).is_some_and(|s| s.record_id == record_id) {
                        if let Some((prev_s, prev_r, prev_p)) = restore_committed.remove(&dest) {
                            if let Some(discarded) = put(m, dest, prev_s) {
                                dropped.push(discarded);
                            }
                            if prev_r.is_some() {
                                refit_note(dest, prev_r);
                            }
                            if prev_p.is_some() {
                                ptlas::note(dest, prev_p);
                            }
                        } else if let Some(old) = gone(m, dest) {
                            dropped.push(old);
                        }
                    }
                }
            }
        }
        drop(dropped);
    }
    drop(restore_committed);
    if !refit_dests.is_empty() {
        let mut r = REFITS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = r.as_mut() {
            for &dest in refit_dests {
                if r.get(&dest).is_some_and(|f| f.record_id == record_id) {
                    r.remove(&dest);
                }
            }
        }
        ptlas::cancel_recording(record_id, refit_dests);
    }
    if !pending_tokens.is_empty() {
        let mut s = heap_slots();
        if let Some(s) = s.as_mut() {
            for &(dest, token) in pending_tokens {
                s.take_pending(dest, token);
            }
        }
    }
    if !post_slots.is_empty() {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        for &(dest, from) in post_slots {
            if slots.get(&dest).is_some_and(|(_, cur)| *cur == from) {
                slots.remove(&dest);
            }
        }
    }
}

impl Structure {
    /// The qword of `slot` as the card wrote it; 0 until then (volatile: written behind the
    /// CPU's back).
    fn qword(slot: &(Arc<PostBuild>, u32)) -> u64 {
        // SAFETY: the mapping of a buffer of at least `slot + 1` qwords, alive while `post` is;
        // the card writes it whole.
        unsafe { std::ptr::read_volatile(slot.0.data.cast::<u64>().add(slot.1 as usize)) }
    }

    /// The size a compaction copy recorded now compacts it to, if the card has written it: not
    /// 0 and no more than the structure. The copy reads the structure as its newest update left
    /// it: that update's compacted size once the card has run the update, else its full
    /// build's. The title compacts two fills after the build and updates the structure every
    /// fill in between, so the copy is recorded before the card has run the last update; the
    /// build's size is written whenever the title has read it (its readback is that qword, put
    /// into title memory after the list that wrote it has run, [`size_copied`]). D3D12 keeps an
    /// update's bytes ("the memory requirement for the output acceleration structure is the
    /// same as in the input") and does not say an update keeps the compacted size; the title
    /// takes it to, sizing the copy's destination from the build's. An update's size, written,
    /// that is larger than that range refuses the copy, counted ([`placed`]); one the card
    /// writes after the copy's recording is not seen here, and the card's copy takes that size:
    /// whether updates change it at all is counted ([`Structure::resized`]).
    fn compacted_size(&self) -> Option<u64> {
        let n = [&self.updated, &self.compacted].into_iter().flatten().map(Self::qword).find(|&n| n != 0)?;
        (n <= self.size).then_some(n)
    }

    /// Its newest update's compacted size, written, is not its full build's.
    fn resized(&self) -> bool {
        let written = |slot: &Option<(Arc<PostBuild>, u32)>| slot.as_ref().map(Self::qword).filter(|&n| n != 0);
        matches!((written(&self.updated), written(&self.compacted)), (Some(update), Some(build)) if update != build)
    }
}

/// A layer buffer the host builds of one call write their compacted sizes into
/// (D3D12 post-build information), a qword a structure built with `ALLOW_COMPACTION`: mapped,
/// zero until the card has written it. Held by the structures whose sizes it has (read at a
/// compaction copy) and by the list that writes it.
struct PostBuild {
    resource: ID3D12Resource,
    data: *mut u8,
    /// Set after the signal behind the owned BLAS build commands succeeds.
    producer: OnceLock<QueueFence>,
    /// Submission that made these compacted-size qwords visible.
    compact_seen_at: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; `data` is a persistent mapping only read.
unsafe impl Send for PostBuild {}
// SAFETY: as above.
unsafe impl Sync for PostBuild {}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Structure {}

/// The host structures by name, in address order: a card address in a [`Block`] for one the
/// title allocates, a title address of streamed memory for a prebuilt one (the two never meet:
/// [`structure_buffer`]). A range of streamed memory taken back finds the prebuilt structures
/// named in it ([`released`]); a block released, the structures in it ([`freed`]).
static MAP: std::sync::RwLock<Option<BTreeMap<u64, Structure>>> = std::sync::RwLock::new(None);

/// The last answer of each post-build slot of the title's staging buffer (its
/// address): the layer buffer holding the compacted size and where in its mapping.
static SLOTS: Mutex<BTreeMap<u64, (Arc<PostBuild>, usize)>> = Mutex::new(BTreeMap::new());

fn answer_slot(dest: u64, post: &Arc<PostBuild>, from: usize) {
    let replaced = SLOTS.lock().unwrap_or_else(|e| e.into_inner()).insert(dest, (post.clone(), from));
    drop(replaced);
}

pub(crate) fn staging_released(start: usize, end: usize) {
    let released: Vec<_> =
        SLOTS.lock().unwrap_or_else(|e| e.into_inner()).extract_if(start as u64..end as u64, |_, _| true).collect();
    drop(released);
}

pub(crate) fn staging_replaced_by_frame_reset() {
    let replaced = std::mem::take(&mut *SLOTS.lock().unwrap_or_else(|e| e.into_inner()));
    drop(replaced);
}

/// The title copies `len` bytes from `from` to `to` on `l` (its `CopyBufferRegion`). True if
/// `from` is a post-build slot the host answered ([`give_sizes`]): the title's copy of a
/// compacted size into the entry's readback buffer, which its CPU reads through `Map`
/// (`tex_readback_first_qword_q`). The host's size is stored at `to` when this list has run, in
/// place of the copy (the slot's bytes in title memory are not the answer when the copy is
/// recorded).
pub(crate) fn size_copied(
    l: &HostList,
    destination: crate::object::This,
    to: usize,
    from: usize,
    len: u64,
) -> bool {
    if len != 8 {
        return false;
    }
    let Some((post, at)) = SLOTS.lock().unwrap_or_else(|e| e.into_inner()).get(&(from as u64)).cloned() else {
        return false;
    };
    if crate::perf_flags::m6_de_uma()
        && crate::resource::buffer_bytes(destination).is_some_and(|(base, _)| base as usize == to)
        && let Some(member) = crate::m6_host::retail::current_member(destination as usize, 0)
    {
        l.m6_size_copy(M6SizeCopy {
            offset: (at - post.data as usize) as u64,
            post,
            member,
        });
        C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    l.defer_write(to as *mut u8, crate::queue::Written::Mapped(at), 8);
    l.hold(Box::new(post));
    C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
    true
}

#[derive(Clone)]
pub(crate) struct M6SizeCopy {
    post: Arc<PostBuild>,
    offset: u64,
    member: crate::m6_host::Incarnation,
}

impl M6SizeCopy {
    pub(crate) fn record(
        self,
        list: &ID3D12GraphicsCommandList,
        signalled: &mut Vec<crate::host::AfterSignal>,
    ) -> bool {
        use crate::m6_host::{Layout, retail};
        let layout = Layout { size: 8, pitch: 8, depth_pitch: 8 };
        let Some(capture) = retail::Recorded::allocate(self.member, layout) else {
            signalled.push(Box::new(move |_| retail::retire_member(self.member)));
            return false;
        };
        // SAFETY: the post-build list leaves the qword buffer in COPY_SOURCE.
        // As a D3D12 buffer it can also promote from COMMON after decay.
        // The submission orders this copy after all producer work and retains
        // both resources through the final signal.
        unsafe { list.CopyBufferRegion(&capture.buffer, 0, &self.post.resource, self.offset, 8) };
        signalled.push(Box::new(move |copy_fence| {
            if let Some(producer) = self.post.producer.get().and_then(|fence| fence.m6_point()) {
                capture.submitted_after(copy_fence, producer);
            } else {
                capture.discard_after(copy_fence);
                retail::retire_member(self.member);
            }
            crate::host::retire_release(0, self.post);
        }));
        true
    }
}

fn map() -> std::sync::RwLockWriteGuard<'static, Option<BTreeMap<u64, Structure>>> {
    MAP.write().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn map_read() -> std::sync::RwLockReadGuard<'static, Option<BTreeMap<u64, Structure>>> {
    MAP.read().unwrap_or_else(|e| e.into_inner())
}

/// Changes of what a top level's instance pass reads of the bottom levels in [`MAP`] (their
/// name, card address, buffer and copy), counted under the map's lock: [`live`] makes its
/// table again only after one.
static BOTTOMS: AtomicU64 = AtomicU64::new(1);
/// Removals from the table that may leave cache references behind.
static ENDED_BOTTOMS: AtomicU64 = AtomicU64::new(0);

/// What the instance pass reads of a bottom level, with the chunks of its span (what a top
/// level built over it holds of its memory); `None` for a top level.
#[allow(clippy::type_complexity)]
fn bottom(s: &Structure) -> Option<(u64, usize, usize, Option<(u64, u32, u32)>)> {
    use windows::core::Interface;
    (!s.top).then(|| {
        (
            s.gpu,
            s.resource.as_raw() as usize,
            s.range.as_ref().map_or(0, |r| r.as_ptr() as usize),
            s.span.as_ref().map(|p| p.chunks()),
        )
    })
}

/// Maps `s` at `at`.
fn put(m: &mut BTreeMap<u64, Structure>, at: u64, s: Structure) -> Option<Structure> {
    let new = bottom(&s);
    #[cfg(feature = "diagnostics")]
    with(&ENDED, |e| e.remove(&at));
    let top = s.top;
    let old = m.insert(at, s);
    if top || old.as_ref().is_some_and(|previous| previous.top) {
        top_changed();
    }
    if new != old.as_ref().and_then(bottom) {
        mark_bottom_dirty(at);
        BOTTOMS.fetch_add(1, Ordering::Release);
    }
    refit_note(at, None);
    ptlas::note(at, None);
    old
}

/// Takes the structure mapped at `at` out.
fn gone(m: &mut BTreeMap<u64, Structure>, at: u64) -> Option<Structure> {
    refit_note(at, None);
    ptlas::note(at, None);
    let old = m.remove(&at);
    if old.as_ref().is_some_and(|s| s.top) {
        top_changed();
    } else if old.is_some() {
        mark_bottom_dirty(at);
        BOTTOMS.fetch_add(1, Ordering::Release);
        ENDED_BOTTOMS.fetch_add(1, Ordering::Release);
    }
    old
}

/// 4 MiB address buckets for incremental `Live` BLAS table assembly (`LARP_RT_LIVE_CHUNKED`).
const LIVE_CHUNK_SHIFT: u32 = 22;

struct DirtyBuckets {
    full_rebuild: bool,
    buckets: Option<crate::host::FastSet<u64>>,
}

static DIRTY_BUCKETS: Mutex<DirtyBuckets> = Mutex::new(DirtyBuckets {
    full_rebuild: true,
    buckets: None,
});

#[inline]
fn mark_bottom_dirty(at: u64) {
    if !crate::perf_flags::rt_live_chunked() {
        return;
    }
    let mut d = DIRTY_BUCKETS.lock().unwrap_or_else(|e| e.into_inner());
    if !d.full_rebuild {
        d.buckets.get_or_insert_with(Default::default).insert(at >> LIVE_CHUNK_SHIFT);
    }
}

struct ChunkHolds {
    #[allow(dead_code)]
    buffers: Vec<ID3D12Resource>,
    #[allow(dead_code)]
    leases: Vec<Arc<Lease>>,
    #[allow(dead_code)]
    spans: Vec<Arc<Span>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for ChunkHolds {}
// SAFETY: as above.
unsafe impl Sync for ChunkHolds {}

struct LiveChunk {
    table: Vec<u64>,
    offsets: Vec<u32>,
    holds: Arc<ChunkHolds>,
    ranges: Option<Arc<Vec<Arc<Range>>>>,
}

static LIVE_CHUNKS: Mutex<BTreeMap<u64, Arc<LiveChunk>>> = Mutex::new(BTreeMap::new());

pub(super) enum LiveRanges {
    Flat(#[allow(dead_code)] Vec<Arc<Range>>),
    Chunked(#[allow(dead_code)] Vec<Arc<Vec<Arc<Range>>>>),
}

fn build_live_chunk<'a>(iter: impl Iterator<Item = (&'a u64, &'a Structure)>) -> Option<Arc<LiveChunk>> {
    let mut table: Vec<u64> = Vec::new();
    let mut offsets: Vec<u32> = Vec::new();
    let mut seen_ptrs: Vec<usize> = Vec::new();
    let mut buffers: Vec<ID3D12Resource> = Vec::new();
    let mut leases: Vec<Arc<Lease>> = Vec::new();
    let mut spans: Vec<Arc<Span>> = Vec::new();
    let mut ranges: Vec<Arc<Range>> = Vec::new();
    for (&name, r) in iter {
        if r.top {
            continue;
        }
        table.push(name);
        table.push(r.gpu);
        offsets.push(r.range.as_ref().map_or(NONE, |x| x.at as u32));
        if let Some(x) = &r.range {
            ranges.push(x.arc());
        }
        if let Some(x) = &r.lease {
            leases.push(x.clone());
        }
        if let Some(x) = &r.span {
            spans.push(x.clone());
        }
        let raw = r.resource.as_raw() as usize;
        if !seen_ptrs.contains(&raw) {
            seen_ptrs.push(raw);
            buffers.push(r.resource.clone());
        }
    }
    if offsets.is_empty() {
        return None;
    }
    let ranges = (!ranges.is_empty()).then(|| Arc::new(ranges));
    Some(Arc::new(LiveChunk {
        table,
        offsets,
        holds: Arc::new(ChunkHolds { buffers, leases, spans }),
        ranges,
    }))
}

fn upload_live_chunks(chunks: &BTreeMap<u64, Arc<LiveChunk>>, total_entries: usize) -> Option<(Arc<LiveBuffer>, u64)> {
    if !crate::perf_flags::rt_live_cache() {
        return None;
    }
    let (offsets_at, need) = live_upload_layout(total_entries * 2, total_entries);
    let max_cap = need.saturating_mul(4).max(256 << 10);
    let reused = {
        let mut spares = LIVE_SPARES.lock().unwrap_or_else(|e| e.into_inner());
        let idx = spares
            .iter()
            .enumerate()
            .filter(|(_, s)| s.cap >= need && s.cap <= max_cap)
            .min_by_key(|(_, s)| s.cap)
            .map(|(i, _)| i);
        idx.map(|i| spares.swap_remove(i))
    };
    let SpareLiveBuffer { resource, gpu, data, cap } = match reused {
        Some(s) => s,
        None => {
            let host = host()?;
            let cap = need.next_power_of_two().max(64 << 10);
            let (resource, data) = host
                .card_mapped_buffer(crate::hostmem::Pool::RayTracing, cap)
                .or_else(|| host.upload_buffer(crate::hostmem::Pool::RayTracing, cap))?;
            crate::host::name(&resource, || "host ray tracing: live bottom-level table".into());
            // SAFETY: live D3D12 buffer owned here.
            let gpu = unsafe { resource.GetGPUVirtualAddress() };
            SpareLiveBuffer { resource, gpu, data, cap }
        }
    };
    // SAFETY: `data` maps `cap >= need` bytes of uniquely owned upload/GPU_UPLOAD memory.
    unsafe {
        if total_entries == 0 {
            std::ptr::write_bytes(data, 0, 16);
            std::ptr::write_bytes(data.add(offsets_at as usize), 0, 16);
        } else {
            let mut t_dst = data.cast::<u64>();
            let mut o_dst = data.add(offsets_at as usize).cast::<u32>();
            for c in chunks.values() {
                if !c.table.is_empty() {
                    std::ptr::copy_nonoverlapping(c.table.as_ptr(), t_dst, c.table.len());
                    t_dst = t_dst.add(c.table.len());
                }
                if !c.offsets.is_empty() {
                    std::ptr::copy_nonoverlapping(c.offsets.as_ptr(), o_dst, c.offsets.len());
                    o_dst = o_dst.add(c.offsets.len());
                }
            }
        }
    }
    Some((
        Arc::new(LiveBuffer { resource: Some(resource), gpu, data, cap }),
        offsets_at,
    ))
}

fn live_chunked() -> Arc<Live> {
    let mut kept = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let (at, entries, table, offsets, upload, chunk_holds, chunk_ranges) = {
        let m = map_read();
        let at = BOTTOMS.load(Ordering::Acquire);
        if let Some((made_at, live)) = kept.as_ref()
            && *made_at == at
        {
            return live.clone();
        }
        let (full, dirty) = {
            let mut d = DIRTY_BUCKETS.lock().unwrap_or_else(|e| e.into_inner());
            let full = d.full_rebuild;
            d.full_rebuild = false;
            let dirty = d.buckets.take();
            (full, dirty)
        };
        let mut chunks = LIVE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        if full {
            chunks.clear();
            if let Some(m) = m.as_ref() {
                let mut cur_bucket: Option<u64> = None;
                let mut batch: Vec<(&u64, &Structure)> = Vec::new();
                for (name, s) in m.iter() {
                    if s.top {
                        continue;
                    }
                    let b = *name >> LIVE_CHUNK_SHIFT;
                    if cur_bucket != Some(b) {
                        if let Some(prev_b) = cur_bucket
                            && let Some(c) = build_live_chunk(batch.drain(..))
                        {
                            chunks.insert(prev_b, c);
                        }
                        cur_bucket = Some(b);
                    }
                    batch.push((name, s));
                }
                if let Some(prev_b) = cur_bucket
                    && let Some(c) = build_live_chunk(batch.drain(..))
                {
                    chunks.insert(prev_b, c);
                }
            }
        } else if let Some(dirty) = dirty {
            if let Some(m) = m.as_ref() {
                for b in dirty {
                    let lo = b << LIVE_CHUNK_SHIFT;
                    let rebuilt = match b.checked_add(1).and_then(|nb| nb.checked_mul(1u64 << LIVE_CHUNK_SHIFT)) {
                        Some(hi) => build_live_chunk(m.range(lo..hi)),
                        None => build_live_chunk(m.range(lo..)),
                    };
                    match rebuilt {
                        Some(c) => {
                            chunks.insert(b, c);
                        }
                        None => {
                            chunks.remove(&b);
                        }
                    }
                }
            } else {
                chunks.clear();
            }
        }
        let total_entries: usize = chunks.values().map(|c| c.offsets.len()).sum();
        let upload = upload_live_chunks(&chunks, total_entries);
        let need_cpu_vecs = upload.is_none() || cfg!(feature = "diagnostics");
        let (table, offsets) = if need_cpu_vecs {
            let mut t = Vec::with_capacity(total_entries * 2);
            let mut o = Vec::with_capacity(total_entries);
            for c in chunks.values() {
                t.extend_from_slice(&c.table);
                o.extend_from_slice(&c.offsets);
            }
            (t, o)
        } else {
            (Vec::new(), Vec::new())
        };
        let mut chunk_holds = Vec::with_capacity(chunks.len());
        let mut chunk_ranges = Vec::with_capacity(chunks.len());
        for c in chunks.values() {
            chunk_holds.push(c.holds.clone());
            if let Some(r) = &c.ranges {
                chunk_ranges.push(r.clone());
            }
        }
        (at, total_entries as u32, table, offsets, upload, chunk_holds, chunk_ranges)
    };
    let live = Arc::new(Live {
        table,
        offsets,
        entries,
        upload,
        holds: Arc::new(Holds {
            buffers: Vec::new(),
            leases: Vec::new(),
            spans: Vec::new(),
            chunk_holds,
        }),
        ranges: Arc::new(LiveRanges::Chunked(chunk_ranges)),
    });
    TABLES.fetch_add(1, Ordering::Relaxed);
    let old = kept.replace((at, live.clone()));
    drop(kept);
    drop(old);
    live
}

/// Appends bottom-level entries and their optional holds. The table and offsets have one
/// item per bottom level; the hold lists and ranges contain only present values.
#[cfg_attr(not(test), allow(dead_code))]
fn live_parts<'a, I, B, L, S, R>(
    items: I,
    count: usize,
    buffer_key: impl Fn(&B) -> usize,
) -> (Vec<u64>, Vec<u32>, Vec<B>, Vec<L>, Vec<S>, Vec<R>)
where
    I: IntoIterator<
        Item = (
            bool,
            u64,
            u64,
            u32,
            &'a B,
            Option<&'a L>,
            Option<&'a S>,
            Option<&'a R>,
        ),
    >,
    B: Clone + 'a,
    L: Clone + 'a,
    S: Clone + 'a,
    R: Clone + 'a,
{
    let mut table = Vec::with_capacity(count * 2);
    let mut offsets = Vec::with_capacity(count);
    let mut buffers = Vec::new();
    let mut held_buffers = crate::host::FastSet::with_capacity_and_hasher(count, Default::default());
    let mut leases = Vec::with_capacity(count);
    let mut spans = Vec::with_capacity(count);
    let mut ranges = Vec::with_capacity(count);
    for (top, address, gpu, offset, buffer, lease, span, range) in items {
        if top {
            continue;
        }
        table.extend_from_slice(&[address, gpu]);
        offsets.push(offset);
        // Hold a buffer shared by several BLASes (a slab, or the arena's block) once,
        // without AddRef/Release for each BLAS in it.
        if held_buffers.insert(buffer_key(buffer)) {
            buffers.push(buffer.clone());
        }
        if let Some(lease) = lease {
            leases.push(lease.clone());
        }
        if let Some(span) = span {
            spans.push(span.clone());
        }
        if let Some(range) = range {
            ranges.push(range.clone());
        }
    }
    (table, offsets, buffers, leases, spans, ranges)
}

/// Reusable mapped GPU buffer (`GPU_UPLOAD` VRAM when supported, else upload heap) holding a
/// packed `(table, offsets)` snapshot for [`Live`] (Wave 15G-57). Returned to [`LIVE_SPARES`]
/// when the last holder drops it.
pub(super) struct LiveBuffer {
    resource: Option<ID3D12Resource>,
    gpu: u64,
    data: *mut u8,
    cap: u64,
}
// SAFETY: D3D12 objects are free-threaded; `data` is written only while uniquely owned before sharing.
unsafe impl Send for LiveBuffer {}
// SAFETY: as above.
unsafe impl Sync for LiveBuffer {}

struct SpareLiveBuffer {
    resource: ID3D12Resource,
    gpu: u64,
    data: *mut u8,
    cap: u64,
}
// SAFETY: D3D12 objects are free-threaded; spare buffers are idle (no GPU list holds them).
unsafe impl Send for SpareLiveBuffer {}

const LIVE_SPARES_MAX: usize = 8;
static LIVE_SPARES: Mutex<Vec<SpareLiveBuffer>> = Mutex::new(Vec::new());

impl Drop for LiveBuffer {
    fn drop(&mut self) {
        let Some(resource) = self.resource.take() else { return };
        let excess = {
            let mut spares = LIVE_SPARES.lock().unwrap_or_else(|e| e.into_inner());
            if spares.len() < LIVE_SPARES_MAX {
                spares.push(SpareLiveBuffer {
                    resource,
                    gpu: self.gpu,
                    data: self.data,
                    cap: self.cap,
                });
                None
            } else {
                Some(resource)
            }
        };
        drop(excess);
    }
}

/// Packed layout of `table` (`u64` pairs) followed by `offsets` (`u32`) in one GPU buffer:
/// returns `(offsets_byte_offset, total_bytes)`, both 256-byte aligned and at least 16 bytes per section.
fn live_upload_layout(table_len: usize, offsets_len: usize) -> (u64, u64) {
    let table_bytes = (table_len as u64 * 8).max(16).next_multiple_of(256);
    let offsets_bytes = (offsets_len as u64 * 4).max(16);
    let total = (table_bytes + offsets_bytes).next_multiple_of(256);
    (table_bytes, total)
}

/// Uploads `table` and `offsets` once into a cached [`LiveBuffer`] (`GPU_UPLOAD` VRAM when
/// supported, else upload heap) so consecutive TLAS builds while [`BOTTOMS`] is unchanged reuse
/// the exact same GPU virtual addresses without per-list scratch copies.
pub(super) fn upload_live(table: &[u64], offsets: &[u32]) -> Option<(Arc<LiveBuffer>, u64)> {
    if !crate::perf_flags::rt_live_cache() {
        return None;
    }
    let (offsets_at, need) = live_upload_layout(table.len(), offsets.len());
    let max_cap = need.saturating_mul(4).max(256 << 10);
    let reused = {
        let mut spares = LIVE_SPARES.lock().unwrap_or_else(|e| e.into_inner());
        let idx = spares
            .iter()
            .enumerate()
            .filter(|(_, s)| s.cap >= need && s.cap <= max_cap)
            .min_by_key(|(_, s)| s.cap)
            .map(|(i, _)| i);
        idx.map(|i| spares.swap_remove(i))
    };
    let SpareLiveBuffer { resource, gpu, data, cap } = match reused {
        Some(s) => s,
        None => {
            let host = host()?;
            let cap = need.next_power_of_two().max(64 << 10);
            let (resource, data) = host
                .card_mapped_buffer(crate::hostmem::Pool::RayTracing, cap)
                .or_else(|| host.upload_buffer(crate::hostmem::Pool::RayTracing, cap))?;
            crate::host::name(&resource, || "host ray tracing: live bottom-level table".into());
            // SAFETY: live D3D12 buffer owned here.
            let gpu = unsafe { resource.GetGPUVirtualAddress() };
            SpareLiveBuffer { resource, gpu, data, cap }
        }
    };
    // SAFETY: `data` maps `cap >= need` bytes of uniquely owned upload/GPU_UPLOAD memory.
    unsafe {
        if table.is_empty() {
            std::ptr::write_bytes(data, 0, 16);
        } else {
            std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), data, table.len() * 8);
        }
        let offsets_dst = data.add(offsets_at as usize);
        if offsets.is_empty() {
            std::ptr::write_bytes(offsets_dst, 0, 16);
        } else {
            std::ptr::copy_nonoverlapping(offsets.as_ptr().cast::<u8>(), offsets_dst, offsets.len() * 4);
        }
    }
    Some((
        Arc::new(LiveBuffer { resource: Some(resource), gpu, data, cap }),
        offsets_at,
    ))
}

/// The bottom levels alive, as a top level's instance pass reads them: the table of (name,
/// card address) in the order of the names (the two equal for a structure the title
/// allocates; the pass puts a prebuilt one's card address in place of its title address),
/// beside each entry the pool offset of its copy, what a top level built from the table
/// holds ([`Holds`]), and the copies' ranges.
struct Live {
    table: Vec<u64>,
    offsets: Vec<u32>,
    entries: u32,
    upload: Option<(Arc<LiveBuffer>, u64)>,
    holds: Arc<Holds>,
    ranges: Arc<LiveRanges>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Live {}
// SAFETY: as above.
unsafe impl Sync for Live {}

/// [`Live`]s made, for the report.
static TABLES: AtomicU64 = AtomicU64::new(0);

/// The last [`Live`] made and the count of [`BOTTOMS`] it was made at.
static LIVE: std::sync::RwLock<Option<(u64, Arc<Live>)>> = std::sync::RwLock::new(None);

/// Remove cache ownership after a bottom level ends even if there is no
/// next TLAS build. Lists and live TLASes retain their own snapshots.
pub(crate) fn prune_obsolete_live() {
    static PRUNED: AtomicU64 = AtomicU64::new(0);
    if ENDED_BOTTOMS.load(Ordering::Acquire) == PRUNED.load(Ordering::Relaxed) {
        return;
    }
    let (old, chunks) = {
        let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
        let _map = map_read();
        let ended = ENDED_BOTTOMS.load(Ordering::Acquire);
        let current = BOTTOMS.load(Ordering::Acquire);
        let old = if live.as_ref().is_some_and(|(version, _)| *version != current) {
            live.take()
        } else {
            None
        };
        let dirty = DIRTY_BUCKETS.lock().unwrap_or_else(|e| e.into_inner());
        let mut chunks = LIVE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        let obsolete = remove_obsolete_live_chunks(&mut chunks, &dirty);
        // Keep the dirty set for the next assembly, which repopulates any
        // removed bucket that still has live entries.
        PRUNED.store(ended, Ordering::Relaxed);
        (old, obsolete)
    };
    if old.is_some() || !chunks.is_empty() {
        crate::host::retire_release(0, (old, chunks));
    }
}

fn remove_obsolete_live_chunks(chunks: &mut BTreeMap<u64, Arc<LiveChunk>>, dirty: &DirtyBuckets) -> Vec<Arc<LiveChunk>> {
    if dirty.full_rebuild {
        std::mem::take(chunks).into_values().collect()
    } else {
        dirty.buckets.iter().flatten().filter_map(|bucket| chunks.remove(bucket)).collect()
    }
}

/// The bottom levels alive now ([`Live`]): the one made last while no bottom level changed
/// since, else made here (the map is locked for the reading of its entries only).
fn live() -> Arc<Live> {
    let current = BOTTOMS.load(Ordering::Acquire);
    if let Some((made_at, live)) = LIVE.read().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *made_at == current
    {
        return live.clone();
    }
    if crate::perf_flags::rt_live_chunked() {
        return live_chunked();
    }
    if let Some(live) = opt::live_lean() {
        return live;
    }
    let mut kept = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let (at, table, offsets, mut buffers, leases, spans, ranges) = {
        let m = map_read();
        let at = BOTTOMS.load(Ordering::Acquire);
        if let Some((made_at, live)) = kept.as_ref()
            && *made_at == at
        {
            return live.clone();
        }
        // Single pass directly into output vectors, deduplicating slab
        // ID3D12Resources by raw COM pointer BEFORE cloning (avoids thousands
        // of redundant COM AddRef/Release bounces per BLAS update).
        let cap = m.as_ref().map_or(0, BTreeMap::len);
        let mut table: Vec<u64> = Vec::with_capacity(cap * 2);
        let mut offsets: Vec<u32> = Vec::with_capacity(cap);
        let mut seen_bufs: crate::host::FastSet<usize> = crate::host::FastSet::default();
        let mut buffers: Vec<ID3D12Resource> = Vec::with_capacity(32);
        let mut leases: Vec<Arc<Lease>> = Vec::with_capacity(cap);
        let mut spans: Vec<Arc<Span>> = Vec::with_capacity(cap);
        let mut ranges: Vec<Arc<Range>> = Vec::with_capacity(cap);
        if let Some(m) = m.as_ref() {
            for (&address, s) in m.iter().filter(|(_, s)| !s.top) {
                table.push(address);
                table.push(s.gpu);
                offsets.push(s.range.as_ref().map_or(NONE, |r| r.at as u32));
                if seen_bufs.insert(s.resource.as_raw() as usize) {
                    buffers.push(s.resource.clone());
                }
                if let Some(lease) = &s.lease {
                    leases.push(lease.clone());
                }
                if let Some(span) = &s.span {
                    spans.push(span.clone());
                }
                if let Some(range) = &s.range {
                    ranges.push(range.arc());
                }
            }
        }
        (at, table, offsets, buffers, leases, spans, ranges)
    };
    buffers.sort_unstable_by_key(|r| r.as_raw() as usize);
    let entries = (table.len() / 2) as u32;
    let upload = upload_live(&table, &offsets);
    let live = Arc::new(Live {
        table,
        offsets,
        entries,
        upload,
        ranges: Arc::new(LiveRanges::Flat(ranges)),
        holds: Arc::new(Holds { buffers, leases, spans, chunk_holds: Vec::new() }),
    });
    TABLES.fetch_add(1, Ordering::Relaxed);
    let old = kept.replace((at, live.clone()));
    drop(kept);
    drop(old);
    live
}

/// What a top level holds of the bottom levels alive when it was built ([`Live`]): the buffers
/// they lie in, each once (the arena's [`Block`], the [`Slab`]s), the prebuilt ones'
/// ranges ([`Lease`]) and the spans of the others' bytes in a reserved block ([`Span`]), so
/// that no buffer a top level's instances may name is released, no slab range is another
/// structure's, and no chunk of a bottom level's memory is unmapped, while the top level stands
/// or a list that built or used it is not reset (a top-level build may read its bottom levels).
/// (A range of the arena is the title's to hand out again, by its own order.)
struct Holds {
    #[allow(dead_code)]
    buffers: Vec<ID3D12Resource>,
    #[allow(dead_code)]
    leases: Vec<Arc<Lease>>,
    #[allow(dead_code)]
    spans: Vec<Arc<Span>>,
    #[allow(dead_code)]
    chunk_holds: Vec<Arc<ChunkHolds>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Holds {}
// SAFETY: as above.
unsafe impl Sync for Holds {}

/// What a top level holds, held by a list as one thing.
struct Held(#[allow(dead_code)] Arc<Holds>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Held {}

/// `list` keeps what a top level holds until it is reset: the set once, whatever its
/// length.
fn keep_holds(list: &HostList, holds: &Arc<Holds>) {
    if list.first(Arc::as_ptr(holds) as usize) {
        list.hold(Box::new(Held(holds.clone())));
    }
}

/// `list` keeps the span of a structure's bytes (if it has one) until it is reset: once.
fn keep_span(list: &HostList, span: &Option<Arc<Span>>) {
    if let Some(span) = span
        && list.first(Arc::as_ptr(span) as usize)
    {
        list.hold(Box::new(span.clone()));
    }
}

/// The record at `at` ends, as the title gives the memory there back (counted: a structure
/// was there, or none was).
fn end_at(at: u64) {
    let gone = map().as_mut().and_then(|m| gone(m, at));
    C[if gone.is_some() { C_FREED } else { C_FREED_OTHER }].fetch_add(1, Ordering::Relaxed);
    ended(at, gone);
}

/// The structure at `at`, taken out of the map, ends: the heap slots that show it stop, and the
/// diagnostics' records of it. Dropped here, with no lock of this module held: its buffer, and
/// its range of a [`Slab`], live on while a top level or a list holds them.
fn ended(at: u64, gone: Option<Structure>) {
    let old = gone.as_ref().and_then(|gone| {
        let mut slots = heap_slots();
        let slots = slots.as_mut()?;
        if !gone.top && !slots.built.contains_key(&at) {
            return None;
        }
        let old = slots.end_generation(at, gone.build_gen);
        if !slots.ended.is_empty() {
            HAS_ENDED_SHOWN.store(true, Ordering::Release);
        }
        old
    });
    #[cfg(feature = "diagnostics")]
    {
        with(&MADE, |m| m.remove(&at));
        with(&TOPS, |m| m.remove(&at));
    }
    if old.is_some() || gone.is_some() {
        crate::host::retire((old, gone));
    }
}

/// The streaming allocator takes back `[at, at + len)` of its arena (`crate::pager`, a block or
/// a small page's slots, beside `crate::pieces::released`): the structures named in it end, as
/// [`freed`] ends one. On the console a prebuilt structure is bytes of its resource's memory
/// and goes with it; the title frees none. A structure the title
/// allocates is named by a card address, which never lies in streamed memory's range
/// ([`structure_buffer`]), so only prebuilt ones are found here (any other is counted).
///
/// Called under the title's pager lock and the allocator's, from a title thread: this module's
/// locks are taken one at a time here ([`MAP`], then [`HEAP_SLOTS`], the diagnostics' maps, and
/// [`SLABS_STAGING`] and the positions' pool as the structures drop), and no lock of this module is held
/// where the pager's are taken.
pub(crate) fn released(at: usize, len: usize) {
    if made().is_none() || len == 0 {
        return;
    }
    let (from, to) = (at as u64, at as u64 + len as u64);
    let ended_here: Vec<(u64, Structure)> = {
        let mut m = map();
        let Some(m) = m.as_mut() else { return };
        let names: Vec<u64> = m.range(from..to).map(|(&a, _)| a).collect();
        names.into_iter().filter_map(|a| gone(m, a).map(|s| (a, s))).collect()
    };
    for (name, s) in ended_here {
        C[C_ENDED_WITH_MEMORY].fetch_add(1, Ordering::Relaxed);
        if s.lease.is_none() {
            C[C_ENDED_UNLEASED].fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        with(&ENDED, |e| e.insert(name, ()));
        ended(name, Some(s));
    }
}

#[cold]
#[inline(never)]
fn warn_dropped_before_ready() {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !DONE.load(Ordering::Relaxed) {
        ONCE.call_once(|| {
            tracing::warn!(
                "host ray tracing: a program translated with ray queries is dispatched before the host side is ready \
                 (no builder call yet, the builder not hooked, or the tier refused): its dispatches are dropped until it is"
            );
        });
        DONE.store(true, Ordering::Relaxed);
    }
}

/// The host GPU address of the top level a structure view names, for a translated query
/// (`draw.rs`): the host structure mapped at `title`, else our empty one; kept alive with
/// what it holds until `list` is reset. `None` before [`Ready`] is made, and on AMD/Intel
/// while the named top level is not built ([`drops_unbuilt`]): the dispatch is dropped.
/// Counted for the program `hash` (as logs name it), whose structure view `view`
/// (its slot: `sites::view_slot` for a program of the table, the `k` a replacement's
/// declaration gives otherwise) this is.
///
/// Beside it, from the same look-up, the address of that top level's instance array
/// ([`SLOT_INSTANCES`]): for the empty top level, or one with no instances, the pool's start
/// (a top level with no instances has no hit, so it is not read).
pub(crate) fn structure(list: &HostList, title: Option<u64>, hash: &str, view: u32) -> Option<(u64, u64)> {
    #[cfg(test)]
    if let Some((pool, gpu, offset)) = TEST_TOP.with_borrow(Clone::clone) {
        list.note_rt_read();
        list.keep(&pool);
        return Some((gpu, unsafe { pool.GetGPUVirtualAddress() } + offset));
    }
    #[cfg(feature = "diagnostics")]
    if let (Some(t), Some(k)) = (title, u64::from_str_radix(hash, 16).ok().and_then(crate::pipeline::sites::program)) {
        with(&BOUND_TOPS, |m| m.insert((k, view), t));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = view;
    let ready = made();
    let Some(ready) = ready else {
        count(hash, P_DROPPED);
        warn_dropped_before_ready();
        return None;
    };
    if held() {
        count(hash, P_DROPPED);
        return None;
    }
    let pool = ready.copies.gpu;
    if let Some(title) = title
        && let Some(s) = map_read().as_ref().and_then(|m| m.get(&title)).filter(|s| s.top)
    {
        list.note_rt_read();
        list.keep(&s.resource);
        keep_span(list, &s.span);
        keep_span(list, &s.prev_span);
        if let Some(holds) = &s.holds {
            keep_holds(list, holds);
        }
        if let Some(prev) = &s.prev_holds {
            keep_holds(list, prev);
        }
        if let Some(r) = &s.ranges {
            list.hold(Box::new(r.clone()));
        }
        let array = match &s.range {
            Some(r) => {
                list.hold(Box::new(r.arc()));
                pool + r.at
            }
            None => pool,
        };
        count(hash, P_BOUND_HOST);
        return Some((s.gpu, array));
    }
    if resolve_structure_action(false, title, drops_unbuilt()) == StructureAction::DropUnbuilt {
        count(hash, P_DROPPED);
        return None;
    }
    list.note_rt_read();
    list.keep(&ready.empty);
    count(hash, P_BOUND_EMPTY);
    Some((ready.empty_gpu, pool))
}

/// What [`structure`] would give a program that traces `title` now; the list is told nothing.
pub(crate) fn structure_now(title: Option<u64>) -> Option<(u64, u64)> {
    #[cfg(test)]
    if let Some((pool, gpu, offset)) = TEST_TOP.with_borrow(Clone::clone) {
        return Some((gpu, unsafe { pool.GetGPUVirtualAddress() } + offset));
    }
    let ready = made().filter(|_| !held())?;
    let pool = ready.copies.gpu;
    if let Some(title) = title
        && let Some(s) = map_read().as_ref().and_then(|m| m.get(&title)).filter(|s| s.top)
    {
        return Some((s.gpu, pool + s.range.as_ref().map_or(0, |range| range.at)));
    }
    let dropped = resolve_structure_action(false, title, drops_unbuilt()) == StructureAction::DropUnbuilt;
    (!dropped).then_some((ready.empty_gpu, pool))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StructureAction {
    BindHost,
    DropUnbuilt,
    BindEmpty,
}

/// Whether a view names a top level (asked once none was found built there), not none.
fn names_unbuilt(title: Option<u64>) -> bool {
    title.is_some_and(|at| at != 0)
}

fn resolve_structure_action(has_built_tlas: bool, title: Option<u64>, drop_unbuilt: bool) -> StructureAction {
    if has_built_tlas {
        StructureAction::BindHost
    } else if names_unbuilt(title) && drop_unbuilt {
        StructureAction::DropUnbuilt
    } else {
        StructureAction::BindEmpty
    }
}

fn drops_unbuilt_default_for_vendor(vendor: Option<u32>) -> bool {
    matches!(vendor, Some(AMD_VENDOR_ID | INTEL_VENDOR_ID))
}

fn drops_unbuilt_for(raw: Option<&str>, vendor: Option<u32>) -> bool {
    switch_or(raw, drops_unbuilt_default_for_vendor(vendor))
}

/// Whether a program bound to a top level that is not built yet is dropped instead of
/// running over the empty one: auto-enabled on AMD (`0x1002`) and Intel (`0x8086`),
/// where pre-TLAS world-entry dispatches hang or remove the device; off by default
/// on NVIDIA (`0x10de`). `LARP_RT_DROP_UNBUILT=0/1` overrides.
fn drops_unbuilt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let raw = std::env::var("LARP_RT_DROP_UNBUILT").ok();
    if let Some(explicit) = parse_switch_word(raw.as_deref()) {
        return *ON.get_or_init(|| {
            tracing::info!(
                on = explicit,
                override_env = true,
                "host ray tracing: programs wait for their top level (LARP_RT_DROP_UNBUILT)"
            );
            explicit
        });
    }
    let Some(host) = crate::host::host_if_initialized() else {
        return false;
    };
    let vendor = host.adapter_vendor();
    *ON.get_or_init(|| {
        let on = drops_unbuilt_for(raw.as_deref(), vendor);
        tracing::info!(
            on,
            vendor = format_args!("{:#06x}", vendor.unwrap_or(0)),
            "host ray tracing: programs wait for their top level (LARP_RT_DROP_UNBUILT)"
        );
        on
    })
}

struct PinnedTop {
    root: u64,
    gpu: u64,
    resource: ID3D12Resource,
    lease: Option<Arc<Lease>>,
    spans: [Option<Arc<Span>>; 2],
    holds: [Option<Arc<Holds>>; 2],
    ranges: Option<Arc<LiveRanges>>,
    range: Option<Arc<Range>>,
    pt_build: (u64, u32),
    build_gen: u64,
    built_before: bool,
    submitted: Arc<AtomicBool>,
}
unsafe impl Send for PinnedTop {}
unsafe impl Sync for PinnedTop {}

impl PinnedTop {
    fn of(root: u64, s: &Structure) -> Option<Self> {
        (s.top && s.gpu != 0 && s.pt_build.1 > 0).then(|| Self {
            root,
            gpu: s.gpu,
            resource: s.resource.clone(),
            lease: s.lease.clone(),
            spans: [s.span.clone(), s.prev_span.clone()],
            holds: [s.holds.clone(), s.prev_holds.clone()],
            ranges: s.ranges.clone(),
            range: s.range.as_ref().map(RangeOwner::arc),
            pt_build: s.pt_build,
            build_gen: s.build_gen,
            built_before: s.built_before,
            submitted: s.submitted.clone(),
        })
    }

    fn keep(&self, list: &HostList) {
        list.keep(&self.resource);
        if let Some(v) = &self.lease {
            list.hold(Box::new(v.clone()));
        }
        for v in &self.spans {
            keep_span(list, v);
        }
        for v in self.holds.iter().flatten() {
            keep_holds(list, v);
        }
        if let Some(v) = &self.ranges {
            list.hold(Box::new(v.clone()));
        }
        if let Some(v) = &self.range {
            list.hold(Box::new(v.clone()));
        }
    }
}

#[derive(Clone)]
pub(crate) struct PtScene {
    tops: Arc<[PinnedTop; 2]>,
    pub(crate) near_radius: f32,
}

pub(crate) fn traceable_near_radius(radius: f32) -> bool {
    radius.is_finite() && radius > 0.0
}

const ORDERED_FRAMES_TO_TRUST: u32 = 8;

struct BuildTrust {
    owed: AtomicU32,
    frame: AtomicU64,
}

impl BuildTrust {
    const fn new() -> Self {
        Self { owed: AtomicU32::new(0), frame: AtomicU64::new(u64::MAX) }
    }

    fn holds(&self) -> bool {
        self.owed.load(Ordering::Acquire) == 0
    }

    fn broken(&self, frame: u64) {
        self.frame.store(frame, Ordering::Release);
        self.owed.store(ORDERED_FRAMES_TO_TRUST, Ordering::Release);
    }

    fn ordered(&self, frame: u64) -> bool {
        !self.holds()
            && self.frame.swap(frame, Ordering::AcqRel) != frame
            && self.owed.fetch_update(Ordering::AcqRel, Ordering::Acquire, |owed| owed.checked_sub(1)) == Ok(1)
    }
}

static PT_BUILD_TRUST: BuildTrust = BuildTrust::new();
static PT_UNSENT_SCENES: AtomicU64 = AtomicU64::new(0);
static PT_BUILD_ORDER_FAULTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn pt_scene_order_counts() -> [u64; 2] {
    [&PT_UNSENT_SCENES, &PT_BUILD_ORDER_FAULTS].map(|n| n.load(Ordering::Relaxed))
}

fn check_build_order_at_submission(list: &HostList, builds: Vec<Arc<AtomicBool>>) {
    let frame = crate::frame::current();
    list.defer_host(move || {
        if builds.iter().any(|sent| !sent.load(Ordering::Acquire)) {
            PT_BUILD_TRUST.broken(frame);
            let faults = PT_BUILD_ORDER_FAULTS.fetch_add(1, Ordering::Relaxed) + 1;
            if faults.is_power_of_two() {
                tracing::warn!(faults, "PT: a list that reads a scene was submitted before the scene's build; unsent scenes are refused until {ORDERED_FRAMES_TO_TRUST} frames in a row are in order");
            }
        } else if PT_BUILD_TRUST.ordered(frame) && PT_BUILD_ORDER_FAULTS.load(Ordering::Relaxed).is_power_of_two() {
            tracing::info!("PT: scene builds are submitted in order again; unsent scenes are read");
        }
    });
}

fn pt_build_ready(build: (u64, u32), submitted: bool, reader: u64, allow_unsent: bool) -> bool {
    build.0 != 0 && build.1 != 0 && (submitted || build.0 == reader || allow_unsent)
}

pub(crate) fn pt_lighting_scene(
    views: [u64; 2],
    roots: [u64; 2],
    near_radius: f32,
) -> Option<PtScene> {
    if !traceable_near_radius(near_radius) || roots.contains(&0) || roots[0] == roots[1] || views[0] == views[1] {
        return None;
    }
    for (handle, expected) in views.into_iter().zip(roots) {
        let view = crate::descriptor::view_safe(handle, false)?;
        if crate::descriptor::structure_address(&view)? != expected {
            return None;
        }
    }
    let guard = map_read();
    let map = guard.as_ref()?;
    let pinned = |root| PinnedTop::of(root, map.get(&root)?);
    let tops = [pinned(roots[0])?, pinned(roots[1])?];
    (tops[0].gpu != tops[1].gpu).then(|| PtScene { tops: Arc::new(tops), near_radius })
}

/// Near/far TLAS GPU addresses together with the exact pinned positions pool and
/// per-top instance-to-position array addresses from the same build.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PtUpscaledScene {
    pub(crate) near: u64,
    pub(crate) far: u64,
    pub(crate) tlas_roots: [u64; 2],
    pub(crate) tlas_builds: [u64; 2],
    pub(crate) pool: u64,
    pub(crate) near_positions: Option<u64>,
    pub(crate) far_positions: Option<u64>,
    pub(crate) near_radius: f32,
}

pub(crate) fn pt_upscale_scene_full(list: &HostList, scene: &PtScene) -> Option<PtUpscaledScene> {
    if held() {
        return None;
    }
    let ready = made()?;
    let mut unsent = Vec::new();
    for top in scene.tops.iter() {
        let submitted = top.submitted.load(Ordering::Acquire);
        if !pt_build_ready(top.pt_build, submitted, list.id(), top.built_before) {
            return None;
        }
        if !submitted && top.pt_build.0 != list.id() {
            unsent.push(top.submitted.clone());
        }
    }
    if !unsent.is_empty() && !PT_BUILD_TRUST.holds() {
        check_build_order_at_submission(list, unsent);
        return None;
    }
    let guard = map_read();
    let map = guard.as_ref()?;
    let mut ranges: [Option<Arc<Range>>; 2] = [scene.tops[0].range.clone(), scene.tops[1].range.clone()];
    let mut tlas_builds = [scene.tops[0].build_gen, scene.tops[1].build_gen];
    for (i, top) in scene.tops.iter().enumerate() {
        if let Some(now) = map.get(&top.root).filter(|now| now.gpu == top.gpu) {
            let fresh = PinnedTop::of(top.root, now)?;
            tlas_builds[i] = fresh.build_gen;
            if ranges[i].is_none() {
                ranges[i] = fresh.range.clone();
            }
            fresh.keep(list);
        }
        top.keep(list);
    }
    list.keep(&ready.copies._pool);
    list.note_rt_read();
    if !unsent.is_empty() {
        PT_UNSENT_SCENES.fetch_add(1, Ordering::Relaxed);
        check_build_order_at_submission(list, unsent);
    }
    let pool = ready.copies.gpu;
    let near_positions = ranges[0].as_ref().map(|r| pool + r.at);
    let far_positions = ranges[1].as_ref().map(|r| pool + r.at);
    Some(PtUpscaledScene {
        near: scene.tops[0].gpu,
        far: scene.tops[1].gpu,
        tlas_roots: [scene.tops[0].root, scene.tops[1].root],
        tlas_builds,
        pool,
        near_positions,
        far_positions,
        near_radius: scene.near_radius,
    })
}

pub(crate) fn pt_upscale_scene(list: &HostList, scene: &PtScene) -> Option<[u64; 2]> {
    let full = pt_upscale_scene_full(list, scene)?;
    Some([full.near, full.far])
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn ended_tlas_generations_release_their_holds_after_direct_and_compute_readers() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::ended_tlas_generations_release_their_holds_after_direct_and_compute_readers"),
        None,
        &[("LARP_PER_SLOT_VIEW_SWEEP", Some("1")), ("LARP_RT_TELEMETRY", Some("1"))],
        || {
            crate::bvh::set_hooked_for_test(true);
            let host = host().unwrap();
            let ready = ready().unwrap();
            let device = host.device.cast::<ID3D12Device5>().unwrap();
            let resource = make_empty(host, &device).unwrap();
            let lease = Arc::new(Lease::take(256).unwrap());
            let weak_lease = Arc::downgrade(&lease);
            let holds = Arc::new(Holds {
                buffers: vec![lease.resource.clone()], leases: vec![lease], spans: vec![], chunk_holds: vec![],
            });
            let old_holds = Arc::downgrade(&holds);
            let gpu = unsafe { resource.GetGPUVirtualAddress() };
            let dest = 0x7100_0000_0000;
            let generation = BUILD_GEN.fetch_add(1, Ordering::Relaxed);
            let old = Shown {
                resource: resource.clone(), gpu, generation, span: None, holds: Some(holds.clone()),
            };
            heap_slots().get_or_insert_with(Slots::default).built.insert(dest, old);
            let structure = Structure {
                resource: resource.clone(), gpu, size: 256, lease: None, span: None, top: true,
                updatable: false, build_flags: 0, geom_sig: 0, holds: Some(holds), prev_holds: None,
                prev_span: None, build_gen: generation, range: None, ranges: None, compactable: false,
                own_compact_tracked: false, compacted: None, updated: None, decoded_ibs: None,
                pt_build: (0, 0), built_before: false, struct_gen: next_struct_gen(), record_id: 0,
                submitted: Arc::new(AtomicBool::new(true)),
            };
            map().get_or_insert_with(Default::default).insert(dest, structure);

            let heap = crate::descriptor::Registered::test_views(4);
            let heap_host = heap.host().unwrap();
            let handles = [0, 1, 2].map(|index| heap.handle(index).unwrap());
            let mut words = [0u32; 10];
            words[1] = 11;
            words[4] = dest as u32;
            words[5] = (dest >> 32) as u32;
            for (index, handle) in (0..).zip(handles) {
                heap.test_record(index, crate::descriptor::View::Shader(0, Some(words)));
                crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
            }
            assert_eq!(heap_host.test_kept_resource(0), Some(resource.clone()));

            begin_rt_reset_memory_census();
            assert_eq!(RESET_CENSUS.load(Ordering::Acquire), 3);
            let before = shown_memory();
            assert_eq!([before.slots, before.generations, before.resources, before.held_slabs], [3, 1, 1, 1]);
            assert!(before.held_slab_bytes > 0);

            let direct = crate::host::test_begin_in_flight();
            let compute = crate::host::test_begin_in_flight();
            end_at(dest);
            let (_, newer_token, rebuilt_token) = {
                let mut slots = heap_slots();
                let slots = slots.as_mut().unwrap();
                let newer = Shown {
                    resource: resource.clone(), gpu, generation: generation + 1, span: None, holds: None,
                };
                let heap_id = slots.by_handle[&handles[1]].3;
                let old = slots.register_handle(heap_id, handles[1], dest, Some(newer));
                let rebuilt = slots.by_handle.get_mut(&handles[2]).unwrap();
                let in_place = rebuilt.2.as_mut().unwrap();
                (in_place.generation, in_place.holds) = (generation + 1, None);
                let rebuilt_token = rebuilt.1;
                (old, slots.by_handle[&handles[1]].1, rebuilt_token)
            };
            let still_held = || {
                assert!(old_holds.upgrade().is_some() && weak_lease.upgrade().is_some());
                assert_eq!(heap_host.test_kept_resource(0), Some(resource.clone()));
            };
            sweep_ended_shown();
            let recorded_before = crate::host::test_begin_in_flight();
            for finished in [direct, compute] {
                crate::host::test_finish_in_flight(finished);
                sweep_ended_shown();
                still_held();
            }

            let later = crate::host::test_begin_in_flight();
            crate::host::test_finish_in_flight(recorded_before);
            sweep_stale_shown();
            assert_eq!(
                heap_host.test_kept_resource(0),
                Some(resource.clone()),
                "raw records alone cannot identify an ended TLAS"
            );
            sweep_ended_shown();
            assert_eq!(
                heap_host.test_kept_resource(0),
                Some(ready.empty.clone()),
                "submissions made after the TLAS ended put its release off forever"
            );
            assert!(old_holds.upgrade().is_some(), "a submission still in flight lost the TLAS it may trace");
            crate::host::retire(ResetBuilt(1));
            crate::host::test_finish_in_flight(later);
            let after = shown_memory();
            assert_eq!([after.slots, after.ended_waiting, after.held_slabs], [2, 0, 0]);
            assert_eq!(after.held_slab_bytes, 0);

            assert!(old_holds.upgrade().is_none() && weak_lease.upgrade().is_none());
            assert_eq!(heap_host.test_kept_resource(0), Some(ready.empty.clone()));
            let slots = heap_slots();
            for (index, token) in [(1, newer_token), (2, rebuilt_token)] {
                assert_eq!(heap_host.test_kept_resource(index), Some(resource.clone()));
                let newer = &slots.as_ref().unwrap().by_handle[&handles[index]];
                assert_eq!(newer.1, token);
                assert_eq!(newer.2.as_ref().unwrap().generation, generation + 1);
            }
        },
    );
}

#[test]
fn pt_scene_refuses_copies_empty_partitions_and_distrusted_unsent_lists() {
    for trust_unsent in [false, true] {
        assert!(!pt_build_ready((0, 2), true, 9, trust_unsent));
        assert!(!pt_build_ready((2, 0), true, 9, trust_unsent));
        assert!(pt_build_ready((9, 1), false, 9, trust_unsent));
        assert!(pt_build_ready((2, 1), true, 9, trust_unsent));
        assert_eq!(pt_build_ready((2, 1), false, 9, trust_unsent), trust_unsent);
    }
}

#[test]
fn build_trust_returns_after_eight_ordered_frames_in_a_row() {
    let trust = BuildTrust::new();
    assert!(trust.holds() && !trust.ordered(1), "trust that was never lost is not regained");
    trust.broken(10);
    assert!(!trust.ordered(10) && !trust.holds(), "the broken frame does not count");
    for frame in 11..18 {
        assert!(!trust.ordered(frame) && !trust.ordered(frame), "one frame counts once");
    }
    assert!(!trust.holds());
    trust.broken(18);
    for frame in 19..26 {
        assert!(!trust.ordered(frame));
    }
    assert!(!trust.holds(), "a fault starts the count again");
    assert!(trust.ordered(26));
    assert!(trust.holds());
}

#[cfg(test)]
fn record_test_scene(rt: &Ready, list: &HostList, instances: &ID3D12Resource, roots: [u64; 2]) -> PtScene {
    let instances_gpu = unsafe { instances.GetGPUVirtualAddress() };
    list.keep(instances);
    let jobs = roots.map(|dest| {
        let mut job = Job {
            dest,
            top: true,
            flags: 0,
            count: 1,
            geometries: Vec::new(),
            decodes: Vec::new(),
            decode_keys: Vec::new(),
            cached_ibs: None,
            positions: Vec::new(),
            transforms: Vec::new(),
            instances: Some((instances_gpu, 0, None)),
            array: None,
            info: Default::default(),
            block: None,
            span: None,
            scratch: None,
            scratch_buffer: None,
            posts: Vec::new(),
            early_refused: false,
            own_compaction: false,
            ptlas_fallback: false,
            unplaced: false,
            #[cfg(feature = "diagnostics")]
            described: Vec::new(),
            #[cfg(feature = "diagnostics")]
            sources: Vec::new(),
        };
        size_job(rt, &mut job);
        job
    });
    record_jobs(rt, list, Vec::from(jobs), false, false, false);

    let guard = map_read();
    let map = guard.as_ref().expect("recorded top levels");
    PtScene {
        tops: Arc::new(roots.map(|root| PinnedTop::of(root, &map[&root]).unwrap())),
        near_radius: 250.0,
    }
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_scene_reads_on_graphics_wait_for_the_compute_queue_that_built_it() {
    crate::cardmem::isolated_gpu_test(
        concat!(module_path!(), "::pt_scene_reads_on_graphics_wait_for_the_compute_queue_that_built_it"),
        None,
        || {
            use crate::host::wait_test_support::{QueueGate, queue_state};
            use crate::queues::{COMPUTE, GRAPHICS};

            crate::bvh::set_hooked_for_test(true);
            let host = host().expect("D3D12 host");
            let rt = ready().expect("D3D12 ray tracing");
            let (instances, mapped) = host.upload_buffer(crate::hostmem::Pool::RayTracing, 64).unwrap();
            let inactive_instance = [0u8; 64];
            crate::host::write_mapped(mapped, inactive_instance.as_ptr(), inactive_instance.len());

            let send = |list: HostList, queue: usize| {
                list.mark_work();
                list.close();
                host.execute_late(vec![crate::list::Detached::own(Box::new(list))], vec![0], queue, [0; 2]);
                queue_state(host, queue).signalled
            };
            let gate = QueueGate::new(host, COMPUTE, std::time::Duration::from_secs(20));
            let builder = host.new_list_for(crate::allocators::COMPUTE).unwrap();
            let scene = record_test_scene(rt, &builder, &instances, [0x7100_0000_0000, 0x7200_0000_0000]);
            let built = send(builder, COMPUTE);
            assert!(scene.tops.iter().all(|top| top.submitted.load(Ordering::Acquire)));

            let free = send(host.new_list().unwrap(), GRAPHICS);
            host.wait_for_fence_test(GRAPHICS, free, 0);
            assert!(gate.is_closed(), "work without ray tracing waited for the build");

            let counts = pt_scene_order_counts();
            let reader = host.new_list().unwrap();
            assert!(pt_upscale_scene(&reader, &scene).is_some());
            let read = send(reader, GRAPHICS);
            std::thread::sleep(std::time::Duration::from_millis(200));
            assert!(gate.is_closed());
            assert!(queue_state(host, GRAPHICS).completed < read, "the reader ran before the build");
            assert!(queue_state(host, GRAPHICS).waited_for_other >= built);
            drop(gate);
            host.wait_for_fence_test(GRAPHICS, read, 0);
            assert!(queue_state(host, COMPUTE).completed >= built);
            assert_eq!(pt_scene_order_counts(), counts);
            unsafe { host.device.GetDeviceRemovedReason() }.expect("D3D12 device health");
        },
    );
}

#[test]
#[ignore = "requires a ray tracing tier 1.1 device"]
fn pt_scene_out_of_order_host_lists_fault_and_refuse_unsent_reads() {
    crate::cardmem::isolated_gpu_test(
        concat!(module_path!(), "::pt_scene_out_of_order_host_lists_fault_and_refuse_unsent_reads"),
        None,
        || {
            crate::bvh::set_hooked_for_test(true);
            let host = host().expect("D3D12 host");
            let rt = ready().expect("D3D12 ray tracing");
            let (instances, mapped) = host.upload_buffer(crate::hostmem::Pool::RayTracing, 64).unwrap();
            let inactive_instance = [0u8; 64];
            crate::host::write_mapped(mapped, inactive_instance.as_ptr(), inactive_instance.len());
            let roots = [0x7100_0000_0000, 0x7200_0000_0000];

            let record = |list: &HostList| record_test_scene(rt, list, &instances, roots);

            let initial = host.new_list().unwrap();
            let first_scene = record(&initial);
            assert!(first_scene.tops.iter().all(|top| !top.built_before));

            let reader = host.new_list().unwrap();
            assert!(pt_upscale_scene(&reader, &first_scene).is_none(), "first builds are still unsent");
            initial.close();
            host.execute(&[&initial]);

            let builder = host.new_list().unwrap();
            let scene = record(&builder);
            let addresses = scene.tops.each_ref().map(|top| top.gpu);
            assert_eq!(addresses, first_scene.tops.each_ref().map(|top| top.gpu));
            assert!(scene.tops.iter().all(|top| top.built_before && !top.submitted.load(Ordering::Acquire)));

            let [unsent, faults] = pt_scene_order_counts();
            assert_eq!(pt_upscale_scene(&reader, &scene), Some(addresses));
            assert_eq!(pt_scene_order_counts(), [unsent + 1, faults]);
            reader.close();
            builder.close();
            host.execute(&[&reader]);

            assert_eq!(pt_scene_order_counts(), [unsent + 1, faults + 1], "reader submitted before builder");
            let later = host.new_list().unwrap();
            assert!(pt_upscale_scene(&later, &scene).is_none(), "further unsent reads are refused");
            host.execute(&[&builder]);
            assert_eq!(pt_upscale_scene(&later, &scene), Some(addresses));
            later.close();
            host.execute(&[&later]);

            for frame in 0..ORDERED_FRAMES_TO_TRUST {
                crate::frame::begin_next();
                let [builder, reader] = [host.new_list().unwrap(), host.new_list().unwrap()];
                let scene = record(&builder);
                assert!(pt_upscale_scene(&reader, &scene).is_none(), "ordered frame {frame} is only watched");
                builder.close();
                reader.close();
                host.execute(&[&builder, &reader]);
            }
            crate::frame::begin_next();
            let [builder, reader] = [host.new_list().unwrap(), host.new_list().unwrap()];
            let scene = record(&builder);
            assert!(pt_upscale_scene(&reader, &scene).is_some(), "ordered frames restore unsent reads");
            builder.close();
            reader.close();
            host.execute(&[&builder, &reader]);
            assert_eq!(pt_scene_order_counts(), [unsent + 2, faults + 1]);
            unsafe { host.device.GetDeviceRemovedReason() }.expect("D3D12 device health");
        },
    );
}

const HOLD_GAP: u64 = 30;
const HOLD_WORLD_BUILDS: u64 = 256;
const RDNA2_HOLD_FRAMES: u64 = 60;

static WORLD_BUILDS: AtomicU64 = AtomicU64::new(0);

struct WorldHold {
    start: AtomicU64,
    last: AtomicU64,
    last_builds: AtomicU64,
}

impl WorldHold {
    const fn new() -> Self {
        Self { start: AtomicU64::new(0), last: AtomicU64::new(u64::MAX), last_builds: AtomicU64::new(0) }
    }

    fn holds(&self, now: u64, builds: u64, frames: u64) -> bool {
        if frames == 0 {
            return false;
        }
        let last = self.last.load(Ordering::Acquire);
        if last != now {
            let loaded = builds.saturating_sub(self.last_builds.load(Ordering::Relaxed)) >= HOLD_WORLD_BUILDS;
            if last == u64::MAX || (now > last.saturating_add(HOLD_GAP) && loaded) {
                self.start.store(now, Ordering::Relaxed);
            }
            self.last_builds.store(builds, Ordering::Relaxed);
            self.last.store(now, Ordering::Release);
        }
        now < self.start.load(Ordering::Relaxed).saturating_add(frames)
    }
}

fn hold_frames_for(raw: Option<&str>, rdna2: bool) -> u64 {
    raw.and_then(|value| value.trim().parse().ok()).unwrap_or(if rdna2 { RDNA2_HOLD_FRAMES } else { 0 })
}

fn hold_frames() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    if let Some(&frames) = FRAMES.get() {
        return frames;
    }
    let Some(host) = crate::host::host_if_initialized() else { return 0 };
    *FRAMES.get_or_init(|| {
        let rdna2 = host.is_rdna2();
        let frames = hold_frames_for(std::env::var("LARP_RT_HOLD_FRAMES").ok().as_deref(), rdna2);
        if frames > 0 {
            tracing::info!(
                frames,
                rdna2,
                "host ray tracing: the first traced frames of a world are dropped (LARP_RT_HOLD_FRAMES)"
            );
        }
        frames
    })
}

fn held() -> bool {
    static HOLD: WorldHold = WorldHold::new();
    let frames = hold_frames();
    frames > 0 && HOLD.holds(crate::frame::current(), WORLD_BUILDS.load(Ordering::Relaxed), frames)
}

// ---- the prebuilt structures' buffers ----

/// The size of a [`Slab`]. Structures are ranges of it on 256 bytes, so a structure costs its
/// own bytes and not the 64 KiB a buffer of its own is placed on; one slab is one piece of a heap of
/// `crate::heaps` (made and released without the kernel's allocation). Not measured: the sizes
/// of the prebuilt structures alive (the report gives their bytes against the slabs').
const SLAB: u64 = 4 << 20;
const LOW_END_SLAB: u64 = 2 << 20;

fn slab_size() -> u64 {
    if crate::heaps::low_end(crate::heaps::dedicated()) { LOW_END_SLAB } else { SLAB }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlabPool {
    Staging,
    Compact,
}
/// A buffer of the layer's in the structures' state that prebuilt structures lie in, several to
/// it, each in a range on 256 bytes (D3D12's alignment of a structure's address) ([`Lease`]).
const OVERSIZED_SPARE_CAP: usize = 4;
const LOW_END_OVERSIZED_SPARE_CAP: usize = 0;

fn oversized_spare_cap_for(dedicated: u64) -> usize {
    if crate::heaps::low_end(dedicated) {
        LOW_END_OVERSIZED_SPARE_CAP
    } else {
        OVERSIZED_SPARE_CAP
    }
}

fn oversized_spare_cap() -> usize {
    oversized_spare_cap_for(crate::heaps::dedicated())
}

const OVERSIZED_SPARE_BYTES: u64 = 32 << 20;

fn oversized_spare_fits(kept: impl ExactSizeIterator<Item = u64>, count_cap: usize, len: u64) -> bool {
    kept.len() < count_cap
        && len <= OVERSIZED_SPARE_BYTES.saturating_sub(kept.sum())
}

/// Rounds a dedicated oversized staging slab (`len > regular_slab / 2`) up with modest growth
/// headroom so small per-frame BLAS size changes reuse the slab in place instead of churning slabs.
fn oversized_slab_capacity(len: u64, regular_slab: u64) -> u64 {
    let aligned = len.max(1).next_multiple_of(256);
    let step = (regular_slab / 8).clamp(256 << 10, 512 << 10);
    let padded = aligned.saturating_add(aligned / 8);
    padded.checked_next_multiple_of(step).unwrap_or(aligned)
}

/// Backing slab allocation size and dedicated-slab flag for a 256-byte aligned request `len`.
/// Growth headroom applies only to `SlabPool::Staging`; `SlabPool::Compact` holds static
/// compacted BLAS copies that never grow and therefore allocates exact `len`.
fn slab_alloc_size(pool: SlabPool, len: u64, regular_slab: u64) -> (u64, bool) {
    let oversized = len > regular_slab / 2;
    let whole = if !oversized {
        regular_slab
    } else if pool == SlabPool::Staging {
        oversized_slab_capacity(len, regular_slab)
    } else {
        len
    };
    (whole, oversized)
}

/// Best-fit index into an oversized spare list for `len` (within 2x capacity to avoid waste).
fn pick_oversized_spare<T>(spares: &[T], len: u64, cap_of: impl Fn(&T) -> u64) -> Option<usize> {
    let max_cap = len.saturating_mul(2);
    spares
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let cap = cap_of(s);
            (cap >= len && cap <= max_cap).then_some((i, cap))
        })
        .min_by_key(|&(_, cap)| cap)
        .map(|(i, _)| i)
}

struct Slab {
    resource: ID3D12Resource,
    gpu: u64,
    len: u64,
    free: Runs,
    /// Bytes leased.
    used: u64,
    /// Dedicated single-structure slab allocated for `len > slab_size() / 2`.
    dedicated: bool,
}

/// The slabs by the order they were made in, which is the order a range is looked for in: the
/// oldest fill first, and the newest are the first to empty and go.
struct Slabs {
    by_id: BTreeMap<u64, Slab>,
    next: u64,
    /// Leases alive and their bytes, for the report.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    leases: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    leased: u64,
    spares: Vec<Slab>,
    oversized_spares: Vec<Slab>,
    window: Option<(u64, u64)>,
}

impl Slabs {
    fn lease_in_place(&mut self, pool: SlabPool, len: u64) -> Option<Lease> {
        let regular = slab_size();
        if len > regular / 2 {
            // Compacted BLAS copies allocate exact dedicated slabs and never consume
            // oversized staging spares or regular full-size spares.
            if pool != SlabPool::Staging {
                return None;
            }
            if let Some(idx) = pick_oversized_spare(&self.oversized_spares, len, |b| b.len) {
                let spare = self.oversized_spares.swap_remove(idx);
                let room = spare.len;
                return self.lease_new(pool, spare, len, room);
            }
            if len <= regular
                && let Some(spare) = self.spares.pop()
            {
                let room = spare.len;
                return self.lease_new(pool, spare, len, room);
            }
            return None;
        }
        if let Some((id, at)) = self.by_id.iter_mut().find_map(|(&id, b)| b.free.take(len).map(|at| (id, at))) {
            return self.lease(pool, id, at, len, len);
        }
        let spare = self.spares.pop()?;
        self.lease_new(pool, spare, len, len)
    }

    fn lease_new(&mut self, pool: SlabPool, mut slab: Slab, len: u64, room: u64) -> Option<Lease> {
        slab.free = Runs::new(slab.len);
        slab.used = 0;
        let at = slab.free.take(room)?;
        let id = self.next;
        self.next += 1;
        self.by_id.insert(id, slab);
        self.lease(pool, id, at, len, room)
    }

    fn lease(&mut self, pool: SlabPool, id: u64, at: u64, len: u64, room: u64) -> Option<Lease> {
        let b = self.by_id.get_mut(&id)?;
        b.used += room;
        let (resource, gpu) = (b.resource.clone(), b.gpu + at);
        self.leases += 1;
        self.leased += len;
        Some(Lease { pool, slab: id, at, len, room, resource, gpu, compacting: std::sync::atomic::AtomicU32::new(0) })
    }

    fn keep_spare(&mut self, pool: SlabPool, slab: Slab) -> Option<Slab> {
        let in_window = self.window.is_some_and(|(base, len)| meets(slab.gpu, slab.len, base, len));
        if !slab.dedicated && slab_size() == SLAB && slab.len == SLAB && !in_window && self.spares.len() < spare_slabs() {
            self.spares.push(slab);
            None
        } else if pool == SlabPool::Staging
            && slab.dedicated
            && !in_window
            && oversized_spare_fits(self.oversized_spares.iter().map(|b| b.len), oversized_spare_cap(), slab.len)
        {
            self.oversized_spares.push(slab);
            None
        } else {
            Some(slab)
        }
    }

    fn drain_spares(&mut self) -> Vec<Slab> {
        let mut out = std::mem::take(&mut self.spares);
        out.extend(std::mem::take(&mut self.oversized_spares));
        out
    }
}

/// Drains idle RT transient UAV and live-table spare buffers under VRAM pressure (#87).
fn drain_idle_rt_spares() -> (Vec<ID3D12Resource>, u64) {
    let mut released = Vec::new();
    let mut bytes = 0u64;
    for pool in [&TRANSIENT_SRV_SPARES, &TRANSIENT_UAV_SPARES] {
        let drained = {
            let mut g = pool.lock().unwrap_or_else(|e| e.into_inner());
            bytes = bytes.saturating_add(g.1);
            g.1 = 0;
            std::mem::take(&mut g.0)
        };
        released.extend(drained.into_iter().map(|s| s.resource));
    }
    let live = {
        let mut spares = LIVE_SPARES.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *spares)
    };
    for s in live {
        bytes = bytes.saturating_add(s.cap);
        released.push(s.resource);
    }
    (released, bytes)
}

/// Periodic 1 Hz sweep hook (`host::sweep`): releases empty spare RT slabs and
/// idle transient/live RT buffers whenever VRAM approaches or exceeds the card budget target (#87).
pub(crate) fn trim_spare_slabs() {
    let tight = crate::cardmem::figures().is_some_and(|f| f.idle_trim_due());
    if !tight {
        return;
    }
    for pool in [SlabPool::Staging, SlabPool::Compact] {
        let released = slabs(pool).drain_spares();
        if !released.is_empty() {
            C[C_SLABS_RELEASED].fetch_add(released.len() as u64, Ordering::Relaxed);
            crate::host::retire_release_many(released.into_iter().map(|b| (b.len as usize, b.resource)));
        }
    }
    let (spares, bytes) = drain_idle_rt_spares();
    if !spares.is_empty() {
        tracing::debug!(
            buffers = spares.len(),
            mb = bytes >> 20,
            "host ray tracing: trimmed idle transient/live spare buffers under VRAM pressure (#87)"
        );
        crate::host::retire_release_many(spares.into_iter().map(|resource| (0, resource)));
    }
}

fn meets(gpu: u64, width: u64, base: u64, len: u64) -> bool {
    gpu < base + len && base < gpu + width
}

fn spare_slabs() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| parse_spare_slabs(std::env::var("LARP_RT_SPARE_SLABS").ok().as_deref()))
}

const SPARE_SLABS_DEFAULT: usize = 4;

fn parse_spare_slabs(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok()).map_or(SPARE_SLABS_DEFAULT, |n| n.min(32))
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slabs {}

const EMPTY_SLABS: Slabs = Slabs {
    by_id: BTreeMap::new(),
    next: 0,
    leases: 0,
    leased: 0,
    spares: Vec::new(),
    oversized_spares: Vec::new(),
    window: None,
};
static SLABS_STAGING: Mutex<Slabs> = Mutex::new(EMPTY_SLABS);
static SLABS_COMPACT: Mutex<Slabs> = Mutex::new(EMPTY_SLABS);

fn slabs(pool: SlabPool) -> std::sync::MutexGuard<'static, Slabs> {
    let pool = match pool {
        SlabPool::Staging => &SLABS_STAGING,
        SlabPool::Compact => &SLABS_COMPACT,
    };
    pool.lock().unwrap_or_else(|e| e.into_inner())
}

/// A structure's range of a [`Slab`]: its bytes are free again when its last holder drops it.
/// The holders are the structure and every top level built while the structure was alive
/// ([`Holds`]), with the lists that built or bound such a top level until their reset. So a
/// range is another structure's only once no top level that could name the first stands or is
/// in a list not yet run: when the title takes a resource's memory back relative to the last
/// top level that named its structure was not read in the title, so the layer does not rest on
/// it (the positions' copies are held the same way, [`Range`]).
///
/// A slab whose last range is given back leaves [`SLABS_STAGING`] and its buffer is let go once the
/// submissions in flight have run (`crate::host::retire`).
struct Lease {
    pool: SlabPool,
    slab: u64,
    at: u64,
    /// Requested 256-byte aligned structure size (never inflated by slab headroom).
    len: u64,
    /// Reserved capacity inside `slab` (`== slab.len` on dedicated/whole-slab leases,
    /// `== len` on suballocated leases), used for in-place staging reuse checks and slab accounting.
    room: u64,
    resource: ID3D12Resource,
    /// The range's card address.
    gpu: u64,
    /// Active recorded/in-flight auto-compaction copies reading this lease; while > 0,
    /// Phase C must not reuse this lease in place for a rehydrate/update.
    compacting: std::sync::atomic::AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Lease {}
// SAFETY: D3D12 objects are free-threaded and `Lease` fields are immutable after creation.
unsafe impl Sync for Lease {}

impl Lease {
    /// A range for a structure of `size` bytes: in the first slab with room, else in a new one;
    /// over half the slab size, a slab of its own.
    fn take(size: u64) -> Option<Lease> {
        Self::take_in(SlabPool::Staging, size)
    }

    fn take_in(pool: SlabPool, size: u64) -> Option<Lease> {
        let len = size.max(1).next_multiple_of(256);
        if let Some(lease) = slabs(pool).lease_in_place(pool, len) {
            return Some(lease);
        }
        let regular = slab_size();
        let (whole, oversized) = slab_alloc_size(pool, len, regular);
        let Some((resource, _)) = structure_buffer_in(whole, "ray tracing prebuilt structures", false, crate::heaps::Kind::CardSlabs) else {
            return slabs(pool).lease_in_place(pool, len);
        };
        crate::host::name(&resource, || "host ray tracing: prebuilt structures".into());
        // SAFETY: a live buffer.
        let gpu = unsafe { resource.GetGPUVirtualAddress() };
        C[C_SLABS_MADE].fetch_add(1, Ordering::Relaxed);
        let made = Slab { resource, gpu, len: whole, free: Runs::new(whole), used: 0, dedicated: oversized };
        let room = if oversized { whole } else { len };
        let (lease, unused) = {
            let mut s = slabs(pool);
            match s.lease_in_place(pool, len) {
                Some(lease) => {
                    let unused = s.keep_spare(pool, made);
                    (Some(lease), unused)
                }
                None => (s.lease_new(pool, made, len, room), None),
            }
        };
        if let Some(b) = unused {
            C[C_SLABS_RELEASED].fetch_add(1, Ordering::Relaxed);
            crate::host::retire_release(b.len as usize, b.resource);
        }
        lease
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let emptied = {
            let mut s = slabs(self.pool);
            s.leases -= 1;
            s.leased -= self.len;
            let empty = match s.by_id.get_mut(&self.slab) {
                Some(b) => {
                    b.free.give(self.at, self.room);
                    b.used -= self.room;
                    b.used == 0
                }
                None => false,
            };
            if empty { s.by_id.remove(&self.slab).and_then(|b| s.keep_spare(self.pool, b)) } else { None }
        };
        if let Some(b) = emptied {
            C[C_SLABS_RELEASED].fetch_add(1, Ordering::Relaxed);
            crate::host::retire_release(b.len as usize, b.resource);
        }
    }
}

#[derive(Default)]
pub(crate) struct VramSnapshot {
    pub(crate) slab_bytes: u64,
    pub(crate) leased_bytes: u64,
    pub(crate) oversize_spares: usize,
    pub(crate) static_trace_refusals: u64,
    pub(crate) unflagged_compacts: u64,
}

static RESET_SERIAL: AtomicU64 = AtomicU64::new(0);
static RESET_CENSUS: AtomicU64 = AtomicU64::new(0);

pub fn begin_rt_reset_memory_census() {
    if !crate::rt_telemetry_dump::enabled() {
        return;
    }
    let reset = RESET_SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
    reset_memory_census(reset, "start");
    RESET_CENSUS.store(reset * 3, Ordering::Release);
}

#[derive(Default)]
struct ShownMemory {
    slots: usize,
    generations: usize,
    resources: usize,
    resource_bytes: u64,
    ended_waiting: usize,
    held_slabs: usize,
    held_slab_bytes: u64,
}

fn shown_memory() -> ShownMemory {
    let slots = heap_slots();
    let Some(slots) = slots.as_ref() else { return ShownMemory::default() };
    let width = |resource: &ID3D12Resource| unsafe { resource.GetDesc().Width };
    let mut generations = std::collections::HashSet::new();
    let mut resources = HashMap::new();
    let mut slabs = HashMap::new();
    let mut total = ShownMemory { ended_waiting: slots.ended.len(), ..Default::default() };
    for (dest, _, shown, _) in slots.by_handle.values() {
        let Some(shown) = shown.as_ref().filter(|shown| shown.generation != 0) else { continue };
        total.slots += 1;
        generations.insert((*dest, shown.generation));
        resources.entry(shown.resource.as_raw() as usize).or_insert_with(|| width(&shown.resource));
        let holds = shown.holds.iter();
        for lease in holds.flat_map(|h| h.leases.iter().chain(h.chunk_holds.iter().flat_map(|chunk| &chunk.leases))) {
            slabs.entry(lease.resource.as_raw() as usize).or_insert_with(|| width(&lease.resource));
        }
    }
    total.generations = generations.len();
    (total.resources, total.resource_bytes) = (resources.len(), resources.values().sum());
    (total.held_slabs, total.held_slab_bytes) = (slabs.len(), slabs.values().sum());
    total
}

#[inline(never)]
fn reset_memory_census(reset: u64, phase: &str) {
    let (blocks, block_bytes, whole_block_bytes) = {
        let blocks = blocks();
        let entries = &blocks.by_gpu;
        let whole = entries.values().filter(|block| block.sparse.is_none()).map(|block| block.width).sum::<u64>();
        (entries.len(), entries.values().map(|block| block.width).sum::<u64>(), whole)
    };
    let sparse = crate::sparse::rt_reset_memory();
    let shown = shown_memory();
    let (instance_arrays, instance_bytes) = {
        let arrays = arrays();
        (arrays.len(), arrays.values().map(|range| range.len).sum::<u64>())
    };
    let idle = [&TRANSIENT_SRV_SPARES, &TRANSIENT_UAV_SPARES].map(|pool| {
        let pool = pool.lock().unwrap_or_else(|e| e.into_inner());
        (pool.0.len(), pool.1)
    });
    let slabs = vram_snapshot();
    tracing::info!(
        reset, phase, blocks, block_bytes, whole_block_bytes, ?sparse,
        shown_slots = shown.slots, shown_generations = shown.generations, ended_waiting = shown.ended_waiting,
        shown_resources = shown.resources, shown_bytes = shown.resource_bytes,
        held_slabs = shown.held_slabs, held_slab_bytes = shown.held_slab_bytes,
        slab_bytes = slabs.slab_bytes, leased_bytes = slabs.leased_bytes,
        instance_arrays, instance_bytes, ?idle, scratch_max_bytes = SCRATCH_MOST.load(Ordering::Relaxed),
        "RT reset acceleration structure memory"
    );
    crate::hostmem::rt_reset_memory(reset, phase);
}

struct ResetBuilt(u64);

impl Drop for ResetBuilt {
    fn drop(&mut self) {
        reset_memory_census(self.0, "post_rebuild");
    }
}

pub(crate) fn vram_snapshot() -> VramSnapshot {
    let unflagged_compacts = {
        let _reporting = REPORTING.lock().unwrap_or_else(|e| e.into_inner());
        let index = DRIVING.iter().position(|&counter| counter == C_COMPACT_UNFLAGGED).unwrap();
        C[C_COMPACT_UNFLAGGED].load(Ordering::Relaxed) + REPORTED[index].load(Ordering::Relaxed)
    };
    let mut snapshot = VramSnapshot {
        static_trace_refusals: STATIC_TRACE_REFUSALS.load(Ordering::Relaxed),
        unflagged_compacts,
        ..VramSnapshot::default()
    };
    for pool in [SlabPool::Staging, SlabPool::Compact] {
        let slabs = slabs(pool);
        snapshot.slab_bytes += slabs.by_id.values().chain(&slabs.spares)
            .chain(&slabs.oversized_spares).map(|slab| slab.len).sum::<u64>();
        snapshot.leased_bytes += slabs.leased;
        snapshot.oversize_spares += slabs.oversized_spares.len();
    }
    snapshot
}

/// The slabs now: (leases, their bytes, slabs, their bytes, slabs of one structure each).
#[cfg(feature = "diagnostics")]
fn slab_counts() -> (u64, u64, usize, u64, usize) {
    let mut counts = (0, 0, 0, 0, 0);
    for pool in [SlabPool::Staging, SlabPool::Compact] {
        let s = slabs(pool);
        let all = || s.by_id.values().chain(&s.spares).chain(&s.oversized_spares);
        counts.0 += s.leases;
        counts.1 += s.leased;
        counts.2 += all().count();
        counts.3 += all().map(|b| b.len).sum::<u64>();
        counts.4 += s.by_id.values().filter(|b| b.len != slab_size()).count();
    }
    counts
}

// ---- the title's structure memory ----
//
// Lock order: the title's arena lock (taken inside its size and owns entries, `crate::bvh`)
// is never taken while a lock of this module is held; [`BLOCKS`] is taken alone, or before
// [`MAP`]'s ([`range_at`] lets it go first; [`freed`] takes them one after the other). A
// structure dropped under [`MAP`]'s lock gives its range back ([`SLABS_STAGING`], the
// positions' pool): those are taken after [`MAP`]'s there and never before it. The reserved
// buffers' lock (`crate::sparse`) comes after every lock of this module: a span is taken or
// dropped under any of them or none (a record, a range, what a top level holds or a heap slot
// shows dropped under its lock; [`placed`] takes one with [`BLOCKS`] let go), and that module
// takes none of this one's.

/// A block of structure memory the title asked for (`xmem_alloc_wc_256_or_break`): a host
/// buffer in the structures' state, named by its card address ([`BLOCKS`]). It is a reserved
/// buffer ([`Sparse`], chunks of [`BLOCK_CHUNK`]) mapped where structures lie ([`placed`]):
/// the title sizes the arena's block for all it may hold and a top level's for its capacity,
/// not its instance count, and a structure in it is named by its address there. Where a
/// reserved buffer cannot be made the block is made whole.
struct Block {
    resource: ID3D12Resource,
    /// The reserved buffer it is; `None` for a block made whole.
    sparse: Option<Arc<Sparse>>,
    /// The size the title asked for.
    len: u64,
    /// The buffer's bytes (the size on D3D12's or a heap piece's step, or on a reserved
    /// buffer's chunk).
    width: u64,
    /// The title's arena lies over it (seen when a build or copy was given a range of it).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    arena: bool,
}

/// The blocks alive by card address, and the addresses of blocks the title's own function made
/// where no buffer could be made (title memory: no structure is built there, and their free is
/// the title's).
struct Blocks {
    by_gpu: BTreeMap<u64, Block>,
    title: BTreeSet<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Blocks {}

static BLOCKS: Mutex<Blocks> = Mutex::new(Blocks { by_gpu: BTreeMap::new(), title: BTreeSet::new() });

fn blocks() -> std::sync::MutexGuard<'static, Blocks> {
    BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Buffers made one after another that met streamed memory's range, at most, before the
/// making is given up (a block or slab then has no buffer).
const ASIDE_MOST: usize = 16;

/// A device-local buffer of `size` bytes in the structures' state (`what` it is for, as
/// [`buffer`] logs it) whose card range does not meet the address range of streamed memory
/// (`crate::pager::meets_window`): one that does is kept aside until another is made, then
/// released (never named by anything, it goes at once), so that the next is not the same
/// range again. A structure in such a buffer is named by its card address, a prebuilt one by
/// its address in streamed memory: so no name is both, and the title's window test on a top
/// level's view address (`xmem_bvh_tlas_srv_init_q`, which rebases an address inside window
/// A) is never true. With `reserved`, a reserved buffer ([`Sparse`], chunks of
/// [`BLOCK_CHUNK`]; its card range is its whole size, and one set aside costs no memory) where
/// one can be made, else a whole one. `None` when no buffer could be made, or every one tried
/// met the range.
fn structure_buffer(size: u64, what: &'static str, reserved: bool) -> Option<(ID3D12Resource, Option<Arc<Sparse>>)> {
    structure_buffer_in(size, what, reserved, crate::heaps::Kind::Card)
}

fn structure_buffer_in(size: u64, what: &'static str, reserved: bool, kind: crate::heaps::Kind) -> Option<(ID3D12Resource, Option<Arc<Sparse>>)> {
    const STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    let mut aside = Vec::new();
    loop {
        let sparse = if reserved { Sparse::new(size, BLOCK_CHUNK, STATE, Class::Structures) } else { None };
        let made = match sparse {
            Some(s) => {
                crate::host::note_buffer(what, s.resource(), size);
                (s.resource().clone(), Some(s))
            }
            None => {
                if reserved {
                    crate::sparse::whole(Class::Structures);
                }
                (buffer_in(size, STATE, what, kind)?, None)
            }
        };
        // SAFETY: a live buffer.
        let (gpu, width) = unsafe { (made.0.GetGPUVirtualAddress(), made.0.GetDesc().Width) };
        if !crate::pager::meets_window(gpu, width) {
            return Some(made);
        }
        C[C_ASIDE].fetch_add(1, Ordering::Relaxed);
        if aside.len() >= ASIDE_MOST {
            tracing::warn!(
                tries = ASIDE_MOST + 1,
                size,
                "host ray tracing: every structure buffer made met streamed memory's address range; none is made"
            );
            return None;
        }
        aside.push(made);
    }
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer of `size` bytes in the
/// structures' state ([`structure_buffer`]), and its card address, the name the title uses for
/// the block from now on. The title's own function (`title`) makes it without host ray tracing
/// ([`ready`]), and where no buffer could be made: rather than a null the title breaks on,
/// title memory, in which every build is then refused as in no block of ours (counted, said
/// once), and whose free is the title's.
pub(crate) fn block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    if ready().is_none() {
        return title(size);
    }
    let Some((resource, sparse)) = structure_buffer(size, "ray tracing structure memory", true) else {
        C[C_BLOCKS_TITLE].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                size,
                "host ray tracing: no buffer for a block of the title's structure memory; the title's function makes it \
                 in title memory, and no structure is built in it"
            );
        });
        let at = title(size);
        if at != 0 {
            blocks().title.insert(at);
        }
        return at;
    };
    crate::host::name(&resource, || format!("host ray tracing: structure memory, {size} bytes"));
    // SAFETY: a live buffer.
    let (gpu, width) = unsafe { (resource.GetGPUVirtualAddress(), resource.GetDesc().Width) };
    blocks().by_gpu.insert(gpu, Block { resource, sparse, len: size, width, arena: false });
    C[C_BLOCKS_MADE].fetch_add(1, Ordering::Relaxed);
    tracing::trace!(at = format_args!("{gpu:#x}"), size, "host ray tracing: a block of the title's structure memory made");
    gpu
}

/// In place of `xmem_free_bvh(at)`: what the title gives back. True: the title's own function
/// runs after (it gives the address to the arena or the write-combined heap).
///
/// - A range the title's arena handed out (its owns entry, then its size entry not 0): the
///   record there ends, and the arena has the range back by the title's own free.
/// - A block of ours: the records in it end and its buffer is released once the submissions in
///   flight have run (`crate::host::retire`; a list or top level holding it keeps it until
///   then). The arena's block has the address of the first range the arena can hand out: the
///   arena's size entry tells them apart, 0 for its base when nothing is handed out there,
///   which is so whenever the title frees the block (at a re-creation after everything was
///   evicted, while the old arena is current; at the device's end, with the arena gone).
/// - A block the title's function made (no buffer): the title's.
/// - Anything else (no caller was found to pass one: a prebuilt entry's +0x20 is freed only
///   when the write-combined heap owns it, `xmem_bvh_deferred_free_list_flush_q`): counted,
///   its record (if any) ends, and the title's function does what it does with it.
///
/// Without host ray tracing nothing here was made, and the title's function runs.
pub(crate) fn freed(at: u64) -> bool {
    if at == 0 || made().is_none() {
        return true;
    }
    // The title's arena first: its entries take a lock of the title's.
    if crate::bvh::handed_out(at) != 0 {
        end_at(at);
        arrays_end(at, 1);
        return true;
    }
    let (block, title) = {
        let mut b = blocks();
        match b.by_gpu.remove(&at) {
            Some(block) => (Some(block), false),
            None => (None, b.title.remove(&at)),
        }
    };
    if let Some(block) = block {
        let ended_here: Vec<(u64, Structure)> = {
            let mut m = map();
            m.as_mut().map_or_else(Vec::new, |m| {
                let names: Vec<u64> = m.range(at..at + block.len).map(|(&a, _)| a).collect();
                names.into_iter().filter_map(|a| gone(m, a).map(|s| (a, s))).collect()
            })
        };
        for (name, s) in ended_here {
            ended(name, Some(s));
        }
        arrays_end(at, block.len);
        C[C_BLOCKS_RELEASED].fetch_add(1, Ordering::Relaxed);
        // (a reserved block's memory goes once no span of it is left either)
        crate::host::retire((block.resource, block.sparse));
        return false;
    }
    if !title {
        C[C_FREED_NEITHER].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "host ray tracing: the title frees structure memory at an address that is neither a range its arena \
                 handed out nor a block; the title's function frees it (the first 8 are said)"
            );
        }
        end_at(at);
        arrays_end(at, 1);
    }
    true
}

/// The block a structure the title allocated at `dest` lies in, and the size of the range the
/// title gave it: the arena's size entry for an address in the arena's block (0 for one it did
/// not hand out), the block's size for a block's own address, else 0; with the block's
/// reserved buffer and `dest`'s offset in it. `None`: in no block of ours. Calls the arena's
/// entries, which take a lock of the title's: with no lock of the layer held.
#[allow(clippy::type_complexity)]
/// Checked title range available at `dest` inside block `[base, base + block_len)`.
/// Returns `None` if `dest` lies outside the block or end arithmetic overflows.
fn checked_block_range(base: u64, block_len: u64, dest: u64, in_arena: bool, handed: u64) -> Option<u64> {
    let block_end = base.checked_add(block_len)?;
    if dest < base || dest >= block_end {
        return None;
    }
    let tail = block_end - dest;
    if in_arena {
        Some(handed.min(tail))
    } else if dest == base {
        Some(tail)
    } else {
        Some(0)
    }
}

fn range_at(dest: u64) -> Option<(ID3D12Resource, u64, Option<(Arc<Sparse>, u64)>)> {
    let in_arena = crate::bvh::in_arena(dest);
    let handed = if in_arena { crate::bvh::handed_out(dest) } else { 0 };
    let mut b = blocks();
    let (&base, block) = b.by_gpu.range_mut(..=dest).next_back()?;
    let range = checked_block_range(base, block.len, dest, in_arena, handed)?;
    if in_arena {
        block.arena = true;
    }
    Some((block.resource.clone(), range, block.sparse.clone().map(|s| (s, dest - base))))
}

/// Current title-owned byte range at `dest` verified against the expected backing block
/// resource identity. Missing, stale, or reallocated blocks yield `0` room.
/// Must be called with no `MAP` lock held (takes arena and `BLOCKS` locks).
fn verified_title_range(dest: u64, expected_block: &ID3D12Resource) -> u64 {
    use windows::core::Interface;
    range_at(dest)
        .filter(|(block, _, _)| block.as_raw() == expected_block.as_raw())
        .map_or(0, |(_, range, _)| range)
}

enum Placement {
    Block(ID3D12Resource, Option<Arc<Span>>),
    Slab,
}

fn needs_blas_slab(top: bool, range: u64, need: u64) -> bool {
    !top && range != 0 && need > range
}

fn update_needs_slab(top: bool, existing_in_slab: bool, range: u64, need: u64) -> bool {
    (!top && range != 0 && existing_in_slab) || needs_blas_slab(top, range, need)
}

#[cfg(test)]
#[test]
fn oversized_blas_uses_slab_only_for_a_valid_short_allocation() {
    assert!(needs_blas_slab(false, 39_168, 62_848));
    assert!(!needs_blas_slab(false, 62_848, 62_848));
    assert!(!needs_blas_slab(false, 0, 62_848));
    assert!(!needs_blas_slab(true, 39_168, 62_848));
}

/// Select backing for a valid title allocation. Reserved blocks need their tiles mapped
/// before recording. A BLAS can use a slab because TLAS instance translation resolves its
/// title address. A TLAS still needs to fit at its title address.
fn placed(dest: u64, need: u64, top: bool, what: &'static str, evict_now: bool) -> Option<Placement> {
    placed_with_hint(dest, need, top, false, what, evict_now)
}

fn placed_with_hint(
    dest: u64,
    need: u64,
    top: bool,
    existing_in_slab: bool,
    what: &'static str,
    evict_now: bool,
) -> Option<Placement> {
    let refuse = |why: Option<usize>| {
        if let Some(why) = why {
            C[why].fetch_add(1, Ordering::Relaxed);
        }
        if evict_now {
            map().as_mut().and_then(|m| gone(m, dest));
        }
        None
    };
    if !existing_in_slab
        && let Some((block, span)) = opt::kept_place(dest, need)
    {
        return Some(Placement::Block(block, span));
    }
    match range_at(dest) {
        None | Some((_, 0, _)) => refuse(Some(C_UNPLACED)),
        // TLAS instance translation already maps every BLAS name to its host GPU address.
        // Keep the title's valid allocation as the name and store oversized (or already
        // slab-backed) BLAS bytes in a slab.
        Some((_, range, _)) if update_needs_slab(top, existing_in_slab, range, need) => Some(Placement::Slab),
        Some((_, range, _)) if need > range => {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{dest:#x}"),
                    host = need,
                    range,
                    what,
                    "host ray tracing: a structure's host size is larger than the range the title gave it; refused \
                     (the first 8 are said)"
                );
            }
            refuse(Some(C_LARGER))
        }
        Some((block, _, None)) => Some(Placement::Block(block, None)),
        Some((block, _, Some((sparse, at)))) => match sparse.span(at, need) {
            Some(span) => Some(Placement::Block(block, Some(Arc::new(span)))),
            None => refuse(None),
        },
    }
}

/// Streamed memory's range `[base, base + len)` was reserved (`crate::pager::open`): a
/// structure buffer made before it, whose card range meets it, is counted and said (none is
/// expected: the title makes its structure memory after its pager's).
pub(crate) fn window_opened(base: u64, len: u64) {
    let blocks = blocks().by_gpu.iter().filter(|(g, b)| meets(**g, b.width, base, len)).count();
    let mut count = 0;
    for pool in [SlabPool::Staging, SlabPool::Compact] {
        let (slabs, gone) = {
            let mut s = slabs(pool);
            s.window = Some((base, len));
            let (mut gone, kept): (Vec<Slab>, Vec<Slab>) =
                std::mem::take(&mut s.spares).into_iter().partition(|b| meets(b.gpu, b.len, base, len));
            s.spares = kept;
            let (oversized_gone, oversized_kept): (Vec<Slab>, Vec<Slab>) =
                std::mem::take(&mut s.oversized_spares).into_iter().partition(|b| meets(b.gpu, b.len, base, len));
            s.oversized_spares = oversized_kept;
            gone.extend(oversized_gone);
            (s.by_id.values().filter(|b| meets(b.gpu, b.len, base, len)).count() + gone.len(), gone)
        };
        if !gone.is_empty() {
            C[C_SLABS_RELEASED].fetch_add(gone.len() as u64, Ordering::Relaxed);
            crate::host::retire_release_many(gone.into_iter().map(|b| (b.len as usize, b.resource)));
        }
        count += slabs;
    }
    let n = (blocks + count) as u64;
    if n > 0 {
        MET_AT_OPEN.fetch_add(n, Ordering::Relaxed);
        tracing::warn!(
            n,
            "host ray tracing: structure buffers made before streamed memory's range was reserved meet it"
        );
    }
}

/// The blocks alive: (the arena's: blocks, bytes; the others': blocks, bytes).
#[cfg(feature = "diagnostics")]
fn block_counts() -> (u64, u64, u64, u64) {
    let b = blocks();
    let (arena, other): (Vec<&Block>, Vec<&Block>) = b.by_gpu.values().partition(|b| b.arena);
    let bytes = |v: &[&Block]| v.iter().map(|b| b.width).sum::<u64>();
    (arena.len() as u64, bytes(&arena), other.len() as u64, bytes(&other))
}

// ---- heap slots ----
//
// Title view-heap slots that hold a structure view show, at the same host index, the host top
// level at that view's address: for programs that pick their structure from the heap by an
// index they read from memory. A top level's name is its card address and never changes, so
// a slot shows our empty top level until the first build there has run ([`Remake`], once per
// top level), and that address from then on; a build afterwards is in place and changes only
// what the slot keeps ([`shown_built`]). (Before the first build the address holds no
// structure D3D12 may trace; the title's window test leaves the view's address as it is.)

/// A top level, as a heap slot shows it and keeps it: its buffer, the span of its bytes in a
/// reserved block, and the bottom levels it holds.
#[derive(Clone)]
struct Shown {
    resource: ID3D12Resource,
    gpu: u64,
    generation: u64,
    span: Option<Arc<Span>>,
    holds: Option<Arc<Holds>>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct EndedShown {
    pub(crate) heap: u64,
    pub(crate) handle: u64,
    pub(crate) title: u64,
    token: u64,
    generation: u64,
}

/// The slots, by the title slot's handle: the title address of the top level its view names,
/// and what it shows (`None`: a null view, made before [`Ready`]).
#[derive(Default)]
struct Slots {
    next_token: u64,
    /// By handle: `(title_dest, reg_token, shown)`. Unique `reg_token` per registration
    /// prevents ABA deletion if a handle is rebound A -> B -> A while `HEAP_SLOTS` is unlocked.
    by_handle: HashMap<u64, (u64, u64, Option<Shown>, u64)>,
    /// By title address, the newest top level whose build has finished: what a slot shows.
    built: HashMap<u64, Shown>,
    /// Outstanding `Remake` publication tokens per destination; removed on completion or
    /// cancellation so ended/non-TLAS addresses never accumulate.
    pending: HashMap<u64, HashMap<u64, u64>>,
    ended: HashMap<EndedShown, Option<u64>>,
}

impl Slots {
    fn alloc_token(&mut self) -> u64 {
        self.next_token = self.next_token.wrapping_add(1).max(1);
        self.next_token
    }

    fn schedule_pending(&mut self, dest: u64, generation: u64) -> u64 {
        let tok = self.alloc_token();
        self.pending.entry(dest).or_default().insert(tok, generation);
        tok
    }

    fn take_pending(&mut self, dest: u64, tok: u64) -> bool {
        let Some(set) = self.pending.get_mut(&dest) else {
            return false;
        };
        let present = set.remove(&tok).is_some();
        if set.is_empty() {
            self.pending.remove(&dest);
        }
        present
    }

    fn cancel_pending(&mut self, dest: u64) {
        self.pending.remove(&dest);
    }

    fn end_generation(&mut self, dest: u64, generation: u64) -> Option<Shown> {
        if let Some(pending) = self.pending.get_mut(&dest) {
            pending.retain(|_, built| *built > generation);
            if pending.is_empty() {
                self.pending.remove(&dest);
            }
        }
        for (&handle, &(title, token, ref shown, heap)) in &self.by_handle {
            if title == dest
                && let Some(shown) = shown.as_ref().filter(|shown| (1..=generation).contains(&shown.generation))
            {
                self.ended.entry(EndedShown { heap, handle, title, token, generation: shown.generation }).or_default();
            }
        }
        if self.built.get(&dest).is_some_and(|shown| shown.generation <= generation) {
            return self.built.remove(&dest);
        }
        None
    }

    fn still_shows(&self, ended: EndedShown) -> bool {
        self.by_handle.get(&ended.handle).is_some_and(|&(title, token, ref shown, heap)| {
            (title, token, heap) == (ended.title, ended.token, ended.heap)
                && shown.as_ref().is_some_and(|shown| shown.generation == ended.generation)
        })
    }

    fn take_ended(&mut self, ended: EndedShown) -> Option<Shown> {
        if !self.still_shows(ended) {
            return None;
        }
        self.remove_stale_handle(ended.handle, ended.title, ended.token)
    }

    fn register_handle(&mut self, heap: u64, handle: u64, title: u64, shown: Option<Shown>) -> Option<Shown> {
        let tok = self.alloc_token();
        self.by_handle.insert(handle, (title, tok, shown, heap)).and_then(|(_, _, old, _)| old)
    }

    fn remove_stale_handle(&mut self, handle: u64, expected_title: u64, expected_tok: u64) -> Option<Shown> {
        if self
            .by_handle
            .get(&handle)
            .is_some_and(|&(title, tok, _, _)| title == expected_title && tok == expected_tok)
        {
            self.by_handle.remove(&handle).and_then(|(_, _, old, _)| old)
        } else {
            None
        }
    }

    fn displace_handle(&mut self, heap: u64, handle: u64) -> Option<Shown> {
        if self.by_handle.get(&handle).is_some_and(|entry| entry.3 == heap) {
            self.by_handle.remove(&handle).and_then(|(_, _, shown, _)| shown)
        } else {
            None
        }
    }

    fn detach_heap(&mut self, heap: u64) -> Vec<Shown> {
        self.by_handle.extract_if(|_, entry| entry.3 == heap)
            .filter_map(|(_, (_, _, shown, _))| shown)
            .collect()
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slots {}

static HEAP_SLOTS: Mutex<Option<Slots>> = Mutex::new(None);
static HAS_ENDED_SHOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn sweep_ended_shown() {
    if !HAS_ENDED_SHOWN.load(Ordering::Acquire) {
        return;
    }
    let candidates = {
        let mut slots = heap_slots();
        let Some(slots) = slots.as_mut() else { return };
        HAS_ENDED_SHOWN.store(false, Ordering::Release);
        std::mem::take(&mut slots.ended)
    };
    let deferred = crate::descriptor::host::sweep_ended_structure_slots(candidates);
    if !deferred.is_empty() {
        let mut slots = heap_slots();
        if let Some(slots) = slots.as_mut() {
            slots.ended.extend(deferred);
            HAS_ENDED_SHOWN.store(true, Ordering::Release);
        }
    }
}

pub(crate) fn still_shows(ended: EndedShown) -> bool {
    heap_slots().as_ref().is_some_and(|slots| slots.still_shows(ended))
}

pub(crate) fn take_ended_shown(ended: EndedShown) -> Option<impl Send> {
    heap_slots().as_mut()?.take_ended(ended)
}

fn heap_slots() -> std::sync::MutexGuard<'static, Option<Slots>> {
    HEAP_SLOTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The descriptor stripe has replaced this structure view. Its caller
/// retires the old holds outside the stripe, behind possible readers.
pub(crate) fn displaced_shown(heap: u64, handle: u64) -> Option<impl Send> {
    heap_slots().as_mut()?.displace_handle(heap, handle)
}

/// A destroyed descriptor heap can no longer have a title reader. Only
/// detach its registrations so reuse of the title address is harmless.
pub(crate) fn drop_heap_shown(heap: u64) {
    let old = heap_slots().as_mut().map(|slots| slots.detach_heap(heap));
    drop(old);
}

/// A slot whose title record disappeared might never be rewritten. Check
/// such slots even if no more TLAS builds or heap traversals are recorded.
#[inline(never)]
pub(crate) fn sweep_stale_shown() {
    let candidates: Vec<_> = heap_slots().as_ref().map(|slots| {
        slots.by_handle.iter().map(|(&handle, &(title, token, _, heap))| (heap, handle, title, token))
            .collect()
    }).unwrap_or_default();
    crate::descriptor::host::sweep_stale_structure_slots(&candidates);
}

pub(crate) fn take_stale_shown(heap: u64, handle: u64, title: u64, token: u64) -> Option<Option<impl Send>> {
    let mut slots = heap_slots();
    let slots = slots.as_mut()?;
    slots.by_handle.get(&handle).filter(|entry| (entry.0, entry.1, entry.3) == (title, token, heap))?;
    Some(slots.remove_stale_handle(handle, title, token))
}

/// Counts: remakes retired (at a build's submission), remakes run (when it finished), slots made
/// while the host side was not ready, dispatches of programs that read heap structures, those
/// dispatched while no slot showed a structure.
const H_RETIRED: usize = 0;
const H_RUN: usize = 1;
const H_UNREADY: usize = 2;
const H_DISPATCHES: usize = 3;
const H_NONE_SHOWN: usize = 4;
static H: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Makes the host slot at `at` for the title slot `handle`, which holds a structure view of the
/// top level at `title`: a structure view of the newest top level built there, else of our empty
/// one. What the slot keeps; `None` before [`Ready`] is made (the slot is made null, and made
/// again at the first bind of a program that reads it).
pub(crate) fn show(heap: u64, handle: u64, title: u64, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    let mut slots = heap_slots();
    let s = slots.get_or_insert_with(Slots::default);
    let shown = s.built.get(&title).cloned().or_else(|| {
        made().map(|r| Shown {
            resource: r.empty.clone(),
            gpu: r.empty_gpu,
            generation: 0,
            span: None,
            holds: None,
        })
    });
    let Some(shown) = shown else {
        H[H_UNREADY].fetch_add(1, Ordering::Relaxed);
        let old = s.register_handle(heap, handle, title, None);
        drop(slots);
        if let Some(old) = old { crate::host::retire(old); }
        return None;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: shown.gpu },
        },
    };
    let host = host()?;
    // SAFETY: a slot of our heap; a structure view names no resource.
    unsafe { host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at) };
    crate::shows::wrote(at, None, "as a structure's view");
    let resource = shown.resource.clone();
    // What it showed before goes once the submissions running now have finished.
    let old = s.register_handle(heap, handle, title, Some(shown));
    drop(slots);
    if let Some(old) = old {
        crate::host::retire(old);
    }
    Some(resource)
}

/// The top level at `dest` was built on `l` into `gpu` (its name), its bytes' span `span`: if
/// the slots of `dest` do not show it yet (its first build), they show it once `l`'s
/// submission has finished ([`Remake`]), the empty top level until then; else they keep what
/// it held before until `l`'s submission has finished ([`SwapShown`]), then swap to the new
/// bottom-level holds and retire the old ones. Deferring the in-place swap avoids dropping or
/// retiring the previous TLAS's BLAS buffers/heaps while lists recorded before `l` executes
/// still trace the old TLAS.
#[inline(never)]
fn shown_built(
    l: &HostList,
    dest: u64,
    resource: &ID3D12Resource,
    gpu: u64,
    span: &Option<Arc<Span>>,
    holds: &Option<Arc<Holds>>,
    build_gen: u64,
) -> Option<u64> {
    let token = {
        let map = map_read();
        let current = map.as_ref()?.get(&dest)?;
        if current.build_gen != build_gen {
            return None;
        }
        let mut s = heap_slots();
        let s = s.get_or_insert_with(Slots::default);
        if s.built.get(&dest).is_some_and(|b| b.gpu == gpu) {
            None
        } else {
            Some(s.schedule_pending(dest, build_gen))
        }
    };
    let Some(token) = token else {
        let span = span.clone();
        let holds = holds.clone();
        l.defer_host(move || {
            crate::host::retire(SwapShown {
                dest,
                gpu,
                span: span.clone(),
                holds: holds.clone(),
                build_gen,
            });
        });
        return None;
    };
    let shown = Shown {
        resource: resource.clone(), gpu, generation: build_gen, span: span.clone(), holds: holds.clone(),
    };
    l.defer_host(move || {
        H[H_RETIRED].fetch_add(1, Ordering::Relaxed);
        crate::host::retire(Remake { dest, token, shown: Some(shown.clone()), build_gen });
    });
    Some(token)
}

/// Clears `prev_holds` and `prev_span` on `MAP[dest]` when `entry.build_gen == build_gen`,
/// retiring any taken references outside the `MAP` lock.
fn clear_prev_for_gen(dest: u64, build_gen: u64) {
    let prev = map().as_mut().and_then(|m| {
        let entry = m.get_mut(&dest)?;
        (entry.build_gen == build_gen)
            .then(|| (entry.prev_holds.take(), entry.prev_span.take()))
    });
    if let Some((Some(old), span)) = prev {
        crate::host::retire((old, span));
    } else if let Some((None, Some(span))) = prev {
        crate::host::retire(span);
    }
}

/// Dropped when the submission that rebuilt an in-place top level has finished:
/// swaps `HEAP_SLOTS` to the new BLAS holds/span, retires the previous ones behind
/// any still-in-flight submissions, and releases `prev_holds`/`prev_span` on `MAP[dest]`.
struct SwapShown {
    dest: u64,
    gpu: u64,
    span: Option<Arc<Span>>,
    holds: Option<Arc<Holds>>,
    build_gen: u64,
}

impl Drop for SwapShown {
    fn drop(&mut self) {
        let mut retired_holds = Vec::new();
        let mut retired_spans = Vec::new();
        if let Some(s) = heap_slots().as_mut()
            && s.built.get(&self.dest).is_some_and(|b| b.gpu == self.gpu && b.generation < self.build_gen)
        {
            let shown = s.built.get_mut(&self.dest).into_iter().chain(
                s.by_handle
                    .values_mut()
                    .filter(|(t, _, _, _)| *t == self.dest)
                    .filter_map(|(_, _, now, _)| now.as_mut()),
            );
            for now in shown.filter(|n| n.gpu == self.gpu && n.generation < self.build_gen) {
                now.generation = self.build_gen;
                if let Some(old) = std::mem::replace(&mut now.holds, self.holds.clone()) {
                    retired_holds.push(old);
                }
                if let Some(old) = std::mem::replace(&mut now.span, self.span.clone()) {
                    retired_spans.push(old);
                }
            }
        }
        clear_prev_for_gen(self.dest, self.build_gen);
        for old in retired_holds {
            crate::host::retire(old);
        }
        for old in retired_spans {
            crate::host::retire(old);
        }
    }
}

/// Dropped when the submission that builds a top level has finished: the slots of `dest` show it,
/// unless its pending publication token was cancelled by a subsequent refusal or end.
struct Remake {
    dest: u64,
    token: u64,
    shown: Option<Shown>,
    build_gen: u64,
}

impl Drop for Remake {
    fn drop(&mut self) {
        let Some(shown) = self.shown.take() else { return };
        H[H_RUN].fetch_add(1, Ordering::Relaxed);
        let mut retired = Vec::new();
        let (handles, published) = {
            let mut s = heap_slots();
            let s = s.get_or_insert_with(Slots::default);
            if !s.take_pending(self.dest, self.token)
                || s.built.get(&self.dest).is_some_and(|old| old.generation >= self.build_gen)
            {
                retired.push(shown);
                (Vec::new(), false)
            } else {
                let mut handles = Vec::new();
                for (&handle, (title, _, now, _)) in &mut s.by_handle {
                    if *title != self.dest {
                        continue;
                    }
                    if now.as_ref().is_some_and(|old| old.gpu == shown.gpu) {
                        retired.extend(now.replace(shown.clone()));
                    } else {
                        handles.push(handle);
                    }
                }
                retired.extend(s.built.insert(self.dest, shown));
                (handles, true)
            }
        };
        if !retired.is_empty() {
            crate::host::retire(retired);
        }
        if !published {
            return;
        }
        clear_prev_for_gen(self.dest, self.build_gen);
        for handle in handles {
            if crate::descriptor::structure_view_at(handle) == Some(self.dest) {
                crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
            }
        }
    }
}

/// Invalidates stale heap descriptors and `built` state for a refused TLAS at `dest`, cancelling
/// all pending `Remake` publication tokens for `dest`. Active heap slots are remade to the empty
/// TLAS. Must be called with no `MAP` lock held.
fn invalidate_refused_tlas(dest: u64) {
    let (old, handles): (Option<Shown>, Vec<u64>) = {
        let mut s = heap_slots();
        let Some(s) = s.as_mut() else { return };
        s.cancel_pending(dest);
        let old = s.built.remove(&dest);
        let handles = s.by_handle
            .iter()
            .filter(|(_, (title, _, _, _))| *title == dest)
            .map(|(&h, _)| h)
            .collect();
        (old, handles)
    };
    if let Some(old) = old {
        crate::host::retire(old);
    }
    for handle in handles {
        if crate::descriptor::structure_view_at(handle) == Some(dest) {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
        }
    }
}

/// Removes staging post-build compaction slots belonging to a refused build so
/// `size_copied` never publishes a stale compacted size from an earlier build.
fn invalidate_post_slots(posts: &[u64]) {
    if posts.is_empty() {
        return;
    }
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    for &dest in posts {
        slots.remove(&dest);
    }
}

/// At a bind of a program that picks structures from the view heap (`shader_replace`, a
/// `.views` file's `heap` line) on `list`: the slots made before the host side was ready are
/// made, and the list keeps what every slot shows and the structure at its title address now
/// (an in-place rebuild changes what a top level holds). False before [`Ready`] is made: the
/// dispatch is dropped (counted for `hash`).
pub(crate) fn heap_structures(list: &HostList, hash: &str) -> bool {
    if made().is_none() || held() {
        count(hash, P_DROPPED);
        return false;
    }
    list.note_rt_read();
    H[H_DISPATCHES].fetch_add(1, Ordering::Relaxed);
    let unmade: Vec<(u64, u64)> = heap_slots()
        .as_ref()
        .map(|s| s.by_handle.iter().filter_map(|(&handle, (title, _, shown, _))| {
            shown.is_none().then_some((handle, *title))
        }).collect())
        .unwrap_or_default();
    for (handle, title) in unmade {
        if crate::descriptor::structure_view_at(handle) == Some(title) {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
        }
    }
    let mut titles: Vec<u64> = Vec::new();
    let mut shown = 0usize;
    if let Some(s) = heap_slots().as_ref() {
        for (title, _, now, _) in s.by_handle.values() {
            if let Some(now) = now {
                shown += 1;
                list.keep(&now.resource);
                keep_span(list, &now.span);
                if let Some(holds) = &now.holds {
                    keep_holds(list, holds);
                }
            }
            if !titles.contains(title) {
                titles.push(*title);
            }
        }
    }
    if let Some(m) = map_read().as_ref() {
        for title in &titles {
            if let Some(s) = m.get(title).filter(|s| s.top) {
                list.keep(&s.resource);
                keep_span(list, &s.span);
                if let Some(holds) = &s.holds {
                    keep_holds(list, holds);
                }
            }
        }
    }
    if shown == 0 {
        H[H_NONE_SHOWN].fetch_add(1, Ordering::Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                hash,
                "host ray tracing: a program that picks structures from the view heap is dispatched while no heap slot \
                 shows a structure: a slot its records name holds no structure view of the layer's"
            );
        });
    }
    true
}

/// The slots showing a host top level and the empty one, and the [`H`] counts.
#[cfg(feature = "diagnostics")]
fn heap_counts() -> [u64; 7] {
    let (mut host, mut empty) = (0u64, 0u64);
    let empty_gpu = made().map(|r| r.empty_gpu);
    if let Some(s) = heap_slots().as_ref() {
        for (_, _, now, _) in s.by_handle.values() {
            match now {
                Some(n) if Some(n.gpu) == empty_gpu => empty += 1,
                Some(_) => host += 1,
                None => {}
            }
        }
    }
    let h = |i: usize| H[i].load(Ordering::Relaxed);
    [host, empty, h(H_RETIRED), h(H_RUN), h(H_UNREADY), h(H_DISPATCHES), h(H_NONE_SHOWN)]
}

/// The pool's address ([`SLOT_POOL`]); `None` before [`Ready`] is made.
pub(crate) fn pool() -> Option<u64> {
    opt::pool_asked();
    Some(made()?.copies.gpu)
}

pub(crate) fn pool_buffer() -> Option<(ID3D12Resource, u64)> {
    #[cfg(test)]
    if let Some((pool, _, _)) = TEST_TOP.with_borrow(Clone::clone) {
        let start = unsafe { pool.GetGPUVirtualAddress() };
        return Some((pool, start));
    }
    opt::pool_asked();
    let copies = &made()?.copies;
    Some((copies._pool.clone(), copies.gpu))
}

/// The host address of the sites' counters (`larp_shader::emit::sites::SLOT_RT_COUNTS`).
pub(crate) fn counters() -> Option<u64> {
    made().map(|r| r.counts_gpu)
}

/// A listed program bound with its walks (its translation without queries).
pub(crate) fn walks_bound(hash: &str) {
    count(hash, P_WALKS_BOUND);
    if opt::said_here(opt::SAID_BOUND, hash) {
        return;
    }
    static SAID: std::sync::RwLock<Vec<String>> = std::sync::RwLock::new(Vec::new());
    if SAID.read().unwrap_or_else(|e| e.into_inner()).iter().any(|h| h == hash) {
        return;
    }
    let mut said = SAID.write().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|h| h == hash) {
        said.push(hash.to_owned());
        tracing::warn!(hash, "host ray tracing: a program with query sites runs with its walks (its translation says why)");
    }
}

/// A program that reads title memory by address and traces no host structure is bound for a
/// dispatch: one of the title's programs with a node test that is neither in the site table
/// nor replaced, whose walks read title memory where nothing
/// builds a structure. The first of each program is said once; diagnostics builds count the
/// dispatches by program for the report.
pub(crate) fn walks_unbuilt(hash: &str) {
    if !cfg!(feature = "diagnostics") && opt::said_here(opt::SAID_UNBUILT, hash) {
        return;
    }
    {
        static SAID: std::sync::RwLock<Vec<String>> = std::sync::RwLock::new(Vec::new());
        if !SAID.read().unwrap_or_else(|e| e.into_inner()).iter().any(|h| h == hash) {
            let mut said = SAID.write().unwrap_or_else(|e| e.into_inner());
            if !said.iter().any(|h| h == hash) {
                said.push(hash.to_owned());
                tracing::warn!(
                    hash,
                    "host ray tracing: a program runs with its walks of the console's structures, which nothing builds"
                );
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut u = UNBUILT.lock().unwrap_or_else(|e| e.into_inner());
        match u.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1 += 1,
            None => u.push((hash.to_owned(), 1)),
        }
    }
}

/// [`walks_unbuilt`]'s dispatches since the last report: program, count.
#[cfg(feature = "diagnostics")]
static UNBUILT: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

// ---- the hooks ----

/// Reads a `T` of title memory (fast in-place read with VEH fault backstop,
/// falling back to `host::read_into` only on fault — avoids thousands of
/// `ReadProcessMemory` kernel syscalls per frame reading CPU-side RT structs).
#[inline]
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if let Some(v) = opt::windowed(at) {
        return Some(v);
    }
    if at < 0x1_0000 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    if crate::safecopy::copy_known(at as *const u8, bytes.as_mut_ptr(), bytes.len()) {
        return Some(v);
    }
    crate::host::read_into(at as *const u8, bytes).then_some(v)
}

/// One structure of a call, as the host builds it.
struct Job {
    dest: u64,
    top: bool,
    flags: u32,
    count: u32,
    /// Bottom level: the geometry descriptions (host addresses).
    geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// Bottom level: packed index buffers to decode (geometry, source, triangles, corner swap).
    decodes: Vec<(usize, (u64, u64, u32), u32, bool)>,
    /// Cache keys aligned 1:1 with `decodes` for `ALLOW_UPDATE` / `PERFORM_UPDATE` BLASes.
    decode_keys: Vec<DecodedIbKey>,
    /// Cached decoded index-buffer resource retained through the BLAS build/update.
    cached_ibs: Option<Arc<CachedDecodedIbs>>,
    /// Bottom level: quantised positions (vertex format 16) to decode (geometry, source of the
    /// header and vertices, vertices, stride).
    positions: Vec<(usize, (u64, u64), u32, u32)>,
    /// Bottom level: each geometry's 3x4 transform (geometry, title address, its 48 bytes as
    /// read at the call), put in the list's upload memory where the build reads it
    /// ([`place_transforms`]). The title writes a transform only where it makes the record
    /// that holds it (`rt_MakeBvhRecord_Prebuild`, `rt_make_blob_bvh_record`,
    /// `rt_bvh_record_copy`), before it hands the record to the call, in memory of the
    /// coherent heap no object holds; nothing on the GPU but the builder reads it.
    transforms: Vec<(usize, u64, [u32; 12])>,
    /// Top level: the title's instance array (host address, its bias from 16 bytes, optional UAV-capable copy resource).
    instances: Option<(u64, u32, Option<ID3D12Resource>)>,
    /// Top level: its instance array's range ([`instance_array`]).
    array: Option<Arc<Range>>,
    /// The host's sizes of the structure, built in full ([`size_job`]).
    info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    /// A build's: the [`Block`] its destination lies in ([`placed`]). `None` for a rehydrate's
    /// (a prebuilt structure, in a [`Slab`]).
    block: Option<ID3D12Resource>,
    /// A build's in a reserved block: the span of its destination's bytes, and the bytes it was
    /// taken for ([`placed`]).
    span: Option<(Arc<Span>, u64)>,
    /// A build's: its range of the title's scratch buffer, the host address and the bytes
    /// ([`title_scratch`]). `None` for a rehydrate's: the title gives a rehydrate no scratch,
    /// and the layer's own is used.
    scratch: Option<(u64, u64)>,
    scratch_buffer: Option<ID3D12Resource>,
    /// Where the title asks for the structure's compacted size (its post-build
    /// descriptions' destinations).
    posts: Vec<u64>,
    /// True when `built()` refused this job early (`placed()` or `title_scratch()` failed)
    /// while preserving its exact ordered position, level, destination, and post-build targets
    /// for `record_jobs()` ordered refusal handling (P0-RT2).
    early_refused: bool,
    own_compaction: bool,
    ptlas_fallback: bool,
    unplaced: bool,
    /// Top level: the title's instance descriptions as read at the call, for the report.
    #[cfg(feature = "diagnostics")]
    described: Vec<[u32; 16]>,
    /// Bottom level: where each geometry's triangles are in title memory, for the report.
    #[cfg(feature = "diagnostics")]
    sources: Vec<Source>,
}

/// In place of the DLL's `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`:
/// the title's asks for compacted sizes (the descriptions' post-build information) are
/// answered from the host structures.
///
/// Each structure is built at its destination, in the block of the title's structure memory
/// it lies in, when its host size fits the range the title gave it ([`placed`], decided here,
/// where no lock of the layer is held: the arena's entries take a lock of the title's), with
/// the scratch the title gave it ([`title_scratch`]).
pub(crate) fn built(list: usize, count: u32, descs: *const u8) {
    let Some(ready) = ready() else { return };
    C[C_CALL_BUILDS].fetch_add(1, Ordering::Relaxed);
    let count = u64::from(count.min(4096));
    // The call's descriptions in one read ([`Records`]).
    let records = Records::read(descs as u64, count);
    // Every description's scratch address (+0x28): each build's range ends where the next of
    // the call begins.
    let scratches: Vec<u64> = (0..count).map(|i| records.u64(i, 0x28).unwrap_or(0)).collect();
    let ordered_scratches = ordered_scratch_addresses(&scratches);
    let mut jobs = Vec::new();
    for i in 0..count {
        let d = descs as u64 + i * 80;
        let Some(dest) = records.u64(i, 0).filter(|&a| a != 0) else { continue };
        let posts = post_asks(records.u32(i, 0x30), records.u64(i, 0x38));
        if let Some(mut job) = job(dest, d + 8) {
            job.posts = posts;
            size_job(ready, &mut job);
            if job.early_refused {
                jobs.push(job);
                continue;
            }
            // Persistent TLAS (`LARP_PTLAS=1`): fail closed to a normal non-ALLOW_UPDATE full
            // build BEFORE `placed_with_hint` if the destination room cannot fit ALLOW_UPDATE.
            if ready.ptlas_instances_pass().is_some() && job.top && job.flags & 0x20 == 0
                && range_at(dest).is_some_and(|(_, room, _)| room > 0 && room < job.info.ResultDataMaxSizeInBytes)
            {
                size_job_with(ready, &mut job, false);
                job.ptlas_fallback = true;
                ptlas::record_size_fallback();
                if job.early_refused {
                    jobs.push(job);
                    continue;
                }
            }
            // An update writes where its source stands and needs the source's bytes (D3D12: "the
            // memory requirement for the output acceleration structure is the same as in the
            // input"), not a full build's: the title updates a compacted structure in the range
            // it allocated at the compacted size. An update with no structure to update is made
            // a full build ([`record_jobs`]) and needs a full build's.
            let standing = (job.flags & 0x20 != 0)
                .then(|| {
                    map_read()
                        .as_ref()
                        .and_then(|m| m.get(&dest))
                        .filter(|s| s.top == job.top && s.updatable)
                        .map(|s| (s.size, s.lease.is_some()))
                })
                .flatten();
            let (need, existing_in_slab, what) = match standing {
                Some((size, in_slab)) => (size, in_slab, "an update"),
                None if job.flags & 0x20 != 0 => (job.info.ResultDataMaxSizeInBytes, false, "an update with no structure, a full build"),
                None => (job.info.ResultDataMaxSizeInBytes, false, "a build"),
            };
            let Some(placement) = placed_with_hint(dest, need, job.top, existing_in_slab, what, false) else {
                mark_job_early_refused(&mut job);
                job.unplaced = true;
                jobs.push(job);
                continue;
            };
            let Some((scratch_gpu, scratch_bytes, scratch_buffer)) =
                title_scratch(dest, scratches[i as usize], &ordered_scratches, false)
            else {
                mark_job_early_refused(&mut job);
                jobs.push(job);
                continue;
            };
            if ready.ptlas_instances_pass().is_some()
                && job.top
                && job.flags & 0x20 == 0
                && !job.ptlas_fallback
                && (scratch_bytes < job.info.UpdateScratchDataSizeInBytes
                    || scratch_bytes < job.info.ScratchDataSizeInBytes)
            {
                size_job_with(ready, &mut job, false);
                job.ptlas_fallback = true;
                ptlas::record_size_fallback();
                if job.early_refused {
                    jobs.push(job);
                    continue;
                }
            }
            if let Placement::Block(block, span) = placement {
                job.block = Some(block);
                job.span = span.map(|s| (s, need));
            }
            job.scratch = Some((scratch_gpu, scratch_bytes));
            job.scratch_buffer = Some(scratch_buffer);
            jobs.push(job);
        }
    }
    record(list, jobs, false);
}

/// The scratch the title gave the build of the structure at `dest`: its address `at` in the
/// title's scratch buffer (`rt_BuildBvhBatch_dup` hands each build of a batch the next range
/// of it, on 256 bytes, of the size its prebuild returned, the host's), as the host address
/// of the buffer's copy, and the bytes to the next build's range in the same call (`all`, the
/// sorted scratch addresses) or to the buffer's end. The title's buffer is memory the card
/// owns (`gbuf_new_rw_transient`: the alias pool or the write-combined heap), whose copy is a
/// buffer in the card's memory with unordered access that nothing copies in or out
/// (`crate::shadow`, `owned_copy`), kept by the list it is used on; between batches that
/// reuse the buffer the title puts an unordered access barrier, as on the console. Refused,
/// counted (the record at `dest` ends), when the description names no scratch, the address
/// is in no memory the card owns, or its host address is not on 256 bytes.
fn mark_job_early_refused(job: &mut Job) {
    job.early_refused = true;
    job.decodes.clear();
    job.decode_keys.clear();
    job.positions.clear();
    job.transforms.clear();
    job.instances = None;
    job.block = None;
    job.span = None;
    job.scratch = None;
}

pub(crate) fn takes_post_size(copy: &crate::shadow::Shadow, dest: u64) -> bool {
    copy.left(dest) >= 8 && !copy.owned() && !copy.uploaded()
}

fn title_scratch(dest: u64, at: u64, all: &[u64], evict_now: bool) -> Option<(u64, u64, ID3D12Resource)> {
    let refuse = |why: usize| {
        C[why].fetch_add(1, Ordering::Relaxed);
        if evict_now {
            map().as_mut().and_then(|m| gone(m, dest));
        }
        None
    };
    if at == 0 {
        return refuse(C_SCRATCH_NONE);
    }
    let Some(copy) = crate::shadow::find(at, 1).filter(|c| c.owned()) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "host ray tracing: a build's scratch is not in memory the card owns; refused"
            );
        });
        return refuse(C_SCRATCH_NOT_OWNED);
    };
    let left = copy.left(at);
    let range = scratch_range(all, at, left);
    let gpu = copy.gpu(at);
    // D3D12 wants a build's scratch on 256 bytes; the title's are (its cursor steps by 256 from
    // its buffer's start), so the host's are when the copy begins where the title's buffer does.
    if !gpu.is_multiple_of(256) {
        return refuse(C_SCRATCH_UNALIGNED);
    }
    let buffer = copy.buffer.clone();
    COPIES.with(|c| c.borrow_mut().push((copy, at, range)));
    Some((gpu, range, buffer))
}

fn ordered_scratch_addresses(addresses: &[u64]) -> std::borrow::Cow<'_, [u64]> {
    if addresses.is_sorted() {
        return std::borrow::Cow::Borrowed(addresses);
    }
    let mut sorted = addresses.to_vec();
    sorted.sort_unstable();
    std::borrow::Cow::Owned(sorted)
}

fn scratch_range(sorted: &[u64], at: u64, left: u64) -> u64 {
    let after = sorted.partition_point(|&address| address <= at);
    sorted.get(after).map_or(left, |&next| (next - at).min(left))
}

/// A call's 80-byte build descriptions at `at`, read in one go: their fields are taken from
/// those bytes, or, where the whole could not be read, each read alone as it is wanted.
struct Records {
    at: u64,
    words: Option<Vec<u64>>,
}

impl Records {
    fn read(at: u64, count: u64) -> Self {
        let mut words = vec![0u64; (count * 10) as usize];
        // SAFETY: plain data of that many bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 8) };
        let read = at >= 0x1_0000
            && !bytes.is_empty()
            && ((crate::perf_flags::rt_fast_read()
                && crate::safecopy::copy_known(at as *const u8, bytes.as_mut_ptr(), bytes.len()))
                || crate::host::read_into(at as *const u8, bytes));
        Records { at, words: read.then_some(words) }
    }

    /// The `u64` at `off` (on 8 bytes) of description `i`.
    fn u64(&self, i: u64, off: u64) -> Option<u64> {
        match &self.words {
            Some(w) => w.get((i * 10 + off / 8) as usize).copied(),
            None => read::<u64>(self.at + i * 80 + off),
        }
    }

    /// The `u32` at `off` (on 4 bytes) of description `i`.
    fn u32(&self, i: u64, off: u64) -> Option<u32> {
        match &self.words {
            Some(_) => self.u64(i, off & !7).map(|v| (v >> (8 * (off & 4))) as u32),
            None => read::<u32>(self.at + i * 80 + off),
        }
    }
}

/// The compacted-size asks of an 80-byte build description, by its post-build descriptions'
/// count (+0x30) and pointer (+0x38) (each D3D12's 16 bytes, the destination then the info
/// type); none where either could not be read. Asks of another type are counted and not
/// answered (the first of each type said once).
fn post_asks(n: Option<u32>, at: Option<u64>) -> Vec<u64> {
    let (Some(n), Some(at)) = (n, at) else { return Vec::new() };
    let mut asks = Vec::new();
    for p in 0..u64::from(n.min(16)) {
        // The destination and the info type, in one read.
        let Some([lo, hi, kind]) = read::<[u32; 3]>(at + p * 16) else { continue };
        let dest = u64::from(lo) | u64::from(hi) << 32;
        if dest == 0 {
            continue;
        }
        if kind == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE.0 as u32 {
            C[C_POST_ASKED].fetch_add(1, Ordering::Relaxed);
            asks.push(dest);
            continue;
        }
        C[C_POST_OTHER_TYPE].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&kind) {
            said.push(kind);
            tracing::warn!(
                kind,
                dest = format_args!("{dest:#x}"),
                "host ray tracing: the title asks for post-build information of a type other \
                 than the compacted size; not answered"
            );
        }
    }
    asks
}

const AMD_VENDOR_ID: u32 = 0x1002;
const INTEL_VENDOR_ID: u32 = 0x8086;

/// Whether to compact rehydrated static bottom levels after their build.
pub(crate) fn own_compaction() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let raw = std::env::var("LARP_RT_OWN_COMPACTION").ok();
    let dedicated = crate::heaps::dedicated();
    let vendor_id = crate::host::host_if_initialized().and_then(|h| h.is_amd().then_some(AMD_VENDOR_ID));
    if dedicated == 0 {
        return own_compaction_without_dedicated_memory(&ON, raw.as_deref());
    }
    *ON.get_or_init(|| {
        let on = switch_or(raw.as_deref(), own_compaction_default(vendor_id == Some(AMD_VENDOR_ID)));
        tracing::info!(
            on,
            amd = vendor_id == Some(AMD_VENDOR_ID),
            "host ray tracing: static BLAS compaction (LARP_RT_OWN_COMPACTION)"
        );
        on
    })
}

#[cold]
#[inline(never)]
fn own_compaction_without_dedicated_memory(on: &OnceLock<bool>, raw: Option<&str>) -> bool {
    let Some(host) = crate::host::host_if_initialized() else {
        return switch_or(raw, false);
    };
    *on.get_or_init(|| switch_or(raw, own_compaction_default(host.is_amd())))
}

fn own_compaction_default(amd: bool) -> bool {
    !amd && !crate::pix::gpu_capturer_loaded()
}

fn parse_switch_word(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

/// A switch's value read from the environment, `default` when unset or not a switch word.
fn switch_or(raw: Option<&str>, default: bool) -> bool {
    parse_switch_word(raw).unwrap_or(default)
}

#[cfg(test)]
#[test]
fn static_compaction_respects_explicit_overrides() {
    for unset in [None, Some(" "), Some("typo")] {
        assert!(switch_or(unset, true));
        assert!(!switch_or(unset, false));
    }
    for off in ["0", "off", " false ", "NO"] {
        assert!(!switch_or(Some(off), true));
    }
    for on in ["1", "on", " true ", "YES"] {
        assert!(switch_or(Some(on), false));
    }
}

#[cfg(test)]
#[test]
fn pre_tlas_guard_vendor_defaults_and_state_transitions() {
    assert!(names_unbuilt(Some(0x3_b214_0000)));
    assert!(!names_unbuilt(Some(0)));
    assert!(!names_unbuilt(None));

    // Vendor defaults: ON for AMD (0x1002) and Intel (0x8086); OFF for NVIDIA (0x10de), WARP, unknown.
    for unset in [None, Some(""), Some("auto"), Some(" AUTO "), Some("typo")] {
        assert!(drops_unbuilt_for(unset, Some(AMD_VENDOR_ID)), "AMD {unset:?}");
        assert!(drops_unbuilt_for(unset, Some(INTEL_VENDOR_ID)), "Intel {unset:?}");
        assert!(!drops_unbuilt_for(unset, Some(0x10de)), "NVIDIA {unset:?}");
        assert!(!drops_unbuilt_for(unset, Some(0x1414)), "WARP {unset:?}");
        assert!(!drops_unbuilt_for(unset, None), "None {unset:?}");
    }
    // Explicit env overrides win for every vendor.
    for vendor in [Some(AMD_VENDOR_ID), Some(INTEL_VENDOR_ID), Some(0x10de), None] {
        for on in ["1", "on", " true ", "YES"] {
            assert!(drops_unbuilt_for(Some(on), vendor), "{vendor:?} {on}");
        }
        for off in ["0", "off", " false ", "NO"] {
            assert!(!drops_unbuilt_for(Some(off), vendor), "{vendor:?} {off}");
        }
    }

    // State transition: before TLAS is built, AMD/Intel drop named views; null views keep empty TLAS;
    // once TLAS is built, all vendors bind the host TLAS.
    let tlas = Some(0x3_b214_0000);
    assert_eq!(resolve_structure_action(false, tlas, true), StructureAction::DropUnbuilt);
    assert_eq!(resolve_structure_action(false, tlas, false), StructureAction::BindEmpty);
    assert_eq!(resolve_structure_action(false, Some(0), true), StructureAction::BindEmpty);
    assert_eq!(resolve_structure_action(false, None, true), StructureAction::BindEmpty);
    assert_eq!(resolve_structure_action(true, tlas, true), StructureAction::BindHost);
    assert_eq!(resolve_structure_action(true, tlas, false), StructureAction::BindHost);
}

#[cfg(test)]
#[test]
fn only_rdna2_holds_traced_frames_unless_asked() {
    for unset in [None, Some(""), Some("auto"), Some("-1")] {
        assert_eq!(hold_frames_for(unset, true), 60, "{unset:?}");
        assert_eq!(hold_frames_for(unset, false), 0, "{unset:?}");
    }
    for rdna2 in [true, false] {
        assert_eq!(hold_frames_for(Some("0"), rdna2), 0);
        assert_eq!(hold_frames_for(Some(" 90 "), rdna2), 90);
    }
}

#[cfg(test)]
#[test]
fn a_world_entry_holds_traced_frames_and_a_menu_does_not() {
    let hold = WorldHold::new();
    assert!((0..1000).all(|frame| !hold.holds(frame, frame * 1000, 0)));
    assert!((500..560).all(|frame| hold.holds(frame, 4000, 60)));
    assert!((560..700).all(|frame| !hold.holds(frame, 4000, 60)));

    assert!(!hold.holds(730, 4000 + 255, 60));
    assert!(!hold.holds(760, 4255 + 1000, 60));
    assert!(!hold.holds(791, 5255 + 255, 60));

    assert!(hold.holds(822, 5510 + 256, 60));
    assert!(hold.holds(822, 5510 + 256, 60));
    assert!((823..882).all(|frame| hold.holds(frame, 9000, 60)));
    assert!(!hold.holds(882, 9000, 60));
}

#[cfg(test)]
#[test]
fn spare_slabs_default_to_four_and_are_capped() {
    assert_eq!(parse_spare_slabs(None), 4);
    assert_eq!(parse_spare_slabs(Some("x")), 4);
    assert_eq!(parse_spare_slabs(Some("0")), 0);
    assert_eq!(parse_spare_slabs(Some(" 6 ")), 6);
    assert_eq!(parse_spare_slabs(Some("999")), 32);
}

/// A submitted owned build: (title address, original lease, recording generation).
type PendingCompact<L> = (u64, Weak<L>, u64);
static PENDING_COMPACT: Mutex<VecDeque<PendingCompact<Lease>>> = Mutex::new(VecDeque::new());

const COMPACT_STATIC_EVERY: u64 = 4;
const COMPACT_STATIC_MAX_BYTES: u64 = 16 << 20;
const COMPACT_STATIC_MAX_COUNT: usize = 64;

/// Candidate entry ready to be compacted: `(title_addr, old_lease, expected_record_id, compact_len)`.
type ReadyCompact<L> = (u64, Arc<L>, u64, u64);
/// Recorded compaction copy awaiting submission + GPU flight landing:
/// `(title_addr, old_lease, expected_record_id, new_lease)`.
type CompactCopy<L> = (u64, Arc<L>, u64, Arc<L>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompactEligibility {
    /// Compaction is ready with `(expected_record_id, 256B-aligned destination size)`.
    Ready(u64, u64),
    /// Entry is still valid and eligible, but post-build size or submission isn't ready yet.
    Waiting,
    /// Entry is no longer eligible (removed, rebuilt, already compacted, or saves < 256 B).
    Discard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompactCommitOutcome {
    /// `MAP[at]` still held `old_lease` and was swapped to `new_lease`.
    Swapped,
    /// `MAP[at]` currently holds a newer unsubmitted provisional recording; drop `new_lease`
    /// and re-queue `old_lease` in case the provisional recording cancels and restores it.
    RequeueProvisional,
    /// `MAP[at]` was removed or replaced by a newer committed structure; skip stale compaction.
    SkippedStale,
}

fn requeue_pending_front<L>(
    queue: &Mutex<VecDeque<PendingCompact<L>>>,
    mut entries: VecDeque<PendingCompact<L>>,
) {
    if entries.is_empty() {
        return;
    }
    let mut pending = queue.lock().unwrap_or_else(|e| e.into_inner());
    entries.append(&mut pending);
    *pending = entries;
}

fn requeue_pending_back<L>(
    queue: &Mutex<VecDeque<PendingCompact<L>>>,
    entries: impl IntoIterator<Item = PendingCompact<L>>,
) {
    let mut pending = queue.lock().unwrap_or_else(|e| e.into_inner());
    pending.extend(entries);
}

fn partition_pending_compactions<L>(
    pending: &mut VecDeque<PendingCompact<L>>,
    source_size: impl Fn(&L) -> u64,
    mut classify: impl FnMut(u64, &Arc<L>, u64) -> CompactEligibility,
) -> (Vec<ReadyCompact<L>>, VecDeque<PendingCompact<L>>) {
    let mut out = Vec::new();
    let mut bytes = 0;
    let mut kept = VecDeque::with_capacity(pending.len());
    let mut seen: std::collections::HashSet<_> = std::collections::HashSet::with_capacity(pending.len());
    while let Some((at, weak, generation)) = pending.pop_front() {
        let Some(old_lease) = weak.upgrade() else {
            continue;
        };
        if !seen.insert((at, Arc::as_ptr(&old_lease) as usize, generation)) {
            continue;
        }
        match classify(at, &old_lease, generation) {
            CompactEligibility::Ready(expected_record_id, compact_len) => {
                let size = source_size(&old_lease);
                if size > COMPACT_STATIC_MAX_BYTES {
                    continue;
                }
                if out.len() < COMPACT_STATIC_MAX_COUNT && size <= COMPACT_STATIC_MAX_BYTES - bytes {
                    bytes += size;
                    out.push((at, old_lease, expected_record_id, compact_len));
                } else {
                    kept.push_back((at, weak, generation));
                }
            }
            CompactEligibility::Waiting => kept.push_back((at, weak, generation)),
            CompactEligibility::Discard => {}
        }
    }
    (out, kept)
}

fn take_ready_compactions<L>(
    queue: &Mutex<VecDeque<PendingCompact<L>>>,
    mut inspect: impl FnMut(
        &mut VecDeque<PendingCompact<L>>,
    ) -> Option<(Vec<ReadyCompact<L>>, VecDeque<PendingCompact<L>>)>,
) -> Vec<ReadyCompact<L>> {
    let mut pending = std::mem::take(&mut *queue.lock().unwrap_or_else(|e| e.into_inner()));
    if pending.is_empty() {
        return Vec::new();
    }
    match inspect(&mut pending) {
        Some((ready, kept)) => {
            requeue_pending_front(queue, kept);
            ready
        }
        None => {
            // Preserve the taken queue on early exit (e.g. `MAP` is `None`).
            requeue_pending_front(queue, pending);
            Vec::new()
        }
    }
}

fn allocate_compact_copies<L>(
    ready: Vec<ReadyCompact<L>>,
    queue: &Mutex<VecDeque<PendingCompact<L>>>,
    mut alloc: impl FnMut(u64) -> Option<L>,
) -> Vec<CompactCopy<L>> {
    let mut copies = Vec::with_capacity(ready.len());
    let mut requeue = VecDeque::new();
    let mut iter = ready.into_iter();
    while let Some((at, old_lease, expected_record_id, compact_len)) = iter.next() {
        let Some(new_lease) = alloc(compact_len) else {
            // Re-queue both the failed entry and all remaining ready entries (C-4).
            requeue.push_back((at, Arc::downgrade(&old_lease), expected_record_id));
            for (rem_at, rem_old, rem_generation, _) in iter {
                requeue.push_back((rem_at, Arc::downgrade(&rem_old), rem_generation));
            }
            break;
        };
        copies.push((at, old_lease, expected_record_id, Arc::new(new_lease)));
    }
    if !requeue.is_empty() {
        requeue_pending_back(queue, requeue);
    }
    copies
}

/// Owns the reservation, so abandoning a plan or failing to record it
/// releases the unused targets and queues the sources for another pass.
struct CompactPending<L: Send + Sync + 'static> {
    entries: Vec<CompactCopy<L>>,
    requeue_on_cancel: fn(Vec<PendingCompact<L>>),
    on_unmark_compacting: fn(&L),
}

impl<L: Send + Sync + 'static> CompactPending<L> {
    fn new(
        entries: Vec<CompactCopy<L>>,
        requeue_on_cancel: fn(Vec<PendingCompact<L>>),
        on_unmark_compacting: fn(&L),
    ) -> Self {
        Self { entries, requeue_on_cancel, on_unmark_compacting }
    }

    fn take_for_submit(mut self) -> Vec<CompactCopy<L>> {
        std::mem::take(&mut self.entries)
    }
}

impl<L: Send + Sync + 'static> Drop for CompactPending<L> {
    fn drop(&mut self) {
        let mut requeue = Vec::with_capacity(self.entries.len());
        for (at, old_lease, expected_record_id, new_lease) in self.entries.drain(..) {
            (self.on_unmark_compacting)(&old_lease);
            requeue.push((at, Arc::downgrade(&old_lease), expected_record_id));
            drop(new_lease);
            drop(old_lease);
        }
        if !requeue.is_empty() {
            (self.requeue_on_cancel)(requeue);
        }
    }
}

fn requeue_own_compactions(entries: Vec<PendingCompact<Lease>>) {
    if !entries.is_empty() {
        requeue_pending_back(&PENDING_COMPACT, entries);
    }
}

fn unmark_lease_compacting(lease: &Lease) {
    lease.compacting.fetch_sub(1, Ordering::AcqRel);
}

fn apply_compact_entries<L>(
    entries: Vec<CompactCopy<L>>,
    mut try_swap: impl FnMut(u64, &Arc<L>, u64, Arc<L>) -> (CompactCommitOutcome, Option<Arc<L>>),
    mut on_any_swapped: impl FnMut(usize),
    mut requeue_provisional: impl FnMut(Vec<PendingCompact<L>>),
    mut release_leases: impl FnMut(Vec<Arc<L>>),
) -> usize {
    let mut replaced: Vec<Arc<L>> = Vec::with_capacity(entries.len() * 2);
    let mut provisional: Vec<PendingCompact<L>> = Vec::new();
    let mut swapped = 0usize;
    for (at, old_lease, expected_record_id, new_lease) in entries {
        let (outcome, unused_or_prev) = try_swap(at, &old_lease, expected_record_id, new_lease);
        if let Some(lease) = unused_or_prev {
            replaced.push(lease);
        }
        match outcome {
            CompactCommitOutcome::Swapped => swapped += 1,
            CompactCommitOutcome::RequeueProvisional => {
                provisional.push((at, Arc::downgrade(&old_lease), expected_record_id));
            }
            CompactCommitOutcome::SkippedStale => {}
        }
        replaced.push(old_lease);
    }
    if swapped > 0 {
        on_any_swapped(swapped);
    }
    if !provisional.is_empty() {
        requeue_provisional(provisional);
    }
    release_leases(replaced);
    swapped
}

struct SubmittedCompaction {
    sources: Vec<Arc<Lease>>,
    _kept: Vec<Arc<Lease>>,
}

impl Drop for SubmittedCompaction {
    fn drop(&mut self) {
        for source in &self.sources {
            unmark_lease_compacting(source);
        }
    }
}

fn commit_static_compactions(entries: Vec<CompactCopy<Lease>>) {
    let sources = entries.iter().map(|(_, source, _, _)| source.clone()).collect();
    let mut deferred_requeue: Vec<PendingCompact<Lease>> = Vec::new();
    // A published destination can be removed while its copy is still in flight.
    let mut kept: Vec<_> = entries.iter().map(|(_, _, _, dest)| dest.clone()).collect();
    {
        let mut m = map();
        let _ = apply_compact_entries(
            entries,
            |at, old_lease, expected_record_id, new_lease| {
                let Some(m) = m.as_mut() else {
                    return (CompactCommitOutcome::SkippedStale, Some(new_lease));
                };
                let Some(s) = m.get_mut(&at) else {
                    return (CompactCommitOutcome::SkippedStale, Some(new_lease));
                };
                if owns_compact_source(s, old_lease, expected_record_id)
                    && s.submitted.load(Ordering::Acquire)
                {
                    C[C_COMPACTED].fetch_add(1, Ordering::Relaxed);
                    C[C_COMPACTED_FROM].fetch_add(s.size, Ordering::Relaxed);
                    C[C_COMPACTED_TO].fetch_add(new_lease.len, Ordering::Relaxed);
                    s.resource = new_lease.resource.clone();
                    s.gpu = new_lease.gpu;
                    s.size = new_lease.len;
                    let prev = s.lease.replace(new_lease);
                    s.compactable = false;
                    s.compacted = None;
                    s.updated = None;
                    s.struct_gen = next_struct_gen();
                    mark_bottom_dirty(at);
                    (CompactCommitOutcome::Swapped, prev)
                } else if !s.top && !s.submitted.load(Ordering::Acquire) {
                    (CompactCommitOutcome::RequeueProvisional, Some(new_lease))
                } else {
                    (CompactCommitOutcome::SkippedStale, Some(new_lease))
                }
            },
            |_| {
                BOTTOMS.fetch_add(1, Ordering::Release);
            },
            |provisional| {
                deferred_requeue = provisional;
            },
            |leases| kept.extend(leases),
        );
    }
    if !deferred_requeue.is_empty() {
        requeue_pending_back(&PENDING_COMPACT, deferred_requeue);
    }
    // On both successful and stale swaps the GPU still holds the ranges
    // it read and wrote. Keep the source reservation until the fence lands.
    crate::host::retire(SubmittedCompaction { sources, _kept: kept });
}

fn static_compactable(top: bool, updatable: bool, compactable: bool) -> bool {
    !top && !updatable && compactable
}

fn owns_compact_source(s: &Structure, lease: &Arc<Lease>, generation: u64) -> bool {
    static_compactable(s.top, s.updatable, s.compactable)
        && s.record_id == generation
        && s.lease.as_ref().is_some_and(|current| Arc::ptr_eq(current, lease))
}

fn can_reuse_owned_compact_source(s: &Structure, recording: u64) -> bool {
    // A different recording must not overwrite a tracked owned-compaction source
    // until its producer has finished. Ordinary slab builds not queued for owned
    // compaction are never read by the static pass and remain immediately reusable.
    s.record_id == recording
        || !s.own_compact_tracked
        || s.top
        || s.updatable
        || !s.compactable
        || !own_compaction()
        || s.compacted.as_ref().is_none_or(|(post, _)| {
            post.producer.get().copied().is_some_and(QueueFence::is_complete)
        })
}

fn classify_owned_compaction(
    generation: u64,
    current_generation: u64,
    producer: Option<QueueFence>,
    completed: impl FnOnce(QueueFence) -> bool,
    source_size: u64,
    read_size: impl FnOnce() -> u64,
) -> CompactEligibility {
    if generation != current_generation {
        return CompactEligibility::Discard;
    }
    if !producer.is_some_and(completed) {
        return CompactEligibility::Waiting;
    }
    let raw = read_size();
    let Some(size) = raw.checked_next_multiple_of(256) else { return CompactEligibility::Discard };
    let saving = source_size.saturating_sub(size);
    if size != 0 && saving >= 1024 && saving >= source_size.div_ceil(10) {
        CompactEligibility::Ready(generation, size)
    } else {
        CompactEligibility::Discard
    }
}

/// Planned on the submission thread. Recording only reads the held source
/// generation. Publication is the caller's next step after the DIRECT lists
/// have been accepted and have a fence behind them.
pub(crate) struct StaticCompactions {
    pending: CompactPending<Lease>,
}

#[inline(never)]
pub(crate) fn plan_static_compactions() -> Option<StaticCompactions> {
    if !own_compaction() || !crate::host::started().is_multiple_of(COMPACT_STATIC_EVERY) {
        return None;
    }
    plan_ready_static_compactions(crate::host::finished())
}

fn plan_ready_static_compactions(finished: u64) -> Option<StaticCompactions> {
    let ready = take_ready_compactions(&PENDING_COMPACT, |pending| {
        let map = map_read();
        let m = map.as_ref()?;
        Some(partition_pending_compactions(pending, |lease| lease.len, |at, old_lease, generation| {
            let Some(s) = m.get(&at) else {
                return CompactEligibility::Discard;
            };
            if !s.submitted.load(Ordering::Acquire) && s.record_id != generation {
                // The predecessor can become current again if the replacement cancels.
                return CompactEligibility::Waiting;
            }
            if !owns_compact_source(s, old_lease, generation) {
                return CompactEligibility::Discard;
            }
            if !s.submitted.load(Ordering::Acquire) || old_lease.compacting.load(Ordering::Acquire) != 0 {
                return CompactEligibility::Waiting;
            }
            let Some(slot) = &s.compacted else {
                return CompactEligibility::Discard;
            };
            // The qword belongs to this generation. Wait for both the
            // producer's queue fence and the submission's ordered retirement.
            let seen = slot.0.compact_seen_at.load(Ordering::Acquire);
            if seen == 0 || finished < seen {
                return CompactEligibility::Waiting;
            }
            classify_owned_compaction(
                generation,
                s.record_id,
                slot.0.producer.get().copied(),
                QueueFence::is_complete,
                s.size.min(old_lease.len),
                || Structure::qword(slot),
            )
        }))
    });
    let mut copies = allocate_compact_copies(ready, &PENDING_COMPACT, |size| Lease::take_in(SlabPool::Compact, size));
    let rejected = {
        // A full rebuild checks this reservation under the same lock before choosing
        // an in-place lease. Allocation above can race with that rebuild.
        let m = map();
        let (reserved, rejected): (Vec<_>, Vec<_>) = copies.into_iter().partition(|(at, old, generation, _)| {
            m.as_ref().and_then(|m| m.get(at)).is_some_and(|s| {
                owns_compact_source(s, old, *generation)
                    && s.submitted.load(Ordering::Acquire)
                    && old.compacting.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_ok()
            })
        });
        copies = reserved;
        rejected
    };
    requeue_own_compactions(rejected.into_iter()
        .map(|(at, old, generation, _)| (at, Arc::downgrade(&old), generation))
        .collect());
    (!copies.is_empty()).then(|| StaticCompactions {
        pending: CompactPending::new(copies, requeue_own_compactions, unmark_lease_compacting),
    })
}

impl StaticCompactions {
    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
        let l4 = list.cast::<ID3D12GraphicsCommandList4>()?;
        let copies = &self.pending.entries;
        let mut seen = crate::host::FastSet::default();
        let pre: Vec<_> = copies.iter().flat_map(|(_, old, _, new)| [&old.resource, &new.resource])
            .filter(|res| seen.insert(res.as_raw() as usize)).map(uav_barrier_for).collect();
        // SAFETY: the caller supplies an open DIRECT list. The plan reserves
        // every source and destination range until the copy lands or is abandoned.
        unsafe {
            l4.ResourceBarrier(&pre);
            for (_, old, _, new) in copies {
                l4.CopyRaytracingAccelerationStructure(new.gpu, old.gpu, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
            }
        }
        seen.clear();
        let post: Vec<_> = copies.iter().map(|(_, _, _, new)| &new.resource)
            .filter(|res| seen.insert(res.as_raw() as usize)).map(uav_barrier_for).collect();
        // SAFETY: the destination resources are held by the plan.
        unsafe { l4.ResourceBarrier(&post) };
        Ok(())
    }

    pub(crate) fn commit_and_retire(self) {
        commit_static_compactions(self.pending.take_for_submit());
    }
}

/// In place of the DLL's `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// cpu)`: full builds from the descriptions' inputs. Diagnostics builds also count the opaque
/// bits of the dehydrated leaves against the geometries' flags ([`leaf_flags`]).
pub(crate) fn rehydrated(list: usize, count: u32, descs: *const u8, cpu: *const u64) {
    let Some(ready) = ready() else { return };
    C[C_CALL_REHYDRATES].fetch_add(1, Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = cpu;
    let mut jobs = Vec::new();
    // (the description's index, its address, its destination)
    let dests: Vec<(u64, u64, u64)> = (0..u64::from(count.min(4096)))
        .filter_map(|i| {
            let d = descs as u64 + i * 48;
            read::<u64>(d).filter(|&a| a != 0).map(|dest| (i, d, dest))
        })
        .collect();
    // A rehydrate where a structure stands: the title rehydrates a blob again while its
    // resource is loaded (or names one where its memory was not seen taken back).
    let over = map_read().as_ref().map_or(0, |m| dests.iter().filter(|e| m.contains_key(&e.2)).count());
    C[C_REHYDRATE_OVER].fetch_add(over as u64, Ordering::Relaxed);
    let auto_compact = own_compaction();
    for (i, d, dest) in dests {
        #[cfg(not(feature = "diagnostics"))]
        let _ = i;
        if let Some(mut job) = job(dest, d + 8) {
            job.flags &= !0x20;
            if auto_compact && !job.top && job.flags & 0x1 == 0 {
                job.own_compaction = job.flags & ALLOW_COMPACTION == 0;
                job.flags |= ALLOW_COMPACTION;
            }
            size_job(ready, &mut job);
            #[cfg(feature = "diagnostics")]
            leaf_flags(&job, d, cpu as u64, i);
            jobs.push(job);
        }
    }
    record(list, jobs, true);
}

/// Whether a copied static structure can share its source's immutable decoded
/// position range in place instead of copying it through `copies.copy`.
#[inline]
fn can_share_copy_range(from_updatable: bool, dest_has_range: bool) -> bool {
    !from_updatable && !dest_has_range
}

/// Whether an existing destination range in `record_jobs` can be overwritten
/// in place without clobbering another structure sharing that `Arc<Range>`.
#[inline]
fn can_reuse_range_in_place(exclusive: bool, range_len: u64, needed_len: u64) -> bool {
    exclusive && range_len >= needed_len
}

/// In place of the DLL's `CopyRaytracingAccelerationStructure(list, dest, source, mode)`: a
/// copy in the compacting mode (D3D12's, 1) of a source built with `ALLOW_COMPACTION` whose
/// compacted size the card has written compacts the host structure to that size; any other
/// copy is a clone, counted by why. The copy is made at its destination, in its block, when
/// its size fits the range the title gave it ([`placed`]).
pub(crate) fn copied(list: usize, dest: u64, source: u64, mode: u32) {
    let Some(ready) = ready() else { return };
    const COMPACT: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.0 as u32;
    C[C_CALL_COPIES].fetch_add(1, Ordering::Relaxed);
    if mode != COMPACT && mode != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE.0 as u32 {
        C[C_COPY_OTHER_MODE].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&mode) {
            said.push(mode);
            tracing::warn!(
                mode,
                "host ray tracing: a structure copy of a mode other than clone and compact; made as a clone"
            );
        }
    }
    // The compacted size when this copy compacts, read once (the card writes it), and the
    // bytes the copy needs: the map is not held over the title's arena entries ([`placed`]).
    let sized = map_read().as_ref().and_then(|m| m.get(&source)).map(|from| {
        let compact = (mode == COMPACT)
            .then(|| {
                if !from.compactable {
                    C[C_COMPACT_UNFLAGGED].fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                let n = from.compacted_size();
                if n.is_none() {
                    C[C_COMPACT_UNREAD].fetch_add(1, Ordering::Relaxed);
                }
                n
            })
            .flatten();
        (compact, compact.unwrap_or(from.size), from.top, from.gpu)
    });
    let Some((compact, size, source_top, source_gpu)) = sized else {
        C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
        map().as_mut().and_then(|m| gone(m, dest));
        return;
    };
    // At the destination, in its block, when it fits the range the title gave it.
    let Some(placement) = placed(dest, size, source_top, if compact.is_some() { "a compaction copy" } else { "a copy" }, true) else {
        return;
    };
    let (resource, gpu, span, lease) = match placement {
        Placement::Block(block, span) => (block, dest, span, None),
        Placement::Slab => {
            let Some(lease) = Lease::take(size).map(Arc::new) else {
                map().as_mut().and_then(|m| gone(m, dest));
                return;
            };
            (lease.resource.clone(), lease.gpu, None, Some(lease))
        }
    };
    let done = crate::list::with_recording(list as crate::object::This, |l, state| {
        let mut m = map();
        let m = m.get_or_insert_with(BTreeMap::new);
        let Some(from) = m.get(&source) else {
            C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
            gone(m, dest);
            return;
        };
        let (from_gpu, top, holds) = (from.gpu, from.top, from.holds.clone());
        let (build_flags, geom_sig) = (from.build_flags, from.geom_sig);
        // A compacted structure takes updates as its source did (D3D12 keeps in it what an
        // update needs while ALLOW_UPDATE is set, and an update's output needs its input's
        // bytes: the title updates it in place, in the range of the compacted size) and is not
        // compacted again; a clone keeps the source's flags and compacted size.
        let (updatable, compactable, compacted, updated) = match compact {
            Some(_) => (from.updatable, false, None, None),
            None => (from.updatable, from.compactable, from.compacted.clone(), from.updated.clone()),
        };
        if let Some(n) = compact {
            C[C_COMPACTED].fetch_add(1, Ordering::Relaxed);
            C[C_COMPACTED_FROM].fetch_add(from.size, Ordering::Relaxed);
            C[C_COMPACTED_TO].fetch_add(n, Ordering::Relaxed);
        }
        let (from_resource, from_span) = (from.resource.clone(), from.span.clone());
        let (from_range, ranges) = (from.range.as_ref().map(RangeOwner::arc), from.ranges.clone());
        let from_updatable = from.updatable;
        let Ok(l4) = l.list().cast::<ID3D12GraphicsCommandList4>() else {
            gone(m, dest);
            return;
        };
        // Sizing and recording take separate map locks. Never use a replacement
        // source with a destination sized for the previous structure.
        if from.gpu != source_gpu
            || from.top != source_top
            || compact.unwrap_or(from.size) != size
            || (compact.is_some() && (!from.compactable || from.compacted_size() != compact))
        {
            gone(m, dest);
            return;
        }
        for held in from.lease.iter().chain(lease.iter()) {
            l.hold(Box::new(held.clone()));
        }
        // Non-updatable source ranges are immutable after build, so sharing via COW
        // avoids allocating and running the COPY shader; `record_jobs` below guards with
        // `RangeOwner::is_exclusive()` before reusing a range in place.
        let share_range = can_share_copy_range(from_updatable, m.get(&dest).is_some_and(|s| s.range.is_some()));
        let shared_blas_range = if share_range {
            from.range.as_ref().map(RangeOwner::share)
        } else {
            None
        };
        let (range, copy_pass_range): (Option<RangeOwner>, Option<Arc<Range>>) = if let Some(shared) = shared_blas_range {
            (Some(shared), None)
        } else {
            // The copy's positions: the destination's own exclusive range again where it holds
            // them, else a new one.
            let fits = |s: &Structure| {
                s.range
                    .as_ref()
                    .zip(from_range.as_ref())
                    .is_some_and(|(d, f)| d.len >= f.len && d.is_exclusive())
            };
            let copied_range = from_range.as_ref().and_then(|f| {
                let own = m
                    .get(&dest)
                    .filter(|s| s.top == top && fits(s))
                    .and_then(|s| s.range.as_ref().map(RangeOwner::arc));
                own.or_else(|| allocate(f.len, f.triangles, f.array))
            });
            (copied_range.clone().map(RangeOwner::new), copied_range)
        };
        if top && from_range.is_some() && range.is_none() {
            // No room for the instance array: no host structure.
            gone(m, dest);
            return;
        }
        let how = if compact.is_some() {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE
        };
        let from_size = from.size;
        let copies_pool = !share_range && from_range.is_some() && copy_pass_range.is_some();
        // Loom C67A: replace legacy `uav_barrier_for` with scoped Enhanced Barriers +
        // deferred RT post-barrier so compaction/clone copies never stall graphics waves
        // and consecutive disjoint compaction copies overlap on RT cores.
        let mut compact_ranges = Vec::with_capacity(if copies_pool { 4 } else { 2 });
        compact_ranges.push((from_gpu, from_gpu.saturating_add(from_size.max(1))));
        compact_ranges.push((gpu, gpu.saturating_add(size.max(1))));
        if copies_pool
            && let (Some(f), Some(r)) = (&from_range, &copy_pass_range)
        {
            let pool_gpu = ready.copies.gpu;
            compact_ranges.push((pool_gpu.saturating_add(f.at), pool_gpu.saturating_add(f.at + f.len.max(1))));
            compact_ranges.push((pool_gpu.saturating_add(r.at), pool_gpu.saturating_add(r.at + r.len.max(1))));
        }
        let compact_parallel = crate::perf_flags::rt_parallel_blas();
        let compact_overlap = if compact_parallel {
            crate::barriers::prepare_blas_batch(l, &compact_ranges, top).is_overlap()
        } else {
            crate::barriers::flush(l);
            false
        };
        // SAFETY: an open list; both structures (and the process-lifetime positions pool)
        // live while the list holds them.
        l.mark_work();
        l.note_rt_write();
        debug_assert!(
            compact_ranges
                .iter()
                .any(|&(s, e)| s == from_gpu && e >= from_gpu.saturating_add(from_size.max(1))),
            "compaction source range must be covered by overlap check"
        );
        unsafe {
            if compact_parallel {
                if !compact_overlap {
                    rt_global_barrier(
                        l,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                            | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                            | rt_pre_shading_sync(l)
                            | D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
                            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                            | D3D12_BARRIER_ACCESS_COPY_DEST,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
                            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    );
                }
            } else {
                let (pre_targets, pre_len) = pre_copy_uav_targets(
                    &from_resource,
                    &resource,
                    copies_pool.then_some(&ready.copies._pool),
                );
                let pre_barriers = pre_targets.map(uav_barrier_for);
                l4.ResourceBarrier(&pre_barriers[..pre_len]);
            }
            l4.CopyRaytracingAccelerationStructure(gpu, from_gpu, how);
        }
        if !share_range && let (Some(f), Some(r)) = (&from_range, &copy_pass_range) {
            let copies = &ready.copies;
            copies.copy.bind(l);
            let quads = (f.len / 16) as u32;
            let groups = quads.div_ceil(64).clamp(1, MOST_GROUPS);
            // SAFETY: an open list; the pool lives as long as the process, both ranges while
            // the list holds them.
            unsafe {
                let constants = [f.at as u32, r.at as u32, quads, groups * 64];
                l.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                l.list().SetComputeRootUnorderedAccessView(1, copies.gpu);
                l.list().Dispatch(groups, 1, 1);
            }
            l.hold(Box::new([f.clone(), r.clone()]));
            state.host_compute_lost();
            POS[X_COPIED].fetch_add(1, Ordering::Relaxed);
        } else if let Some(r) = &range {
            l.hold(Box::new(r.arc()));
        }
        // SAFETY: an open list; targeted Enhanced/deferred RT barrier on the written AS.
        unsafe {
            if compact_parallel {
                crate::barriers::defer_rt_post_barrier(l, &compact_ranges, top);
            } else if copies_pool {
                l4.ResourceBarrier(&[uav_barrier_for(&resource), uav_barrier_for(&ready.copies._pool)]);
            } else {
                l4.ResourceBarrier(&[uav_barrier_for(&resource)]);
            }
        }
        l.keep(&from_resource);
        l.keep(&resource);
        keep_span(l, &from_span);
        keep_span(l, &span);
        put(
            m,
            dest,
            Structure {
                resource,
                gpu,
                size,
                lease,
                span,
                top,
                updatable,
                build_flags,
                geom_sig,
                holds,
                prev_holds: None,
                prev_span: None,
                build_gen: 0,
                range,
                ranges,
                compactable,
                own_compact_tracked: false,
                compacted,
                updated,
                decoded_ibs: None,
                pt_build: (0, 0),
                built_before: false,
                struct_gen: next_struct_gen(),
                record_id: 0,
                submitted: committed_flag(),
            },
        );
        C[C_COPIES].fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if top {
            with(&TOPS, |m| {
                if let Some(d) = m.get(&source).cloned() {
                    m.insert(dest, d);
                }
            });
        } else {
            with(&MADE, |m| {
                let geometries = m.get(&source).map(|f| f.geometries.clone()).unwrap_or_default();
                m.insert(dest, Made { how: format!("copied from {source:#x}"), geometries });
            });
        }
    });
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
}

/// The host form of the D3D12 inputs at `inputs` (type, flags, count, layout, pointer) for a
/// structure at `dest`; `None` (the structure loses any host structure it had) when refused.
fn job(dest: u64, inputs: u64) -> Option<Job> {
    let refuse = |r: Refusal| -> Option<Job> {
        r.count();
        map().as_mut().and_then(|m| gone(m, dest));
        None
    };
    let Header { top, flags, count, descs: at } = match header(inputs) {
        Ok(h) => h,
        Err(r) => return refuse(r),
    };
    let mut job = Job {
        dest,
        top,
        flags,
        count,
        geometries: Vec::new(),
        decodes: Vec::new(),
        decode_keys: Vec::new(),
        cached_ibs: None,
        positions: Vec::new(),
        transforms: Vec::new(),
        instances: None,
        array: None,
        info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default(),
        block: None,
        span: None,
        scratch: None,
        scratch_buffer: None,
        posts: Vec::new(),
        early_refused: false,
        own_compaction: false,
        ptlas_fallback: false,
        unplaced: false,
        #[cfg(feature = "diagnostics")]
        described: Vec::new(),
        #[cfg(feature = "diagnostics")]
        sources: Vec::new(),
    };
    if count == 0 {
        return Some(job);
    }
    if top {
        // 64-byte instance descriptions in title memory.
        let len = u64::from(count) * 64;
        let Some(copy) = crate::shadow::find(at, len).filter(|c| c.left(at) >= len) else {
            return refuse(Refusal::NoCopy);
        };
        let gpu = copy.gpu(at);
        if gpu % 4 != 0 {
            return refuse(Refusal::Alignment);
        }
        job.instances = Some((gpu, (gpu & 15) as u32, copy.only_held().then(|| copy.buffer.clone())));
        #[cfg(feature = "diagnostics")]
        {
            let mut d = vec![[0u32; 16]; count.min(1 << 16) as usize];
            // SAFETY: plain data of that many bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), d.len() * 64) };
            // Title memory holds the descriptions as the CPU wrote them, which is
            // what the build reads, also when the ring member is a buffer the GPU
            // owns (its shader writes come after the build): not a stale read.
            if crate::host::read_title(at as *const u8, bytes) {
                job.described = d;
            }
        }
        COPIES.with(|c| c.borrow_mut().push((copy, at, len)));
        return Some(job);
    }
    let mut copies = Vec::new();
    for i in 0..u64::from(count.min(MOST_GEOMETRIES)) {
        match geometry(at + i * 56, &mut copies) {
            Ok((g, decode, positions, transform, seen)) => {
                if let Some((source, triangles, swap, ib, indices, header)) = decode {
                    let geom = job.geometries.len();
                    job.decodes.push((geom, source, triangles, swap));
                    job.decode_keys.push(DecodedIbKey { geom, ib, indices, swap, header });
                }
                if let Some((source, stride)) = positions {
                    // SAFETY: triangle descriptions (`geometry` makes only those).
                    let vertices = unsafe { g.Anonymous.Triangles.VertexCount };
                    job.positions.push((job.geometries.len(), source, vertices, stride));
                }
                if let Some((at, bytes)) = transform {
                    job.transforms.push((job.geometries.len(), at, bytes));
                }
                job.geometries.push(g);
                #[cfg(feature = "diagnostics")]
                job.sources.push(seen);
                #[cfg(not(feature = "diagnostics"))]
                let () = seen;
            }
            Err(r) => return refuse(r),
        }
    }
    COPIES.with(|c| c.borrow_mut().extend(copies));
    Some(job)
}

fn elide_native_position_copies_with(
    op98_active: bool,
    elide_requested: bool,
    replace_clean: impl FnOnce() -> bool,
) -> bool {
    op98_active && elide_requested && replace_clean()
}

fn elide_native_position_copies() -> bool {
    elide_native_position_copies_with(
        larp_shader::emit::sites::nvapi_op98(),
        crate::perf_flags::rt_nvapi_elide_copies(),
        || !crate::shader_replace::replacements_read_positions(),
    )
}

fn nvapi_triangles(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> bool {
    larp_shader::emit::sites::nvapi_op98()
        && geometries.iter().any(|g| g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES)
}

fn host_prebuild(ready: &Ready, mut inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> Option<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO> {
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    let native = nvapi_triangles(geometries);
    let flags = inputs.Flags.0 as u32;
    if native { inputs.Flags.0 |= crate::nvapi::NVAPI_BUILD_FLAG_ALLOW_DATA_ACCESS_EX as i32; }
    if !opt::prebuild_known(&inputs, geometries, &mut info) {
        if native {
            if !crate::nvapi::prebuild_blas_ex(&ready.device, flags, geometries, &mut info) || info.ResultDataMaxSizeInBytes == 0 {
                tracing::warn!("NVAPI triangle BLAS prebuild refused");
                return None;
            }
        } else {
            // SAFETY: the geometry descriptions referenced by inputs live through the call.
            unsafe { ready.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        }
        opt::prebuild_asked(&info);
    }
    Some(info)
}

/// The host's sizes of `job` built in full (an update's scratch beside them), into
/// [`Job::info`]: the prebuild of the inputs the build will take, with the addresses the
/// build sets later (transforms, decoded indices and positions, the instances) present.
fn size_job(ready: &Ready, job: &mut Job) {
    size_job_with(ready, job, true);
}

fn size_job_with(ready: &Ready, job: &mut Job, allow_ptlas: bool) {
    let stand_in = ready.empty_gpu;
    let mut geometries = job.geometries.clone();
    for g in job.transforms.iter().map(|t| t.0) {
        geometries[g].Anonymous.Triangles.Transform3x4 = stand_in;
    }
    for g in job.decodes.iter().map(|d| d.0) {
        geometries[g].Anonymous.Triangles.IndexBuffer = stand_in;
    }
    for g in job.positions.iter().map(|p| p.0) {
        geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = stand_in;
    }
    let instances = if job.top && job.count > 0 { stand_in } else { 0 };
    let inputs = host_inputs_with(job.top, job.flags & !0x20, job.count, &geometries, instances, allow_ptlas);
    if let Some(info) = host_prebuild(ready, inputs, &geometries) {
        job.info = info;
    } else {
        mark_job_early_refused(job);
    }
}

thread_local! {
    /// Host copies the jobs being made read, with the title range: brought up to date on the
    /// list the jobs are recorded on.
    static COPIES: std::cell::RefCell<Vec<(Arc<crate::shadow::Shadow>, u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The component bytes of a vertex format the host builds from (tier 1.1), `None` for
/// others.
fn component(format: u32) -> Option<u64> {
    match format {
        6 | 16 | 24 => Some(4),
        10 | 34 | 13 | 37 | 11 | 35 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

/// The bytes of one vertex of a format [`component`] takes.
fn vertex_bytes(format: u32) -> u64 {
    match format {
        6 => 12,
        16 | 10 | 13 | 11 => 8,
        34 | 37 | 35 | 24 | 28 | 31 => 4,
        _ => 2,
    }
}

/// What [`geometry`] says of the title's side of a geometry: its [`Source`] in diagnostics
/// builds, nothing in others.
#[cfg(feature = "diagnostics")]
type Seen = Source;
#[cfg(not(feature = "diagnostics"))]
type Seen = ();

/// Geometries of one bottom level the host builds and sizes at most (the rest of a longer
/// list are not built).
const MOST_GEOMETRIES: u32 = 1 << 16;

/// The 24-byte D3D12 inputs at `at` (type, flags, count, layout, pointer) as the host takes
/// them: the level, the D3D12 build flags (the title's bits above them dropped), the count, the
/// title address of the instance or geometry descriptions. A layout other than an array is
/// refused (with descriptions to read).
struct Header {
    top: bool,
    flags: u32,
    count: u32,
    descs: u64,
}

fn header(at: u64) -> Result<Header, Refusal> {
    let _window = opt::window(at, 24);
    let (Some(kind), Some(flags), Some(count), Some(layout), Some(descs)) =
        (read::<u32>(at), read::<u32>(at + 4), read::<u32>(at + 8), read::<u32>(at + 12), read::<u64>(at + 16))
    else {
        return Err(Refusal::Unreadable);
    };
    if count > 0 && layout != 0 {
        return Err(Refusal::Layout);
    }
    Ok(Header { top: kind == 0, flags: flags & 0x3F, count, descs })
}

/// A geometry description as the host builds it, from its 56 bytes alone ([`describe`]), and
/// the title's side of it that the build reads buffers by.
struct Described {
    desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    /// The title's index and vertex formats, the description's transform field (an address, or
    /// at a prebuild a marker: 0 none, else one), index and vertex counts, index and vertex
    /// buffers (title addresses), stride (the low 15 bits), corner swap (stride bit 15).
    index_format: u32,
    vertex_format: u32,
    transform: u64,
    indices: u32,
    vertices: u32,
    ib: u64,
    vb: u64,
    stride: u64,
    swap: bool,
}

/// The geometry description (56 bytes: type, flags, transform, index format, vertex format,
/// index count, vertex count, index buffer, vertex buffer, stride) at `g` in host form, reading
/// no buffer: what the build takes ([`geometry`] sets its addresses) and the prebuild sizes
/// ([`prebuild`]), so that the title is told the sizes of what the host builds. The host's
/// formats: format 16 (quantised positions) decoded to R32G32B32_FLOAT with a stride of 12,
/// the packed index format 53 decoded to R16_UINT, three indices a triangle (what the title
/// tells its prebuilds: 57 and that count). D3D12's prebuild may look at whether an address is
/// null and at nothing behind it: each address the build will have (a transform where the
/// field is not 0, an index buffer where there is an index format, a vertex buffer where there
/// are vertices) is `stand_in` here, the others 0.
fn describe(g: u64, stand_in: u64) -> Result<Described, Refusal> {
    let _window = opt::window(g, 56);
    let r = |at: u64| read::<u32>(at).ok_or(Refusal::Unreadable);
    let r64 = |at: u64| read::<u64>(at).ok_or(Refusal::Unreadable);
    if r(g)? != 0 {
        return Err(Refusal::Procedural);
    }
    let flags = r(g + 4)?;
    let transform = r64(g + 8)?;
    let (index_format, vertex_format) = (r(g + 16)?, r(g + 20)?);
    let (indices, vertices) = (r(g + 24)?, r(g + 28)?);
    let (ib, vb) = (r64(g + 32)?, r64(g + 40)?);
    let stride_word = r64(g + 48)?;
    // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2 of a packed
    // index buffer's triangles.
    let stride = stride_word & 0x7FFF;
    let swap = stride_word & 0x8000 != 0;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    if vertices > 0 && stride % comp != 0 {
        return Err(Refusal::Alignment);
    }
    // What the build reads: the decoded positions of format 16, else the title's vertices.
    let (vertex_host, stride_host) =
        if vertex_format == 16 { (DXGI_FORMAT_R32G32B32_FLOAT, 12) } else { (DXGI_FORMAT(vertex_format as i32), stride) };
    let (index_host, count_host) = match index_format {
        0 => (DXGI_FORMAT_UNKNOWN, indices),
        57 | 42 => (DXGI_FORMAT(index_format as i32), indices),
        53 => (DXGI_FORMAT_R16_UINT, indices / 3 * 3),
        _ => return Err(Refusal::IndexFormat),
    };
    let present = |yes: bool| if yes { stand_in } else { 0 };
    let desc = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32 & 3),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: present(transform != 0),
                IndexFormat: index_host,
                VertexFormat: vertex_host,
                IndexCount: count_host,
                VertexCount: vertices,
                IndexBuffer: present(index_format != 0),
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: present(vertices > 0),
                    StrideInBytes: stride_host,
                },
            },
        },
    };
    Ok(Described { desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap })
}

/// Parse an opt-out boolean environment variable (`0`, `off`, `false`, `no` disable;
/// unset or any other value stays on).
fn parse_opt_out(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Force `PREFER_FAST_BUILD` (clearing `PREFER_FAST_TRACE`) on top-level
/// acceleration structures (`LARP_RT_FAST_BUILD_TLAS`, default ON; `0` disables):
/// applied in [`traversal_flags`] so `prebuild` and `build` agree on TLAS and scratch sizes.
fn fast_build_tlas() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_out(std::env::var("LARP_RT_FAST_BUILD_TLAS").ok().as_deref());
        if on {
            tracing::info!("ray tracing: TLAS PREFER_FAST_BUILD enabled (LARP_RT_FAST_BUILD_TLAS=0 to disable)");
        }
        on
    })
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DATA_ACCESS` (0x100),
/// required on BLAS prebuilds and builds whenever SM 6.10 shaders query
/// `CandidateTriangleObjectPositions` / `CommittedTriangleObjectPositions` (#100).
const ALLOW_DATA_ACCESS: u32 = 0x100;

fn traversal_flags_with(
    top: bool,
    flags: u32,
    fast_tlas: bool,
    prefer_static: bool,
    allow_data_access: bool,
) -> u32 {
    const UPDATE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
    const FAST_BUILD: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0 as u32;
    const FAST_TRACE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;
    if top {
        return if fast_tlas { (flags & !FAST_TRACE) | FAST_BUILD } else { flags };
    }
    let flags = if allow_data_access { flags | ALLOW_DATA_ACCESS } else { flags };
    if flags & UPDATE != 0 || !prefer_static || flags & (FAST_BUILD | FAST_TRACE) == FAST_TRACE {
        return flags;
    }
    (flags & !FAST_BUILD) | FAST_TRACE
}

fn prefer_static_trace() -> bool {
    static PREFER_STATIC: OnceLock<bool> = OnceLock::new();
    *PREFER_STATIC.get_or_init(|| {
        std::env::var("LARP_RT_PREFER_STATIC_TRACE").ok().map(|v| v.trim() != "0").unwrap_or(true)
    })
}

static STATIC_TRACE_REFUSALS: AtomicU64 = AtomicU64::new(0);

/// Count destination or scratch capacity refusals while a static BLAS uses
/// fast-trace flags. These are observations of the selected flags.
fn note_static_trace_refusal(top: bool, selected: u32) {
    const UPDATE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32
        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
    const FAST_TRACE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;
    if !top && selected & UPDATE == 0 && selected & FAST_TRACE != 0 {
        STATIC_TRACE_REFUSALS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Use the same policy for the size query and the build. Top-level structures
/// default to `PREFER_FAST_BUILD` (`LARP_RT_FAST_BUILD_TLAS=0` disables),
/// static non-updatable bottom levels default to `PREFER_FAST_TRACE`
/// (`LARP_RT_PREFER_STATIC_TRACE=0` disables), and bottom levels set
/// `ALLOW_DATA_ACCESS` whenever SM 6.10 triangle-position reads are active.
fn traversal_flags(top: bool, flags: u32) -> u32 {
    let prefer_static = prefer_static_trace();
    let allow_data_access = !top && crate::shader_replace::triangle_positions();
    let selected = traversal_flags_with(top, flags, fast_build_tlas(), prefer_static, allow_data_access);
    if !top && allow_data_access {
        static FIRST_DATA_ACCESS: std::sync::Once = std::sync::Once::new();
        FIRST_DATA_ACCESS.call_once(|| {
            tracing::info!(
                original = flags,
                selected,
                "ray tracing: BLAS ALLOW_DATA_ACCESS enabled for SM 6.10 triangle corner reads (#100)"
            )
        });
    }
    if !top && (selected & !ALLOW_DATA_ACCESS) != (flags & !ALLOW_DATA_ACCESS) {
        static FIRST_CHANGED: std::sync::Once = std::sync::Once::new();
        FIRST_CHANGED.call_once(|| {
            tracing::info!(original = flags, selected, "ray tracing: static BLAS PREFER_FAST_TRACE enabled")
        });
    }
    selected
}

/// D3D12 inputs of a structure: `count` instances at `instances` for a top level, `geometries`
/// for a bottom level. The prebuild and the build make theirs here.
fn host_inputs(
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instances: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    host_inputs_with(top, flags, count, geometries, instances, true)
}

fn host_inputs_with(
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instances: u64,
    allow_ptlas: bool,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    // Top levels built for persistent refit (`LARP_PTLAS=1`) or legacy refits (`LARP_RT_TL_REFIT`)
    // take updates: their sizes (the title's prebuild answers, a build's own) and their builds alike.
    let flags = if top && allow_ptlas && (ptlas::enabled() || tl_refit_every().is_some()) {
        flags | 0x1
    } else {
        flags
    };
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: if top {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
        },
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(traversal_flags(top, flags) as i32),
        NumDescs: if top { count } else { geometries.len() as u32 },
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: if top {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances }
        } else {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() }
        },
    }
}

/// In place of the DLL's `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream,
/// info)`: the sizes (result, scratch, update scratch) the title is told for a structure of the
/// 24-byte D3D12 inputs at `inputs` (descriptions as the build's, [`header`] and [`describe`]),
/// the host device's prebuild of them; 0 for inputs the layer does not build by their
/// description (counted by why), which the title takes as no structure. `None` without host
/// ray tracing ([`ready`]): the console library answers ([`crate::bvh`]). The stream
/// description (the console's, of a dehydrated structure) is null at every call the title
/// makes; one that is not is said once, counted and not read.
pub(crate) fn prebuild(inputs: u64, stream: u64) -> Option<[u64; 3]> {
    let Some(ready) = ready() else {
        C[C_PREBUILD_NO_HOST].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if stream != 0 {
        C[C_PREBUILD_STREAM].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                stream = format_args!("{stream:#x}"),
                "host ray tracing: a prebuild with a stream description; answered with the host's sizes of its \
                 inputs, the description not read"
            );
        });
    }
    let stand_in = ready.empty_gpu;
    let sized = header(inputs).and_then(|h| {
        let mut geometries = Vec::new();
        if !h.top {
            for i in 0..u64::from(h.count.min(MOST_GEOMETRIES)) {
                geometries.push(describe(h.descs + i * 56, stand_in)?.desc);
            }
        }
        let instances = if h.top && h.count > 0 { stand_in } else { 0 };
        let inputs = host_inputs(h.top, h.flags, h.count, &geometries, instances);
        let info = host_prebuild(ready, inputs, &geometries).unwrap_or_default();
        Ok((h.top, h.top.then_some(h.count), info))
    });
    match sized {
        Ok((top, top_count, info)) => {
            C[if top { C_PREBUILD_TOP } else { C_PREBUILD_BOTTOM }].fetch_add(1, Ordering::Relaxed);
            if let Some(count) = top_count.filter(|_| info.ResultDataMaxSizeInBytes > 0) {
                let mut asked = top_asks();
                let most = asked.entry(info.ResultDataMaxSizeInBytes).or_insert(0);
                *most = (*most).max(count);
            }
            // A scratch of 0 is the title's word for no structure as much as a result of 0;
            // D3D12 may need none for a structure it builds: the title is told 256 bytes (the
            // scratch's alignment) for it.
            let result = info.ResultDataMaxSizeInBytes;
            let scratch = if result > 0 {
                let need = if top && ptlas::enabled() {
                    info.ScratchDataSizeInBytes.max(info.UpdateScratchDataSizeInBytes)
                } else {
                    info.ScratchDataSizeInBytes
                };
                need.max(256)
            } else {
                info.ScratchDataSizeInBytes
            };
            Some([result, scratch, info.UpdateScratchDataSizeInBytes])
        }
        Err(r) => {
            r.zero();
            Some([0; 3])
        }
    }
}

/// A geometry description (56 bytes) at `g` in host form ([`describe`], with the build's
/// addresses), the packed index buffer to decode for it: (host address and bias, triangles,
/// corner swap), the quantised positions to decode for it: (host address and bias of the
/// header, stride), its transform (title address, the 48 bytes there now; the description's
/// `Transform3x4` is set by [`place_transforms`]), and its title side.
#[allow(clippy::type_complexity)]
fn geometry(
    g: u64,
    copies: &mut Vec<(Arc<crate::shadow::Shadow>, u64, u64)>,
) -> Result<
    (
        D3D12_RAYTRACING_GEOMETRY_DESC,
        Option<((u64, u64, u32), u32, bool, u64, u32, [u32; 2])>,
        Option<((u64, u64), u32)>,
        Option<(u64, [u32; 12])>,
        Seen,
    ),
    Refusal,
> {
    let Described { mut desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap } =
        describe(g, 0)?;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    let mut copy_of = |at: u64, len: u64| -> Result<u64, Refusal> {
        let c = crate::shadow::find(at, len).ok_or(Refusal::NoCopy)?;
        if c.left(at) < len {
            return Err(Refusal::NoCopy);
        }
        let gpu = c.gpu(at);
        copies.push((c, at, len));
        Ok(gpu)
    };
    // The title's bytes now: it wrote them before the call and does not again while the
    // record is in use ([`Job::transforms`]).
    let transform_bytes = if transform != 0 {
        Some((transform, read::<[u32; 12]>(transform).ok_or(Refusal::Unreadable)?))
    } else {
        None
    };
    // Vertex format 16, the console's quantised position ([`POSITIONS`]): its header, before
    // the vertex buffer, is read with the vertices from the same host copy.
    let quantised = vertex_format == 16;
    let mut positions = None;
    let vertex_gpu = if vertices > 0 {
        let len = u64::from(vertices - 1) * stride + vertex_bytes(vertex_format);
        let gpu = if quantised {
            let header = vb.checked_sub(HEADER).ok_or(Refusal::Header)?;
            // Readable title memory: a page that is not reads as zeros in a
            // copy. A piece's address is not memory: its system copy is
            // read (`crate::pieces`), and a header outside the vertex
            // buffer's piece is counted.
            crate::pieces::header(header, vb);
            read::<[u32; 8]>(crate::pieces::readable(header, HEADER, crate::pieces::Reader::Header)).ok_or(Refusal::Header)?;
            copy_of(header, HEADER + len)? + HEADER
        } else {
            copy_of(vb, len)?
        };
        if gpu % comp != 0 {
            return Err(Refusal::Alignment);
        }
        if quantised {
            let header = gpu - HEADER;
            // (the decoded buffer's address is set when it is made)
            positions = Some(((header & !15, header & 15), stride as u32));
            0
        } else {
            gpu
        }
    } else {
        0
    };
    let (index_gpu, decode) = match index_format {
        0 => (0, None),
        57 | 42 => {
            let size = if index_format == 57 { 2 } else { 4 };
            let gpu = copy_of(ib, u64::from(indices) * size)?;
            if gpu % size != 0 {
                return Err(Refusal::Alignment);
            }
            (gpu, None)
        }
        // 53 ([`describe`] takes no other)
        _ => {
            let len = crate::bvh::packed_indices(ib);
            if len == 0 {
                return Err(Refusal::Unreadable);
            }
            let header = crate::bvh::packed_indices_header(ib).ok_or(Refusal::Unreadable)?;
            let gpu = copy_of(ib, len)?;
            if gpu % 4 != 0 {
                return Err(Refusal::Alignment);
            }
            let held = copies.last().map_or(len, |(copy, ..)| copy.left(ib));
            // (the decoded buffer's address is set when it is made)
            (0, Some(((gpu & !15, gpu & 15, decode_room(held)), indices / 3, swap, ib, indices, header)))
        }
    };
    // SAFETY: triangle descriptions (`describe` makes only those).
    unsafe {
        let t = &mut desc.Anonymous.Triangles;
        t.Transform3x4 = 0;
        t.IndexBuffer = index_gpu;
        t.VertexBuffer.StartAddress = vertex_gpu;
    }
    #[cfg(feature = "diagnostics")]
    let seen = Source {
        vertices_at: vb,
        indices_at: ib,
        transform_at: transform,
        stride,
        vertex_format,
        index_format,
        swap,
        vertices,
        indices,
    };
    #[cfg(not(feature = "diagnostics"))]
    let seen = ();
    Ok((desc, decode, positions, transform_bytes, seen))
}

/// Puts the jobs' transforms ([`Job::transforms`]) in `l`'s upload memory, 48 bytes each (on
/// 16 bytes, as D3D12 asks), and points their geometries' `Transform3x4` there. Without
/// upload memory the jobs that have transforms are taken out (counted: no buffer) and their
/// structures lose any host structure. In diagnostics builds the title's bytes are read again when the list is submitted, where the mirror read
/// them before, and compared ([`transforms_checked`]).
fn place_transforms(l: &HostList, jobs: &mut Vec<Job>) {
    let n: usize = jobs.iter().map(|j| j.transforms.len()).sum();
    if n == 0 {
        return;
    }
    let Some((gpu, data)) = l.scratch(48 * n as u64) else {
        C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
        let mut m = map();
        jobs.retain(|j| {
            if j.transforms.is_empty() {
                return true;
            }
            m.as_mut().and_then(|m| gone(m, j.dest));
            false
        });
        return;
    };
    let mut at = 0u64;
    for job in jobs.iter_mut() {
        for &(g, _, bytes) in &job.transforms {
            // SAFETY: `data` maps `48 * n` bytes of upload memory the list holds until it is
            // reset; `at` stays below that.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<u8>(), data.add(at as usize), 48) };
            job.geometries[g].Anonymous.Triangles.Transform3x4 = gpu + at;
            at += 48;
        }
    }
    C[C_TRANSFORMS].fetch_add(n as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        let kept: Vec<(u64, [u32; 12])> =
            jobs.iter().flat_map(|j| j.transforms.iter().map(|&(_, at, bytes)| (at, bytes))).collect();
        l.defer_host(move || transforms_checked(&kept));
    }
}

/// The transforms' check (diagnostics builds), at the
/// submission of the list a call's builds were recorded on: the title's 48 bytes at each
/// transform's address against those read at the call ([`TRANSFORM_CHECK`]).
#[cfg(feature = "diagnostics")]
fn transforms_checked(kept: &[(u64, [u32; 12])]) {
    for &(at, bytes) in kept {
        let mut now = [0u32; 12];
        // SAFETY: plain data of 48 bytes.
        let to = unsafe { std::slice::from_raw_parts_mut(now.as_mut_ptr().cast::<u8>(), 48) };
        let i = if !crate::host::read_title(at as *const u8, to) {
            T_UNREADABLE
        } else if now != bytes {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    "host ray tracing: a geometry transform changed in title memory between the title's build call and \
                     the submission of its list, the build used the bytes at the call (the first 8 are said)"
                );
            }
            T_CHANGED
        } else {
            T_SAME
        };
        TRANSFORM_CHECK[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// The transforms' check since the last report: the same at the submission, changed, not
/// readable.
#[cfg(feature = "diagnostics")]
static TRANSFORM_CHECK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(feature = "diagnostics")]
const T_SAME: usize = 0;
#[cfg(feature = "diagnostics")]
const T_CHANGED: usize = 1;
#[cfg(feature = "diagnostics")]
const T_UNREADABLE: usize = 2;

/// Records `jobs` on the host list of the title's list `list`: the decodes and instance
/// passes, then the builds and the compacted sizes.
fn record(list: usize, jobs: Vec<Job>, rehydrate: bool) {
    let copies = COPIES.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if jobs.is_empty() {
        return;
    }
    let Some(ready) = made() else { return };
    let this = list as crate::object::This;
    let mut async_blas_track = false;
    let tail = if crate::t4::enabled() {
        let p78_on = crate::t4::p78_enabled();
        let async_on = async_blas::enabled();
        if !async_on {
            if !rehydrate && crate::list::t4_eligible(this) {
                use crate::t4::Reject;
                if jobs.iter().any(|job| job.flags & ALLOW_COMPACTION != 0) {
                    reject_compaction(jobs.iter());
                    None
                } else if jobs.iter().any(|job| job.early_refused || !job.posts.is_empty() || nvapi_triangles(&job.geometries)) {
                    crate::t4::rejected(Reject::BuildEffects);
                    None
                } else {
                    crate::list::t4_tail()
                }
            } else {
                None
            }
        } else {
            let summaries: Vec<async_blas::JobSummary> = jobs
                .iter()
                .map(|job| async_blas::JobSummary {
                    top: job.top,
                    flags: job.flags,
                    has_posts: !job.posts.is_empty(),
                    early_refused: job.early_refused,
                    nvapi_triangles: nvapi_triangles(&job.geometries),
                })
                .collect();
            match async_blas::evaluate_batch(p78_on, true, rehydrate, &summaries) {
                async_blas::GateVerdict::Allow { require_p78 } => {
                    if crate::list::t4_eligible_for(this, require_p78) {
                        let t = crate::list::t4_tail();
                        if !require_p78 {
                            if t.is_some() {
                                async_blas::note_eligible();
                                async_blas_track = true;
                            } else {
                                async_blas::note_fallback(async_blas::FallbackReason::PacketRecordFailed);
                            }
                        }
                        t
                    } else {
                        if !require_p78 {
                            async_blas::note_fallback(async_blas::FallbackReason::ListIneligible);
                        }
                        None
                    }
                }
                async_blas::GateVerdict::Fallback(reason) => {
                    async_blas::note_fallback(reason);
                    match reason {
                        async_blas::FallbackReason::Compaction => reject_compaction(jobs.iter()),
                        async_blas::FallbackReason::Posts
                        | async_blas::FallbackReason::EarlyRefused
                        | async_blas::FallbackReason::NvapiRefused => {
                            crate::t4::rejected(crate::t4::Reject::BuildEffects);
                        }
                        _ => {}
                    }
                    None
                }
            }
        }
    } else {
        None
    };
    let done = crate::list::with_recording(this, |l, state| {
        for (copy, at, len) in &copies {
            copy.refresh(l, *at, *len, Ask::sized(Who::RtRange, *len));
        }
        let passes = record_jobs(ready, l, jobs, rehydrate, tail.is_some(), async_blas_track);
        if passes {
            // Our passes set the compute root signature and pipeline.
            state.host_compute_lost();
        }
        l.has_t4_packet()
    });
    if done == Some(true) {
        crate::list::finish_t4_build(this, tail.expect("packet has a DIRECT continuation"));
    } else if let Some(tail) = tail {
        tail.close();
    }
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
}

/// Takes the next entry for a job index from an index-sorted table list.
#[inline]
fn next_indexed<'a, T>(items: &'a [(usize, T)], cursor: &mut usize, index: usize) -> Option<&'a T> {
    while items.get(*cursor).is_some_and(|(at, _)| *at < index) {
        *cursor += 1;
    }
    let (at, item) = items.get(*cursor)?;
    if *at != index {
        return None;
    }
    *cursor += 1;
    Some(item)
}

/// The instances in a build call can use one immutable upload until the
/// BLAS map changes. Keep the snapshot alive so its identity cannot be
/// reused for a different table.
fn instance_table<T>(
    cached: &mut Option<(Arc<T>, [u64; 2])>,
    snapshot: &Arc<T>,
    upload: impl FnOnce(&T) -> Option<[u64; 2]>,
) -> Option<[u64; 2]> {
    if let Some((old, addresses)) = cached
        && Arc::ptr_eq(old, snapshot)
    {
        return Some(*addresses);
    }
    let addresses = upload(snapshot)?;
    *cached = Some((snapshot.clone(), addresses));
    Some(addresses)
}

fn upload_instance_table(list: &HostList, live: &Live) -> Option<[u64; 2]> {
    if let Some((upload, offsets_at)) = &live.upload {
        if list.first(Arc::as_ptr(upload) as usize) {
            list.hold(Box::new(upload.clone()));
        }
        return Some([upload.gpu, upload.gpu + *offsets_at]);
    }
    let offsets_at = (live.table.len() * size_of::<u64>()).max(16);
    let size = offsets_at + (live.offsets.len() * size_of::<u32>()).max(16);
    let (gpu, data) = list.scratch(size as u64)?;
    // SAFETY: the list holds `size` upload bytes and the two slices fit
    // in disjoint regions of that allocation.
    unsafe {
        std::ptr::copy_nonoverlapping(live.table.as_ptr(), data.cast(), live.table.len());
        std::ptr::copy_nonoverlapping(live.offsets.as_ptr(), data.add(offsets_at).cast(), live.offsets.len());
    }
    Some([gpu, gpu + offsets_at as u64])
}

/// Whether the compacted-size buffer transition joins `after` in [`record_jobs`]
/// instead of queueing a separate barrier batch in [`give_sizes`]
/// (`LARP_RT_LEAN_BARRIERS`, on unless `0` / `off`).
fn lean_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_lean_barriers(std::env::var("LARP_RT_LEAN_BARRIERS").ok().as_deref());
        if !on {
            tracing::info!("host ray tracing: separate compacted-size transition barrier (LARP_RT_LEAN_BARRIERS=0)");
        }
        on
    })
}

fn parse_lean_barriers(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false" | "no"))
}

/// [`record`] on the host list `l`; whether a pass of ours ran.
#[inline(never)]
fn record_jobs(
    ready: &Ready, l: &HostList, mut jobs: Vec<Job>, rehydrate: bool, try_t4: bool, async_blas_track: bool,
) -> bool {
    let _zone = larp_tracy::zone!("ray tracing: host structure builds recorded");
    let Ok(l4) = l.list().cast::<ID3D12GraphicsCommandList4>() else { return false };
    place_transforms(l, &mut jobs);
    if jobs.is_empty() {
        return false;
    }
    let reset = RESET_CENSUS.load(Ordering::Acquire);
    if reset != 0 && reset % 3 == 0 && jobs.iter().any(|job| job.top)
        && RESET_CENSUS.compare_exchange(reset, reset + 1, Ordering::AcqRel, Ordering::Acquire).is_ok()
    {
        reset_memory_census(reset / 3, "post_teardown");
    }
    reuse_job_indices(l, &mut jobs);
    // Pre-validate block-backed full BLAS builds (including failed updates promoted to full)
    // before Phase B snapshots `live()` for TLAS instance translation.
    // To preserve strict submission order, only destinations that have NO earlier or later
    // non-refused job in this batch are evicted from `MAP` before Phase B; any refused job
    // sharing a destination with another job in this batch still executes its `MAP` eviction
    // at its exact Phase C position `k`.
    let mut pre_refused: Vec<bool> = jobs.iter().map(|j| j.early_refused).collect();
    let mut pre_evicted = vec![false; jobs.len()];
    prevalidate_rt_builds(&mut jobs, &mut pre_refused, &mut pre_evicted);
    let mut passes = false;
    let mut kept = scratch::take();
    let written: Vec<ID3D12Resource> = std::mem::take(&mut kept.written);
    let mut written_pooled: Vec<PooledUav> = Vec::new();
    let mut tables: Vec<scratch::Table> = std::mem::take(&mut kept.tables);
    let mut barriers: Vec<D3D12_RESOURCE_BARRIER> = std::mem::take(&mut kept.barriers);
    let mut descs: Vec<scratch::Desc> = std::mem::take(&mut kept.descs);
    let mut build_memory: Vec<scratch::BuildMem> = std::mem::take(&mut kept.scratch_at);
    let mut writes: Vec<(usize, Arc<Range>)> = std::mem::take(&mut kept.writes);
    let mut tops: Vec<scratch::Top> = std::mem::take(&mut kept.tops);
    let mut rt_ranges: Vec<(u64, u64)> = std::mem::take(&mut kept.rt_ranges);
    let mut instances_prepared = InstanceBatch::default();
    let mut cached_ib_resources: Vec<ID3D12Resource> = Vec::new();
    let pre_decode_ordered = decode_job_inputs(
        ready, l, &mut jobs, &mut pre_refused, &mut pre_evicted,
        &mut written_pooled, &mut cached_ib_resources, &mut passes,
    );
    // Top levels: the instances with host addresses, and each instance's copy in the top
    // level's instance array. (Entries stay in job-index order for `next_indexed` below.)
    let mut table_upload = None;
    let mut t4_snapshots = if try_t4 { vec![None; jobs.len()] } else { Vec::new() };
    let mut tlas_lives: Vec<Option<Arc<Live>>> = vec![None; jobs.len()];
    translate_job_instances(
        ready, l, &mut jobs, &pre_refused, try_t4, &mut table_upload,
        &mut instances_prepared, &mut passes, &mut t4_snapshots, &mut tlas_lives, &mut tables, &mut written_pooled,
    );
    finish_instance_inputs(ready, l, &instances_prepared, &mut written_pooled, &cached_ib_resources, &mut barriers);
    // The builds.
    let mut scratch_len = 0u64;
    let narrow_rt = narrow_rt_barriers_on();
    let mut build_resources: Vec<Option<(ID3D12Resource, Option<ID3D12Resource>)>> =
        if narrow_rt { vec![None; jobs.len()] } else { Vec::new() };
    let (job_size_slots, post) = reserve_job_size_slots(&jobs, &pre_refused);
    let record_id = alloc_record_id();
    let batch_submitted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let track_owned_compaction = rehydrate && post.is_some() && own_compaction();
    let mut compact_candidates = Vec::new();
    let mut saved_committed: HashMap<u64, (Structure, Option<Refit>, Option<ptlas::Slot>)> = HashMap::new();
    let mut last_tlas_refusal: HashMap<u64, usize> = HashMap::new();
    let mut last_map_owner: HashMap<u64, Option<usize>> = HashMap::new();
    let mut recorded_refits: Vec<u64> = Vec::new();
    let mut update_producer: Vec<Option<usize>> = vec![None; jobs.len()];
    let mut regen_live_at: Vec<Option<Arc<Live>>> = vec![None; jobs.len()];
    let mut last_post_refusal: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
    let mut dropped_structures: Vec<Structure> = Vec::new();
    let mut phase_c_refused_blases: Vec<u64> = Vec::new();
    let mut top_job_indices: Vec<usize> = Vec::new();
    let mut desc_stats: Vec<(usize, bool)> = Vec::new();
    plan_job_builds(l, &mut jobs, BuildPlanning {
        ready,
        tables: &tables,
        pre_refused: &pre_refused,
        pre_evicted: &pre_evicted,
        job_size_slots: &job_size_slots,
        tlas_lives: &tlas_lives,
        post: post.as_ref(),
        batch_submitted: &batch_submitted,
        record_id,
        rehydrate,
        track_owned_compaction,
        narrow_rt,
        scratch_len: &mut scratch_len,
        build_memory: &mut build_memory,
        build_resources: &mut build_resources,
        writes: &mut writes,
        tops: &mut tops,
        descs: &mut descs,
        compact_candidates: &mut compact_candidates,
        saved_committed: &mut saved_committed,
        last_tlas_refusal: &mut last_tlas_refusal,
        last_map_owner: &mut last_map_owner,
        recorded_refits: &mut recorded_refits,
        update_producer: &mut update_producer,
        regen_live_at: &mut regen_live_at,
        last_post_refusal: &mut last_post_refusal,
        dropped_structures: &mut dropped_structures,
        phase_c_refused_blases: &mut phase_c_refused_blases,
        top_job_indices: &mut top_job_indices,
        desc_stats: &mut desc_stats,
    });
    regenerate_job_instances(
        ready, l, &jobs, &regen_live_at, try_t4, &mut t4_snapshots, &mut passes,
        &mut descs, &mut barriers, &update_producer, &mut build_memory,
        &mut desc_stats, &mut tops, &mut top_job_indices, &mut last_map_owner,
        &mut dropped_structures, &mut last_tlas_refusal, &mut last_post_refusal,
    );
    drop(dropped_structures);
    invalidate_job_refusals(&last_post_refusal, &last_tlas_refusal);
    if descs.is_empty() {
        // A prepared instance array can still be visible to later title work.
        if !instances_prepared.arrays.is_empty() {
            // SAFETY: an open list.
            unsafe { l.list().ResourceBarrier(&[uav_barrier()]) };
        }
        kept.give(written, tables, barriers, descs, build_memory, writes, tops, rt_ranges);
        return passes;
    }
    let t4_packet = try_record_t4_jobs(try_t4, async_blas_track, post.as_ref(), &jobs, &descs, &build_memory, &t4_snapshots);
    // The layer's scratch, for a rehydrate call's builds.
    SCRATCH_MOST.fetch_max(scratch_len, Ordering::Relaxed);
    let scratch = if scratch_len == 0 || t4_packet.is_some() {
        None
    } else {
        let Some(scratch) = take_transient_uav(scratch_len, false, "ray tracing scratch") else {
            let mut oom_posts = Vec::new();
            evict_unbuilt_jobs(&jobs, &descs, &mut oom_posts);
            if !instances_prepared.arrays.is_empty() {
                // SAFETY: an open list with instance array writes to finish.
                unsafe { l.list().ResourceBarrier(&[uav_barrier()]) };
            }
            kept.give(written, tables, barriers, descs, build_memory, writes, tops, rt_ranges);
            return passes;
        };
        Some(scratch)
    };
    let base = scratch.as_ref().map_or(0, |s| s.gpu);
    let (parallel_mode, parallel_rt, pure_tlas) = prepare_job_build_barriers(
        ready, l, &l4, &jobs, post.as_ref(), &descs, &tops, &build_memory,
        &mut rt_ranges, &writes, &mut barriers, base, t4_packet.is_none(), pre_decode_ordered,
    );
    l.used_pipeline("[layer: host ray-tracing builds]");
    // The copies of the positions, from what the builds read.
    if !writes.is_empty() {
        write_copies(&ready.copies, l, &jobs, &writes);
        passes = true;
    }
    crate::cardzones::own(l, "layer: ray-tracing structure builds");
    let lean = lean_barriers();
    if let Some(packet) = t4_packet {
        l.set_t4_packet(packet);
    } else {
        let recorded = record_direct_job_builds(
            ready, l, &l4, &jobs, post.as_ref(), &mut descs, &build_memory,
            scratch.as_ref(), &build_resources, base, narrow_rt, lean, parallel_rt, parallel_mode, pure_tlas,
            &rt_ranges, &mut barriers, &writes,
        );
        if !recorded {
            // No dependent build after the refusal was recorded. An earlier in-place
            // build may already have overwritten its predecessor, so invalidate this
            // recording rather than restoring potentially stale structures.
            let dests: Vec<_> = descs.iter().map(|(_, k, _)| jobs[*k].dest).collect();
            cancel_unsubmitted_recording(record_id, &dests, &recorded_refits, &[], &[], HashMap::new());
            crate::host::retire(saved_committed);
            for (_, k, _) in &descs {
                invalidate_post_slots(&jobs[*k].posts);
                if jobs[*k].top { invalidate_refused_tlas(jobs[*k].dest); }
            }
            if let Some(scratch) = scratch { l.hold(Box::new(scratch)); }
            if let Some(post) = post { l.hold(Box::new(post)); }
            kept.give(written, tables, barriers, descs, build_memory, writes, tops, rt_ranges);
            return passes;
        }
    }
    for &(counter, update_unsized) in &desc_stats {
        C[counter].fetch_add(1, Ordering::Relaxed);
        if update_unsized {
            C[C_UPDATE_UNSIZED].fetch_add(1, Ordering::Relaxed);
        }
    }
    if reset != 0 && !tops.is_empty() {
        let waiting = reset / 3 * 3 + 1;
        if RESET_CENSUS.compare_exchange(waiting, 0, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            l.defer_host(move || crate::host::retire(ResetBuilt(waiting / 3)));
        }
    }
    let mut pending_tokens: Vec<(u64, u64)> = Vec::new();
    for ((dest, resource, gpu, span, holds, build_gen), &top_k) in tops.iter().zip(&top_job_indices) {
        if last_tlas_refusal.get(dest).is_none_or(|&rk| top_k > rk)
            && let Some(token) = shown_built(l, *dest, resource, *gpu, span, holds, *build_gen)
        {
            pending_tokens.push((*dest, token));
        }
    }
    if let Some(post) = post.as_ref().filter(|_| !compact_candidates.is_empty()) {
        enqueue_job_compactions(l, post, compact_candidates, &last_map_owner);
    }
    let recorded_slots = give_sizes(l, post.as_ref(), &jobs, &descs, &last_post_refusal, lean, parallel_mode);
    let recorded_dests: Vec<u64> = last_map_owner
        .iter()
        .filter_map(|(&dest, owner)| owner.map(|_| dest))
        .collect();
    recorded_refits.sort_unstable();
    recorded_refits.dedup();
    saved_committed.retain(|dest, _| last_map_owner.get(dest).copied().flatten().is_some());
    if !recorded_dests.is_empty()
        || !recorded_refits.is_empty()
        || !pending_tokens.is_empty()
        || !recorded_slots.is_empty()
    {
        let cancel = UnsubmittedCancel {
            submitted: batch_submitted,
            record_id,
            dests: recorded_dests,
            refit_dests: recorded_refits,
            pending_tokens,
            post_slots: recorded_slots,
            restore_committed: Mutex::new(saved_committed),
        };
        l.defer_host(move || {
            cancel.mark_submitted();
        });
    }
    if let Some(scratch) = scratch {
        l.hold(Box::new(scratch));
    }
    kept.give(written, tables, barriers, descs, build_memory, writes, tops, rt_ranges);
    drop(jobs);
    passes
}

#[inline(never)]
fn finish_instance_inputs(
    ready: &Ready, l: &HostList, instances_prepared: &InstanceBatch, written_pooled: &mut Vec<PooledUav>,
    cached_ib_resources: &[ID3D12Resource], barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
) {
    if !written_pooled.is_empty() || !cached_ib_resources.is_empty() {
        barriers.clear();
        barriers.reserve(written_pooled.len() + cached_ib_resources.len() + 2);
        if !instances_prepared.arrays.is_empty() {
            barriers.push(uav_barrier_for(&ready.counts));
            barriers.push(uav_barrier_for(&ready.copies._pool));
        }
        barriers.extend(
            written_pooled
                .iter()
                .map(PooledUav::resource)
                .chain(cached_ib_resources.iter())
                .map(|w| {
                    transition(w, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
                }),
        );
        // SAFETY: an open list, live buffers in unordered access.
        unsafe { l.list().ResourceBarrier(barriers) };
        for w in written_pooled.drain(..) {
            l.hold(Box::new(w));
        }
    }
}

#[inline(never)]
fn reserve_job_size_slots(jobs: &[Job], pre_refused: &[bool]) -> (Vec<Option<u32>>, Option<Arc<PostBuild>>) {
    C[C_POST_COMPACTABLE]
        .fetch_add(jobs.iter().filter(|j| j.flags & ALLOW_COMPACTION != 0).count() as u64, Ordering::Relaxed);
    // A qword of the call's post-build buffer reserved per job identity ([`plan_size_slots`])
    // so a job whose state changes before recording can never steal another job's slot.
    let (job_size_slots, sized) = {
        let m = map_read();
        let needs_slot: Vec<bool> = (0..jobs.len())
            .map(|i| {
                !pre_refused[i]
                    && takes_size(
                        jobs[i].flags,
                        standing(m.as_ref(), jobs, i).map(|s| s.compactable),
                        !jobs[i].posts.is_empty(),
                    )
            })
            .collect();
        plan_size_slots(&needs_slot)
    };
    let post = (sized > 0).then(|| post_build(u64::from(sized))).flatten();
    (job_size_slots, post)
}

#[inline(never)]
fn invalidate_job_refusals(last_post_refusal: &BTreeMap<u64, usize>, last_tlas_refusal: &HashMap<u64, usize>) {
    if !last_post_refusal.is_empty() {
        let refused_dests: Vec<u64> = last_post_refusal.keys().copied().collect();
        invalidate_post_slots(&refused_dests);
    }
    // Cancel pending publications and clear `built` for every destination that experienced a
    // TLAS refusal in this batch; any surviving `tops` entry with `top_k > last_refusal_k` will
    // schedule its fresh publication right after builds are recorded below.
    if !last_tlas_refusal.is_empty() {
        let mut dests: Vec<u64> = last_tlas_refusal.keys().copied().collect();
        dests.sort_unstable();
        for dest in dests {
            invalidate_refused_tlas(dest);
        }
    }
}

#[inline(never)]
fn try_record_t4_jobs(
    try_t4: bool, async_blas_track: bool, post: Option<&Arc<PostBuild>>, jobs: &[Job], descs: &[scratch::Desc],
    build_memory: &[scratch::BuildMem], t4_snapshots: &[Option<crate::t4::Snapshot>],
) -> Option<crate::t4::Packet> {
    if try_t4 {
        use crate::t4::Reject;
        let packet = if post.is_some() {
            count_compaction_sources(&COMPACTION_REJECTS, jobs.iter().map(|job| (job.flags, job.own_compaction)));
            if async_blas_track {
                async_blas::note_fallback(async_blas::FallbackReason::PostBuildPresent);
            }
            Err(Reject::Compaction)
        } else if jobs.iter().any(|job| !job.posts.is_empty()) {
            if async_blas_track {
                async_blas::note_fallback(async_blas::FallbackReason::Posts);
            }
            Err(Reject::BuildEffects)
        } else if !async_blas_track && jobs.iter().any(|job| nvapi_triangles(&job.geometries)) {
            Err(Reject::BuildEffects)
        } else {
            let mut nvapi_count = 0u64;
            let builds = descs.iter().zip(build_memory).map(|((desc, k, _), &(_, scratch_bytes, result_bytes))| {
                let nvapi = nvapi_triangles(&jobs[*k].geometries);
                if nvapi {
                    nvapi_count += 1;
                }
                crate::t4::Build {
                    desc,
                    scratch_bytes,
                    result_bytes,
                    snapshot: t4_snapshots[*k].as_ref(),
                    nvapi_triangles: nvapi,
                }
            }).collect::<Vec<_>>();
            let recorded = host().ok_or(Reject::Allocation).and_then(|host| crate::t4::Packet::record_kind(host, &builds, async_blas_track));
            if async_blas_track {
                match &recorded {
                    Ok(_) => async_blas::note_packet_recorded(descs.len() as u64, nvapi_count),
                    Err(Reject::BuildEffects) => async_blas::note_fallback(async_blas::FallbackReason::NvapiRefused),
                    Err(_) => async_blas::note_fallback(async_blas::FallbackReason::PacketRecordFailed),
                }
            }
            recorded
        };
        packet.inspect_err(|&why| crate::t4::rejected(why)).ok()
    } else {
        None
    }
}

#[inline(never)]
#[cold]
fn evict_unbuilt_jobs(jobs: &[Job], descs: &[scratch::Desc], oom_posts: &mut Vec<u64>) {
    // The structures stay mapped but unbuilt this time: they are taken out.
    let mut oom_dropped = Vec::new();
    let mut oom_tops = Vec::new();
    {
        let mut m = map();
        for (_, k, _) in descs {
            if let Some(old) = m.as_mut().and_then(|m| gone(m, jobs[*k].dest)) {
                oom_dropped.push(old);
            }
            if jobs[*k].top {
                oom_tops.push(jobs[*k].dest);
            }
            oom_posts.extend_from_slice(&jobs[*k].posts);
        }
    }
    drop(oom_dropped);
    invalidate_post_slots(oom_posts);
    oom_tops.sort_unstable();
    oom_tops.dedup();
    for dest in oom_tops {
        invalidate_refused_tlas(dest);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_job_build_barriers(
    ready: &Ready, l: &HostList, l4: &ID3D12GraphicsCommandList4, jobs: &[Job], post: Option<&Arc<PostBuild>>,
    descs: &[scratch::Desc], tops: &[scratch::Top], build_memory: &[scratch::BuildMem],
    rt_ranges: &mut Vec<(u64, u64)>, writes: &[(usize, Arc<Range>)], barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
    base: u64, direct: bool, pre_decode_ordered: bool,
) -> (bool, bool, bool) {
    // Loom C66/C67A: unlock parallel RT overlap for disjoint pure-BLAS and pure-TLAS
    // batches whenever no GPU `CopyBufferRegion` from `post.resource` runs.
    let parallel_mode = crate::perf_flags::rt_parallel_blas();
    let has_gpu_post_copy = post.is_some()
        && descs.iter().any(|(_, k, slot)| {
            slot.is_some()
                && jobs[*k]
                    .posts
                    .iter()
                    .any(|&dest| !crate::pieces::holds(dest, 8)
                        && (crate::perf_flags::m6_de_uma() || !crate::regions::owned(dest as usize, 8)))
        });
    let pure_blas = tops.is_empty();
    let pure_tlas = !tops.is_empty() && tops.len() == descs.len();
    let parallel_rt = parallel_mode && (pure_blas || pure_tlas) && !has_gpu_post_copy;
    rt_ranges.clear();
    if parallel_rt && direct {
        rt_ranges.reserve(descs.len() * 2 + writes.len());
        for ((desc, _, _), &(at, scratch_size, result_size)) in descs.iter().zip(build_memory) {
            let s_start = match at {
                Ok(title) => title,
                Err(offset) => base + offset,
            };
            rt_ranges.push((s_start, s_start.saturating_add(scratch_size.max(1))));
            let d_start = desc.DestAccelerationStructureData;
            rt_ranges.push((d_start, d_start.saturating_add(result_size.max(1))));
        }
        let pool_gpu = ready.copies.gpu;
        for (_, r) in writes {
            rt_ranges.push((pool_gpu.saturating_add(r.at), pool_gpu.saturating_add(r.at + r.len.max(1))));
        }
    }
    let overlap_rt = if parallel_rt && direct {
        crate::barriers::prepare_blas_batch(l, rt_ranges, pure_tlas).is_overlap()
    } else {
        crate::barriers::flush(l);
        false
    };
    l.mark_work();
    l.note_rt_write();
    if parallel_mode {
        if !overlap_rt && !pre_decode_ordered {
            // SAFETY: an open list; scoped Enhanced Barrier (`ALL_SHADING` on DIRECT lists so prior
            // graphics/compute producers drain before BLAS build; `COMPUTE_SHADING` on COMPUTE lists).
            // `post.resource` is freshly created in COMMON and implicitly promotes to UAV.
            unsafe {
                rt_global_barrier(
                    l,
                    rt_pre_shading_sync(l)
                        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING
                        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
                        | D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                );
            }
        }
    } else {
        // Legacy path (`LARP_RT_PARALLEL_BLAS=0`).
        barriers.clear();
        if !pre_decode_ordered {
            barriers.push(uav_barrier());
        }
        if let Some(p) = post {
            barriers.push(transition(&p.resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        }
        if !barriers.is_empty() {
            // SAFETY: an open list; the post-build buffer is new, in the common state.
            unsafe { l4.ResourceBarrier(barriers) };
        }
    }
    (parallel_mode, parallel_rt, pure_tlas)
}

#[inline(never)]
fn enqueue_job_compactions(
    l: &HostList, post: &Arc<PostBuild>, compact_candidates: Vec<(usize, PendingCompact<Lease>)>,
    last_map_owner: &HashMap<u64, Option<usize>>,
) {
    let candidates: Vec<_> = compact_candidates.into_iter()
        .filter_map(|(k, candidate)| (last_map_owner.get(&candidate.0) == Some(&Some(k))).then_some(candidate))
        .collect();
    if !candidates.is_empty() {
        let post = post.clone();
        l.after_signal(move |fence| {
            let _ = post.producer.set(fence);
            post.compact_seen_at.store(crate::host::started(), Ordering::Release);
            requeue_own_compactions(candidates);
        });
    }
}

#[inline(never)]
fn reuse_job_indices(l: &HostList, jobs: &mut [Job]) {
    // Reuse decoded format-53 index buffers for matching dynamic BLAS updates (`PERFORM_UPDATE`).
    // Use `standing()` by index under read guard so a destination rebuilt earlier in the same
    // batch never stale-reuses pre-batch decoded indices.
    for index in 0..jobs.len() {
        if jobs[index].early_refused || jobs[index].top || jobs[index].decodes.is_empty() || jobs[index].flags & 0x20 == 0 {
            continue;
        }
        let cached = {
            let map_guard = map_read();
            reusable_decoded_ibs(map_guard.as_ref(), jobs, index)
        };
        let job = &mut jobs[index];
        if let Some(cached) = cached
            && decoded_ibs_match(&cached.entries, &job.decode_keys)
        {
            for &(key, off) in &cached.entries {
                job.geometries[key.geom].Anonymous.Triangles.IndexBuffer = cached.gpu + off;
            }
            l.keep(&cached.resource);
            job.decodes.clear();
            job.decode_keys.clear();
            job.cached_ibs = Some(cached);
        }
    }
}

#[inline(never)]
fn prevalidate_rt_builds(jobs: &mut [Job], pre_refused: &mut [bool], pre_evicted: &mut [bool]) {
    for k in 0..jobs.len() {
        if pre_refused[k] || jobs[k].top {
            continue;
        }
        let Some(block) = jobs[k].block.clone() else {
            continue;
        };
        let dest = jobs[k].dest;
        let flags = jobs[k].flags;
        let updating = if flags & 0x20 != 0 {
            let earlier_builds = (0..k).any(|j| !pre_refused[j] && jobs[j].dest == dest);
            earlier_builds || {
                let m = map_read();
                standing(m.as_ref(), jobs, k).is_some()
            }
        } else {
            false
        };
        if updating {
            if jobs[k]
                .scratch
                .is_some_and(|(_, range)| jobs[k].info.UpdateScratchDataSizeInBytes > range)
            {
                pre_refused[k] = true;
                C[C_SCRATCH_SHORT].fetch_add(1, Ordering::Relaxed);
                jobs[k].decodes.clear();
                jobs[k].decode_keys.clear();
                jobs[k].positions.clear();
            }
            continue;
        }
        let title_range = Some(verified_title_range(dest, &block));
        let write_bytes = jobs[k].info.ResultDataMaxSizeInBytes;
        let spanned = jobs[k].span.as_ref().map(|s| s.1);
        let bounds_err = check_build_bounds(dest, write_bytes, spanned, title_range).err();
        if bounds_err.is_some()
            && promote_oversized_blas_to_slab(jobs[k].top, dest, write_bytes, spanned, title_range)
        {
            // Valid title BLAS range is smaller than the host full-build size (e.g. an update
            // promoted to full rebuild): promote placement to a host slab instead of refusing
            // and evicting in a loop.
            jobs[k].block = None;
            jobs[k].span = None;
            if jobs[k]
                .scratch
                .is_some_and(|(_, range)| jobs[k].info.ScratchDataSizeInBytes > range)
            {
                jobs[k].scratch = None;
            }
            continue;
        }
        let scratch_short = jobs[k]
            .scratch
            .is_some_and(|(_, range)| jobs[k].info.ScratchDataSizeInBytes > range);
        if bounds_err.is_some() || scratch_short {
            note_static_trace_refusal(false, traversal_flags_with(false, flags, false, prefer_static_trace(), false));
            pre_refused[k] = true;
            if let Some(room) = bounds_err {
                jobs[k].unplaced = true;
                C[C_LARGER].fetch_add(1, Ordering::Relaxed);
                log_refused_larger(dest, write_bytes, room, flags & 0x20 != 0, spanned.is_none());
            } else {
                C[C_SCRATCH_SHORT].fetch_add(1, Ordering::Relaxed);
            }
            jobs[k].decodes.clear();
            jobs[k].decode_keys.clear();
            jobs[k].positions.clear();
        }
    }
    for k in 0..jobs.len() {
        if !pre_refused[k] {
            continue;
        }
        if should_pre_evict_refused(jobs.iter().map(|j| (j.dest, j.top)), pre_refused, k) {
            let dest = jobs[k].dest;
            pre_evicted[k] = true;
            let old = map().as_mut().and_then(|m| refused_structure(m, &jobs[k]).taken());
            if let Some(old) = old {
                ended(dest, Some(old));
            }
            invalidate_post_slots(&jobs[k].posts);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_job_inputs(
    ready: &Ready, l: &HostList, jobs: &mut [Job], pre_refused: &mut [bool], pre_evicted: &mut [bool],
    written_pooled: &mut Vec<PooledUav>, cached_ib_resources: &mut Vec<ID3D12Resource>, passes: &mut bool,
) -> bool {
    let mut pre_decode_ordered = false;
    let mut decode_bound = false;
    ready.refusals.say();
    // Decode format-53 index buffers for `ALLOW_UPDATE` BLASes into dedicated cached buffers
    // so subsequent `PERFORM_UPDATE` builds skip re-decoding unchanged packed index buffers.
    for job in jobs.iter_mut() {
        if job.top || job.decodes.is_empty() || job.flags & 0x1 == 0 {
            continue;
        }
        let ib_bytes: u64 = job.decodes.iter().map(|d| decoded_indices(d.2)).sum();
        if ib_bytes == 0 || ib_bytes > 16 * 1024 * 1024 {
            continue;
        }
        let Some(buf) = buffer(ib_bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing cached decoded ibs") else {
            continue;
        };
        if !pre_decode_ordered {
            crate::barriers::flush_for_dispatch(l);
            l.mark_work();
            // SAFETY: an open list; decoders may read prior title shader writes.
            unsafe { l.list().ResourceBarrier(&[uav_barrier()]) };
            pre_decode_ordered = true;
        }
        if !decode_bound {
            ready.decode.bind(l);
            decode_bound = true;
        }
        // SAFETY: a live buffer.
        let base = unsafe { buf.GetGPUVirtualAddress() };
        let mut at = 0u64;
        let mut entries = Vec::with_capacity(job.decodes.len());
        let decodes = std::mem::take(&mut job.decodes);
        let keys = std::mem::take(&mut job.decode_keys);
        for (&(g, (source, bias, room), triangles, swap), &key) in decodes.iter().zip(keys.iter()) {
            // SAFETY: an open list, live buffers (the copy is held by the list).
            unsafe {
                let constants = [triangles, u32::from(swap), bias as u32, decode_limit(job, g), room];
                l.list().SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
                l.list().SetComputeRootShaderResourceView(1, source);
                l.list().SetComputeRootUnorderedAccessView(2, base + at);
                l.list().SetComputeRootUnorderedAccessView(3, ready.refusals.address());
                l.list().Dispatch(triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
                job.geometries[g].Anonymous.Triangles.IndexBuffer = base + at;
            }
            entries.push((key, at));
            at += decoded_indices(triangles);
            C[C_DECODED].fetch_add(1, Ordering::Relaxed);
        }
        l.keep(&buf);
        cached_ib_resources.push(buf.clone());
        job.cached_ibs = Some(Arc::new(CachedDecodedIbs { resource: buf, gpu: base, entries }));
        *passes = true;
    }
    // Remaining decoded indices (non-updatable BLASes or fallback) and quantised positions
    // (12 bytes a vertex): one transient buffer for the call.
    let decoded: u64 = jobs
        .iter()
        .flat_map(|j| {
            let indices = j.decodes.iter().map(|d| decoded_indices(d.2));
            indices.chain(j.positions.iter().map(|p| (u64::from(p.2) * 12).next_multiple_of(256)))
        })
        .sum();
    if decoded > 0
        && let Some(out) = take_transient_uav(decoded, true, "ray tracing decoded inputs")
    {
        if !pre_decode_ordered {
            crate::barriers::flush_for_dispatch(l);
            l.mark_work();
            // The decoders can read title shader writes, just like the builds.
            // SAFETY: an open list.
            unsafe { l.list().ResourceBarrier(&[uav_barrier()]) };
            pre_decode_ordered = true;
        }
        let base = out.gpu;
        let mut at = 0u64;
        if !decode_bound && jobs.iter().any(|j| !j.decodes.is_empty()) {
            ready.decode.bind(l);
        }
        for job in jobs.iter_mut() {
            for &(g, (source, bias, room), triangles, swap) in &job.decodes {
                // SAFETY: an open list, live buffers (the copy is held by the list).
                unsafe {
                    let constants = [triangles, u32::from(swap), bias as u32, decode_limit(job, g), room];
                    l.list().SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
                    l.list().SetComputeRootShaderResourceView(1, source);
                    l.list().SetComputeRootUnorderedAccessView(2, base + at);
                    l.list().SetComputeRootUnorderedAccessView(3, ready.refusals.address());
                    l.list().Dispatch(triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
                    job.geometries[g].Anonymous.Triangles.IndexBuffer = base + at;
                }
                at += decoded_indices(triangles);
                C[C_DECODED].fetch_add(1, Ordering::Relaxed);
            }
        }
        if jobs.iter().any(|j| !j.positions.is_empty()) {
            ready.positions.bind(l);
        }
        for job in jobs.iter_mut() {
            for &(g, (source, bias), vertices, stride) in &job.positions {
                // SAFETY: an open list, live buffers (the copy is held by the list).
                unsafe {
                    let constants = [vertices, stride, bias as u32, u32::from(rt_sanitize())];
                    l.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    l.list().SetComputeRootShaderResourceView(1, source);
                    l.list().SetComputeRootUnorderedAccessView(2, base + at);
                    l.list().Dispatch(vertices.div_ceil(64).max(1), 1, 1);
                    job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = base + at;
                }
                at += (u64::from(vertices) * 12).next_multiple_of(256);
                C[C_POSITIONS].fetch_add(1, Ordering::Relaxed);
                C[C_POSITION_VERTICES].fetch_add(u64::from(vertices), Ordering::Relaxed);
            }
        }
        *passes = true;
        written_pooled.push(out);
    } else if decoded > 0 {
        // No buffer: mark affected jobs refused in-place so indices stay aligned with `pre_refused`.
        for (k, j) in jobs.iter_mut().enumerate() {
            if j.decodes.is_empty() && j.positions.is_empty() {
                continue;
            }
            pre_refused[k] = true;
            j.decodes.clear();
            j.decode_keys.clear();
            j.positions.clear();
        }
        for k in 0..jobs.len() {
            if !pre_refused[k] || pre_evicted[k] {
                continue;
            }
            if should_pre_evict_refused(jobs.iter().map(|j| (j.dest, j.top)), pre_refused, k) {
                let dest = jobs[k].dest;
                pre_evicted[k] = true;
                let old = map().as_mut().and_then(|m| refused_structure(m, &jobs[k]).taken());
                if let Some(old) = old {
                    ended(dest, Some(old));
                }
                invalidate_post_slots(&jobs[k].posts);
            }
        }
    }
    pre_decode_ordered
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn translate_job_instances(
    ready: &Ready, l: &HostList, jobs: &mut [Job], pre_refused: &[bool], try_t4: bool,
    table_upload: &mut Option<(Arc<Live>, [u64; 2])>,
    instances_prepared: &mut InstanceBatch, passes: &mut bool,
    t4_snapshots: &mut [Option<crate::t4::Snapshot>], tlas_lives: &mut [Option<Arc<Live>>],
    tables: &mut Vec<scratch::Table>, written_pooled: &mut Vec<PooledUav>,
) {
    let mut bound_table = None;
    for (k, job) in jobs.iter_mut().enumerate() {
        if pre_refused[k] {
            continue;
        }
        // (an empty top level has its array too: a list recorded while it was empty binds it, and
        // may run after a build with instances)
        if job.top {
            job.array = instance_array(job);
        }
        let Some((source, bias, source_uav)) = job.instances.as_ref() else { continue };
        let (source, bias) = (*source, *bias);
        let Some(array) = job.array.clone() else {
            // No room for its instance array: the top level gets no host structure.
            continue;
        };
        let Some(out) = take_transient_uav(u64::from(job.count) * 64, true, "ray tracing instances") else {
            continue;
        };
        let live = live();
        let Some(addresses) = instance_table(table_upload, &live, |live| upload_instance_table(l, live)) else {
            continue;
        };
        let ptlas_pass = ready.ptlas_instances_pass();
        let (first, synchronize) = instances_prepared.push(array.at, *passes);
        if first {
            crate::barriers::flush_for_dispatch(l);
            if let Some((pass, inert_res, _)) = ptlas_pass {
                pass.bind(l);
                l.keep(inert_res);
            } else {
                ready.copies.instances.bind(l);
            }
            l.keep(&ready.counts);
        }
        l.hold(Box::new(array.clone()));
        #[cfg(feature = "diagnostics")]
        count_instances(&job.described, &live.table, &live.offsets);
        let array_gpu = ready.copies.gpu + array.at;
        let out_gpu = out.gpu;
        if try_t4 {
            t4_snapshots[k] = Some(crate::t4::Snapshot { buffer: out.resource().clone(), len: u64::from(job.count) * 64 });
        }
        l.mark_work();
        // SAFETY: an open list, live buffers.
        unsafe {
            if let Some((_, _, inert_gpu)) = ptlas_pass {
                let constants = [job.count, live.entries, bias, 0, inert_gpu as u32, (inert_gpu >> 32) as u32];
                l.list().SetComputeRoot32BitConstants(0, ptlas::INSTANCES_PTLAS_CONSTANTS, constants.as_ptr().cast(), 0);
            } else {
                let constants = [job.count, live.entries, bias, 0];
                l.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            }
            l.list().SetComputeRootShaderResourceView(1, source - u64::from(bias));
            if bound_table != Some(addresses) {
                l.list().SetComputeRootShaderResourceView(2, addresses[0]);
                l.list().SetComputeRootShaderResourceView(3, addresses[1]);
                bound_table = Some(addresses);
            }
            l.list().SetComputeRootUnorderedAccessView(4, out_gpu);
            if first {
                l.list().SetComputeRootUnorderedAccessView(
                    5,
                    ready.counts_gpu + u64::from(larp_shader::emit::sites::RT_COUNTS) * 4,
                );
            }
            l.list().SetComputeRootUnorderedAccessView(6, array_gpu);
            match synchronize {
                InstanceWait::None => {}
                InstanceWait::PriorWork => {
                    if let Some(src_res) = source_uav {
                        l.list().ResourceBarrier(&[
                            uav_barrier_for(&ready.copies._pool),
                            uav_barrier_for(&ready.counts),
                            uav_barrier_for(src_res),
                        ]);
                    } else {
                        l.list().ResourceBarrier(&[
                            uav_barrier_for(&ready.copies._pool),
                            uav_barrier_for(&ready.counts),
                        ]);
                    }
                }
                InstanceWait::SameArray => l.list().ResourceBarrier(&[uav_barrier_for(&ready.copies._pool)]),
            }
            l.list().Dispatch(job.count.div_ceil(64), 1, 1);
        }
        POS[X_ARRAYS].fetch_add(1, Ordering::Relaxed);
        *passes = true;
        tlas_lives[k] = Some(live.clone());
        tables.push((k, (out_gpu, live.holds.clone(), live.ranges.clone())));
        written_pooled.push(out);
    }
}

struct BuildPlanning<'a> {
    ready: &'a Ready,
    tables: &'a [scratch::Table],
    pre_refused: &'a [bool],
    pre_evicted: &'a [bool],
    job_size_slots: &'a [Option<u32>],
    tlas_lives: &'a [Option<Arc<Live>>],
    post: Option<&'a Arc<PostBuild>>,
    batch_submitted: &'a Arc<std::sync::atomic::AtomicBool>,
    record_id: u64,
    rehydrate: bool,
    track_owned_compaction: bool,
    narrow_rt: bool,
    scratch_len: &'a mut u64,
    build_memory: &'a mut Vec<scratch::BuildMem>,
    build_resources: &'a mut [Option<(ID3D12Resource, Option<ID3D12Resource>)>],
    writes: &'a mut Vec<(usize, Arc<Range>)>,
    tops: &'a mut Vec<scratch::Top>,
    descs: &'a mut Vec<scratch::Desc>,
    compact_candidates: &'a mut Vec<(usize, PendingCompact<Lease>)>,
    saved_committed: &'a mut HashMap<u64, (Structure, Option<Refit>, Option<ptlas::Slot>)>,
    last_tlas_refusal: &'a mut HashMap<u64, usize>,
    last_map_owner: &'a mut HashMap<u64, Option<usize>>,
    recorded_refits: &'a mut Vec<u64>,
    update_producer: &'a mut [Option<usize>],
    regen_live_at: &'a mut [Option<Arc<Live>>],
    last_post_refusal: &'a mut BTreeMap<u64, usize>,
    dropped_structures: &'a mut Vec<Structure>,
    phase_c_refused_blases: &'a mut Vec<u64>,
    top_job_indices: &'a mut Vec<usize>,
    desc_stats: &'a mut Vec<(usize, bool)>,
}

#[inline(never)]
fn plan_job_builds(l: &HostList, jobs: &mut [Job], plan: BuildPlanning<'_>) {
    let BuildPlanning {
        ready,
        tables,
        pre_refused,
        pre_evicted,
        job_size_slots,
        tlas_lives,
        post,
        batch_submitted,
        record_id,
        rehydrate,
        track_owned_compaction,
        narrow_rt,
        scratch_len,
        build_memory,
        build_resources,
        writes,
        tops,
        descs,
        compact_candidates,
        saved_committed,
        last_tlas_refusal,
        last_map_owner,
        recorded_refits,
        update_producer,
        regen_live_at,
        last_post_refusal,
        dropped_structures,
        phase_c_refused_blases,
        top_job_indices,
        desc_stats,
    } = plan;
    let mut table_cursor = 0;
    for (k, job) in jobs.iter_mut().enumerate() {
        let instances = next_indexed(tables, &mut table_cursor, k);
        if pre_refused[k] {
            record_post_refusals(last_post_refusal, &job.posts, k);
            if job.top {
                last_tlas_refusal.insert(job.dest, k);
            }
            if !pre_evicted[k]
                && let Refused::Gone(old) = map().as_mut().map_or(Refused::Gone(None), |m| refused_structure(m, job))
            {
                if let Some(old) = old {
                    dropped_structures.push(old);
                }
                last_map_owner.insert(job.dest, None);
                if !job.top {
                    phase_c_refused_blases.push(job.dest);
                }
            }
            continue;
        }
        if job.top && job.count > 0 && job.array.is_none() {
            // No room for its instance array (counted).
            if let Some(old) = map().as_mut().and_then(|m| gone(m, job.dest)) {
                dropped_structures.push(old);
            }
            last_map_owner.insert(job.dest, None);
            last_tlas_refusal.insert(job.dest, k);
            record_post_refusals(last_post_refusal, &job.posts, k);
            continue;
        }
        if job.top && job.count > 0 && instances.is_none() {
            Refusal::NoCopy.count();
            if let Some(old) = map().as_mut().and_then(|m| gone(m, job.dest)) {
                dropped_structures.push(old);
            }
            last_map_owner.insert(job.dest, None);
            last_tlas_refusal.insert(job.dest, k);
            record_post_refusals(last_post_refusal, &job.posts, k);
            continue;
        }
        // The structure mapped there now (its level, whether it takes updates, its size,
        // buffer and address, its range of a slab, and the flags + geometry signature it was
        // built with): the map is not locked over the host's calls below.
        let mapped = map_read().as_ref().and_then(|m| m.get(&job.dest)).map(|s| {
            (
                s.top,
                s.updatable,
                s.size,
                s.resource.clone(),
                s.gpu,
                s.lease.clone(),
                s.build_flags,
                s.geom_sig,
                s.compactable,
                is_update_source_ready(s.record_id, s.submitted.load(Ordering::Acquire), record_id),
                s.struct_gen,
            )
        });
        let mut flags = job.flags;
        let geom_sig = geom_signature(job.top, job.count, &job.geometries);
        let update = flags & 0x20 != 0;
        if update
            && !mapped
                .as_ref()
                .is_some_and(|s| s.9 && update_compatible((s.0, s.1, s.6, s.7), job.top, flags, geom_sig))
        {
            C[C_UPDATE_WITHOUT].fetch_add(1, Ordering::Relaxed);
            flags &= !0x20;
        }
        let instance_descs = instances.map_or(0, |t| t.0);
        let use_ptlas = job.top && !update && ready.ptlas_instances_pass().is_some();
        let mut ptlas_decision: Option<ptlas::Decision> = None;
        let mut allow_ptlas_inputs = !job.ptlas_fallback;
        let mut info = job.info;
        let mut ptlas_title_range: Option<u64> = None;
        if use_ptlas && !job.ptlas_fallback {
            let ptlas_prev = ptlas::get(job.dest);
            let resident = mapped.as_ref().map(|s| ptlas::Resident {
                top: s.0,
                updatable: s.1,
                gpu: s.4,
                ready: s.9,
            });
            ptlas_title_range = job.block.as_ref().map(|block| verified_title_range(job.dest, block));
            let budget = ptlas::SizeBudget {
                dest_size: build_room(job.span.as_ref().map(|s| s.1), ptlas_title_range),
                scratch_size: job.scratch.map(|(_, r)| r),
                result_bytes: info.ResultDataMaxSizeInBytes,
                build_scratch_bytes: info.ScratchDataSizeInBytes,
                update_scratch_bytes: info.UpdateScratchDataSizeInBytes,
            };
            let decision = ptlas::decide(ptlas_prev, resident, job.count, flags, budget, ptlas::rebuild_every());
            match decision {
                ptlas::Decision::PerformUpdate { .. } => {
                    flags |= ptlas::ALLOW_UPDATE | ptlas::PERFORM_UPDATE;
                }
                ptlas::Decision::FullAllowUpdate(_) => {
                    flags = (flags & !ptlas::PERFORM_UPDATE) | ptlas::ALLOW_UPDATE;
                }
                ptlas::Decision::FallbackNormalFull => {
                    flags &= !(ptlas::ALLOW_UPDATE | ptlas::PERFORM_UPDATE);
                    allow_ptlas_inputs = false;
                    let raw_inputs = host_inputs_with(
                        true,
                        flags,
                        job.count,
                        &job.geometries,
                        if job.count > 0 { ready.empty_gpu } else { 0 },
                        false,
                    );
                    if let Some(raw_info) = host_prebuild(ready, raw_inputs, &job.geometries) {
                        info = raw_info;
                    }
                }
            }
            ptlas_decision = Some(decision);
        }
        // A top level built for legacy refits (`LARP_RT_TL_REFIT`, bypassed when `LARP_PTLAS=1`):
        // an update in place where the structure there is its last full build's and the description
        // holds ([`refit_plan`]), else a full build.
        let refit = !use_ptlas && job.top && !update && tl_refit_every().is_some();
        let refit_prev = if refit { refit_get(job.dest) } else { None };
        if refit {
            flags |= 0x1;
            let every = tl_refit_every().unwrap_or(1);
            if refit_plan(
                refit_prev,
                mapped.as_ref().filter(|s| s.9).map(|s| (s.0, s.1, s.4)),
                job.count,
                flags,
                every,
            ) {
                flags |= 0x20;
            }
        }
        let inputs = host_inputs_with(job.top, flags, job.count, &job.geometries, instance_descs, allow_ptlas_inputs);
        let updating = flags & 0x20 != 0;
        // An update leaves its structure as compactable as it was: a compacted one is not
        // compacted again ([`copied`]).
        let standing = mapped.as_ref().filter(|_| updating).map(|s| s.8);
        let compactable = flags & ALLOW_COMPACTION != 0 && standing.unwrap_or(true);
        let assigned_slot = job_size_slots[k].filter(|_| takes_size(flags, standing, !job.posts.is_empty()));
        let sizes = assigned_slot.is_some();
        let update_unsized = updating && !sizes && flags & ALLOW_COMPACTION != 0;
        let title_range = full_build_bounds_required(job.block.is_some(), updating).then(|| {
            ptlas_title_range.unwrap_or_else(|| job.block.as_ref().map_or(0, |block| verified_title_range(job.dest, block)))
        });
        let fallback_to_slab = job.block.is_some()
            && !updating
            && promote_oversized_blas_to_slab(
                job.top,
                job.dest,
                info.ResultDataMaxSizeInBytes,
                job.span.as_ref().map(|s| s.1),
                title_range,
            );
        // (buffer, address, the structure's range of a slab) it is built into. One the
        // title allocated: at its destination, in its block ([`placed`]), the console's
        // structure the same bytes; an update is in place there. A rehydrate's (a prebuilt
        // structure, [`Lease`]): into the mapped one's range where that is one and large
        // enough (the console's rehydrate is in place too, at the same address), else into
        // a new range, and the mapped one's goes back when the new one replaces it.
        let mut map_guard = map();
        let placed = if let Some(block) = (!fallback_to_slab).then_some(job.block.as_ref()).flatten() {
            Some((block.clone(), job.dest, None))
        } else if let Some(current) = map_guard.as_ref().and_then(|m| m.get(&job.dest)).filter(|s| {
            s.top == job.top
                && mapped.as_ref().is_some_and(|old| old.10 == s.struct_gen && old.4 == s.gpu)
                && (!updating
                    || (s.updatable
                        && update_compatible((s.top, s.updatable, s.build_flags, s.geom_sig), job.top, flags, geom_sig)
                        && is_update_source_ready(s.record_id, s.submitted.load(Ordering::Acquire), record_id)))
                && s.lease.as_ref().is_some_and(|lease| {
                    (updating || lease.room >= info.ResultDataMaxSizeInBytes)
                        && lease.compacting.load(Ordering::Acquire) == 0
                })
                && can_reuse_owned_compact_source(s, record_id)
        }) {
            C[C_IN_PLACE].fetch_add(1, Ordering::Relaxed);
            Some((current.resource.clone(), current.gpu, current.lease.clone()))
        } else if updating {
            // An in-place update requires Dest == Src; never allocate a fresh lease
            // that would fail the source check and evict a newer concurrent replacement.
            None
        } else {
            drop(map_guard);
            let placed = Lease::take(info.ResultDataMaxSizeInBytes)
                .map(|lease| (lease.resource.clone(), lease.gpu, Some(Arc::new(lease))));
            map_guard = map();
            placed
        };
        let m = map_guard.get_or_insert_with(BTreeMap::new);
        let mut note_refusal = |m: &mut BTreeMap<u64, Structure>, preserve_concurrent: bool, may_keep: bool| {
            let replaced_concurrently = preserve_concurrent
                && m.get(&job.dest).is_some_and(|cur| {
                    mapped.as_ref().is_none_or(|old| cur.struct_gen != old.10)
                });
            let kept = !replaced_concurrently
                && match refused_entry(m, job.dest, (job.top, flags, geom_sig, may_keep), structure_standing, gone) {
                    Refused::Kept => true,
                    Refused::Gone(old) => {
                        dropped_structures.extend(old);
                        last_map_owner.insert(job.dest, None);
                        false
                    }
                };
            if !job.top {
                if !kept {
                    phase_c_refused_blases.push(job.dest);
                }
            } else {
                last_tlas_refusal.insert(job.dest, k);
            }
            record_post_refusals(last_post_refusal, &job.posts, k);
        };
        let Some((resource, gpu, lease)) = placed else {
            note_refusal(m, true, true);
            continue;
        };
        if updating
            && !m.get(&job.dest).is_some_and(|s| {
                s.gpu == gpu
                    && s.top == job.top
                    && s.updatable
                    && mapped.as_ref().is_some_and(|old| old.10 == s.struct_gen && old.4 == s.gpu)
                    && update_compatible((s.top, s.updatable, s.build_flags, s.geom_sig), job.top, flags, geom_sig)
                    && is_update_source_ready(s.record_id, s.submitted.load(Ordering::Acquire), record_id)
            })
        {
            note_refusal(m, true, true);
            continue;
        }
        // Bound every block-backed full build (including failed updates promoted to full)
        // against both any reserved span and the current verified title allocation range,
        // with checked destination-end arithmetic.
        let full = info.ResultDataMaxSizeInBytes;
        let write_bytes = if updating { m.get(&job.dest).map_or(full, |s| s.size) } else { full };
        if !fallback_to_slab
            && let Err(room) = check_build_bounds(job.dest, write_bytes, job.span.as_ref().map(|s| s.1), title_range)
        {
            C[C_LARGER].fetch_add(1, Ordering::Relaxed);
            note_static_trace_refusal(job.top, inputs.Flags.0 as u32);
            log_refused_larger(job.dest, write_bytes, room, job.flags & 0x20 != 0, job.span.is_none());
            note_refusal(m, true, false);
            continue;
        }
        let need = if updating { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
        let scratch = match job.scratch {
            Some((_, range)) if need > range && fallback_to_slab => {
                let at = *scratch_len;
                *scratch_len += need.max(1).next_multiple_of(256);
                Err(at)
            }
            // (an update the layer makes a full build needs the full build's scratch, more
            // than the title gave it)
            Some((_, range)) if need > range => {
                C[C_SCRATCH_SHORT].fetch_add(1, Ordering::Relaxed);
                note_static_trace_refusal(job.top, inputs.Flags.0 as u32);
                note_refusal(m, true, true);
                continue;
            }
            Some((at, _)) => Ok(at),
            None => {
                let at = *scratch_len;
                *scratch_len += need.max(1).next_multiple_of(256);
                Err(at)
            }
        };
        // Record the structure's size independently of its reusable backing capacity.
        let size = if updating {
            m.get(&job.dest).map_or(info.ResultDataMaxSizeInBytes, |s| s.size)
        } else {
            info.ResultDataMaxSizeInBytes
        };
        build_memory.push((scratch, need, size));
        if narrow_rt {
            build_resources[k] = Some((resource.clone(), job.scratch_buffer.clone().filter(|_| scratch.is_ok())));
        }
        l.keep(&resource);
        let span = (!fallback_to_slab).then(|| job.span.as_ref().map(|s| s.0.clone())).flatten();
        keep_span(l, &span);
        // (a prebuilt structure's range: not handed out again before this list has run,
        // should its memory be taken back first)
        if let Some(lease) = &lease {
            l.hold(Box::new(lease.clone()));
        }
        let holds = instances.map(|t| t.1.clone());
        if let Some(h) = &holds {
            keep_holds(l, h);
        }
        let ranges = instances.map(|t| t.2.clone());
        if let Some(r) = &ranges {
            l.hold(Box::new(r.clone()));
        }
        // A bottom level's copy: in its own range again where its structure is built in
        // place (an update always is) and the range is large enough, else in a new one. A
        // top level built before keeps the range it was built with, so a structure built
        // in place whose copy moved is read through its old copy until the next top-level
        // build: positions of before, bounded by that copy's own counts.
        let range = if job.top {
            job.array.clone().map(RangeOwner::new)
        } else {
            let (len, triangles) = copy_len(&job.geometries);
            // The legacy no-positions shortcut may discard the first BLAS
            // before a pool consumer asks. A requested NVAPI run retains its
            // copies through qualification and every reachable fallback.
            let triangles = if crate::nvapi::native_rt_requested() { triangles } else { opt::copied_triangles(triangles) };
            let own = m
                .get(&job.dest)
                .filter(|s| s.gpu == gpu)
                .and_then(|s| s.range.as_ref())
                .filter(|r| can_reuse_range_in_place(r.is_exclusive(), r.len, len))
                .map(RangeOwner::arc);
            // The pool serves both SM 6.6 translations and external overrides.
            let range = if triangles == 0 || !crate::shader_replace::positions_read() || elide_native_position_copies() {
                None
            } else if let Some(own) = own {
                POS[X_IN_PLACE].fetch_add(1, Ordering::Relaxed);
                Some(own)
            } else {
                allocate(len, triangles, false)
            };
            if let Some(r) = &range {
                writes.push((k, r.clone()));
            }
            range.map(RangeOwner::new)
        };
        // Its compacted size's qword (bound to this job's reserved slot index).
        let slot = post.zip(assigned_slot).map(|(p, idx)| (p.clone(), idx));
        let at = slot.as_ref().map(|s| s.1);
        let build_gen = BUILD_GEN.fetch_add(1, Ordering::Relaxed);
        let (prev_holds, prev_span, built_before) = if job.top {
            m.get(&job.dest)
                .filter(|s| s.top && s.gpu == gpu)
                .map_or((None, None, false), |s| {
                    let submitted = s.pt_build.0 != 0 && s.submitted.load(Ordering::Acquire);
                    let (holds, span) = if !submitted && s.built_before {
                        (s.prev_holds.clone(), s.prev_span.clone())
                    } else {
                        (s.holds.clone(), s.span.clone())
                    };
                    (holds, span, submitted || s.built_before)
                })
        } else {
            (None, None, false)
        };
        if job.top {
            tops.push((job.dest, resource.clone(), gpu, span.clone(), holds.clone(), build_gen));
            top_job_indices.push(k);
        }
        let own_compact_tracked = if track_owned_compaction
            && !job.top
            && !updating
            && flags & 0x1 == 0
            && compactable
            && slot.is_some()
            && let Some(lease_ref) = &lease
        {
            compact_candidates.push((k, (job.dest, Arc::downgrade(lease_ref), record_id)));
            true
        } else {
            false
        };
        // (an update keeps the full build's qword of the structure it updates, and its own
        // is its newest update's, [`Structure::compacted_size`])
        if updating && m.get(&job.dest).is_some_and(Structure::resized) {
            C[C_UPDATE_RESIZED].fetch_add(1, Ordering::Relaxed);
        }
        let (compacted, updated) =
            if updating { (m.get(&job.dest).and_then(|s| s.compacted.clone()), slot) } else { (slot, None) };
        let compactable = if updating {
            compactable || m.get(&job.dest).is_some_and(|s| s.compactable)
        } else {
            compactable
        };
        let prev_refit_before_put = refit_get(job.dest);
        let prev_ptlas_before_put = if use_ptlas { ptlas::get(job.dest) } else { None };
        if let Some(prev_struct) = put(
            m,
            job.dest,
            Structure {
                resource,
                gpu,
                size,
                lease,
                span,
                top: job.top,
                updatable: flags & 0x1 != 0,
                build_flags: flags & !0x20,
                geom_sig,
                holds,
                prev_holds,
                prev_span,
                build_gen,
                range,
                ranges,
                compactable,
                own_compact_tracked,
                compacted,
                updated,
                decoded_ibs: job.cached_ibs.take(),
                pt_build: if job.top { (l.id(), job.count) } else { (0, 0) },
                built_before,
                struct_gen: next_struct_gen(),
                record_id,
                submitted: batch_submitted.clone(),
            },
        ) {
            if prev_struct.submitted.load(Ordering::Acquire) && !saved_committed.contains_key(&job.dest) {
                saved_committed.insert(job.dest, (prev_struct, prev_refit_before_put, prev_ptlas_before_put));
            } else {
                dropped_structures.push(prev_struct);
            }
        }
        if updating {
            update_producer[k] = last_map_owner.get(&job.dest).copied().flatten();
        }
        last_map_owner.insert(job.dest, Some(k));
        if let Some(decision) = ptlas_decision {
            ptlas::record_decision(decision);
            let next_slot = match decision {
                ptlas::Decision::PerformUpdate { next_updates } => Some(ptlas::Slot {
                    num_descs: job.count,
                    base_flags: flags & !ptlas::PERFORM_UPDATE,
                    gpu, dest_bytes: size.max(1),
                    updates_since_rebuild: next_updates,
                    record_id,
                }),
                ptlas::Decision::FullAllowUpdate(reason) => Some(ptlas::Slot {
                    num_descs: job.count,
                    base_flags: flags & !ptlas::PERFORM_UPDATE,
                    gpu, dest_bytes: size.max(1),
                    updates_since_rebuild: ptlas::initial_updates_since_rebuild(reason, ptlas::rebuild_every()),
                    record_id,
                }),
                ptlas::Decision::FallbackNormalFull => None,
            };
            if next_slot.is_some() {
                recorded_refits.push(job.dest);
            }
            ptlas::note(job.dest, next_slot);
        }
        if refit {
            let next_refit = if updating {
                refit_prev.map(|p| Refit { updates: p.updates + 1, record_id, ..p })
            } else {
                Some(Refit { count: job.count, flags: flags & !0x20, gpu, updates: 0, record_id })
            };
            if next_refit.is_some() {
                recorded_refits.push(job.dest);
            }
            refit_note(job.dest, next_refit);
        }
        descs.push((
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: gpu,
                Inputs: inputs,
                SourceAccelerationStructureData: if updating { gpu } else { 0 },
                ScratchAccelerationStructureData: 0,
            },
            k,
            at,
        ));
        let counter = match (rehydrate, job.top, updating) {
            (true, ..) => C_REHYDRATES,
            (_, true, _) => C_TOPS,
            (_, _, true) => C_UPDATES,
            _ => C_BUILDS,
        };
        desc_stats.push((counter, update_unsized));
        if !job.top && !updating {
            WORLD_BUILDS.fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if job.top {
            let described = Arc::new(std::mem::take(&mut job.described));
            with(&TOPS, |m| {
                let builds = m.entry(job.dest).or_default();
                builds.push_front(described);
                builds.truncate(KEPT_BUILDS);
            });
        } else {
            let how = match (rehydrate, updating, job.flags & 0x20 != 0) {
                (true, ..) => "rehydrated",
                (_, true, _) => "updated",
                (_, false, true) => "built (an update without a structure)",
                _ => "built",
            };
            let geometries = job
                .geometries
                .iter()
                .enumerate()
                .map(|(g, d)| {
                    // SAFETY: triangle descriptions (`geometry` makes only those).
                    let t = unsafe { d.Anonymous.Triangles };
                    Geometry {
                        vertex_format: t.VertexFormat.0 as u32,
                        stride: t.VertexBuffer.StrideInBytes,
                        vertices: t.VertexCount,
                        index_format: t.IndexFormat.0 as u32,
                        indices: t.IndexCount,
                        transform: t.Transform3x4 != 0,
                        packed: job.decodes.iter().any(|x| x.0 == g),
                        quantised: job.positions.iter().any(|x| x.0 == g),
                        opaque: d.Flags.0 & 1 != 0,
                        source: job.sources[g],
                    }
                })
                .collect();
            with(&MADE, |m| m.insert(job.dest, Made { how: how.to_owned(), geometries }));
        }
        drop(map_guard);
        if job.top
            && job.count > 0
            && !phase_c_refused_blases.is_empty()
            && tlas_lives[k]
                .as_ref()
                .is_some_and(|lv| live_may_contain_any(lv.entries, &lv.table, &phase_c_refused_blases))
        {
            // Capture the exact BLAS map at job `k`'s submission position so regeneration
            // never sees a future BLAS build recorded by a later job in this batch.
            regen_live_at[k] = Some(live());
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn regenerate_job_instances(
    ready: &Ready, l: &HostList, jobs: &[Job], regen_live_at: &[Option<Arc<Live>>],
    try_t4: bool, t4_snapshots: &mut [Option<crate::t4::Snapshot>], passes: &mut bool,
    descs: &mut Vec<scratch::Desc>, barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
    update_producer: &[Option<usize>], build_memory: &mut Vec<scratch::BuildMem>, desc_stats: &mut Vec<(usize, bool)>,
    tops: &mut Vec<scratch::Top>, top_job_indices: &mut Vec<usize>, last_map_owner: &mut HashMap<u64, Option<usize>>,
    dropped_structures: &mut Vec<Structure>, last_tlas_refusal: &mut HashMap<u64, usize>,
    last_post_refusal: &mut BTreeMap<u64, usize>,
) {
    if regen_live_at.iter().any(Option::is_some) {
        // Regenerate instance translations for any TLAS that saw an earlier Phase C BLAS refusal,
        // using the exact `regen_live_at[*k]` snapshot captured at job `*k`'s Phase C position so
        // later BLAS builds in the same batch are never leaked backwards.
        let mut strip_jobs: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut regenerated_full_jobs: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut regen_uavs: Vec<PooledUav> = Vec::new();
        let mut regen_table_upload = None;
        let mut regen_bound_table = None;
        let mut regen_batch = InstanceBatch::default();
        for (desc, k, _) in descs.iter_mut() {
            let Some(fresh_live) = regen_live_at[*k].as_ref() else {
                continue;
            };
            if desc.SourceAccelerationStructureData != 0 {
                // Regenerating an in-place TLAS update can change instance active/inactive state,
                // which D3D12/Vulkan forbids for PERFORM_UPDATE; strip it instead.
                strip_jobs.insert(*k);
                continue;
            }
            let job = &jobs[*k];
            let Some((source, bias, source_uav)) = job.instances.as_ref() else {
                continue;
            };
            let Some(array) = job.array.clone() else {
                strip_jobs.insert(*k);
                continue;
            };
            let Some(out) = take_transient_uav(u64::from(job.count) * 64, true, "ray tracing instances (regen)") else {
                strip_jobs.insert(*k);
                continue;
            };
            let Some(addresses) = instance_table(&mut regen_table_upload, fresh_live, |lv| upload_instance_table(l, lv)) else {
                strip_jobs.insert(*k);
                continue;
            };
            let ptlas_pass = ready.ptlas_instances_pass();
            let (first, synchronize) = regen_batch.push(array.at, *passes);
            if first {
                crate::barriers::flush_for_dispatch(l);
                if let Some((pass, inert_res, _)) = ptlas_pass {
                    pass.bind(l);
                    l.keep(inert_res);
                } else {
                    ready.copies.instances.bind(l);
                }
                l.keep(&ready.counts);
            }
            l.hold(Box::new(array.clone()));
            let array_gpu = ready.copies.gpu + array.at;
            let out_gpu = out.gpu;
            if try_t4 && *k < t4_snapshots.len() {
                t4_snapshots[*k] = Some(crate::t4::Snapshot {
                    buffer: out.resource().clone(),
                    len: u64::from(job.count) * 64,
                });
            }
            l.mark_work();
            // SAFETY: an open list, live buffers.
            unsafe {
                if let Some((_, _, inert_gpu)) = ptlas_pass {
                    let constants = [job.count, fresh_live.entries, *bias, 0, inert_gpu as u32, (inert_gpu >> 32) as u32];
                    l.list().SetComputeRoot32BitConstants(0, ptlas::INSTANCES_PTLAS_CONSTANTS, constants.as_ptr().cast(), 0);
                } else {
                    let constants = [job.count, fresh_live.entries, *bias, 0];
                    l.list().SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                }
                l.list().SetComputeRootShaderResourceView(1, *source - u64::from(*bias));
                if regen_bound_table != Some(addresses) {
                    l.list().SetComputeRootShaderResourceView(2, addresses[0]);
                    l.list().SetComputeRootShaderResourceView(3, addresses[1]);
                    regen_bound_table = Some(addresses);
                }
                l.list().SetComputeRootUnorderedAccessView(4, out_gpu);
                if first {
                    l.list().SetComputeRootUnorderedAccessView(
                        5,
                        ready.counts_gpu + u64::from(larp_shader::emit::sites::RT_COUNTS) * 4,
                    );
                }
                l.list().SetComputeRootUnorderedAccessView(6, array_gpu);
                match synchronize {
                    InstanceWait::None => {}
                    InstanceWait::PriorWork => {
                        if let Some(src_res) = source_uav {
                            l.list().ResourceBarrier(&[
                                uav_barrier_for(&ready.copies._pool),
                                uav_barrier_for(&ready.counts),
                                uav_barrier_for(src_res),
                            ]);
                        } else {
                            l.list().ResourceBarrier(&[
                                uav_barrier_for(&ready.copies._pool),
                                uav_barrier_for(&ready.counts),
                            ]);
                        }
                    }
                    InstanceWait::SameArray => l.list().ResourceBarrier(&[uav_barrier_for(&ready.copies._pool)]),
                }
                l.list().Dispatch(job.count.div_ceil(64), 1, 1);
            }
            *passes = true;
            desc.Inputs.Anonymous.InstanceDescs = out_gpu;
            // Refresh holds/ranges on MAP (if this job owns MAP[dest]) and on `tops`.
            // Persist update/refit ineligibility so no later batch can reactivate an
            // inactive regenerated instance via PERFORM_UPDATE until a clean full build.
            if last_map_owner.get(&job.dest) == Some(&Some(*k)) {
                if let Some(m) = map().as_mut()
                    && let Some(s) = m.get_mut(&job.dest)
                {
                    s.holds = Some(fresh_live.holds.clone());
                    s.ranges = Some(fresh_live.ranges.clone());
                    top_changed();
                    s.updatable = false;
                }
                refit_note(job.dest, None);
                ptlas::note(job.dest, None);
            }
            for (top, &top_k) in tops.iter_mut().zip(top_job_indices.iter()) {
                if top_k == *k {
                    top.4 = Some(fresh_live.holds.clone());
                }
            }
            regenerated_full_jobs.insert(*k);
            regen_uavs.push(out);
        }
        // Any same-batch PERFORM_UPDATE whose producer was a regenerated full TLAS could flip an
        // inactive regenerated instance back to active if a BLAS was rebuilt in between; strip it.
        strip_updates_of_regenerated_producers(update_producer, &regenerated_full_jobs, &mut strip_jobs);
        if !regen_uavs.is_empty() {
            barriers.clear();
            barriers.push(uav_barrier_for(&ready.counts));
            barriers.push(uav_barrier_for(&ready.copies._pool));
            barriers.extend(regen_uavs.iter().map(|w| {
                transition(
                    w.resource(),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            }));
            // SAFETY: an open list, live buffers in unordered access.
            unsafe { l.list().ResourceBarrier(barriers) };
            for w in regen_uavs {
                l.hold(Box::new(w));
            }
        }
        if !strip_jobs.is_empty() {
            // Any in-place `PERFORM_UPDATE` whose producer job was stripped must also be stripped
            // (recursively) so D3D12 never records an update targeting an unbuilt source structure.
            expand_stripped_dependents(update_producer, &mut strip_jobs);
            let mut paired_descs: Vec<((D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, Option<u32>), usize)> =
                descs.drain(..).map(|(d, k, slot)| ((d, slot), k)).collect();
            let stripped = strip_dependent_tlas_builds_by_index(
                |k| strip_jobs.contains(&k),
                &mut paired_descs,
                build_memory,
                desc_stats,
                tops,
                top_job_indices,
            );
            descs.extend(paired_descs.into_iter().map(|((d, slot), k)| (d, k, slot)));
            if !stripped.is_empty() {
                let to_evict = apply_stripped_map_ownership(&stripped, |k| jobs[k].dest, last_map_owner);
                if !to_evict.is_empty() {
                    let mut m = map();
                    if let Some(m) = m.as_mut() {
                        for dest in to_evict {
                            if let Some(old) = gone(m, dest) {
                                dropped_structures.push(old);
                            }
                        }
                    }
                }
                for k in stripped {
                    let dest = jobs[k].dest;
                    last_tlas_refusal
                        .entry(dest)
                        .and_modify(|prev| *prev = (*prev).max(k))
                        .or_insert(k);
                    record_post_refusals(last_post_refusal, &jobs[k].posts, k);
                }
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn record_direct_job_builds(
    ready: &Ready, l: &HostList, l4: &ID3D12GraphicsCommandList4, jobs: &[Job],
    post: Option<&Arc<PostBuild>>, descs: &mut [scratch::Desc], build_memory: &[scratch::BuildMem],
    scratch: Option<&PooledUav>, build_resources: &[Option<(ID3D12Resource, Option<ID3D12Resource>)>], base: u64,
    narrow_rt: bool, lean: bool, parallel_rt: bool, parallel_mode: bool, pure_tlas: bool, rt_ranges: &[(u64, u64)],
    barriers: &mut Vec<D3D12_RESOURCE_BARRIER>, writes: &[(usize, Arc<Range>)],
) -> bool {
    let mut recorded = true;
    // SAFETY: an open list; the structures, scratch and inputs live while
    // the list holds them. Geometry descriptions live through the calls.
    unsafe {
        // (the post-build buffer's GPU address: a live buffer)
        let post_gpu = post.map_or(0, |p| p.resource.GetGPUVirtualAddress());
        let mut batch = (descs.len() > 1).then(BuildBatch::default);
        let layer_scratch = scratch.map(|s| s.resource().clone());
        let mut segment: Option<Vec<ID3D12Resource>> = narrow_rt.then(Vec::new);
        let mut segment_has_top = false;
        let post_resource = post.filter(|_| !lean).map(|p| p.resource.clone());
        for ((desc, k, slot), &(at, scratch_size, result_size)) in descs.iter_mut().zip(build_memory) {
            desc.ScratchAccelerationStructureData = match at {
                Ok(title) => title,
                Err(offset) => base + offset,
            };
            let ordered_before = batch.as_mut().is_some_and(|batch| {
                batch.push(
                    jobs[*k].top,
                    desc.DestAccelerationStructureData,
                    result_size,
                    desc.ScratchAccelerationStructureData,
                    scratch_size,
                )
            });
            if ordered_before {
                if let Some(named) = narrow_rt_uav_barriers(segment.as_deref().filter(|_| !segment_has_top)) {
                    l4.ResourceBarrier(&named);
                } else if parallel_mode {
                    rt_global_barrier(
                        l,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
                            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    );
                } else {
                    l4.ResourceBarrier(&[uav_barrier()]);
                }
                segment = narrow_rt.then(Vec::new);
                segment_has_top = false;
            }
            segment_has_top |= jobs[*k].top;
            if let Some(written) = segment.as_mut() {
                match build_resources[*k].as_ref().and_then(|b| built_rt_resources(b, at.is_ok(), layer_scratch.as_ref())) {
                    Some([dest, scratch]) => {
                        written.extend([dest, scratch]);
                        if let Some(post_resource) = post_resource.as_ref().filter(|_| slot.is_some()) {
                            written.push(post_resource.clone());
                        }
                    }
                    None => segment = None,
                }
            }
            let info = slot.map(|s| D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: post_gpu + 8 * u64::from(s),
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            });
            if nvapi_triangles(&jobs[*k].geometries) {
                if !crate::nvapi::build_blas_ex(l4, desc, info.as_ref()) {
                    tracing::warn!(dest = jobs[*k].dest, "NVAPI triangle BLAS build refused");
                    recorded = false;
                    break;
                }
            } else {
                l4.BuildRaytracingAccelerationStructure(desc, info.as_ref().map(std::slice::from_ref));
            }
        }
        if parallel_rt {
            // Loom C50A/C67A: defer the post-build RT barrier until opposite-level RT,
            // trace dispatch, draw, copy, conflicting scratch/dest, or Close().
            crate::barriers::defer_rt_post_barrier(l, rt_ranges, pure_tlas);
        } else if parallel_mode {
            // Scoped post-build Enhanced Barrier (orders TLAS reads, RT trace in both compute
            // and graphics shaders on direct lists, and post-build copies).
            let shading = if l.raw_list().GetType() == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                D3D12_BARRIER_SYNC_COMPUTE_SHADING
            } else {
                D3D12_BARRIER_SYNC_ALL_SHADING
            };
            rt_global_barrier(
                l,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                shading
                    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                    | D3D12_BARRIER_ACCESS_COPY_SOURCE,
            );
        } else {
            barriers.clear();
            if let (Some(written), false) = (segment.as_mut(), writes.is_empty()) {
                written.push(ready.copies._pool.clone());
            }
            match narrow_rt_uav_barriers(segment.as_deref().filter(|_| !segment_has_top)) {
                Some(named) => barriers.extend(named),
                None => barriers.push(uav_barrier()),
            }
            if lean
                && let Some(p) = post
            {
                barriers.push(transition(
                    &p.resource,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ));
            }
            l4.ResourceBarrier(barriers);
        }
    }
    recorded
}

/// Instance dispatches share a pipeline and can overlap when they write
/// different pool allocations. The diagnostic count uses an atomic add.
#[derive(Default)]
struct InstanceBatch {
    arrays: std::collections::HashSet<u64>,
}

#[derive(Debug, PartialEq, Eq)]
enum InstanceWait {
    None,
    PriorWork,
    SameArray,
}

impl InstanceBatch {
    /// Whether to bind the pass and whether to order preceding GPU work.
    fn push(&mut self, at: u64, already_ordered: bool) -> (bool, InstanceWait) {
        let first = self.arrays.is_empty();
        let repeated = !self.arrays.insert(at);
        let wait = if first && !already_ordered {
            InstanceWait::PriorWork
        } else if repeated {
            // This orders all preceding writes to the pool, so only
            // remember the array about to be written in the new interval.
            self.arrays.clear();
            self.arrays.insert(at);
            InstanceWait::SameArray
        } else {
            InstanceWait::None
        };
        (first, wait)
    }
}

/// Builds at one level can overlap while both results and scratch are
/// disjoint. Updates in this path read their own destination. A TLAS can
/// read any mapped BLAS, so changing levels ends the batch.
#[derive(Default)]
pub(crate) struct BuildBatch {
    top: Option<bool>,
    results: BTreeMap<u64, u64>,
    scratch: BTreeMap<u64, u64>,
}

impl BuildBatch {
    /// Adds a build and says whether a UAV barrier must precede it.
    pub(crate) fn push(&mut self, top: bool, dest: u64, result_size: u64, scratch: u64, scratch_size: u64) -> bool {
        let dest_end = dest.saturating_add(result_size.max(1));
        let scratch_end = scratch.saturating_add(scratch_size.max(1));
        let overlaps = |ranges: &BTreeMap<u64, u64>, at, end| {
            ranges.range(..end).next_back().is_some_and(|(_, &last_end)| at < last_end)
        };
        let barrier = self.top.is_some_and(|old| old != top)
            || overlaps(&self.results, dest, dest_end)
            || overlaps(&self.scratch, scratch, scratch_end);
        if barrier {
            self.results.clear();
            self.scratch.clear();
        }
        self.top = Some(top);
        self.results.insert(dest, dest_end);
        self.scratch.insert(scratch, scratch_end);
        barrier
    }
}

/// A top level built for refits ([`tl_refit_every`]): the description of its last full build
/// (instance count, flags without PERFORM_UPDATE), where it was built, and the updates since.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Refit {
    count: u32,
    flags: u32,
    gpu: u64,
    updates: u32,
    record_id: u64,
}

/// By destination: the top levels built for refits. An entry goes with any change of what is
/// mapped there ([`put`], [`gone`]), and the build that maps it again writes it back.
static REFITS: Mutex<Option<std::collections::HashMap<u64, Refit>>> = Mutex::new(None);

fn refit_get(dest: u64) -> Option<Refit> {
    REFITS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&dest).copied())
}

fn refit_note(dest: u64, refit: Option<Refit>) {
    if tl_refit_every().is_none() {
        return;
    }
    let mut m = REFITS.lock().unwrap_or_else(|e| e.into_inner());
    let m = m.get_or_insert_with(std::collections::HashMap::new);
    match refit {
        Some(r) => {
            m.insert(dest, r);
        }
        None => {
            m.remove(&dest);
        }
    }
}

/// Whether a top-level build of `count` instances with `flags` is an update of the structure
/// mapped at its destination ((top, takes updates, address)) rather than a full build.
fn refit_plan(prev: Option<Refit>, mapped: Option<(bool, bool, u64)>, count: u32, flags: u32, every: u32) -> bool {
    let (Some(p), Some((top, updatable, gpu))) = (prev, mapped) else {
        return false;
    };
    top && updatable && gpu == p.gpu && p.count == count && p.flags == flags & !0x20 && p.updates + 1 < every
}

/// `LARP_RT_TL_REFIT` (on by default under Wine, off on Windows; `0` turns it off, `1` on):
/// top levels are built with `ALLOW_UPDATE` and updated in place while their description holds,
/// with a full build every `LARP_RT_TL_REFIT_EVERY` builds (default 8).
fn tl_refit_every() -> Option<u32> {
    static EVERY: OnceLock<Option<u32>> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let on = refit_on_from(std::env::var("LARP_RT_TL_REFIT").ok().as_deref(), crate::host::on_wine());
        let every = refit_every_from(std::env::var("LARP_RT_TL_REFIT_EVERY").ok().as_deref());
        if on {
            tracing::info!(
                every,
                "host ray tracing: top levels refit (LARP_RT_TL_REFIT): updated in place while their description \
                 holds, a full build every {every}"
            );
        }
        on.then_some(every)
    })
}

fn refit_on_from(value: Option<&str>, wine: bool) -> bool {
    match value.map(str::trim) {
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no") =>
        {
            false
        }
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes") =>
        {
            true
        }
        _ => wine,
    }
}

fn refit_every_from(value: Option<&str>) -> u32 {
    value.and_then(|v| v.trim().parse::<u32>().ok()).map_or(8, |n| n.clamp(1, 1000))
}

/// D3D12's (and the title's build descriptions') `ALLOW_COMPACTION` build flag.
const ALLOW_COMPACTION: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompactionSource {
    TitleDynamic,
    TitleStatic,
    LarpOwn,
}

static COMPACTION_REJECTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn compaction_source(flags: u32, own: bool) -> Option<CompactionSource> {
    if flags & ALLOW_COMPACTION == 0 {
        None
    } else if own {
        Some(CompactionSource::LarpOwn)
    } else if flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32 != 0 {
        Some(CompactionSource::TitleDynamic)
    } else {
        Some(CompactionSource::TitleStatic)
    }
}

fn count_compaction_sources(into: &[AtomicU64; 3], jobs: impl Iterator<Item = (u32, bool)>) {
    for source in jobs.filter_map(|(flags, own)| compaction_source(flags, own)) {
        into[source as usize].fetch_add(1, Ordering::Relaxed);
    }
}

fn reject_compaction<'a>(jobs: impl Iterator<Item = &'a Job>) {
    crate::t4::rejected(crate::t4::Reject::Compaction);
    count_compaction_sources(&COMPACTION_REJECTS, jobs.map(|job| (job.flags, job.own_compaction)));
}

#[cfg(test)]
mod compaction_source_tests {
    use super::*;

    #[test]
    fn compaction_rejects_are_split_by_who_asked() {
        assert_eq!(compaction_source(0, false), None);
        assert_eq!(compaction_source(0x1, true), None);
        assert_eq!(compaction_source(0x20 | 0x1, false), None);
        assert_eq!(compaction_source(ALLOW_COMPACTION, false), Some(CompactionSource::TitleStatic));
        assert_eq!(compaction_source(ALLOW_COMPACTION | 0x4, false), Some(CompactionSource::TitleStatic));
        assert_eq!(compaction_source(ALLOW_COMPACTION | 0x1, false), Some(CompactionSource::TitleDynamic));
        assert_eq!(compaction_source(ALLOW_COMPACTION | 0x1 | 0x20, false), Some(CompactionSource::TitleDynamic));
        assert_eq!(compaction_source(ALLOW_COMPACTION, true), Some(CompactionSource::LarpOwn));
        assert_eq!(compaction_source(ALLOW_COMPACTION | 0x1, true), Some(CompactionSource::LarpOwn));

        let counts: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
        let batch = [
            (ALLOW_COMPACTION | 0x1, false),
            (ALLOW_COMPACTION | 0x1, false),
            (ALLOW_COMPACTION, false),
            (ALLOW_COMPACTION, true),
            (0x1, false),
            (0, true),
        ];
        count_compaction_sources(&counts, batch.into_iter());
        count_compaction_sources(&counts, [(ALLOW_COMPACTION, true)].into_iter());
        assert_eq!(counts.each_ref().map(|v| v.load(Ordering::Relaxed)), [2, 1, 2]);
        assert_eq!(
            [CompactionSource::TitleDynamic as usize, CompactionSource::TitleStatic as usize, CompactionSource::LarpOwn as usize],
            [0, 1, 2]
        );
    }
}

pub(crate) fn compaction_rejects() -> [u64; 3] {
    COMPACTION_REJECTS.each_ref().map(|v| v.load(Ordering::Relaxed))
}

/// A [`PostBuild`] of `qwords` qwords, zeroed; `None` (counted: no buffer) when it cannot be
/// made, and then the call's structures have no compacted size.
fn post_build(qwords: u64) -> Option<Arc<PostBuild>> {
    let (resource, data) = host()?.shared_scratch(crate::hostmem::Pool::RayTracing, qwords * 8).or_else(|| {
        C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
        None
    })?;
    crate::host::name(&resource, || "host ray tracing: compacted sizes".into());
    // SAFETY: the mapping of a buffer of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, qwords as usize * 8) };
    Some(Arc::new(PostBuild { resource, data, producer: OnceLock::new(), compact_seen_at: AtomicU64::new(0) }))
}

/// After the builds of [`record_jobs`] on `l` (their post-build information
/// written into `post`, in unordered access), each title ask for a compacted size of a
/// structure built here is answered: the qword copied from `post` into the host copy of the
/// title's destination, declared written, so that the layer puts it back into title memory
/// after the submission, where the title reads it (`gbuf_readback_size_qword_then_alloc_q`,
/// two BVH frames later). As a title copy into that memory is (`list.rs` `copy_owned`): a
/// buffer object there leaves its class first; a destination whose copy is the GPU's own
/// memory, or that has no copy, is not answered (counted).
#[inline(never)]
fn give_sizes(
    l: &HostList,
    post: Option<&Arc<PostBuild>>,
    jobs: &[Job],
    descs: &[(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<u32>)],
    last_post_refusal: &std::collections::BTreeMap<u64, usize>,
    lean: bool,
    lazy_post: bool,
) -> Vec<(u64, usize)> {
    let mut recorded_slots: Vec<(u64, usize)> = Vec::new();
    if let Some(post) = post {
        if !lean && !lazy_post {
            // SAFETY: an open list; the buffer was written by this list's builds.
            unsafe {
                l.list().ResourceBarrier(&[
                    transition(&post.resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    uav_barrier(),
                ]);
            }
        }
        l.keep(&post.resource);
    }
    let mut copied = false;
    let mut post_transitioned = !lazy_post;
    for (_, k, slot) in descs {
        let job = &jobs[*k];
        if job.posts.is_empty() {
            continue;
        }
        let (Some(post), Some(slot)) = (post, slot) else {
            // Built without ALLOW_COMPACTION, or the call's post-build buffer could not be
            // made.
            let why = if job.flags & ALLOW_COMPACTION == 0 { C_POST_UNFLAGGED } else { C_POST_NO_BUFFER };
            C[why].fetch_add(job.posts.len() as u64, Ordering::Relaxed);
            continue;
        };
        for &dest in &job.posts {
            if !post_publication_allowed(last_post_refusal, dest, *k) {
                continue;
            }
            // At a piece's address (`crate::pieces`): not memory; refused.
            if crate::pieces::holds(dest, 8) {
                crate::pieces::refused(crate::pieces::Refused::PostBuild, dest, 8);
                continue;
            }
            crate::bufobj::destination(dest as usize, 8);
            // The destination is a slot of the title's staging buffer, memory the GPU owns
            // (the write-combined heap): the size is stored there when the list has run, and
            // the slot remembers its answer for the title's own copy of it into the entry's
            // readback buffer ([`size_copied`]), which is what its CPU reads.
            if crate::regions::owned(dest as usize, 8) {
                let from = post.data as usize + 8 * *slot as usize;
                l.defer_write(dest as *mut u8, crate::queue::Written::Mapped(from), 8);
                answer_slot(dest, post, from);
                recorded_slots.push((dest, from));
                continue;
            }
            let Some(copy) = crate::shadow::find(dest, 8).filter(|c| takes_post_size(c, dest)) else {
                C[C_POST_NO_COPY].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            // Loom C66: transition `post.resource` to COPY_SOURCE lazily only when an
            // actual GPU `CopyBufferRegion` is recorded (zero legacy barrier when only
            // CPU `defer_write` or no post-asks are present).
            if !post_transitioned {
                // SAFETY: an open list; the post-build Enhanced Barrier in `record_jobs`
                // already ordered builds.
                unsafe {
                    l.list().ResourceBarrier(&[transition(
                        &post.resource,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                }
                post_transitioned = true;
            }
            copy.refresh(l, dest, 8, Ask::sized(Who::RtRange, 8));
            copy.gpu_writes(l, dest, 8);
            // SAFETY: an open list; both buffers live while the list holds them (the copy is
            // kept by its refresh).
            unsafe { l.list().CopyBufferRegion(&copy.buffer, copy.offset(dest), &post.resource, 8 * u64::from(*slot), 8) };
            C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
            copied = true;
        }
    }
    if crate::perf_flags::m6_de_uma() && !recorded_slots.is_empty() && let Some(post) = post {
        if !post_transitioned {
            // SAFETY: the source is still in UAV state after the builds above.
            unsafe {
                l.list().ResourceBarrier(&[transition(
                    &post.resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
        }
        let post = post.clone();
        l.after_signal(move |fence| {
            let _ = post.producer.set(fence);
        });
    }
    if copied {
        // Preserve the ordering after GPU copies into title memory.
        // SAFETY: an open list.
        unsafe { l.list().ResourceBarrier(&[uav_barrier()]) };
    }
    recorded_slots
}

/// Shading stages to wait on before a parallel RT build/compaction: `ALL_SHADING`
/// on `DIRECT` lists (covering preceding graphics-stage UAV writers as legacy
/// `uav_barrier()` did) and `COMPUTE_SHADING` on `COMPUTE`-only lists.
#[inline]
unsafe fn rt_pre_shading_sync(l: &HostList) -> D3D12_BARRIER_SYNC {
    if unsafe { l.raw_list().GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT {
        D3D12_BARRIER_SYNC_ALL_SHADING
    } else {
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
    }
}

/// Scoped Enhanced Barrier for ray-tracing build/copy synchronization (Loom C50A/C67A).
unsafe fn rt_global_barrier(
    l: &HostList,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) {
    let barrier = D3D12_GLOBAL_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &barrier },
    };
    unsafe { l.list7().Barrier(&[group]) };
}

/// Thread groups a pass of ours dispatches at most in x; its threads step by the threads
/// dispatched (D3D12's limit is 65535).
const MOST_GROUPS: u32 = 65535;

/// The instance counts the title asked top-level sizes for ([`prebuild`]): the host's size to
/// the largest count answered with it. The title sizes a top level's memory once, by a
/// prebuild of its capacity (`xmem_bvh_tlas_prebuild`), and builds any count up to that there.
static TOP_ASKS: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

fn top_asks() -> std::sync::MutexGuard<'static, BTreeMap<u64, u32>> {
    TOP_ASKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The top levels' instance arrays by the structure's name, from its first build until the
/// title gives the memory at that name back ([`arrays_end`]). Taken with no other lock of this
/// module held but the pool's inside it.
static ARRAYS: Mutex<BTreeMap<u64, Arc<Range>>> = Mutex::new(BTreeMap::new());

fn arrays() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Range>>> {
    ARRAYS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title gives `len` bytes of structure memory at `at` back: the instance arrays of the
/// top levels named there go (a list or record that holds one keeps it until it is reset or
/// replaced).
fn arrays_end(at: u64, len: u64) {
    let ended: Vec<Arc<Range>> = {
        let mut a = arrays();
        let names: Vec<u64> = a.range(at..at + len.max(1)).map(|(&n, _)| n).collect();
        names.into_iter().filter_map(|n| a.remove(&n)).collect()
    };
    drop(ended);
}

/// The range of top-level `job`'s instance array: one for the structure's name, at one place
/// from its first build on. The structure is built in place at its name, so a list recorded
/// before a build and run after it traces the new structure: the array it bound when it was
/// recorded ([`structure`]) must be the one that build writes, in the same list order. So the
/// array is made for every count the title can build there: the largest count it asked a
/// top-level size for that fits the range it gave the structure ([`TOP_ASKS`]: its capacity),
/// and no less than this build's. A build of more instances than the array holds gets a new
/// one at another place (counted: must be 0; a list recorded before then reads the old one,
/// which is short of the new structure's instances). `None` when the pool has no room
/// (counted): the top level gets no host structure.
#[inline(never)]
fn instance_array(job: &Job) -> Option<Arc<Range>> {
    let len = u64::from(job.count) * 4;
    if let Some(r) = arrays().get(&job.dest).filter(|r| r.len >= len) {
        return Some(r.clone());
    }
    // (the title's arena entries take a lock of its own: with none of ours held)
    let given = range_at(job.dest).map_or(0, |r| r.1);
    let most = top_asks().range(..=given).map(|(_, &count)| count).max().unwrap_or(0);
    let made = allocate(u64::from(most.max(job.count)) * 4, 0, true);
    match &made {
        Some(r) => {
            if arrays().insert(job.dest, r.clone()).is_some() {
                POS[X_ARRAYS_MOVED].fetch_add(1, Ordering::Relaxed);
            }
        }
        None => {
            map().as_mut().and_then(|m| gone(m, job.dest));
        }
    }
    made
}

/// Records [`TRIANGLES`] for each bottom level of `writes` (its job in `jobs`, its range):
/// Records [`TRIANGLES`] (or [`TRIANGLES_F32_I16_NOTF`] for `R32G32B32_FLOAT` + `R16_UINT` +
/// no-transform 4-byte-aligned inputs) for each bottom level of `writes`.
fn write_copies(copies: &Copies, l: &HostList, jobs: &[Job], writes: &[(usize, Arc<Range>)]) {
    l.used_pipeline("[layer: position copies]");
    crate::cardzones::own(l, "layer: position copies for the builds");
    // SAFETY: an open list; both `triangles` and `triangles_fast` share `copies.triangles.root`.
    unsafe { l.list().SetComputeRootSignature(&copies.triangles.root) };
    let align = |a: u64| (a & !15, (a & 15) as u32);
    let mut current_fast: Option<bool> = None;
    let mut previous_views = None;
    for (k, range) in writes {
        let job = &jobs[*k];
        let geometries = job.geometries.len() as u32;
        let mut first = 0u32;
        for (g, d) in job.geometries.iter().enumerate() {
            let triangles = triangles_of(d);
            // SAFETY: triangle descriptions (`geometry` makes only those).
            let t = unsafe { d.Anonymous.Triangles };
            let index_size = match t.IndexFormat {
                DXGI_FORMAT_R16_UINT => 2,
                DXGI_FORMAT_R32_UINT => 4,
                _ => 0,
            };
            // (a view nothing reads, where a geometry has no such buffer: the vertices', or the
            // pool's)
            let any = if t.VertexBuffer.StartAddress != 0 { t.VertexBuffer.StartAddress } else { copies.gpu };
            let (vb, vbias) = align(any);
            let (ib, ibias) = align(if index_size != 0 && t.IndexBuffer != 0 { t.IndexBuffer } else { any });
            let (tf, tbias) = align(if t.Transform3x4 != 0 { t.Transform3x4 } else { any });
            let use_fast = copies.triangles_fast.is_some()
                && t.VertexFormat.0 as u32 == 6
                && index_size == 2
                && t.Transform3x4 == 0
                && (vbias & 3) == 0
                && (t.VertexBuffer.StrideInBytes as u32 & 3) == 0;
            if current_fast != Some(use_fast) {
                let pso = if use_fast {
                    &copies.triangles_fast.as_ref().expect("checked").pso
                } else {
                    &copies.triangles.pso
                };
                // SAFETY: `triangles` and `triangles_fast` share `copies.triangles.root`.
                unsafe { l.list().SetPipelineState(pso) };
                current_fast = Some(use_fast);
            }
            let groups = triangles.div_ceil(128).clamp(1, MOST_GROUPS);
            let constants = [
                triangles,
                first,
                g as u32,
                geometries,
                t.VertexFormat.0 as u32,
                t.VertexBuffer.StrideInBytes as u32,
                t.VertexCount,
                vbias,
                index_size,
                ibias,
                u32::from(t.Transform3x4 != 0),
                tbias,
                groups * 128,
                0,
                0,
                0,
            ];
            let output = copies.gpu + range.at;
            let [bind_vb, bind_ib, bind_tf, bind_out] = changed_position_views(&mut previous_views, [vb, ib, tf, output]);
            // SAFETY: an open list; the inputs live while the list holds them (their copies, the
            // call's decode buffer), the pool as long as the process.
            unsafe {
                l.list().SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                if bind_vb {
                    l.list().SetComputeRootShaderResourceView(1, vb);
                }
                if bind_ib {
                    l.list().SetComputeRootShaderResourceView(2, ib);
                }
                if bind_tf {
                    l.list().SetComputeRootShaderResourceView(3, tf);
                }
                if bind_out {
                    l.list().SetComputeRootUnorderedAccessView(4, output);
                }
                l.list().Dispatch(groups, 1, 1);
            }
            first += triangles;
        }
        l.hold(Box::new(range.clone()));
        POS[X_WRITTEN].fetch_add(1, Ordering::Relaxed);
        POS[X_TRIANGLES].fetch_add(u64::from(first), Ordering::Relaxed);
    }
}

fn changed_position_views(previous: &mut Option<[u64; 4]>, current: [u64; 4]) -> [bool; 4] {
    previous.replace(current).map_or([true; 4], |old| std::array::from_fn(|i| old[i] != current[i]))
}

/// Counts (diagnostics) the instances of a top-level build (`described`, as the call read them)
/// whose bottom level has a copy, and those whose bottom level has a host structure without
/// one, by the instance pass's table of (title, host) pairs and the copies' offsets beside it;
/// and those that name no host structure at an address whose structure ended with its memory
/// ([`ENDED`]).
#[cfg(feature = "diagnostics")]
fn count_instances(described: &[[u32; 16]], table: &[u64], offsets: &[u32]) {
    let (mut with, mut without) = (0u64, 0u64);
    let mut unnamed: Vec<u64> = Vec::new();
    for d in described {
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        if bottom == 0 {
            continue;
        }
        // (the table's title addresses are sorted, as the pass searches them)
        let (mut lo, mut hi) = (0, offsets.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if table[2 * mid] < bottom {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < offsets.len() && table[2 * lo] == bottom {
            if offsets[lo] != NONE {
                with += 1;
            } else {
                without += 1;
            }
        } else {
            unnamed.push(bottom);
        }
    }
    POS[X_WITH].fetch_add(with, Ordering::Relaxed);
    POS[X_WITHOUT].fetch_add(without, Ordering::Relaxed);
    if !unnamed.is_empty() {
        let n = self::with(&ENDED, |e| unnamed.iter().filter(|a| e.contains_key(a)).count());
        C[C_NAMED_ENDED].fetch_add(n as u64, Ordering::Relaxed);
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed pointer; barrier does not release it (same as host::transition).
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

const NARROW_RT_CAP: usize = 64;
const NARROW_RT_NAMED: usize = 0;
const NARROW_RT_GLOBAL: usize = 1;
static NARROW_RT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn narrow_rt_barriers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(
        &ON,
        "LARP_V2_NARROW_RT_BARRIERS",
        "per-resource UAV barriers between and after host ray-tracing builds (VH-08)",
    )
}

fn built_rt_resources(
    built: &(ID3D12Resource, Option<ID3D12Resource>),
    title_scratch_used: bool,
    layer_scratch: Option<&ID3D12Resource>,
) -> Option<[ID3D12Resource; 2]> {
    let scratch = if title_scratch_used { built.1.as_ref() } else { layer_scratch }?;
    Some([built.0.clone(), scratch.clone()])
}

fn unique_within_cap(keys: impl IntoIterator<Item = usize>, cap: usize) -> Option<Vec<usize>> {
    let mut seen = std::collections::HashSet::new();
    let mut picked = Vec::new();
    for (i, key) in keys.into_iter().enumerate() {
        if seen.insert(key) {
            if picked.len() == cap {
                return None;
            }
            picked.push(i);
        }
    }
    (!picked.is_empty()).then_some(picked)
}

fn narrow_rt_uav_barriers(written: Option<&[ID3D12Resource]>) -> Option<Vec<D3D12_RESOURCE_BARRIER>> {
    let picked = written.and_then(|w| unique_within_cap(w.iter().map(|r| r.as_raw() as usize), NARROW_RT_CAP));
    let Some((picked, written)) = picked.zip(written) else {
        NARROW_RT[NARROW_RT_GLOBAL].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    NARROW_RT[NARROW_RT_NAMED].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    NARROW_RT_BATCHES.with(|b| b.borrow_mut().push(picked.iter().map(|&i| written[i].as_raw() as usize).collect()));
    Some(picked.into_iter().map(|i| uav_barrier_for(&written[i])).collect())
}

#[cfg(test)]
thread_local! {
    static NARROW_RT_BATCHES: std::cell::RefCell<Vec<Vec<usize>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Checks whether an existing structure `(top, updatable, build_flags, geom_sig)` can legally be
/// updated in place with `PERFORM_UPDATE` (`flags` and `geom_sig`).
///
/// D3D12 and Vulkan (`VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR`, including
/// `VUID-vkCmdBuildAccelerationStructuresKHR-primitiveCount-03769`) require the non-update build
/// flags, level, geometry count/types/flags/formats/counts, transform presence, and primitive or
/// instance counts to match the original build.
#[inline]
fn update_compatible(existing: (bool, bool, u32, u64), top: bool, flags: u32, geom_sig: u64) -> bool {
    existing.0 == top && existing.1 && existing.2 == (flags & !0x20) && existing.3 == geom_sig
}

/// The structure each of `jobs` updates in place, from map `m` before the call records them:
/// the one at an update's destination that takes it ([`update_compatible`]). `None` for a full
/// build, and for a job whose destination an earlier job of the call builds again (that one's
/// structure is not made yet).
fn standing_entry<'a, T>(
    m: Option<&'a BTreeMap<u64, T>>,
    jobs: &[Job],
    index: usize,
    meta: impl Fn(&T) -> (bool, bool, u32, u64),
) -> Option<&'a T> {
    let j = jobs.get(index)?;
    if j.flags & 0x20 == 0 || jobs[..index].iter().any(|earlier| earlier.dest == j.dest) {
        return None;
    }
    let s = m?.get(&j.dest)?;
    let sig = geom_signature(j.top, j.count, &j.geometries);
    update_compatible(meta(s), j.top, j.flags, sig).then_some(s)
}

fn standing<'a>(
    m: Option<&'a BTreeMap<u64, Structure>>,
    jobs: &[Job],
    index: usize,
) -> Option<&'a Structure> {
    standing_entry(m, jobs, index, |s| (s.top, s.updatable, s.build_flags, s.geom_sig))
}

enum Refused<T> {
    Kept,
    Gone(Option<T>),
}

impl<T> Refused<T> {
    fn taken(self) -> Option<T> {
        match self {
            Refused::Kept => None,
            Refused::Gone(old) => old,
        }
    }
}

fn refused_entry<T>(
    m: &mut BTreeMap<u64, T>,
    dest: u64,
    (top, flags, geom_sig, may_keep): (bool, u32, u64, bool),
    meta: impl Fn(&T) -> ((bool, bool, u32, u64), bool),
    take: impl FnOnce(&mut BTreeMap<u64, T>, u64) -> Option<T>,
) -> Refused<T> {
    let keeps_standing = may_keep
        && !top
        && flags & 0x20 != 0
        && m.get(&dest).is_some_and(|s| {
            let (existing, submitted) = meta(s);
            submitted && update_compatible(existing, top, flags, geom_sig)
        });
    if keeps_standing { Refused::Kept } else { Refused::Gone(take(m, dest)) }
}

fn structure_standing(s: &Structure) -> ((bool, bool, u32, u64), bool) {
    ((s.top, s.updatable, s.build_flags, s.geom_sig), s.submitted.load(Ordering::Acquire))
}

fn refused_structure(m: &mut BTreeMap<u64, Structure>, job: &Job) -> Refused<Structure> {
    let geom_sig = geom_signature(job.top, job.count, &job.geometries);
    refused_entry(m, job.dest, (job.top, job.flags, geom_sig, !job.unplaced), structure_standing, gone)
}

fn reusable_decoded_ibs_entry<T, V: Clone>(
    m: Option<&BTreeMap<u64, T>>,
    jobs: &[Job],
    index: usize,
    meta: impl Fn(&T) -> (bool, bool, u32, u64),
    is_submitted: impl Fn(&T) -> bool,
    decoded: impl Fn(&T) -> Option<V>,
) -> Option<V> {
    let job = jobs.get(index)?;
    if job.early_refused || job.top || job.decodes.is_empty() || job.flags & 0x20 == 0 {
        return None;
    }
    standing_entry(m, jobs, index, &meta)
        .filter(|s| {
            let (top, updatable, _, _) = meta(s);
            !top && updatable && is_submitted(s)
        })
        .and_then(decoded)
}

fn reusable_decoded_ibs(
    m: Option<&BTreeMap<u64, Structure>>,
    jobs: &[Job],
    index: usize,
) -> Option<Arc<CachedDecodedIbs>> {
    reusable_decoded_ibs_entry(
        m,
        jobs,
        index,
        |s| (s.top, s.updatable, s.build_flags, s.geom_sig),
        |s| s.submitted.load(Ordering::Acquire),
        |s| s.decoded_ibs.clone(),
    )
}

/// Whether a build with `flags` writes its compacted size (D3D12 post-build information) into
/// a qword of the call's [`PostBuild`]: built with `ALLOW_COMPACTION`, and, for an update
/// (`standing`: whether the structure it updates may still be compacted), only while that
/// structure may be compacted, whose copy reads its newest size ([`Structure::compacted_size`]),
/// or where the title asks. A compacted structure the title updates every frame asks for
/// nothing: each size it wrote was a query and a copy on the card for no reader.
fn takes_size(flags: u32, standing: Option<bool>, asked: bool) -> bool {
    flags & ALLOW_COMPACTION != 0 && (standing.unwrap_or(true) || asked)
}

/// Assigns one post-build compacted-size slot per job that requested one so a later state
/// change on another job can never steal an existing job's slot.
fn plan_size_slots(needs_slot: &[bool]) -> (Vec<Option<u32>>, u32) {
    let mut slots = Vec::with_capacity(needs_slot.len());
    let mut next = 0u32;
    for &need in needs_slot {
        if need {
            slots.push(Some(next));
            next += 1;
        } else {
            slots.push(None);
        }
    }
    (slots, next)
}

/// Every block-backed full build (including failed updates promoted to full, spanned or
/// unspanned) must check the current title range. Valid in-place updates and slab builds keep
/// their existing semantics.
#[inline]
fn full_build_bounds_required(has_block: bool, updating: bool) -> bool {
    has_block && !updating
}

static LARGER_UNSPANNED: AtomicU64 = AtomicU64::new(0);

fn log_refused_larger(dest: u64, writes: u64, room: u64, update_asked: bool, unspanned: bool) {
    let refused = LARGER_UNSPANNED.fetch_add(1, Ordering::Relaxed) + 1;
    if refused <= 16 {
        tracing::warn!(
            at = format_args!("{dest:#x}"),
            writes,
            room,
            update_asked,
            unspanned,
            refused,
            "host ray tracing: a build larger than the range the title gave the structure; refused              (the first 16 are said)"
        );
    }
}

fn build_room(spanned: Option<u64>, title_range: Option<u64>) -> Option<u64> {
    match (spanned, title_range) {
        (Some(spanned), Some(range)) => Some(spanned.min(range)),
        (spanned, range) => spanned.or(range),
    }
}

/// Verifies `writes` bytes at `dest` fit within `build_room(spanned, title_range)` without
/// `u64` end overflow. Returns `Err(room)` when the build must be refused.
fn check_build_bounds(dest: u64, writes: u64, spanned: Option<u64>, title_range: Option<u64>) -> Result<(), u64> {
    let Some(room) = build_room(spanned, title_range) else {
        return Ok(());
    };
    if dest.checked_add(writes).is_none() || writes > room {
        Err(room)
    } else {
        Ok(())
    }
}

/// True when a block-backed full BLAS build overflows the title's valid range (`room > 0`, no
/// address wrap-around) and should be promoted to a host slab instead of refused in a loop.
/// TLAS builds, stale/missing title ranges (`title_range == Some(0)`), and wrapping destinations
/// remain strictly refused.
fn promote_oversized_blas_to_slab(
    top: bool,
    dest: u64,
    write_bytes: u64,
    spanned: Option<u64>,
    title_range: Option<u64>,
) -> bool {
    if top {
        return false;
    }
    let Some(valid_title_range) = title_range else {
        return false;
    };
    if valid_title_range == 0 || dest.checked_add(write_bytes).is_none() {
        return false;
    }
    check_build_bounds(dest, write_bytes, spanned, Some(valid_title_range)).is_err()
}

/// Binary-searches a sorted Phase B `Live::table` (`[title0, gpu0, title1, gpu1, ...]`)
/// to test whether any refused BLAS title address was present in that snapshot.
fn live_may_contain_any(entries: u32, table: &[u64], targets: &[u64]) -> bool {
    !targets.is_empty()
        && ((entries > 0 && table.is_empty()) || live_table_contains_any(table, targets))
}

fn should_pre_evict_refused(
    jobs: impl Iterator<Item = (u64, bool)> + Clone,
    pre_refused: &[bool],
    k: usize,
) -> bool {
    let Some((dest, is_top)) = jobs.clone().nth(k) else {
        return false;
    };
    let shared_with_live_job = jobs
        .clone()
        .enumerate()
        .any(|(j, (other_dest, _))| j != k && other_dest == dest && !pre_refused[j]);
    let has_earlier_live_tlas = !is_top
        && jobs
            .take(k)
            .enumerate()
            .any(|(j, (_, other_top))| other_top && !pre_refused[j]);
    !shared_with_live_job && !has_earlier_live_tlas
}

fn strip_updates_of_regenerated_producers(
    update_producer: &[Option<usize>],
    regenerated_full_jobs: &std::collections::HashSet<usize>,
    strip_jobs: &mut std::collections::HashSet<usize>,
) {
    if regenerated_full_jobs.is_empty() {
        return;
    }
    for (u, producer) in update_producer.iter().enumerate() {
        if producer.is_some_and(|p| regenerated_full_jobs.contains(&p)) {
            strip_jobs.insert(u);
        }
    }
}

fn record_post_refusals(
    last_post_refusal: &mut std::collections::BTreeMap<u64, usize>,
    posts: &[u64],
    job_idx: usize,
) {
    for &p in posts {
        last_post_refusal
            .entry(p)
            .and_modify(|prev| *prev = (*prev).max(job_idx))
            .or_insert(job_idx);
    }
}

fn post_publication_allowed(
    last_post_refusal: &std::collections::BTreeMap<u64, usize>,
    dest: u64,
    job_idx: usize,
) -> bool {
    last_post_refusal.get(&dest).is_none_or(|&rk| job_idx > rk)
}

fn live_table_contains_any(live_table: &[u64], refused_blases: &[u64]) -> bool {
    let entries = live_table.len() / 2;
    if entries == 0 || refused_blases.is_empty() {
        return false;
    }
    refused_blases.iter().any(|&target| {
        let mut lo = 0usize;
        let mut hi = entries;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let key = live_table[mid * 2];
            if key < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo < entries && live_table[lo * 2] == target
    })
}

/// Transitively adds any `PERFORM_UPDATE` job whose same-batch producer was stripped,
/// preventing an update descriptor from targeting an unbuilt source acceleration structure.
fn expand_stripped_dependents(
    update_producer: &[Option<usize>],
    strip_jobs: &mut std::collections::HashSet<usize>,
) {
    loop {
        let mut added = false;
        for (k, &prod) in update_producer.iter().enumerate() {
            if let Some(p) = prod
                && strip_jobs.contains(&p)
                && strip_jobs.insert(k)
            {
                added = true;
            }
        }
        if !added {
            break;
        }
    }
}

/// Returns the destinations to evict from `MAP` when `stripped` jobs are removed: a destination
/// is evicted iff a stripped job `k` is still its final map owner in `last_map_owner`.
fn apply_stripped_map_ownership(
    stripped: &[usize],
    dest_of: impl Fn(usize) -> u64,
    last_map_owner: &mut HashMap<u64, Option<usize>>,
) -> Vec<u64> {
    let mut to_evict = Vec::new();
    for &k in stripped {
        let dest = dest_of(k);
        if last_map_owner.get(&dest) == Some(&Some(k)) {
            last_map_owner.insert(dest, None);
            to_evict.push(dest);
        }
    }
    to_evict
}

/// Filters dependent non-empty TLAS builds out of `(descs, build_memory, desc_stats, tops, top_job_indices)`
/// strictly by job index whenever a TLAS's actual Phase B `live` snapshot contained a refused BLAS.
/// Unrelated TLAS builds and surviving later jobs sharing a destination are preserved intact.
#[allow(clippy::too_many_arguments)]
fn strip_dependent_tlas_builds_by_index<D, M, S, T>(
    is_dependent_tlas: impl Fn(usize) -> bool,
    descs: &mut Vec<(D, usize)>,
    build_memory: &mut Vec<M>,
    desc_stats: &mut Vec<S>,
    tops: &mut Vec<T>,
    top_job_indices: &mut Vec<usize>,
) -> Vec<usize> {
    let mut stripped = Vec::new();
    let mut stripped_set = std::collections::HashSet::new();
    let mut kept_descs = Vec::with_capacity(descs.len());
    let mut kept_mem = Vec::with_capacity(build_memory.len());
    let mut kept_stats = Vec::with_capacity(desc_stats.len());
    for (((desc, k), mem), stat) in descs
        .drain(..)
        .zip(build_memory.drain(..))
        .zip(desc_stats.drain(..))
    {
        if is_dependent_tlas(k) {
            stripped.push(k);
            stripped_set.insert(k);
        } else {
            kept_descs.push((desc, k));
            kept_mem.push(mem);
            kept_stats.push(stat);
        }
    }
    *descs = kept_descs;
    *build_memory = kept_mem;
    *desc_stats = kept_stats;
    let mut kept_tops = Vec::with_capacity(tops.len());
    let mut kept_top_idx = Vec::with_capacity(top_job_indices.len());
    for (top, idx) in tops.drain(..).zip(top_job_indices.drain(..)) {
        if !stripped_set.contains(&idx) {
            kept_tops.push(top);
            kept_top_idx.push(idx);
        }
    }
    *tops = kept_tops;
    *top_job_indices = kept_top_idx;
    stripped
}



/// Stable signature of an RT structure's geometry/instance layout for validating in-place
/// `PERFORM_UPDATE` compatibility.
fn geom_signature(top: bool, count: u32, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    top.hash(&mut h);
    count.hash(&mut h);
    if !top {
        geometries.len().hash(&mut h);
        for d in geometries {
            d.Type.0.hash(&mut h);
            d.Flags.0.hash(&mut h);
            if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES`.
                let t = unsafe { d.Anonymous.Triangles };
                t.VertexFormat.0.hash(&mut h);
                t.VertexCount.hash(&mut h);
                t.IndexFormat.0.hash(&mut h);
                t.IndexCount.hash(&mut h);
                (t.Transform3x4 != 0).hash(&mut h);
            } else if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
                // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS`.
                let a = unsafe { d.Anonymous.AABBs };
                a.AABBCount.hash(&mut h);
            }
        }
    }
    h.finish()
}

/// Deduplicated resources that need a UAV barrier ahead of
/// `CopyRaytracingAccelerationStructure` and its accompanying positions-pool
/// copy dispatch in [`copied`]: always `from`, `dest` when distinct from `from`
/// (ordering against prior reads/writes to a reused destination buffer on the
/// same list), and `pool` when the positions copy dispatch runs (RAW/WAR on
/// `ready.copies._pool`).
fn pre_copy_uav_targets<T: Copy + Eq>(from: T, dest: T, pool: Option<T>) -> ([T; 3], usize) {
    let mut out = [from; 3];
    let mut len = 1;
    if dest != from {
        out[len] = dest;
        len += 1;
    }
    if let Some(p) = pool
        && !out[..len].contains(&p)
    {
        out[len] = p;
        len += 1;
    }
    (out, len)
}

// ---- our passes ----

/// A compute pass of ours.
struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Pass {
    fn bind(&self, l: &HostList) {
        // SAFETY: an open list; the objects live as long as the process.
        unsafe {
            l.list().SetComputeRootSignature(&self.root);
            l.list().SetPipelineState(&self.pso);
        }
    }
}

/// Root parameters: `constants` constants at b0, then root SRVs and UAVs from register 0 each.
struct RootShape {
    constants: u32,
    srvs: u32,
    uavs: u32,
}

const DECODE_ROOT: RootShape = RootShape { constants: 5, srvs: 1, uavs: 2 };
const POSITIONS_ROOT: RootShape = RootShape { constants: 4, srvs: 1, uavs: 1 };
/// [`INSTANCES`]: the copies' offsets beside the table (t2), the instance array (u2).
const INSTANCES_ROOT: RootShape = RootShape { constants: 4, srvs: 3, uavs: 3 };
/// [`ptlas::INSTANCES_PTLAS`]: adds 2 root constants `(inert_lo, inert_hi)` for the stand-in BLAS.
const INSTANCES_PTLAS_ROOT: RootShape = RootShape { constants: ptlas::INSTANCES_PTLAS_CONSTANTS, srvs: 3, uavs: 3 };
const TRIANGLES_ROOT: RootShape = RootShape { constants: 16, srvs: 3, uavs: 1 };
const COPY_ROOT: RootShape = RootShape { constants: 4, srvs: 0, uavs: 1 };

/// Compiles `source` for compute pipeline creation with `-O3` (`D3DCOMPILE_OPTIMIZATION_LEVEL3`).
fn compile_compute_blob(what: &str, source: &str) -> Option<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if compiled.is_err() {
        let text = errors.map(|e| {
            // SAFETY: the blob's own bytes.
            let b = unsafe { std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()) };
            String::from_utf8_lossy(b).into_owned()
        });
        tracing::warn!(what, errors = text.unwrap_or_default(), "host ray tracing: a pass of ours does not compile");
        return None;
    }
    code
}

/// One of our passes, `source` compiled for a root signature of `shape`.
fn pass(device: &ID3D12Device, what: &str, source: &str, shape: &RootShape) -> Option<Pass> {
    let code = compile_compute_blob(what, source)?;
    let mut params = vec![crate::host::root_param_constants(0, shape.constants)];
    params.extend((0..shape.srvs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, r)));
    params.extend((0..shape.uavs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, r)));
    let root = crate::host::root_signature_from_params(device, &params).ok()?;
    pass_with_blob(device, what, &code, &root)
}

/// Compiles `source` against an existing `ID3D12RootSignature`.
fn pass_with_root(device: &ID3D12Device, what: &str, source: &str, root: &ID3D12RootSignature) -> Option<Pass> {
    let code = compile_compute_blob(what, source)?;
    pass_with_blob(device, what, &code, root)
}

fn pass_with_blob(device: &ID3D12Device, what: &str, code: &ID3DBlob, root: &ID3D12RootSignature) -> Option<Pass> {
    // SAFETY: the blob's own bytes; the root signature outlives the call.
    let pso = unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })
    };
    match pso {
        Ok(pso) => Some(Pass { root: root.clone(), pso }),
        Err(e) => {
            tracing::warn!(what, error = %e, "host ray tracing: a pass of ours has no pipeline");
            None
        }
    }
}

/// The bytes [`DECODE`] writes for `triangles` triangles, on 256 bytes: 12 a pair.
fn decoded_indices(triangles: u32) -> u64 {
    (u64::from(triangles.div_ceil(2)) * 12).next_multiple_of(256)
}

/// The console's packed index buffer (DXGI format 53) as 16-bit
/// indices (R16_UINT, what the title's prebuilds are told; an index is one of the buffer's
/// 16-bit values), in triangle order, one pair of triangles a thread: the pair's six indices are
/// three whole dwords at 12 bytes a pair, so no two threads write one dword (a store to a
/// `RWByteAddressBuffer` is of dwords). The last pair of an odd count has a second triangle of
/// 0 0 0, past the build's index count. At `bias` bytes into t0: a 12-byte header (dword 0 bits
/// 16:0 the block records, dword 1 the triangle dwords), the 16-byte block records, a dword per
/// triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the 16-bit indices; a
/// block's base in indices is its record's dword 0 bit 14 << 16 | dword 1 bits 15:0. A triangle
/// past the triangle dwords is 0 0 0. `swap`: corners 0 and 2 change places (the geometry's
/// stride bit 15).
const DECODE: &str = r"
cbuffer C : register(b0) { uint triangles; uint swap; uint bias; uint limit; uint room; };
ByteAddressBuffer ib : register(t0);
RWByteAddressBuffer outb : register(u0);
RWByteAddressBuffer refusals : register(u1);
uint u16at(uint o) {
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}
uint3 corners(uint t, uint first, uint words, uint blocks, inout uint refused) {
    uint3 v = uint3(0u, 0u, 0u);
    [branch] if (t < triangles && t < words) {
        [branch] if (first <= room && words <= ((room - first) >> 2)) {
            uint tri = ib.Load(bias + first + 4u * t);
            uint block = tri >> 21;
            uint record = 12u + 16u * block;
            [branch] if (limit == 0u || block < blocks) {
                [branch] if (room >= 16u && record <= room - 16u) {
                    uint2 rec = ib.Load2(bias + record);
                    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
                    uint at = first + 4u * words;
                    uint c0 = tri & 0x7Fu;
                    uint c1 = (tri >> 7) & 0x7Fu;
                    uint c2 = (tri >> 14) & 0x7Fu;
                    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
                    uint furthest = (2u * (base + max(c0, max(c1, c2)))) & ~3u;
                    [branch] if (room - at >= 4u && furthest <= room - at - 4u) {
                        v = uint3(u16at(at + 2u * (base + c0)), u16at(at + 2u * (base + c1)), u16at(at + 2u * (base + c2)));
                        if (limit != 0u && (v.x >= limit || v.y >= limit || v.z >= limit)) v = uint3(0u, 0u, 0u);
                    } else {
                        refused += 1u;
                    }
                } else {
                    refused += 1u;
                }
            }
        } else {
            refused += 1u;
        }
    }
    return v;
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x;
    if (2u * p >= triangles) return;
    uint3 a = uint3(0u, 0u, 0u);
    uint3 b = uint3(0u, 0u, 0u);
    uint refused = 0u;
    [branch] if (room >= 12u) {
        uint blocks = ib.Load(bias) & 0x1FFFFu;
        uint words = ib.Load(bias + 4u);
        uint first = 12u + 16u * blocks;
        a = corners(2u * p, first, words, blocks, refused);
        b = corners(2u * p + 1u, first, words, blocks, refused);
    } else {
        refused = min(2u, triangles - 2u * p);
    }
    outb.Store3(12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
    [branch] if (refused != 0u) {
        uint was;
        refusals.InterlockedAdd(0u, refused, was);
    }
}
";

/// `LARP_RT_SANITIZE=1` (off by default): [`DECODE`] emits a
/// degenerate triangle for an out-of-range block or vertex index, and [`POSITIONS`] emits
/// a quiet NaN (inactive triangle) for NaN, infinite, or >1e10 coordinates.
fn rt_sanitize() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RT_SANITIZE").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true")))
}

fn decode_room(held: u64) -> u32 {
    held.min(u64::from(u32::MAX - 15)) as u32
}

struct DecodeRefusals {
    buffer: ID3D12Resource,
    count: usize,
    said: AtomicU32,
}

impl DecodeRefusals {
    fn new(host: &crate::host::Host) -> Option<Self> {
        const BYTES: u64 = 256;
        let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::RayTracing, BYTES)?;
        unsafe { std::ptr::write_bytes(data, 0, BYTES as usize) };
        Some(Self { buffer, count: data as usize, said: AtomicU32::new(0) })
    }

    fn address(&self) -> u64 {
        unsafe { self.buffer.GetGPUVirtualAddress() }
    }

    fn count(&self) -> u32 {
        unsafe { std::ptr::with_exposed_provenance::<u32>(self.count).read_volatile() }
    }

    fn say(&self) {
        let count = self.count();
        if count / 2 >= self.said.load(Ordering::Relaxed).max(1) || (count != 0 && self.said.load(Ordering::Relaxed) == 0) {
            self.said.store(count, Ordering::Relaxed);
            tracing::warn!(
                triangles = count,
                "host ray tracing: packed triangles that point outside their index buffer are left out"
            );
        }
    }
}

fn decode_limit(job: &Job, g: usize) -> u32 {
    if !rt_sanitize() {
        return 0;
    }
    // SAFETY: a triangles geometry (a decode is made for those alone).
    let count = unsafe { job.geometries[g].Anonymous.Triangles.VertexCount };
    if count == 0 { u32::MAX } else { count }
}

/// Bytes of vertex format 16's header before the vertex buffer ([`POSITIONS`]).
const HEADER: u64 = 32;

/// [`POSITIONS`] on the CPU, for the report: one vertex (dwords `d0`, `d1`) with its geometry's
/// header (8 dwords).
#[cfg(feature = "diagnostics")]
fn quantised(header: &[u32; 8], d0: u32, d1: u32) -> [f64; 3] {
    let q = [d0 >> 8, ((d1 & 0xFFFF) << 8) | (d0 & 0xFF), d1 >> 16];
    let p: [f32; 3] = std::array::from_fn(|i| q[i] as f32 * f32::from_bits(header[4 + i]) + f32::from_bits(header[i]));
    let p = p.map(f64::from);
    match header[3] {
        0 => [p[2], p[1], p[0]],
        1 => [p[1], p[2], p[0]],
        _ => p,
    }
}

/// The console's vertex format 16, a quantised position of 8 bytes, as the console's builder
/// decodes it (`LeafRehydration` block 404), written as R32G32B32_FLOAT
/// for every vertex of a geometry, one vertex a thread. [`HEADER`] bytes before the vertex
/// buffer (at `bias` bytes into t0): the offset (3 floats) and a mode dword, then the scale (3
/// floats) at -16. A vertex is two dwords d0, d1 at the stride's step: a = d0 bits 31:8, b = d1
/// bits 15:0 << 8 | d0 bits 7:0, c = d1 bits 31:16, as unsigned integers;
/// p = (a, b, c) * scale + offset per component. The mode orders p's components as x, y, z:
/// 0 (p2, p1, p0), 1 (p1, p2, p0), any other (p0, p1, p2).
const POSITIONS: &str = r"
cbuffer C : register(b0) { uint vertices; uint stride; uint bias; uint sanitize; };
ByteAddressBuffer vb : register(t0);
RWByteAddressBuffer outb : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    uint3 u = asuint(o);
    uint3 m = u & 0x7FFFFFFFu;
    if (sanitize != 0u && (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u)) {
        u = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    outb.Store3(12u * v, u);
}
";

/// The title's instance descriptions (64 bytes, the bottom level's title address at +56) with
/// that address replaced by its host structure's, found in the table of (title, host) pairs
/// sorted by title address, and with the flags byte (+55) cut to the four D3D12 instance flags
/// (the title's `rt_instance_flags_to_d3d12` can set 0xC0 there, which is no D3D12 flag). An instance whose structure is not there gets mask 0 and no
/// structure (it stays in its place, so instance indices do not move), and is counted.
///
/// Beside the table, a dword an entry (t2), the pool
/// offset of the entry's copy or [`NONE`]; instance i's goes to dword i of the instance array
/// (u2), [`NONE`] for an instance that names no bottom level or one with no host structure.
const INSTANCES: &str = r"
cbuffer C : register(b0) { uint count; uint entries; uint bias; uint unused; };
ByteAddressBuffer src : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer outb : register(u0);
RWByteAddressBuffer misses : register(u1);
ByteAddressBuffer copies : register(t2);
RWByteAddressBuffer arrayb : register(u2);
bool before(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint at = bias + 64u * i;
    uint4 d0 = src.Load4(at);
    uint4 d1 = src.Load4(at + 16u);
    uint4 d2 = src.Load4(at + 32u);
    uint4 d3 = src.Load4(at + 48u);
    // Of the flags byte only the four D3D12 instance flags: the title's can hold 0xC0.
    d3.y &= 0x0FFFFFFFu;
    uint2 blas = d3.zw;
    uint copy = 4294967295u;
    if (blas.x != 0u || blas.y != 0u) {
        uint lo = 0u;
        uint hi = entries;
        while (lo < hi) {
            uint mid = (lo + hi) / 2u;
            if (before(table.Load2(16u * mid), blas)) lo = mid + 1u; else hi = mid;
        }
        bool found = false;
        uint2 found_gpu = uint2(0u, 0u);
        if (lo < entries) {
            uint4 entry = table.Load4(16u * lo);
            found = entry.x == blas.x && entry.y == blas.y;
            found_gpu = entry.zw;
        }
        if (found) {
            d3.zw = found_gpu;
            copy = copies.Load(4u * lo);
        } else {
            d3.x &= 0x00FFFFFFu;
            d3.zw = uint2(0u, 0u);
            uint was;
            misses.InterlockedAdd(0, 1u, was);
        }
    }
    outb.Store4(64u * i, d0);
    outb.Store4(64u * i + 16u, d1);
    outb.Store4(64u * i + 32u, d2);
    outb.Store4(64u * i + 48u, d3);
    arrayb.Store(4u * i, copy);
}
";

/// A bottom level's copy of its triangles' positions ([`Range`]), one geometry a dispatch,
/// from the inputs its build reads: vertices at `vbias` bytes into t0 (stride, count, the DXGI
/// format the build takes: the decoded format 16 is R32G32B32_FLOAT), indices at `ibias` into
/// t1 (2 or 4 bytes; 0: none, the vertices in threes), the Transform3x4 at `tbias` into t2
/// (when `transform`), into u0 from the range's start. A vertex is decoded as D3D12 reads it:
/// UNORM n / (2^b - 1), SNORM max(n / (2^(b-1) - 1), -1), a two-component format's z 0, a
/// fourth component not read. An index past the vertices reads the last vertex (a root view
/// has no bounds). Thread 0 writes the geometry's dword of the header (and the first
/// geometry's the count, the last's the total); the threads step by `threads`.
const TRIANGLES: &str = r"
cbuffer C : register(b0) {
    uint triangles; uint first; uint geometry; uint geometries;
    uint format; uint stride; uint vertices; uint vbias;
    uint index_size; uint ibias; uint transform; uint tbias;
    uint threads; uint unused0; uint unused1; uint unused2;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer outb : register(u0);
uint3 bytes3(uint a) {
    uint rem = a & 3u;
    if (rem <= 1u) {
        uint w = vb.Load(a & ~3u) >> (rem * 8u);
        return uint3(w & 0xFFu, (w >> 8u) & 0xFFu, (w >> 16u) & 0xFFu);
    }
    uint2 w = vb.Load2(a & ~3u);
    if (rem == 2u) {
        return uint3((w.x >> 16u) & 0xFFu, w.x >> 24u, w.y & 0xFFu);
    }
    return uint3(w.x >> 24u, w.y & 0xFFu, (w.y >> 8u) & 0xFFu);
}
uint2 bytes2(uint a) {
    uint rem = a & 3u;
    if (rem <= 2u) {
        uint w = vb.Load(a & ~3u) >> (rem * 8u);
        return uint2(w & 0xFFu, (w >> 8u) & 0xFFu);
    }
    uint2 w = vb.Load2(a & ~3u);
    return uint2(w.x >> 24u, w.y & 0xFFu);
}
uint3 halves3(uint a) {
    uint2 w = vb.Load2(a & ~3u);
    return (a & 2u) == 0u
        ? uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu)
        : uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
}
uint2 halves2(uint a) {
    if ((a & 2u) == 0u) {
        uint w = vb.Load(a & ~3u);
        return uint2(w & 0xFFFFu, w >> 16u);
    }
    uint2 w = vb.Load2(a & ~3u);
    return uint2(w.x >> 16u, w.y & 0xFFFFu);
}
float3 unorm16_3(uint3 h) { return float3(h) / 65535.0; }
float2 unorm16_2(uint2 h) { return float2(h) / 65535.0; }
float3 snorm16_3(uint3 h) { return max(float3(asint(h << 16u) >> 16) / 32767.0, -1.0); }
float2 snorm16_2(uint2 h) { return max(float2(asint(h << 16u) >> 16) / 32767.0, -1.0); }
float3 unorm8_3(uint3 b) { return float3(b) / 255.0; }
float2 unorm8_2(uint2 b) { return float2(b) / 255.0; }
float3 snorm8_3(uint3 b) { return max(float3(asint(b << 24u) >> 24) / 127.0, -1.0); }
float2 snorm8_2(uint2 b) { return max(float2(asint(b << 24u) >> 24) / 127.0, -1.0); }
float3 vertex(uint v) {
    if (vertices == 0u) return float3(0.0, 0.0, 0.0);
    uint a = vbias + stride * min(v, vertices - 1u);
    switch (format) {
        case 6u:  return asfloat(vb.Load3(a));
        case 10u: return f16tof32(halves3(a));
        case 34u: return float3(f16tof32(halves2(a)), 0.0);
        case 13u: return snorm16_3(halves3(a));
        case 37u: return float3(snorm16_2(halves2(a)), 0.0);
        case 11u: return unorm16_3(halves3(a));
        case 35u: return float3(unorm16_2(halves2(a)), 0.0);
        case 24u: {
            uint w = vb.Load(a);
            return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) / 1023.0;
        }
        case 28u: return unorm8_3(bytes3(a));
        case 31u: return snorm8_3(bytes3(a));
        case 49u: return float3(unorm8_2(bytes2(a)), 0.0);
        case 51u: return float3(snorm8_2(bytes2(a)), 0.0);
        default:  return float3(0.0, 0.0, 0.0);
    }
}
uint3 indices_of(uint t) {
    if (index_size == 0u) return uint3(3u * t, 3u * t + 1u, 3u * t + 2u);
    if (index_size == 2u) {
        uint a = ibias + 6u * t;
        uint2 w = ib.Load2(a & ~3u);
        return (a & 2u) == 0u
            ? uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu)
            : uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
    }
    return ib.Load3(ibias + 12u * t);
}
float3 placed(float3 p, float4 r0, float4 r1, float4 r2) {
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
groupshared uint gs[128u * 9u];
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u) {
        if (geometry == 0u) outb.Store(0u, geometries);
        outb.Store(4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(8u + 4u * geometry, first + triangles);
    }
    uint area = 4u * (geometries + 2u);
    float4 r0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r2 = float4(0.0, 0.0, 0.0, 0.0);
    if (transform != 0u && gid.x * 128u < triangles) {
        r0 = asfloat(tf.Load4(tbias));
        r1 = asfloat(tf.Load4(tbias + 16u));
        r2 = asfloat(tf.Load4(tbias + 32u));
    }
    for (uint base_t = gid.x * 128u; base_t < triangles; base_t += threads) {
        uint t = base_t + gtid.x;
        if (t < triangles) {
            uint3 idx = indices_of(t);
            float3 p0 = vertex(idx.x);
            float3 p1 = vertex(idx.y);
            float3 p2 = vertex(idx.z);
            if (transform != 0u) {
                p0 = placed(p0, r0, r1, r2);
                p1 = placed(p1, r0, r1, r2);
                p2 = placed(p2, r0, r1, r2);
            }
            uint dst = gtid.x * 9u;
            uint3 u0 = asuint(p0);
            uint3 u1 = asuint(p1);
            uint3 u2 = asuint(p2);
            gs[dst + 0u] = u0.x; gs[dst + 1u] = u0.y; gs[dst + 2u] = u0.z;
            gs[dst + 3u] = u1.x; gs[dst + 4u] = u1.y; gs[dst + 5u] = u1.z;
            gs[dst + 6u] = u2.x; gs[dst + 7u] = u2.y; gs[dst + 8u] = u2.z;
        }
        GroupMemoryBarrierWithGroupSync();
        uint n = min(128u, triangles - base_t);
        uint dwords = n * 9u;
        uint quads = dwords >> 2u;
        uint base_byte = area + 36u * (first + base_t);
        for (uint q = gtid.x; q < quads; q += 128u) {
            uint o = q * 4u;
            outb.Store4(base_byte + o * 4u, uint4(gs[o], gs[o + 1u], gs[o + 2u], gs[o + 3u]));
        }
        uint rem = dwords & 3u;
        if (gtid.x < rem) {
            uint o = quads * 4u + gtid.x;
            outb.Store(base_byte + o * 4u, gs[o]);
        }
        if (base_t + threads < triangles) {
            GroupMemoryBarrierWithGroupSync();
        }
    }
}
";

/// Coalesced fast path for [`TRIANGLES`] when `format == 6` (`R32G32B32_FLOAT`),
/// `index_size == 2` (`R16_UINT`), `transform == 0`, `(vbias & 3) == 0`, and `(stride & 3) == 0`.
/// Gathers 9 dwords per triangle into threadgroup shared memory (`gs`), synchronizes uniformly,
/// then writes 16-byte `Store4` transactions per threadgroup (plus at most 3 trailing dwords).
const TRIANGLES_F32_I16_NOTF: &str = r"
cbuffer C : register(b0) {
    uint triangles; uint first; uint geometry; uint geometries;
    uint format; uint stride; uint vertices; uint vbias;
    uint index_size; uint ibias; uint transform; uint tbias;
    uint threads; uint unused0; uint unused1; uint unused2;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer outb : register(u0);
groupshared uint gs[128u * 9u];
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u) {
        if (geometry == 0u) outb.Store(0u, geometries);
        outb.Store(4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(8u + 4u * geometry, first + triangles);
    }
    uint area = 4u * (geometries + 2u);
    for (uint base_t = gid.x * 128u; base_t < triangles; base_t += threads) {
        uint t = base_t + gtid.x;
        if (t < triangles) {
            uint a = ibias + 6u * t;
            uint2 w = ib.Load2(a & ~3u);
            uint3 idx = (a & 2u) == 0u
                ? uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu)
                : uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
            uint3 p0 = uint3(0u, 0u, 0u);
            uint3 p1 = uint3(0u, 0u, 0u);
            uint3 p2 = uint3(0u, 0u, 0u);
            if (vertices != 0u) {
                uint maxv = vertices - 1u;
                p0 = vb.Load3(vbias + stride * min(idx.x, maxv));
                p1 = vb.Load3(vbias + stride * min(idx.y, maxv));
                p2 = vb.Load3(vbias + stride * min(idx.z, maxv));
            }
            uint dst = gtid.x * 9u;
            gs[dst + 0u] = p0.x; gs[dst + 1u] = p0.y; gs[dst + 2u] = p0.z;
            gs[dst + 3u] = p1.x; gs[dst + 4u] = p1.y; gs[dst + 5u] = p1.z;
            gs[dst + 6u] = p2.x; gs[dst + 7u] = p2.y; gs[dst + 8u] = p2.z;
        }
        GroupMemoryBarrierWithGroupSync();
        uint n = min(128u, triangles - base_t);
        uint dwords = n * 9u;
        uint quads = dwords >> 2u;
        uint base_byte = area + 36u * (first + base_t);
        for (uint q = gtid.x; q < quads; q += 128u) {
            uint o = q * 4u;
            outb.Store4(base_byte + o * 4u, uint4(gs[o], gs[o + 1u], gs[o + 2u], gs[o + 3u]));
        }
        uint rem = dwords & 3u;
        if (gtid.x < rem) {
            uint o = quads * 4u + gtid.x;
            outb.Store(base_byte + o * 4u, gs[o]);
        }
        if (base_t + threads < triangles) {
            GroupMemoryBarrierWithGroupSync();
        }
    }
}
";

/// A range of the pool copied to another: `quads` 16-byte units from byte `source` to byte
/// `dest` of u0, the threads stepping by `threads`.
const COPY: &str = r"
cbuffer C : register(b0) { uint source; uint dest; uint quads; uint threads; };
RWByteAddressBuffer pool : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    for (uint q = id.x; q < quads; q += threads) {
        uint from = source + 16u * q;
        uint4 words = uint4(pool.Load(from), pool.Load(from + 4u), pool.Load(from + 8u), pool.Load(from + 12u));
        pool.Store4(dest + 16u * q, words);
    }
}
";

// ---- what the report says of the structures the committed hits' samples name ----

/// A bottom level's geometry as the host built it.
#[cfg(feature = "diagnostics")]
#[derive(Clone)]
struct Geometry {
    vertex_format: u32,
    stride: u64,
    vertices: u32,
    /// The host's (a packed buffer: R16 after the decode).
    index_format: u32,
    indices: u32,
    transform: bool,
    /// From the title's packed format 53, decoded.
    packed: bool,
    /// From the title's quantised vertex format 16, decoded.
    quantised: bool,
    opaque: bool,
    source: Source,
}

/// Where a geometry's triangles are in title memory, as its build named them: what the report
/// needs to read one triangle again.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Source {
    vertices_at: u64,
    indices_at: u64,
    /// 0: none.
    transform_at: u64,
    /// The low 15 bits, as the build masks it (bit 15 is `swap`).
    stride: u64,
    vertex_format: u32,
    /// The title's: 0 none, 57 R16, 42 R32, 53 packed.
    index_format: u32,
    /// Packed indices: corners 0 and 2 change places.
    swap: bool,
    vertices: u32,
    indices: u32,
}

/// How a bottom level's host structure was last made, and its geometries.
#[cfg(feature = "diagnostics")]
struct Made {
    how: String,
    geometries: Vec<Geometry>,
}

#[cfg(feature = "diagnostics")]
static MADE: Mutex<Option<HashMap<u64, Made>>> = Mutex::new(None);
/// Title addresses whose structure ended with its memory ([`released`]) and where none was
/// made since ([`put`]): an instance that names one ([`count_instances`]) is the title naming a
/// prebuilt structure after its resource's memory was taken back.
#[cfg(feature = "diagnostics")]
static ENDED: Mutex<Option<HashMap<u64, ()>>> = Mutex::new(None);
/// Top levels by title address: the instance descriptions as each of their last
/// [`KEPT_BUILDS`] builds read them, the last first. A top level is built every frame from
/// another instance list, so a sample's instance is looked for by its ID among these. The
/// samples are the first lanes after the report before cleared them, so their build is a
/// whole report interval back: about 65 frames in one run (a report every 5 s at 13 frames a
/// second), one build of a top level a frame.
#[cfg(feature = "diagnostics")]
static TOPS: Mutex<Option<HashMap<u64, std::collections::VecDeque<Arc<Vec<[u32; 16]>>>>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
const KEPT_BUILDS: usize = 192;
/// The top level last bound to each (program, structure view).
#[cfg(feature = "diagnostics")]
static BOUND_TOPS: Mutex<Option<HashMap<(usize, u32), u64>>> = Mutex::new(None);

/// Opaque bits of rehydrated leaves, by [`leaf_flags`]:
/// structures read, their leaves, leaves whose opaque bit is set, leaves opaque whose geometry
/// is not, leaves not opaque whose geometry is, leaves naming a geometry past the call's,
/// structures not readable, structures whose leaf arrays lie in a buffer the card owns.
#[cfg(feature = "diagnostics")]
const L_STRUCTURES: usize = 0;
#[cfg(feature = "diagnostics")]
const L_LEAVES: usize = 1;
#[cfg(feature = "diagnostics")]
const L_OPAQUE: usize = 2;
#[cfg(feature = "diagnostics")]
const L_LEAF_ONLY: usize = 3;
#[cfg(feature = "diagnostics")]
const L_GEOMETRY_ONLY: usize = 4;
#[cfg(feature = "diagnostics")]
const L_NO_GEOMETRY: usize = 5;
#[cfg(feature = "diagnostics")]
const L_UNREADABLE: usize = 6;
#[cfg(feature = "diagnostics")]
const L_TAKEN: usize = 7;
/// [`L_STRUCTURES`].. since the last report (the report takes them) and since the start.
#[cfg(feature = "diagnostics")]
static LEAVES: [[AtomicU64; 8]; 2] = [const { [const { AtomicU64::new(0) }; 8] }; 2];
/// One line for each of the first [`MISMATCHED_KEPT`] structures with a leaf whose opaque bit
/// differs from its geometry's flag, and how many of them the report has said.
#[cfg(feature = "diagnostics")]
static MISMATCHED: Mutex<(Vec<String>, usize)> = Mutex::new((Vec::new(), 0));
#[cfg(feature = "diagnostics")]
const MISMATCHED_KEPT: usize = 8;
/// A leaf count above this is taken as a header misread.
#[cfg(feature = "diagnostics")]
const MOST_LEAVES: u32 = 1 << 22;

/// Counts the opaque bits of the leaves of the dehydrated source of the rehydrate description
/// at `desc` (the `i`th of its call; `cpu` the call's array of header CPU addresses, or 0)
/// against `job`'s geometries' flags as the host build takes them (`D3D12_RAYTRACING_GEOMETRY_
/// FLAG_OPAQUE`, [`geometry`]). The console's `LeafRehydration` stores each leaf's flags byte
/// as its node's flags, and its bit 0 is the node's opaque bit.
/// Where the DLL's Rehydrate takes them: the header at
/// `cpu[i]`, else at the source (desc +0x20); its +0xC the leaf count, its +0x34 the offset of
/// the leaf arrays from the source. Leaves in groups of 2048: group g's arrays at source +
/// [+0x34] + g * 0x20000, for n leaves: the geometry index (24 bits) of leaf l at 3l, its
/// flags byte at 3n + l. Read with [`peek`]'s reader: the report's reads, not the layer's.
#[cfg(feature = "diagnostics")]
fn leaf_flags(job: &Job, desc: u64, cpu: u64, i: u64) {
    let add = |k: usize, v: u64| {
        for c in &LEAVES {
            c[k].fetch_add(v, Ordering::Relaxed);
        }
    };
    let taken = |at: u64, len: usize| crate::regions::touches_taken(at as usize, len);
    let geometry_opaque: Vec<bool> = job.geometries.iter().map(|g| g.Flags.0 & 1 != 0).collect();
    let source = peek::<u64>(desc + 0x20).unwrap_or(0);
    let header = if cpu != 0 { peek::<u64>(cpu + 8 * i).unwrap_or(0) } else { source };
    if header != 0 && taken(header, 0x38) {
        add(L_TAKEN, 1);
        return;
    }
    let Some(h) = peek::<[u32; 14]>(header) else {
        add(L_UNREADABLE, 1);
        return;
    };
    let (leaves, base) = (h[3], h[13]);
    if source == 0 || leaves > MOST_LEAVES {
        add(L_UNREADABLE, 1);
        return;
    }
    let mut bytes = Vec::new();
    let (mut opaque, mut leaf_only, mut geometry_only, mut none) = (0u64, 0u64, 0u64, 0u64);
    for g in 0..leaves.div_ceil(2048) {
        let n = (leaves - g * 2048).min(2048) as usize;
        let at = source + u64::from(base) + u64::from(g) * 0x20000;
        if taken(at, 4 * n) {
            add(L_TAKEN, 1);
            return;
        }
        bytes.resize(4 * n, 0);
        if !crate::host::read_title(at as *const u8, &mut bytes) {
            add(L_UNREADABLE, 1);
            return;
        }
        for l in 0..n {
            let geometry = u32::from_le_bytes([bytes[3 * l], bytes[3 * l + 1], bytes[3 * l + 2], 0]);
            let leaf = bytes[3 * n + l] & 1 != 0;
            opaque += u64::from(leaf);
            match geometry_opaque.get(geometry as usize) {
                None => none += 1,
                Some(&g) if g != leaf => {
                    if leaf {
                        leaf_only += 1;
                    } else {
                        geometry_only += 1;
                    }
                }
                Some(_) => {}
            }
        }
    }
    add(L_STRUCTURES, 1);
    add(L_LEAVES, u64::from(leaves));
    add(L_OPAQUE, opaque);
    add(L_LEAF_ONLY, leaf_only);
    add(L_GEOMETRY_ONLY, geometry_only);
    add(L_NO_GEOMETRY, none);
    if leaf_only + geometry_only > 0 {
        let mut m = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
        if m.0.len() < MISMATCHED_KEPT {
            m.0.push(format!(
                "    structure {:#x}: {} geometries ({} opaque), {leaves} leaves ({opaque} opaque), {} differ from their \
                 geometry's flag: {leaf_only} leaf opaque and geometry not, {geometry_only} geometry opaque and leaf \
                 not; {none} name no geometry",
                job.dest,
                geometry_opaque.len(),
                geometry_opaque.iter().filter(|&&o| o).count(),
                leaf_only + geometry_only,
            ));
        }
    }
}

/// `f` on one of the maps above (taken after [`map`]'s lock where both are held).
#[cfg(feature = "diagnostics")]
fn with<K, V, R>(m: &Mutex<Option<HashMap<K, V>>>, f: impl FnOnce(&mut HashMap<K, V>) -> R) -> R {
    f(m.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new))
}

/// The samples of the committed hits of site `n` (ordinal, a site with a candidate body; `k`
/// its view's place in program `program`, `label` its name in the report) as report lines,
/// from the counts buffer's mapping `counts` (whose sample count it clears). Under each hit:
/// the instance it names, found by its ID among the kept top-level builds ([`find`]), and its
/// triangle checked against title memory ([`check`]); then what the layer knows of each
/// instance found.
#[cfg(feature = "diagnostics")]
fn samples(counts: *mut u32, program: usize, hash: u64, n: usize, k: usize, label: &str) -> Vec<String> {
    use larp_shader::emit::sites::{SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES};
    if n as u32 >= SAMPLE_SITES {
        return Vec::new();
    }
    let area = (SAMPLES_AT + n as u32 * SITE_SAMPLES) as usize;
    // SAFETY: the mapping holds COUNT_DWORDS dwords, the site's area among them.
    let dword = |i: usize| unsafe { counts.add(i).read_volatile() };
    let f = |w: u32| f32::from_bits(w);
    let bound = with(&BOUND_TOPS, |m| m.get(&(program, k as u32)).copied());
    let mut lines = Vec::new();
    // The instances found, with the geometry the sample names.
    let mut named: Vec<(Found, u32)> = Vec::new();
    let first = area + 1;
    let seen = dword(area);
    let records = seen.min(SAMPLES_KEPT) as usize;
    if seen > 0 {
        lines.push(format!("    {hash:016x} {label}, committed hit: {seen} lanes, the first {records}:"));
    }
    for r in 0..records {
        let w: Vec<u32> = (0..SAMPLE_DWORDS as usize).map(|i| dword(first + r * SAMPLE_DWORDS as usize + i)).collect();
        lines.push(format!(
            "      origin ({}, {}, {}) direction ({}, {}, {}) t min {} t max {}; query: t {} instance index {} ID {} \
             geometry {} primitive {} {} face",
            f(w[0]),
            f(w[1]),
            f(w[2]),
            f(w[3]),
            f(w[4]),
            f(w[5]),
            f(w[6]),
            f(w[7]),
            f(w[8]),
            w[9],
            w[10],
            w[11],
            w[12],
            if w[13] != 0 { "front" } else { "back" }
        ));
        let (index, id, geometry) = (w[9], w[10], w[11]);
        let Some(found) = find(bound, index, id) else {
            lines.push(format!("        instance index {index} ID {id}: no kept build of a top level has that ID at that index"));
            continue;
        };
        lines.push(format!("        instance index {index} ID {id}: {}; {}", found.at(), check(&found, &w)));
        if !named.iter().any(|(n, g)| n.top == found.top && n.back == found.back && n.index == index && *g == geometry) {
            named.push((found, geometry));
        }
    }
    // (a count of 0 again: the next lanes are kept)
    // SAFETY: as above.
    unsafe { counts.add(area).write_volatile(0) };
    if named.is_empty() {
        return lines;
    }
    lines.push(match bound {
        Some(top) => format!("      top level last bound to this view: {top:#x}"),
        None => "      (no top level bound to this site's view is known)".to_owned(),
    });
    for (found, geometry) in named {
        let d = found.d;
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        let rows: Vec<String> = (0..3)
            .map(|r| format!("({}, {}, {}, {})", f(d[4 * r]), f(d[4 * r + 1]), f(d[4 * r + 2]), f(d[4 * r + 3])))
            .collect();
        lines.push(format!(
            "      instance {} ({}): transform {}; ID {} mask {:#x} contribution {} flags {:#x}; bottom level {bottom:#x}",
            found.index,
            found.at(),
            rows.join(" "),
            d[12] & 0xFF_FFFF,
            d[12] >> 24,
            d[13] & 0xFF_FFFF,
            d[13] >> 24,
        ));
        let Some(m) = with(&MADE, |m| m.get(&bottom).map(|m| (m.how.clone(), m.geometries.clone()))) else {
            lines.push("        bottom level: no host structure is known at that address".to_owned());
            continue;
        };
        let m = Made { how: m.0, geometries: m.1 };
        let g = match m.geometries.get(geometry as usize) {
            Some(g) => format!(
                "geometry {geometry}: vertex format {}{} stride {} vertices {}, index format {}{} indices {}, {}, {}; in \
                 title memory: vertices at {:#x}, indices at {:#x} (format {}{}), transform {}",
                g.vertex_format,
                if g.quantised { " (decoded from the quantised format 16)" } else { "" },
                g.stride,
                g.vertices,
                g.index_format,
                if g.packed { " (decoded from the packed format)" } else { "" },
                g.indices,
                if g.transform { "a Transform3x4" } else { "no transform" },
                if g.opaque { "opaque" } else { "not opaque" },
                g.source.vertices_at,
                g.source.indices_at,
                g.source.index_format,
                if g.source.swap { ", corners 0 and 2 swapped" } else { "" },
                if g.source.transform_at != 0 { format!("at {:#x}", g.source.transform_at) } else { "none".to_owned() },
            ),
            None => format!("geometry {geometry}: not among them"),
        };
        lines.push(format!("        bottom level: {}, {} geometries; {g}", m.how, m.geometries.len()));
    }
    lines
}

/// A sample's instance as a kept top-level build describes it.
#[cfg(feature = "diagnostics")]
struct Found {
    top: u64,
    /// Builds before the top level's last (0: the last).
    back: usize,
    /// Of the top level's kept builds, those with the sample's ID at that index.
    with_id: usize,
    /// Those all describe the instance alike, so which of them the sample saw does not matter.
    alike: bool,
    kept: usize,
    index: u32,
    /// The top level is the one last bound to the sample's view.
    bound: bool,
    /// The instance's description as that build read it.
    d: [u32; 16],
}

#[cfg(feature = "diagnostics")]
impl Found {
    /// Which build it is, for the report.
    fn at(&self) -> String {
        format!(
            "{} of top level {:#x}{} ({} of its {} kept builds have that ID there{})",
            if self.back == 0 { "the last build".to_owned() } else { format!("{} builds before the last", self.back) },
            self.top,
            if self.bound { "" } else { ", not the one last bound to this view" },
            self.with_id,
            self.kept,
            if self.with_id < 2 {
                ""
            } else if self.alike {
                ", all with the same description"
            } else {
                ", not all with the same description"
            },
        )
    }
}

/// The latest kept build with instance ID `id` at instance index `index`: among the builds of
/// the top level last bound to the view (`bound`) first, then among the other top levels'.
#[cfg(feature = "diagnostics")]
fn find(bound: Option<u64>, index: u32, id: u32) -> Option<Found> {
    with(&TOPS, |m| {
        let mut others: Vec<u64> = m.keys().copied().filter(|&t| Some(t) != bound).collect();
        others.sort_unstable();
        bound.into_iter().chain(others).find_map(|top| {
            let builds = m.get(&top)?;
            let at = |b: &Arc<Vec<[u32; 16]>>| b.get(index as usize).filter(|d| d[12] & 0xFF_FFFF == id).copied();
            let (back, d) = builds.iter().enumerate().find_map(|(i, b)| at(b).map(|d| (i, d)))?;
            Some(Found {
                top,
                back,
                with_id: builds.iter().filter(|b| at(*b).is_some()).count(),
                alike: builds.iter().filter_map(at).all(|other| other == d),
                kept: builds.len(),
                index,
                bound: Some(top) == bound,
                d,
            })
        })
    })
}

/// A query hit's triangle (sample record `w`) read from title memory, placed by its geometry's
/// Transform3x4 and by the found instance's transform, and the sample's ray intersected with
/// it on the CPU in double precision, beside the query's t and face. Title memory now is not
/// necessarily what the build read (a structure may have been rebuilt since, or its buffers
/// reused); the bottom level's geometries are those of its last build.
#[cfg(feature = "diagnostics")]
fn check(found: &Found, w: &[u32]) -> String {
    let f = |i: usize| f64::from(f32::from_bits(w[i]));
    let (geometry, primitive) = (w[11], w[12]);
    let bottom = u64::from(found.d[14]) | u64::from(found.d[15]) << 32;
    let source = with(&MADE, |m| m.get(&bottom).map(|m| m.geometries.get(geometry as usize).map(|g| g.source)));
    let source = match source {
        None => return format!("triangle: no host structure is known at the bottom level's address {bottom:#x}"),
        Some(None) => return format!("triangle: geometry {geometry} is not among the bottom level's"),
        Some(Some(s)) => s,
    };
    let (indices, v) = match triangle(&source, primitive) {
        Ok(t) => t,
        Err(e) => return format!("triangle (geometry {geometry} primitive {primitive}): {e}"),
    };
    let instance: [f64; 12] = std::array::from_fn(|i| f64::from(f32::from_bits(found.d[i])));
    let world = v.map(|p| apply(&instance, p));
    let (o, d, t_min, t_max) = ([f(0), f(1), f(2)], [f(3), f(4), f(5)], f(6), f(7));
    let cpu = match intersect(o, d, world) {
        None => "no intersection".to_owned(),
        Some((t, b1, b2, clockwise)) => {
            // D3D12 decides the face in object space: an instance transform that mirrors does
            // not turn it round; the instance flag TRIANGLE_FRONT_COUNTERCLOCKWISE (0x2) does.
            let front = clockwise ^ (det3(&instance) < 0.0) ^ (found.d[13] >> 24 & 2 != 0);
            format!(
                "t {t:.6}{} (barycentrics {b1:.4}, {b2:.4}) {} face",
                if t < t_min || t > t_max { ", outside t min..t max" } else { "" },
                if front { "front" } else { "back" }
            )
        }
    };
    let p = |p: [f64; 3]| format!("({:.4}, {:.4}, {:.4})", p[0], p[1], p[2]);
    format!(
        "triangle (geometry {geometry} primitive {primitive}, indices {} {} {}; world-space vertices from title memory \
         as it holds them now) {} {} {}; CPU: {cpu}; query: t {} {} face",
        indices[0],
        indices[1],
        indices[2],
        p(world[0]),
        p(world[1]),
        p(world[2]),
        f32::from_bits(w[8]),
        if w[13] != 0 { "front" } else { "back" },
    )
}

/// Reads a `T` of title memory for the report, with no count of a read inside a buffer the
/// card owns: the count is of the layer's reads, and this one is the report's.
#[cfg(feature = "diagnostics")]
fn peek<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_title(at as *const u8, bytes).then_some(v)
}

/// Triangle `p` of a geometry from title memory: its three indices and its vertices in the
/// bottom level's space (the geometry's Transform3x4 applied), or what failed.
#[cfg(feature = "diagnostics")]
fn triangle(s: &Source, p: u32) -> Result<([u32; 3], [[f64; 3]; 3]), String> {
    let triangles = if s.index_format == 0 { s.vertices / 3 } else { s.indices / 3 };
    if p >= triangles {
        return Err(format!("primitive {p} is past the geometry's {triangles} triangles"));
    }
    let unreadable = |at: u64| format!("indices at {at:#x} not readable");
    let i: [u32; 3] = match s.index_format {
        0 => [3 * p, 3 * p + 1, 3 * p + 2],
        57 => {
            let at = s.indices_at + 6 * u64::from(p);
            peek::<[u16; 3]>(at).ok_or_else(|| unreadable(at))?.map(u32::from)
        }
        42 => {
            let at = s.indices_at + 12 * u64::from(p);
            peek::<[u32; 3]>(at).ok_or_else(|| unreadable(at))?
        }
        53 => packed(s, p)?,
        other => return Err(format!("index format {other} not decoded")),
    };
    if component(s.vertex_format).is_none() {
        return Err(format!("vertex format {} not decoded", s.vertex_format));
    }
    // Format 16: its header, before the vertices ([`POSITIONS`]).
    let header = if s.vertex_format == 16 {
        let at = s.vertices_at.saturating_sub(HEADER);
        Some(peek::<[u32; 8]>(at).ok_or_else(|| format!("the format 16 header at {at:#x} not readable"))?)
    } else {
        None
    };
    let mut v = [[0.0; 3]; 3];
    for (c, &x) in i.iter().enumerate() {
        if x >= s.vertices {
            return Err(format!("indices {i:?}: {x} is past the geometry's {} vertices", s.vertices));
        }
        let at = s.vertices_at + s.stride * u64::from(x);
        let mut b = [0u8; 12];
        if at == 0 || !crate::host::read_title(at as *const u8, &mut b[..vertex_bytes(s.vertex_format) as usize]) {
            return Err(format!("indices {i:?}: vertex {x} at {at:#x} not readable"));
        }
        v[c] = match &header {
            Some(h) => {
                let d = |k: usize| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
                quantised(h, d(0), d(1))
            }
            None => position(s.vertex_format, &b)
                .ok_or_else(|| format!("vertex format {} not decoded", s.vertex_format))?,
        };
    }
    if s.transform_at != 0 {
        let t = peek::<[f32; 12]>(s.transform_at)
            .ok_or_else(|| format!("the Transform3x4 at {:#x} not readable", s.transform_at))?;
        let m = t.map(f64::from);
        v = v.map(|x| apply(&m, x));
    }
    Ok((i, v))
}

/// Triangle `p` of a packed index buffer (format 53) from title memory, decoded as [`DECODE`]
/// decodes it, with the corner swap.
#[cfg(feature = "diagnostics")]
fn packed(s: &Source, p: u32) -> Result<[u32; 3], String> {
    let ib = s.indices_at;
    let unreadable = |at: u64| format!("packed indices: {at:#x} not readable");
    let [head, words] = peek::<[u32; 2]>(ib).ok_or_else(|| unreadable(ib))?;
    if p >= words {
        return Err(format!(
            "primitive {p} is past the packed buffer's {words} triangle dwords (decoded as 0 0 0, an inactive triangle)"
        ));
    }
    let first = ib + 12 + 16 * u64::from(head & 0x1_FFFF);
    let tri_at = first + 4 * u64::from(p);
    let tri = peek::<u32>(tri_at).ok_or_else(|| unreadable(tri_at))?;
    let record_at = ib + 12 + 16 * u64::from(tri >> 21);
    let record = peek::<[u32; 2]>(record_at).ok_or_else(|| unreadable(record_at))?;
    let base = u64::from((((record[0] >> 14) & 1) << 16) | (record[1] & 0xFFFF));
    let at = first + 4 * u64::from(words);
    let mut c = [tri & 0x7F, (tri >> 7) & 0x7F, (tri >> 14) & 0x7F];
    if s.swap {
        c.swap(0, 2);
    }
    let mut i = [0u32; 3];
    for (k, corner) in c.into_iter().enumerate() {
        let a = at + 2 * (base + u64::from(corner));
        i[k] = u32::from(peek::<u16>(a).ok_or_else(|| unreadable(a))?);
    }
    Ok(i)
}

/// A vertex position of a format [`component`] takes but 16 ([`quantised`]), from its bytes: x,
/// y, z, with D3D12's third component 0 for a two-component format (a fourth is not read).
#[cfg(feature = "diagnostics")]
fn position(format: u32, b: &[u8; 12]) -> Option<[f64; 3]> {
    let u16at = |i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let float = |i: usize| f64::from(f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]));
    let float16 = |i: usize| half(u16at(i));
    let unorm16 = |i: usize| f64::from(u16at(i)) / 65535.0;
    let snorm16 = |i: usize| (f64::from(u16at(i) as i16) / 32767.0).max(-1.0);
    let unorm8 = |i: usize| f64::from(b[i]) / 255.0;
    let snorm8 = |i: usize| (f64::from(b[i] as i8) / 127.0).max(-1.0);
    let (n, c): (usize, &dyn Fn(usize) -> f64) = match format {
        6 => (3, &float),
        10 => (3, &float16),
        34 => (2, &float16),
        13 => (3, &snorm16),
        37 => (2, &snorm16),
        11 => (3, &unorm16),
        35 => (2, &unorm16),
        28 => (3, &unorm8),
        49 => (2, &unorm8),
        31 => (3, &snorm8),
        51 => (2, &snorm8),
        24 => {
            let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            return Some([0, 10, 20].map(|s| f64::from((w >> s) & 0x3FF) / 1023.0));
        }
        _ => return None,
    };
    Some(std::array::from_fn(|i| if i < n { c(i) } else { 0.0 }))
}

/// An IEEE half.
#[cfg(feature = "diagnostics")]
fn half(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1F);
    let mantissa = f64::from(h & 0x3FF);
    sign * match exponent {
        0 => mantissa * 2f64.powi(-24),
        31 if mantissa == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f64.powi(e - 15),
    }
}

/// A 3x4 row-major affine transform applied to `p`.
#[cfg(feature = "diagnostics")]
fn apply(m: &[f64; 12], p: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3])
}

/// The determinant of a 3x4 transform's 3x3 part.
#[cfg(feature = "diagnostics")]
fn det3(m: &[f64; 12]) -> f64 {
    dot([m[0], m[1], m[2]], cross([m[4], m[5], m[6]], [m[8], m[9], m[10]]))
}

#[cfg(feature = "diagnostics")]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(feature = "diagnostics")]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(feature = "diagnostics")]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The ray `o + t d` against triangle `v` (Moller-Trumbore): t, the barycentrics of vertices
/// 1 and 2, and whether the corners run clockwise seen along the ray (D3D12's front face, in
/// its left-handed space, before the instance's flags); `None` where the ray's line passes
/// outside the triangle or along its plane.
#[cfg(feature = "diagnostics")]
fn intersect(o: [f64; 3], d: [f64; 3], v: [[f64; 3]; 3]) -> Option<(f64, f64, f64, bool)> {
    let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det == 0.0 {
        return None;
    }
    let s = sub(o, v[0]);
    let b1 = dot(s, p) / det;
    let q = cross(s, e1);
    let b2 = dot(d, q) / det;
    if !(0.0..=1.0).contains(&b1) || b2 < 0.0 || b1 + b2 > 1.0 {
        return None;
    }
    // det = -d . (e1 x e2): positive when the corners run clockwise seen along d.
    Some((dot(e2, q) / det, b1, b2, det > 0.0))
}

// ---- the report ----

/// The positions' line of the report: the pool, the copies and arrays in
/// it, what was written, and what a replacement that reads positions counted
/// ([`POSITION_COUNTS_AT`], `delta` the counts buffer's dwords since the last report).
#[cfg(feature = "diagnostics")]
fn positions_report(frames: f64, delta: &[u32]) {
    let x: Vec<u64> = POS.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let per = |i: usize| x[i] as f64 / frames;
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let Some((size, used, most, copies, copy_bytes, triangles, arrays, array_bytes)) = ranges()
        .as_ref()
        .map(|p| (p.size, p.used, p.most, p.copies, p.copy_bytes, p.triangles, p.arrays, p.array_bytes))
    else {
        return;
    };
    let d = |i: u32| delta.get((POSITION_COUNTS_AT + i) as usize).copied().unwrap_or(0);
    let blocks: Vec<String> = ["site 1", "sites 2 and 5", "site 3", "sites 4 and 6"]
        .iter()
        .enumerate()
        .map(|(b, name)| {
            let b = 3 * b as u32;
            format!(
                "{name}: lanes {:.0}, with positions {:.0}, normals of length 0 {:.0}",
                f64::from(d(b)) / frames,
                f64::from(d(b + 1)) / frames,
                f64::from(d(b + 2)) / frames
            )
        })
        .collect();
    tracing::debug!(
        "  host ray tracing, vertex positions: pool {:.0} MB, {:.1} MB in use, at most {:.1} \
         MB; copies alive {copies} ({:.1} MB, {triangles} triangles), instance arrays alive {arrays} ({:.2} MB); per \
         frame: copies written {:.2} (in their own range again {:.2}) with {:.0} triangles, copies of a copy {:.2}, \
         copies refused (no room) {:.2}, instance arrays written {:.2}, arrays refused (no room: no host top level) \
         {:.2}, arrays made anew at another place for a top level that had one {:.2} (must be 0); instances whose bottom level has a copy {:.1}, whose bottom level has a host structure without one \
         {:.1}; read by replacements, lanes per frame: {}; at the facing test {:.0}, passing it {:.0}",
        mb(size),
        mb(used),
        mb(most),
        mb(copy_bytes),
        mb(array_bytes),
        per(X_WRITTEN),
        per(X_IN_PLACE),
        per(X_TRIANGLES),
        per(X_COPIED),
        per(X_REFUSED),
        per(X_ARRAYS),
        per(X_ARRAYS_REFUSED),
        per(X_ARRAYS_MOVED),
        per(X_WITH),
        per(X_WITHOUT),
        blocks.join("; "),
        f64::from(d(12)) / frames,
        f64::from(d(13)) / frames,
    );
}

/// Counter values at the last report: the sites' cells, instance misses.
#[cfg(feature = "diagnostics")]
static LAST: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// The title's failed allocations of structure memory at the last report.
#[cfg(feature = "diagnostics")]
static FAILURES_SEEN: AtomicU64 = AtomicU64::new(0);

/// The report's lines (diagnostics): what the hooks built, refused and bound, and the counts
/// of the sites with a candidate body.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let reporting = REPORTING.lock().unwrap_or_else(|e| e.into_inner());
    let c: Vec<u64> = C.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    for (reported, &i) in REPORTED.iter().zip(&DRIVING) {
        reported.fetch_add(c[i], Ordering::Relaxed);
    }
    drop(reporting);
    let pc: Vec<Vec<u64>> = P.iter().map(|p| p.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect()).collect();
    let declared = std::mem::take(&mut *DECLARED.lock().unwrap_or_else(|e| e.into_inner()));
    let per = |i: usize| c[i] as f64 / frames;
    let tier = TIER.load(Ordering::Relaxed);
    let Some(ready) = made() else {
        tracing::debug!(
            "  host ray tracing: not running (builder hooked {}, tier {}.{}); prebuilds answered 0 per frame {:.2}",
            crate::bvh::hooked(),
            tier / 10,
            tier % 10,
            per(C_PREBUILD_NO_HOST),
        );
        return;
    };
    let (alive, bytes, tops) = map_read().as_ref().map_or((0, 0, 0), |m| {
        (m.len(), m.values().map(|s| s.size).sum::<u64>(), m.values().filter(|s| s.top).count())
    });
    let refused: Vec<String> = Refusal::ALL
        .iter()
        .enumerate()
        .filter(|(i, _)| c[C_REFUSED + i] > 0)
        .map(|(i, r)| format!("{} {:.2}", r.name(), per(C_REFUSED + i)))
        .collect();
    // SAFETY: the counts buffer's mapping, COUNTS_DWORDS dwords; shaders add to it while it
    // is read (a count may be one behind).
    let now: Vec<u32> = unsafe {
        std::slice::from_raw_parts(ready.counts_data as *const u32, COUNTS_DWORDS as usize).to_vec()
    };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.len() != now.len() {
        *last = vec![0; now.len()];
    }
    let delta: Vec<u32> = now.iter().zip(last.iter()).map(|(n, l)| n.wrapping_sub(*l)).collect();
    *last = now;
    let misses = delta[larp_shader::emit::sites::RT_COUNTS as usize];
    let leaves: Vec<u64> = LEAVES[0].iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let all: Vec<u64> = LEAVES[1].iter().map(|v| v.load(Ordering::Relaxed)).collect();
    let lp = |k: usize| format!("{:.1} ({})", leaves[k] as f64 / frames, all[k]);
    tracing::debug!(
        "  host ray tracing (tier {}.{}), per frame: builds {:.2}, updates {:.2}, top-level builds \
         {:.2} (the table of the bottom levels made again {:.2} times), rehydrates {:.2}, copies {:.2}, rehydrates in the range of the structure they replace {:.2}, packed index buffers decoded {:.2}, quantised \
         (format 16) geometries decoded {:.2} with {:.0} vertices; updates without a structure (full builds) {:.2}, \
         updates given no compacted size (not compacted again, not asked) {:.2}, \
         copies without a source {:.2}; refused: {}; instances naming no host structure {:.1}; structures alive \
         {alive} ({tops} top levels), {:.1} MB; the layer's scratch (rehydrates) at most {:.1} MB a call; frees {:.2} of a structure, {:.2} \
         of other memory; no buffer {:.2}, not one of our lists {:.2}; rehydrated leaves' opaque bit against \
         their geometry's flag, per frame (since the start): structures read {}, leaves {}, opaque {}, differing \
         {} of which leaf opaque and geometry not {} and geometry opaque and leaf not {}, naming no geometry {}; \
         structures not read: unreadable {}, in a buffer the card owns {}",
        tier / 10,
        tier % 10,
        per(C_BUILDS),
        per(C_UPDATES),
        per(C_TOPS),
        TABLES.swap(0, Ordering::Relaxed) as f64 / frames,
        per(C_REHYDRATES),
        per(C_COPIES),
        per(C_IN_PLACE),
        per(C_DECODED),
        per(C_POSITIONS),
        per(C_POSITION_VERTICES),
        per(C_UPDATE_WITHOUT),
        per(C_UPDATE_UNSIZED),
        per(C_COPY_WITHOUT),
        if refused.is_empty() { "none".to_owned() } else { refused.join(", ") },
        f64::from(misses) / frames,
        bytes as f64 / (1 << 20) as f64,
        SCRATCH_MOST.load(Ordering::Relaxed) as f64 / (1 << 20) as f64,
        per(C_FREED),
        per(C_FREED_OTHER),
        per(C_NO_MEMORY),
        per(C_NO_LIST),
        lp(L_STRUCTURES),
        lp(L_LEAVES),
        lp(L_OPAQUE),
        format!(
            "{:.1} ({})",
            (leaves[L_LEAF_ONLY] + leaves[L_GEOMETRY_ONLY]) as f64 / frames,
            all[L_LEAF_ONLY] + all[L_GEOMETRY_ONLY]
        ),
        lp(L_LEAF_ONLY),
        lp(L_GEOMETRY_ONLY),
        lp(L_NO_GEOMETRY),
        lp(L_UNREADABLE),
        lp(L_TAKEN),
    );
    tracing::debug!(
        "  host ray tracing build UAV barriers, per frame: per-resource {:.2}, global {:.2}",
        NARROW_RT[NARROW_RT_NAMED].swap(0, Ordering::Relaxed) as f64 / frames,
        NARROW_RT[NARROW_RT_GLOBAL].swap(0, Ordering::Relaxed) as f64 / frames,
    );
    {
        let (leases, leased, slabs, slab_bytes, own) = slab_counts();
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        tracing::debug!(
            "  host ray tracing, prebuilt structures (rehydrated, ended with their memory): ranges held {leases} ({:.1} MB) \
             in {slabs} buffers of the layer's ({:.1} MB; of them {own} of one structure); per frame: buffers made \
             {:.2}, released {:.2}; structures ended with their memory {:.2} (of them in no such buffer {:.2}); \
             rehydrates at an address where a structure stands {:.2}; instances of top-level builds naming a \
             structure ended with its memory {:.2} (must be 0)",
            mb(leased),
            mb(slab_bytes),
            per(C_SLABS_MADE),
            per(C_SLABS_RELEASED),
            per(C_ENDED_WITH_MEMORY),
            per(C_ENDED_UNLEASED),
            per(C_REHYDRATE_OVER),
            per(C_NAMED_ENDED),
        );
    }
    {
        let t: [u64; 3] = std::array::from_fn(|i| TRANSFORM_CHECK[i].swap(0, Ordering::Relaxed));
        let check = format!(
            "checked at the list's submission: the same as at the call {:.1}, changed since the call {:.1} (must be \
             0), not readable {:.1}",
            t[T_SAME] as f64 / frames,
            t[T_CHANGED] as f64 / frames,
            t[T_UNREADABLE] as f64 / frames
        );
        tracing::debug!(
            "  host ray tracing, geometry transforms per frame: {:.1} put in the lists' upload memory as the title's \
             bytes at its build and rehydrate calls ({:.1} KB); {check}",
            per(C_TRANSFORMS),
            per(C_TRANSFORMS) * 48.0 / 1024.0,
        );
    }
    let [host_slots, empty_slots, retired, run, unready, dispatches, none_shown] = heap_counts();
    tracing::debug!(
        "  host ray tracing: structures in view-heap slots (since the start): slots showing a host top level \
         {host_slots}, the empty one {empty_slots}; made while the host side was not ready {unready}; remakes after \
         a build retired {retired}, run {run}; dispatches of programs that pick structures from the heap \
         {dispatches}, with no slot showing one {none_shown}"
    );
    {
        let mut unbuilt = std::mem::take(&mut *UNBUILT.lock().unwrap_or_else(|e| e.into_inner()));
        unbuilt.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let walks = {
            let text: Vec<String> = unbuilt.iter().map(|u| format!("{} {:.2}", u.0, u.1 as f64 / frames)).collect();
            if text.is_empty() { "none".to_owned() } else { text.join(", ") }
        };
        let mb = |i: usize| c[i] as f64 / (1 << 20) as f64;
        tracing::debug!(
            "  host ray tracing, the title's calls per frame: builds {:.2}, rehydrates {:.2}, copies {:.2}; \
             compaction copies {:.2} \
             ({:.2} MB compacted to {:.2} MB over these frames), compaction copies made as clones: source without \
             ALLOW_COMPACTION {:.2}, its compacted size not read back yet {:.2}; updates of a structure whose update \
             before left another compacted size than its build's {:.2} (taken to be 0); copies of another mode {:.2}; the \
             title's asks for a compacted size {:.2}, given (copied into its readback) {:.2}, not given: structure \
             without ALLOW_COMPACTION {:.2}, no post-build buffer {:.2}, destination with no copy the title reads \
             {:.2}, the rest (no host structure built) {:.2}; asks of another type {:.2}; builds with \
             ALLOW_COMPACTION {:.2}; \
             dispatches of programs that walk the console's structures, which nothing builds: {}",
            per(C_CALL_BUILDS),
            per(C_CALL_REHYDRATES),
            per(C_CALL_COPIES),
            per(C_COMPACTED),
            mb(C_COMPACTED_FROM),
            mb(C_COMPACTED_TO),
            per(C_COMPACT_UNFLAGGED),
            per(C_COMPACT_UNREAD),
            per(C_UPDATE_RESIZED),
            per(C_COPY_OTHER_MODE),
            per(C_POST_ASKED),
            per(C_POST_GIVEN),
            per(C_POST_UNFLAGGED),
            per(C_POST_NO_BUFFER),
            per(C_POST_NO_COPY),
            c[C_POST_ASKED]
                .saturating_sub(c[C_POST_GIVEN] + c[C_POST_UNFLAGGED] + c[C_POST_NO_BUFFER] + c[C_POST_NO_COPY])
                as f64
                / frames,
            per(C_POST_OTHER_TYPE),
            per(C_POST_COMPACTABLE),
            walks,
        );
    }
    {
        let zero: Vec<String> = Refusal::ALL
            .iter()
            .enumerate()
            .filter(|(i, _)| c[C_PREBUILD_ZERO + i] > 0)
            .map(|(i, r)| format!("{} {:.2}", r.name(), per(C_PREBUILD_ZERO + i)))
            .collect();
        tracing::debug!(
            "  host ray tracing, the title's prebuilds per frame: answered with the host's sizes, bottom levels \
             {:.2}, top levels {:.2}; answered 0 (the title allocates and builds nothing): {}; without host ray \
             tracing {:.2}; with a stream description {:.2}",
            per(C_PREBUILD_BOTTOM),
            per(C_PREBUILD_TOP),
            if zero.is_empty() { "none".to_owned() } else { zero.join(", ") },
            per(C_PREBUILD_NO_HOST),
            per(C_PREBUILD_STREAM),
        );
    }
    {
        let (arena, arena_bytes, other, other_bytes) = block_counts();
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let failed = crate::bvh::alloc_failures();
        let failed_delta = failed.map(|n| n.saturating_sub(FAILURES_SEEN.swap(n, Ordering::Relaxed)));
        tracing::debug!(
            "  host ray tracing, the title's structure memory (host buffers named by their card address): blocks \
             alive, the arena's {arena} ({:.1} MB), the others' (top levels, cube, quad) {other} ({:.1} MB); per \
             frame: blocks made {:.2}, released {:.2}, made by the title's function for want of a buffer {:.2}; \
             builds and copies refused: the host's size larger than the range the title gave {:.2} (must be 0), at an \
             address in no range the title handed out {:.2}; frees of an address neither a range of the arena nor \
             a block {:.2}; structure buffers kept aside for meeting streamed memory's range {:.2}, met it when it \
             was reserved {} (must be 0); the title's failed allocations {}; builds refused for their scratch in \
             the title's buffer: none named {:.2}, not memory the card owns {:.2}, smaller than the host's need \
             {:.2}, a host address not on 256 bytes {:.2} (all must be 0)",
            mb(arena_bytes),
            mb(other_bytes),
            per(C_BLOCKS_MADE),
            per(C_BLOCKS_RELEASED),
            per(C_BLOCKS_TITLE),
            per(C_LARGER),
            per(C_UNPLACED),
            per(C_FREED_NEITHER),
            per(C_ASIDE),
            MET_AT_OPEN.load(Ordering::Relaxed),
            match (failed, failed_delta) {
                (Some(n), Some(d)) => format!("{:.2} per frame ({n} since the start)", d as f64 / frames),
                _ => "not known for this build".to_owned(),
            },
            per(C_SCRATCH_NONE),
            per(C_SCRATCH_NOT_OWNED),
            per(C_SCRATCH_SHORT),
            per(C_SCRATCH_UNALIGNED),
        );
    }
    for (class, what) in [(Class::Positions, "the positions' pool"), (Class::Structures, "blocks of the title's structure memory")] {
        let n = crate::sparse::counts(class);
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        tracing::debug!(
            "  host ray tracing, {what} as reserved buffers mapped where they are used (tiled resources tier {}): \
             reserved buffers alive {} ({:.1} MB reserved, {:.1} MB with memory, {} chunks mapped); per frame: \
             chunks mapped {:.2}, unmapped {:.2}; since the start: spans refused for want of heap memory {} (must \
             be 0), buffers made whole in place of reserved ones {}",
            n.tier,
            n.buffers,
            mb(n.reserved),
            mb(n.held),
            n.mapped,
            n.maps as f64 / frames,
            n.unmaps as f64 / frames,
            n.refused,
            n.whole,
        );
    }
    positions_report(frames, &delta);
    {
        let mut m = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
        let said = m.1;
        if m.0.len() > said {
            tracing::debug!(
                "  host ray tracing, rehydrated structures whose leaves' opaque bit differs from their geometry's \
                 flag (the first {MISMATCHED_KEPT}):\n{}",
                m.0[said..].join("\n")
            );
            m.1 = m.0.len();
        }
    }
    // Per program: its bindings, then each site's agreement.
    let mut programs = Vec::new();
    let mut examples: Vec<String> = Vec::new();
    for (k, n) in pc.iter().enumerate() {
        let Some(hash) = crate::pipeline::sites::program_hash(k) else { break };
        let mut sites = Vec::new();
        for s in 0..crate::pipeline::sites::sites_listed() {
            let Some((h, site, of, entry)) = crate::pipeline::sites::counter_site(s) else { break };
            if h != hash {
                continue;
            }
            // Numbered from 1, as the design numbers them, with the entry offset.
            let label = format!("site {} of {of} (E {entry:#x})", site + 1);
            let cell = |i: usize| delta.get(4 * s + i).copied().unwrap_or(0);
            // (a site without a candidate body counts nothing)
            if !crate::pipeline::sites::has_body(s) {
                continue;
            }
            // The structure slot the site's view is bound at (`structure` keys by it).
            let view = crate::pipeline::sites::view_slot(s as u32).unwrap_or(0) as usize;
            // (lanes traced, candidates, commits, committed hits)
            let lanes = cell(0);
            if lanes == 0 {
                continue;
            }
            let per = |i: usize| f64::from(cell(i)) / f64::from(lanes);
            sites.push(format!(
                "{label} (candidate body): {lanes} lanes traced, {} candidates ({:.2} per lane), {} commits ({:.2} per lane), committed hits {:.2}%",
                cell(1),
                per(1),
                cell(2),
                per(2),
                100.0 * per(3)
            ));
            examples.extend(samples(ready.counts_data as *mut u32, k, hash, s, view, &label));
        }
        if n.iter().all(|&v| v == 0) && sites.is_empty() {
            continue;
        }
        let per = |i: usize| n[i] as f64 / frames;
        programs.push(format!(
            "{hash:016x}: structure views bound to a host top level {:.2}, to the empty one {:.2}, dispatches \
             dropped before the host side was ready {:.2}, bound with its walks {:.2}; sites with a candidate \
             body (lanes over these frames): {}",
            per(P_BOUND_HOST),
            per(P_BOUND_EMPTY),
            per(P_DROPPED),
            per(P_WALKS_BOUND),
            if sites.is_empty() { "none".to_owned() } else { sites.join("; ") }
        ));
    }
    for (hash, n) in &declared {
        let per = |i: usize| n[i] as f64 / frames;
        programs.push(format!(
            "{hash}: (a replacement with declared structure views) structure views bound to a host top level \
             {:.2}, to the empty one {:.2}, dispatches dropped before the host side was ready {:.2}",
            per(P_BOUND_HOST),
            per(P_BOUND_EMPTY),
            per(P_DROPPED),
        ));
    }
    tracing::debug!(
        "  host ray tracing, query programs per frame: {}",
        if programs.is_empty() { "none".to_owned() } else { programs.join(" | ") }
    );
    if !examples.is_empty() {
        tracing::debug!("  host ray tracing, committed hits' samples (lanes since the last report):\n{}", examples.join("\n"));
    }
}

#[cfg(test)]
mod narrow_rt_barrier_tests {
    use super::{NARROW_RT_CAP, unique_within_cap};

    #[test]
    fn unique_within_cap_keeps_the_first_of_each_repeated_resource() {
        assert_eq!(unique_within_cap([7, 3, 7, 9, 3, 9, 7], NARROW_RT_CAP), Some(vec![0, 1, 3]));
    }

    #[test]
    fn unique_within_cap_takes_exactly_the_cap_and_refuses_one_more() {
        let at_cap: Vec<usize> = (0..NARROW_RT_CAP).flat_map(|k| [k, k]).collect();
        let picked = unique_within_cap(at_cap.iter().copied(), NARROW_RT_CAP).expect("cap unique fits");
        assert_eq!(picked, (0..NARROW_RT_CAP).map(|k| 2 * k).collect::<Vec<_>>());
        assert_eq!(unique_within_cap(0..=NARROW_RT_CAP, NARROW_RT_CAP), None);
    }

    #[test]
    fn unique_within_cap_of_nothing_asks_for_the_global_barrier() {
        assert_eq!(unique_within_cap(std::iter::empty(), NARROW_RT_CAP), None);
    }
}

#[cfg(test)]
mod live_parts_tests {
    #[test]
    fn runs_matches_linear_first_fit_for_one_million_operations() {
        use super::{BTreeMap, Runs};

        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let capacity = 32_768;
        let mut fast = Runs::new(capacity);
        let mut slow = BTreeMap::from([(0, capacity)]);
        let mut live = Vec::new();
        let mut peak_gaps = 0;
        let mut refused = 0;
        for operation in 0..1_000_000 {
            if !live.is_empty() && random() % 100 < 48 {
                let index = random() as usize % live.len();
                let (at, len) = live.swap_remove(index);
                fast.give(at, len);
                // Independent reference coalesces by walking neighboring
                // entries of the map after inserting the returned allocation.
                assert_eq!(slow.insert(at, len), None);
                let mut from = at;
                if let Some((&left, &size)) = slow.range(..at).next_back()
                    && left + size == at
                {
                    slow.remove(&at);
                    slow.insert(left, size + len);
                    from = left;
                }
                if let Some(right) = slow.remove(&(at + len)) {
                    *slow.get_mut(&from).unwrap() += right;
                }
            } else {
                let len = 1 + random() % if operation % 11 == 0 { 2048 } else { 128 };
                let first = slow.iter().find(|&(_, &available)| available >= len).map(|(&at, &available)| (at, available));
                let expected = first.map(|(at, available)| {
                    slow.remove(&at);
                    if available > len {
                        slow.insert(at + len, available - len);
                    }
                    at
                });
                assert_eq!(fast.take(len), expected, "allocation at operation {operation} for {len} bytes");
                if let Some(at) = expected {
                    live.push((at, len));
                } else {
                    refused += 1;
                }
            }
            peak_gaps = peak_gaps.max(slow.len());
            if operation % 257 == 0 {
                assert_eq!(fast.free, slow, "free runs at operation {operation}");
            }
        }
        assert_eq!(fast.free, slow);
        assert!(peak_gaps > 100 && refused > 1000);
    }

    #[test]
    fn runs_rewinds_to_start_of_coalesced_gap() {
        let mut runs = super::Runs::new(1000);
        for (at, size) in [(0, 8), (8, 16), (24, 12), (36, 16)] {
            assert_eq!(runs.take(size), Some(at));
        }
        runs.give(0, 8);
        runs.give(24, 12);
        assert_eq!(runs.take(32), Some(52));
        assert_eq!((runs.resume, runs.prefix_max), (52, 12));
        runs.give(8, 16);
        assert_eq!(runs.resume, 0);
        assert_eq!(runs.take(32), Some(0));
    }

    #[test]
    fn oversized_spares_enforce_both_bytes_and_count() {
        use super::{OVERSIZED_SPARE_BYTES, oversized_spare_fits};

        let mib = 1 << 20;
        let mut kept = Vec::new();
        for len in [20 * mib, 10 * mib, 3 * mib, 2 * mib, mib, 33 * mib] {
            if oversized_spare_fits(kept.iter().copied(), 4, len) {
                kept.push(len);
            }
        }
        assert_eq!(kept, [20 * mib, 10 * mib, 2 * mib]);
        assert_eq!(kept.iter().sum::<u64>(), OVERSIZED_SPARE_BYTES);
        assert!(!oversized_spare_fits([mib; 4].into_iter(), 4, mib));
        assert!(!oversized_spare_fits([].into_iter(), 4, OVERSIZED_SPARE_BYTES + 1));
        assert!(!oversized_spare_fits([].into_iter(), 0, mib));
    }

    #[test]
    fn obsolete_live_bucket_drops_cache_ownership_but_keeps_reader_holds() {
        use super::{Arc, BTreeMap, ChunkHolds, DirtyBuckets, LiveChunk, remove_obsolete_live_chunks};

        let chunk = || Arc::new(LiveChunk {
            table: Vec::new(),
            offsets: Vec::new(),
            holds: Arc::new(ChunkHolds { buffers: Vec::new(), leases: Vec::new(), spans: Vec::new() }),
            ranges: None,
        });
        let mut buckets = BTreeMap::from([(1, chunk()), (2, chunk())]);
        let reader = buckets[&1].holds.clone();
        let weak = Arc::downgrade(&reader);
        let dirty = DirtyBuckets { full_rebuild: false, buckets: Some([1].into_iter().collect()) };
        let retired = remove_obsolete_live_chunks(&mut buckets, &dirty);
        assert_eq!(buckets.keys().copied().collect::<Vec<_>>(), [2]);
        assert_eq!(retired.len(), 1);
        assert_eq!(dirty.buckets.as_ref().unwrap().len(), 1);
        assert_eq!(weak.strong_count(), 2);
        drop(reader);
        assert_eq!(weak.strong_count(), 1);
        drop(retired);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    #[ignore = "requires a D3D12 adapter"]
    fn destroyed_heap_detaches_shown_without_touching_live_handle() {
        use super::{Arc, Holds, Shown, Slots, host};

        let device = host().expect("D3D12 host");
        let (resource, _) = device.upload_buffer(crate::hostmem::Pool::RayTracing, 4096).expect("buffer");
        let shown = |gpu| Shown {
            generation: 1,
            resource: resource.clone(),
            gpu,
            span: None,
            holds: Some(Arc::new(Holds {
                buffers: Vec::new(), leases: Vec::new(), spans: Vec::new(), chunk_holds: Vec::new(),
            })),
        };
        let mut slots = Slots::default();
        let dead = shown(10);
        let reader = dead.holds.clone().unwrap();
        let dead_holds = Arc::downgrade(&reader);
        slots.register_handle(1, 21, 31, Some(dead));
        slots.register_handle(2, 22, 32, Some(shown(11)));
        let retired = slots.detach_heap(1);
        assert_eq!(slots.by_handle[&22].2.as_ref().unwrap().gpu, 11);
        assert!(!slots.by_handle.contains_key(&21));
        assert_eq!(retired.len(), 1);
        drop(retired);
        assert_eq!(dead_holds.strong_count(), 1);
        drop(reader);
        assert!(dead_holds.upgrade().is_none());
    }

    use super::live_parts;

    #[test]
    fn live_parts_keeps_entry_arrays_aligned_and_filters_optional_holds() {
        let buffers = [1u8, 2, 3, 4];
        let leases = [10u8];
        let spans = [20u8];
        let ranges = [30u8, 40];
        let items = [
            (
                true,
                0x01,
                0x101,
                99,
                &buffers[0],
                Some(&leases[0]),
                Some(&spans[0]),
                Some(&ranges[0]),
            ),
            (false, 0x10, 0x110, 1, &buffers[1], None, None, None),
            (
                false,
                0x20,
                0x220,
                2,
                &buffers[2],
                Some(&leases[0]),
                None,
                Some(&ranges[0]),
            ),
            (
                false,
                0x30,
                0x330,
                3,
                &buffers[3],
                None,
                Some(&spans[0]),
                Some(&ranges[1]),
            ),
        ];
        let (table, offsets, buffers, leases, spans, ranges) = live_parts(items, 3, |r| usize::from(*r));
        assert_eq!(table, [0x10, 0x110, 0x20, 0x220, 0x30, 0x330]);
        assert_eq!(offsets, [1, 2, 3]);
        assert_eq!(buffers, [2, 3, 4]);
        assert_eq!(leases, [10]);
        assert_eq!(spans, [20]);
        assert_eq!(ranges, [30, 40]);
    }

    #[test]
    fn live_parts_holds_shared_slab_once_without_dropping_ranges() {
        let slab = 7u8;
        let ranges = [10u8, 20];
        let items = [
            (false, 0x10, 0x110, 1, &slab, None::<&u8>, None::<&u8>, Some(&ranges[0])),
            (false, 0x20, 0x220, 2, &slab, None, None, Some(&ranges[1])),
        ];
        let (table, offsets, buffers, _, _, ranges) = live_parts(items, 2, |r| usize::from(*r));
        assert_eq!(table, [0x10, 0x110, 0x20, 0x220]);
        assert_eq!(offsets, [1, 2]);
        assert_eq!(buffers, [7]);
        assert_eq!(ranges, [10, 20]);
    }

    #[test]
    fn updates_of_compacted_structures_write_no_compacted_size() {
        use super::{ALLOW_COMPACTION, takes_size};
        const ALLOW_UPDATE: u32 = 0x1;
        let flags = ALLOW_UPDATE | ALLOW_COMPACTION;
        // A full build, and an update of a structure that may still be compacted: sized.
        assert!(takes_size(flags, None, false));
        assert!(takes_size(flags | 0x20, Some(true), false));
        // An update of a compacted structure: no size, unless the title asks for one.
        assert!(!takes_size(flags | 0x20, Some(false), false));
        assert!(takes_size(flags | 0x20, Some(false), true));
        // Never without ALLOW_COMPACTION.
        assert!(!takes_size(ALLOW_UPDATE, None, true));
    }

    #[test]
    fn unspanned_full_builds_are_bounded_by_the_title_range() {
        use super::build_room;
        assert_eq!(build_room(Some(4096), Some(8192)), Some(4096));
        assert_eq!(build_room(Some(4096), None), Some(4096));
        assert_eq!(build_room(None, Some(42_112)), Some(42_112));
        assert_eq!(build_room(None, Some(0)), Some(0));
        assert_eq!(build_room(None, None), None);
    }

    #[test]
    fn triangles_shader_hoists_transform_loads_and_compiles() {
        use super::{TRIANGLES, TRIANGLES_F32_I16_NOTF, compile_compute_blob};

        let loop_pos = TRIANGLES.find("for (uint base_t = gid.x * 128u;").expect("triangle loop present");
        let (before_loop, in_loop) = TRIANGLES.split_at(loop_pos);
        assert!(before_loop.contains("if (transform != 0u && gid.x * 128u < triangles)"));
        assert!(before_loop.contains("groupshared uint gs[128u * 9u];"));
        assert_eq!(before_loop.matches("tf.Load4(").count(), 3);
        assert_eq!(in_loop.matches("tf.Load4(").count(), 0);
        assert!(in_loop.contains("outb.Store4("));

        // Compile both built-in cs_5_1 shaders via D3DCompile (-O3) to verify syntax and
        // register bindings without needing a GPU device.
        for (name, src) in [("TRIANGLES", TRIANGLES), ("TRIANGLES_F32_I16_NOTF", TRIANGLES_F32_I16_NOTF)] {
            let blob = compile_compute_blob(name, src).unwrap_or_else(|| panic!("{name} shader failed to compile"));
            // SAFETY: valid COM blob returned by D3DCompile.
            assert!(unsafe { blob.GetBufferSize() } > 0, "{name} blob empty");
        }
    }

    #[test]
    fn position_copies_read_their_writable_pool_one_dword_at_a_time() {
        use super::{COPY, compile_compute_blob};

        assert!(COPY.contains("RWByteAddressBuffer pool"));
        for vector_load in ["pool.Load2(", "pool.Load3(", "pool.Load4("] {
            assert!(!COPY.contains(vector_load), "{vector_load}");
        }
        assert_eq!(COPY.matches("pool.Load(").count(), 4);
        for offset in ["pool.Load(from)", "pool.Load(from + 4u)", "pool.Load(from + 8u)", "pool.Load(from + 12u)"] {
            assert_eq!(COPY.matches(offset).count(), 1, "{offset}");
        }
        assert!(compile_compute_blob("COPY", COPY).is_some());
    }

    #[test]
    fn scratch_ranges_follow_address_order_and_ignore_duplicate_starts() {
        use super::{ordered_scratch_addresses, scratch_range};
        let inputs = [0x5000, 0x1000, 0, 0x1100, 0x1000];
        let sorted = ordered_scratch_addresses(&inputs);
        assert_eq!(scratch_range(&sorted, 0x1000, 0x1000), 0x100);
        assert_eq!(scratch_range(&sorted, 0x1100, 0x200), 0x200);
        assert_eq!(scratch_range(&sorted, 0x5000, 0x800), 0x800);
        assert_eq!(inputs[0], 0x5000);
        assert!(matches!(ordered_scratch_addresses(&sorted), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn position_views_rebind_only_when_their_gpu_address_changes() {
        use super::changed_position_views;
        let mut previous = None;
        assert_eq!(changed_position_views(&mut previous, [0, 2, 3, 4]), [true; 4]);
        assert_eq!(changed_position_views(&mut previous, [0, 2, 3, 4]), [false; 4]);
        assert_eq!(changed_position_views(&mut previous, [0, 5, 3, 6]), [false, true, false, true]);
        assert_eq!(changed_position_views(&mut previous, [0, 5, 3, 6]), [false; 4]);
    }

    #[test]
    fn instance_dispatches_bind_once_and_wait_for_prior_work_or_a_reused_array() {
        use super::{InstanceBatch, InstanceWait};
        let mut instances = InstanceBatch::default();
        assert_eq!(instances.push(0x1000, false), (true, InstanceWait::PriorWork));
        assert_eq!(instances.push(0x2000, true), (false, InstanceWait::None));
        assert_eq!(instances.push(0x1000, true), (false, InstanceWait::SameArray));
        assert_eq!(instances.push(0x2000, true), (false, InstanceWait::None));
        assert_eq!(instances.push(0x2000, true), (false, InstanceWait::SameArray));

        let mut with_decodes = InstanceBatch::default();
        assert_eq!(with_decodes.push(0x1000, true), (true, InstanceWait::None));
    }

    #[test]
    fn instance_upload_reuses_only_the_same_snapshot_and_retries_failure() {
        use super::instance_table;
        use std::sync::Arc;
        let first = Arc::new(1);
        let second = Arc::new(1);
        let mut cached = None;
        assert_eq!(instance_table(&mut cached, &first, |_| Some([16, 32])), Some([16, 32]));
        assert_eq!(instance_table(&mut cached, &first, |_| panic!("already uploaded")), Some([16, 32]));
        assert_eq!(instance_table(&mut cached, &second, |_| None), None);
        assert_eq!(instance_table(&mut cached, &first, |_| panic!("failed upload did not replace it")), Some([16, 32]));
        assert_eq!(instance_table(&mut cached, &second, |_| Some([48, 64])), Some([48, 64]));
    }

    #[test]
    fn builds_share_an_end_barrier_until_result_scratch_or_level_changes() {
        use super::BuildBatch;
        let mut batch = BuildBatch::default();
        assert!(!batch.push(false, 0x1000, 0x100, 0x8000, 0x100));
        assert!(!batch.push(false, 0x1100, 0x100, 0x8100, 0x100));
        assert!(batch.push(false, 0x1200, 0x100, 0x8180, 0x100));
        assert!(!batch.push(false, 0x1000, 0x100, 0x8000, 0x100));
        assert!(batch.push(false, 0x1000, 0x100, 0x9000, 0x100));
        assert!(batch.push(true, 0x2000, 0x100, 0xA000, 0x100));
        assert!(!batch.push(true, 0x2100, 0x100, 0xA100, 0x100));
        assert!(batch.push(false, 0x3000, 0x100, 0xB000, 0x100));
    }

    #[test]
    fn lean_barriers_default_on_and_parses_off() {
        use super::parse_lean_barriers;
        assert!(parse_lean_barriers(None));
        assert!(parse_lean_barriers(Some("1")));
        assert!(parse_lean_barriers(Some("on")));
        for off in ["0", " 0 ", "off", "false", "no"] {
            assert!(!parse_lean_barriers(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn tl_refit_plan_and_defaults_behave_conservatively() {
        use super::{Refit, refit_every_from, refit_on_from, refit_plan};
        assert!(!refit_on_from(None, false));
        assert!(refit_on_from(None, true));
        assert!(refit_on_from(Some("1"), false));
        assert!(!refit_on_from(Some("0"), true));
        assert_eq!(refit_every_from(None), 8);
        assert_eq!(refit_every_from(Some("0")), 1);

        let prev = Refit { count: 10, flags: 0x5, gpu: 0x1000, updates: 0, record_id: 0 };
        assert!(refit_plan(Some(prev), Some((true, true, 0x1000)), 10, 0x5, 8));
        assert!(!refit_plan(Some(prev), Some((true, true, 0x1000)), 11, 0x5, 8));
        assert!(!refit_plan(Some(Refit { updates: 7, ..prev }), Some((true, true, 0x1000)), 10, 0x5, 8));
        assert!(!refit_plan(Some(prev), Some((false, true, 0x1000)), 10, 0x5, 8));
    }

    #[test]
    fn static_copy_range_sharing_and_in_place_reuse_guard() {
        use super::{can_reuse_range_in_place, can_share_copy_range};
        assert!(can_share_copy_range(false, false));
        assert!(!can_share_copy_range(true, false));
        assert!(!can_share_copy_range(false, true));
        assert!(!can_share_copy_range(true, true));

        assert!(can_reuse_range_in_place(true, 256, 256));
        assert!(can_reuse_range_in_place(true, 512, 256));
        assert!(!can_reuse_range_in_place(false, 512, 256));
        assert!(!can_reuse_range_in_place(true, 128, 256));

        let raw = std::sync::Arc::new(super::Range {
            at: 0,
            len: 256,
            triangles: 4,
            array: false,
            span: None,
            owners: std::sync::atomic::AtomicUsize::new(0),
        });
        let source = super::RangeOwner::new(raw);
        assert!(source.is_exclusive());
        // Keep-alive clones (Live::ranges, TLAS, HostList::hold) do NOT break exclusivity.
        let keepalive_live = source.arc();
        let keepalive_list = source.arc();
        assert_eq!(std::sync::Arc::strong_count(&keepalive_live), 3);
        assert!(source.is_exclusive());
        // Sharing with a compacted/cloned BLAS breaks exclusivity for both owners -> COW.
        let compacted = source.share();
        assert!(!source.is_exclusive());
        assert!(!compacted.is_exclusive());
        drop(source);
        assert!(compacted.is_exclusive());
        drop((keepalive_live, keepalive_list, compacted));

        let (off0, tot0) = super::live_upload_layout(0, 0);
        assert_eq!((off0, tot0), (256, 512));
        let (off1, tot1) = super::live_upload_layout(100, 50);
        assert_eq!(off1 % 256, 0);
        assert!(off1 >= 100 * 8);
        assert_eq!(tot1 % 256, 0);
        assert!(tot1 >= off1 + 50 * 4);
    }

    #[test]
    fn decoded_ibs_match_checks_all_key_fields() {
        use super::{DecodedIbKey, decoded_ibs_match};
        let k0 = DecodedIbKey { geom: 0, ib: 0x1000, indices: 96, swap: false, header: [5, 8] };
        let k1 = DecodedIbKey { geom: 1, ib: 0x2000, indices: 48, swap: true, header: [3, 4] };
        let entries = vec![(k0, 0), (k1, 256)];
        assert!(decoded_ibs_match(&entries, &[k0, k1]));
        assert!(!decoded_ibs_match(&entries, &[k0]));
        let mut diff = k1;
        diff.header = [3, 5];
        assert!(!decoded_ibs_match(&entries, &[k0, diff]));
        diff = k1;
        diff.ib = 0x3000;
        assert!(!decoded_ibs_match(&entries, &[k0, diff]));
        diff = k1;
        diff.indices = 45;
        assert!(!decoded_ibs_match(&entries, &[k0, diff]));
        diff = k1;
        diff.swap = false;
        assert!(!decoded_ibs_match(&entries, &[k0, diff]));
    }

    #[test]
    fn opt_out_flags_parse_defaults_and_disable_values() {
        use super::parse_opt_out;
        assert!(parse_opt_out(None));
        assert!(parse_opt_out(Some("1")));
        assert!(parse_opt_out(Some(" on ")));
        for off in [Some("0"), Some("off"), Some("FALSE"), Some("no")] {
            assert!(!parse_opt_out(off), "{off:?}");
        }
    }

    #[test]
    fn traversal_flags_sets_allow_data_access_on_all_blas_under_sm_6_10_only() {
        use super::{ALLOW_DATA_ACCESS, traversal_flags_with};
        const ALLOW_UPDATE: u32 = 0x1;
        const ALLOW_COMPACTION: u32 = 0x2;
        const FAST_TRACE: u32 = 0x4;
        const FAST_BUILD: u32 = 0x8;
        const PERFORM_UPDATE: u32 = 0x20;

        // SM 6.10 off: ALLOW_DATA_ACCESS never set.
        assert_eq!(traversal_flags_with(false, FAST_BUILD, true, true, false) & ALLOW_DATA_ACCESS, 0);
        assert_eq!(traversal_flags_with(false, ALLOW_UPDATE, true, true, false) & ALLOW_DATA_ACCESS, 0);
        assert_eq!(traversal_flags_with(true, FAST_TRACE, true, true, false) & ALLOW_DATA_ACCESS, 0);

        // SM 6.10 on: every BLAS (static, compacted, updatable, perform-update) gets ALLOW_DATA_ACCESS.
        assert_eq!(
            traversal_flags_with(false, FAST_BUILD, true, true, true),
            FAST_TRACE | ALLOW_DATA_ACCESS
        );
        assert_eq!(
            traversal_flags_with(false, ALLOW_COMPACTION | FAST_TRACE, true, true, true),
            ALLOW_COMPACTION | FAST_TRACE | ALLOW_DATA_ACCESS
        );
        assert_eq!(
            traversal_flags_with(false, ALLOW_UPDATE | FAST_BUILD, true, true, true),
            ALLOW_UPDATE | FAST_BUILD | ALLOW_DATA_ACCESS
        );
        assert_eq!(
            traversal_flags_with(false, ALLOW_UPDATE | PERFORM_UPDATE | FAST_BUILD, true, true, true),
            ALLOW_UPDATE | PERFORM_UPDATE | FAST_BUILD | ALLOW_DATA_ACCESS
        );
        // TLAS must NEVER receive ALLOW_DATA_ACCESS even if requested.
        assert_eq!(traversal_flags_with(true, FAST_TRACE, true, true, true), FAST_BUILD);
        assert_eq!(traversal_flags_with(true, FAST_TRACE, false, true, true), FAST_TRACE);
    }

    #[test]
    fn drain_idle_rt_spares_clears_empty_pools_cleanly() {
        let (released, bytes) = super::drain_idle_rt_spares();
        assert_eq!(released.len(), 0);
        assert_eq!(bytes, 0);
    }

    #[test]
    fn update_compatible_rejects_flag_and_geometry_mismatches() {
        use super::{
            D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_DESC_0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT,
            geom_signature, update_compatible,
        };

        let make_tri = |vcount, icount, ifmt, transform, flags| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: transform,
                    IndexFormat: ifmt,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: icount,
                    VertexCount: vcount,
                    IndexBuffer: 0,
                    VertexBuffer: Default::default(),
                },
            },
        };

        let base_geom = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let sig_base = geom_signature(false, 1, &base_geom);
        let existing = (false, true, 0x05, sig_base);

        assert!(update_compatible(existing, false, 0x25, sig_base));
        assert!(update_compatible(existing, false, 0x25, geom_signature(false, 1, &base_geom)));
        assert!(!update_compatible(existing, false, 0x29, sig_base));
        assert!(!update_compatible(existing, true, 0x25, sig_base));
        assert!(!update_compatible((false, false, 0x05, sig_base), false, 0x25, sig_base));

        let diff_vcount = [make_tri(101, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_icount = [make_tri(100, 303, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_ifmt = [make_tri(100, 300, DXGI_FORMAT_R32_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_xform = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0x1000, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_gflag = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_NONE)];
        for alt in [&diff_vcount, &diff_icount, &diff_ifmt, &diff_xform, &diff_gflag] {
            let sig = geom_signature(false, 1, alt);
            assert!(!update_compatible(existing, false, 0x25, sig));
        }

        let tlas_sig_10 = geom_signature(true, 10, &[]);
        let tlas_sig_11 = geom_signature(true, 11, &[]);
        assert!(update_compatible((true, true, 0x01, tlas_sig_10), true, 0x21, tlas_sig_10));
        assert!(!update_compatible((true, true, 0x01, tlas_sig_10), true, 0x21, tlas_sig_11));
    }

    #[test]
    fn pre_copy_uav_targets_includes_dest_and_positions_pool_without_duplicates() {
        use super::pre_copy_uav_targets;
        let (targets, len) = pre_copy_uav_targets(1u32, 2, Some(3));
        assert_eq!(&targets[..len], &[1, 2, 3]);
        let (targets, len) = pre_copy_uav_targets(1u32, 2, None);
        assert_eq!(&targets[..len], &[1, 2]);
        let (targets, len) = pre_copy_uav_targets(1u32, 1, Some(3));
        assert_eq!(&targets[..len], &[1, 3]);
        let (targets, len) = pre_copy_uav_targets(1u32, 1, None);
        assert_eq!(&targets[..len], &[1]);
    }

    #[test]
    fn block_backed_full_build_bounds_spanned_and_promoted_updates_with_checked_math() {
        use super::{check_build_bounds, checked_block_range, full_build_bounds_required};

        // Block-backed full builds (including failed updates promoted to full) always require
        // the current title range check; valid updates and non-block/slab builds keep semantics.
        assert!(full_build_bounds_required(true, false));
        assert!(!full_build_bounds_required(true, true));
        assert!(!full_build_bounds_required(false, false));
        assert!(!full_build_bounds_required(false, true));

        // Checked block range math: overflow, out-of-range, arena clamping, missing/stale.
        assert_eq!(checked_block_range(u64::MAX - 1024, 4096, u64::MAX - 512, true, 256), None);
        assert_eq!(checked_block_range(0x1000, 0x2000, 0x0800, true, 0x1000), None);
        assert_eq!(checked_block_range(0x1000, 0x2000, 0x3000, true, 0x1000), None);
        assert_eq!(checked_block_range(0x1000, 0x2000, 0x2800, true, 0x2000), Some(0x800));
        assert_eq!(checked_block_range(0x1000, 0x2000, 0x1800, true, 0), Some(0));
        assert_eq!(checked_block_range(0x1000, 0x2000, 0x1000, false, 0), Some(0x2000));
        assert_eq!(checked_block_range(0x1000, 0x2000, 0x1400, false, 0), Some(0));

        // Spanned full build clamped to min(span, title_range): exact fit passes, +1 byte fails,
        // and missing/stale allocation (title_range = 0) is refused even with a large span.
        assert_eq!(check_build_bounds(0x1_0000, 4096, Some(8192), Some(4096)), Ok(()));
        assert_eq!(check_build_bounds(0x1_0000, 4097, Some(8192), Some(4096)), Err(4096));
        assert_eq!(check_build_bounds(0x1_0000, 256, Some(8192), Some(0)), Err(0));

        // Checked destination-end arithmetic refuses u64 wrap-around even when writes <= room.
        assert_eq!(check_build_bounds(u64::MAX - 1023, 2048, Some(4096), Some(4096)), Err(4096));

        // Failed update promoted to full (larger full size vs standing span & title range).
        assert_eq!(check_build_bounds(0x2_0000, 16_384, Some(8192), Some(12_288)), Err(8192));
        assert_eq!(check_build_bounds(0x2_0000, 10_240, Some(12_288), Some(8192)), Err(8192));

        // Valid in-place update (title_range = None) and slab build (both None) preserve semantics.
        assert_eq!(check_build_bounds(0x2_0000, 4096, Some(4096), None), Ok(()));
        assert_eq!(check_build_bounds(0x2_0000, 65_536, None, None), Ok(()));
    }

    #[test]
    fn oversized_blas_update_growth_promotes_to_slab_and_bounds_slab_count() {
        use super::{
            COMPACT_STATIC_MAX_BYTES, CompactEligibility, LOW_END_SLAB, SLAB, SlabPool,
            oversized_slab_capacity, oversized_spare_cap_for, partition_pending_compactions,
            pick_oversized_spare, promote_oversized_blas_to_slab, slab_alloc_size,
            update_needs_slab,
        };

        // Existing slab-backed BLAS stays in slab even after compaction shrinks its size <= room.
        assert!(update_needs_slab(false, true, 2_489_580, 1_500_000));
        assert!(update_needs_slab(false, false, 2_489_580, 4_963_876));
        assert!(!update_needs_slab(false, true, 0, 1_500_000));
        assert!(!update_needs_slab(true, true, 2_489_580, 4_963_876));

        // Oversized BLAS update promoted to full rebuild falls back to slab when title range is valid.
        let dest = 0x2_81f5_7700;
        let room = 2_489_580;
        let writes = 4_963_876;
        assert!(promote_oversized_blas_to_slab(false, dest, writes, None, Some(room)));
        assert!(promote_oversized_blas_to_slab(false, dest, writes, Some(room), Some(room)));
        // TLAS, stale/missing title range, and u64 wrap-around remain refused.
        assert!(!promote_oversized_blas_to_slab(true, dest, writes, None, Some(room)));
        assert!(!promote_oversized_blas_to_slab(false, dest, writes, Some(room), Some(0)));
        assert!(!promote_oversized_blas_to_slab(false, u64::MAX - 1023, 2048, None, Some(4096)));
        assert!(!promote_oversized_blas_to_slab(false, dest, 1_000_000, None, Some(room)));

        // Dedicated oversized slab capacity adds bounded growth headroom only for Staging.
        let cap_4m = oversized_slab_capacity(writes, SLAB);
        assert!(cap_4m > writes && cap_4m <= 6 << 20);
        let cap_2m = oversized_slab_capacity(writes, LOW_END_SLAB);
        assert!(cap_2m > writes && cap_2m <= 6 << 20);
        assert_eq!(slab_alloc_size(SlabPool::Staging, writes.next_multiple_of(256), SLAB), (cap_4m, true));
        // Compact pool uses exact length with zero padding on both low-end (2 MiB) and 5090 (4 MiB).
        let compact_low = (1536u64 << 10).next_multiple_of(256);
        assert_eq!(slab_alloc_size(SlabPool::Compact, compact_low, LOW_END_SLAB), (compact_low, true));
        let compact_hi = (5u64 << 20).next_multiple_of(256);
        assert_eq!(slab_alloc_size(SlabPool::Compact, compact_hi, SLAB), (compact_hi, true));
        // Low-end (<10 GiB) retains zero oversized spares (matches ebe9722); >=10 GiB keeps up to 4.
        assert_eq!(oversized_spare_cap_for(8 << 30), 0);
        assert_eq!(oversized_spare_cap_for(16 << 30), 4);
        // Keeping Lease.len exact (separate from Lease.room) preserves compaction eligibility
        // for 14.3-16 MiB staging BLASes even though their padded backing room exceeds 16 MiB.
        let near_cap_req = 15u64 << 20;
        let (padded_room, dedicated) = slab_alloc_size(SlabPool::Staging, near_cap_req, SLAB);
        assert!(dedicated && padded_room > COMPACT_STATIC_MAX_BYTES);
        let keep_alive = std::sync::Arc::new((near_cap_req, padded_room));
        let mut pending = std::collections::VecDeque::from([(
            0x5000u64,
            std::sync::Arc::downgrade(&keep_alive),
            1u64,
        )]);
        let (ready, rest) = partition_pending_compactions(
            &mut pending,
            |pair| pair.0,
            |_, _, _| CompactEligibility::Ready(0x1_0000, near_cap_req),
        );
        assert_eq!(ready.len(), 1, "15 MiB staging BLAS must remain compact-eligible via exact lease.len");
        assert!(rest.is_empty());

        // Simulate 60 frames of a dynamic oversized BLAS growing, rebuilding, and cycling through
        // spare reuse; total fresh slabs created must stay strictly bounded (no per-frame storm).
        let mut live_cap: Option<u64> = None;
        let mut spares: Vec<u64> = Vec::new();
        let mut slabs_made = 0u32;
        for frame in 0..60u64 {
            let need = if frame < 20 {
                writes + frame * 16_384
            } else if frame < 40 {
                writes + 1_500_000 + (frame - 20) * 8_192
            } else {
                writes + (frame - 40) * 8_192
            };
            if frame == 40
                && let Some(old) = live_cap.take()
            {
                spares.push(old);
            }
            if live_cap.is_some_and(|cap| cap >= need) {
                continue;
            }
            if let Some(old) = live_cap.take() {
                spares.push(old);
            }
            let reused = pick_oversized_spare(&spares, need, |&cap| cap).map(|idx| spares.swap_remove(idx));
            let cap = match reused {
                Some(cap) => cap,
                None => {
                    slabs_made += 1;
                    oversized_slab_capacity(need, SLAB)
                }
            };
            live_cap = Some(cap);
        }
        assert!(slabs_made <= 3, "expected bounded oversized slabs across 60 frames, got {slabs_made}");
    }

    #[test]
    fn refused_blas_propagates_only_to_snapshot_dependent_tlas_by_job_index() {
        use super::{Slots, live_table_contains_any, plan_size_slots, strip_dependent_tlas_builds_by_index};

        let (slots, total) = plan_size_slots(&[true, false, true, false, true]);
        assert_eq!(total, 3);
        assert_eq!(slots, vec![Some(0), None, Some(1), None, Some(2)]);

        // Sorted Live::table pairs: (title_addr, gpu_addr)
        let snap_has_refused = [0x1000u64, 0xA000, 0x2000, 0xB000, 0x4000, 0xD000];
        let snap_unrelated = [0x1000u64, 0xA000, 0x4000, 0xD000];
        assert!(live_table_contains_any(&snap_has_refused, &[0x2000]));
        assert!(!live_table_contains_any(&snap_unrelated, &[0x2000]));
        assert!(!live_table_contains_any(&[], &[0x2000]));

        // Batch with repeated TLAS destination 0x9000:
        // 0=BLAS, 1=dependent TLAS@0x9000, 2=unrelated TLAS@0x8000, 3=empty TLAS@0x9000.
        let mut descs = vec![(10u32, 0usize), (20, 1), (30, 2), (40, 3)];
        let mut mem = vec![100u64, 200, 300, 400];
        let mut stats = vec![(0usize, false), (1, false), (1, false), (1, false)];
        let mut tops = vec!["tlas_dep_9000", "tlas_unrel_8000", "tlas_empty_9000"];
        let mut top_idx = vec![1usize, 2, 3];

        let stripped = strip_dependent_tlas_builds_by_index(
            |k| k == 1,
            &mut descs,
            &mut mem,
            &mut stats,
            &mut tops,
            &mut top_idx,
        );
        assert_eq!(stripped, vec![1]);
        assert_eq!(descs, vec![(10, 0), (30, 2), (40, 3)]);
        assert_eq!(mem, vec![100, 300, 400]);
        assert_eq!(stats.len(), 3);
        // Only job 1's top entry is dropped; job 3 (same dest 0x9000) and job 2 survive intact.
        assert_eq!(tops, vec!["tlas_unrel_8000", "tlas_empty_9000"]);
        assert_eq!(top_idx, vec![2, 3]);

        // Forward order (0=stripped@0x9000, 1=empty survivor@0x9000): owner is Some(1) -> must NOT evict.
        let mut owner_fwd: std::collections::HashMap<u64, Option<usize>> = std::collections::HashMap::new();
        owner_fwd.insert(0x9000, Some(1));
        let evicted_fwd = super::apply_stripped_map_ownership(&[0], |_| 0x9000, &mut owner_fwd);
        assert!(evicted_fwd.is_empty());
        assert_eq!(owner_fwd.get(&0x9000), Some(&Some(1)));

        // Reversed order (0=empty survivor@0x9000, 1=stripped@0x9000): owner is Some(1) -> MUST evict.
        let mut owner_rev: std::collections::HashMap<u64, Option<usize>> = std::collections::HashMap::new();
        owner_rev.insert(0x9000, Some(1));
        let evicted_rev = super::apply_stripped_map_ownership(&[1], |_| 0x9000, &mut owner_rev);
        assert_eq!(evicted_rev, vec![0x9000]);
        assert_eq!(owner_rev.get(&0x9000), Some(&None));

        // Dependent PERFORM_UPDATE chain (job 0 -> job 1 -> job 2): stripping producer 0 strips 1 and 2.
        let update_producer = [None, Some(0), Some(1), None];
        let mut strip_set: std::collections::HashSet<usize> = [0].into_iter().collect();
        super::expand_stripped_dependents(&update_producer, &mut strip_set);
        assert!(strip_set.contains(&0));
        assert!(strip_set.contains(&1));
        assert!(strip_set.contains(&2));
        assert!(!strip_set.contains(&3));

        // Pending-publication tokens cancel cleanly without retaining ended addresses,
        // and per-registration handle tokens prevent A -> B -> A stale removal.
        let mut hs = Slots::default();
        hs.cancel_pending(0xDEAD);
        assert!(hs.pending.is_empty(), "cancelling unscheduled address must not insert");
        let tok1 = hs.schedule_pending(0x9000, 1);
        hs.cancel_pending(0x9000);
        assert!(!hs.take_pending(0x9000, tok1));
        assert!(hs.pending.is_empty());
        let tok2 = hs.schedule_pending(0x9000, 1);
        assert!(hs.take_pending(0x9000, tok2));
        assert!(hs.pending.is_empty());

        // Chunked snapshot with entries > 0 and omitted CPU table conservatively triggers regen,
        // while a truly empty snapshot (entries == 0) does not.
        assert!(super::live_may_contain_any(4, &[], &[0x1000]));
        assert!(!super::live_may_contain_any(0, &[], &[0x1000]));
        assert!(super::live_may_contain_any(2, &[0x1000, 0xAAAA, 0x2000, 0xBBBB], &[0x2000]));
        assert!(!super::live_may_contain_any(2, &[0x1000, 0xAAAA, 0x2000, 0xBBBB], &[0x3000]));

        // Future BLAS refusal after an earlier live TLAS must NOT pre-evict before Phase B.
        let batch_earlier_tlas = [(0x9000, true), (0x1000, false), (0x9001, true)];
        let refused_1 = [false, true, false];
        assert!(!super::should_pre_evict_refused(batch_earlier_tlas.into_iter(), &refused_1, 1));
        // Without an earlier live TLAS, pre-eviction is allowed.
        let batch_no_earlier = [(0x1000, false), (0x9000, true)];
        let refused_0 = [true, false];
        assert!(super::should_pre_evict_refused(batch_no_earlier.into_iter(), &refused_0, 0));

        // Regenerated full TLAS producer strips any subsequent same-batch update targeting it.
        let prod_regen = [None, None, Some(1), Some(2)];
        let regen_full: std::collections::HashSet<usize> = [1].into_iter().collect();
        let mut strip_regen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        super::strip_updates_of_regenerated_producers(&prod_regen, &regen_full, &mut strip_regen);
        super::expand_stripped_dependents(&prod_regen, &mut strip_regen);
        assert!(!strip_regen.contains(&1));
        assert!(strip_regen.contains(&2));
        assert!(strip_regen.contains(&3));

        // Earlier successful post-build must not republish over a later refused post destination,
        // whereas a later successful job after an earlier refusal may publish.
        let mut post_ref = std::collections::BTreeMap::new();
        super::record_post_refusals(&mut post_ref, &[0x7000], 2);
        assert!(!super::post_publication_allowed(&post_ref, 0x7000, 0));
        assert!(!super::post_publication_allowed(&post_ref, 0x7000, 2));
        assert!(super::post_publication_allowed(&post_ref, 0x7000, 3));
        assert!(super::post_publication_allowed(&post_ref, 0x7008, 0));

        // Discarded recording cancels its own REFITS + pending tokens while preserving newer owners.
        let rec1 = super::alloc_record_id();
        let rec2 = super::alloc_record_id();
        super::refit_note(0xF100, Some(super::Refit { count: 1, flags: 1, gpu: 0xAA, updates: 0, record_id: rec1 }));
        super::refit_note(0xF200, Some(super::Refit { count: 1, flags: 1, gpu: 0xBB, updates: 0, record_id: rec2 }));
        let (tok_d1, tok_d2) = {
            let mut s = super::heap_slots();
            let s = s.get_or_insert_with(Slots::default);
            (s.schedule_pending(0xF100, 1), s.schedule_pending(0xF200, 1))
        };
        // Independent recordings cannot select an unsubmitted provisional source for update/refit;
        // same recording or submitted source is allowed.
        assert!(!super::is_update_source_ready(rec1, false, rec2));
        assert!(super::is_update_source_ready(rec1, false, rec1));
        assert!(super::is_update_source_ready(rec1, true, rec2));

        {
            let _unsubmitted = super::UnsubmittedCancel {
                submitted: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                record_id: rec1,
                dests: vec![],
                refit_dests: vec![0xF100, 0xF200],
                pending_tokens: vec![(0xF100, tok_d1)],
                post_slots: vec![],
                restore_committed: std::sync::Mutex::new(std::collections::HashMap::new()),
            };
        }
        assert!(super::refit_get(0xF100).is_none(), "discarded recording must remove its own REFIT");
        assert_eq!(super::refit_get(0xF200).map(|f| f.record_id), Some(rec2), "newer REFIT owner must survive");
        {
            let mut s = super::heap_slots();
            let s = s.get_or_insert_with(Slots::default);
            assert!(!s.take_pending(0xF100, tok_d1), "discarded pending token must be cancelled");
            assert!(s.take_pending(0xF200, tok_d2), "unrelated pending token must survive");
        }
        super::refit_note(0xF200, None);

        hs.register_handle(1, 0x1111, 0xA000, None);
        let old_tok = hs.by_handle[&0x1111].1;
        // Rebind A -> B -> A
        hs.register_handle(1, 0x1111, 0xB000, None);
        hs.register_handle(1, 0x1111, 0xA000, None);
        let new_tok = hs.by_handle[&0x1111].1;
        assert_ne!(old_tok, new_tok);
        assert!(hs.remove_stale_handle(0x1111, 0xA000, old_tok).is_none());
        assert_eq!(hs.by_handle.get(&0x1111).map(|e| e.1), Some(new_tok));

        // Deferred SwapShown matches build_gen cleanly without mutating unrelated generations.
        let gen_a = super::BUILD_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let gen_b = super::BUILD_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        assert!(gen_b > gen_a);
        // Dropping SwapShown for a destination not in HEAP_SLOTS/MAP is a safe no-op.
        drop(super::SwapShown {
            dest: 0xDEAD_BEEF_0000,
            gpu: 0x1000,
            span: None,
            holds: None,
            build_gen: gen_a,
        });
    }

    #[test]
    fn owned_compaction_waits_for_the_exact_producer_fence_before_reading() {
        use super::{CompactEligibility, QueueFence, classify_owned_compaction};
        use std::cell::Cell;
        use crate::queues::{COMPUTE, GRAPHICS};

        let reads = Cell::new(0);
        let producer = QueueFence { queue: COMPUTE, value: 41 };
        let classify = |generation, current, submitted, compute_done| {
            let mut completed = [0; 2];
            completed[GRAPHICS] = 99;
            completed[COMPUTE] = compute_done;
            classify_owned_compaction(generation, current, submitted, |f| f.reached(|q| completed[q]), 3840, || {
                reads.set(reads.get() + 1);
                // A nonzero value can be visible before the producer retires.
                1000
            })
        };
        assert_eq!(classify(8, 8, None, 99), CompactEligibility::Waiting);
        assert_eq!(classify(8, 8, Some(producer), 40), CompactEligibility::Waiting);
        assert_eq!(classify(8, 8, Some(producer), u64::MAX), CompactEligibility::Waiting);
        assert_eq!(classify(u64::MAX, 1, Some(producer), 41), CompactEligibility::Discard);
        assert_eq!(classify(8, 9, Some(producer), 41), CompactEligibility::Discard);
        assert_eq!(reads.get(), 0);
        assert_eq!(classify(8, 8, Some(producer), 41), CompactEligibility::Ready(8, 1024));
        assert_eq!(reads.get(), 1);
    }

    #[test]
    fn compaction_threshold_uses_the_aligned_result_and_skips_updateable_blas() {
        use super::{CompactEligibility, QueueFence, classify_owned_compaction, static_compactable};
        let classify = |source, raw| classify_owned_compaction(
            8, 8, Some(QueueFence { queue: crate::queues::GRAPHICS, value: 1 }), |_| true, source, || raw,
        );
        assert_eq!(classify(4096, 3072), CompactEligibility::Ready(8, 3072));
        assert_eq!(classify(4096, 3073), CompactEligibility::Discard);
        assert_eq!(classify(20 * 1024, 18 * 1024), CompactEligibility::Ready(8, 18 * 1024));
        assert_eq!(classify(20 * 1024, 18 * 1024 + 1), CompactEligibility::Discard);
        assert_eq!(classify(4096, u64::MAX), CompactEligibility::Discard);
        assert!(static_compactable(false, false, true));
        assert!(!static_compactable(false, true, true), "ALLOW_UPDATE keeps its original placement");
        assert!(!static_compactable(true, false, true));
    }

    #[test]
    fn static_compaction_pass_caps_source_bytes_and_count() {
        use super::{CompactEligibility, partition_pending_compactions, COMPACT_STATIC_MAX_COUNT};
        use std::collections::VecDeque;
        use std::sync::Arc;

        for (size, expected) in [(1u64 << 20, 16), (4096, COMPACT_STATIC_MAX_COUNT)] {
            let leases: Vec<_> = (0..80).map(|_| Arc::new(size)).collect();
            let mut pending: VecDeque<_> = leases.iter().enumerate().map(|(i, l)| (i as u64, Arc::downgrade(l), 1)).collect();
            let (ready, rest) = partition_pending_compactions(&mut pending, |size| *size,
                |_, _, generation| CompactEligibility::Ready(generation, 2048));
            assert_eq!(ready.len(), expected);
            assert_eq!(rest.len(), leases.len() - expected);
        }
    }

    #[test]
    fn static_compaction_publishes_after_execute_and_retires_sources_after_fence() {
        use std::collections::{BTreeMap, VecDeque};
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicU32, AtomicUsize, Ordering},
        };
        use super::{
            CompactCommitOutcome, CompactEligibility, CompactPending, PendingCompact,
            allocate_compact_copies, apply_compact_entries, partition_pending_compactions,
            take_ready_compactions,
        };

        #[derive(Debug)]
        struct FakeLease {
            id: u64,
            gpu: u64,
            len: u64,
            compacting: AtomicU32,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for FakeLease {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }
        struct FakeStruct {
            top: bool,
            lease: Arc<FakeLease>,
            record_id: u64,
            compactable: bool,
            submitted: bool,
            compacted_len: Option<u64>,
        }

        static TEST_REQUEUE: Mutex<VecDeque<PendingCompact<FakeLease>>> = Mutex::new(VecDeque::new());
        fn test_requeue(entries: Vec<PendingCompact<FakeLease>>) {
            TEST_REQUEUE.lock().unwrap().extend(entries);
        }
        fn test_unmark(lease: &FakeLease) {
            lease.compacting.fetch_sub(1, Ordering::AcqRel);
        }

        let new_drops = Arc::new(AtomicUsize::new(0));
        let old_drops = Arc::new(AtomicUsize::new(0));
        let make_lease = |id, gpu, len, drops: &Arc<AtomicUsize>| FakeLease {
            id,
            gpu,
            len,
            compacting: AtomicU32::new(0),
            drops: drops.clone(),
        };

        // 1. Normal submit-and-commit swap + deduplication + C-4 MAP=None preservation.
        {
            let queue: Mutex<VecDeque<PendingCompact<FakeLease>>> = Mutex::new(VecDeque::new());
            let old_l = Arc::new(make_lease(1, 0x1000, 4096, &old_drops));
            let mut map: BTreeMap<u64, FakeStruct> = BTreeMap::new();
            map.insert(
                0xA000,
                FakeStruct {
                    top: false,
                    lease: old_l.clone(),
                    record_id: 42,
                    compactable: true,
                    submitted: true,
                    compacted_len: Some(1024),
                },
            );
            // Push duplicate pending entry to verify F2 deduplication.
            queue.lock().unwrap().push_back((0xA000, Arc::downgrade(&old_l), 42));
            queue.lock().unwrap().push_back((0xA000, Arc::downgrade(&old_l), 42));

            // Early exit when MAP is None must preserve the pending queue (C-4).
            let none_ready = take_ready_compactions(&queue, |_| None);
            assert!(none_ready.is_empty());
            assert_eq!(queue.lock().unwrap().len(), 2);

            let ready = take_ready_compactions(&queue, |pending| {
                Some(partition_pending_compactions(pending, |l| l.len, |at, cur, expected_generation| {
                    let Some(s) = map.get(&at).filter(|s| !s.top && s.compactable && s.record_id == expected_generation && Arc::ptr_eq(&s.lease, cur)) else {
                        return CompactEligibility::Discard;
                    };
                    if !s.submitted {
                        return CompactEligibility::Waiting;
                    }
                    match s.compacted_len {
                        Some(n) if n + 256 <= cur.len => CompactEligibility::Ready(s.record_id, n),
                        Some(_) => CompactEligibility::Discard,
                        None => CompactEligibility::Waiting,
                    }
                }))
            });
            assert_eq!(ready.len(), 1, "F2: duplicate pending (dest, lease) must be deduplicated");
            let copies = allocate_compact_copies(ready, &queue, |len| {
                Some(make_lease(2, 0x2000, len, &new_drops))
            });
            assert_eq!(copies.len(), 1);
            copies[0].1.compacting.fetch_add(1, Ordering::AcqRel);
            assert_eq!(old_l.compacting.load(Ordering::Acquire), 1);
            // Still on old_l at record time!
            assert_eq!(map[&0xA000].lease.id, 1);

            let pending = CompactPending::new(copies, test_requeue, test_unmark);
            assert_eq!(map[&0xA000].lease.id, 1, "recording cannot publish the target");
            let mut bottoms = 0usize;
            let mut dirty = Vec::new();
            let mut fence_retirement = Vec::new();
            // The submitter takes the recorded leases only after execute succeeds.
            apply_compact_entries(
                pending.take_for_submit(),
                |at, expected_old, expected_rec, new_l| {
                    let s = map.get_mut(&at).expect("standing BLAS");
                    assert!(Arc::ptr_eq(&s.lease, expected_old) && s.record_id == expected_rec && s.submitted);
                    let prev = std::mem::replace(&mut s.lease, new_l);
                    s.compactable = false;
                    s.compacted_len = None;
                    dirty.push(at);
                    (CompactCommitOutcome::Swapped, Some(prev))
                },
                |n| bottoms += n,
                |_| {},
                |leases| fence_retirement = leases,
            );
            assert_eq!(map[&0xA000].lease.id, 2);
            assert_eq!(map[&0xA000].lease.gpu, 0x2000);
            assert!(!map[&0xA000].compactable);
            assert_eq!(old_l.compacting.load(Ordering::Acquire), 1);
            assert_eq!(bottoms, 1);
            assert_eq!(dirty, vec![0xA000]);
            test_unmark(&old_l);
            drop(old_l);
            assert_eq!(old_drops.load(Ordering::Relaxed), 0);
            drop(fence_retirement);
            assert_eq!(old_drops.load(Ordering::Relaxed), 1);
        }

        // 2. Unsubmitted list discard: releases unused target lease, unmarks compacting, re-queues source.
        {
            TEST_REQUEUE.lock().unwrap().clear();
            let before_new_drops = new_drops.load(Ordering::Relaxed);
            let old_l = Arc::new(make_lease(10, 0x10000, 4096, &old_drops));
            let new_l = Arc::new(make_lease(11, 0x20000, 1024, &new_drops));
            old_l.compacting.fetch_add(1, Ordering::AcqRel);
            {
                let _unsubmitted = CompactPending::new(vec![(0xB000, old_l.clone(), 55, new_l)], test_requeue, test_unmark);
            }
            assert_eq!(old_l.compacting.load(Ordering::Acquire), 0, "discard must unmark compacting");
            assert_eq!(
                new_drops.load(Ordering::Relaxed),
                before_new_drops + 1,
                "discarded unsubmitted compaction must release unused target lease"
            );
            let requeued: Vec<(u64, u64, u64)> = TEST_REQUEUE
                .lock()
                .unwrap()
                .drain(..)
                .filter_map(|(at, w, generation)| w.upgrade().map(|l| (at, l.id, generation)))
                .collect();
            assert_eq!(requeued, vec![(0xB000, 10, 55)], "source entry must be re-queued on discard");
        }

        // 3. Interleaved BLAS rebuilds before land:
        //    (a) committed new-lease rebuild, (b) provisional rebuild, AND
        //    (c) same-Arc<Lease> in-place rehydrate with newer record_id -> all rejected safely!
        {
            let before_new_drops = new_drops.load(Ordering::Relaxed);
            let old_l = Arc::new(make_lease(20, 0x30000, 4096, &old_drops));
            let stale_new = Arc::new(make_lease(21, 0x31000, 1024, &new_drops));
            let rebuilt_l = Arc::new(make_lease(22, 0x32000, 4096, &old_drops));
            let old_prov = Arc::new(make_lease(23, 0x33000, 4096, &old_drops));
            let stale_prov_new = Arc::new(make_lease(24, 0x34000, 1024, &new_drops));
            let prov_l = Arc::new(make_lease(25, 0x35000, 4096, &old_drops));
            let same_arc_l = Arc::new(make_lease(26, 0x36000, 4096, &old_drops));
            let same_arc_new = Arc::new(make_lease(27, 0x37000, 1024, &new_drops));

            let mut map: BTreeMap<u64, FakeStruct> = BTreeMap::new();
            map.insert(
                0xC000,
                FakeStruct { top: false, lease: rebuilt_l.clone(), record_id: 200, compactable: true, submitted: true, compacted_len: Some(2048) },
            );
            map.insert(
                0xC100,
                FakeStruct { top: false, lease: prov_l.clone(), record_id: 201, compactable: true, submitted: false, compacted_len: None },
            );
            // F1: exact same Arc<Lease> reused in place, but record_id advanced 100 -> 202!
            map.insert(
                0xC200,
                FakeStruct { top: false, lease: same_arc_l.clone(), record_id: 202, compactable: true, submitted: true, compacted_len: Some(2048) },
            );

            let mut bottoms = 0usize;
            let mut prov_requeued = Vec::new();
            apply_compact_entries(
                vec![
                    (0xC000, old_l.clone(), 98, stale_new),
                    (0xC100, old_prov.clone(), 99, stale_prov_new),
                    (0xC200, same_arc_l.clone(), 100, same_arc_new),
                ],
                |at, expected_old, expected_rec, new_l| {
                    let Some(s) = map.get_mut(&at) else {
                        return (CompactCommitOutcome::SkippedStale, Some(new_l));
                    };
                    if !s.top
                        && s.compactable
                        && s.record_id == expected_rec
                        && s.submitted
                        && Arc::ptr_eq(&s.lease, expected_old)
                    {
                        let prev = std::mem::replace(&mut s.lease, new_l);
                        (CompactCommitOutcome::Swapped, Some(prev))
                    } else if !s.top && !s.submitted {
                        (CompactCommitOutcome::RequeueProvisional, Some(new_l))
                    } else {
                        (CompactCommitOutcome::SkippedStale, Some(new_l))
                    }
                },
                |n| bottoms += n,
                |p| prov_requeued = p,
                drop,
            );
            assert_eq!(bottoms, 0, "stale compactions must not bump BOTTOMS");
            assert_eq!(map[&0xC000].lease.id, 22, "committed rebuild must survive");
            assert_eq!(map[&0xC100].lease.id, 25, "provisional rebuild must survive");
            assert_eq!(map[&0xC200].lease.id, 26, "F1: same-Arc rehydrate with newer record_id must survive");
            assert_eq!(
                new_drops.load(Ordering::Relaxed),
                before_new_drops + 3,
                "all three unused compacted leases must be released"
            );
            assert_eq!(prov_requeued.len(), 1);
            assert_eq!(prov_requeued[0].0, 0xC100);
            assert_eq!(prov_requeued[0].1.upgrade().map(|l| l.id), Some(23));
        }

        // 4. `Lease::take` partial-exhaustion re-queue (C-4):
        {
            let queue: Mutex<VecDeque<PendingCompact<FakeLease>>> = Mutex::new(VecDeque::new());
            let leases: Vec<Arc<FakeLease>> = (0..4u64)
                .map(|i| Arc::new(make_lease(100 + i, 0x50000 + i * 0x1000, 4096, &old_drops)))
                .collect();
            let ready: Vec<(u64, Arc<FakeLease>, u64, u64)> = leases
                .iter()
                .enumerate()
                .map(|(i, l)| (0xD000 + (i as u64) * 0x100, l.clone(), 300 + i as u64, 1024))
                .collect();
            let mut grants_left = 2usize;
            let copies = allocate_compact_copies(ready, &queue, |len| {
                if grants_left == 0 {
                    return None;
                }
                grants_left -= 1;
                Some(make_lease(200 + grants_left as u64, 0x60000, len, &new_drops))
            });
            assert_eq!(copies.len(), 2);
            let remaining: Vec<u64> = queue.lock().unwrap().iter().map(|(at, _, _)| *at).collect();
            assert_eq!(
                remaining,
                vec![0xD200, 0xD300],
                "failed entry and all subsequent ready entries must be re-queued"
            );
        }
    }

    #[test]
    fn same_batch_rebuild_invalidates_decoded_ib_reuse_while_valid_update_reuses() {
        use std::collections::BTreeMap;
        use super::{
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
            D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_DESC_0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
            D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, DXGI_FORMAT_R16_UINT,
            DXGI_FORMAT_R32G32B32_FLOAT, DecodedIbKey, Job, geom_signature,
            reusable_decoded_ibs_entry,
        };

        let make_tri = |vcount, icount| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT_R16_UINT,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: icount,
                    VertexCount: vcount,
                    IndexBuffer: 0,
                    VertexBuffer: Default::default(),
                },
            },
        };
        let make_job = |dest, top, flags, geom: D3D12_RAYTRACING_GEOMETRY_DESC, with_decode: bool| Job {
            dest,
            top,
            flags,
            count: 1,
            geometries: vec![geom],
            decodes: if with_decode { vec![(0, (0x5000, 0, 0), 10, false)] } else { Vec::new() },
            decode_keys: if with_decode {
                vec![DecodedIbKey { geom: 0, ib: 0x5000, indices: 30, swap: false, header: [0, 0] }]
            } else {
                Vec::new()
            },
            cached_ibs: None,
            positions: Vec::new(),
            transforms: Vec::new(),
            instances: None,
            array: None,
            info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default(),
            block: None,
            span: None,
            scratch: None,
            scratch_buffer: None,
            posts: Vec::new(),
            early_refused: false,
            own_compaction: false,
            ptlas_fallback: false,
            unplaced: false,
            #[cfg(feature = "diagnostics")]
            sources: Vec::new(),
            #[cfg(feature = "diagnostics")]
            described: Vec::new(),
        };

        let geom = make_tri(64, 30);
        let sig = geom_signature(false, 1, &[geom]);
        // Entry format: ((top, updatable, build_flags, geom_sig), submitted, decoded_id)
        let mut standing_map: BTreeMap<u64, ((bool, bool, u32, u64), bool, u32)> = BTreeMap::new();
        standing_map.insert(0xA000, ((false, true, 0x05, sig), true, 77));
        standing_map.insert(0xB000, ((false, true, 0x05, sig), true, 88));
        standing_map.insert(0xC000, ((false, true, 0x05, sig), false, 99));

        // 1. Same-batch rebuild -> update at 0xA000 must NOT reuse pre-batch decoded IBs.
        let same_dest_batch = [
            make_job(0xA000, false, 0x05, geom, true),
            make_job(0xA000, false, 0x25, geom, true),
        ];
        assert_eq!(
            reusable_decoded_ibs_entry(Some(&standing_map), &same_dest_batch, 0, |e| e.0, |e| e.1, |e| Some(e.2)),
            None
        );
        assert_eq!(
            reusable_decoded_ibs_entry(Some(&standing_map), &same_dest_batch, 1, |e| e.0, |e| e.1, |e| Some(e.2)),
            None
        );

        // 2. Rebuild at 0xB000 followed by compatible update at 0xA000 (submitted producer) validly reuses 0xA000's cache.
        let other_dest_batch = [
            make_job(0xB000, false, 0x05, geom, true),
            make_job(0xA000, false, 0x25, geom, true),
        ];
        assert_eq!(
            reusable_decoded_ibs_entry(Some(&standing_map), &other_dest_batch, 1, |e| e.0, |e| e.1, |e| Some(e.2)),
            Some(77)
        );

        // 3. P0-RT1: Provisional (unsubmitted) producer at 0xC000 must NOT allow cross-recording decoded-IB reuse;
        //    once producer submits, reuse becomes eligible.
        let provisional_batch = [make_job(0xC000, false, 0x25, geom, true)];
        assert_eq!(
            reusable_decoded_ibs_entry(Some(&standing_map), &provisional_batch, 0, |e| e.0, |e| e.1, |e| Some(e.2)),
            None,
            "P0-RT1: unsubmitted provisional producer decoded IBs must not be reused across recordings"
        );
        standing_map.get_mut(&0xC000).unwrap().1 = true;
        assert_eq!(
            reusable_decoded_ibs_entry(Some(&standing_map), &provisional_batch, 0, |e| e.0, |e| e.1, |e| Some(e.2)),
            Some(99)
        );

        // 4. Incompatible geometry on update at 0xA000 must NOT reuse decoded IBs.
        let incompat_batch = [make_job(0xA000, false, 0x25, make_tri(65, 30), true)];
        assert_eq!(
            reusable_decoded_ibs_entry(Some(&standing_map), &incompat_batch, 0, |e| e.0, |e| e.1, |e| Some(e.2)),
            None
        );

        // 5. P0-RT2: Ordered early-refusal placement/scratch failure preserves batch order:
        //    [valid TLAS, early-refused BLAS] must NOT pre-evict the BLAS ahead of the earlier TLAS;
        //    [early-refused BLAS, valid TLAS] MUST pre-evict the BLAS before the later TLAS.
        let tlas_job = make_job(0x9000, true, 0x01, geom, false);
        let mut bad_blas = make_job(0x1000, false, 0x01, geom, true);
        bad_blas.posts.push(0x7770);
        super::mark_job_early_refused(&mut bad_blas);
        assert!(bad_blas.early_refused);
        assert!(bad_blas.decodes.is_empty());
        assert_eq!(bad_blas.posts, vec![0x7770]);

        let tlas_then_bad = [tlas_job, bad_blas];
        let pre_ref_1: Vec<bool> = tlas_then_bad.iter().map(|j| j.early_refused).collect();
        assert!(
            !super::should_pre_evict_refused(tlas_then_bad.iter().map(|j| (j.dest, j.top)), &pre_ref_1, 1),
            "P0-RT2: later early-refused BLAS must not be evicted before earlier live TLAS"
        );

        let mut bad_blas_2 = make_job(0x1000, false, 0x01, geom, true);
        bad_blas_2.posts.push(0x7778);
        super::mark_job_early_refused(&mut bad_blas_2);
        let bad_then_tlas = [bad_blas_2, make_job(0x9000, true, 0x01, geom, false)];
        let pre_ref_2: Vec<bool> = bad_then_tlas.iter().map(|j| j.early_refused).collect();
        assert!(
            super::should_pre_evict_refused(bad_then_tlas.iter().map(|j| (j.dest, j.top)), &pre_ref_2, 0),
            "P0-RT2: earlier early-refused BLAS must be pre-evicted before later live TLAS"
        );
        let mut post_ref = std::collections::BTreeMap::new();
        super::record_post_refusals(&mut post_ref, &bad_then_tlas[0].posts, 0);
        assert!(!super::post_publication_allowed(&post_ref, 0x7778, 0));
    }

    #[test]
    fn keeps_standing_on_update_refusal() {
        use super::{Refused, refused_entry};
        use std::collections::BTreeMap;

        const SIG: u64 = 0x5EED;
        type Entry = ((bool, bool, u32, u64), bool);
        let standing: Entry = ((false, true, 0x05, SIG), true);
        let mut m: BTreeMap<u64, Entry> = BTreeMap::new();
        m.insert(0xA000, standing);
        m.insert(0xB000, standing);
        m.insert(0xC000, ((false, true, 0x05, SIG), false));
        m.insert(0xD000, standing);
        m.insert(0xE000, ((true, true, 0x05, SIG), true));
        m.insert(0xF000, standing);
        m.insert(0xF100, ((false, false, 0x05, SIG), true));
        let refuse = |m: &mut BTreeMap<u64, Entry>, dest, update| refused_entry(m, dest, update, |e| *e, |m, d| m.remove(&d));

        assert!(matches!(refuse(&mut m, 0xA000, (false, 0x25, SIG, true)), Refused::Kept));
        assert_eq!(m.get(&0xA000), Some(&standing));

        assert!(refuse(&mut m, 0x9000, (false, 0x25, SIG, true)).taken().is_none());
        assert!(refuse(&mut m, 0x9000, (false, 0x05, SIG, true)).taken().is_none());
        assert!(!m.contains_key(&0x9000));

        for (dest, update) in [
            (0xA000, (false, 0x05, SIG, true)),
            (0xB000, (false, 0x25, SIG, false)),
            (0xC000, (false, 0x25, SIG, true)),
            (0xD000, (false, 0x25, SIG ^ 1, true)),
            (0xE000, (true, 0x25, SIG, true)),
            (0xF000, (false, 0x27, SIG, true)),
            (0xF100, (false, 0x25, SIG, true)),
        ] {
            assert!(refuse(&mut m, dest, update).taken().is_some(), "{dest:#x} must be evicted");
            assert!(!m.contains_key(&dest));
        }
        assert!(m.is_empty());
    }
}


#[cfg(test)]
mod static_compaction_hardware_tests {
    use super::*;

    fn break_on_debug_messages(host: &crate::host::Host, on: bool) -> bool {
        let Ok(queue) = host.device.cast::<ID3D12InfoQueue>() else {
            return false;
        };
        [D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, D3D12_MESSAGE_SEVERITY_WARNING]
            .into_iter()
            .all(|severity| unsafe { queue.SetBreakOnSeverity(severity, on) }.is_ok())
    }

    fn two_blas_sharing_scratch_take_named_barriers(parallel_blas: &str, named_expected: u64) {
        let mut layer: Option<ID3D12Debug> = None;
        unsafe {
            let debug = D3D12GetDebugInterface(&mut layer).is_ok() && layer.is_some();
            std::env::set_var("LARP_D3D12_DEBUG", if debug { "1" } else { "0" });
            std::env::set_var("LARP_RT_PARALLEL_BLAS", parallel_blas);
            std::env::set_var("LARP_V2_NARROW_RT_BARRIERS", "1");
        }
        crate::cardmem::ask(Some(6 << 30));
        crate::bvh::set_hooked_for_test(true);
        let host = host().expect("D3D12 host");
        let rt = ready().expect("D3D12 ray tracing");
        let (vertices, mapped) = host.upload_buffer(crate::hostmem::Pool::RayTracing, 36).expect("triangle upload");
        let points = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        crate::host::write_mapped(mapped, points.as_ptr().cast(), size_of_val(&points));
        let geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: unsafe { vertices.GetGPUVirtualAddress() },
                        StrideInBytes: 12,
                    },
                    VertexCount: 3,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    ..Default::default()
                },
            },
        };
        let dests = [0x7100_0000_0000u64, 0x7200_0000_0000];
        let mut jobs: Vec<Job> = dests
            .iter()
            .map(|&dest| Job {
                dest, top: false, flags: 0, count: 1, geometries: vec![geometry],
                decodes: Vec::new(), decode_keys: Vec::new(), cached_ibs: None,
                positions: Vec::new(), transforms: Vec::new(), instances: None, array: None,
                info: Default::default(), block: None, span: None, scratch: None, scratch_buffer: None,
                posts: Vec::new(), early_refused: false, own_compaction: false, ptlas_fallback: false, unplaced: false,
                #[cfg(feature = "diagnostics")]
                described: Vec::new(),
                #[cfg(feature = "diagnostics")]
                sources: vec![Source {
                    vertices_at: 0, indices_at: 0, transform_at: 0, stride: 12, vertex_format: 0,
                    index_format: 0, swap: false, vertices: 3, indices: 0,
                }],
            })
            .collect();
        for job in &mut jobs {
            size_job(rt, job);
        }
        let scratch_bytes = jobs.iter().map(|j| j.info.ScratchDataSizeInBytes).max().unwrap_or(0).max(1).next_multiple_of(256);
        let shared = buffer(scratch_bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "narrow barrier test scratch").expect("scratch");
        let shared_gpu = unsafe { shared.GetGPUVirtualAddress() };
        for job in &mut jobs {
            job.scratch = Some((shared_gpu, scratch_bytes));
            job.scratch_buffer = Some(shared.clone());
        }
        let named_before = NARROW_RT[NARROW_RT_NAMED].load(Ordering::Relaxed);
        let global_before = NARROW_RT[NARROW_RT_GLOBAL].load(Ordering::Relaxed);
        NARROW_RT_BATCHES.with(|b| b.borrow_mut().clear());
        let breaks = break_on_debug_messages(host, true);
        let build = host.new_list().expect("build list");
        let _ = record_jobs(rt, &build, jobs, true, false, false);
        assert_eq!(NARROW_RT[NARROW_RT_NAMED].load(Ordering::Relaxed) - named_before, named_expected);
        assert_eq!(NARROW_RT[NARROW_RT_GLOBAL].load(Ordering::Relaxed), global_before);
        let batches = NARROW_RT_BATCHES.with(|b| b.take());
        let shared_raw = shared.as_raw() as usize;
        let dest_raws: Vec<usize> = {
            let map = map_read();
            let map = map.as_ref().expect("structures mapped");
            dests.iter().map(|dest| map.get(dest).expect("bottom level mapped").resource.as_raw() as usize).collect()
        };
        assert_eq!(batches.len() as u64, named_expected);
        assert!(
            batches.iter().all(|batch| batch.contains(&shared_raw) && dest_raws.iter().any(|d| batch.contains(d))),
            "every named barrier covers a destination and the shared scratch: {batches:?} {dest_raws:?}"
        );
        assert!(
            dest_raws.iter().take(batches.len()).all(|d| batches.iter().any(|batch| batch.contains(d))),
            "each build before a named barrier has its destination named: {batches:?} {dest_raws:?}"
        );
        build.close();
        host.execute(&[&build]);
        break_on_debug_messages(host, false);
        assert_eq!(breaks, host.debug_layer(), "break on debug layer messages armed with the layer");
        {
            let map = map_read();
            let map = map.as_ref().expect("structures mapped");
            assert!(dests.iter().all(|dest| map.contains_key(dest)), "both bottom levels built");
        }
        drop((build, shared));
        unsafe { host.device.GetDeviceRemovedReason() }.expect("D3D12 device health");
        if host.debug_layer() {
            assert_eq!(host.log_messages(), None, "D3D12 reported validation errors");
        }
    }

    #[test]
    #[ignore = "requires D3D12 ray tracing on a real adapter"]
    fn d3d12_rt_narrow_barriers_between_builds_sharing_scratch_parallel() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::d3d12_rt_narrow_barriers_between_builds_sharing_scratch_parallel"),
            Some("6144"),
            || two_blas_sharing_scratch_take_named_barriers("1", 1),
        );
    }

    #[test]
    #[ignore = "requires D3D12 ray tracing on a real adapter"]
    fn d3d12_rt_narrow_barriers_between_and_after_builds_legacy() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::d3d12_rt_narrow_barriers_between_and_after_builds_legacy"),
            Some("6144"),
            || two_blas_sharing_scratch_take_named_barriers("0", 2),
        );
    }

    #[test]
    #[ignore = "requires D3D12 ray tracing on a real adapter"]
    fn d3d12_rt_static_compaction_post_execute_and_trim() {
        crate::cardmem::isolated_gpu_test(
            concat!(module_path!(), "::d3d12_rt_static_compaction_post_execute_and_trim"), Some("6144"), || {
                let mut layer: Option<ID3D12Debug> = None;
                // SAFETY: the isolated child sets its switches before creating the host.
                unsafe {
                    std::env::remove_var("LARP_RT_OWN_COMPACTION");
                    // The debug runtime is optional on the hardware test host.
                    let debug = D3D12GetDebugInterface(&mut layer).is_ok() && layer.is_some();
                    std::env::set_var("LARP_D3D12_DEBUG", if debug { "1" } else { "0" });
                    std::env::set_var("LARP_OPT_RT_LIVE_LEAN", "1");
                }
                crate::cardmem::ask(Some(6 << 30));
                crate::bvh::set_hooked_for_test(true);
                let host = host().expect("D3D12 host");
                let rt = ready().expect("D3D12 ray tracing");
                assert!(own_compaction());
                let (vertices, mapped) = host.upload_buffer(crate::hostmem::Pool::RayTracing, 36).expect("triangle upload");
                let points = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
                crate::host::write_mapped(mapped, points.as_ptr().cast(), size_of_val(&points));
                let triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: unsafe { vertices.GetGPUVirtualAddress() },
                        StrideInBytes: 12,
                    },
                    VertexCount: 3,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    ..Default::default()
                };
                let geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
                    Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                    Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: triangles },
                };
                let dest = 0x7000_0000_0000;
                let mut job = Job {
                    dest, top: false, flags: ALLOW_COMPACTION, count: 1, geometries: vec![geometry],
                    decodes: Vec::new(), decode_keys: Vec::new(), cached_ibs: None,
                    positions: Vec::new(), transforms: Vec::new(), instances: None, array: None,
                    info: Default::default(), block: None, span: None, scratch: None, scratch_buffer: None,
                    posts: Vec::new(), early_refused: false, own_compaction: false, ptlas_fallback: false, unplaced: false,
                    #[cfg(feature = "diagnostics")]
                    described: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    sources: Vec::new(),
                };
                size_job(rt, &mut job);
                assert!(job.info.ResultDataMaxSizeInBytes > 0);
                // Give the source deliberate slack so the saving threshold is
                // deterministic across drivers even for a single triangle.
                job.info.ResultDataMaxSizeInBytes += 128 << 10;
                let build = host.new_list().expect("build list");
                assert!(record_jobs(rt, &build, vec![job], true, false, false));
                build.close();
                host.execute(&[&build]);
                let gpu = || map_read().as_ref().unwrap()[&dest].gpu;
                let original = gpu();
                let source = Arc::downgrade(map_read().as_ref().unwrap()[&dest].lease.as_ref().unwrap());
                let original_live = opt::live_lean().expect("memoized BLAS table");
                assert_eq!(original_live.table.as_slice(), &[dest, original]);
                let original_gen = BOTTOMS.load(Ordering::Acquire);

                let cancelled = plan_ready_static_compactions(crate::host::finished()).expect("driver reported compacted size");
                let never_sent = host.new_list().expect("unsubmitted compaction list");
                cancelled.record(never_sent.list()).expect("record compaction");
                never_sent.close();
                assert_eq!(gpu(), original);
                drop((never_sent, cancelled));
                assert_eq!(slabs(SlabPool::Compact).leases, 0, "abandoned target freed");
                assert_eq!(gpu(), original, "a failed submission preserves the source");

                let before = compacted_count();
                let released_before = C[C_SLABS_RELEASED].load(Ordering::Relaxed);
                for _ in 0..COMPACT_STATIC_EVERY {
                    let tick = host.new_list().expect("submission");
                    tick.close();
                    host.execute(&[&tick]);
                    if compacted_count() > before {
                        break;
                    }
                }
                assert_eq!(compacted_count(), before + 1);
                let compacted = gpu();
                assert_ne!(compacted, original);
                assert!(BOTTOMS.load(Ordering::Acquire) > original_gen);
                let compact_live = opt::live_lean().expect("BLAS table rebuilt after compaction");
                assert!(!Arc::ptr_eq(&compact_live, &original_live));
                assert_eq!(compact_live.table.as_slice(), &[dest, compacted]);
                assert!(source.upgrade().is_some(), "older TLAS snapshots still retain the original lease");
                drop((original_live, build));
                let tick = host.new_list().expect("retirement sweep");
                tick.close();
                host.execute(&[&tick]);
                trim_spare_slabs();
                assert!(source.upgrade().is_none());
                assert!(C[C_SLABS_RELEASED].load(Ordering::Relaxed) > released_before);
                unsafe { host.device.GetDeviceRemovedReason() }.expect("D3D12 device health");
                if host.debug_layer() {
                    assert_eq!(host.log_messages(), None, "D3D12 reported validation errors");
                }
            },
        );
    }
}


#[cfg(test)]
mod native_position_readback {
    use super::*;

    #[test]
    fn elide_native_position_copies_defaults_on_and_preserves_safety_gates() {
        let raw = std::env::var(crate::perf_flags::RT_NVAPI_ELIDE_COPIES).ok();
        assert_eq!(
            crate::perf_flags::rt_nvapi_elide_copies(),
            crate::perf_flags::flag_on_with_default(raw.as_deref(), !crate::host::on_wine())
        );
        crate::perf_flags::with_forced(crate::perf_flags::RT_NVAPI_ELIDE_COPIES, false, || {
            assert!(!crate::perf_flags::rt_nvapi_elide_copies());
        });
        assert!(elide_native_position_copies_with(true, true, || true));
        // Opt-out, inactive op98 (probe fail / non-NVIDIA), or non-clean shader_replace all keep copies.
        assert!(!elide_native_position_copies_with(false, true, || panic!("must short-circuit when op98 inactive")));
        assert!(!elide_native_position_copies_with(true, false, || panic!("must short-circuit when opted out")));
        assert!(!elide_native_position_copies_with(true, true, || false));
    }

    fn trace(ready: &Ready, blas: u64, fixture: &[u8], pool_views: Option<[u64; 2]>) -> [[f32; 3]; 3] {
        let host = host().unwrap();
        let mut instance = [0u32; 16];
        for i in [0, 5, 10] { instance[i] = 1.0f32.to_bits(); }
        instance[12] = 0xff00_0000;
        instance[14] = blas as u32;
        instance[15] = (blas >> 32) as u32;
        let (upload, ptr) = host.upload_buffer(crate::hostmem::Pool::RayTracing, 256).unwrap();
        crate::host::write_mapped(ptr, instance.as_ptr().cast(), size_of_val(&instance));
        // SAFETY: all AS inputs, scratch and result resources live through synchronous execution.
        unsafe {
            let inputs = host_inputs(true, 0, 1, &[], upload.GetGPUVirtualAddress());
            let mut size = Default::default();
            ready.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut size);
            let result = buffer(size.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, "parity TLAS").unwrap();
            let scratch = buffer(size.ScratchDataSizeInBytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "parity scratch").unwrap();
            let list = host.new_list().unwrap();
            let l4: ID3D12GraphicsCommandList4 = list.list().cast().unwrap();
            list.mark_work();
            l4.BuildRaytracingAccelerationStructure(&D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: result.GetGPUVirtualAddress(), Inputs: inputs,
                SourceAccelerationStructureData: 0, ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            }, None);
            l4.ResourceBarrier(&[uav_barrier()]);
            list.close();
            host.execute(&[&list]);
            let read = crate::nvapi::run_op98_probe_on_tlas(&host.device, result.GetGPUVirtualAddress(),
                [0.25, 0.25, 0.0], [0.0, 0.0, 1.0], Some(fixture), pool_views).unwrap();
            assert!(read.hit);
            read.committed_vertices
        }
    }

    fn instance_offsets(at: u64) -> ID3D12Resource {
        let host = host().unwrap();
        let index = u32::try_from(at).unwrap();
        let (upload, ptr) = host.upload_buffer(crate::hostmem::Pool::RayTracing, 256).unwrap();
        crate::host::write_mapped(ptr, (&raw const index).cast(), 4);
        let offsets = buffer(256, D3D12_RESOURCE_STATE_COPY_DEST, "parity instance offsets").unwrap();
        let list = host.new_list().unwrap();
        list.mark_work();
        unsafe {
            list.list().CopyBufferRegion(&offsets, 0, &upload, 0, 4);
            list.list().ResourceBarrier(&[transition(&offsets, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        list.close();
        host.execute(&[&list]);
        offsets
    }

    #[test]
    #[ignore = "requires native NVIDIA D3D12 and the emitted readback fixture"]
    fn native_rt_vertex_readback() {
        crate::shader_replace::open().unwrap();
        crate::bvh::set_hooked_for_test(true);
        let host = host().unwrap();
        let ready = ready().unwrap();
        assert!(larp_shader::emit::sites::nvapi_op98());
        let elide = crate::perf_flags::rt_nvapi_elide_copies() && !crate::shader_replace::replacements_read_positions();
        assert_eq!(elide_native_position_copies(), elide);
        let fixture = std::fs::read("committed-readback.dxil").unwrap();
        assert!(larp_shader::emit::uses_nvapi_op98(&fixture));
        let portable = std::fs::read("pool-readback.dxil").unwrap();
        assert!(!larp_shader::emit::uses_nvapi_op98(&portable));
        // The rejected shape must never reach the driver or enter the size memo.
        let mixed = [D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS]
            .map(|kind| D3D12_RAYTRACING_GEOMETRY_DESC { Type: kind, ..Default::default() });
        assert!(host_prebuild(ready, host_inputs(false, 0, 2, &mixed, 0), &mixed).is_none());
        eprintln!("mixed triangle/AABB BLAS refused before driver submission");
        let start = POS[X_WRITTEN].load(Ordering::Relaxed);
        for (case, z) in [("identity", 1.0f32), ("update", 2.0), ("transform", 3.0), ("quantized", 4.0)] {
            let (vertices, ptr) = host.upload_buffer(crate::hostmem::Pool::RayTracing, 256).unwrap();
            let gpu = unsafe { vertices.GetGPUVirtualAddress() };
            let quantized = case == "quantized";
            let transformed = case == "transform";
            let base = if transformed { 1.0 } else { z };
            let points = [[0.0f32, 0.0, base], [1.0, 0.0, base], [0.0, 1.0, base]];
            if quantized {
                // Guest format 16. Decode uint24 x/y and uint16 z at stride 8 with a real scale/offset header.
                let words = [0, 0, (z - 0.5).to_bits(), 2, 0.5f32.to_bits(), 0.5f32.to_bits(), 0.25f32.to_bits(), 0,
                    0, 2 << 16, 2 << 8, 2 << 16, 2, 2 << 16];
                crate::host::write_mapped(ptr, words.as_ptr().cast(), size_of_val(&words));
            } else {
                crate::host::write_mapped(ptr, points.as_ptr().cast(), size_of_val(&points));
            }
            let transform = [1.0f32,0.0,0.0,0.0, 0.0,1.0,0.0,0.0, 0.0,0.0,1.0,2.0];
            let geo = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: gpu, StrideInBytes: 12 },
                    VertexCount: 3, VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT, ..Default::default()
                }},
            };
            let dest = 0x7100_0000_0000 + if transformed { 0x100000 } else if quantized { 0x200000 } else { 0 };
            let flags = match case { "identity" => 1, "update" => 0x21, _ => ALLOW_COMPACTION };
            let mut job = Job {
                dest, top: false, flags, count: 1, geometries: vec![geo],
                decodes: vec![], decode_keys: vec![], cached_ibs: None,
                positions: if quantized { vec![(0, (gpu, 0), 3, 8)] } else { vec![] },
                transforms: if transformed { vec![(0, transform.as_ptr() as u64, transform.map(f32::to_bits))] } else { vec![] },
                instances: None, array: None, info: Default::default(), block: None, span: None,
                scratch: None, scratch_buffer: None, posts: vec![], early_refused: false, own_compaction: false, ptlas_fallback: false, unplaced: false,
                #[cfg(feature = "diagnostics")] described: vec![],
                #[cfg(feature = "diagnostics")] sources: vec![Source { vertices_at: 0, indices_at: 0, transform_at: 0,
                    stride: 12, vertex_format: 6, index_format: 0, swap: false, vertices: 3, indices: 0 }],
            };
            size_job(ready, &mut job);
            assert!(!job.early_refused);
            let size = job.info.ResultDataMaxSizeInBytes;
            let updates = C[C_UPDATES].load(Ordering::Relaxed);
            let list = host.new_list().unwrap();
            record_jobs(ready, &list, vec![job], case != "update", false, false);
            list.close();
            host.execute(&[&list]);
            if case == "update" { assert_eq!(C[C_UPDATES].load(Ordering::Relaxed), updates + 1); }
            let (blas, range) = {
                let guard = map_read();
                let s = &guard.as_ref().unwrap()[&dest];
                (s.gpu, s.range.as_ref().map(RangeOwner::arc))
            };
            let expected = [[1.0, 0.0, z], [0.0, 0.0, z], [0.0, 1.0, z]];
            let oracle = if elide { assert!(range.is_none()); expected } else {
                let offsets = instance_offsets(range.unwrap().at);
                let views = [unsafe { offsets.GetGPUVirtualAddress() }, ready.copies.gpu];
                let pool = trace(ready, blas, &portable, Some(views));
                assert_eq!(pool, expected);
                pool
            };
            assert_eq!(trace(ready, blas, &fixture, None).map(|v| v.map(f32::to_bits)), oracle.map(|v| v.map(f32::to_bits)), "{case}");
            eprintln!("{case} 0 mismatched triangles");
            if quantized {
                for (label, mode) in [("clone", D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE),
                                      ("compact", D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT)] {
                    let copy = buffer(size, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, "parity AS copy").unwrap();
                    let list = host.new_list().unwrap();
                    list.mark_work();
                    let l4: ID3D12GraphicsCommandList4 = list.list().cast().unwrap();
                    let target = unsafe { copy.GetGPUVirtualAddress() };
                    unsafe { l4.CopyRaytracingAccelerationStructure(target, blas, mode); l4.ResourceBarrier(&[uav_barrier()]); }
                    list.close();
                    host.execute(&[&list]);
                    assert_eq!(trace(ready, target, &fixture, None), oracle, "{label}");
                    eprintln!("{label} 0 mismatched triangles");
                }
            }
        }
        let writes = POS[X_WRITTEN].load(Ordering::Relaxed) - start;
        assert_eq!(writes, if elide { 0 } else { 4 });
        eprintln!("BLAS position copy writes={writes} elided={elide}");
    }
}

#[cfg(test)]
mod compacted_size_slot_tests {
    use super::*;

    const STAGING: usize = 0x5a_0000_0000;
    const STAGING_BYTES: usize = 0x1_0000;

    fn isolated(name: &str, test: impl FnOnce(&crate::host::Host)) {
        crate::cardmem::isolated_gpu_test(&format!("{}::{name}", module_path!()), None, || {
            crate::perf_flags::with_forced(crate::perf_flags::M6_DE_UMA, false, || {
                test(host().expect("D3D12 host"));
            });
        });
    }

    fn produced(sizes: &[u64]) -> Arc<PostBuild> {
        let post = post_build(sizes.len() as u64).expect("post-build buffer");
        for (slot, &size) in sizes.iter().enumerate() {
            unsafe { post.data.cast::<u64>().add(slot).write_volatile(size) };
        }
        post
    }

    fn answer(staging: usize, post: &Arc<PostBuild>, slots: std::ops::Range<usize>) {
        for (at, slot) in slots.enumerate() {
            answer_slot((staging + 8 * slot) as u64, post, post.data as usize + 8 * at);
        }
    }

    fn copied(list: &HostList, to: &mut u64, from: usize) -> bool {
        size_copied(list, std::ptr::null_mut(), &raw mut *to as usize, from, 8)
    }

    fn slots_left() -> Vec<u64> {
        SLOTS.lock().unwrap_or_else(|e| e.into_inner()).keys().copied().collect()
    }

    #[test]
    fn two_destinations_copy_the_same_staging_slot() {
        isolated("two_destinations_copy_the_same_staging_slot", |host| {
            let post = produced(&[0x1_2340, 0x5_6780]);
            answer(STAGING, &post, 0..2);
            let mut answers = [0u64; 2];
            let [first, second] = &mut answers;
            let list = host.new_list().expect("list");
            assert_eq!((copied(&list, first, STAGING + 8), copied(&list, second, STAGING + 8)), (true, true));
            list.close();
            host.execute(&[&list]);
            assert_eq!(answers, [0x5_6780; 2]);
        });
    }

    #[test]
    fn a_copy_recorded_again_after_its_list_was_dropped_is_answered() {
        isolated("a_copy_recorded_again_after_its_list_was_dropped_is_answered", |host| {
            let post = produced(&[0x1_2340]);
            answer(STAGING, &post, 0..1);
            let mut answers = [0u64; 2];
            let [dropped, recorded] = &mut answers;
            let list = host.new_list().expect("list");
            assert!(copied(&list, dropped, STAGING));
            list.close();
            drop(list);
            let list = host.new_list().expect("list");
            assert!(copied(&list, recorded, STAGING));
            list.close();
            host.execute(&[&list]);
            assert_eq!(answers, [0, 0x1_2340]);
        });
    }

    #[test]
    fn a_new_producer_at_the_same_staging_address_replaces_the_answer_and_its_buffer() {
        isolated("a_new_producer_at_the_same_staging_address_replaces_the_answer_and_its_buffer", |host| {
            let old = produced(&[0x1_2340]);
            answer(STAGING, &old, 0..1);
            let mut answers = [0u64; 2];
            let [before, after] = &mut answers;
            let list = host.new_list().expect("list");
            assert!(copied(&list, before, STAGING));
            let new = produced(&[0x5_6780]);
            answer(STAGING, &new, 0..1);
            let replaced = Arc::downgrade(&old);
            drop(old);
            assert_ne!(replaced.strong_count(), 0, "the recorded copy keeps the buffer it reads");
            assert!(copied(&list, after, STAGING));
            list.close();
            host.execute(&[&list]);
            drop(list);
            assert_eq!(answers, [0x1_2340, 0x5_6780]);
            assert_eq!(replaced.strong_count(), 0, "nothing keeps the replaced buffer");
            assert_eq!(slots_left(), [STAGING as u64]);
        });
    }

    #[test]
    fn a_released_buffer_ends_only_the_answers_inside_it() {
        isolated("a_released_buffer_ends_only_the_answers_inside_it", |_| {
            let post = produced(&[1, 2]);
            let kept = STAGING + STAGING_BYTES;
            assert!(crate::regions::take(STAGING, STAGING_BYTES));
            assert!(crate::regions::take(kept, STAGING_BYTES));
            answer(kept - 8, &post, 0..2);
            assert!(crate::regions::untake(STAGING));
            assert_eq!(slots_left(), [kept as u64]);
        });
    }

    #[test]
    fn compacted_size_answers_release_their_buffers_across_a_hundred_staging_buffers() {
        const TOGGLES: usize = 100;
        const CALLS: usize = 12;
        const BUILDS: usize = 16;
        const SLOTS_USED: usize = CALLS * BUILDS;
        isolated("compacted_size_answers_release_their_buffers_across_a_hundred_staging_buffers", |host| {
            let pc_bytes = || {
                crate::hostmem::now().pools[crate::hostmem::Pool::RayTracing as usize]
                    [crate::hostmem::Place::Pc as usize]
            };
            let released = |staging: usize| assert!(crate::regions::untake(staging));
            let reset = |_: usize| crate::dlss::resetting();
            let ends: [(&str, &dyn Fn(usize)); 2] = [("released", &released), ("frame reset", &reset)];
            for (arm, (how, end)) in ends.into_iter().enumerate() {
                let mut made = Vec::new();
                let before = pc_bytes();
                for toggle in 0..TOGGLES {
                    let staging = STAGING + (arm * TOGGLES + toggle) * STAGING_BYTES;
                    assert!(crate::regions::take(staging, STAGING_BYTES));
                    let size = |slot: usize| ((toggle as u64) << 32) | (slot as u64 + 1);
                    for call in 0..CALLS {
                        let slots = call * BUILDS..(call + 1) * BUILDS;
                        let post = produced(&slots.clone().map(size).collect::<Vec<_>>());
                        answer(staging, &post, slots);
                        made.push(Arc::downgrade(&post));
                    }
                    let mut answers = vec![0u64; 2 * SLOTS_USED];
                    let list = host.new_list().expect("list");
                    for (at, to) in answers.iter_mut().enumerate() {
                        assert!(copied(&list, to, staging + 8 * (at % SLOTS_USED)), "{how}: copy {at}");
                    }
                    assert!(!copied(&list, &mut 0, staging + 8 * SLOTS_USED));
                    end(staging);
                    list.close();
                    host.execute(&[&list]);
                    let expected: Vec<u64> = (0..2 * SLOTS_USED).map(|at| size(at % SLOTS_USED)).collect();
                    assert_eq!(answers, expected, "{how}: toggle {toggle}");
                }
                let left = slots_left().len();
                let alive = made.iter().filter(|post| post.strong_count() != 0).count();
                let grown = pc_bytes().saturating_sub(before);
                eprintln!(
                    "{how}: toggles={TOGGLES} made={} alive={alive} slots_left={left} rt_pc_grown={grown}",
                    made.len()
                );
                assert_eq!((left, alive), (0, 0), "{how}");
                assert!(grown < 4 << 20, "{how}: rt.pc_bytes grew by {grown}");
            }
        });
    }
}

#[cfg(test)]
#[test]
fn m6_host_rt_copyback_replays_into_a_fresh_qword() {
    use crate::m6_host::{Member, retail};
    crate::perf_flags::with_forced(crate::perf_flags::M6_DE_UMA, true, || {
        let host = host().expect("D3D12 host");
        let post = post_build(1).expect("post-build scratch");
        // A CPU-initialized fixture replaces the DXR producer, with no prior
        // GPU work to join. The consumer uses the production copyback list.
        assert!(post.producer.set(QueueFence { queue: crate::queues::GRAPHICS, value: 0 }).is_ok());
        let resource = 0x209_040;
        retail::created(resource, 0x12_3000, 8, true);
        let member = retail::current_member(resource, 0).unwrap();
        let name = Member { owner: resource, resource, subresource: 0 };

        let list = host.new_list().unwrap();
        list.m6_size_copy(M6SizeCopy { post: post.clone(), offset: 0, member });
        list.close();
        let submit = |size| {
            // SAFETY: the mapped shared buffer holds one qword. The prior
            // submission was synchronous and this one has not been sent.
            unsafe {
                post.data.cast::<u64>().write(size);
                std::arch::x86_64::_mm_sfence();
            }
            host.execute(&[&list]);
            retail::pin(name, true).expect("completed compacted-size transfer")
        };

        let first = submit(0x10);
        let second = submit(0x80);
        assert!(second.ticket().generation > first.ticket().generation);
        assert_eq!(first.bytes(), Some(&0x10_u64.to_le_bytes()[..]));
        assert_eq!(second.bytes(), Some(&0x80_u64.to_le_bytes()[..]));
        retail::destroyed(resource);
        assert!(!retail::valid(first.ticket()));
    });
}

#[cfg(test)]
pub(crate) fn first_source_load_depths(code: &ID3DBlob) -> Vec<u32> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DDisassemble;
    let text = unsafe {
        let blob = D3DDisassemble(code.GetBufferPointer(), code.GetBufferSize(), 0, PCSTR::null()).expect("disassembly");
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        String::from_utf8_lossy(bytes).into_owned()
    };
    let (mut depth, mut left_early, mut depths) = (0u32, 0u32, Vec::new());
    for line in text.lines().map(|line| line.trim_start_matches(|c: char| c.is_ascii_digit() || c == ':' || c == ' ')) {
        match line.split(['_', ' ']).next().unwrap_or_default() {
            "if" => depth += 1,
            "endif" => depth -= 1,
            "retc" => left_early += 1,
            "ret" if depth > 0 => left_early += 1,
            "ld" if line.to_ascii_lowercase().contains("t0[0]") => depths.push(depth + left_early),
            _ => {}
        }
    }
    depths
}

#[cfg(test)]
mod decode_tests {
    use super::*;

    struct Packed {
        bytes: Vec<u8>,
        triangles: u32,
        swap: bool,
        limit: u32,
    }

    struct Dice(u32);

    impl Dice {
        fn under(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) % n
        }
    }

    fn packed(triangles: u32, words: u32, blocks: u32, swap: bool) -> Packed {
        let mut dice = Dice(triangles ^ words << 7 ^ blocks << 15);
        let mut dwords = vec![blocks | 0xABC0_0000, words, 0x5A5A_5A5A];
        for block in 0..blocks {
            let base = if block % 5 == 4 { 0x1_0000 + dice.under(500) } else { dice.under(3000) };
            dwords.extend([(base >> 16) << 14 | 0x8000_0001, base & 0xFFFF | 0x7777_0000, 0x1234_5678, 0x9ABC_DEF0]);
        }
        for _ in 0..words {
            dwords.push(dice.under(blocks) << 21 | dice.under(1 << 21));
        }
        let mut bytes: Vec<u8> = dwords.iter().flat_map(|d| d.to_le_bytes()).collect();
        bytes.extend((0..0x1_0000 + 700).flat_map(|_| (dice.under(0xFFFF) as u16 + 1).to_le_bytes()));
        Packed { bytes, triangles, swap, limit: 0 }
    }

    fn reference(p: &Packed, room: u64) -> (Vec<u8>, u32, u64) {
        let (mut refused, mut end) = (0, 0u64);
        let mut load = |at: u64| {
            (at + 4 <= room).then(|| {
                end = end.max(at + 4);
                u32::from_le_bytes(p.bytes[at as usize..at as usize + 4].try_into().unwrap())
            })
        };
        let mut corners = |t: u32| -> Option<[u16; 3]> {
            if room < 12 {
                return None;
            }
            let (blocks, words) = (u64::from(load(0)? & 0x1_FFFF), u64::from(load(4)?));
            if u64::from(t) >= words {
                return Some([0; 3]);
            }
            let first = 12 + 16 * blocks;
            if first + 4 * words > room {
                return None;
            }
            let tri = load(first + 4 * u64::from(t))?;
            let block = u64::from(tri >> 21);
            if p.limit != 0 && block >= blocks {
                return Some([0; 3]);
            }
            if 12 + 16 * block + 16 > room {
                return None;
            }
            let base = u64::from((load(12 + 16 * block)? >> 14 & 1) << 16 | load(16 + 16 * block)? & 0xFFFF);
            let mut at = [0, 7, 14].map(|shift| 2 * (base + u64::from(tri >> shift & 0x7F)));
            if p.swap {
                at.swap(0, 2);
            }
            let mut v = [0; 3];
            for (v, at) in v.iter_mut().zip(at) {
                let word = load(first + 4 * words + (at & !3))?;
                *v = (word >> (8 * (at & 2))) as u16;
            }
            Some(if p.limit != 0 && v.iter().any(|&v| u32::from(v) >= p.limit) { [0; 3] } else { v })
        };
        let mut out = Vec::new();
        for t in 0..p.triangles.next_multiple_of(2) {
            let v = if t < p.triangles { corners(t) } else { Some([0; 3]) };
            refused += u32::from(v.is_none());
            out.extend(v.unwrap_or_default().iter().flat_map(|v| v.to_le_bytes()));
        }
        (out, refused, end)
    }

    fn decoded(host: &crate::host::Host, p: &Packed, bias: u32, room: u32, beyond: u8) -> (Vec<u8>, u32) {
        const BEYOND: usize = 1 << 20;
        let pass = pass(&host.device, "packed indices", DECODE, &DECODE_ROOT).expect("decode pass");
        let refusals = DecodeRefusals::new(host).expect("refusal counter");
        let size = p.bytes.len() + bias as usize + BEYOND;
        let (source, data) = host.upload_buffer(crate::hostmem::Pool::RayTracing, size as u64).expect("source");
        unsafe {
            std::ptr::write_bytes(data, beyond, size);
            std::ptr::copy_nonoverlapping(p.bytes.as_ptr(), data.add(bias as usize), p.bytes.len());
        }
        let bytes = u64::from(p.triangles.div_ceil(2)) * 12;
        let out = host.uav_buffer(crate::hostmem::Pool::RayTracing, bytes).expect("output");
        let back = host.read_back_buffer(crate::hostmem::Pool::ReadBack, bytes).expect("readback");
        let list = host.new_list().expect("list");
        list.mark_work();
        pass.bind(&list);
        let constants = [p.triangles, u32::from(p.swap), bias, p.limit, room];
        unsafe {
            let l = list.list();
            l.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(3, refusals.address());
            l.Dispatch(p.triangles.div_ceil(2).div_ceil(64), 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        let copy = host.new_list().expect("copy list");
        copy.mark_work();
        unsafe { copy.list().CopyBufferRegion(&back, 0, &out, 0, bytes) };
        copy.close();
        host.execute(&[&copy]);
        let mut got = vec![0u8; bytes as usize];
        unsafe {
            let mut at = std::ptr::null_mut();
            back.Map(0, None, Some(&mut at)).expect("map");
            std::ptr::copy_nonoverlapping(at.cast::<u8>(), got.as_mut_ptr(), got.len());
            back.Unmap(0, None);
        }
        list.release();
        copy.release();
        (got, refusals.count())
    }

    fn assert_decodes(host: &crate::host::Host, name: &str, p: &Packed, bias: u32, room: u32) -> u32 {
        let (want, refused, _) = reference(p, u64::from(room).min(p.bytes.len() as u64));
        for beyond in [0, 0xEE] {
            let (got, counted) = decoded(host, p, bias, room, beyond);
            let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!((got.len(), wrong, counted), (want.len(), 0, refused), "{name}, {beyond:#x} beyond");
        }
        refused
    }

    #[test]
    fn packed_indices_inside_their_buffer_decode_as_they_did() {
        let host = crate::host::host().expect("D3D12 host");
        for (triangles, words, blocks, swap) in [(1, 1, 1, false), (1001, 1001, 40, false), (640, 700, 900, true), (333, 100, 7, true)] {
            let mut p = packed(triangles, words, blocks, swap);
            for limit in [0, 0x8000] {
                p.limit = limit;
                let (all, _, end) = reference(&p, p.bytes.len() as u64);
                assert!(limit != 0 || all.iter().any(|&b| b != 0));
                for bias in [0, 4, 12] {
                    for room in [p.bytes.len() as u32, end as u32] {
                        let name = format!("{triangles} {words} {blocks} limit {limit} bias {bias} room {room}");
                        assert_eq!(assert_decodes(host, &name, &p, bias, room), 0, "{name}");
                    }
                }
            }
        }
    }

    #[test]
    fn packed_indices_past_their_buffer_are_zero_and_counted() {
        let host = crate::host::host().expect("D3D12 host");
        let good = || packed(501, 501, 40, false);
        let (_, _, end) = reference(&good(), good().bytes.len() as u64);
        let first = 12 + 16 * 40;
        let tail = first + 4 * 501;
        for room in [0, 8, 11, 12, 27, first - 4, first, tail - 4, tail, tail + 3, tail + 4, tail + 2000, end as u32 - 4] {
            assert_ne!(assert_decodes(host, &format!("room {room}"), &good(), 4, room), 0, "room {room}");
        }
        let edited = |at: usize, value: u32| {
            let mut p = good();
            p.bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
            p
        };
        for (name, p, refused) in [
            ("blocks past the buffer", edited(0, 0x1_FFFF), 501),
            ("dwords that wrap", edited(4, 0x4000_0000), 501),
            ("all dwords", edited(4, u32::MAX), 501),
        ] {
            assert_eq!(assert_decodes(host, name, &p, 0, p.bytes.len() as u32), refused, "{name}");
        }
        assert_eq!(assert_decodes(host, "a header cut short", &edited(4, 0), 0, 8), 501);
        let mut short = packed(2, 2, 1, false);
        short.bytes.truncate(12 + 16 + 8 + 2 * 3200);
        short.bytes[28..32].copy_from_slice(&(2047u32 << 21).to_le_bytes());
        assert_eq!(assert_decodes(host, "a block past the buffer", &short, 0, short.bytes.len() as u32), 1);
    }

    #[test]
    fn the_compiled_decode_loads_only_behind_its_checks() {
        let depths = first_source_load_depths(&compile_compute_blob("packed indices", DECODE).expect("compiled"));
        eprintln!("decode load depths {depths:?}");
        assert!(depths.len() >= 6);
        assert!(depths.iter().all(|&depth| depth >= 1));
        assert!(depths.iter().filter(|&&depth| depth < 3).count() <= 2);
    }

    #[test]
    fn the_room_of_a_decode_never_wraps_with_its_bias() {
        assert_eq!(decode_room(4096), 4096);
        for held in [u64::from(u32::MAX), u64::MAX] {
            assert_eq!(decode_room(held).checked_add(15), Some(u32::MAX));
        }
    }
}
