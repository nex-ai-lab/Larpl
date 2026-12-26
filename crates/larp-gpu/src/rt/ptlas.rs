//! Persistent TLAS (default ON, `LARP_PTLAS=0` opts out).
//!
//! `scarlett.exe` creates and rebuilds its 4 per-partition TLASes from scratch every frame
//! (`scene=0, partitions 0..3`, zero `ALLOW_UPDATE`), reusing the same guest destination VAs
//! (`job.dest`) across frames. When enabled, this state machine:
//! - Adds `ALLOW_UPDATE` on initial / refresh full builds when destination and scratch budgets
//!   satisfy the `ALLOW_UPDATE` prebuild requirements.
//! - Converts steady-state subsequent builds at the same `guest_dest_va` with identical
//!   `num_descs`, compatible flags, and a resident prior TLAS into in-place `PERFORM_UPDATE`
//!   (`SourceAccelerationStructureData = DestAccelerationStructureData`, `ALLOW_UPDATE | PERFORM_UPDATE`).
//! - Periodically forces a clean SAH full rebuild every `LARP_PTLAS_REBUILD_EVERY` frames
//!   (default `30`).
//! - Strictly fails closed to a normal non-`ALLOW_UPDATE` full build if `dest_size` or
//!   `scratch_size` cannot fit the `ALLOW_UPDATE` prebuild requirements.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT;
use windows::core::Interface;

pub(super) const ALLOW_UPDATE: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
pub(super) const PERFORM_UPDATE: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
pub(super) const DEFAULT_REBUILD_EVERY: u32 = 30;
const MAX_REBUILD_EVERY: u32 = 10_000;
const CADENCE_STAGGER_SLOTS: u64 = 4;
/// Root constants count for [`INSTANCES_PTLAS`]: `(count, entries, bias, unused, inert_lo, inert_hi)`.
pub(super) const INSTANCES_PTLAS_CONSTANTS: u32 = 6;

/// PTLAS-only variant of [`super::INSTANCES`].
///
/// DXR forbids an instance in a TLAS from transitioning between inactive (`AccelerationStructure == 0`)
/// and active across in-place `PERFORM_UPDATE` builds. When PTLAS is active, this pass
/// substitutes a layer-owned inert stand-in BLAS (`inert_lo | (inert_hi << 32)`, containing one NaN-x
/// inactive triangle) with `InstanceMask = 0` on both `Live`-table misses AND null title BLAS
/// addresses so every instance in every PTLAS-tracked TLAS keeps a valid non-null BLAS pointer across
/// full builds and updates.
pub(super) const INSTANCES_PTLAS: &str = r"
cbuffer C : register(b0) {
    uint count; uint entries; uint bias; uint unused;
    uint inert_lo; uint inert_hi;
};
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
            d3.zw = uint2(inert_lo, inert_hi);
            uint was;
            misses.InterlockedAdd(0, 1u, was);
        }
    } else {
        d3.x &= 0x00FFFFFFu;
        d3.zw = uint2(inert_lo, inert_hi);
    }
    outb.Store4(64u * i, d0);
    outb.Store4(64u * i + 16u, d1);
    outb.Store4(64u * i + 32u, d2);
    outb.Store4(64u * i + 48u, d3);
    arrayb.Store(4u * i, copy);
}
";

/// Whether persistent TLAS promotion is allowed to activate: requires PTLAS to be enabled and a valid
/// non-null layer-owned inert stand-in BLAS GPU VA so no instance can ever become inactive (`0`).
#[inline]
pub(super) fn can_activate(is_enabled: bool, inert_blas_gpu: Option<u64>) -> bool {
    is_enabled && inert_blas_gpu.is_some_and(|gpu| gpu != 0)
}

/// Builds a single layer-owned inert BLAS (1 triangle with `v0.x = NaN`, which DXR marks as an
/// inactive primitive) once at `Ready` creation when PTLAS is enabled. Kept alive for process
/// lifetime so PTLAS instances can safely swap between real BLASes and this stand-in under
/// `PERFORM_UPDATE` without ever writing a null `AccelerationStructure` address.
pub(super) fn build_inert_blas(
    host: &'static crate::host::Host,
    device: &ID3D12Device5,
) -> Option<(ID3D12Resource, u64)> {
    let (verts, vptr) = host.upload_buffer(crate::hostmem::Pool::RayTracing, 36)?;
    let nan_tri: [f32; 9] = [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    // SAFETY: 36 bytes mapped in `verts`.
    unsafe { std::ptr::copy_nonoverlapping(nan_tri.as_ptr().cast::<u8>(), vptr, 36) };
    let geometry = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                VertexCount: 3,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    // SAFETY: `verts` is live through build completion.
                    StartAddress: unsafe { verts.GetGPUVirtualAddress() },
                    StrideInBytes: 12,
                },
                ..Default::default()
            },
        },
    };
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &geometry },
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: `geometry` lives through the prebuild query.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    if info.ResultDataMaxSizeInBytes == 0 {
        return None;
    }
    let structure = super::buffer(
        info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        "ray tracing PTLAS inert stand-in BLAS",
    )?;
    let scratch = super::buffer(
        info.ScratchDataSizeInBytes.max(256),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "ray tracing PTLAS inert stand-in scratch",
    )?;
    crate::host::name(&structure, || "host ray tracing: PTLAS inert stand-in BLAS".into());
    let list = host.new_list().ok()?;
    let l4 = list.list().cast::<ID3D12GraphicsCommandList4>().ok()?;
    list.mark_work();
    // SAFETY: open list with live buffers held until `host.execute` finishes.
    let gpu = unsafe {
        let gpu = structure.GetGPUVirtualAddress();
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: gpu,
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        l4.BuildRaytracingAccelerationStructure(&desc, None);
        crate::barriers::t4_order_builds(list.list());
        gpu
    };
    list.keep(&verts);
    list.keep(&scratch);
    list.close();
    host.execute(&[&list]);
    (gpu != 0).then_some((structure, gpu))
}

/// Pure CPU mirror of [`INSTANCES_PTLAS`] word-3 translation for unit tests.
#[cfg(test)]
fn translate_instance_word3(
    mut d3: [u32; 4],
    lookup: Option<(u64, u32)>,
    inert_blas_gpu: u64,
) -> ([u32; 4], u32, bool) {
    d3[1] &= 0x0FFF_FFFF;
    let blas = u64::from(d3[2]) | (u64::from(d3[3]) << 32);
    let mut copy = u32::MAX;
    let mut missed = false;
    if blas != 0 {
        if let Some((host_gpu, offset)) = lookup {
            d3[2] = host_gpu as u32;
            d3[3] = (host_gpu >> 32) as u32;
            copy = offset;
        } else {
            d3[0] &= 0x00FF_FFFF;
            d3[2] = inert_blas_gpu as u32;
            d3[3] = (inert_blas_gpu >> 32) as u32;
            missed = true;
        }
    } else {
        d3[0] &= 0x00FF_FFFF;
        d3[2] = inert_blas_gpu as u32;
        d3[3] = (inert_blas_gpu >> 32) as u32;
    }
    (d3, copy, missed)
}

/// Parse `LARP_PTLAS_REBUILD_EVERY` (default `30`, clamped to `1..=10_000`).
pub(super) fn parse_rebuild_every(value: Option<&str>) -> u32 {
    value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(DEFAULT_REBUILD_EVERY, |n| n.clamp(1, MAX_REBUILD_EVERY))
}

/// Whether persistent TLAS is enabled. Defaults on and honors explicit opt-outs.
#[inline]
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    enabled_init(&ON)
}

#[cold]
#[inline(never)]
fn enabled_init(cell: &OnceLock<bool>) -> bool {
    *cell.get_or_init(|| {
        let on = crate::perf_flags::flag_on_default_on(std::env::var("LARP_PTLAS").ok().as_deref());
        if on {
            let every = rebuild_every();
            tracing::info!(
                every,
                "host ray tracing: persistent TLAS (LARP_PTLAS) enabled; SAH full rebuild every {every} frames"
            );
        }
        on
    })
}

/// Periodic SAH full-rebuild cadence (`LARP_PTLAS_REBUILD_EVERY`, default `30`).
#[inline]
pub(super) fn rebuild_every() -> u32 {
    static EVERY: OnceLock<u32> = OnceLock::new();
    *EVERY.get_or_init(|| {
        parse_rebuild_every(std::env::var("LARP_PTLAS_REBUILD_EVERY").ok().as_deref())
    })
}

/// Resident persistent TLAS slot keyed by `guest_dest_va`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    pub(super) num_descs: u32,
    /// Host build flags without `PERFORM_UPDATE` (with `ALLOW_UPDATE` set).
    pub(super) base_flags: u32,
    /// Host GPU VA where the TLAS is resident.
    pub(super) gpu: u64,
    /// Resident TLAS byte span (for shadow/gut overlap invalidation).
    pub(super) dest_bytes: u64,
    /// Consecutive `PERFORM_UPDATE`s completed since the last full `ALLOW_UPDATE` build.
    pub(super) updates_since_rebuild: u32,
    /// Recording ID that created/updated this slot (for unsubmitted-recording rollback).
    pub(super) record_id: u64,
}

/// Summary of the currently mapped host acceleration structure at `guest_dest_va`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Resident {
    pub(super) top: bool,
    pub(super) updatable: bool,
    pub(super) gpu: u64,
    pub(super) ready: bool,
}

/// Buffer room and `ALLOW_UPDATE` prebuild size requirements checked before promoting a TLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SizeBudget {
    /// Available destination buffer room in bytes (`None` if unbounded/host-slab).
    pub(super) dest_size: Option<u64>,
    /// Available scratch buffer room in bytes (`None` if layer-allocated scratch).
    pub(super) scratch_size: Option<u64>,
    /// `ResultDataMaxSizeInBytes` returned by `GetRaytracingAccelerationStructurePrebuildInfo` with `ALLOW_UPDATE`.
    pub(super) result_bytes: u64,
    /// `ScratchDataSizeInBytes` returned by `GetRaytracingAccelerationStructurePrebuildInfo` with `ALLOW_UPDATE`.
    pub(super) build_scratch_bytes: u64,
    /// `UpdateScratchDataSizeInBytes` returned by `GetRaytracingAccelerationStructurePrebuildInfo` with `ALLOW_UPDATE`.
    pub(super) update_scratch_bytes: u64,
}

impl SizeBudget {
    /// True when the destination buffer fits `ResultDataMaxSizeInBytes` and the scratch buffer
    /// fits `UpdateScratchDataSizeInBytes` (and, for full builds, `ScratchDataSizeInBytes`).
    #[inline]
    pub(super) fn fits_for(&self, is_update: bool) -> bool {
        let dest_ok = self.dest_size.is_none_or(|room| room >= self.result_bytes);
        let update_scratch_ok = self.scratch_size.is_none_or(|room| room >= self.update_scratch_bytes);
        let build_scratch_ok =
            is_update || self.scratch_size.is_none_or(|room| room >= self.build_scratch_bytes);
        dest_ok && update_scratch_ok && build_scratch_ok
    }

}

/// Why a full `ALLOW_UPDATE` rebuild was chosen instead of `PERFORM_UPDATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FullReason {
    /// First build for this slot, or no ready resident TLAS at `guest_dest_va`.
    Initial,
    /// `num_descs` changed relative to the resident slot.
    CountChanged,
    /// Periodic SAH cadence (`updates_since_rebuild + 1 >= rebuild_every`) expired.
    CadenceRefresh,
    /// Build flags or host GPU address changed relative to the resident slot.
    Incompatible,
}

/// Per-build persistent TLAS decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Decision {
    /// Convert full build into in-place `PERFORM_UPDATE` (`ALLOW_UPDATE | PERFORM_UPDATE`, `Source == Dest`).
    PerformUpdate { next_updates: u32 },
    /// Perform a full rebuild with `ALLOW_UPDATE` so subsequent frames can refit in place.
    FullAllowUpdate(FullReason),
    /// Fail closed to a normal full build WITHOUT `ALLOW_UPDATE` (insufficient dest or scratch size).
    FallbackNormalFull,
}

/// Pure state-machine transition for one top-level acceleration structure build.
pub(super) fn decide(
    prev: Option<Slot>,
    resident: Option<Resident>,
    num_descs: u32,
    raw_flags: u32,
    sizes: SizeBudget,
    every: u32,
) -> Decision {
    let want_base_flags = (raw_flags & !PERFORM_UPDATE) | ALLOW_UPDATE;
    let cadence = every.max(1);

    if let (Some(slot), Some(res)) = (prev, resident)
        && res.top
        && res.updatable
        && res.ready
    {
        if slot.num_descs != num_descs {
            return if sizes.fits_for(false) {
                Decision::FullAllowUpdate(FullReason::CountChanged)
            } else {
                Decision::FallbackNormalFull
            };
        }
        if slot.gpu != res.gpu || slot.base_flags != want_base_flags {
            return if sizes.fits_for(false) {
                Decision::FullAllowUpdate(FullReason::Incompatible)
            } else {
                Decision::FallbackNormalFull
            };
        }
        if slot.updates_since_rebuild.saturating_add(1) >= cadence {
            return if sizes.fits_for(false) {
                Decision::FullAllowUpdate(FullReason::CadenceRefresh)
            } else {
                Decision::FallbackNormalFull
            };
        }
        return if sizes.fits_for(true) {
            Decision::PerformUpdate { next_updates: slot.updates_since_rebuild + 1 }
        } else {
            Decision::FallbackNormalFull
        };
    }

    if sizes.fits_for(false) {
        Decision::FullAllowUpdate(FullReason::Initial)
    } else {
        Decision::FallbackNormalFull
    }
}

/// Slot table keyed by `guest_dest_va`.
static NEXT_SLOT_PHASE: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn stagger_phase_offset(slot_index: u64, every: u32) -> u32 {
    let cadence = every.max(1);
    (((slot_index % CADENCE_STAGGER_SLOTS) * u64::from(cadence)) / CADENCE_STAGGER_SLOTS) as u32
}

#[inline]
pub(super) fn initial_updates_since_rebuild(reason: FullReason, every: u32) -> u32 {
    match reason {
        FullReason::Initial => {
            stagger_phase_offset(NEXT_SLOT_PHASE.fetch_add(1, Ordering::Relaxed), every)
        }
        FullReason::CountChanged | FullReason::CadenceRefresh | FullReason::Incompatible => 0,
    }
}

static SLOTS: Mutex<Option<HashMap<u64, Slot>>> = Mutex::new(None);
/// Low bit is occupancy. The generation distinguishes envelopes across empty-table transitions.
static SLOTS_STATE: AtomicU64 = AtomicU64::new(0);
/// Guest and GPU VA envelopes only expand while the table is nonempty.
static GUEST_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
static GUEST_MAX: AtomicU64 = AtomicU64::new(0);
static GPU_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
static GPU_MAX: AtomicU64 = AtomicU64::new(0);

// The SLOTS mutex serializes all writers to the state and envelopes.
fn expand_envelope(min: &AtomicU64, max: &AtomicU64, start: u64, end: u64) {
    if start < min.load(Ordering::Relaxed) {
        min.store(start, Ordering::Release);
    }
    if end > max.load(Ordering::Relaxed) {
        max.store(end, Ordering::Release);
    }
}

fn advance_slots_state() {
    let state = SLOTS_STATE.load(Ordering::Relaxed);
    SLOTS_STATE.store(state.wrapping_add(1), Ordering::Release);
}

fn clear_envelopes() {
    // Publish empty before clearing the bounds. A reader that observes a
    // reset bound must see this transition when it rechecks the state.
    advance_slots_state();
    GUEST_MIN.store(u64::MAX, Ordering::Release);
    GUEST_MAX.store(0, Ordering::Release);
    GPU_MIN.store(u64::MAX, Ordering::Release);
    GPU_MAX.store(0, Ordering::Release);
}

#[inline]
pub(super) fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < a_end && b_start < b_end && a_start < b_end && b_start < a_end
}

pub(super) fn get(dest: u64) -> Option<Slot> {
    if SLOTS_STATE.load(Ordering::Acquire) & 1 == 0 {
        return None;
    }
    SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&dest).copied())
}

pub(super) fn note(dest: u64, slot: Option<Slot>) {
    if slot.is_none() && SLOTS_STATE.load(Ordering::Acquire) & 1 == 0 {
        return;
    }
    let mut guard = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = slot {
        let bytes = s.dest_bytes.max(1);
        expand_envelope(&GUEST_MIN, &GUEST_MAX, dest, dest.saturating_add(bytes));
        if s.gpu != 0 {
            expand_envelope(&GPU_MIN, &GPU_MAX, s.gpu, s.gpu.saturating_add(bytes));
        }
        let slots = guard.get_or_insert_with(HashMap::new);
        let was_empty = slots.is_empty();
        slots.insert(dest, s);
        if was_empty {
            advance_slots_state();
        }
    } else if let Some(slots) = guard.as_mut()
        && slots.remove(&dest).is_some()
        && slots.is_empty()
    {
        clear_envelopes();
    }
}

pub(super) fn cancel_recording(record_id: u64, dests: &[u64]) {
    if dests.is_empty() {
        return;
    }
    let mut guard = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slots) = guard.as_mut().filter(|slots| !slots.is_empty()) {
        for &dest in dests {
            if slots.get(&dest).is_some_and(|s| s.record_id == record_id) {
                slots.remove(&dest);
            }
        }
        if slots.is_empty() {
            clear_envelopes();
        }
    }
}

/// Stacking hazard guard (`PTLAS × shadow/gut`): if a shadow upload (`Shadow::copy` / `copy_stale`)
/// writes into any live PTLAS slot's guest VA span or host GPU VA span between frames, invalidate
/// that slot so the next TLAS build performs a safe full rebuild instead of corrupting `PERFORM_UPDATE`.
///
/// Fast path: single atomic `Acquire` load when `LARP_PTLAS` is OFF (0 lock/call overhead).
#[inline]
pub(crate) fn invalidate_shadow_upload(guest_from: u64, guest_to: u64, gpu_from: u64, gpu_to: u64) -> u64 {
    let state = SLOTS_STATE.load(Ordering::Acquire);
    if state & 1 == 0 {
        return 0;
    }
    invalidate_shadow_upload_slow(state, guest_from, guest_to, gpu_from, gpu_to)
}

#[cold]
#[inline(never)]
fn invalidate_shadow_upload_slow(state: u64, guest_from: u64, guest_to: u64, gpu_from: u64, gpu_to: u64) -> u64 {
    let guest_may = ranges_overlap(
        guest_from,
        guest_to,
        GUEST_MIN.load(Ordering::Acquire),
        GUEST_MAX.load(Ordering::Acquire),
    );
    let gpu_may = ranges_overlap(
        gpu_from,
        gpu_to,
        GPU_MIN.load(Ordering::Acquire),
        GPU_MAX.load(Ordering::Acquire),
    );
    if !guest_may && !gpu_may && SLOTS_STATE.load(Ordering::Acquire) == state {
        return 0;
    }
    let mut removed = 0u64;
    {
        let mut guard = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = guard.as_mut() {
            m.retain(|&dest, slot| {
                let bytes = slot.dest_bytes.max(1);
                let hit_guest = ranges_overlap(guest_from, guest_to, dest, dest.saturating_add(bytes));
                let hit_gpu = slot.gpu != 0
                    && ranges_overlap(gpu_from, gpu_to, slot.gpu, slot.gpu.saturating_add(bytes));
                if hit_guest || hit_gpu {
                    removed += 1;
                    false
                } else {
                    true
                }
            });
            if removed > 0 && m.is_empty() {
                clear_envelopes();
            }
        }
    }
    if removed > 0 {
        let prev = PTLAS_SHADOW_OVERLAPS.fetch_add(removed, Ordering::Relaxed);
        let total = prev + removed;
        if prev == 0 || total.is_power_of_two() || total % 64 == 0 {
            tracing::warn!(
                guest_from = format_args!("{guest_from:#x}"),
                guest_to = format_args!("{guest_to:#x}"),
                gpu_from = format_args!("{gpu_from:#x}"),
                gpu_to = format_args!("{gpu_to:#x}"),
                invalidated = removed,
                ptlas_shadow_overlaps = total,
                "PTLAS: shadow upload overlapped live TLAS dest range; invalidated slot to force safe full rebuild"
            );
        }
    }
    removed
}

// ---- Atomic counters ----

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counters {
    pub(super) ptlas_updates: u64,
    pub(super) ptlas_full_rebuilds: u64,
    pub(super) ptlas_size_fallbacks: u64,
    pub(super) ptlas_cadence_refreshes: u64,
    pub(super) ptlas_count_change_rebuilds: u64,
    pub(super) ptlas_shadow_overlaps: u64,
}

static PTLAS_UPDATES: AtomicU64 = AtomicU64::new(0);
static PTLAS_FULL_REBUILDS: AtomicU64 = AtomicU64::new(0);
static PTLAS_SIZE_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static PTLAS_CADENCE_REFRESHES: AtomicU64 = AtomicU64::new(0);
static PTLAS_COUNT_CHANGE_REBUILDS: AtomicU64 = AtomicU64::new(0);
static PTLAS_SHADOW_OVERLAPS: AtomicU64 = AtomicU64::new(0);
static SHUTDOWN_LOGGED: AtomicBool = AtomicBool::new(false);

pub(super) fn record_decision(decision: Decision) {
    match decision {
        Decision::PerformUpdate { .. } => {
            PTLAS_UPDATES.fetch_add(1, Ordering::Relaxed);
        }
        Decision::FullAllowUpdate(reason) => {
            PTLAS_FULL_REBUILDS.fetch_add(1, Ordering::Relaxed);
            match reason {
                FullReason::CadenceRefresh => {
                    PTLAS_CADENCE_REFRESHES.fetch_add(1, Ordering::Relaxed);
                }
                FullReason::CountChanged => {
                    PTLAS_COUNT_CHANGE_REBUILDS.fetch_add(1, Ordering::Relaxed);
                }
                FullReason::Initial | FullReason::Incompatible => {}
            }
        }
        Decision::FallbackNormalFull => {
            PTLAS_SIZE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(super) fn record_size_fallback() {
    PTLAS_SIZE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn snapshot_counters() -> Counters {
    Counters {
        ptlas_updates: PTLAS_UPDATES.load(Ordering::Relaxed),
        ptlas_full_rebuilds: PTLAS_FULL_REBUILDS.load(Ordering::Relaxed),
        ptlas_size_fallbacks: PTLAS_SIZE_FALLBACKS.load(Ordering::Relaxed),
        ptlas_cadence_refreshes: PTLAS_CADENCE_REFRESHES.load(Ordering::Relaxed),
        ptlas_count_change_rebuilds: PTLAS_COUNT_CHANGE_REBUILDS.load(Ordering::Relaxed),
        ptlas_shadow_overlaps: PTLAS_SHADOW_OVERLAPS.load(Ordering::Relaxed),
    }
}

/// Logs persistent TLAS counters once at shutdown (when PTLAS is enabled or any counter is nonzero).
pub(super) fn log_shutdown() {
    let c = snapshot_counters();
    let any = c.ptlas_updates
        | c.ptlas_full_rebuilds
        | c.ptlas_size_fallbacks
        | c.ptlas_cadence_refreshes
        | c.ptlas_count_change_rebuilds
        | c.ptlas_shadow_overlaps;
    if (!enabled() && any == 0) || SHUTDOWN_LOGGED.swap(true, Ordering::AcqRel) {
        return;
    }
    tracing::info!(
        rebuild_every = rebuild_every(),
        ptlas_updates = c.ptlas_updates,
        ptlas_full_rebuilds = c.ptlas_full_rebuilds,
        ptlas_size_fallbacks = c.ptlas_size_fallbacks,
        ptlas_cadence_refreshes = c.ptlas_cadence_refreshes,
        ptlas_count_change_rebuilds = c.ptlas_count_change_rebuilds,
        ptlas_shadow_overlaps = c.ptlas_shadow_overlaps,
        "host ray tracing: persistent TLAS (LARP_PTLAS) shutdown counters"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    static SLOT_TESTS: Mutex<()> = Mutex::new(());

    fn generous_sizes() -> SizeBudget {
        SizeBudget {
            dest_size: Some(1 << 20),
            scratch_size: Some(1 << 20),
            result_bytes: 256 << 10,
            build_scratch_bytes: 128 << 10,
            update_scratch_bytes: 64 << 10,
        }
    }

    fn resident(gpu: u64) -> Resident {
        Resident { top: true, updatable: true, gpu, ready: true }
    }

    #[test]
    fn rebuild_cadence_defaults_and_clamps() {
        for (input, expected) in [(None, 30), (Some("invalid"), 30), (Some("0"), 1), (Some("15"), 15), (Some("999999"), 10_000)] {
            assert_eq!(parse_rebuild_every(input), expected);
        }
    }

    #[test]
    fn ptlas_defaults_on_and_honors_opt_out() {
        const EXPECTED: &str = "LARP_TEST_PTLAS_EXPECTED";
        if let Ok(expected) = std::env::var(EXPECTED) {
            assert_eq!(enabled(), expected == "on");
            return;
        }
        for setting in [None, Some("0"), Some("oFf"), Some(" false "), Some("no")] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "rt::ptlas::tests::ptlas_defaults_on_and_honors_opt_out"]);
            if let Some(setting) = setting {
                child.env("LARP_PTLAS", setting).env(EXPECTED, "off");
            } else {
                child.env_remove("LARP_PTLAS").env(EXPECTED, "on");
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "PTLAS {setting:?}: {}", String::from_utf8_lossy(&output.stdout));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
    }

    #[test]
    fn initial_then_perform_update_then_cadence_refresh() {
        let sizes = generous_sizes();
        let gpu = 0x1_0000_0000;
        let raw_flags = 0x4; // PREFER_FAST_TRACE, no ALLOW_UPDATE

        // Frame 0: initial build -> FullAllowUpdate(Initial).
        let d0 = decide(None, None, 2829, raw_flags, sizes, 4);
        assert_eq!(d0, Decision::FullAllowUpdate(FullReason::Initial));
        let mut slot = Slot {
            num_descs: 2829,
            base_flags: raw_flags | ALLOW_UPDATE,
            gpu,
            dest_bytes: 256 << 10,
            updates_since_rebuild: 0,
            record_id: 1,
        };

        // Frames 1, 2, 3: 3 consecutive PERFORM_UPDATEs (every = 4 -> 1 full + 3 updates).
        for expected_updates in 1..=3 {
            let d = decide(Some(slot), Some(resident(gpu)), 2829, raw_flags, sizes, 4);
            assert_eq!(d, Decision::PerformUpdate { next_updates: expected_updates });
            slot.updates_since_rebuild = expected_updates;
        }

        // Frame 4: cadence expired (3 + 1 >= 4) -> FullAllowUpdate(CadenceRefresh).
        let d4 = decide(Some(slot), Some(resident(gpu)), 2829, raw_flags, sizes, 4);
        assert_eq!(d4, Decision::FullAllowUpdate(FullReason::CadenceRefresh));
    }

    #[test]
    fn num_descs_change_triggers_full_rebuild() {
        let sizes = generous_sizes();
        let gpu = 0x2_0000_0000;
        let slot = Slot {
            num_descs: 2829,
            base_flags: 0x4 | ALLOW_UPDATE,
            gpu,
            dest_bytes: 256 << 10,
            updates_since_rebuild: 2,
            record_id: 10,
        };
        assert_eq!(
            decide(Some(slot), Some(resident(gpu)), 2830, 0x4, sizes, 30),
            Decision::FullAllowUpdate(FullReason::CountChanged)
        );
        assert_eq!(
            decide(Some(slot), Some(resident(gpu)), 2806, 0x4, sizes, 30),
            Decision::FullAllowUpdate(FullReason::CountChanged)
        );
    }

    #[test]
    fn incompatible_flags_gpu_or_unready_resident_forces_full_rebuild() {
        let sizes = generous_sizes();
        let gpu = 0x3_0000_0000;
        let slot = Slot {
            num_descs: 2829,
            base_flags: 0x4 | ALLOW_UPDATE,
            gpu,
            dest_bytes: 256 << 10,
            updates_since_rebuild: 1,
            record_id: 20,
        };
        // Different preference flag (0x8 FAST_BUILD vs 0x4 FAST_TRACE) -> Incompatible.
        assert_eq!(
            decide(Some(slot), Some(resident(gpu)), 2829, 0x8, sizes, 30),
            Decision::FullAllowUpdate(FullReason::Incompatible)
        );
        // Moved GPU VA -> Incompatible.
        assert_eq!(
            decide(Some(slot), Some(resident(gpu + 0x1000)), 2829, 0x4, sizes, 30),
            Decision::FullAllowUpdate(FullReason::Incompatible)
        );
        // Negative controls: resident not ready / not updatable / not top -> Initial rebuild.
        assert_eq!(
            decide(Some(slot), Some(Resident { ready: false, ..resident(gpu) }), 2829, 0x4, sizes, 30),
            Decision::FullAllowUpdate(FullReason::Initial)
        );
        assert_eq!(
            decide(Some(slot), Some(Resident { updatable: false, ..resident(gpu) }), 2829, 0x4, sizes, 30),
            Decision::FullAllowUpdate(FullReason::Initial)
        );
        assert_eq!(
            decide(Some(slot), Some(Resident { top: false, ..resident(gpu) }), 2829, 0x4, sizes, 30),
            Decision::FullAllowUpdate(FullReason::Initial)
        );
    }

    #[test]
    fn insufficient_dest_or_scratch_size_fails_closed_to_normal_full_build() {
        let gpu = 0x4_0000_0000;
        let slot = Slot {
            num_descs: 2829,
            base_flags: 0x4 | ALLOW_UPDATE,
            gpu,
            dest_bytes: 256 << 10,
            updates_since_rebuild: 1,
            record_id: 30,
        };

        // Negative control 1: dest_size < ResultDataMaxSizeInBytes on initial build.
        let short_dest = SizeBudget { dest_size: Some((256 << 10) - 1), ..generous_sizes() };
        assert_eq!(decide(None, None, 2829, 0x4, short_dest, 30), Decision::FallbackNormalFull);
        // And on attempted update:
        assert_eq!(
            decide(Some(slot), Some(resident(gpu)), 2829, 0x4, short_dest, 30),
            Decision::FallbackNormalFull
        );

        // Negative control 2: scratch_size < UpdateScratchDataSizeInBytes.
        let short_update_scratch = SizeBudget {
            scratch_size: Some((64 << 10) - 1),
            build_scratch_bytes: 32 << 10,
            update_scratch_bytes: 64 << 10,
            ..generous_sizes()
        };
        assert_eq!(
            decide(Some(slot), Some(resident(gpu)), 2829, 0x4, short_update_scratch, 30),
            Decision::FallbackNormalFull
        );
        assert_eq!(
            decide(None, None, 2829, 0x4, short_update_scratch, 30),
            Decision::FallbackNormalFull
        );

        // Negative control 3: scratch_size fits UpdateScratchDataSizeInBytes (64 KiB)
        // but NOT BuildScratchDataSizeInBytes (128 KiB):
        // - Update succeeds (only needs update scratch!)
        // - Full rebuild (initial / count change / cadence) fails closed!
        let update_only_scratch = SizeBudget {
            scratch_size: Some(64 << 10),
            build_scratch_bytes: 128 << 10,
            update_scratch_bytes: 64 << 10,
            ..generous_sizes()
        };
        assert_eq!(
            decide(Some(slot), Some(resident(gpu)), 2829, 0x4, update_only_scratch, 30),
            Decision::PerformUpdate { next_updates: 2 }
        );
        assert_eq!(
            decide(None, None, 2829, 0x4, update_only_scratch, 30),
            Decision::FallbackNormalFull
        );
        assert_eq!(
            decide(Some(slot), Some(resident(gpu)), 2830, 0x4, update_only_scratch, 30),
            Decision::FallbackNormalFull
        );
        assert_eq!(
            decide(
                Some(Slot { updates_since_rebuild: 29, ..slot }),
                Some(resident(gpu)),
                2829,
                0x4,
                update_only_scratch,
                30
            ),
            Decision::FallbackNormalFull
        );
    }

    #[test]
    fn slot_store_rollback_and_counters_track_transitions() {
        let _serial = SLOT_TESTS.lock().unwrap();
        let dest_a = 0xDEAD_BEEF_0000_1000;
        let dest_b = 0xDEAD_BEEF_0000_2000;
        let rec1 = 900_001;
        let rec2 = 900_002;
        note(dest_a, Some(Slot { num_descs: 10, base_flags: 0x5, gpu: 0x1000, dest_bytes: 4096, updates_since_rebuild: 0, record_id: rec1 }));
        note(dest_b, Some(Slot { num_descs: 10, base_flags: 0x5, gpu: 0x2000, dest_bytes: 4096, updates_since_rebuild: 0, record_id: rec2 }));
        cancel_recording(rec1, &[dest_a, dest_b]);
        assert!(get(dest_a).is_none(), "discarded recording must drop its own slot");
        assert_eq!(get(dest_b).map(|s| s.record_id), Some(rec2), "newer owner must survive rollback");
        note(dest_b, None);

        let before = snapshot_counters();
        record_decision(Decision::FullAllowUpdate(FullReason::Initial));
        record_decision(Decision::PerformUpdate { next_updates: 1 });
        record_decision(Decision::FullAllowUpdate(FullReason::CountChanged));
        record_decision(Decision::FullAllowUpdate(FullReason::CadenceRefresh));
        record_decision(Decision::FallbackNormalFull);
        let after = snapshot_counters();
        assert_eq!(after.ptlas_updates - before.ptlas_updates, 1);
        assert_eq!(after.ptlas_full_rebuilds - before.ptlas_full_rebuilds, 3);
        assert_eq!(after.ptlas_count_change_rebuilds - before.ptlas_count_change_rebuilds, 1);
        assert_eq!(after.ptlas_cadence_refreshes - before.ptlas_cadence_refreshes, 1);
        assert_eq!(after.ptlas_size_fallbacks - before.ptlas_size_fallbacks, 1);
    }

    /// Real D3D12 hardware smoke test: builds a BLAS + persistent TLAS with `ALLOW_UPDATE`,
    /// then updates the TLAS in place (`PERFORM_UPDATE`) with a mutated instance transform
    /// and explicit UAV barrier ordering. Skips cleanly without a DXR adapter unless
    /// `LARP_TEST_REQUIRE_DXR=1`.
    #[test]
    fn hw_ptlas_allow_update_and_in_place_perform_update() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32_FLOAT, DXGI_SAMPLE_DESC};
        use windows::core::Interface;
        use crate::hostmem::Pool;

        let require = std::env::var("LARP_TEST_REQUIRE_DXR").as_deref() == Ok("1");
        let Some(host) = crate::host::host() else {
            assert!(!require, "no D3D12 adapter");
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: D3D12 writes the options struct passed by address.
        let rt = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if rt.is_err() || options.RaytracingTier == D3D12_RAYTRACING_TIER_NOT_SUPPORTED {
            assert!(!require, "no DXR device");
            eprintln!("skip: no DXR device available");
            return;
        }
        let device: ID3D12Device5 = host.device.cast().expect("DXR device");
        let make_as = |size: u64| -> (ID3D12Resource, u64) {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    None,
                    &mut res,
                )
            }
            .expect("create RTAS buffer");
            let res = res.expect("RTAS buffer");
            let gpu = unsafe { res.GetGPUVirtualAddress() };
            (res, gpu)
        };

        // 1. Triangle BLAS
        let (verts, vptr) = host.upload_buffer(Pool::Bind, 36).expect("triangle upload");
        let xyz = [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        unsafe { std::ptr::copy_nonoverlapping(xyz.as_ptr().cast::<u8>(), vptr, 36) };
        let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexCount: 3,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: unsafe { verts.GetGPUVirtualAddress() },
                        StrideInBytes: 12,
                    },
                    ..Default::default()
                },
            },
        };
        let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &geom },
        };
        let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info) };
        assert!(blas_info.ResultDataMaxSizeInBytes > 0);
        let (_blas_res, blas_gpu) = make_as(blas_info.ResultDataMaxSizeInBytes);

        // 2. Two instance descriptors (frame 0 at x=0, frame 1 translated to x=2.0)
        let write_instance = |dst: *mut u8, tx: f32| {
            let mut inst = [0u32; 16];
            inst[0] = 1.0f32.to_bits();
            inst[3] = tx.to_bits();
            inst[5] = 1.0f32.to_bits();
            inst[10] = 1.0f32.to_bits();
            inst[12] = 0xff << 24;
            inst[14] = blas_gpu as u32;
            inst[15] = (blas_gpu >> 32) as u32;
            unsafe { std::ptr::copy_nonoverlapping(inst.as_ptr().cast::<u8>(), dst, 64) };
        };
        let (inst0, p0) = host.upload_buffer(Pool::Bind, 64).expect("inst0");
        let (inst1, p1) = host.upload_buffer(Pool::Bind, 64).expect("inst1");
        write_instance(p0, 0.0);
        write_instance(p1, 2.0);
        let inst0_gpu = unsafe { inst0.GetGPUVirtualAddress() };
        let inst1_gpu = unsafe { inst1.GetGPUVirtualAddress() };

        // 3. Query ALLOW_UPDATE TLAS prebuild info and validate state-machine decisions
        let tlas_build_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: inst0_gpu },
        };
        let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_build_inputs, &mut tlas_info) };
        assert!(tlas_info.ResultDataMaxSizeInBytes > 0);
        let (_tlas_res, tlas_gpu) = make_as(tlas_info.ResultDataMaxSizeInBytes);
        let scratch_len = blas_info
            .ScratchDataSizeInBytes
            .max(tlas_info.ScratchDataSizeInBytes)
            .max(tlas_info.UpdateScratchDataSizeInBytes)
            .max(256);
        let scratch = host.uav_buffer(Pool::Bind, scratch_len).expect("scratch");
        let scratch_gpu = unsafe { scratch.GetGPUVirtualAddress() };

        let budget = SizeBudget {
            dest_size: Some(tlas_info.ResultDataMaxSizeInBytes),
            scratch_size: Some(scratch_len),
            result_bytes: tlas_info.ResultDataMaxSizeInBytes,
            build_scratch_bytes: tlas_info.ScratchDataSizeInBytes,
            update_scratch_bytes: tlas_info.UpdateScratchDataSizeInBytes,
        };
        let raw_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0 as u32;
        assert_eq!(decide(None, None, 1, raw_flags, budget, 30), Decision::FullAllowUpdate(FullReason::Initial));
        let slot = Slot {
            num_descs: 1,
            base_flags: raw_flags | ALLOW_UPDATE,
            gpu: tlas_gpu,
            dest_bytes: tlas_info.ResultDataMaxSizeInBytes.max(256),
            updates_since_rebuild: 0,
            record_id: 1,
        };
        assert_eq!(
            decide(
                Some(slot),
                Some(Resident { top: true, updatable: true, gpu: tlas_gpu, ready: true }),
                1,
                raw_flags,
                budget,
                30,
            ),
            Decision::PerformUpdate { next_updates: 1 }
        );

        // 4. Record BLAS -> UAV barrier -> TLAS ALLOW_UPDATE -> UAV barrier -> TLAS in-place PERFORM_UPDATE
        let list = host.new_list().expect("list");
        let l4: ID3D12GraphicsCommandList4 = list.list().cast().expect("cl4");
        list.mark_work();
        unsafe {
            l4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: blas_gpu,
                    Inputs: blas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch_gpu,
                },
                None,
            );
            crate::barriers::t4_order_builds(list.list());
            l4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: tlas_gpu,
                    Inputs: tlas_build_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch_gpu,
                },
                None,
            );
            crate::barriers::t4_order_builds(list.list());
            let tlas_update_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                    | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE
                    | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: inst1_gpu },
                ..tlas_build_inputs
            };
            l4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: tlas_gpu,
                    Inputs: tlas_update_inputs,
                    SourceAccelerationStructureData: tlas_gpu,
                    ScratchAccelerationStructureData: scratch_gpu,
                },
                None,
            );
            crate::barriers::t4_order_builds(list.list());
        }
        list.close();
        host.wait_for_t4_test(&[&list]);
        eprintln!(
            "hw_ptlas: ALLOW_UPDATE full build + UAV barrier + in-place PERFORM_UPDATE succeeded (result={} B, build_scratch={} B, update_scratch={} B)",
            tlas_info.ResultDataMaxSizeInBytes,
            tlas_info.ScratchDataSizeInBytes,
            tlas_info.UpdateScratchDataSizeInBytes,
        );
    }

    #[test]
    fn ptlas_stand_in_keeps_all_instances_non_null_across_flips() {
        // 1. INSTANCES_PTLAS HLSL compiles cleanly.
        assert!(
            super::super::compile_compute_blob("ptlas instances", INSTANCES_PTLAS).is_some(),
            "INSTANCES_PTLAS compute shader must compile cleanly"
        );
        // 2. Fail-closed activation gate: never activate without a non-zero inert BLAS GPU VA.
        assert!(!can_activate(false, Some(0xDEAD_0000)));
        assert!(!can_activate(true, None));
        assert!(!can_activate(true, Some(0)));
        assert!(can_activate(true, Some(0xDEAD_0000)));

        // 3. Active -> Missing (inactive) -> Null (inactive) -> Active translation keeps BLAS != 0.
        let inert_gpu: u64 = 0x0000_0001_2345_0000;
        let real_gpu: u64 = 0x0000_0002_ABCD_0000;
        let title_blas: u64 = 0x0000_0000_8888_0000;
        let active_d3 = [0xFF00_0007u32, 0xC000_0001u32, title_blas as u32, (title_blas >> 32) as u32];

        // Hit (active): preserves mask, writes host BLAS GPU VA, strips high title flags.
        let (out_hit, copy_hit, missed_hit) =
            translate_instance_word3(active_d3, Some((real_gpu, 42)), inert_gpu);
        assert_eq!(out_hit[0], 0xFF00_0007);
        assert_eq!(out_hit[1], 0x0000_0001);
        assert_eq!(u64::from(out_hit[2]) | (u64::from(out_hit[3]) << 32), real_gpu);
        assert_eq!(copy_hit, 42);
        assert!(!missed_hit);

        // Miss (active -> inactive): zeroes mask, writes non-null inert BLAS, counts miss.
        let (out_miss, copy_miss, missed_miss) = translate_instance_word3(active_d3, None, inert_gpu);
        assert_eq!(out_miss[0] >> 24, 0, "miss must zero InstanceMask");
        assert_eq!(out_miss[0] & 0x00FF_FFFF, 7, "InstanceID preserved");
        assert_eq!(u64::from(out_miss[2]) | (u64::from(out_miss[3]) << 32), inert_gpu);
        assert_eq!(copy_miss, u32::MAX);
        assert!(missed_miss);

        // Null title BLAS (inactive): zeroes mask, writes non-null inert BLAS, does not count miss.
        let null_d3 = [0xFF00_0009u32, 0, 0, 0];
        let (out_null, copy_null, missed_null) = translate_instance_word3(null_d3, None, inert_gpu);
        assert_eq!(out_null[0] >> 24, 0, "null BLAS must zero InstanceMask");
        assert_eq!(u64::from(out_null[2]) | (u64::from(out_null[3]) << 32), inert_gpu);
        assert_eq!(copy_null, u32::MAX);
        assert!(!missed_null);

        // State machine continues promoting steady-count frames cleanly to PERFORM_UPDATE.
        let sizes = generous_sizes();
        let tlas_gpu = 0x5_0000_0000;
        let mut slot = Slot {
            num_descs: 1,
            base_flags: 0x8 | ALLOW_UPDATE,
            gpu: tlas_gpu,
            dest_bytes: 256 << 10,
            updates_since_rebuild: 0,
            record_id: 1,
        };
        for expected in 1..=3 {
            assert_eq!(
                decide(Some(slot), Some(resident(tlas_gpu)), 1, 0x8, sizes, 30),
                Decision::PerformUpdate { next_updates: expected }
            );
            slot.updates_since_rebuild = expected;
        }
    }

    /// Real GB202 / DXR hardware control: runs the actual `INSTANCES_PTLAS` compute shader +
    /// `build_inert_blas` across an active -> missing (inactive) -> null (inactive) -> active
    /// `PERFORM_UPDATE` sequence (with D3D12 Debug Layer + GBV when available), and confirms the
    /// negative control that stock `INSTANCES` emits a null `0` BLAS pointer on a table miss.
    #[test]
    fn hw_ptlas_active_inactive_active_flips_with_inert_stand_in() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32_FLOAT, DXGI_SAMPLE_DESC};
        use crate::hostmem::Pool;

        const CHILD: &str = "LARP_TEST_PTLAS_FLIPS_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let mut layer: Option<ID3D12Debug> = None;
            let has_debug = unsafe { D3D12GetDebugInterface(&mut layer).is_ok() && layer.is_some() };
            let status = std::process::Command::new(std::env::current_exe().expect("test executable"))
                .args([
                    "--exact",
                    "rt::ptlas::tests::hw_ptlas_active_inactive_active_flips_with_inert_stand_in",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("LARP_PTLAS", "1")
                .env("LARP_D3D12_DEBUG", if has_debug { "1" } else { "0" })
                .env("LARP_D3D12_GBV", if has_debug { "1" } else { "0" })
                .status()
                .expect("PTLAS flip hardware test child");
            assert!(status.success());
            return;
        }

        let require = std::env::var("LARP_TEST_REQUIRE_DXR").as_deref() == Ok("1");
        let Some(host) = crate::host::host() else {
            assert!(!require, "no D3D12 adapter");
            eprintln!("skip: no D3D12 adapter available");
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        let rt = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if rt.is_err() || options.RaytracingTier == D3D12_RAYTRACING_TIER_NOT_SUPPORTED {
            assert!(!require, "no DXR device");
            eprintln!("skip: no DXR device available");
            return;
        }
        let device: ID3D12Device5 = host.device.cast().expect("DXR device");
        let info_queue = host.device.cast::<ID3D12InfoQueue>().ok();
        if let Some(q) = &info_queue {
            unsafe { q.ClearStoredMessages() };
        }

        // 1. Build real triangle BLAS and real inert stand-in BLAS.
        let (verts, vptr) = host.upload_buffer(Pool::Bind, 36).expect("triangle upload");
        let xyz = [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        unsafe { std::ptr::copy_nonoverlapping(xyz.as_ptr().cast::<u8>(), vptr, 36) };
        let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexCount: 3,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: unsafe { verts.GetGPUVirtualAddress() },
                        StrideInBytes: 12,
                    },
                    ..Default::default()
                },
            },
        };
        let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &geom },
        };
        let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info) };
        assert!(blas_info.ResultDataMaxSizeInBytes > 0);
        let make_as = |size: u64| -> (ID3D12Resource, u64) {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    None,
                    &mut res,
                )
            }
            .expect("create RTAS buffer");
            let res = res.expect("RTAS buffer");
            let gpu = unsafe { res.GetGPUVirtualAddress() };
            (res, gpu)
        };
        let (_real_blas, real_blas_gpu) = make_as(blas_info.ResultDataMaxSizeInBytes);
        let (_inert_blas, inert_blas_gpu) =
            build_inert_blas(host, &device).expect("build_inert_blas must succeed on DXR adapter");
        assert_ne!(inert_blas_gpu, 0);

        // Compile both INSTANCES_PTLAS and stock INSTANCES passes.
        let ptlas_pass = super::super::pass(
            &host.device,
            "ptlas instances",
            INSTANCES_PTLAS,
            &super::super::INSTANCES_PTLAS_ROOT,
        )
        .expect("compile INSTANCES_PTLAS pass");
        let stock_pass = super::super::pass(
            &host.device,
            "stock instances",
            super::super::INSTANCES,
            &super::super::INSTANCES_ROOT,
        )
        .expect("compile stock INSTANCES pass");

        // Build real triangle BLAS once.
        let blas_scratch = host.uav_buffer(Pool::Bind, blas_info.ScratchDataSizeInBytes.max(256)).expect("blas scratch");
        let init_list = host.new_list().expect("init blas list");
        let init_l4: ID3D12GraphicsCommandList4 = init_list.list().cast().expect("cl4");
        init_list.mark_work();
        unsafe {
            init_l4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: real_blas_gpu,
                    Inputs: blas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: blas_scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            crate::barriers::t4_order_builds(init_list.list());
        }
        init_list.close();
        host.wait_for_t4_test(&[&init_list]);

        // Prebuild TLAS with ALLOW_UPDATE.
        let tlas_inputs_probe = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: real_blas_gpu },
        };
        let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs_probe, &mut tlas_info) };
        let (_tlas_res, tlas_gpu) = make_as(tlas_info.ResultDataMaxSizeInBytes);
        let tlas_scratch = host
            .uav_buffer(
                Pool::Bind,
                tlas_info.ScratchDataSizeInBytes.max(tlas_info.UpdateScratchDataSizeInBytes).max(256),
            )
            .expect("tlas scratch");
        let tlas_scratch_gpu = unsafe { tlas_scratch.GetGPUVirtualAddress() };

        // Shared buffers for the translation shader & readback verification.
        let title_blas: u64 = 0x0000_0000_4444_0000;
        let (src_buf, src_ptr) = host.upload_buffer(Pool::Bind, 64).expect("src instance");
        let (tbl_buf, tbl_ptr) = host.upload_buffer(Pool::Bind, 16).expect("live table");
        let (cpy_buf, cpy_ptr) = host.upload_buffer(Pool::Bind, 16).expect("copies table");
        let (out_uav, out_read) = (
            host.uav_buffer(Pool::Bind, 64).expect("out uav"),
            host.shared_buffer(Pool::Bind, 64).expect("out readback"),
        );
        let (miss_uav, miss_read) = (
            host.uav_buffer(Pool::Bind, 16).expect("miss uav"),
            host.shared_buffer(Pool::Bind, 16).expect("miss readback"),
        );
        let (arr_uav, arr_read) = (
            host.uav_buffer(Pool::Bind, 16).expect("arr uav"),
            host.shared_buffer(Pool::Bind, 16).expect("arr readback"),
        );
        let (zero_up, zero_ptr) = host.upload_buffer(Pool::Bind, 16).expect("zero");
        unsafe { std::ptr::write_bytes(zero_ptr, 0, 16) };
        // Populate 1-entry lookup table: title_blas -> real_blas_gpu, copy offset = 42.
        unsafe {
            let entry: [u64; 2] = [title_blas, real_blas_gpu];
            std::ptr::copy_nonoverlapping(entry.as_ptr().cast::<u8>(), tbl_ptr, 16);
            cpy_ptr.cast::<u32>().write_volatile(42);
        }
        let zero_miss = host.new_list().expect("zero misses");
        zero_miss.mark_work();
        unsafe { zero_miss.list().CopyBufferRegion(&miss_uav, 0, &zero_up, 0, 16) };
        zero_miss.close();
        host.wait_for_t4_test(&[&zero_miss]);

        let write_src = |blas_addr: u64, tx: f32| {
            let mut inst = [0u32; 16];
            inst[0] = 1.0f32.to_bits();
            inst[3] = tx.to_bits();
            inst[5] = 1.0f32.to_bits();
            inst[10] = 1.0f32.to_bits();
            inst[12] = (0xff << 24) | 7;
            inst[14] = blas_addr as u32;
            inst[15] = (blas_addr >> 32) as u32;
            unsafe { std::ptr::copy_nonoverlapping(inst.as_ptr().cast::<u8>(), src_ptr, 64) };
        };

        let run_step = |use_ptlas_shader: bool, entries: u32, perform_update: Option<bool>| -> ([u32; 16], u32, u32) {
            let list = host.new_list().expect("step list");
            let l4: ID3D12GraphicsCommandList4 = list.list().cast().expect("cl4");
            list.mark_work();
            unsafe {
                let common = D3D12_RESOURCE_STATE_COMMON;
                let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                let csrc = D3D12_RESOURCE_STATE_COPY_SOURCE;
                list.list().ResourceBarrier(&[
                    crate::host::transition(&out_uav, common, uav),
                    crate::host::transition(&miss_uav, common, uav),
                    crate::host::transition(&arr_uav, common, uav),
                ]);
                if use_ptlas_shader {
                    ptlas_pass.bind(&list);
                    let c = [1u32, entries, 0u32, 0u32, inert_blas_gpu as u32, (inert_blas_gpu >> 32) as u32];
                    list.list().SetComputeRoot32BitConstants(0, 6, c.as_ptr().cast(), 0);
                } else {
                    stock_pass.bind(&list);
                    let c = [1u32, entries, 0u32, 0u32];
                    list.list().SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                }
                list.list().SetComputeRootShaderResourceView(1, src_buf.GetGPUVirtualAddress());
                list.list().SetComputeRootShaderResourceView(2, tbl_buf.GetGPUVirtualAddress());
                list.list().SetComputeRootShaderResourceView(3, cpy_buf.GetGPUVirtualAddress());
                list.list().SetComputeRootUnorderedAccessView(4, out_uav.GetGPUVirtualAddress());
                list.list().SetComputeRootUnorderedAccessView(5, miss_uav.GetGPUVirtualAddress());
                list.list().SetComputeRootUnorderedAccessView(6, arr_uav.GetGPUVirtualAddress());
                list.list().Dispatch(1, 1, 1);
                list.list().ResourceBarrier(&[
                    crate::host::transition(&out_uav, uav, srv),
                    crate::host::transition(&miss_uav, uav, csrc),
                    crate::host::transition(&arr_uav, uav, csrc),
                ]);
                if let Some(is_update) = perform_update {
                    let mut flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
                    if is_update {
                        flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
                    }
                    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: tlas_gpu,
                        SourceAccelerationStructureData: if is_update { tlas_gpu } else { 0 },
                        ScratchAccelerationStructureData: tlas_scratch_gpu,
                        Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                            Flags: flags,
                            NumDescs: 1,
                            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                                InstanceDescs: out_uav.GetGPUVirtualAddress(),
                            },
                        },
                    };
                    l4.BuildRaytracingAccelerationStructure(&desc, None);
                    crate::barriers::t4_order_builds(list.list());
                }
                list.list().ResourceBarrier(&[crate::host::transition(&out_uav, srv, csrc)]);
                list.list().CopyBufferRegion(&out_read.0, 0, &out_uav, 0, 64);
                list.list().CopyBufferRegion(&miss_read.0, 0, &miss_uav, 0, 4);
                list.list().CopyBufferRegion(&arr_read.0, 0, &arr_uav, 0, 4);
                list.list().ResourceBarrier(&[
                    crate::host::transition(&out_uav, csrc, common),
                    crate::host::transition(&miss_uav, csrc, common),
                    crate::host::transition(&arr_uav, csrc, common),
                ]);
            }
            list.close();
            host.wait_for_t4_test(&[&list]);
            let mut out = [0u32; 16];
            unsafe {
                std::ptr::copy_nonoverlapping(out_read.1, out.as_mut_ptr().cast::<u8>(), 64);
                (out, miss_read.1.cast::<u32>().read_volatile(), arr_read.1.cast::<u32>().read_volatile())
            }
        };

        // Frame 0: Full ALLOW_UPDATE build (active BLAS present in Live table).
        write_src(title_blas, 0.0);
        let (f0, m0, c0) = run_step(true, 1, Some(false));
        assert_eq!(u64::from(f0[14]) | (u64::from(f0[15]) << 32), real_blas_gpu);
        assert_eq!(f0[12] >> 24, 0xFF);
        assert_eq!(m0, 0);
        assert_eq!(c0, 42);

        // Frame 1: PERFORM_UPDATE active -> inactive (BLAS missing from Live table -> inert stand-in).
        write_src(title_blas, 1.0);
        let (f1, m1, c1) = run_step(true, 0, Some(true));
        assert_eq!(u64::from(f1[14]) | (u64::from(f1[15]) << 32), inert_blas_gpu);
        assert_eq!(f1[12] >> 24, 0x00);
        assert_eq!(m1, 1);
        assert_eq!(c1, u32::MAX);

        // Frame 2: PERFORM_UPDATE inactive -> inactive (title passes null 0 BLAS -> inert stand-in).
        write_src(0, 2.0);
        let (f2, m2, c2) = run_step(true, 1, Some(true));
        assert_eq!(u64::from(f2[14]) | (u64::from(f2[15]) << 32), inert_blas_gpu);
        assert_eq!(f2[12] >> 24, 0x00);
        assert_eq!(m2, 1);
        assert_eq!(c2, u32::MAX);

        // Frame 3: PERFORM_UPDATE inactive -> active (BLAS returns to Live table -> real BLAS).
        write_src(title_blas, 3.0);
        let (f3, m3, c3) = run_step(true, 1, Some(true));
        assert_eq!(u64::from(f3[14]) | (u64::from(f3[15]) << 32), real_blas_gpu);
        assert_eq!(f3[12] >> 24, 0xFF);
        assert_eq!(m3, 1);
        assert_eq!(c3, 42);

        // Negative control: stock INSTANCES without stand-in writes null 0 BLAS on table miss!
        write_src(title_blas, 4.0);
        let (neg, _, _) = run_step(false, 0, None);
        assert_eq!(
            u64::from(neg[14]) | (u64::from(neg[15]) << 32),
            0,
            "negative control: stock INSTANCES without stand-in writes null BLAS (0) on miss"
        );
        assert_eq!(neg[12] >> 24, 0x00);

        // Verify zero D3D12 Debug Layer / GBV errors or corruptions.
        let mut debug_errors = 0u64;
        if let Some(q) = &info_queue {
            unsafe {
                let count = q.GetNumStoredMessages();
                for i in 0..count {
                    let mut len = 0usize;
                    if q.GetMessage(i, None, &mut len).is_ok() && len > 0 {
                        let mut buf = vec![0u8; len];
                        let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                        if q.GetMessage(i, Some(msg), &mut len).is_ok() {
                            let sev = (*msg).Severity;
                            if sev == D3D12_MESSAGE_SEVERITY_CORRUPTION || sev == D3D12_MESSAGE_SEVERITY_ERROR {
                                let text = std::ffi::CStr::from_ptr((*msg).pDescription.cast())
                                    .to_string_lossy();
                                eprintln!("D3D12 debug error [{:?}]: {}", (*msg).ID, text);
                                debug_errors += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(debug_errors, 0, "D3D12 Debug Layer / GBV reported errors during PTLAS active<->inactive flips");
        eprintln!(
            "hw_ptlas_flips: 4-frame active->miss(inert)->null(inert)->active PERFORM_UPDATE passed (inert_blas={inert_blas_gpu:#x}, debug_layer={}, debug_errors=0) + stock negative control confirmed null BLAS",
            info_queue.is_some(),
        );
    }

    #[test]
    fn shadow_upload_overlap_invalidates_ptlas_slot_and_forces_full_rebuild() {
        let _serial = SLOT_TESTS.lock().unwrap();
        let dest_guest = 0x0000_7A00_0010_0000u64;
        let dest_gpu = 0x0000_0009_4000_0000u64;
        let dest_bytes = 0x4_0000u64; // 256 KiB
        let sizes = generous_sizes();
        let raw_flags = 0x4;

        // Clean any prior test state for our unique test address.
        note(dest_guest, None);
        let c0 = snapshot_counters();

        // Register a live PTLAS slot.
        let live_slot = Slot {
            num_descs: 512,
            base_flags: raw_flags | ALLOW_UPDATE,
            gpu: dest_gpu,
            dest_bytes,
            updates_since_rebuild: 3,
            record_id: 777_001,
        };
        note(dest_guest, Some(live_slot));
        assert_eq!(
            decide(get(dest_guest), Some(resident(dest_gpu)), 512, raw_flags, sizes, 30),
            Decision::PerformUpdate { next_updates: 4 }
        );

        // Adjacent boundary intervals (strictly before / strictly after) must NOT false-positive.
        assert_eq!(
            invalidate_shadow_upload(dest_guest - 4096, dest_guest, dest_gpu - 4096, dest_gpu),
            0
        );
        assert_eq!(
            invalidate_shadow_upload(
                dest_guest + dest_bytes,
                dest_guest + dest_bytes + 4096,
                dest_gpu + dest_bytes,
                dest_gpu + dest_bytes + 4096,
            ),
            0
        );
        assert!(get(dest_guest).is_some(), "non-overlapping shadow upload must preserve PTLAS slot");
        assert_eq!(snapshot_counters().ptlas_shadow_overlaps, c0.ptlas_shadow_overlaps);

        // Guest-VA shadow upload overlapping a single page inside the TLAS must invalidate it.
        let hit_guest = invalidate_shadow_upload(dest_guest + 0x1000, dest_guest + 0x2000, 0, 0);
        assert_eq!(hit_guest, 1);
        assert!(get(dest_guest).is_none(), "guest-VA overlap must invalidate live PTLAS slot");
        assert_eq!(snapshot_counters().ptlas_shadow_overlaps, c0.ptlas_shadow_overlaps + 1);
        assert_eq!(
            decide(get(dest_guest), Some(resident(dest_gpu)), 512, raw_flags, sizes, 30),
            Decision::FullAllowUpdate(FullReason::Initial),
            "invalidated PTLAS slot must force a safe full rebuild instead of PERFORM_UPDATE"
        );

        // Re-register and verify host-GPU-VA shadow upload overlap also invalidates.
        note(dest_guest, Some(live_slot));
        let hit_gpu = invalidate_shadow_upload(0x1000, 0x2000, dest_gpu + dest_bytes - 4096, dest_gpu + dest_bytes + 4096);
        assert_eq!(hit_gpu, 1);
        assert!(get(dest_guest).is_none(), "host-GPU-VA overlap must invalidate live PTLAS slot");
        assert_eq!(snapshot_counters().ptlas_shadow_overlaps, c0.ptlas_shadow_overlaps + 2);
    }

    #[test]
    fn envelopes_reset_when_the_last_slot_is_removed() {
        let _serial = SLOT_TESTS.lock().unwrap();
        let dest = 0x6000;
        let slot = Slot {
            num_descs: 1,
            base_flags: ALLOW_UPDATE,
            gpu: 0xa000,
            dest_bytes: 0x100,
            updates_since_rebuild: 0,
            record_id: 1000,
        };
        let bounds = || {
            [&GUEST_MIN, &GUEST_MAX, &GPU_MIN, &GPU_MAX].map(|bound| bound.load(Ordering::Acquire))
        };
        let empty = [u64::MAX, 0, u64::MAX, 0];
        note(dest, Some(slot));
        let first = SLOTS_STATE.load(Ordering::Acquire);
        note(dest, Some(Slot { gpu: 0xb000, dest_bytes: 0x200, ..slot }));
        assert_eq!(SLOTS_STATE.load(Ordering::Acquire), first);
        assert_eq!(bounds(), [dest, dest + 0x200, 0xa000, 0xb200]);
        note(dest, None);
        assert_eq!(bounds(), empty);
        assert_eq!(SLOTS_STATE.load(Ordering::Acquire) & 1, 0);

        note(dest + 0x1000, Some(slot));
        assert_eq!(bounds(), [dest + 0x1000, dest + 0x1100, 0xa000, 0xa100]);
        cancel_recording(slot.record_id, &[dest + 0x1000]);
        assert_eq!(bounds(), empty);

        note(dest, Some(slot));
        assert_eq!(invalidate_shadow_upload(dest, dest + 1, 0, 0), 1);
        assert_eq!(bounds(), empty);
        assert_eq!(SLOTS_STATE.load(Ordering::Acquire) & 1, 0);
    }

    #[test]
    fn cadence_stagger_spreads_four_partitions_without_collision() {
        let offsets = [0u64, 1, 2, 3].map(|i| stagger_phase_offset(i, DEFAULT_REBUILD_EVERY));
        assert_eq!(offsets, [0, 7, 15, 22]);
        assert_eq!(stagger_phase_offset(4, DEFAULT_REBUILD_EVERY), 0);
        for every in [0u32, 1, 2, 3, 4, 30, 60, 120] {
            let cadence = every.max(1);
            for slot_idx in 0u64..8 {
                assert!(stagger_phase_offset(slot_idx, every) < cadence);
            }
        }
        assert_eq!(initial_updates_since_rebuild(FullReason::CountChanged, 30), 0);
        assert_eq!(initial_updates_since_rebuild(FullReason::CadenceRefresh, 30), 0);
        assert_eq!(initial_updates_since_rebuild(FullReason::Incompatible, 30), 0);

        let sizes = SizeBudget {
            dest_size: Some(1 << 22),
            scratch_size: Some(1 << 22),
            result_bytes: 1 << 18,
            build_scratch_bytes: 1 << 17,
            update_scratch_bytes: 1 << 16,
        };
        let every = DEFAULT_REBUILD_EVERY;
        let mut slots: [Option<Slot>; 4] = [None; 4];
        let mut init_offsets = Vec::new();
        for (i, slot_cell) in slots.iter_mut().enumerate() {
            let gpu = 0x9000_0000 + (i as u64) * 0x10_0000;
            let title_descs = 1400 + (i as u32) * 10;
            let dec = decide(None, None, title_descs, 0, sizes, every);
            let Decision::FullAllowUpdate(reason) = dec else {
                panic!("expected Initial full build for slot {i}, got {dec:?}");
            };
            assert_eq!(reason, FullReason::Initial);
            let init_updates = initial_updates_since_rebuild(reason, every);
            assert!(init_updates < every);
            init_offsets.push(init_updates);
            *slot_cell = Some(Slot {
                num_descs: title_descs,
                base_flags: ALLOW_UPDATE,
                gpu,
                dest_bytes: sizes.result_bytes,
                updates_since_rebuild: init_updates,
                record_id: 1,
            });
        }
        init_offsets.sort_unstable();
        assert_eq!(init_offsets, vec![0, 7, 15, 22]);

        let mut refresh_frames: [Vec<u32>; 4] = Default::default();
        for frame in 1u32..=120 {
            let mut refreshed_this_frame = 0u32;
            for (i, slot_cell) in slots.iter_mut().enumerate() {
                let gpu = 0x9000_0000 + (i as u64) * 0x10_0000;
                let title_descs = 1400 + (i as u32) * 10;
                let prev = *slot_cell;
                let dec = decide(prev, Some(resident(gpu)), title_descs, 0, sizes, every);
                match dec {
                    Decision::PerformUpdate { next_updates } => {
                        *slot_cell = Some(Slot {
                            num_descs: title_descs,
                            base_flags: ALLOW_UPDATE,
                            gpu,
                            dest_bytes: sizes.result_bytes,
                            updates_since_rebuild: next_updates,
                            record_id: u64::from(frame) + 1,
                        });
                    }
                    Decision::FullAllowUpdate(reason) => {
                        assert_eq!(reason, FullReason::CadenceRefresh);
                        refreshed_this_frame += 1;
                        refresh_frames[i].push(frame);
                        *slot_cell = Some(Slot {
                            num_descs: title_descs,
                            base_flags: ALLOW_UPDATE,
                            gpu,
                            dest_bytes: sizes.result_bytes,
                            updates_since_rebuild: initial_updates_since_rebuild(reason, every),
                            record_id: u64::from(frame) + 1,
                        });
                    }
                    other => panic!("unexpected decision on frame {frame} slot {i}: {other:?}"),
                }
            }
            assert!(
                refreshed_this_frame <= 1,
                "same-frame rebuild collision on frame {frame}: {refreshed_this_frame} slots rebuilt"
            );
        }

        let mut mod_phases = Vec::new();
        for (i, frames) in refresh_frames.iter().enumerate() {
            assert_eq!(frames.len(), 4, "slot {i} expected 4 refreshes in 120 frames, got {frames:?}");
            for pair in frames.windows(2) {
                assert_eq!(pair[1] - pair[0], every, "slot {i} cadence drift: {frames:?}");
            }
            mod_phases.push(frames[0] % every);
        }
        mod_phases.sort_unstable();
        mod_phases.dedup();
        assert_eq!(mod_phases.len(), 4, "expected 4 distinct mod-30 refresh phases, got {refresh_frames:?}");
    }
}
