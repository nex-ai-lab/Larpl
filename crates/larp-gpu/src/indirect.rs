//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! Each clamp of a recording writes a place of the list's scratch buffer
//! of its own (`HostList::indirect_slot`), which stays in the common state
//! as the host copies do: what orders the record's write before the
//! clamp's read is the title's barrier to execute-indirect, widened to the
//! clamp's compute read (`crate::barriers` `Read::widen`), and the clamp's
//! write before the fetch one global barrier after it
//! (`crate::barriers::Wait::ClampAfter`). The budget's words are touched
//! by atomics only (in the source below), between clamps unordered. The
//! executions that read the scratch record no barrier of their own.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! A draw record of 2^23 or more vertices or indices an instance, and a
//! mesh record over 65,535 groups, is a slot the title has not filled (it
//! leaves all ones there): such a record runs empty and charges nothing.
//!
//! shortcut: the bounds (below 2^23 vertices an instance, 2^26 vertex
//! instances, 65,535 groups per dimension and 2^20 per dispatch,
//! one-dimensional mesh dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, s};

use crate::host::{FastMap, HostList, host};

// Written for both compilers `D3DCompile` may be: Microsoft's and, under
// Wine, vkd3d-shader's, which lacks `ByteAddressBuffer`/`RWByteAddressBuffer`
// methods, `[allow_uav_condition]`, and embedded `[RootSignature(...)]`.
// Root SRVs/UAVs take structured word buffers identically.
const SOURCE: &str = r#"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 2: one dispatch,
    // written as 1..16 records (bits 8..12, zero defaults to SPLIT) of at most 65,535 groups in x each. Bit 3:
    // the check below.
    uint has_count;
    // (In the check: the program's tag.)
    uint count_offset;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWStructuredBuffer<uint> budget : register(u1);
static const uint BUDGET = 1u << 27;
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
static const uint SPLIT = 4;
static const uint PART_COUNT_SHIFT = 8;
// Each group charges the budget once: the costs of its records go here,
// one thread charges their sum, saturating as each record would in lane
// order, and every thread then reads whether its own record fitted. A
// compare and swap per record, 64 threads racing for one word, cost a
// round for each record, and in memory the CPU maps (where the
// budget was) every atomic crosses the bus on a card of its own.
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
groupshared uint group_all_fit;
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    // Bit 3: the check of one dispatch record executed as made (one group,
    // diagnostics): budget word 7 counts a record that asks more than
    // 65,535 groups in a dimension, word 8 takes the largest x, word 9 the
    // tag of a program whose record did. No record is active then: nothing
    // else is charged or written.
    [branch] if ((has_count & 8u) != 0) {
        [branch] if (id.x == 0) {
            uint at = args_offset / 4u;
            uint3 given = uint3(src_args[at], src_args[at + 1u], src_args[at + 2u]);
            uint was;
            if (max(given.x, max(given.y, given.z)) > 65535u) {
                InterlockedAdd(budget[7], 1u, was);
                InterlockedMax(budget[9], count_offset, was);
            }
            InterlockedMax(budget[8], given.x, was);
        }
        eff_count = 0;
    }
    // Zero-GS TOPO(19) indirect argument expansion (no budget atomics or group sync):
    //   bit 4 (16): DRAW 3 -> 6 triangle-list vertices per rect (ExpandTriangles)
    //   bit 6 (64): DRAW -> 24-byte [CONSTANT(rects, svert, sinst), DISPATCH_MESH(gx, gy, gz)]
    [branch] if ((has_count & 80u) != 0) {
        [branch] if ((has_count & 1u) != 0) {
            eff_count = min(eff_count, count_buf[count_offset / 4u]);
        }
        [branch] if (id.x < eff_count) {
            uint stride_words = stride / 4u;
            uint src_at = (args_offset / 4u) + id.x * stride_words;
            uint raw_vcount = src_args[src_at];
            uint icount = src_args[src_at + 1u];
            if (raw_vcount >= MOST_DRAW) {
                raw_vcount = 0;
                icount = 0;
            }
            uint rects = raw_vcount / 3u;
            if ((has_count & 64u) != 0) {
                uint dst_at = id.x * 7u;
                uint gx = 0;
                uint gy = 0;
                uint gz = 0;
                uint inst_word = 0;
                if (rects > 0u && icount > 0u) {
                    uint groups = (rects + 9u) / 10u;
                    if (groups <= 65535u && icount <= 65535u) {
                        gx = groups;
                        gy = icount;
                        gz = 1u;
                    } else if (groups <= 65535u) {
                        // High-instance Z-fold mode (word 2 bit 31 = 1): iid = gz * 65535 + gy < icount.
                        gx = groups;
                        gy = 65535u;
                        gz = (icount + 65534u) / 65535u;
                        inst_word = 0x80000000u;
                    } else if (icount <= 65535u) {
                        gx = 65535u;
                        gy = icount;
                        gz = (groups + 65534u) / 65535u;
                    }
                    // Keep X, Y, Z <= 65535 and X * Y * Z <= D3D12 Tier 1 DispatchMesh limit (2^22).
                    if (gz > 65535u || gx == 0u || gy == 0u || gz == 0u
                        || (gx > (1u << 22) / max(gy, 1u))
                        || ((gx * gy) > (1u << 22) / max(gz, 1u))) {
                        gx = 0;
                        gy = 0;
                        gz = 0;
                    }
                }
                // Zero-IA D3D12 SV_VertexID & SV_InstanceID are always 0-based;
                // word 3 carries total_instances to clamp partial Z-fold slices.
                dst_args[dst_at] = rects;
                dst_args[dst_at + 1u] = 0u;
                dst_args[dst_at + 2u] = inst_word;
                dst_args[dst_at + 3u] = icount;
                dst_args[dst_at + 4u] = gx;
                dst_args[dst_at + 5u] = gy;
                dst_args[dst_at + 6u] = gz;
            } else {
                uint dst_at = id.x * stride_words;
                dst_args[dst_at] = rects * 6u;
                dst_args[dst_at + 1u] = icount;
                dst_args[dst_at + 2u] = 0u;
                dst_args[dst_at + 3u] = 0u;
                for (uint off = 4u; off < stride_words; off += 1u) {
                    dst_args[dst_at + off] = src_args[src_at + off];
                }
            }
        }
        return;
    }
    bool split = (has_count & 4u) != 0;
    uint max_parts = (has_count >> PART_COUNT_SHIFT) & 31u;
    if (max_parts == 0u) max_parts = SPLIT;
    [branch] if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf[count_offset / 4u]);
    }
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = id.x < eff_count;
    uint stride_words = stride / 4u;
    uint src_at = (args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;
    uint rkind = kind;
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
        group_all_fit = 0;
    }
    [branch] if (active && rkind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = uint2(src_args[src_at], src_args[src_at + 1u]);
        // A record of MOST_DRAW vertices or indices an instance, or more, is
        // no draw of the title's (a slot it has not filled): it runs empty
        // and charges nothing (a window checker found 90 records of 2^24
        // vertices in one list).
        if (want.x >= MOST_DRAW) {
            want = uint2(0, 0);
        }
        uint count = want.x;
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else [branch] if (active && rkind == 2) {
        uint3 given = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        uint3 g = min(given, uint3(65535u, 65535u, 65535u));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        bool fits_parts = split && g.y <= 1u && g.z <= 1u && given.x <= max_parts * 65535u;
        if (fits_parts) {
            g.x = given.x;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        // Valid split dispatches are already bounded by max_parts * 65535
        // (and GROUPS), so exempt them from the shared per-list budget
        // regardless of whether max_parts is <= SPLIT (e.g. 2-4 part
        // FinalGather dispatches) or > SPLIT (16-part probe traces).
        // Over-limit / unfilled records (!fits_parts) still clamp and charge.
        cost = fits_parts ? 0u : g.x * g.y * g.z * 64u;
        groups = g;
    } else [branch] if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = uint3(src_args[src_at], src_args[src_at + 1u], src_args[src_at + 2u]);
        // A record over the most a dispatch runs is a slot the title has
        // not filled (all ones): empty, and not counted as asked either.
        // As 65,535 groups, its meshlets would read through the garbage
        // beside it, past every buffer.
        if (g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && rkind > 2) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh record asked for, and the groups
        // asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    // The group's own records: none for a group past a count buffer's
    // count (an execution may ask for thousands and count a few), which
    // touches the budget not at all, as its threads did not before.
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        // What the records charge, from `before` on, in lane order: a
        // record that does not fit whole runs empty and takes the rest.
        // Fast path: sum the group once; if the whole group fits in the
        // remaining budget, charge it in one CAS and skip writing `fits[]`.
        uint total = 0;
        for (uint i = 0; i < n; i++) {
            uint c = costs[i];
            if (c > BUDGET - total) {
                total = BUDGET + 1u;
                break;
            }
            total += c;
        }
        bool all_fit = false;
        uint before;
        InterlockedOr(budget[0], 0, before);
        while (before < BUDGET) {
            uint next = before;
            all_fit = total <= BUDGET - before;
            if (all_fit) {
                next = before + total;
            } else {
                for (uint j = 0; j < n; j++) {
                    uint c = costs[j];
                    if (c > 0 && next < BUDGET) {
                        next = (BUDGET - next <= c) ? BUDGET : (next + c);
                    }
                }
            }
            if (next == before) break;
            uint prev;
            InterlockedCompareExchange(budget[0], before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        if (all_fit && before < BUDGET) {
            group_all_fit = 1u;
        } else {
            uint at = before;
            for (uint k = 0; k < n; k++) {
                uint c = costs[k];
                uint fit = 1;
                if (c > 0) {
                    fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                    at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
                }
                fits[k] = fit;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0) {
        uint was;
        InterlockedMax(budget[1], largest_asked, was);
        InterlockedAdd(budget[2], all_asked, was);
    }
    [branch] if (!active) {
        return;
    }
    bool over = group_all_fit == 0u && fits[gi] == 0u;
    {
        // Diagnostics, budget words 5 and 6: the records whose counts
        // leave here other than the title wrote them (5), all (6).
        bool changed;
        if (rkind <= 1) {
            uint2 out2 = over ? uint2(0, 0) : draw_counts;
            changed = out2.x != src_args[src_at] || out2.y != src_args[src_at + 1u];
        } else {
            uint3 out3 = over ? uint3(0, 0, 0) : groups;
            changed = out3.x != src_args[src_at] || out3.y != src_args[src_at + 1u] || out3.z != src_args[src_at + 2u];
        }
        uint noted;
        InterlockedAdd(budget[6], 1u, noted);
        if (changed) {
            InterlockedAdd(budget[5], 1u, noted);
        }
    }
    if (rkind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args[dst_at] = draw_counts.x;
        dst_args[dst_at + 1u] = draw_counts.y;
        for (uint off = 2u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            for (uint part = 0; part < max_parts; part++) {
                uint before = part * 65535u;
                uint x = groups.x > before ? min(groups.x - before, 65535u) : 0u;
                dst_args[dst_at + part * 3u] = x;
                dst_args[dst_at + part * 3u + 1u] = groups.y;
                dst_args[dst_at + part * 3u + 2u] = groups.z;
            }
            return;
        }
        dst_args[dst_at] = groups.x;
        dst_args[dst_at + 1u] = groups.y;
        dst_args[dst_at + 2u] = groups.z;
        for (uint off = 3u; off < stride_words; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

/// The clamp's pipeline: one of our own that any run can make, for what
/// the host says of itself in a pipeline's cached blob
/// (`crate::pipeline::blobs`).
pub(crate) fn own_pipeline() -> Option<&'static ID3D12PipelineState> {
    clamp().map(|c| &c.pso)
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, SOURCE)
}

/// The clamp compiled from `source`.
fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: its shader did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    let root = root_signature(device)?;
    // SAFETY: the blob's own bytes.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Constants b0 (six words), SRVs t0..t1, and UAVs u0..u1.
fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 6),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

pub(crate) fn ranges_fit(
    (kind, stride, records): (u32, u32, u32),
    (width, offset): (u64, u64),
    count: Option<(u64, u64)>,
) -> bool {
    if records == 0 {
        return true;
    }
    let sure_records = if count.is_some() { 1 } else { u64::from(records) };
    let bytes = u64::from(stride) * (sure_records - 1) + u64::from(min_stride(kind).unwrap_or(stride));
    let fits = |width: u64, offset: u64, bytes: u64| offset.checked_add(bytes).is_some_and(|end| end <= width);
    fits(width, offset, bytes) && count.is_none_or(|(width, offset)| fits(width, offset, 4))
}

fn rejects_ranges_for(raw: Option<&str>, rdna2: bool) -> bool {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => rdna2,
    }
}

pub(crate) fn rejects_ranges() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let Some(host) = crate::host::host_if_initialized() else { return false };
    *ON.get_or_init(|| {
        let on = rejects_ranges_for(std::env::var("LARP_REJECT_INDIRECT_RANGES").ok().as_deref(), host.is_rdna2());
        if on {
            tracing::info!("indirect execution: records past the end of their buffer are dropped (LARP_REJECT_INDIRECT_RANGES)");
        }
        on
    })
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// The parts [`bound_split`] makes of a dispatch, the most groups of each,
/// and the bytes between them.
pub(crate) const SPLIT: u32 = 4;
pub(crate) const PART: u32 = 65_535;
pub(crate) const PART_BYTES: u64 = 12;
const MOST_PARTS: u32 = 16;

/// Clamps one indirect dispatch whose program uses a group base
/// (`larp_shader::emit::USER_GROUP_BASE`). Returns the scratch buffer and
/// offset of `n_parts` consecutive records, each covering up to [`PART`] X
/// groups. Unused records have zero X groups.
pub(crate) fn bound_split(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    n_parts: u32,
) -> Option<(ID3D12Resource, u64)> {
    if !(1..=MOST_PARTS).contains(&n_parts) {
        return None;
    }
    let spec = (2, 12, 1);
    validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let bytes = u64::from(n_parts) * PART_BYTES;
    let (dst, at) = list.indirect_slot(bytes)?;
    let how = IN_PARTS | (n_parts << PART_COUNT_SHIFT);
    clamp_into_at(list, c, (&dst, at), budget, src, None, spec, how).then_some((dst, at))
}

/// Bits of the clamp's `has_count`.
const IN_PARTS: u32 = 4;
/// Bits 8 through 12 carry the split record count.
const PART_COUNT_SHIFT: u32 = 8;
/// The check of a record executed as made ([`record_check`]).
#[cfg(feature = "diagnostics")]
const CHECK: u32 = 8;
/// Zero-GS `TOPO(19)` indirect `DRAW` expansion (`3 -> 6` vertices per rect).
const RECT_EXPAND_DRAW: u32 = 16;
/// Zero-GS `TOPO(19)` indirect `DRAW` -> 24-byte `[CONSTANT(3 DW), DISPATCH_MESH]` expansion.
const RECT_EXPAND_MESH_DRAW: u32 = 64;
/// Byte stride of one `[CONSTANT(total_rects, base_rect, base_inst_flags, total_instances), DISPATCH_MESH]` record.
pub(crate) const RECT_MESH_RECORD_BYTES: u32 = 28;

/// Scales a console `TOPO(19)` (`RECTANGLES`) vertex count or start offset
/// (`3` vertices per rectangle) to a host `TRIANGLELIST` count (`6` vertices per
/// rectangle, 2 triangles).
pub(crate) fn expand_rect_vertices(count: u32) -> u32 {
    (count / 3).saturating_mul(6)
}

/// Computes `(groups_x, groups_z)` for `rect_list_ms` (`10` rects/group,
/// `group_id = gz * 65535 + gx`). Returns `(0, 0)` when `rects == 0`.
#[cfg(test)]
pub(crate) fn rect_mesh_groups(rects: u32) -> (u32, u32) {
    if rects == 0 {
        return (0, 0);
    }
    let groups = rects.div_ceil(larp_shader::emit::RECT_MS_GROUP_RECTS);
    if groups <= larp_shader::emit::RECT_MS_MAX_GROUPS_X {
        (groups, 1)
    } else {
        let gx = larp_shader::emit::RECT_MS_MAX_GROUPS_X;
        let gz = groups.div_ceil(gx).min(64);
        (gx, gz)
    }
}

/// Records a fast zero-GS compute pass that expands `TOPO(19)` indirect `DRAW`
/// records (`3 -> 6` vertices per rect) into device-local scratch memory
/// followed by [`crate::barriers::Wait::ClampAfter`].
pub(crate) fn expand_rect_draw(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    stride: u32,
    records: u32,
) -> Option<(ID3D12Resource, u64, u32)> {
    let spec = (0, stride, records);
    validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    if records == 0 {
        return Some((src.0.clone(), src.1, stride));
    }
    let (c, budget) = (clamp()?, list.budget()?);
    let dst_bytes = u64::from(stride).checked_mul(u64::from(records))?;
    let (dst, at) = list.indirect_slot(dst_bytes)?;
    clamp_into_at(list, c, (&dst, at), budget, src, count, spec, RECT_EXPAND_DRAW)
        .then_some((dst, at, stride))
}

/// Records a fast zero-GS compute pass that converts `TOPO(19)` indirect `DRAW`
/// records into 24-byte `[CONSTANT(total_rects, start_vertex, start_instance),
/// DISPATCH_MESH(gx, gy, gz)]` records for `rect_list_ms`, followed by
/// [`crate::barriers::Wait::ClampAfter`].
pub(crate) fn expand_rect_mesh(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    stride: u32,
    records: u32,
) -> Option<(ID3D12Resource, u64, u32)> {
    let spec = (0, stride, records);
    validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    if records == 0 {
        return Some((src.0.clone(), src.1, RECT_MESH_RECORD_BYTES));
    }
    let (c, budget) = (clamp()?, list.budget()?);
    let dst_bytes = u64::from(RECT_MESH_RECORD_BYTES)
        .checked_mul(u64::from(records))
        .filter(|&b| b <= u64::from(u32::MAX))?;
    let (dst, at) = list.indirect_slot(dst_bytes)?;
    clamp_into_at(list, c, (&dst, at), budget, src, count, spec, RECT_EXPAND_MESH_DRAW)
        .then_some((dst, at, RECT_MESH_RECORD_BYTES))
}

/// Dedicated zero-GS `TOPO(19)` batched indirect `DRAW` expansion compute
/// shader supporting BOTH `RectMode::MeshShader` (`28`-byte `[CONSTANT(4 DW),
/// DISPATCH_MESH(gx, gy, gz)]`) AND `RectMode::ExpandTriangles` (`stride`-byte
/// `3 -> 6` vertex expansion). Compiles lazily on first batched pre-pass (`0`
/// cost when `LARP_ZERO_GS_RECT=off`) and touches no budget UAV, so pre-pass
/// command lists incur zero `budget()` setup/readback overhead.
///
/// Written for both Microsoft `D3DCompile` and Wine `vkd3d-shader`.
const RECT_BATCH_SOURCE: &str = r#"
cbuffer RectBatch : register(b0) {
    uint entry_count;
    // Bit 0: direct single-job mode (no table lookup);
    // Bit 1: direct mode has_count;
    // Bit 2: direct mode is_mesh (28B MeshShader record vs stride-byte Draw record).
    uint flags;
    // Table mode: starting entry index in `batch_table`. Direct mode: `src_offset / 4`.
    uint base_word_off;
    // Direct mode: `stride / 4`.
    uint stride_words;
    // Direct mode: `count_offset / 4`.
    uint count_word_off;
    // Direct mode: `dst_offset / 4`.
    uint dst_word_off;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
StructuredBuffer<uint> batch_table : register(t2);
RWStructuredBuffer<uint> dst_args : register(u0);

static const uint MOST_DRAW = 1u << 23;

void write_rect_record(uint src_at, uint dst_at, uint sw, bool is_mesh) {
    uint raw_vcount = src_args[src_at];
    uint icount = src_args[src_at + 1u];
    if (raw_vcount >= MOST_DRAW) {
        raw_vcount = 0u;
        icount = 0u;
    }
    uint rects = raw_vcount / 3u;
    if (is_mesh) {
        uint gx = 0u;
        uint gy = 0u;
        uint gz = 0u;
        uint inst_word = 0u;
        if (rects > 0u && icount > 0u) {
            uint groups = (rects + 9u) / 10u;
            if (groups <= 65535u && icount <= 65535u) {
                gx = groups;
                gy = icount;
                gz = 1u;
            } else if (groups <= 65535u) {
                gx = groups;
                gy = 65535u;
                gz = (icount + 65534u) / 65535u;
                inst_word = 0x80000000u;
            } else if (icount <= 65535u) {
                gx = 65535u;
                gy = icount;
                gz = (groups + 65534u) / 65535u;
            }
            if (gz > 65535u || gx == 0u || gy == 0u || gz == 0u
                || (gx > (1u << 22) / max(gy, 1u))
                || ((gx * gy) > (1u << 22) / max(gz, 1u))) {
                gx = 0u;
                gy = 0u;
                gz = 0u;
            }
        }
        dst_args[dst_at] = rects;
        dst_args[dst_at + 1u] = 0u;
        dst_args[dst_at + 2u] = inst_word;
        dst_args[dst_at + 3u] = icount;
        dst_args[dst_at + 4u] = gx;
        dst_args[dst_at + 5u] = gy;
        dst_args[dst_at + 6u] = gz;
    } else {
        dst_args[dst_at] = rects * 6u;
        dst_args[dst_at + 1u] = icount;
        dst_args[dst_at + 2u] = 0u;
        dst_args[dst_at + 3u] = 0u;
        for (uint off = 4u; off < sw; off += 1u) {
            dst_args[dst_at + off] = src_args[src_at + off];
        }
    }
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if ((flags & 1u) != 0u) {
        uint eff_count = entry_count;
        if ((flags & 2u) != 0u) {
            eff_count = min(eff_count, count_buf[count_word_off]);
        }
        if (id.x < eff_count) {
            bool is_mesh = (flags & 4u) != 0u;
            uint src_at = base_word_off + id.x * stride_words;
            uint dst_stride_w = is_mesh ? 7u : stride_words;
            uint dst_at = dst_word_off + id.x * dst_stride_w;
            write_rect_record(src_at, dst_at, stride_words, is_mesh);
        }
        return;
    }
    if (id.x < entry_count) {
        uint base = (base_word_off + id.x) * 6u;
        uint src_at = batch_table[base + 0u];
        uint dst_at = batch_table[base + 1u];
        uint sw = batch_table[base + 2u];
        uint rec_idx = batch_table[base + 3u];
        uint cnt_at = batch_table[base + 4u];
        uint rec_flags = batch_table[base + 5u];
        bool active_rec = ((rec_flags & 1u) == 0u) || (rec_idx < count_buf[cnt_at]);
        if (active_rec) {
            bool is_mesh = (rec_flags & 2u) != 0u;
            write_rect_record(src_at, dst_at, sw, is_mesh);
        }
    }
}
"#;

/// Per-record table entry width in `u32` words
/// (`[src_at, dst_at, stride_words, rec_idx, cnt_at, rec_flags]`).
const RECT_BATCH_ENTRY_WORDS: usize = 6;
/// Maximum `max_count` per job packed into the upload batch table; larger single
/// jobs still share the same pre-pass PSO bind & single trailing barrier via direct mode.
const MAX_TABLE_RECORDS_PER_JOB: u32 = 256;

struct RectBatchExpand {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 root signature and pipeline state objects are free-threaded.
unsafe impl Send for RectBatchExpand {}
// SAFETY: as above.
unsafe impl Sync for RectBatchExpand {}

fn rect_batch_expand() -> Option<&'static RectBatchExpand> {
    static BATCH: std::sync::OnceLock<Option<RectBatchExpand>> = std::sync::OnceLock::new();
    BATCH
        .get_or_init(|| match make_rect_batch() {
            Ok(b) => Some(b),
            Err(e) => {
                tracing::warn!(error = %e, "zero-gs rect batch PSO unavailable; falling back to inline expansion");
                None
            }
        })
        .as_ref()
}

/// Returns whether the dedicated zero-GS batched rect-expansion compute PSO
/// compiled cleanly and is ready to record a wave pre-pass. Checked before a
/// wave opens so PSO failure fails closed onto inline `expand_rect_mesh`/`expand_rect_draw`.
pub(crate) fn rect_batch_available() -> bool {
    rect_batch_expand().is_some()
}

fn make_rect_batch() -> windows::core::Result<RectBatchExpand> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_rect_batch_for(device)
}

fn make_rect_batch_for(device: &ID3D12Device) -> windows::core::Result<RectBatchExpand> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: source string lives through D3DCompile; out pointers are ours.
    let compiled = unsafe {
        D3DCompile(
            RECT_BATCH_SOURCE.as_ptr().cast(),
            RECT_BATCH_SOURCE.len(),
            s!("rect_batch"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: error blob bytes belong to `errors`.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!(
                "zero-gs rect batch: shader did not compile: {}",
                String::from_utf8_lossy(text)
            );
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 6),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )?;
    // SAFETY: compiled DXBC blob is live and valid.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(RectBatchExpand { root, pso })
    }
}

/// Output record byte stride for a zero-GS `TOPO(19)` indirect `DRAW` expansion
/// (`28` bytes for `RectMode::MeshShader`, `stride` for `RectMode::ExpandTriangles`).
#[inline]
fn rect_dst_stride(mesh: bool, stride: u32) -> Option<u32> {
    if stride < 16 || !stride.is_multiple_of(4) {
        return None;
    }
    Some(if mesh { RECT_MESH_RECORD_BYTES } else { stride })
}

/// One queued zero-GS `TOPO(19)` indirect `DRAW` expansion job waiting to run
/// in a wave's batched pre-pass command list.
pub(crate) struct RectExpandJob {
    mesh: bool,
    src_shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    src_addr: u64,
    src_len: u64,
    src: ID3D12Resource,
    src_offset: u64,
    count_shadow: Option<(std::sync::Arc<crate::shadow::Shadow>, u64)>,
    count: Option<(ID3D12Resource, u64)>,
    dst: ID3D12Resource,
    dst_offset: u64,
    stride: u32,
    records: u32,
}

impl RectExpandJob {
    /// Schedules deferred shadow refreshes/holds on `prepass` so CPU-written
    /// indirect argument and count buffers are uploaded before the batched
    /// compute dispatch reads them.
    pub(crate) fn refresh_on(&self, prepass: &HostList) {
        if let Some(shadow) = &self.src_shadow {
            shadow.refresh(
                prepass,
                self.src_addr,
                self.src_len,
                crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, self.src_len),
            );
        }
        if let Some((shadow, addr)) = &self.count_shadow {
            shadow.refresh(
                prepass,
                *addr,
                4,
                crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, 4),
            );
        }
    }
}

/// Deduplication key for identical expansion jobs within a single hazard-free wave.
type RectExpandKey = (bool, usize, u64, usize, u64, u32, u32);

/// Per-command-list accumulator for contiguous zero-GS `TOPO(19)` indirect
/// `DRAW` argument expansions. Empty (`0` heap allocations) whenever
/// `LARP_ZERO_GS_RECT=off` or no rect wave is open.
#[derive(Default)]
pub(crate) struct RectExpandWave {
    prepass: Option<Box<HostList>>,
    jobs: Vec<RectExpandJob>,
    dedup: FastMap<RectExpandKey, usize>,
    draws_enqueued: usize,
}

impl Drop for RectExpandWave {
    fn drop(&mut self) {
        self.discard_prepass();
    }
}

impl RectExpandWave {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    #[inline]
    pub(crate) fn has_prepass(&self) -> bool {
        self.prepass.is_some()
    }

    pub(crate) fn arm_prepass(&mut self, prepass: Box<HostList>) {
        self.discard_prepass();
        self.prepass = Some(prepass);
    }

    pub(crate) fn clear_prepass_owner(&self) {
        if let Some(prepass) = self.prepass.as_deref() {
            prepass.clear_recorder_owner();
        }
    }

    pub(crate) fn discard_prepass(&mut self) {
        if let Some(prepass) = self.prepass.take() {
            prepass.close();
            prepass.release();
        }
    }

    pub(crate) fn clear(&mut self) {
        self.discard_prepass();
        self.jobs.clear();
        self.dedup.clear();
        self.draws_enqueued = 0;
    }

    pub(crate) fn recycle_jobs(&mut self, mut jobs: Vec<RectExpandJob>) {
        jobs.clear();
        if self.jobs.is_empty() && jobs.capacity() > self.jobs.capacity() {
            self.jobs = jobs;
        }
    }

    pub(crate) fn take_sealed(&mut self) -> (Option<Box<HostList>>, Vec<RectExpandJob>) {
        self.dedup.clear();
        self.draws_enqueued = 0;
        (self.prepass.take(), std::mem::take(&mut self.jobs))
    }

    /// Enqueues a zero-GS `TOPO(19)` non-indexed indirect `DRAW` expansion
    /// (`mesh = true` for `RectMode::MeshShader`, `false` for `RectMode::ExpandTriangles`)
    /// into this wave and returns its pre-allocated scratch `(dst_buf, dst_offset, dst_stride)`.
    /// Identical requests within the same hazard-free wave reuse the same scratch slot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue(
        &mut self,
        list: &HostList,
        src: (&std::sync::Arc<crate::shadow::Shadow>, u64, u64, u64),
        count: Option<(&std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
        mesh: bool,
        stride: u32,
        records: u32,
    ) -> Option<(ID3D12Resource, u64, u32)> {
        let dst_stride = rect_dst_stride(mesh, stride)?;
        validate_layout((0, stride, records), src.3, count.map(|(_, _, off)| off))?;
        if records == 0 {
            return Some((src.0.buffer.clone(), src.3, dst_stride));
        }
        // Validate 4-byte GPU VA alignment upfront so no unrecordable job can enter the wave.
        // SAFETY: live D3D12 buffer resources.
        let src_va = unsafe { src.0.buffer.GetGPUVirtualAddress() };
        if !src_va.is_multiple_of(4)
            || count.is_some_and(|(s, _, _)| !unsafe { s.buffer.GetGPUVirtualAddress() }.is_multiple_of(4))
        {
            return None;
        }
        let key: RectExpandKey = (
            mesh,
            src.0.buffer.as_raw() as usize,
            src.3,
            count.map_or(0, |(s, _, _)| s.buffer.as_raw() as usize),
            count.map_or(0, |(_, _, off)| off),
            stride,
            records,
        );
        if let Some(&idx) = self.dedup.get(&key) {
            self.draws_enqueued += 1;
            let existing = &self.jobs[idx];
            return Some((existing.dst.clone(), existing.dst_offset, dst_stride));
        }
        let dst_bytes = u64::from(dst_stride)
            .checked_mul(u64::from(records))
            .filter(|&b| b <= u64::from(u32::MAX))?;
        let (dst, dst_offset) = list.indirect_slot(dst_bytes)?;
        let idx = self.jobs.len();
        self.jobs.push(RectExpandJob {
            mesh,
            src_shadow: Some(std::sync::Arc::clone(src.0)),
            src_addr: src.1,
            src_len: src.2,
            src: src.0.buffer.clone(),
            src_offset: src.3,
            count_shadow: count.map(|(s, addr, _)| (std::sync::Arc::clone(s), addr)),
            count: count.map(|(s, _, off)| (s.buffer.clone(), off)),
            dst: dst.clone(),
            dst_offset,
            stride,
            records,
        });
        self.dedup.insert(key, idx);
        self.draws_enqueued += 1;
        Some((dst, dst_offset, dst_stride))
    }

    /// Raw-resource enqueue helper for unit tests that build D3D12 buffers
    /// directly without wrapping them in `crate::shadow::Shadow`.
    #[cfg(test)]
    pub(crate) fn enqueue_raw(
        &mut self,
        list: &HostList,
        src: (&ID3D12Resource, u64),
        count: Option<(&ID3D12Resource, u64)>,
        mesh: bool,
        stride: u32,
        records: u32,
    ) -> Option<(ID3D12Resource, u64, u32)> {
        let dst_stride = rect_dst_stride(mesh, stride)?;
        validate_layout((0, stride, records), src.1, count.map(|(_, off)| off))?;
        if records == 0 {
            return Some((src.0.clone(), src.1, dst_stride));
        }
        // SAFETY: live D3D12 buffer resources.
        let src_va = unsafe { src.0.GetGPUVirtualAddress() };
        if !src_va.is_multiple_of(4)
            || count.is_some_and(|(b, _)| !unsafe { b.GetGPUVirtualAddress() }.is_multiple_of(4))
        {
            return None;
        }
        let key: RectExpandKey = (
            mesh,
            src.0.as_raw() as usize,
            src.1,
            count.map_or(0, |(b, _)| b.as_raw() as usize),
            count.map_or(0, |(_, off)| off),
            stride,
            records,
        );
        if let Some(&idx) = self.dedup.get(&key) {
            self.draws_enqueued += 1;
            let existing = &self.jobs[idx];
            return Some((existing.dst.clone(), existing.dst_offset, dst_stride));
        }
        let dst_bytes = u64::from(dst_stride)
            .checked_mul(u64::from(records))
            .filter(|&b| b <= u64::from(u32::MAX))?;
        let (dst, dst_offset) = list.indirect_slot(dst_bytes)?;
        let idx = self.jobs.len();
        self.jobs.push(RectExpandJob {
            mesh,
            src_shadow: None,
            src_addr: 0,
            src_len: 0,
            src: src.0.clone(),
            src_offset: src.1,
            count_shadow: None,
            count: count.map(|(b, off)| (b.clone(), off)),
            dst: dst.clone(),
            dst_offset,
            stride,
            records,
        });
        self.dedup.insert(key, idx);
        self.draws_enqueued += 1;
        Some((dst, dst_offset, dst_stride))
    }
}

/// Summary of one batched zero-GS indirect rect pre-pass recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RectBatchStats {
    pub(crate) unique_jobs: usize,
    pub(crate) table_entries: usize,
    pub(crate) dispatches: usize,
    pub(crate) barriers: usize,
    pub(crate) used_direct_fallback: bool,
}

#[derive(Clone, Copy, Debug)]
struct RectBatchInput {
    mesh: bool,
    src_base: u64,
    src_offset: u64,
    count_base: Option<u64>,
    count_offset: u64,
    dst_base: u64,
    dst_offset: u64,
    stride: u32,
    records: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct PlannedTableGroup {
    src_base: u64,
    count_base: Option<u64>,
    dst_base: u64,
    first_entry: u32,
    entry_count: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct PlannedDirectPass {
    src_gpu: u64,
    count_gpu: u64,
    dst_gpu: u64,
    constants: [u32; 6],
    records: u32,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct PlannedRectBatch {
    table_words: Vec<u32>,
    table_groups: Vec<PlannedTableGroup>,
    direct_passes: Vec<PlannedDirectPass>,
}

#[derive(Default)]
struct AccumGroup {
    src_base: u64,
    count_base: Option<u64>,
    dst_base: u64,
    entries: Vec<[u32; RECT_BATCH_ENTRY_WORDS]>,
}

#[derive(Default)]
struct RectBatchScratch {
    inputs: Vec<RectBatchInput>,
    unique_dsts: Vec<usize>,
    kept_raws: Vec<usize>,
    groups: Vec<AccumGroup>,
    plan: PlannedRectBatch,
}

thread_local! {
    static RECT_SCRATCH: std::cell::RefCell<RectBatchScratch> = std::cell::RefCell::default();
}

/// Pure planner that coalesces zero-GS indirect rect expansion jobs sharing
/// `(src_base, dst_base)` (and compatible `count_base`) into batched table
/// groups, falling back to direct-mode dispatches for large `records` or >4 GiB
/// buffer offsets.
fn plan_rect_batch_passes(
    inputs: &[RectBatchInput],
    storage: &mut Vec<AccumGroup>,
    plan: &mut PlannedRectBatch,
) -> Option<()> {
    let PlannedRectBatch { table_words, table_groups, direct_passes } = plan;
    table_words.clear();
    table_groups.clear();
    direct_passes.clear();
    let mut active = 0;
    for &inp in inputs {
        if inp.records == 0 {
            continue;
        }
        let dst_stride = rect_dst_stride(inp.mesh, inp.stride)?;
        let src_bytes = validate_layout(
            (0, inp.stride, inp.records),
            inp.src_offset,
            inp.count_base.map(|_| inp.count_offset),
        )?;
        let dst_bytes = u64::from(dst_stride)
            .checked_mul(u64::from(inp.records))
            .filter(|&b| b <= u64::from(u32::MAX))?;
        if !inp.src_base.is_multiple_of(4)
            || !inp.dst_base.is_multiple_of(4)
            || !inp.dst_offset.is_multiple_of(4)
            || inp.count_base.is_some_and(|b| !b.is_multiple_of(4))
        {
            return None;
        }
        let src_fits_u32 =
            inp.src_offset.checked_add(src_bytes).is_some_and(|end| end <= u64::from(u32::MAX));
        let dst_fits_u32 =
            inp.dst_offset.checked_add(dst_bytes).is_some_and(|end| end <= u64::from(u32::MAX));
        let cnt_fits_u32 = inp.count_base.is_none_or(|_| {
            inp.count_offset.checked_add(4).is_some_and(|end| end <= u64::from(u32::MAX))
        });

        if inp.records <= MAX_TABLE_RECORDS_PER_JOB && src_fits_u32 && dst_fits_u32 && cnt_fits_u32 {
            let grp_idx = if let Some(idx) = storage[..active].iter().position(|g| {
                g.src_base == inp.src_base
                    && g.dst_base == inp.dst_base
                    && (g.count_base == inp.count_base
                        || inp.count_base.is_none()
                        || g.count_base.is_none())
            }) {
                if storage[idx].count_base.is_none() && inp.count_base.is_some() {
                    storage[idx].count_base = inp.count_base;
                }
                idx
            } else {
                if active == storage.len() {
                    storage.push(AccumGroup::default());
                }
                let g = &mut storage[active];
                g.src_base = inp.src_base;
                g.count_base = inp.count_base;
                g.dst_base = inp.dst_base;
                g.entries.clear();
                active += 1;
                active - 1
            };
            let src_stride_words = inp.stride / 4;
            let dst_stride_words = dst_stride / 4;
            let src_word0 = (inp.src_offset as u32) / 4;
            let dst_word0 = (inp.dst_offset as u32) / 4;
            let (cnt_word, mut rec_flags) = match inp.count_base {
                Some(_) => ((inp.count_offset as u32) / 4, 1u32),
                None => (0u32, 0u32),
            };
            if inp.mesh {
                rec_flags |= 2u32;
            }
            let entries = &mut storage[grp_idx].entries;
            entries.reserve(inp.records as usize);
            for rec_idx in 0..inp.records {
                let src_off = rec_idx.checked_mul(src_stride_words)?;
                let dst_off = rec_idx.checked_mul(dst_stride_words)?;
                entries.push([
                    src_word0.checked_add(src_off)?,
                    dst_word0.checked_add(dst_off)?,
                    src_stride_words,
                    rec_idx,
                    cnt_word,
                    rec_flags,
                ]);
            }
        } else {
            direct_passes.push(build_direct_pass(inp)?);
        }
    }

    let groups = &storage[..active];
    let total_entries: usize = groups.iter().map(|g| g.entries.len()).sum();
    let total_words = total_entries.checked_mul(RECT_BATCH_ENTRY_WORDS)?;
    table_words.reserve(total_words);
    table_groups.reserve(groups.len());
    let mut cursor = 0u32;
    for g in groups {
        let entry_count = u32::try_from(g.entries.len()).ok()?;
        let next_cursor = cursor.checked_add(entry_count)?;
        table_words.extend_from_slice(g.entries.as_flattened());
        table_groups.push(PlannedTableGroup {
            src_base: g.src_base,
            count_base: g.count_base,
            dst_base: g.dst_base,
            first_entry: cursor,
            entry_count,
        });
        cursor = next_cursor;
    }
    Some(())
}

/// Converts one validated `RectBatchInput` into a self-contained direct-mode
/// pass (`flags = 1 | (has_count ? 2 : 0) | (is_mesh ? 4 : 0)`) requiring zero
/// upload table memory.
fn build_direct_pass(inp: RectBatchInput) -> Option<PlannedDirectPass> {
    if inp.records == 0 {
        return None;
    }
    let dst_stride = rect_dst_stride(inp.mesh, inp.stride)?;
    let src_bytes = validate_layout(
        (0, inp.stride, inp.records),
        inp.src_offset,
        inp.count_base.map(|_| inp.count_offset),
    )?;
    let dst_bytes = u64::from(dst_stride)
        .checked_mul(u64::from(inp.records))
        .filter(|&b| b <= u64::from(u32::MAX))?;
    if !inp.src_base.is_multiple_of(4)
        || !inp.dst_base.is_multiple_of(4)
        || !inp.dst_offset.is_multiple_of(4)
        || inp.count_base.is_some_and(|b| !b.is_multiple_of(4))
    {
        return None;
    }
    let src_fits_u32 =
        inp.src_offset.checked_add(src_bytes).is_some_and(|end| end <= u64::from(u32::MAX));
    let dst_fits_u32 =
        inp.dst_offset.checked_add(dst_bytes).is_some_and(|end| end <= u64::from(u32::MAX));
    let cnt_fits_u32 = inp.count_base.is_none_or(|_| {
        inp.count_offset.checked_add(4).is_some_and(|end| end <= u64::from(u32::MAX))
    });
    let (src_gpu, src_word_off) = if src_fits_u32 {
        (inp.src_base, (inp.src_offset as u32) / 4)
    } else {
        (inp.src_base.checked_add(inp.src_offset)?, 0u32)
    };
    let (dst_gpu, dst_word_off) = if dst_fits_u32 {
        (inp.dst_base, (inp.dst_offset as u32) / 4)
    } else {
        (inp.dst_base.checked_add(inp.dst_offset)?, 0u32)
    };
    let mesh_bit = if inp.mesh { 4u32 } else { 0u32 };
    let (count_gpu, count_word_off, direct_flags) = match inp.count_base {
        Some(cb) if cnt_fits_u32 => (cb, (inp.count_offset as u32) / 4, 3u32 | mesh_bit),
        Some(cb) => (cb.checked_add(inp.count_offset)?, 0u32, 3u32 | mesh_bit),
        None => (src_gpu, 0u32, 1u32 | mesh_bit),
    };
    Some(PlannedDirectPass {
        src_gpu,
        count_gpu,
        dst_gpu,
        constants: [
            inp.records,
            direct_flags,
            src_word_off,
            inp.stride / 4,
            count_word_off,
            dst_word_off,
        ],
        records: inp.records,
    })
}

/// Records all queued `jobs` of one zero-GS indirect rect wave into `list`
/// using one PSO bind, one table-driven `Dispatch(ceil(N/64), 1, 1)` per
/// distinct `(src_base, count_base, dst_base)` group, and one
/// [`crate::barriers::clamp_after`] barrier per distinct scratch `dst` buffer.
///
/// Fail-closed: if batch planning fails or upload scratch for the batch table
/// is unavailable, falls back to zero-allocation per-job direct-mode passes so
/// every valid enqueued scratch slot is guaranteed written.
pub(crate) fn record_rect_expand_batch(
    list: &HostList,
    jobs: &[RectExpandJob],
) -> Option<RectBatchStats> {
    record_rect_expand_batch_inner(list, jobs, false)
}

fn record_rect_expand_batch_inner(
    list: &HostList,
    jobs: &[RectExpandJob],
    force_table_scratch_fail: bool,
) -> Option<RectBatchStats> {
    if jobs.is_empty() {
        return Some(RectBatchStats {
            unique_jobs: 0,
            table_entries: 0,
            dispatches: 0,
            barriers: 0,
            used_direct_fallback: false,
        });
    }
    let batch = rect_batch_expand()?;
    RECT_SCRATCH.with(|slot| {
        if let Ok(mut scratch) = slot.try_borrow_mut() {
            record_rect_jobs(list, jobs, force_table_scratch_fail, batch, &mut scratch)
        } else {
            record_rect_jobs(list, jobs, force_table_scratch_fail, batch, &mut RectBatchScratch::default())
        }
    })
}

fn record_rect_jobs(
    list: &HostList,
    jobs: &[RectExpandJob],
    force_table_scratch_fail: bool,
    batch: &RectBatchExpand,
    scratch: &mut RectBatchScratch,
) -> Option<RectBatchStats> {
    let RectBatchScratch { inputs, unique_dsts, kept_raws, groups, plan } = scratch;
    inputs.clear();
    inputs.reserve(jobs.len());
    unique_dsts.clear();
    kept_raws.clear();
    let mut had_bad_job = false;
    let mut keep_once = |res: &ID3D12Resource| {
        let raw = res.as_raw() as usize;
        if !kept_raws.contains(&raw) {
            kept_raws.push(raw);
            list.keep(res);
        }
    };

    for (index, job) in jobs.iter().enumerate() {
        let valid_spec = rect_dst_stride(job.mesh, job.stride).is_some()
            && validate_layout(
                (0, job.stride, job.records),
                job.src_offset,
                job.count.as_ref().map(|(_, off)| *off),
            )
            .is_some();
        if !valid_spec {
            had_bad_job = true;
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    mesh = job.mesh,
                    stride = job.stride,
                    src_offset = job.src_offset,
                    records = job.records,
                    "zero-gs rect batch: skipping invalid job and using direct fallback for remaining slots (said once)"
                );
            });
            continue;
        }
        // SAFETY: live D3D12 buffer resources.
        let (src_base, dst_base) =
            unsafe { (job.src.GetGPUVirtualAddress(), job.dst.GetGPUVirtualAddress()) };
        let (count_base, count_offset) = match &job.count {
            Some((buf, off)) => {
                keep_once(buf);
                // SAFETY: live D3D12 buffer resource.
                (Some(unsafe { buf.GetGPUVirtualAddress() }), *off)
            }
            None => (None, 0),
        };
        keep_once(&job.src);
        keep_once(&job.dst);
        let dst_raw = job.dst.as_raw() as usize;
        if !unique_dsts.iter().any(|&i| jobs[i].dst.as_raw() as usize == dst_raw) {
            unique_dsts.push(index);
        }
        inputs.push(RectBatchInput {
            mesh: job.mesh,
            src_base,
            src_offset: job.src_offset,
            count_base,
            count_offset,
            dst_base,
            dst_offset: job.dst_offset,
            stride: job.stride,
            records: job.records,
        });
    }

    if inputs.is_empty() {
        return Some(RectBatchStats {
            unique_jobs: 0,
            table_entries: 0,
            dispatches: 0,
            barriers: 0,
            used_direct_fallback: had_bad_job,
        });
    }

    let mut used_direct_fallback = had_bad_job;
    let uploaded =
        match (!had_bad_job).then(|| plan_rect_batch_passes(inputs, groups, plan)).flatten() {
            Some(()) => {
                let maybe_table_gpu = if plan.table_words.is_empty() {
                    Ok(None)
                } else if force_table_scratch_fail {
                    Err(())
                } else {
                    match (plan.table_words.len() as u64)
                        .checked_mul(4)
                        .and_then(|bytes| list.scratch(bytes).map(|(gpu, ptr)| (bytes, gpu, ptr)))
                    {
                        Some((table_bytes, gpu, cpu_ptr)) => {
                            // SAFETY: `cpu_ptr` points to `table_bytes` writable mapped upload
                            // bytes kept alive by `list` until reset.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    plan.table_words.as_ptr().cast::<u8>(),
                                    cpu_ptr,
                                    table_bytes as usize,
                                );
                            }
                            Ok(Some(gpu))
                        }
                        None => Err(()),
                    }
                };
                maybe_table_gpu.ok()
            }
            None => None,
        };
    let table_gpu = match uploaded {
        Some(gpu) => gpu,
        None => {
            used_direct_fallback = true;
            plan.table_words.clear();
            plan.table_groups.clear();
            plan.direct_passes.clear();
            plan.direct_passes.extend(inputs.iter().copied().filter_map(build_direct_pass));
            None
        }
    };
    let table_entries = plan.table_words.len() / RECT_BATCH_ENTRY_WORDS;
    let table_groups = &plan.table_groups;
    let direct_passes = &plan.direct_passes;
    let dispatches = table_groups.len() + direct_passes.len();
    if dispatches == 0 {
        return Some(RectBatchStats {
            unique_jobs: inputs.len(),
            table_entries: 0,
            dispatches: 0,
            barriers: 0,
            used_direct_fallback,
        });
    }

    crate::barriers::flush_for_dispatch(list);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, dispatches as u64);

    // SAFETY: open command list; live root signature, PSO, source/count/table/dst buffers.
    unsafe {
        let l = list.list();
        l.SetComputeRootSignature(&batch.root);
        l.SetPipelineState(&batch.pso);
        if let Some(tgpu) = table_gpu {
            l.SetComputeRootShaderResourceView(3, tgpu);
            for g in table_groups {
                let constants = [g.entry_count, 0u32, g.first_entry, 0u32, 0u32, 0u32];
                l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                l.SetComputeRootShaderResourceView(1, g.src_base);
                l.SetComputeRootShaderResourceView(2, g.count_base.unwrap_or(g.src_base));
                l.SetComputeRootUnorderedAccessView(4, g.dst_base);
                l.Dispatch(g.entry_count.div_ceil(64), 1, 1);
            }
        }
        for p in direct_passes {
            l.SetComputeRoot32BitConstants(0, 6, p.constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, p.src_gpu);
            l.SetComputeRootShaderResourceView(2, p.count_gpu);
            l.SetComputeRootShaderResourceView(3, table_gpu.unwrap_or(p.src_gpu));
            l.SetComputeRootUnorderedAccessView(4, p.dst_gpu);
            l.Dispatch(p.records.div_ceil(64), 1, 1);
        }
    }
    list.mark_work();
    for &index in unique_dsts.iter() {
        crate::barriers::clamp_after(list, &jobs[index].dst);
    }

    Some(RectBatchStats {
        unique_jobs: inputs.len(),
        table_entries,
        dispatches,
        barriers: unique_dsts.len(),
        used_direct_fallback,
    })
}

/// Why an indirect dispatch of a program with a group base is executed as
/// the title made it, not in parts ([`bounded`]): what keeps its record at
/// or below [`PART`] groups in x at every render size the layer gives (at
/// most 3840x2160: 240 x 136 tiles of 16 pixels), or that nothing read
/// says it can pass them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The CPU writes the count and caps it: the batch cull's blocks
    /// (at most 17 and 1,024).
    Cpu = 0,
    /// The writer adds a fixed amount once per group of a dispatch of its
    /// own (the classified gathers, at most 9,180 at 2160p; the
    /// reconstruction, 1,170 at 1080p; the water simulation, 1,024).
    Writer = 1,
    /// The writer adds once per 16x16 tile of the screen (at most 32,640).
    Screen = 2,
    /// No bound is read for it, and nothing read says its record can pass
    /// the limit (it is not one of [`OVER`]); a diagnostics build checks
    /// every such record ([`record_check`]).
    Unread = 3,
}

/// How an [`OVER`] program's indirect dispatch X group count scales with
/// resolution, for Loom C53 (`LARP_SMART_SPLIT=1`) resolution-aware clamp
/// elision and split trimming.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OverKind {
    /// One group per 8x8 screen tile (`ceil(W/8) * ceil(H/8)`):
    /// 32,400 at 1080p (1 part), 57,600 at 1440p (1 part), 129,600 at 2160p (2 parts).
    Tile8x8,
    /// Four 8x8 groups per 16x16 screen tile (`4 * ceil(W/16) * ceil(H/16)`), matching
    /// the full-resolution reflection temporal resolves (`34992f2b65a789a5`,
    /// `71883e40620a567a`) whose work lists emit 4 quarters per 16x16 tile:
    /// 32,640 at 1080p (1 part), 65,856 at 2688x1560 (2 parts), 129,600 at 2160p (2 parts).
    Tile16x16x4,
    /// FinalGather: 8 groups per 16x16 screen tile (`ceil(W/16) * ceil(H/16) * 8`):
    /// 65,280 at 1080p (1 part), 115,200 at 1440p (2 parts), 259,200 at 2160p (4 parts).
    FinalGather16x16x8,
    /// Depends on scene content rather than screen tiles: always keep full [`SPLIT`].
    ByContent,
    ScreenProbes,
    TraceTiles { groups_per_16x16: u32, traced_view: u32 },
    TraceRayBins { traced_view: u32 },
}

const RAYS_PER_GROUP: u128 = 32;
const LEAST_RAY_BLOCK_SIDE: u32 = 32;
const RAY_BINS_PER_BLOCK: u128 = 8;

fn tiles(width: u32, height: u32, side: u32) -> u128 {
    u128::from(width.div_ceil(side)) * u128::from(height.div_ceil(side))
}

// GenerateRayBinOffsets (9d1d228b) adds ceil(count / 32) per nonempty
// block/bin pair. The eight bins are local to a block, not shared across
// the grid. Even 128-wide blocks can exceed one part at 1920x1080.
fn most_ray_bin_groups(width: u32, height: u32) -> u128 {
    let rays = u128::from(width) * u128::from(height);
    let bins = tiles(width, height, LEAST_RAY_BLOCK_SIDE) * RAY_BINS_PER_BLOCK;
    (rays + bins * (RAYS_PER_GROUP - 1)).div_ceil(RAYS_PER_GROUP)
}

const GROUPS_PER_PROBE_WITH_BIN_TAILS: u128 = 8;
const STOCK_PROBE_SPACING: u32 = 32;
const MAX_16BIT_PROBES: u64 = 65_535;

fn probe_grid_fits_u16(width: u32, height: u32) -> bool {
    width > 0
        && height > 0
        && u64::from(width.div_ceil(8)) * u64::from(height.div_ceil(8)) <= MAX_16BIT_PROBES
}

fn parse_probe_spacing(raw: Option<&str>, unsafe_raw: Option<&str>, dims: (u32, u32)) -> u32 {
    let unsafe_ok = unsafe_raw.map(str::trim) == Some("1");
    match raw.map(str::trim) {
        None | Some("" | "32") => STOCK_PROBE_SPACING,
        Some(other @ ("16" | "8")) => {
            if unsafe_ok && probe_grid_fits_u16(dims.0, dims.1) {
                if other == "8" { 8 } else { 16 }
            } else {
                STOCK_PROBE_SPACING
            }
        }
        Some(_) => STOCK_PROBE_SPACING,
    }
}

fn probe_spacing_env() -> &'static (Option<String>, Option<String>) {
    static ENV: std::sync::OnceLock<(Option<String>, Option<String>)> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        (
            std::env::var("LARP_RT_Q3_PROBES").ok(),
            std::env::var("LARP_RT_Q3_PROBES_UNSAFE").ok(),
        )
    })
}

fn probe_spacing_for(width: u32, height: u32) -> u32 {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let (raw, unsafe_raw) = probe_spacing_env();
    let spacing = parse_probe_spacing(raw.as_deref(), unsafe_raw.as_deref(), (width, height));
    if spacing == STOCK_PROBE_SPACING
        && matches!(raw.as_deref().map(str::trim), Some("16" | "8"))
        && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        tracing::warn!(
            requested = raw.as_deref().unwrap_or(""),
            unsafe_gate = unsafe_raw.as_deref().map(str::trim) == Some("1"),
            width,
            height,
            "LARP_RT_Q3_PROBES dense spacing failed closed to stock 32 in indirect split (requires LARP_RT_Q3_PROBES_UNSAFE=1 and non-zero dims with ceil(w/8)*ceil(h/8) <= 65535)"
        );
    }
    spacing
}

#[cfg(test)]
fn probe_spacing() -> u32 {
    let packed = OUTPUT_SIZE.load(std::sync::atomic::Ordering::Relaxed);
    let output_size = ((packed >> 32) as u32, packed as u32);
    let (w, h) = resolve_smart_split_dims(output_size, crate::dlss::live_sizes(), true);
    probe_spacing_for(w, h)
}

fn probe_parts_for(spacing: u32, width: u32, height: u32) -> u32 {
    if width == 0 || height == 0 {
        return MOST_PARTS;
    }
    let probes = u128::from(width.div_ceil(spacing)) * u128::from(height.div_ceil(spacing));
    (probes * GROUPS_PER_PROBE_WITH_BIN_TAILS).div_ceil(u128::from(PART)).clamp(1, u128::from(MOST_PARTS)) as u32
}

/// Active swap chain output size `(width << 32) | height` for Loom C53.
/// `0` before the first swap chain is created (conservative fallback to [`SPLIT`]).
static OUTPUT_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Loom C53 telemetry: `[clamps_elided, empty_parts_trimmed]`.
static SMART_SPLIT_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Records the active swap chain output resolution for Loom C53 (`LARP_SMART_SPLIT`).
pub fn set_output_size(width: u32, height: u32) {
    let packed = (u64::from(width) << 32) | u64::from(height);
    OUTPUT_SIZE.store(packed, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn swap_output_size(width: u32, height: u32) -> (u32, u32) {
    let packed = (u64::from(width) << 32) | u64::from(height);
    let prev = OUTPUT_SIZE.swap(packed, std::sync::atomic::Ordering::Relaxed);
    ((prev >> 32) as u32, prev as u32)
}

#[allow(dead_code)]
pub(crate) fn take_smart_split_stats() -> [u64; 2] {
    [
        SMART_SPLIT_STATS[0].swap(0, std::sync::atomic::Ordering::Relaxed),
        SMART_SPLIT_STATS[1].swap(0, std::sync::atomic::Ordering::Relaxed),
    ]
}

/// The programs whose indirect dispatches can pass [`PART`] groups in x
/// ([`bound_split`]), paired with how their bound scales with resolution.
/// By hash, in order.
const OVER: &[(&str, OverKind)] = &[
    ("0873f80dd84a3c5c", OverKind::TraceRayBins { traced_view: 56 }), // CS_RaytraceShadows_Mixed: 116,177 at 2160p (Legend 1fcedc3)
    ("09a73f5bcb3ee2e8", OverKind::TraceTiles { groups_per_16x16: 4, traced_view: 16 }), // CS_RayBudgeting_Fill: 80,172 at 2160p (Legend 1fcedc3)
    ("0ea6fac38d096770", OverKind::ByContent),          // DenoiseShadowMaskLDSPacked: by content
    ("0f303afc7d91c03a", OverKind::ByContent),
    ("1a90e86251be0059", OverKind::ByContent),
    ("1f1fbd86759b3da2", OverKind::Tile8x8),            // ProjDecalReduceClassification_Scalarized: 129,600 at 2160p
    ("2dc364df5d3278b8", OverKind::FinalGather16x16x8), // FinalGather_0_1_1_0: 115,200 at 1440p
    ("306e8053bb5c7b83", OverKind::ScreenProbes),
    ("34992f2b65a789a5", OverKind::Tile16x16x4),        // TemporalResolve1_Alpha: 4 * ceil(W/16) * ceil(H/16)
    ("3adb6fc86da11a5b", OverKind::ScreenProbes),
    ("4031c6c05fa7ec48", OverKind::Tile16x16x4),        // CS_TemporalResolveOpaque_FrameStatistics: 80,172 at 2160p (Legend 1fcedc3)
    ("559d9f0184e15fe3", OverKind::ByContent),          // TraceShadowRays_Checkerboard: by content
    ("71883e40620a567a", OverKind::Tile16x16x4),        // TemporalResolve2_Opaque_FrameStatistics: 4 * ceil(W/16) * ceil(H/16)
    ("731a39171b568298", OverKind::ByContent),
    ("940c2635dc1312f4", OverKind::FinalGather16x16x8), // FinalGather_1_1_1_0: 115,200 at 1440p
    ("9ac4b1d124bf5473", OverKind::ScreenProbes),
    ("b96880482a17f632", OverKind::Tile8x8),            // ProjDecalReduceClassification_Vectorized
    ("c4183d3cbee28e8e", OverKind::Tile8x8),            // ProjDecalResolve_Vectorized
    ("cad2edef5ecea3ba", OverKind::Tile8x8),            // Transmission: 129,600 at 2160p
    ("e4a9f58e3acfcf7b", OverKind::Tile8x8),            // ProjDecalResolve_Scalarized
    ("f22a76fcb967ee59", OverKind::ScreenProbes),
    ("f41afb810c1e29c6", OverKind::TraceTiles { groups_per_16x16: 8, traced_view: 24 }), // CS_GenerateShaderBins_Tiled: 160,344 at 2160p, 66,360 at 1440p (Legend 1fcedc3)
];

/// Number of [`PART`]-group parts required for `kind` at output `width x height`
/// (`1` means no split and no clamp needed).
fn split_parts_for(kind: OverKind, width: u32, height: u32) -> u32 {
    if kind == OverKind::ScreenProbes {
        return probe_parts_for(probe_spacing_for(width, height), width, height);
    }
    if width == 0 || height == 0 {
        return SPLIT;
    }
    let max_groups: u128 = match kind {
        OverKind::ByContent => return SPLIT,
        OverKind::ScreenProbes => unreachable!(),
        OverKind::Tile8x8 => tiles(width, height, 8),
        OverKind::Tile16x16x4 => tiles(width, height, 16) * 4,
        OverKind::FinalGather16x16x8 => tiles(width, height, 16) * 8,
        OverKind::TraceTiles { groups_per_16x16, .. } => tiles(width, height, 16) * u128::from(groups_per_16x16),
        OverKind::TraceRayBins { .. } => most_ray_bin_groups(width, height),
    };
    max_groups.div_ceil(u128::from(PART)).clamp(1, u128::from(SPLIT)) as u32
}

/// Loom C53 (`LARP_SMART_SPLIT`): how many split parts `hash` needs at the
/// active output resolution. `None` means `groups <= PART` is guaranteed so
/// the clamp compute dispatch, clamp barrier, and extra `ExecuteIndirect`
/// calls are elided completely.
pub(crate) fn split_parts(hash: &str, traced: impl FnOnce(u32) -> Option<(u32, u32)>) -> Option<u32> {
    let idx = OVER.binary_search_by_key(&hash, |&(h, _)| h).ok()?;
    let kind = OVER[idx].1;
    let probes = kind == OverKind::ScreenProbes;
    let nosplit = larp_shader::emit::indirect_nosplit_enabled();
    if !probes && !nosplit && !crate::perf_flags::smart_split() {
        return Some(SPLIT);
    }
    let traced = match kind {
        OverKind::TraceTiles { traced_view, .. } | OverKind::TraceRayBins { traced_view } => traced(traced_view),
        _ => None,
    };
    let (w, h) = traced.unwrap_or_else(|| {
        let packed = OUTPUT_SIZE.load(std::sync::atomic::Ordering::Relaxed);
        resolve_smart_split_dims(
            ((packed >> 32) as u32, packed as u32),
            crate::dlss::live_sizes(),
            probes || nosplit || crate::perf_flags::fix_bound_split_render_res(),
        )
    });
    let n = split_parts_for(kind, w, h);
    if n <= 1 {
        SMART_SPLIT_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    if n < SPLIT {
        SMART_SPLIT_STATS[1].fetch_add(u64::from(SPLIT - n), std::sync::atomic::Ordering::Relaxed);
    }
    Some(n)
}

/// The programs whose record's bound is read ([`Bound`]), by hash, in
/// order.
const BOUNDED: &[(&str, Bound)] = &[
    ("0184869d6e47e5fa", Bound::Writer), // Gather_Classified_8
    ("037ba4fa5aecbf89", Bound::Writer), // Gather_Classified_15
    ("06796b9a23b4a7b1", Bound::Writer), // GatherRaymarchedLocalLightsClassified13
    ("0a4eca09cad151c0", Bound::Writer), // Gather_Classified_31
    ("0d6e8ac93ccea91b", Bound::Writer), // GatherRaymarchedLocalLightsClassified6
    ("13f18b271bfdaca6", Bound::Writer), // GatherRaymarchedLocalLightsClassified28
    ("1ac5f63486c4698b", Bound::Writer), // GatherRaymarchedLocalLightsClassified30
    ("20ab5ea44cad8dca", Bound::Writer), // GatherRaymarchedLocalLightsClassified3
    ("26cf79a814c4a7c8", Bound::Writer), // Gather_Classified_25
    ("2854b7f2e22168ed", Bound::Screen), // NearPlaneTileClassificationSingleRender_UseEarlyOut
    ("2862e80ae0bfbd1f", Bound::Writer), // Gather_Classified_5
    ("2d1a812e23c2b70f", Bound::Writer), // GatherRaymarchedLocalLightsClassified11
    ("2dc1a06791036e46", Bound::Writer), // GatherRaymarchedLocalLightsClassified8
    ("374e035a642e7955", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    ("38c735dff962d023", Bound::Writer), // Sweep
    ("3b471c122be79b3e", Bound::Cpu), // BatchCullMeshlets
    ("481d8caa494c661c", Bound::Writer), // Gather_Classified_22
    ("4a88a9732b2f30c4", Bound::Writer), // GatherRaymarchedLocalLightsClassified10
    ("4c97c2ac777ebc3c", Bound::Writer), // GatherRaymarchedLocalLightsClassified5
    ("4c9cd93d98b9347f", Bound::Writer), // GatherRaymarchedLocalLightsClassified15
    ("4fed4bf6248dbea2", Bound::Writer), // GatherRaymarchedLocalLightsClassified29
    ("542917a7b1af4dcd", Bound::Writer), // GatherRaymarchedLocalLightsClassified21
    ("5b919f378a79b1a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified19
    ("5d31643ffcd84085", Bound::Writer), // Gather_Classified_27
    ("5d6ccbb896943e8f", Bound::Screen), // NearPlaneTileClassificationSingleRender
    ("5e197ce95da2d6ad", Bound::Writer), // GatherRaymarchedLocalLightsClassified22
    ("63381c3250b287fa", Bound::Screen), // SpatialFilter_Std
    ("6697dff15287e544", Bound::Writer), // GatherRaymarchedLocalLightsClassified16
    ("6f47c21364591991", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck
    ("7398df71d31fc190", Bound::Writer), // GatherRaymarchedLocalLightsClassified4
    ("756fa3f4e4b4e935", Bound::Writer), // Gather_Classified_29
    ("764ca63daec9c616", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows
    ("776d835da5ffa646", Bound::Writer), // Gather_Classified_18
    ("782e8e19cfa21ce1", Bound::Writer), // GatherRaymarchedLocalLightsClassified12
    ("7a071f906f98311b", Bound::Writer), // GatherRaymarchedLocalLightsClassified20
    ("7c1419b5888b6d38", Bound::Writer), // Gather_Classified_4
    ("7cd148448c6f5f5e", Bound::Screen), // ClearTileSingleRender
    ("84eafa50504bc9ef", Bound::Writer), // Gather_Classified_16
    ("85f8e9aba7fde2a6", Bound::Writer), // Gather_Classified_20
    ("87df99711607dd60", Bound::Writer), // Gather_Classified_19
    ("8a7b68076089f7a8", Bound::Writer), // Gather_Classified_17
    ("8bbcbda6008eaa37", Bound::Writer), // Gather_Classified_2
    ("8d0899ce5fcf72a7", Bound::Writer), // GatherRaymarchedLocalLightsClassified9
    ("90f66a7ce8cd6085", Bound::Writer), // Gather_Classified_7
    ("9146291b38ea9ce1", Bound::Cpu), // BatchCullInitArgs
    ("915ed81ea580a276", Bound::Writer), // Gather_Classified_3
    ("919bafe017d59512", Bound::Writer), // Gather_Classified_11
    ("95233550c259a69e", Bound::Writer), // GatherRaymarchedLocalLightsClassified31
    ("962a7cfc5520cf4f", Bound::Writer), // GatherRaymarchedLocalLightsClassified7
    ("982f3cccd5c04294", Bound::Writer), // ReconstructRaymarchClassifiedNoAlpha
    ("9c15f00bc28065f6", Bound::Writer), // GatherRaymarchedLocalLightsClassified0
    ("9c6637ef8c1f1d96", Bound::Writer), // Gather_Classified_13
    ("a76402b7158613cf", Bound::Writer), // Gather_Classified_23
    ("a9983f75e1e974a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified14
    ("aa1b3f9d32f16240", Bound::Screen), // FillTileSingleRender
    ("ab8bd5a9904baf76", Bound::Writer), // GatherRaymarchedLocalLightsClassified2
    ("b3077d23eaff71b8", Bound::Writer), // Gather_Classified_14
    ("b461734931c923ed", Bound::Writer), // GatherRaymarchedLocalLightsClassified18
    ("b4939788e50c1ed7", Bound::Writer), // Gather_Classified_12
    ("b90ad53ea8b086b0", Bound::Writer), // GatherRaymarchedLocalLightsClassified26
    ("bba90b2f0ff2eada", Bound::Writer), // Gather_Classified_9
    ("bc6ca78d5425c179", Bound::Writer), // Gather_Classified_1
    ("c33149466b5352ed", Bound::Writer), // Gather_Classified_28
    ("c5c4a7e31b5aa399", Bound::Writer), // GatherRaymarchedLocalLightsClassified27
    ("c7feccae4e01e454", Bound::Writer), // Gather_Classified_0
    ("ce30cb330ef34306", Bound::Writer), // Gather_Classified_10
    ("d1934235b4c1a802", Bound::Writer), // GatherRaymarchedLocalLightsClassified17
    ("d6328cc01ebc6026", Bound::Screen), // FillTileSingleRender_BoundsCheck
    ("d650520811a54b13", Bound::Screen), // ClearTileSingleRender_BoundsCheck
    ("d9978c76c746d809", Bound::Writer), // ReconstructRaymarchClassifiedFull
    ("dafaedf3b3cf3c09", Bound::Writer), // GatherRaymarchedLocalLightsClassified1
    ("db18772fff8e2c62", Bound::Writer), // Gather_Classified_21
    ("dd1a1a8167ae636e", Bound::Writer), // Gather_Classified_24
    ("df3aef23e6df0b24", Bound::Writer), // Gather_Classified_6
    ("e1efefa86dc88889", Bound::Writer), // ComputeTimestep
    ("e5008781a83e9e6d", Bound::Writer), // Gather_Classified_26
    ("e510f34f4e2abadb", Bound::Writer), // GatherRaymarchedLocalLightsClassified23
    ("e71c92f2a86c8760", Bound::Writer), // GatherRaymarchedLocalLightsClassified24
    ("e8dae012dd07a9ba", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows_Prev
    ("ede59e0c382bd4d9", Bound::Writer), // Gather_Classified_30
    ("fb251bdc3c450bd3", Bound::Writer), // GatherRaymarchedLocalLightsClassified25
    ("fc5e66f8f873d3bb", Bound::Cpu), // BatchCullMeshlets_Prev
    ("ff6fdf23ce0b9048", Bound::Screen), // SpatialFilter
];

/// Whether an indirect dispatch of program `hash` is executed as the title
/// made it, and why: every program but those of [`OVER`].
pub(crate) fn bounded(hash: &str) -> Option<Bound> {
    if OVER.binary_search_by_key(&hash, |&(h, _)| h).is_ok() {
        return None;
    }
    Some(BOUNDED.binary_search_by(|(h, _)| (*h).cmp(hash)).map_or(Bound::Unread, |i| BOUNDED[i].1))
}

/// Diagnostics: in `list`, before the execution of the record at `src` of a
/// program [`bounded`] exempts, one group of the clamp's pipeline that reads
/// the record and notes in the list's budget words whether a dimension
/// passes [`PART`] (word 7) and the largest x (word 8). It writes no record
/// and charges no budget: no barrier after it. The title's barrier that
/// orders the clamp's read of a record (`crate::barriers` `Read::widen`)
/// orders it. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). False, with nothing recorded, if the
/// record or the clamp is not there.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(list: &HostList, (src, src_offset): (&ID3D12Resource, u64), tag: u32) -> bool {
    let Some(bytes) = validate_layout((2, 12, 1), src_offset, None) else { return false };
    let (Some(c), Some(budget)) = (clamp(), list.budget()) else { return false };
    // SAFETY: a live D3D12 buffer resource.
    let base = unsafe { src.GetGPUVirtualAddress() };
    let (src_gpu, args_offset) = match src_offset.checked_add(bytes).filter(|&end| end <= u64::from(u32::MAX)) {
        Some(_) => (base, src_offset as u32),
        None => (base + src_offset, 0),
    };
    if !src_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    list.note_op(|| "check (ours, the group counts of a record executed as made by its count's bound)".to_owned());
    let constants = [2u32, 12, 1, args_offset, CHECK, tag];
    // SAFETY: an open list; our root signature and pipeline; the record's
    // buffer and the list's budget words, live. Nothing is written but the
    // budget's words 7 and 8, by atomics.
    unsafe {
        let l = list.list();
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRootUnorderedAccessView(4, budget);
        l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, src_gpu);
        // Not written in the check mode.
        l.SetComputeRootUnorderedAccessView(3, budget);
        l.Dispatch(1, 1, 1);
    }
    list.budget_charged();
    true
}

/// Diagnostics, from the budget words of a list's last run (word 7: exempt
/// records that asked more than [`PART`] groups in a dimension; word 8: the
/// largest x one asked; word 9: the tag of a program one of them was of,
/// its hash's first eight digits), since the last report.
#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The clamp into `list`'s scratch buffer `dst` from `at` bytes on, a place
/// no earlier clamp of the recording wrote (`HostList::indirect_slot`):
/// the scratch stays common, nothing orders the clamp's write after earlier
/// work (the title's barrier, widened, orders the record it reads), and one
/// global barrier orders it before the fetch.
#[allow(clippy::too_many_arguments)]
fn clamp_into_at(
    list: &HostList,
    c: &Clamp,
    (dst, at): (&ID3D12Resource, u64),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
) -> bool {
    // Loom C67B: clamp is a compute dispatch; flush_for_dispatch preserves
    // deferred graphics shading sync while ordering pending title barriers.
    crate::barriers::flush_for_dispatch(list);
    let recorded = record_clamp_at(c, list.list(), (dst, at), budget, src, count, spec, how);
    if recorded {
        list.budget_charged();
        crate::barriers::clamp_after(list, dst);
    }
    recorded
}

/// Records the clamp, the records written from `dst_at` bytes into `dst`,
/// with no barrier and no transition ([`record_passes`]). `how`:
/// [`IN_PARTS`] with a record count at [`PART_COUNT_SHIFT`] bounds a split dispatch. False,
/// with nothing recorded, if the layout or the addresses do not fit the
/// clamp.
#[allow(clippy::too_many_arguments)]
fn record_clamp_at(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, dst_at): (&ID3D12Resource, u64),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress() + dst_at) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [kind, stride, records, args_offset, has_count | how, count_offset];
    record_passes(c, l, budget, &[(src_gpu, count_gpu, dst_gpu, constants, records)]);
    true
}

/// One pass of the clamp: the source, count (or table) and destination
/// GPU addresses, its constants, and its records.
type Pass = (u64, u64, u64, [u32; 6], u32);

/// Records `passes` into `l`, the passes alone (the caller orders them,
/// [`clamp_into_at`]).
fn record_passes(c: &Clamp, l: &ID3D12GraphicsCommandList, budget: u64, passes: &[Pass]) {
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion, and the
    // scratch destination stays `COMMON`, as the host copies do.
    unsafe {
        let mut bound = false;
        for &(src_gpu, count_gpu, dst_gpu, constants, records) in passes {
            if records == 0 {
                continue;
            }
            if !bound {
                l.SetComputeRootSignature(&c.root);
                l.SetPipelineState(&c.pso);
                l.SetComputeRootUnorderedAccessView(4, budget);
                bound = true;
            }
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
    }
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(crate) fn test_make_clamp(
    device: &ID3D12Device,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let c = make_from(device, SOURCE)?;
    Ok((c.root, c.pso))
}

#[cfg(all(test, feature = "runtime-shader-compiler"))]
pub(crate) fn test_make_rect_batch(
    device: &ID3D12Device,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let b = make_rect_batch_for(device)?;
    Ok((b.root, b.pso))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_scattering_and_trail_passes_split_in_parts() {
        assert!(OVER.windows(2).all(|w| w[0].0 < w[1].0));
        for hash in ["0f303afc7d91c03a", "1a90e86251be0059", "731a39171b568298"] {
            assert!(OVER.binary_search_by_key(&hash, |&(h, _)| h).is_ok(), "{hash}");
            assert_eq!(bounded(hash), None, "{hash}");
            assert_eq!(split_parts(hash, |_| panic!("{hash} has no traced view")), Some(SPLIT), "{hash}");
        }
    }

    const RAY_TRACE: &str = "0873f80dd84a3c5c";
    const RAY_BUDGET: &str = "09a73f5bcb3ee2e8";
    const RAY_SHADER_BINS: &str = "f41afb810c1e29c6";

    fn traced_parts(hash: &str, extent: (u32, u32)) -> Option<u32> {
        split_parts(hash, |_| Some(extent))
    }

    #[test]
    fn traced_passes_take_only_the_parts_their_trace_size_needs() {
        assert!(larp_shader::emit::indirect_nosplit_enabled(), "LARP_INDIRECT_NOSPLIT is off for this test run");
        for hash in [RAY_TRACE, RAY_BUDGET, RAY_SHADER_BINS] {
            assert_eq!(bounded(hash), None, "{hash}");
            for extent in [(216, 120), (960, 544), (1280, 720)] {
                assert_eq!(traced_parts(hash, extent), None, "{hash} at {extent:?}");
            }
        }
        assert_eq!(traced_parts(RAY_BUDGET, (1920, 1080)), None);
        assert_eq!(traced_parts(RAY_SHADER_BINS, (1920, 1080)), None);
        assert_eq!(traced_parts(RAY_TRACE, (1920, 1080)), Some(2));
        assert_eq!(traced_parts(RAY_BUDGET, (3840, 2160)), Some(2));
        assert_eq!(traced_parts(RAY_SHADER_BINS, (3840, 2160)), Some(4));
        assert_eq!(traced_parts(RAY_TRACE, (3840, 2160)), Some(SPLIT));
        assert_eq!(traced_parts(RAY_TRACE, (0, 0)), Some(SPLIT));
    }

    #[test]
    fn traced_passes_split_exactly_when_their_groups_pass_one_part() {
        assert_eq!(traced_parts(RAY_SHADER_BINS, (16 * 8_191, 16)), None);
        assert_eq!(traced_parts(RAY_SHADER_BINS, (16 * 8_192, 16)), Some(2));
        assert_eq!(traced_parts(RAY_BUDGET, (16 * 16_383, 16)), None);
        assert_eq!(traced_parts(RAY_BUDGET, (16 * 16_384, 16)), Some(2));
    }

    #[test]
    fn traced_groups_cover_the_records_the_title_wrote() {
        let recorded_tiles = 20_043;
        assert!(tiles(3840, 2160, 16) * 4 >= recorded_tiles * 4);
        assert!(tiles(3840, 2160, 16) * 8 >= recorded_tiles * 8);
        for (render, traced) in [((1920, 1088), (960, 544)), ((2560, 1440), (1280, 720)), ((3840, 2160), (1920, 1080)), ((2561, 1441), (1281, 721))] {
            assert!(tiles(render.0, render.1, 16) <= tiles(traced.0, traced.1, 16) * 4, "{render:?}");
        }
        for side in [32u32, 64, 128] {
            let bins = tiles(1920, 1080, side) * RAY_BINS_PER_BLOCK;
            let worst_tails = (1920 * 1080 + bins * (RAYS_PER_GROUP - 1)).div_ceil(RAYS_PER_GROUP);
            assert!(most_ray_bin_groups(1920, 1080) >= worst_tails, "{side}");
        }
    }

    #[test]
    fn ray_bin_tails_can_exceed_one_part_at_1080p() {
        // 15 columns of 128-wide blocks, with eight full rows and a
        // 56-pixel tail. Each block can populate all eight count slots.
        let groups = |pixels: u32| (pixels - 7).div_ceil(32) + 7;
        let count = 15 * (8 * groups(128 * 128) + groups(128 * 56));
        assert_eq!(count, 65_745);
        assert!(count > PART);
        assert!(u128::from(count) <= most_ray_bin_groups(1920, 1080));
        assert_eq!(traced_parts(RAY_TRACE, (1920, 1080)), Some(2));
    }

    #[test]
    fn an_unread_trace_size_is_bounded_by_the_render_size() {
        let (w, h) = resolve_smart_split_dims((3840, 2160), Some(([1920, 1088], [3840, 2160])), true);
        let at = |hash: &str| split_parts_for(OVER[OVER.binary_search_by_key(&hash, |&(h, _)| h).unwrap()].1, w, h);
        assert_eq!([at(RAY_BUDGET), at(RAY_SHADER_BINS), at(RAY_TRACE)], [1, 1, 2]);
    }

    const SCREEN_PROBE_TRACES: [&str; 4] = ["306e8053bb5c7b83", "3adb6fc86da11a5b", "9ac4b1d124bf5473", "f22a76fcb967ee59"];

    #[test]
    fn screen_probe_traces_split_by_probe_spacing_and_render_size() {
        assert!(OVER.windows(2).all(|w| w[0].0 < w[1].0));
        for hash in SCREEN_PROBE_TRACES {
            let idx = OVER.binary_search_by_key(&hash, |&(h, _)| h).unwrap();
            assert_eq!(OVER[idx].1, OverKind::ScreenProbes, "{hash}");
            assert_eq!(bounded(hash), None, "{hash}");
        }
        assert_eq!(OVER.iter().filter(|(_, kind)| *kind == OverKind::ScreenProbes).count(), 4);
        assert_eq!(probe_parts_for(8, 2560, 1440), 8);
        assert_eq!(probe_parts_for(8, 3840, 2160), 16);
        assert_eq!(probe_parts_for(8, 1920, 1080), 4);
        assert_eq!(probe_parts_for(16, 2560, 1440), 2);
        assert_eq!(probe_parts_for(16, 3840, 2160), 4);
        for (width, height) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            assert_eq!(probe_parts_for(STOCK_PROBE_SPACING, width, height), 1, "{width}x{height}");
        }
        assert_eq!(probe_parts_for(8, 8 * 65_535, 1), 8);
        assert_eq!(probe_parts_for(8, 0, 1440), MOST_PARTS);
        assert_eq!(probe_parts_for(8, u32::MAX, u32::MAX), MOST_PARTS);
        assert!(u64::from(MOST_PARTS) * u64::from(PART) <= 1 << 20);
        assert!(SPLIT <= MOST_PARTS, "the water split reads no record the bound did not write");
        for (width, height) in [(0, 0), (1920, 1080), (2560, 1440), (3840, 2160), (7680, 4320), (u32::MAX, u32::MAX)] {
            for spacing in [8, 16, STOCK_PROBE_SPACING] {
                assert!(probe_parts_for(spacing, width, height) <= MOST_PARTS, "{spacing} px at {width}x{height}");
            }
            for kind in [OverKind::ByContent, OverKind::Tile8x8, OverKind::Tile16x16x4, OverKind::FinalGather16x16x8] {
                assert!(split_parts_for(kind, width, height) <= SPLIT, "{kind:?} at {width}x{height}");
            }
        }
    }

    #[test]
    fn probe_spacing_fails_closed_without_unsafe_gate_and_u16_grid_fit() {
        for raw in [None, Some(""), Some("32"), Some(" 16 "), Some("8"), Some("4"), Some("bogus")] {
            assert_eq!(parse_probe_spacing(raw, None, (0, 0)), STOCK_PROBE_SPACING, "{raw:?}");
            assert_eq!(
                parse_probe_spacing(raw, None, (1920, 1080)),
                STOCK_PROBE_SPACING,
                "without unsafe gate: {raw:?}"
            );
            assert_eq!(
                parse_probe_spacing(raw, Some("0"), (1920, 1080)),
                STOCK_PROBE_SPACING,
                "unsafe=0: {raw:?}"
            );
        }
        // With explicit unsafe gate, only non-zero dims fitting in u16 probe IDs (<= 65,535) unlock 8/16.
        assert_eq!(parse_probe_spacing(Some("8"), Some("1"), (1920, 1080)), 8);
        assert_eq!(parse_probe_spacing(Some(" 16 "), Some("1"), (2560, 1440)), 16);
        assert_eq!(parse_probe_spacing(Some("8"), Some("1"), (0, 1080)), STOCK_PROBE_SPACING);
        assert_eq!(parse_probe_spacing(Some("8"), Some("1"), (1920, 0)), STOCK_PROBE_SPACING);
        assert_eq!(parse_probe_spacing(Some("8"), Some("1"), (3440, 1440)), STOCK_PROBE_SPACING);
        assert_eq!(parse_probe_spacing(Some("16"), Some("1"), (3840, 2160)), STOCK_PROBE_SPACING);
        assert_eq!(parse_probe_spacing(Some("4"), Some("1"), (1920, 1080)), STOCK_PROBE_SPACING);
    }

    #[test]
    fn the_stock_probe_spacing_leaves_the_probe_traces_unsplit() {
        assert_eq!(probe_spacing(), STOCK_PROBE_SPACING, "LARP_RT_Q3_PROBES is set for this test run");
        for (width, height) in [(1920, 1080), (2560, 1440), (3840, 2160)] {
            assert_eq!(split_parts_for(OverKind::ScreenProbes, width, height), 1, "{width}x{height}");
        }
    }

    #[test]
    fn the_clamp_source_shares_the_part_limits() {
        assert!(SOURCE.contains(&format!("static const uint PART_COUNT_SHIFT = {PART_COUNT_SHIFT};")));
        assert!(MOST_PARTS < 1 << 5);
        assert!(SOURCE.contains(&format!("static const uint SPLIT = {SPLIT};")));
    }

    fn upload_words(host: &crate::host::Host, words: &[u32]) -> ID3D12Resource {
        let (buffer, mapped) = host.upload_buffer(crate::hostmem::Pool::Copies, 256).expect("upload buffer");
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), mapped, words.len() * 4) };
        buffer
    }

    fn read_words(host: &crate::host::Host, src: &ID3D12Resource, at: u64, count: usize) -> Vec<u32> {
        let bytes = (count * 4) as u64;
        let back = host.read_back_buffer(crate::hostmem::Pool::ReadBack, bytes.max(256)).expect("readback buffer");
        let copy = host.new_list().expect("copy list");
        copy.keep(src);
        copy.keep(&back);
        copy.mark_work();
        unsafe { copy.list().CopyBufferRegion(&back, 0, src, at, bytes) };
        copy.close();
        host.execute(&[&copy]);
        let mut out = vec![0u32; count];
        unsafe {
            let mut mapped: *mut core::ffi::c_void = std::ptr::null_mut();
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: bytes as usize }), Some(&mut mapped)).expect("map");
            std::ptr::copy_nonoverlapping(mapped.cast::<u32>(), out.as_mut_ptr(), count);
            back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        copy.release();
        out
    }

    fn clamped(host: &crate::host::Host, clamp: &Clamp, constants: [u32; 6], src: &[u32], count: u32) -> [Vec<u32>; 2] {
        const WORDS: usize = 16 << 10;
        let bytes = (src.len() * 4) as u64;
        let (args, at) = host.upload_buffer(crate::hostmem::Pool::Copies, bytes).expect("arguments");
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), at, bytes as usize) };
        let counted = upload_words(host, &[count]);
        let filled = vec![0xCDCD_CDCDu32; WORDS];
        let (fill, at) = host.upload_buffer(crate::hostmem::Pool::Copies, (WORDS * 4) as u64).expect("fill");
        unsafe { std::ptr::copy_nonoverlapping(filled.as_ptr().cast::<u8>(), at, WORDS * 4) };
        let zeros = upload_words(host, &[0; 64]);
        let dst = host.uav_buffer(crate::hostmem::Pool::Copies, (WORDS * 4) as u64).expect("records");
        let budget = host.uav_buffer(crate::hostmem::Pool::Copies, 256).expect("budget");
        let ready = host.new_list().expect("list");
        ready.mark_work();
        unsafe {
            ready.list().CopyBufferRegion(&dst, 0, &fill, 0, (WORDS * 4) as u64);
            ready.list().CopyBufferRegion(&budget, 0, &zeros, 0, 256);
        }
        ready.close();
        host.execute(&[&ready]);
        let list = host.new_list().expect("list");
        list.mark_work();
        unsafe {
            let l = list.list();
            l.SetComputeRootSignature(&clamp.root);
            l.SetPipelineState(&clamp.pso);
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, args.GetGPUVirtualAddress());
            l.SetComputeRootShaderResourceView(2, counted.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(3, dst.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(4, budget.GetGPUVirtualAddress());
            l.Dispatch(constants[2].div_ceil(64), 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        let out = [read_words(host, &dst, 0, WORDS), read_words(host, &budget, 0, 64)];
        ready.release();
        list.release();
        out
    }

    #[test]
    fn the_branches_leave_every_written_word_as_it_was() {
        let host = host().expect("D3D12 host");
        let flat = SOURCE.replace("[branch] ", "");
        assert_ne!(flat, SOURCE);
        let [guarded, flat] = [SOURCE, &flat].map(|source| make_from(&host.device, source).expect("clamp"));
        let mut dice = 7u32;
        let src: Vec<u32> = (0..8192)
            .map(|i| {
                dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match dice >> 28 {
                    0 => u32::MAX,
                    1 => 1 << 23,
                    2..=5 => dice >> 20 & 0xFFF,
                    _ if i % 4 == 0 => dice >> 16 & 0x3FF,
                    _ => dice >> 16 & 3,
                }
            })
            .collect();
        let within_budget: Vec<u32> = src.iter().map(|word| word & 0xF).collect();
        let mut written = 0;
        for (kind, stride) in [(0, 16), (0, 32), (1, 20), (2, 12), (2, 16), (10, 12), (10, 20)] {
            for records in [1, 63, 64, 200] {
                let src = if records > 64 { &within_budget } else { &src };
                for (has_count, count) in [(0, 0), (1, 0), (1, 1), (1, 70), (1, 5000), (17, 90), (65, 90)] {
                    if has_count > 1 && kind != 0 {
                        continue;
                    }
                    let constants = [kind, stride, records, 32, has_count, 0];
                    let [new, old] = [&guarded, &flat].map(|clamp| clamped(host, clamp, constants, src, count));
                    assert!(new == old, "{constants:?} count {count}");
                    let active = if has_count & 1 != 0 { records.min(count) } else { records };
                    let words = if has_count & 64 != 0 { 7 } else { stride / 4 };
                    let past = (active * words) as usize;
                    assert!(new[0][past..].iter().all(|&word| word == 0xCDCD_CDCD), "{constants:?} count {count}");
                    written += new[0].iter().filter(|&&word| word != 0xCDCD_CDCD).count();
                }
            }
        }
        for (records, has_count) in [(1, 4), (1, 4 | 16 << PART_COUNT_SHIFT), (1, 8)] {
            for src in [[1_000_000, 1, 1, 0], [70_000, 1, 1, 0], [5, 6, 7, 0], [u32::MAX; 4]] {
                let constants = [2, 12, records, 0, has_count, 0];
                let [new, old] = [&guarded, &flat].map(|clamp| clamped(host, clamp, constants, &src, 1));
                assert!(new == old, "{constants:?} {src:?}");
            }
        }
        assert!(written > 10_000);
    }

    #[test]
    fn the_compiled_clamp_loads_arguments_only_behind_a_branch() {
        let depths = |source: &str| {
            let mut code = None;
            let name = windows::core::s!("clamp");
            let (main, target) = (windows::core::s!("main"), windows::core::s!("cs_5_1"));
            unsafe { D3DCompile(source.as_ptr().cast(), source.len(), name, None, None, main, target, 0, 0, &mut code, None) }
                .expect("compiled");
            crate::rt::first_source_load_depths(&code.expect("code"))
        };
        let (new, old) = (depths(SOURCE), depths(&SOURCE.replace("[branch] ", "")));
        eprintln!("clamp load depths: branches {new:?}, without {old:?}");
        assert!(new.len() >= 12);
        assert!(new.iter().all(|&depth| depth >= 2));
    }

    fn parts_of(groups: u32, parts: u32) -> Vec<u32> {
        (0..parts).flat_map(|part| [groups.saturating_sub(part * PART).min(PART), 1, 1]).collect()
    }

    #[test]
    fn bound_split_gpu_four_parts_preserve_the_legacy_clamp_and_budget() {
        let Some(host) = host() else {
            return;
        };
        let past_four = upload_words(host, &[SPLIT * PART + 1, 1, 1, 0]);
        let probes = upload_words(host, &[1_000_000, 1, 1, 0]);
        let list = host.new_list().expect("list");
        // Each clamped dispatch costs PART * 64, so the 33rd runs empty.
        let first = bound_split(&list, (&past_four, 0), SPLIT).expect("first four-part dispatch");
        let mut last = None;
        for _ in 1..32 {
            last = bound_split(&list, (&past_four, 0), SPLIT);
            assert!(last.is_some());
        }
        let last = last.unwrap();
        let rejected = bound_split(&list, (&past_four, 0), SPLIT).expect("over-budget dispatch");
        let free = bound_split(&list, (&probes, 0), MOST_PARTS).expect("free probe dispatch");
        list.close();
        host.execute(&[&list]);
        for (dst, at) in [first, last] {
            assert_eq!(read_words(host, &dst, at, 12), parts_of(PART, SPLIT));
        }
        assert_eq!(rejected.1 + u64::from(SPLIT) * PART_BYTES, free.1);
        assert_eq!(read_words(host, &rejected.0, rejected.1, 12), vec![0; 12]);
        assert_eq!(read_words(host, &free.0, free.1, 48), parts_of(1_000_000, MOST_PARTS));
        list.release();
    }

    #[test]
    fn bound_split_gpu_sixteen_parts_keep_probe_dispatches_within_budget() {
        let Some(host) = host() else {
            return;
        };
        const PROBE_GROUPS: u32 = 1_000_000;
        let probes = upload_words(host, &[PROBE_GROUPS, 1, 1, 0]);
        let oversize = upload_words(host, &[MOST_PARTS * PART + 1, 1, 1, 0]);
        let list = host.new_list().expect("list");
        // Three such dispatches would exceed the shared budget if charged.
        let fitting: Vec<_> = (0..3)
            .map(|_| bound_split(&list, (&probes, 0), MOST_PARTS).expect("sixteen-part dispatch"))
            .collect();
        let clamped = bound_split(&list, (&oversize, 0), MOST_PARTS).expect("oversize dispatch");
        list.close();
        host.execute(&[&list]);
        for (dst, at) in &fitting {
            assert_eq!(read_words(host, dst, *at, 48), parts_of(PROBE_GROUPS, MOST_PARTS));
        }
        assert_eq!(fitting[2].1 + u64::from(MOST_PARTS) * PART_BYTES, clamped.1);
        assert_eq!(read_words(host, &clamped.0, clamped.1, 48), parts_of(PART, MOST_PARTS));
        list.release();
    }

    #[test]
    fn bound_split_gpu_valid_four_part_dispatches_are_exempt_from_budget() {
        let Some(host) = host() else {
            return;
        };
        let past_four = upload_words(host, &[SPLIT * PART + 1, 1, 1, 0]);
        let fg_4k = upload_words(host, &[259_200, 1, 1, 0]);
        let fg_1440p = upload_words(host, &[115_200, 1, 1, 0]);
        let list = host.new_list().expect("list");
        // Exhaust the shared list budget (1 << 27) with 32 clamped over-limit dispatches.
        for _ in 0..32 {
            assert!(bound_split(&list, (&past_four, 0), SPLIT).is_some());
        }
        let rejected = bound_split(&list, (&past_four, 0), SPLIT).expect("over-budget over-limit dispatch");
        // Valid bounded 2-part and 4-part dispatches (e.g. FinalGather) must still run.
        let valid_4k = bound_split(&list, (&fg_4k, 0), SPLIT).expect("valid 4-part dispatch");
        let valid_1440p = bound_split(&list, (&fg_1440p, 0), 2).expect("valid 2-part dispatch");
        list.close();
        host.execute(&[&list]);
        assert_eq!(read_words(host, &rejected.0, rejected.1, 12), vec![0; 12]);
        assert_eq!(read_words(host, &valid_4k.0, valid_4k.1, 12), parts_of(259_200, SPLIT));
        assert_eq!(read_words(host, &valid_1440p.0, valid_1440p.1, 6), parts_of(115_200, 2));
        list.release();
    }

    #[test]
    fn c53_smart_split_resolution_bounds() {
        assert!(OVER.windows(2).all(|w| w[0].0 < w[1].0));

        // Unknown resolution (0, 0) falls back conservatively to full SPLIT.
        assert_eq!(split_parts_for(OverKind::Tile8x8, 0, 0), SPLIT);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 0, 0), SPLIT);
        assert_eq!(split_parts_for(OverKind::ByContent, 1920, 1080), SPLIT);

        // 720p & 1080p: both Tile8x8 (32,400) and FinalGather (65,280) fit in 1 part (<= 65,535).
        assert_eq!(split_parts_for(OverKind::Tile8x8, 1280, 720), 1);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 1280, 720), 1);
        assert_eq!(split_parts_for(OverKind::Tile8x8, 1920, 1080), 1);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 1920, 1080), 1);

        // 1440p: Tile8x8 (57,600) fits in 1 part; FinalGather (115,200) needs 2 parts.
        assert_eq!(split_parts_for(OverKind::Tile8x8, 2560, 1440), 1);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 2560, 1440), 2);

        // 1664p: Tile8x8 (76,960) -> 2 parts; FinalGather (153,920) -> 3 parts.
        assert_eq!(split_parts_for(OverKind::Tile8x8, 2960, 1664), 2);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 2960, 1664), 3);

        // 4K (2160p): Tile8x8 (129,600) -> 2 parts; FinalGather (259,200) -> 4 parts.
        assert_eq!(split_parts_for(OverKind::Tile8x8, 3840, 2160), 2);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 3840, 2160), 4);

        // Ultrawide 5120x1440: Tile8x8 (115,200) -> 2 parts; FinalGather (230,400) -> 4 parts.
        assert_eq!(split_parts_for(OverKind::Tile8x8, 5120, 1440), 2);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, 5120, 1440), 4);
    }

    #[test]
    fn full_res_temporal_resolve_tile16x16x4_split_bounds() {
        // Both full-res temporal resolves use Tile16x16x4 (4 * ceil(w/16) * ceil(h/16)),
        // while non-resolve Tile8x8 entries stay on Tile8x8.
        for hash in ["34992f2b65a789a5", "71883e40620a567a"] {
            let idx = OVER.binary_search_by_key(&hash, |&(h, _)| h).unwrap();
            assert_eq!(OVER[idx].1, OverKind::Tile16x16x4);
        }
        let decal = OVER.binary_search_by_key(&"1f1fbd86759b3da2", |&(h, _)| h).unwrap();
        assert_eq!(OVER[decal].1, OverKind::Tile8x8);

        // Zero dimensions fall back conservatively to SPLIT.
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 0, 0), SPLIT);
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 0, 1080), SPLIT);
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 1920, 0), SPLIT);

        // Odd dimensions round up to full 16x16 tiles.
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 1, 1), 1);
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 17, 17), 1);
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 2689, 1561), 2);

        // 1920x1080: 4 * 120 * 68 = 32,640 <= 65,535 -> 1 part.
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 1920, 1080), 1);

        // 2688x1560: Tile8x8 would undercount at 65,520 (1 part), but Tile16x16x4 gives
        // 4 * 168 * 98 = 65,856 > 65,535 -> 2 parts.
        assert_eq!(split_parts_for(OverKind::Tile8x8, 2688, 1560), 1);
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 2688, 1560), 2);

        // 3840x2160: 4 * 240 * 135 = 129,600 -> 2 parts.
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 3840, 2160), 2);

        // Exact 65,535 / 65,536 boundary cases.
        assert_eq!(split_parts_for(OverKind::Tile8x8, 8 * 65_535, 8), 1);
        assert_eq!(split_parts_for(OverKind::Tile8x8, 8 * 65_536, 8), 2);
        // Tile16x16x4 is a multiple of 4: 4 * 16,383 = 65,532 (1 part) vs 4 * 16,384 = 65,536 (2 parts).
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 16 * 16_383, 16), 1);
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, 16 * 16_384, 16), 2);

        // Wide arithmetic does not overflow at u32::MAX.
        assert_eq!(split_parts_for(OverKind::Tile16x16x4, u32::MAX, u32::MAX), SPLIT);
        assert_eq!(split_parts_for(OverKind::Tile8x8, u32::MAX, u32::MAX), SPLIT);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, u32::MAX, u32::MAX), SPLIT);
    }
}

/// Resolves the `(width, height)` passed to `LARP_SMART_SPLIT`: when
/// `use_render_res` (`LARP_FIX_BOUND_SPLIT_RENDER_RES=1`) is enabled and live
/// DLSS/upscaler render dimensions exist, uses the internal render size (e.g.
/// `1920x1088` instead of `3840x2160` swapchain output); otherwise falls back
/// to `output_size`.
fn resolve_smart_split_dims(
    output_size: (u32, u32),
    live_dlss: Option<([u32; 2], [u32; 2])>,
    use_render_res: bool,
) -> (u32, u32) {
    if use_render_res
        && let Some((render, upscale)) = live_dlss
        && (output_size == (0, 0) || (upscale[0] == output_size.0 && upscale[1] == output_size.1))
    {
        return (render[0], render[1]);
    }
    output_size
}

#[cfg(test)]
mod render_res_smart_split_tests {
    use super::*;

    #[test]
    fn fix_bound_split_render_res_uses_dlss_1920x1088_to_elide_tile8x8_and_finalgather_splits() {
        let dlss = Some(([1920, 1088], [3840, 2160]));
        // Default OFF: uses 3840x2160 swapchain -> Tile8x8=2 parts, FinalGather=4 parts.
        let (w_off, h_off) = resolve_smart_split_dims((3840, 2160), dlss, false);
        assert_eq!((w_off, h_off), (3840, 2160));
        assert_eq!(split_parts_for(OverKind::Tile8x8, w_off, h_off), 2);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, w_off, h_off), 4);

        // Opt-in ON: uses 1920x1088 live DLSS render size -> both drop to 1 part (clamp elided!).
        let (w_on, h_on) = resolve_smart_split_dims((3840, 2160), dlss, true);
        assert_eq!((w_on, h_on), (1920, 1088));
        assert_eq!(split_parts_for(OverKind::Tile8x8, w_on, h_on), 1);
        assert_eq!(split_parts_for(OverKind::FinalGather16x16x8, w_on, h_on), 1);
        assert_eq!(split_parts_for(OverKind::ByContent, w_on, h_on), SPLIT);

        // Fallback when DLSS is inactive: still uses swapchain output.
        assert_eq!(resolve_smart_split_dims((3840, 2160), None, true), (3840, 2160));
    }

    #[test]
    fn expand_rect_vertices_scales_three_to_six() {
        assert_eq!(expand_rect_vertices(0), 0);
        assert_eq!(expand_rect_vertices(1), 0);
        assert_eq!(expand_rect_vertices(2), 0);
        assert_eq!(expand_rect_vertices(3), 6);
        assert_eq!(expand_rect_vertices(6), 12);
        assert_eq!(expand_rect_vertices(9), 18);
        assert_eq!(expand_rect_vertices(300), 600);
        assert_eq!(expand_rect_vertices(u32::MAX), u32::MAX);
    }

    #[test]
    fn rect_mesh_groups_packs_1d_and_2d_bounds() {
        assert_eq!(rect_mesh_groups(0), (0, 0));
        assert_eq!(rect_mesh_groups(1), (1, 1));
        assert_eq!(rect_mesh_groups(10), (1, 1));
        assert_eq!(rect_mesh_groups(11), (2, 1));
        assert_eq!(rect_mesh_groups(32_400), (3_240, 1));
        assert_eq!(rect_mesh_groups(655_350), (65_535, 1));
        assert_eq!(rect_mesh_groups(655_351), (65_535, 2));
    }

    #[test]
    fn indirect_clamp_hlsl_compiles_with_rect_expand_branches() {
        let mut code: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        let mut errors: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        // SAFETY: SOURCE is static UTF-8 HLSL and entry/target are NUL-terminated ASCII.
        let res = unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                None,
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = res {
            let msg = errors
                .map(|b| {
                    // SAFETY: D3DCompile error blob contains ASCII bytes of length GetBufferSize.
                    let slice = unsafe {
                        std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                    };
                    String::from_utf8_lossy(slice).into_owned()
                })
                .unwrap_or_default();
            panic!("indirect::SOURCE cs_5_1 compile failed: {e:?}: {msg}");
        }
        let blob = code.expect("compiled bytecode blob");
        assert!(unsafe { blob.GetBufferSize() } > 0);
    }

    #[test]
    fn rect_batch_hlsl_compiles_for_mesh_and_expand_triangles() {
        let mut code: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        let mut errors: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        // SAFETY: RECT_BATCH_SOURCE is static UTF-8 HLSL and entry/target are NUL-terminated ASCII.
        let res = unsafe {
            D3DCompile(
                RECT_BATCH_SOURCE.as_ptr().cast(),
                RECT_BATCH_SOURCE.len(),
                None,
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = res {
            let msg = errors
                .map(|b| {
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            b.GetBufferPointer().cast::<u8>(),
                            b.GetBufferSize(),
                        )
                    };
                    String::from_utf8_lossy(slice).into_owned()
                })
                .unwrap_or_default();
            panic!("indirect::RECT_BATCH_SOURCE cs_5_1 compile failed: {e:?}: {msg}");
        }
        assert!(unsafe { code.expect("compiled bytecode").GetBufferSize() } > 0);
    }

    #[test]
    fn plan_rect_batch_coalesces_90_mesh_and_64_expand_into_single_dispatch_and_direct_fallback() {
        // 90 distinct offsets in one shadow buffer (sub=492 MeshShader pattern) -> 1 table group!
        let mesh_inputs: Vec<RectBatchInput> = (0..90u64)
            .map(|k| RectBatchInput {
                mesh: true,
                src_base: 0x1000_0000,
                src_offset: k * 16,
                count_base: Some(0x2000_0000),
                count_offset: k * 4,
                dst_base: 0x3000_0000,
                dst_offset: k * u64::from(RECT_MESH_RECORD_BYTES),
                stride: 16,
                records: 1,
            })
            .collect();
        let mut groups = Vec::new();
        let mut plan = PlannedRectBatch::default();
        plan_rect_batch_passes(&mesh_inputs, &mut groups, &mut plan).expect("mesh batch plan");
        let plan_mesh = &plan;
        let words = plan.table_words.as_ptr();
        let entries = groups[0].entries.as_ptr();
        assert_eq!(plan_mesh.table_groups.len(), 1);
        assert_eq!(plan_mesh.table_groups[0].entry_count, 90);
        assert!(plan_mesh.direct_passes.is_empty());
        assert_eq!(plan_mesh.table_words.len(), 90 * RECT_BATCH_ENTRY_WORDS);
        // Verify rec_flags has bit 0 (has_count) + bit 1 (is_mesh) = 3, and dst_at advances by 7 dwords.
        assert_eq!(plan_mesh.table_words[5], 3);
        assert_eq!(plan_mesh.table_words[RECT_BATCH_ENTRY_WORDS + 1], 7);

        // 64 distinct ExpandTriangles jobs (sub=232 pattern) -> 1 table group with is_mesh = 0.
        let vs_inputs: Vec<RectBatchInput> = (0..64u64)
            .map(|k| RectBatchInput {
                mesh: false,
                src_base: 0x1000_0000,
                src_offset: k * 20,
                count_base: None,
                count_offset: 0,
                dst_base: 0x3000_0000,
                dst_offset: k * 20,
                stride: 20,
                records: 1,
            })
            .collect();
        plan_rect_batch_passes(&vs_inputs, &mut groups, &mut plan).expect("vs batch plan");
        let plan_vs = &plan;
        assert_eq!(plan.table_words.as_ptr(), words);
        assert_eq!(groups[0].entries.as_ptr(), entries);
        assert_eq!(plan.table_groups[0].count_base, None);
        assert_eq!(plan_vs.table_groups.len(), 1);
        assert_eq!(plan_vs.table_groups[0].entry_count, 64);
        assert_eq!(plan_vs.table_words[5], 0);
        assert_eq!(plan_vs.table_words[RECT_BATCH_ENTRY_WORDS + 1], 5);

        // Mixed MeshShader + ExpandTriangles on the same (src_base, dst_base) coalesce into 1 dispatch!
        let mixed = [mesh_inputs[0], vs_inputs[0]];
        plan_rect_batch_passes(&mixed, &mut groups, &mut plan).expect("mixed plan");
        let plan_mixed = &plan;
        assert_eq!(plan_mixed.table_groups.len(), 1);
        assert_eq!(plan_mixed.table_groups[0].entry_count, 2);
        assert_eq!(plan_mixed.table_words[5], 3);
        assert_eq!(plan_mixed.table_words[RECT_BATCH_ENTRY_WORDS + 5], 0);

        // Large single job (> MAX_TABLE_RECORDS_PER_JOB) routes to direct pass with mesh bit 4 set.
        let big_mesh = build_direct_pass(RectBatchInput {
            mesh: true,
            src_base: 0x1000_0000,
            src_offset: 64,
            count_base: Some(0x2000_0000),
            count_offset: 8,
            dst_base: 0x3000_0000,
            dst_offset: 28 * 10,
            stride: 16,
            records: MAX_TABLE_RECORDS_PER_JOB + 10,
        })
        .expect("direct mesh pass");
        assert_eq!(big_mesh.constants[1], 1 | 2 | 4);
        assert_eq!(big_mesh.constants[2], 16);
        assert_eq!(big_mesh.constants[3], 4);
        assert_eq!(big_mesh.constants[4], 2);
        assert_eq!(big_mesh.constants[5], 70);
    }

    #[test]
    fn rect_batch_gpu_writes_exact_mesh_and_expand_triangles_plus_direct_fallback() {
        let Some(host) = host() else {
            return;
        };
        let upload_u32s = |words: &[u32]| {
            let bytes = (words.len() * 4).max(256) as u64;
            let (buf, ptr) = host
                .upload_buffer(crate::hostmem::Pool::Copies, bytes)
                .expect("upload buffer");
            unsafe {
                std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr, words.len() * 4);
            }
            buf
        };
        let readback_u32s = |src: &ID3D12Resource, off: u64, count: usize| {
            let bytes = (count * 4) as u64;
            let rb = host
                .read_back_buffer(crate::hostmem::Pool::ReadBack, bytes.max(256))
                .expect("readback buffer");
            let copy = host.new_list().expect("copy list");
            copy.keep(src);
            copy.keep(&rb);
            copy.mark_work();
            unsafe {
                copy.list().CopyBufferRegion(&rb, 0, src, off, bytes);
            }
            copy.close();
            host.execute(&[&copy]);
            let mut out = vec![0u32; count];
            unsafe {
                let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
                let range = D3D12_RANGE { Begin: 0, End: bytes as usize };
                rb.Map(0, Some(&range), Some(&mut ptr)).expect("map");
                std::ptr::copy_nonoverlapping(ptr.cast::<u32>(), out.as_mut_ptr(), count);
                let empty = D3D12_RANGE { Begin: 0, End: 0 };
                rb.Unmap(0, Some(&empty));
            }
            copy.release();
            out
        };

        // 3 records: 30 verts (10 rects, 2 inst -> gx=1, gy=2, gz=1),
        //            63 verts (21 rects, 3 inst -> gx=3, gy=3, gz=1),
        //            MOST_DRAW garbage (clamped to 0 rects, 0 inst -> gx=0, gy=0, gz=0).
        let src_words = [
            30u32, 2, 9, 5,
            63, 3, 12, 7,
            1u32 << 23, 4, 0, 0,
        ];
        let src_buf = upload_u32s(&src_words);
        let cnt_buf = upload_u32s(&[2u32, 3u32, 0, 0]);

        for force_direct in [false, true] {
            let list = host.new_list().expect("list");
            let mut wave = RectExpandWave::default();
            // Enqueue 2 MeshShader records (counted=2, max=3) + 1 ExpandTriangles (uncounted, 3 records)
            let (m_dst, m_off, m_stride) = wave
                .enqueue_raw(&list, (&src_buf, 0), Some((&cnt_buf, 0)), true, 16, 3)
                .expect("enqueue mesh");
            assert_eq!(m_stride, RECT_MESH_RECORD_BYTES);
            // Dedup hit: identical mesh job reuses exact same scratch slot.
            let (m_dst2, m_off2, _) = wave
                .enqueue_raw(&list, (&src_buf, 0), Some((&cnt_buf, 0)), true, 16, 3)
                .expect("enqueue mesh dedup");
            assert_eq!((m_dst.as_raw(), m_off), (m_dst2.as_raw(), m_off2));

            // ExpandTriangles on same src_buf must NOT collide with MeshShader dedup key!
            let (v_dst, v_off, v_stride) = wave
                .enqueue_raw(&list, (&src_buf, 0), None, false, 16, 3)
                .expect("enqueue vs");
            assert_eq!(v_stride, 16);
            assert_ne!(v_off, m_off);

            let (_, jobs) = wave.take_sealed();
            let stats = record_rect_expand_batch_inner(&list, &jobs, force_direct)
                .expect("record batch");
            let storage = jobs.as_ptr();
            wave.recycle_jobs(jobs);
            assert!(wave.is_empty());
            assert_eq!(wave.jobs.as_ptr(), storage);
            assert_eq!(stats.used_direct_fallback, force_direct);
            assert_eq!(stats.barriers, 1);
            if !force_direct {
                assert_eq!(stats.dispatches, 1, "mixed mesh+vs on shared src/dst -> 1 dispatch");
            } else {
                assert_eq!(stats.dispatches, 2, "direct fallback runs 1 dispatch per unique job");
            }
            list.close();
            host.execute(&[&list]);

            // Verify MeshShader active records 0 and 1 (record 2 was clipped by count=2).
            let m_out = readback_u32s(&m_dst, m_off, 14);
            assert_eq!(&m_out[0..7], &[10, 0, 0, 2, 1, 2, 1]);
            assert_eq!(&m_out[7..14], &[21, 0, 0, 3, 3, 3, 1]);

            // Verify ExpandTriangles records 0, 1, 2 (including MOST_DRAW clamp -> 0).
            let v_out = readback_u32s(&v_dst, v_off, 12);
            assert_eq!(&v_out[0..4], &[60, 2, 0, 0]);
            assert_eq!(&v_out[4..8], &[126, 3, 0, 0]);
            assert_eq!(&v_out[8..12], &[0, 0, 0, 0]);

            list.release();
        }
    }
}

#[cfg(test)]
mod range_tests {
    use super::{ranges_fit, rejects_ranges_for};

    #[test]
    fn records_and_counts_past_their_buffer_do_not_fit() {
        let dispatches = |records| (2, 12, records);
        assert!(ranges_fit(dispatches(4), (64, 16), None));
        assert!(!ranges_fit(dispatches(4), (63, 16), None));
        assert!(!ranges_fit(dispatches(4), (64, 20), None));
        assert!(!ranges_fit(dispatches(1), (64, 64), None));
        assert!(!ranges_fit(dispatches(1), (64, u64::MAX - 4), None));
        assert!(!ranges_fit(dispatches(u32::MAX), (1 << 32, 0), None));
        assert!(ranges_fit((1, 64, 2), (84, 0), None));
        assert!(!ranges_fit((1, 64, 2), (83, 0), None));
        assert!(ranges_fit((105, 12, 1), (12, 0), None));
        assert!(!ranges_fit((105, 12, 1), (11, 0), None));
    }

    #[test]
    fn a_counted_command_needs_only_its_count_and_first_record() {
        let draws = (0, 16, 1000);
        assert!(ranges_fit(draws, (16, 0), Some((4, 0))));
        assert!(!ranges_fit(draws, (15, 0), Some((4, 0))));
        assert!(!ranges_fit(draws, (16, 0), Some((4, 4))));
        assert!(!ranges_fit(draws, (16, 0), Some((7, 4))));
        assert!(!ranges_fit(draws, (16_000, 0), Some((4, u64::MAX))));
        assert!(!ranges_fit(draws, (16, 0), None));
    }

    #[test]
    fn a_command_without_records_is_left_as_it_was() {
        assert!(ranges_fit((0, 16, 0), (0, 64), None));
        assert!(ranges_fit((0, 16, 0), (0, 64), Some((0, 64))));
    }

    #[test]
    fn ranges_are_checked_on_rdna2_or_when_asked() {
        assert!(rejects_ranges_for(None, true));
        assert!(!rejects_ranges_for(None, false));
        assert!(rejects_ranges_for(Some(" ON "), false));
        assert!(rejects_ranges_for(Some("1"), false));
        assert!(!rejects_ranges_for(Some("0"), true));
        assert!(!rejects_ranges_for(Some("what"), false));
    }
}
