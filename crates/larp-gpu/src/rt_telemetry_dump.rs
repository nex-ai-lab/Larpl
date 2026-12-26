use windows::core::Interface;
use crate::{descriptor, object::This, rrhit};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const IC_SHADER_HASH: &str = "b957ea3d24638c72";
const STEP1_SHADER_HASH: &str = "34fb51b8a0312e82";
const SKY_SHADER_HASH: &str = "b48d48f8304e5bd3";
const MIN_FRAME: u64 = 60;

#[derive(Clone, Copy)]
struct TargetSpec {
    hash: &'static str,
    entries: &'static [(usize, u32)],
}

const TARGETS: [TargetSpec; 3] = [
    TargetSpec {
        hash: IC_SHADER_HASH,
        entries: &[(0, 8), (0, 20), (0, 22), (0, 65)],
    },
    TargetSpec {
        hash: STEP1_SHADER_HASH,
        entries: &[
            (1, 0), (1, 8), (1, 16), (1, 17), (1, 18), (1, 19), (1, 24), (1, 26),
            (0, 56), (0, 86), (0, 123),
        ],
    },
    TargetSpec {
        hash: SKY_SHADER_HASH,
        entries: &[(0, 23), (0, 28), (0, 36), (0, 89), (0, 110), (1, 0)],
    },
];

static DUMPED: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_RT_TELEMETRY").is_ok_and(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
        })
    })
}

fn target_index(program: &str) -> Option<usize> {
    TARGETS.iter().position(|t| t.hash == program)
}

pub(crate) fn maybe_dump(
    program: &str,
    heap_handle: usize,
    table_base: impl Fn(usize) -> Option<u64>,
) {
    if !enabled() || heap_handle == 0 {
        return;
    }
    let Some(idx) = target_index(program) else {
        return;
    };
    let frame = crate::frame::current();
    if frame <= MIN_FRAME || DUMPED[idx].load(Ordering::Acquire) {
        return;
    }
    let heap = descriptor::heap(heap_handle as This);
    if heap.samplers() {
        return;
    }
    if DUMPED[idx].swap(true, Ordering::AcqRel) {
        return;
    }
    let spec = &TARGETS[idx];
    let host_heap = heap.host();
    let own_memory = heap.owns_memory();
    for &(table, entry) in spec.entries {
        let Some(base) = table_base(table) else {
            tracing::info!(
                shader = spec.hash,
                frame,
                table,
                entry,
                status = "missing_root_table",
                "rt_telemetry_dump descriptor"
            );
            continue;
        };
        let Some(handle) = rrhit::checked_descriptor_handle(base, u64::from(entry) * 8, heap.start, heap.end()) else {
            tracing::info!(
                shader = spec.hash,
                frame,
                table,
                entry,
                status = "handle_oob",
                "rt_telemetry_dump descriptor"
            );
            continue;
        };
        let slot = ((handle - heap.start) / 32) as u32;
        let view_shift = host_heap.map_or(0, |h| h.shift_of(slot));
        let Some(view) = descriptor::view_safe(handle, own_memory) else {
            tracing::info!(
                shader = spec.hash,
                frame,
                table,
                entry,
                slot,
                view_shift,
                status = "empty_descriptor",
                "rt_telemetry_dump descriptor"
            );
            continue;
        };
        log_view(spec.hash, frame, table, entry, slot, view_shift, &view);
    }
}

fn describe_buffer_host(view: &descriptor::View) -> (u64, u64, u64) {
    if let Some((shadow, addr, bytes)) = descriptor::host::buffer_copy_made(view) {
        return (addr, shadow.gpu(addr), bytes);
    }
    if let Some((addr, bytes)) = descriptor::host::buffer_range(view) {
        let host_va = crate::shadow::peek_existing(addr, bytes.max(1)).map_or(0, |s| s.gpu(addr));
        return (addr, host_va, bytes);
    }
    (0, 0, 0)
}

fn log_view(
    shader: &str,
    frame: u64,
    table: usize,
    entry: u32,
    slot: u32,
    view_shift: u32,
    view: &descriptor::View,
) {
    match view {
        descriptor::View::Constant(addr, size) => {
            let host_va = crate::shadow::peek_existing(*addr, u64::from(*size).max(1))
                .map_or(0, |s| s.gpu(*addr));
            tracing::info!(
                shader,
                frame,
                table,
                entry,
                slot,
                kind = "cbv",
                title_va = format_args!("{:#x}", addr),
                host_gpu_va = format_args!("{:#x}", host_va),
                dxgi_format = 0u32,
                width = 0u64,
                height = 0u32,
                bytes = u64::from(*size),
                view_shift,
                "rt_telemetry_dump descriptor"
            );
        }
        descriptor::View::Shader(res, desc) => {
            if let Some(copy) = crate::resource::host_copy(*res as This) {
                let d = unsafe { copy.texture.GetDesc() };
                let fmt = desc.map_or(d.Format.0 as u32, |w| w[0]);
                tracing::info!(
                    shader,
                    frame,
                    table,
                    entry,
                    slot,
                    kind = "tex_srv",
                    title_va = format_args!("{:#x}", res),
                    host_gpu_va = format_args!("{:#x}", copy.texture.as_raw() as usize),
                    dxgi_format = fmt,
                    width = d.Width,
                    height = d.Height,
                    bytes = 0u64,
                    view_shift,
                    "rt_telemetry_dump descriptor"
                );
            } else {
                let (title_va, host_va, bytes) = describe_buffer_host(view);
                let fmt = desc.map_or(0, |w| w[0]);
                tracing::info!(
                    shader,
                    frame,
                    table,
                    entry,
                    slot,
                    kind = "buf_srv",
                    title_va = format_args!("{:#x}", title_va),
                    host_gpu_va = format_args!("{:#x}", host_va),
                    dxgi_format = fmt,
                    width = bytes,
                    height = 1u32,
                    bytes,
                    view_shift,
                    "rt_telemetry_dump descriptor"
                );
            }
        }
        descriptor::View::Unordered(res, _, desc) => {
            if let Some(copy) = crate::resource::host_copy(*res as This) {
                let d = unsafe { copy.texture.GetDesc() };
                let fmt = desc.map_or(d.Format.0 as u32, |w| w[0]);
                tracing::info!(
                    shader,
                    frame,
                    table,
                    entry,
                    slot,
                    kind = "tex_uav",
                    title_va = format_args!("{:#x}", res),
                    host_gpu_va = format_args!("{:#x}", copy.texture.as_raw() as usize),
                    dxgi_format = fmt,
                    width = d.Width,
                    height = d.Height,
                    bytes = 0u64,
                    view_shift,
                    "rt_telemetry_dump descriptor"
                );
            } else {
                let (title_va, host_va, bytes) = describe_buffer_host(view);
                let fmt = desc.map_or(0, |w| w[0]);
                tracing::info!(
                    shader,
                    frame,
                    table,
                    entry,
                    slot,
                    kind = "buf_uav",
                    title_va = format_args!("{:#x}", title_va),
                    host_gpu_va = format_args!("{:#x}", host_va),
                    dxgi_format = fmt,
                    width = bytes,
                    height = 1u32,
                    bytes,
                    view_shift,
                    "rt_telemetry_dump descriptor"
                );
            }
        }
        descriptor::View::Placed(unordered, resource, desc) => {
            if resource[0] == 1 {
                let (title_va, host_va, bytes) = describe_buffer_host(view);
                tracing::info!(
                    shader,
                    frame,
                    table,
                    entry,
                    slot,
                    kind = if *unordered { "placed_buf_uav" } else { "placed_buf_srv" },
                    title_va = format_args!("{:#x}", title_va),
                    host_gpu_va = format_args!("{:#x}", host_va),
                    dxgi_format = desc[0],
                    width = bytes,
                    height = 1u32,
                    bytes,
                    view_shift,
                    "rt_telemetry_dump descriptor"
                );
            } else {
                let resolved = descriptor::host::placed_texture(view);
                let title_va = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                let width = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                let height = resource[6];
                let (host_va, fmt) = match resolved {
                    Some(descriptor::View::Shader(res, d)) => {
                        let ptr = crate::resource::host_copy(res as This)
                            .map_or(0u64, |c| c.texture.as_raw() as usize as u64);
                        (ptr, d.map_or(desc[0], |w| w[0]))
                    }
                    _ => (0, if desc[0] != 0 { desc[0] } else { resource[8] }),
                };
                tracing::info!(
                    shader,
                    frame,
                    table,
                    entry,
                    slot,
                    kind = if *unordered { "placed_tex_uav" } else { "placed_tex_srv" },
                    title_va = format_args!("{:#x}", title_va),
                    host_gpu_va = format_args!("{:#x}", host_va),
                    dxgi_format = fmt,
                    width,
                    height,
                    bytes = 0u64,
                    view_shift,
                    "rt_telemetry_dump descriptor"
                );
            }
        }
        descriptor::View::Sampler(_) | descriptor::View::ConsoleSampler(_) => {
            tracing::info!(
                shader,
                frame,
                table,
                entry,
                slot,
                kind = "sampler",
                title_va = "0x0",
                host_gpu_va = "0x0",
                dxgi_format = 0u32,
                width = 0u64,
                height = 0u32,
                bytes = 0u64,
                view_shift,
                "rt_telemetry_dump descriptor"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_targets_cover_exact_ic_step1_and_sky_entries() {
        assert_eq!(target_index(IC_SHADER_HASH), Some(0));
        assert_eq!(TARGETS[0].entries, &[(0, 8), (0, 20), (0, 22), (0, 65)]);
        assert_eq!(target_index(STEP1_SHADER_HASH), Some(1));
        assert_eq!(
            TARGETS[1].entries,
            &[
                (1, 0), (1, 8), (1, 16), (1, 17), (1, 18), (1, 19), (1, 24), (1, 26),
                (0, 56), (0, 86), (0, 123),
            ]
        );
        assert_eq!(target_index(SKY_SHADER_HASH), Some(2));
        assert_eq!(
            TARGETS[2].entries,
            &[(0, 23), (0, 28), (0, 36), (0, 89), (0, 110), (1, 0)]
        );
        assert_eq!(target_index("0000000000000000"), None);
    }

    #[test]
    fn telemetry_dump_is_noop_when_disabled_or_heap_null() {
        maybe_dump(IC_SHADER_HASH, 0, |_| Some(0));
        assert!(!DUMPED[0].load(Ordering::Acquire));
        assert!(!DUMPED[1].load(Ordering::Acquire));
        assert!(!DUMPED[2].load(Ordering::Acquire));
    }
}
