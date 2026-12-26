use std::mem::offset_of;

use larp_gpu::draw::mesh_contract as gpu;
use larp_gpu::pc_bindless as pc;
use larp_recomp::mesh_producer::contract::{MeshBindlessBatch, MeshSink};
use larp_recomp::mesh_producer::{
    PixelProgram, PixelTraits, ProducerMode, install, register_pixel_classifier, register_sink,
    summary,
};

const _: () = {
    use larp_recomp::mesh_producer::contract as recomp;

    assert!(size_of::<recomp::DrawRow>() == size_of::<gpu::DrawRow>());
    assert!(align_of::<recomp::DrawRow>() == align_of::<gpu::DrawRow>());
    assert!(recomp::NO_ROWS == gpu::NO_ROWS);
    assert!(recomp::UNNAMED_ROW == gpu::UNNAMED_ROW);
    assert!(recomp::NO_ROOT == gpu::NO_ROOT);

    assert!(size_of::<recomp::MeshBindlessItem>() == 0x40);
    assert!(align_of::<recomp::MeshBindlessItem>() == 0x40);
    assert!(size_of::<recomp::MeshBindlessItem>() == size_of::<gpu::MeshBindlessItem>());
    assert!(align_of::<recomp::MeshBindlessItem>() == align_of::<gpu::MeshBindlessItem>());

    macro_rules! same_item {
        ($($field:ident @ $off:expr),* $(,)?) => {
            $(
                assert!(offset_of!(recomp::MeshBindlessItem, $field) == $off);
                assert!(offset_of!(gpu::MeshBindlessItem, $field) == $off);
            )*
        };
    }
    same_item!(
        flags @ 0x00,
        sequence @ 0x04,
        arg_offset_or_groups_x @ 0x08,
        groups_y_or_stride @ 0x0c,
        groups_z_or_ring @ 0x0e,
        draw_view_va @ 0x10,
        constants @ 0x18,
        tables @ 0x28,
        table_rows @ 0x38,
    );

    assert!(size_of::<recomp::MeshSharedRoots>() == 0xa8);
    assert!(align_of::<recomp::MeshSharedRoots>() == 8);
    assert!(size_of::<recomp::MeshSharedRoots>() == size_of::<gpu::MeshSharedRoots>());
    assert!(align_of::<recomp::MeshSharedRoots>() == align_of::<gpu::MeshSharedRoots>());

    macro_rules! same_roots {
        ($($field:ident @ $off:expr),* $(,)?) => {
            $(
                assert!(offset_of!(recomp::MeshSharedRoots, $field) == $off);
                assert!(offset_of!(gpu::MeshSharedRoots, $field) == $off);
            )*
        };
    }
    same_roots!(
        persistent @ 0x00,
        srvs @ 0x20,
        constants @ 0x60,
        table_roots @ 0xa0,
        srv_root @ 0xa4,
        srv_count @ 0xa5,
        constant_root @ 0xa6,
        constant_count @ 0xa7,
    );
};

pub(super) struct HostSink;

impl MeshSink for HostSink {
    fn view_heap(&self) -> Option<(u64, u32)> {
        let (census, records) = pc::title_census()?;
        Some((census.heap_base, records))
    }

    fn material_bound(&self, owner: u64) {
        pc::material_bound(owner);
    }

    fn material_settled(&self, material: usize) {
        if super::heap_events::bind_settled(material) {
            larp_gpu::heapfeed::note_inline_bind_wait();
        }
    }

    unsafe fn emit(&self, batch: &MeshBindlessBatch<'_>) -> bool {
        unsafe {
            let items = std::slice::from_raw_parts(batch.items.as_ptr().cast(), batch.items.len());
            larp_gpu::draw_bindless_batch(&gpu::MeshBindlessBatch {
                command_list: batch.command_list,
                arg_resource: batch.arg_resource,
                roots: &*std::ptr::from_ref(batch.roots).cast(),
                items,
                rows: batch.rows,
            })
        }
    }
}

fn classify(program: PixelProgram) -> Option<PixelTraits> {
    if program.container == 0 {
        return None;
    }
    let container = unsafe {
        std::slice::from_raw_parts(
            program.container as *const u8,
            program.container_len as usize,
        )
    };
    let writes_uav = larp_gpu::pipeline::pixel_writes_memory(container)?;
    Some(PixelTraits { writes_uav })
}

pub(crate) fn start(base: usize) {
    let mode = ProducerMode::from_env();
    if mode == ProducerMode::Off {
        return;
    }
    register_sink(&HostSink);
    register_pixel_classifier(classify);
    match unsafe { install(base) } {
        Ok(true) => {
            tracing::info!(?mode, "mesh producer: installed");
            larp_hle::modules::lifecycle::log_at_exit(summary);
            larp_hle::modules::lifecycle::log_at_exit(larp_gpu::log_title_batches);
        }
        Ok(false) => {}
        Err(error) => tracing::error!(%error, "mesh producer: not installed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_or_truncated_pixel_programs_cannot_authorize_a_batch() {
        let bytes = *b"DXBC";
        let mut program = PixelProgram {
            object: 0,
            container: 0,
            container_len: bytes.len() as u32,
            hash: 0,
        };
        assert_eq!(classify(program), None);
        program.container = bytes.as_ptr() as usize;
        assert_eq!(classify(program), None);
    }
}
