//! The light estimate's passes write the title's textures through a slot of their own in the view
//! heap the list has set: a converted title's programs are bound with the PC heap, others with the
//! title heap's host one, and a slot of the one is something else in the other.

use super::*;
use crate::ambient::{Role, neutral_after};
use crate::descriptor::create_uav;
use windows::core::Interface;

const ENTRY: u32 = 5;
const SIDE: u32 = 64;

/// The title's texture at entry [`ENTRY`] of its table, filled by a pass of the estimate through
/// the slot the list was given for it: its texels.
fn lit(state: &mut State, list: &HostList, texture: &ID3D12Resource, heap: std::ops::Range<u64>) -> Vec<u32> {
    let host = crate::host::host().unwrap();
    let view = state.table_view(2, ENTRY * 8).expect("the title's view of its texture");
    let View::Unordered(shown, ..) = view else { panic!("not the texture's unordered access view") };
    assert_eq!(crate::resource::host_resource(shown as This).unwrap().as_raw(), texture.as_raw());
    let slot = state.lighting_slot(list, &view).expect("a slot of the list's own");
    assert!(heap.contains(&slot.ptr), "{:#x} is in {heap:x?}, the heap the list has", slot.ptr);

    let row = SIDE * 4;
    let texels = host.read_back_buffer(Pool::ReadBack, u64::from(row * SIDE)).unwrap();
    let desc = unsafe { texture.GetDesc() };
    unsafe { list.list().ResourceBarrier(&[barrier(texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]) };
    assert!(neutral_after(list, Role::Resolve, &desc, slot), "the pass is recorded");
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&texels) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32_UINT, Width: SIDE, Height: SIDE, Depth: 1, RowPitch: row },
            },
        },
    };
    unsafe {
        list.list().ResourceBarrier(&[barrier(texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.list().CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.list().ResourceBarrier(&[barrier(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
    }
    list.mark_work();
    list.close();
    host.execute(&[list]);
    read(&texels, (SIDE * SIDE) as usize)
}

#[test]
fn a_titles_texture_is_lit_through_the_heap_its_programs_are_bound_with() {
    let test = "draw::pc_pass::tests::lighting::a_titles_texture_is_lit_through_the_heap_its_programs_are_bound_with";
    if relay(in_child_with(test, &[("LARP_SOFTWARE_RT", "1"), ("LARP_PROBE_NEUTRAL", "0.5")])) {
        return;
    }
    let world = TitleWorld::new(RECORDS, RING, NULL_CONSTANT);
    let host = crate::host::host().unwrap();
    let title = world.heap.host().expect("the title heap's host heap");
    let pc = title.identity().expect("an identity heap");
    // Half of the pass's white (1, 0.98, 0.94) in R9G9B9E5: 512 to 1 at this exponent.
    let half = 256 | 251 << 9 | 241 << 18 | 15 << 27;

    // A view as the title describes it, and one that is the texture's own.
    let described = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    for (converted, desc) in [(true, Some(&described)), (true, None), (false, Some(&described)), (false, None)] {
        let (name, texture) = crate::barriers::title_texture(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let resource = name.as_raw().cast_const().cast();
        let words = desc.map_or(std::ptr::null(), |desc| std::ptr::from_ref(desc).cast());
        create_uav(std::ptr::null(), resource, std::ptr::null(), words, world.handle(TABLE + ENTRY));
        let list = host.new_list().unwrap();
        let mut state = state_over(&world);
        state.set_table(true, 2, world.handle(TABLE));
        let heap = if converted {
            // As a bind of a converted title's program leaves the list.
            assert!(state.set_pc_heaps(&list));
            let mut recorder = Box::<PcRecorder>::default();
            recorder.begin(&list, pc);
            state.pc = Some(recorder);
            let own = &pc.pool().layout().transient;
            pc.gpu_handle(own.start)..pc.gpu_handle(own.end)
        } else {
            unsafe { list.list().SetDescriptorHeaps(&[Some(title.heap.clone())]) };
            state.host_heaps = state.heaps;
            state.host_view_heap_id = state.view_heap_id;
            title.gpu_handle(title.dynamic_base()).ptr..title.gpu_handle(title.dynamic_base() + title.dynamic_count()).ptr
        };
        assert_eq!(state.pc_heaps_bound(), converted);
        let texels = lit(&mut state, &list, &texture.texture, heap);
        println!("converted title {converted}, described {}: {:#x}", desc.is_some(), texels[0]);
        assert!(texels.iter().all(|&texel| texel == half), "every texel is the pass's: {:x?}", &texels[..4]);

        // With neither heap set there is no slot to be had.
        state.host_heaps = [0; 2];
        assert!(state.lighting_slot(&list, &View::Unordered(resource as usize, 0, None)).is_none());
    }
    assert_eq!(host.log_messages(), None, "the D3D12 debug layer reported an error");
}
