use super::*;

#[test]
fn every_injected_pass_that_traces_reads_after_the_structure_builds() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(module_path!(), "::every_injected_pass_that_traces_reads_after_the_structure_builds"),
        None,
        &[("LARP_ASYNC_BLAS", Some("1"))],
        || {
            const NOTHING_TO_RUN: [u32; 2] = [0; 2];
            let bench = bench();
            let host = bench.host;
            let passes = test_passes(&host.device);
            let some_buffer = host.uav_buffer(crate::hostmem::Pool::Sharpen, 1 << 16).unwrap();
            let address = unsafe { some_buffer.GetGPUVirtualAddress() };
            let encoded = |lane: Lane, near: u64, bindless: Option<&gpu::Pass>| {
                let mut ring = Ring::new(lane, [SIDE; 2], 1);
                let slot = ring.take(host).expect("a free slot");
                let list = host.new_list().unwrap();
                list.mark_work();
                let heap = gpu::views(&host.device, 16, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).unwrap();
                unsafe { list.list().SetDescriptorHeaps(&[Some(heap.clone())]) };
                let start = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
                let views = std::array::from_fn(|_| start);
                let scene = Scene { near, far: None };
                let (size, words) = (NOTHING_TO_RUN, [0; WORDS]);
                let slot = &*slot;
                match bindless {
                    Some(pass) => gpu::BindlessDispatch {
                        pass,
                        slot,
                        views,
                        scene,
                        bindings: gpu::BindlessSceneBindings {
                            pool: address,
                            near_positions: None,
                            far_positions: None,
                            meta_cbv: address,
                            hit_records: address,
                            slot_meta: address,
                            pc_lights: address,
                            exposure: address,
                            diag_uav: address,
                        },
                        diag: None,
                        size,
                        words,
                    }
                    .encode(&list),
                    None => {
                        let pass = passes.of(lane, false);
                        Dispatch { pass, slot, views, scene, sun_records: None, sun_stats: true, bounce: None, size, words }
                            .encode(&list);
                    }
                }
                let waits = list.waits_for_builds();
                list.close();
                waits
            };
            for lane in [Lane::Sun, Lane::Indirect, Lane::Guide] {
                assert_eq!(encoded(lane, address, None), [true, true], "{lane:?} traces");
                assert_eq!(encoded(lane, 0, None), [false, false], "{lane:?} without a scene traces nothing");
            }
            for shader in [gpu::HIT_PROBE_SHADER, gpu::REAL_BOUNCE_SHADER] {
                let pass = gpu::make_single_pass(&host.device, shader).expect("a bindless pass");
                assert_eq!(encoded(Lane::Indirect, address, Some(&pass)), [true, true], "{}", shader.0);
            }
        },
    );
}

#[test]
fn path_traced_words_carry_the_live_near_radius() {
    let params = Params::default();
    let lens = TestCamera::looking([0.0, 1.0, 0.0], TITLE_PLANES, 60.0, 1.0).title_lens(RENDER);
    for lane in [Lane::Sun, Lane::Indirect, Lane::Guide] {
        for radius in [250.0f32, 300.0] {
            let words = Frame { near_radius: radius, ..frame(lane, lens, RENDER, &params) }.words();
            let [begin, end] = [44, 45].map(|at: usize| f32::from_bits(words[at]));
            assert_eq!(end, radius, "{lane:?}");
            assert!(begin > 0.8 * radius && begin < radius, "{lane:?}: {begin}");
        }
    }
}

#[test]
fn a_radius_that_is_not_a_distance_is_refused() {
    for radius in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -250.0] {
        assert!(!crate::rt::traceable_near_radius(radius), "{radius}");
    }
    for radius in [150.0, 250.0, 300.0] {
        assert!(crate::rt::traceable_near_radius(radius), "{radius}");
    }
}

#[test]
fn a_capture_from_before_a_reset_is_not_used_even_when_its_addresses_repeat() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(
            module_path!(),
            "::a_capture_from_before_a_reset_is_not_used_even_when_its_addresses_repeat"
        ),
        None,
        &NO_PT_VARS,
        || {
            let capture = |reset_epoch| super::super::PinnedHitScene {
                generation: 7,
                reset_epoch,
                tlas_roots: [0x1000, 0x2000],
                ..Default::default()
            };
            let before = capture(super::super::current_epoch());
            super::super::publish_hit_scene(before);
            assert!(super::super::pinned_hit_scene().is_some());

            super::super::reset();
            super::super::publish_hit_scene(before);
            assert!(super::super::pinned_hit_scene().is_none(), "published late, taken before the reset");

            let after = capture(super::super::current_epoch());
            super::super::publish_hit_scene(after);
            let used = super::super::pinned_hit_scene().expect("taken after the reset");
            assert_eq!(used.tlas_roots, before.tlas_roots);
            assert_eq!(used.reset_epoch, after.reset_epoch);
        },
    );
}
