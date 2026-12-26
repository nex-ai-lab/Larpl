use super::*;
use crate::host::transition;
use crate::hostmem::Pool;
use std::mem::ManuallyDrop;

fn at(t: &ID3D12Resource, layout: Option<(DXGI_FORMAT, u32)>) -> D3D12_TEXTURE_COPY_LOCATION {
    let (kind, location) = match layout {
        Some((format, pitch)) => (
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: format,
                        Width: 64,
                        Height: 64,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        ),
        None => (
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        ),
    };
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(t.clone())),
        Type: kind,
        Anonymous: location,
    }
}
fn copy(
    l: &ID3D12GraphicsCommandList,
    mut dst: D3D12_TEXTURE_COPY_LOCATION,
    mut src: D3D12_TEXTURE_COPY_LOCATION,
) {
    unsafe {
        l.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        ManuallyDrop::drop(&mut dst.pResource);
        ManuallyDrop::drop(&mut src.pResource);
    }
}

fn round_trip(family: i32, view: i32, allowed: bool) {
    let host = crate::host::host().unwrap();
    let device = &host.device;
    let list = host.new_list().unwrap();
    let l = list.list();
    list.mark_work();
    let (name, flags) = barriers::title_texture(
        DXGI_FORMAT(family),
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let id = name.as_raw() as This;
    let twin = resource::host_side(id).unwrap().1.expect("stencil twin");
    let raw = resource::twin_resource(id).unwrap();
    assert_eq!(flags.desc().Format, DXGI_FORMAT(family));
    assert_eq!(stencil_format(flags.desc().Format), Some(DXGI_FORMAT(view)));
    assert_eq!(unsafe { raw.GetDesc() }.Format, DXGI_FORMAT_R8_TYPELESS);
    let code = crate::host::compile(
        r#"
        RWTexture2D<uint> mask : register(u0);
        [RootSignature("DescriptorTable(UAV(u0))")]
        [numthreads(8,8,1)]
        void write_flags(uint3 p:SV_DispatchThreadID) {
            uint bits = 0x20u + (p.x / 16u)*8u;
            mask[p.xy] = p.y < 60u ? bits : (p.y==63u && p.x==0u ? 0x38u : 0u);
        }
    "#,
        s!("write_flags"),
        s!("cs_5_1"),
    )
    .unwrap();
    let writer = build_compute(device, &code).unwrap();
    let mut heap = private_heap(device, Table::Reset).unwrap();
    let slot = heap.get();
    slot.bind(
        device,
        0,
        Some(raw),
        DXGI_FORMAT_R8_UINT,
        [64; 2],
        0,
        true,
        None,
    );
    unsafe {
        l.SetDescriptorHeaps(&[Some(slot.heap.clone())]);
        l.SetComputeRootSignature(&writer.root);
        l.SetPipelineState(&writer.pso);
        l.SetComputeRootDescriptorTable(0, slot.gpu);
        l.Dispatch(8, 8, 1);
        l.ResourceBarrier(&[transition(
            &flags.texture,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
    }
    list.twin_out(&flags, &twin, barriers::WHOLE);
    unsafe {
        l.ResourceBarrier(&[transition(
            &flags.texture,
            D3D12_RESOURCE_STATE_COPY_DEST,
            READ,
        )])
    };
    let make = |format, bytes: [u8; 4]| {
        let (title, copy_host) =
            barriers::title_texture(format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let (upload, data) = host.upload_buffer(Pool::Upload, 64 * 256).unwrap();
        for i in 0..4096 {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.add(i * 4), 4);
            }
        }
        let t = &copy_host.texture;
        unsafe {
            l.ResourceBarrier(&[transition(
                t,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )])
        };
        copy(l, at(t, None), at(&upload, Some((format, 256))));
        unsafe { l.ResourceBarrier(&[transition(t, D3D12_RESOURCE_STATE_COPY_DEST, READ)]) };
        (title, copy_host, upload)
    };
    let normal = make(DXGI_FORMAT_R8G8B8A8_UNORM, [0, 0, 8, 128]);
    let color = make(DXGI_FORMAT_R8G8B8A8_UNORM, [128; 4]);
    let coat = make(DXGI_FORMAT_B8G8R8A8_UNORM, [128, 8, 0, 51]);
    let counter = crate::pt::WetCounter::take().unwrap();
    if allowed {
        counter.allow();
    }
    let identity = std::array::from_fn(|r| std::array::from_fn(|c| f32::from(r == c)));
    let extras = Extras {
        wet: Some((&coat.1, &flags, DXGI_FORMAT(view), &counter)),
        ..Default::default()
    };
    prepare();
    let start = std::time::Instant::now();
    while pass().is_none() {
        assert!(!failed() && start.elapsed().as_secs() < 30);
        std::thread::yield_now();
    }
    build_wet(device, 1.).expect("wet shader and root");
    let (out, _) = record_inner(
        &list,
        [&color.1.texture, &normal.1.texture, &color.1.texture],
        false,
        [64; 2],
        None,
        [0.1, 1000.],
        true,
        &[identity; 2],
        extras,
    )
    .unwrap();
    let (buffer, data) = host.shared_buffer(Pool::ReadBack, 64 * 512).unwrap();
    let n = &out.normal_roughness;
    unsafe { l.ResourceBarrier(&[transition(n, READ, D3D12_RESOURCE_STATE_COPY_SOURCE)]) };
    copy(
        l,
        at(&buffer, Some((DXGI_FORMAT_R16G16B16A16_FLOAT, 512))),
        at(n, None),
    );
    unsafe { l.ResourceBarrier(&[transition(n, D3D12_RESOURCE_STATE_COPY_SOURCE, READ)]) };
    let specular = crate::test_images::read(host, &list, &out.specular, READ);
    list.close();
    host.wait_for_t4_test(&[&list]);
    let specular = specular.texels::<8>();
    let red = |x: usize, y: usize| {
        let px = specular[y][x];
        super::super::tests::f16_to_f32(u16::from_le_bytes([px[0], px[1]]))
    };
    let rough = |x: usize, y: usize| {
        super::super::tests::f16_to_f32(unsafe {
            data.add(y * 512 + x * 8 + 6).cast::<u16>().read_unaligned()
        })
    };
    for x in [8, 24, 40, 56] {
        let want = if allowed { 0.2 } else { 1. };
        let got = rough(x, 8);
        let dry = red(x, 60);
        if allowed {
            assert!(red(x, 3) < dry, "coat albedo {x}");
        } else {
            assert!((red(x, 3) - dry).abs() < 0.002, "dry base specular {x}");
        }
        assert!(
            (got - want).abs() < 0.002,
            "family {family} allowed {allowed} x {x} got {got} expected {want}"
        );
    }
    assert!((rough(0, 63) - if allowed { 0.2 } else { 1. }).abs() < 0.002);
    assert_eq!(counter.pixels(), if allowed { 64 * 60 + 1 } else { 0 });
}

#[test]
fn wet_d24s8_twin_to_x24_y() {
    round_trip(44, 47, true);
}
#[test]
fn wet_d32s8_twin_to_x32_y() {
    round_trip(19, 22, true);
}
#[test]
fn wet_refused_after_record_keeps_dry_decode() {
    round_trip(44, 47, false);
}

#[test]
fn ordered_publication_needs_signal_and_no_intervening_write() {
    let keys = [17, 22];
    let direct = crate::queues::GRAPHICS;
    for (serial, changed, expected) in [
        (71, 0, true),
        (72, 0, true),
        (74, 17, false),
        (75, 22, false),
    ] {
        let epoch = crate::pt::current_epoch();
        let p = Arc::new(Publication {
            viewport: 0,
            render_id: serial,
            epoch,
            keys,
            writes: [4, 6],
        });
        let permission = Arc::new(Permission {
            viewport: 0,
            render_id: serial,
            epoch,
            keys,
            counter: crate::pt::WetCounter::take().unwrap(),
            submitted: AtomicBool::new(false),
            approved: AtomicBool::new(false),
        });
        let early_clear = |key| u64::from(key == changed);
        let producer = WetOrder {
            producer: Some(p),
            consumer: None,
        };
        let consumer = WetOrder {
            producer: None,
            consumer: Some(permission.clone()),
        };
        submit_wet(direct, Some(&producer), |k| {
            [4, 6][keys.iter().position(|v| *v == k).unwrap()]
        });
        submit_wet(direct, None, early_clear);
        submit_wet(direct, Some(&consumer), |_| 0);
        assert_eq!(permission.approved.load(Ordering::Acquire), expected);
    }
}

#[test]
fn wet_whole_only_and_write_epoch_invalidation() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(
            module_path!(),
            "::wet_whole_only_and_write_epoch_invalidation"
        ),
        None,
        &[("LARP_PT_LITE", Some("1"))],
        || {
            assert!(crate::pt::install(|| Some((0, 1))));
            crate::pt::publish();
            let host = crate::host::host().unwrap();
            let (name, depth) = barriers::title_texture(
                DXGI_FORMAT_R24G8_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                    | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            );
            let id = name.as_raw() as This;
            let twin = resource::host_side(id).unwrap().1.unwrap();
            resource::twin_resource(id).unwrap();
            let list = host.new_list().unwrap();
            let partial = [0, 1, 0, 1, 1, 1];
            list.twin_out(&depth, &twin, partial);
            assert_eq!(list.stencil_copy_epoch(&depth), None);
            list.twin_out(&depth, &twin, barriers::WHOLE);
            let epoch = list.stencil_copy_epoch(&depth).expect("a complete copy");
            assert!(epoch > 0);
            list.uses(id, &depth, 0x10);
            assert_eq!(list.stencil_copy_epoch(&depth), None);
            list.twin_out(&depth, &twin, barriers::WHOLE);
            assert!(list.stencil_copy_epoch(&depth).unwrap() > epoch);
            list.twin_out(&depth, &twin, partial);
            assert_eq!(list.stencil_copy_epoch(&depth), None);
            list.close();
        },
    );
}

#[test]
fn wet_recorded_early_clear_in_actual_queue_order() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(
            module_path!(),
            "::wet_recorded_early_clear_in_actual_queue_order"
        ),
        None,
        &[
            ("LARP_PT_LITE", Some("1")),
            ("LARP_FG_CAMERA", Some("projection")),
        ],
        || {
            assert!(crate::pt::install(|| Some((0, 1))));
            crate::pt::publish();
            let host = crate::host::host().unwrap();
            let (name, depth) = barriers::title_texture(
                DXGI_FORMAT_R32G8X24_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            );
            let key = Arc::as_ptr(&depth) as usize;
            for (serial, send_c, clear, expected) in [
                (200, false, false, true),
                (201, true, false, true),
                (202, true, true, false),
            ] {
                let c = host.new_list().unwrap();
                c.uses(name.as_raw() as This, &depth, 0x10);
                if clear {
                    c.bump_content_epoch(&depth);
                }
                c.mark_work();
                c.close();
                let p = host.new_list().unwrap();
                let epoch = crate::pt::current_epoch();
                let publication = Arc::new(Publication {
                    viewport: 0,
                    render_id: serial,
                    epoch,
                    keys: [key, 3],
                    writes: [0; 2],
                });
                p.wet_order(|o| o.producer = Some(publication));
                p.mark_work();
                p.close();
                let b = host.new_list().unwrap();
                let permission = Arc::new(Permission {
                    viewport: 0,
                    render_id: serial,
                    epoch,
                    keys: [key, 3],
                    counter: crate::pt::WetCounter::take().unwrap(),
                    submitted: AtomicBool::new(false),
                    approved: AtomicBool::new(false),
                });
                b.wet_order(|o| o.consumer = Some(permission.clone()));
                b.mark_work();
                b.close();
                host.wait_for_t4_test(&[&p]);
                if send_c {
                    host.wait_for_t4_test(&[&c]);
                }
                host.wait_for_t4_test(&[&b]);
                assert_eq!(permission.approved.load(Ordering::Acquire), expected);
            }
        },
    );
}

#[test]
fn wet_same_list_publish_consumer_recorded_before_producer_submit() {
    crate::cardmem::isolated_gpu_test_env(
        concat!(
            module_path!(),
            "::wet_same_list_publish_consumer_recorded_before_producer_submit"
        ),
        None,
        &[
            ("LARP_PT_LITE", Some("1")),
            ("LARP_FG_CAMERA", Some("projection")),
        ],
        || {
            assert!(crate::pt::install(|| Some((0, 1))));
            crate::pt::publish();
            let host = crate::host::host().unwrap();
            let device = &host.device;
            prepare();
            let start_t = std::time::Instant::now();
            while pass().is_none() {
                assert!(!failed() && start_t.elapsed().as_secs() < 30);
                std::thread::yield_now();
            }
            build_wet(device, 1.).expect("wet shader and root");

            let writer_code = crate::host::compile(
                r#"
                RWTexture2D<uint> mask : register(u0);
                [RootSignature("DescriptorTable(UAV(u0))")]
                [numthreads(8,8,1)]
                void write_flags(uint3 p:SV_DispatchThreadID) {
                    uint bits = 0x20u + (p.x / 16u)*8u;
                    mask[p.xy] = p.y < 60u ? bits : 0u;
                }
            "#,
                s!("write_flags"),
                s!("cs_5_1"),
            )
            .unwrap();
            let writer = build_compute(device, &writer_code).unwrap();

            let make_filled = |list: &HostList, format, bytes: [u8; 4]| {
                let (name, h) = barriers::title_texture(
                    format,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                );
                let (upload, data) = host.upload_buffer(Pool::Upload, 64 * 256).unwrap();
                for i in 0..4096 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.add(i * 4), 4);
                    }
                }
                let t = &h.texture;
                unsafe {
                    list.list().ResourceBarrier(&[transition(
                        t,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                copy(list.list(), at(t, None), at(&upload, Some((format, 256))));
                unsafe {
                    list.list().ResourceBarrier(&[transition(
                        t,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        READ,
                    )]);
                }
                (name, h, upload)
            };

            #[derive(Clone, Copy)]
            enum Middle {
                None,
                DsvBind,
                Clear,
                SameBatch,
            }
            let run_case =
                |serial: u64, emit_read_transitions: bool, submit_a2: bool, middle: Middle| -> (bool, u64, u64, u32) {
                    let captured_before = WET_CAPTURES.load(Relaxed);
                    let refused_before = WET_REFUSED.load(Relaxed);

                    let a2_wrap = crate::list::test_direct_list();
                    let a2 = a2_wrap.host();
                    let a2_cmd = a2_wrap.as_this() as usize;
                    let (d_name, _dh) = barriers::title_texture(
                        DXGI_FORMAT_R32G8X24_TYPELESS,
                        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    );
                    let (c_name, ch, _c_up) =
                        make_filled(a2, DXGI_FORMAT_B8G8R8A8_UNORM, [128, 8, 0, 0]);
                    let (n_name, nh, _n_up) =
                        make_filled(a2, DXGI_FORMAT_R8G8B8A8_UNORM, [0, 0, 8, 128]);
                    let (f_name, fh) = barriers::title_texture(
                        DXGI_FORMAT_R24G8_TYPELESS,
                        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    );
                    let ids = [
                        d_name.as_raw() as usize,
                        c_name.as_raw() as usize,
                        f_name.as_raw() as usize,
                    ];
                    let twin = resource::host_side(f_name.as_raw() as This)
                        .unwrap()
                        .1
                        .expect("stencil twin");
                    let raw = resource::twin_resource(f_name.as_raw() as This).unwrap();

                    let coat_uav = barriers::around(
                        &ch.texture,
                        [0, 1, 0, 1, 0, 1],
                        barriers::LAYOUT_UNORDERED_ACCESS,
                        barriers::ACCESS_UNORDERED_ACCESS,
                    )[1];
                    let flags_uav = barriers::around(
                        &fh.texture,
                        [0, 1, 0, 1, 1, 1],
                        barriers::LAYOUT_UNORDERED_ACCESS,
                        barriers::ACCESS_UNORDERED_ACCESS,
                    )[1];
                    a2.stated_all(&[ch.clone(), fh.clone()], &[coat_uav, flags_uav], &[(0, false), (1, false)], false);

                    let stream = GuideStream::default();
                    unsafe { stream.before_dispatch(a2_cmd, ids) };

                    let mut heap = private_heap(device, Table::Reset).unwrap();
                    let slot = heap.get();
                    slot.bind(
                        device,
                        0,
                        Some(raw),
                        DXGI_FORMAT_R8_UINT,
                        [64; 2],
                        0,
                        true,
                        None,
                    );
                    unsafe {
                        a2.list().SetDescriptorHeaps(&[Some(slot.heap.clone())]);
                        a2.list().SetComputeRootSignature(&writer.root);
                        a2.list().SetPipelineState(&writer.pso);
                        a2.list().SetComputeRootDescriptorTable(0, slot.gpu);
                        a2.list().Dispatch(8, 8, 1);
                        a2.list().ResourceBarrier(&[transition(
                            &fh.texture,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                    }
                    a2.uses(c_name.as_raw() as This, &ch, 0x8);
                    a2.uses(f_name.as_raw() as This, &fh, 0x8);
                    a2.mark_work();

                    unsafe { stream.after_dispatch(a2_cmd) };

                    a2.twin_out(&fh, &twin, barriers::WHOLE);
                    unsafe {
                        a2.list().ResourceBarrier(&[transition(
                            &fh.texture,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            READ,
                        )]);
                    }
                    if emit_read_transitions {
                        let coat_srv = barriers::around(
                            &ch.texture,
                            [0, 1, 0, 1, 0, 1],
                            barriers::LAYOUT_SHADER_RESOURCE,
                            barriers::ACCESS_SHADER_RESOURCE,
                        )[1];
                        let flags_srv = barriers::around(
                            &fh.texture,
                            [0, 1, 0, 1, 1, 1],
                            barriers::LAYOUT_SHADER_RESOURCE,
                            barriers::ACCESS_SHADER_RESOURCE,
                        )[1];
                        a2.stated_all(&[ch.clone(), fh.clone()], &[coat_srv, flags_srv], &[(0, false), (1, false)], false);
                    }

                    unsafe { stream.after_writeback(a2_cmd, 0, serial, ids) };
                    a2.close();

                    let c_list = host.new_list().unwrap();
                    assert_ne!(c_list.id(), a2.id());
                    let counter = crate::pt::WetCounter::take().unwrap();
                    let identity = std::array::from_fn(|r| std::array::from_fn(|k| f32::from(r == k)));
                    let extras = Extras {
                        wet: Some((&ch, &fh, DXGI_FORMAT_X24_TYPELESS_G8_UINT, &counter)),
                        ..Default::default()
                    };
                    let _ = record_inner(
                        &c_list,
                        [&nh.texture, &nh.texture, &nh.texture],
                        false,
                        [64; 2],
                        None,
                        [0.1, 1000.],
                        true,
                        &[identity; 2],
                        extras,
                    )
                    .unwrap();
                    let perm = Arc::new(Permission {
                        viewport: 0,
                        render_id: serial,
                        epoch: crate::pt::current_epoch(),
                        keys: [Arc::as_ptr(&ch) as usize, Arc::as_ptr(&fh) as usize],
                        counter,
                        submitted: AtomicBool::new(false),
                        approved: AtomicBool::new(false),
                    });
                    c_list.wet_order(|o| o.consumer = Some(perm.clone()));
                    let perm_sig = perm.clone();
                    c_list.after_signal(move |f| {
                        if perm_sig.approved.load(Ordering::Acquire)
                            && f.queue == crate::queues::GRAPHICS
                            && !matches!(f.value, 0 | u64::MAX)
                        {
                            perm_sig.submitted.store(true, Ordering::Release);
                            WET_CAPTURES.fetch_add(1, Relaxed);
                        }
                    });
                    c_list.mark_work();
                    c_list.close();

                    if matches!(middle, Middle::SameBatch) && submit_a2 {
                        host.wait_for_t4_test(&[a2, &c_list]);
                    } else {
                        if submit_a2 {
                            host.wait_for_t4_test(&[a2]);
                        } else {
                            drop(a2_wrap);
                        }
                        match middle {
                            Middle::DsvBind => {
                                let bind_list = host.new_list().unwrap();
                                bind_list.uses(f_name.as_raw() as This, &fh, 0x10);
                                bind_list.mark_work();
                                bind_list.close();
                                host.wait_for_t4_test(&[&bind_list]);
                            }
                            Middle::Clear => {
                                let clear_list = host.new_list().unwrap();
                                let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                                    Format: DXGI_FORMAT_D24_UNORM_S8_UINT,
                                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                                    ..Default::default()
                                };
                                unsafe {
                                    clear_list.list().ResourceBarrier(&[transition(
                                        &fh.texture,
                                        READ,
                                        D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                    )]);
                                }
                                crate::list::clear_depth_texture(
                                    &clear_list,
                                    host,
                                    f_name.as_raw() as This,
                                    &fh.texture,
                                    Some(&dsv_desc),
                                    D3D12_CLEAR_FLAG_STENCIL.0 as u32,
                                    0.0,
                                    0,
                                    None,
                                );
                                unsafe {
                                    clear_list.list().ResourceBarrier(&[transition(
                                        &fh.texture,
                                        D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                        READ,
                                    )]);
                                }
                                clear_list.close();
                                host.wait_for_t4_test(&[&clear_list]);
                            }
                            Middle::None | Middle::SameBatch => {}
                        }
                        host.wait_for_t4_test(&[&c_list]);
                    }
                    let _ = n_name;
                    (
                        perm.approved.load(Ordering::Acquire),
                        WET_CAPTURES.load(Relaxed) - captured_before,
                        WET_REFUSED.load(Relaxed) - refused_before,
                        perm.counter.pixels(),
                    )
                };

            let (ok, caps, refs, px) = run_case(910, false, true, Middle::None);
            assert!(
                !ok && caps == 0 && refs == 2 && px == 0,
                "missing read transitions must fail closed at writeback and consumer submit: {ok} {caps} {refs} {px}"
            );

            let (ok, caps, refs, px) = run_case(911, true, true, Middle::None);
            assert!(
                ok && caps == 1 && refs == 0 && px > 0,
                "A2 published then C recorded then submitted A2->C must succeed: {ok} {caps} {refs} {px}"
            );

            let (ok, caps, refs, px) = run_case(912, true, false, Middle::None);
            assert!(
                !ok && caps == 0 && refs == 1 && px == 0,
                "dropped A2 must fail closed: {ok} {caps} {refs} {px}"
            );

            let (ok, caps, refs, px) = run_case(913, true, true, Middle::Clear);
            assert!(
                !ok && caps == 0 && refs == 1 && px == 0,
                "intervening clear must fail closed: {ok} {caps} {refs} {px}"
            );

            let (ok, caps, refs, px) = run_case(914, true, true, Middle::DsvBind);
            assert!(
                ok && caps == 1 && refs == 0 && px > 0,
                "plain DSV bind must preserve wet publication: {ok} {caps} {refs} {px}"
            );

            let (ok, caps, refs, px) = run_case(915, true, true, Middle::SameBatch);
            assert!(
                ok && caps == 1 && refs == 0 && px > 0,
                "same-batch producer and consumer must succeed: {ok} {caps} {refs} {px}"
            );
        },
    );
}

#[test]
fn wet_non_thin_speculative_evaluate_guides_arbitrated_at_submit() {
    wet_submit_order(
        concat!(module_path!(), "::wet_non_thin_speculative_evaluate_guides_arbitrated_at_submit"),
        true,
    );
}

#[test]
fn coat_guides_with_pt_off_still_require_the_ordered_producer() {
    wet_submit_order(
        concat!(module_path!(), "::coat_guides_with_pt_off_still_require_the_ordered_producer"),
        false,
    );
}

fn wet_submit_order(test: &str, pt: bool) {
    crate::cardmem::isolated_gpu_test_env(
        test,
        None,
        &[
            ("LARP_PT_LITE", Some(if pt { "1" } else { "0" })),
            ("LARP_FG_CAMERA", Some("projection")),
            ("LARP_DEFER_LISTS", Some("0")),
        ],
        || {
            static RENDER_ID: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(1000);
            assert!(crate::pt::install(|| Some((0, RENDER_ID.load(Relaxed)))));
            crate::pt::publish();
            assert_eq!(crate::pt::active(), pt);
            if !pt {
                crate::upscaler::control::set_taken_for_test(Some(crate::dlss::DLSS_RR), Some(1.0));
                crate::gbuffer::watch(true);
                assert!(crate::pt::reads_material());
            }
            let host = crate::host::host().unwrap();
            let device = &host.device;
            prepare();
            let start_t = std::time::Instant::now();
            while pass().is_none() {
                assert!(start_t.elapsed() < std::time::Duration::from_secs(30));
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let code = crate::host::compile(
                r#"
                RWTexture2D<uint> mask : register(u0);
                [RootSignature("DescriptorTable(UAV(u0))")]
                [numthreads(8,8,1)]
                void write_flags(uint3 p:SV_DispatchThreadID) {
                    mask[p.xy] = 0x30u;
                }
            "#,
                s!("write_flags"),
                s!("cs_5_1"),
            )
            .unwrap();
            let writer = build_compute(device, &code).unwrap();
            let make_filled = |list: &HostList, format: DXGI_FORMAT, bytes: [u8; 4]| {
                let (name, h) =
                    barriers::title_texture(format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
                let (upload, data) = host.upload_buffer(Pool::Upload, 64 * 256).unwrap();
                for y in 0..64 {
                    for x in 0..64 {
                        unsafe {
                            data.add(y * 256 + x * 4)
                                .copy_from_nonoverlapping(bytes.as_ptr(), 4);
                        }
                    }
                }
                let t = &h.texture;
                unsafe {
                    list.list().ResourceBarrier(&[transition(
                        t,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                copy(list.list(), at(t, None), at(&upload, Some((format, 256))));
                unsafe {
                    list.list().ResourceBarrier(&[transition(
                        t,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        READ,
                    )]);
                }
                (name, h, upload)
            };

            #[derive(Clone, Copy)]
            enum Case {
                Valid,
                Unpublished,
                InterveningStencilWrite,
                InterveningStencilReadOnly,
                SameListPostPublishWrite,
                OwnListPriorWrite,
                ProducerAfterConsumerSameList,
            }

            let run_case = |render_id: u64, case: Case| -> (bool, u64, u64, u64, u64, u32) {
                RENDER_ID.store(render_id, Relaxed);
                crate::pt::begin(0);
                let caps_before = WET_CAPTURES.load(Relaxed);
                let unpaired_before = WET_REFUSED_UNPAIRED.load(Relaxed);
                let submit_before = WET_REFUSED_SUBMIT.load(Relaxed);
                let decode_before = WET_REFUSED_DECODE.load(Relaxed);

                let init = host.new_list().unwrap();
                let (d_name, dh) = barriers::title_texture(
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                );
                let (c_name, ch, _c_up) =
                    make_filled(&init, DXGI_FORMAT_B8G8R8A8_UNORM, [128, 8, 0, 0]);
                let (a_name, _ah, _a_up) =
                    make_filled(&init, DXGI_FORMAT_R8G8B8A8_UNORM, [0, 0, 8, 128]);
                let (n_name, _nh, _n_up) =
                    make_filled(&init, DXGI_FORMAT_R8G8B8A8_UNORM, [0, 0, 8, 128]);
                let (s_name, _sh, _s_up) =
                    make_filled(&init, DXGI_FORMAT_R8G8B8A8_UNORM, [0, 0, 8, 128]);
                let (f_name, fh) = barriers::title_texture(
                    DXGI_FORMAT_R24G8_TYPELESS,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                );
                let depth_dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                };
                unsafe {
                    init.list().ResourceBarrier(&[
                        transition(
                            &dh.texture,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_DEPTH_WRITE,
                        ),
                        transition(&fh.texture, D3D12_RESOURCE_STATE_COMMON, READ),
                    ]);
                }
                if let Some(dsv) = host.dsv(&dh.texture, Some(&depth_dsv)) {
                    unsafe {
                        init.list().ClearDepthStencilView(
                            dsv,
                            D3D12_CLEAR_FLAG_DEPTH,
                            0.5,
                            0,
                            None,
                        );
                    }
                }
                unsafe {
                    init.list().ResourceBarrier(&[transition(
                        &dh.texture,
                        D3D12_RESOURCE_STATE_DEPTH_WRITE,
                        READ,
                    )]);
                }
                init.mark_work();
                init.close();
                host.wait_for_t4_test(&[&init]);

                let ids = [
                    d_name.as_raw() as usize,
                    c_name.as_raw() as usize,
                    f_name.as_raw() as usize,
                ];
                let mat = crate::pt::Material {
                    viewport: 0,
                    size: [64, 64],
                    ids,
                    index: 0,
                };
                register_front_door_guides(
                    a_name.as_raw() as usize,
                    n_name.as_raw() as usize,
                    s_name.as_raw() as usize,
                );

                crate::pt::track_material_stencil(ids[2]);
                let c_wrap = crate::list::test_direct_list();
                let c_list = c_wrap.host();
                let c_cmd = c_wrap.as_this() as usize;
                assert!(!crate::list::is_deferred_front(c_wrap.as_this()));
                if matches!(case, Case::OwnListPriorWrite) {
                    let mut prior =
                        crate::draw::State::test_depth_targets(f_name.as_raw() as usize, 0x10);
                    prior.test_targets_used(c_list, true);
                }

                let title_frame = crate::upscaler::TitleFrame {
                    camera: None,
                    reset: false,
                    render: [64, 64],
                    output_size: [64, 64],
                    jitter: [0.0, 0.0],
                    depth: ids[0],
                    color: 0,
                    vectors: 0,
                    exposure: 0,
                    scene_exposure: 0,
                    output: 0,
                    near: 0.1,
                    far: 1000.0,
                    vectors_scale: [1.0, 1.0],
                    frame_ms: 16.0,
                    pre_exposure: 1.0,
                    vfov_rad: 1.0,
                    readable: [true; 4],
                };
                if !pt {
                    crate::pt::read_wet(|| None);
                    assert!(crate::pt::ticket(&title_frame, false).is_none());
                }
                crate::pt::read_wet(|| Some(mat));
                let ticket = crate::pt::ticket(&title_frame, false).expect("ticket");
                let identity =
                    std::array::from_fn(|r| std::array::from_fn(|k| f32::from(r == k)));
                let req = GuideRequest {
                    material_id: render_id,
                    continuation: None,
                    ticket: Some(ticket),
                    size: [64, 64],
                    depth: ids[0],
                    planes: [0.1, 1000.0],
                    inverted: true,
                    camera: [identity; 2],
                    prefix: [Some(barriers::LAYOUT_SHADER_RESOURCE); 4],
                    wet: None,
                    pt: None,
                    reflection_rays: false,
                    reset_or_carried: false,
                };
                let ran = Arc::new(AtomicBool::new(false));
                let ran_cb = ran.clone();
                let res = unsafe {
                    evaluate_guides(c_cmd, req, move |_back, out| {
                        assert!(out.is_ok(), "evaluate_guides decode failed");
                        ran_cb.store(true, Ordering::Release);
                    })
                };
                assert!(res.is_ok());
                assert!(ran.load(Ordering::Acquire), "non-thin evaluate_guides must run decode synchronously");
                let gate_before = c_list.wet_order_ref(|o| o.and_then(|w| w.consumer_word0()));
                if matches!(case, Case::OwnListPriorWrite) {
                    assert_eq!(gate_before, None, "own-list prior write must refuse speculative consumer");
                } else {
                    assert_eq!(gate_before, Some(0), "speculative gate word must start closed");
                }

                let twin = resource::host_side(f_name.as_raw() as This)
                    .unwrap()
                    .1
                    .expect("stencil twin");
                let raw = resource::twin_resource(f_name.as_raw() as This).unwrap();
                let record_a2 = |prod: &HostList, prod_cmd: usize| {
                    let mut same_list_draw =
                        crate::draw::State::test_depth_targets(f_name.as_raw() as usize, 0x10);
                    let coat_uav = barriers::around(
                        &ch.texture,
                        [0, 1, 0, 1, 0, 1],
                        barriers::LAYOUT_UNORDERED_ACCESS,
                        barriers::ACCESS_UNORDERED_ACCESS,
                    )[1];
                    let flags_uav = barriers::around(
                        &fh.texture,
                        [0, 1, 0, 1, 1, 1],
                        barriers::LAYOUT_UNORDERED_ACCESS,
                        barriers::ACCESS_UNORDERED_ACCESS,
                    )[1];
                    prod.stated_all(
                        &[ch.clone(), fh.clone()],
                        &[coat_uav, flags_uav],
                        &[(0, false), (1, false)],
                        false,
                    );
                    let stream = GuideStream::default();
                    unsafe { stream.before_dispatch(prod_cmd, ids) };
                    let mut heap = private_heap(device, Table::Reset).unwrap();
                    let slot = heap.get();
                    slot.bind(
                        device,
                        0,
                        Some(raw),
                        DXGI_FORMAT_R8_UINT,
                        [64; 2],
                        0,
                        true,
                        None,
                    );
                    unsafe {
                        prod.list().SetDescriptorHeaps(&[Some(slot.heap.clone())]);
                        prod.list().SetComputeRootSignature(&writer.root);
                        prod.list().SetPipelineState(&writer.pso);
                        prod.list().SetComputeRootDescriptorTable(0, slot.gpu);
                        prod.list().Dispatch(8, 8, 1);
                        prod.list().ResourceBarrier(&[transition(
                            &fh.texture,
                            READ,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                    }
                    prod.uses(c_name.as_raw() as This, &ch, 0x8);
                    prod.uses(f_name.as_raw() as This, &fh, 0x8);
                    if matches!(case, Case::SameListPostPublishWrite) {
                        same_list_draw.test_targets_used(prod, true);
                    }
                    prod.mark_work();
                    unsafe { stream.after_dispatch(prod_cmd) };
                    prod.twin_out(&fh, &twin, barriers::WHOLE);
                    unsafe {
                        prod.list().ResourceBarrier(&[transition(
                            &fh.texture,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            READ,
                        )]);
                    }
                    let coat_srv = barriers::around(
                        &ch.texture,
                        [0, 1, 0, 1, 0, 1],
                        barriers::LAYOUT_SHADER_RESOURCE,
                        barriers::ACCESS_SHADER_RESOURCE,
                    )[1];
                    let flags_srv = barriers::around(
                        &fh.texture,
                        [0, 1, 0, 1, 1, 1],
                        barriers::LAYOUT_SHADER_RESOURCE,
                        barriers::ACCESS_SHADER_RESOURCE,
                    )[1];
                    prod.stated_all(
                        &[ch.clone(), fh.clone()],
                        &[coat_srv, flags_srv],
                        &[(0, false), (1, false)],
                        false,
                    );
                    unsafe { stream.after_writeback(prod_cmd, 0, render_id, ids) };
                    if matches!(case, Case::SameListPostPublishWrite) {
                        same_list_draw.test_targets_used(prod, true);
                    }
                };

                if matches!(case, Case::ProducerAfterConsumerSameList) {
                    record_a2(c_list, c_cmd);
                    c_list.close();
                    host.wait_for_t4_test(&[c_list]);
                } else {
                    c_list.close();
                    let a2_wrap = crate::list::test_direct_list();
                    let a2 = a2_wrap.host();
                    let a2_cmd = a2_wrap.as_this() as usize;
                    record_a2(a2, a2_cmd);
                    a2.close();
                    match case {
                        Case::Valid | Case::SameListPostPublishWrite | Case::OwnListPriorWrite => {
                            host.wait_for_t4_test(&[a2, c_list]);
                        }
                        Case::Unpublished => {
                            drop(a2_wrap);
                            host.wait_for_t4_test(&[c_list]);
                        }
                        Case::InterveningStencilWrite | Case::InterveningStencilReadOnly => {
                            let mid = host.new_list().unwrap();
                            let mut draw = crate::draw::State::test_depth_targets(
                                f_name.as_raw() as usize,
                                0x10,
                            );
                            draw.test_targets_used(
                                &mid,
                                matches!(case, Case::InterveningStencilWrite),
                            );
                            mid.mark_work();
                            mid.close();
                            host.wait_for_t4_test(&[a2, &mid, c_list]);
                        }
                        Case::ProducerAfterConsumerSameList => unreachable!(),
                    }
                }
                let approved = c_list
                    .wet_order_ref(|o| o.and_then(|w| w.consumer_approved()))
                    .unwrap_or(false);
                let gate_after = c_list
                    .wet_order_ref(|o| o.and_then(|w| w.consumer_word0()))
                    .unwrap_or(0);
                let px = c_list
                    .wet_order_ref(|o| o.and_then(|w| w.consumer_pixels()))
                    .unwrap_or(0);
                assert_eq!(gate_after, u32::from(approved));
                clear_front_door_guides();
                (
                    approved,
                    WET_CAPTURES.load(Relaxed) - caps_before,
                    WET_REFUSED_UNPAIRED.load(Relaxed) - unpaired_before,
                    WET_REFUSED_SUBMIT.load(Relaxed) - submit_before,
                    WET_REFUSED_DECODE.load(Relaxed) - decode_before,
                    px,
                )
            };

            let pt_off_before = WET_CAPTURES_PT_OFF.load(Relaxed);
            let (ok, caps, unpaired, submit, decode, px) = run_case(1001, Case::Valid);
            assert!(
                ok && caps == 1 && unpaired == 0 && submit == 0 && decode == 0 && px > 0,
                "speculative valid A2->C failed: {ok} {caps} {unpaired} {submit} {decode} {px}"
            );
            assert_eq!(WET_CAPTURES_PT_OFF.load(Relaxed) - pt_off_before, u64::from(!pt));

            let (ok, caps, unpaired, submit, decode, px) = run_case(1002, Case::Unpublished);
            assert!(
                !ok && caps == 0 && unpaired == 1 && submit == 0 && decode == 0 && px == 0,
                "speculative unpublished must refuse unpaired: {ok} {caps} {unpaired} {submit} {decode} {px}"
            );

            let (ok, caps, unpaired, submit, decode, px) =
                run_case(1003, Case::InterveningStencilWrite);
            assert!(
                !ok && caps == 0 && unpaired == 0 && submit == 1 && decode == 0 && px == 0,
                "intervening stencil write must refuse submit: {ok} {caps} {unpaired} {submit} {decode} {px}"
            );

            let (ok, caps, unpaired, submit, decode, px) =
                run_case(1004, Case::InterveningStencilReadOnly);
            assert!(
                ok && caps == 1 && unpaired == 0 && submit == 0 && decode == 0 && px > 0,
                "intervening stencil read-only draw must stay approved: {ok} {caps} {unpaired} {submit} {decode} {px}"
            );

            let (ok, caps, unpaired, submit, decode, px) =
                run_case(1005, Case::SameListPostPublishWrite);
            assert!(
                !ok && caps == 0 && unpaired == 0 && submit == 1 && decode == 0 && px == 0,
                "same-list post-publish stencil write must refuse submit: {ok} {caps} {unpaired} {submit} {decode} {px}"
            );

            let (ok, caps, unpaired, submit, decode, px) = run_case(1006, Case::OwnListPriorWrite);
            assert!(
                !ok && caps == 0 && unpaired == 0 && submit == 0 && decode == 1 && px == 0,
                "own-list prior write must refuse decode: {ok} {caps} {unpaired} {submit} {decode} {px}"
            );

            let (ok, caps, unpaired, submit, decode, px) =
                run_case(1007, Case::ProducerAfterConsumerSameList);
            assert!(
                !ok && caps == 0 && unpaired == 0 && submit == 1 && decode == 0 && px == 0,
                "producer after consumer on same list must refuse submit: {ok} {caps} {unpaired} {submit} {decode} {px}"
            );
        },
    );
}
