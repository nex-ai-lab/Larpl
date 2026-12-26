use super::*;
use crate::pt::probe_step1::{
    STEP1_FLAG_HAS_ALBEDO, STEP1_FLAG_HAS_DIFFUSE_OUT, STEP1_FLAG_HAS_HALF_RES,
    STEP1_FLAG_HAS_OCT_NORMALS, STEP1_FLAG_HAS_TILE_REJECT, STEP1_FLAG_HAS_TRANSLUCENT_OUT,
    STEP1_FLAG_USE_CAM_LINEAR_Z, STEP1_STAT_BIT2_PIXELS, STEP1_STAT_BIT2_RAYS,
    STEP1_STAT_DISPATCHES, STEP1_STAT_HALF_RES_PIXELS, STEP1_STAT_REJECTED_OR_SKY,
    STEP1_STAT_ROUGHNESS_BINS, STEP1_STAT_SIGNED_DEPTH_PIXELS, STEP1_STAT_TRANSLUCENT_PIXELS, Step1Params, bind_reuse_inputs,
};
use crate::pt::scene::{
    PT_SCENE_FLAG_EXPOSURE_BOUND, PT_SCENE_FLAG_FULL_ESTIMATOR, PT_SCENE_FLAG_IC_BOUND,
    PT_SCENE_FLAG_POSITIONS_NEAR, PT_SCENE_FLAG_SKY_FALLBACK, PT_SLOT_KIND_RAW_BUFFER,
    PT_SLOT_KIND_TEX2D, PT_SLOT_KIND_TYPED_UINT, PtSceneMetaCbv, PtSlotMeta, supported_bins_all,
};
use crate::pt::{request_retire_probe_resolve, retire_probe_resolve_epoch, retire_probe_resolve_requested};

fn encode_oct_12(n: [f32; 3]) -> [u8; 3] {
    let l1 = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-12);
    let mut ox = n[0] / l1;
    let mut oy = n[1] / l1;
    if n[2] < 0.0 {
        let tx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = tx;
        oy = ty;
    }
    let ux = ((ox * 0.5 + 0.5).clamp(0.0, 1.0) * 4095.0).round() as u32;
    let uy = ((oy * 0.5 + 0.5).clamp(0.0, 1.0) * 4095.0).round() as u32;
    let bits = (ux & 0xfff) | ((uy & 0xfff) << 12);
    [(bits & 0xff) as u8, ((bits >> 8) & 0xff) as u8, ((bits >> 16) & 0xff) as u8]
}

fn encode_title_normal_texel(n: [f32; 3], roughness: f32) -> Vec<u8> {
    let smooth = ((1.0 - roughness).clamp(0.0, 1.0) * 255.0).round() as u8;
    let oct = encode_oct_12(n);
    vec![smooth, oct[0], oct[1], oct[2]]
}

fn encode_oct_unorm(n: [f32; 3]) -> [f32; 2] {
    let l1 = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-12);
    let mut ox = n[0] / l1;
    let mut oy = n[1] / l1;
    let neg_z = (-n[2] / l1).clamp(0.0, 1.0);
    ox += if ox >= 0.0 { neg_z } else { -neg_z };
    oy += if oy >= 0.0 { neg_z } else { -neg_z };
    [(ox * 0.5 + 0.5).clamp(0.0, 1.0), (oy * 0.5 + 0.5).clamp(0.0, 1.0)]
}

fn unpack_rgb9e5(word: u32) -> [f32; 3] {
    let exp = ((word >> 27) as i32) - 24;
    let scale = 2.0f32.powi(exp);
    [
        (word & 511) as f32 * scale,
        ((word >> 9) & 511) as f32 * scale,
        ((word >> 18) & 511) as f32 * scale,
    ]
}

fn unpack_uf11(bits: u32) -> f32 {
    let e = (bits >> 6) & 31;
    let m = bits & 63;
    if e == 0 {
        (m as f32) * 2.0f32.powi(-20)
    } else if e == 31 {
        f32::INFINITY
    } else {
        (1.0 + (m as f32) / 64.0) * 2.0f32.powi(e as i32 - 15)
    }
}

fn unpack_uf10(bits: u32) -> f32 {
    let e = (bits >> 5) & 31;
    let m = bits & 31;
    if e == 0 {
        (m as f32) * 2.0f32.powi(-19)
    } else if e == 31 {
        f32::INFINITY
    } else {
        (1.0 + (m as f32) / 32.0) * 2.0f32.powi(e as i32 - 15)
    }
}

fn unpack_r11g11b10(word: u32) -> [f32; 3] {
    [
        unpack_uf11(word & 0x7ff),
        unpack_uf11((word >> 11) & 0x7ff),
        unpack_uf10((word >> 22) & 0x3ff),
    ]
}

fn pack_r11g11b10_const(rgb: [f32; 3]) -> u32 {
    let p11 = |v: f32| -> u32 {
        let bits = v.max(0.0).to_bits();
        let e = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        if e <= 0 {
            return 0;
        }
        let m = (bits >> 17) & 0x3f;
        ((e as u32).min(30) << 6) | m
    };
    let p10 = |v: f32| -> u32 {
        let bits = v.max(0.0).to_bits();
        let e = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        if e <= 0 {
            return 0;
        }
        let m = (bits >> 18) & 0x1f;
        ((e as u32).min(30) << 5) | m
    };
    p11(rgb[0]) | (p11(rgb[1]) << 11) | (p10(rgb[2]) << 22)
}

fn make_uav_with_init(
    bench: &mut Bench,
    size: [u32; 2],
    format: DXGI_FORMAT,
    texel: impl Fn(usize, usize) -> Vec<u8>,
) -> ID3D12Resource {
    let target = make_uav_target(&bench.host.device, size, format);
    let layout = footprint_of(size, format);
    let pitch = layout.Footprint.RowPitch as usize;
    let [width, height] = size.map(|n| n as usize);
    let (upload, data) = bench
        .host
        .upload_buffer(crate::hostmem::Pool::Upload, (pitch * height) as u64)
        .unwrap();
    for y in 0..height {
        let row: Vec<u8> = (0..width).flat_map(|x| texel(x, y)).collect();
        unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), data.add(y * pitch), row.len()) };
    }
    let cmd = bench.list.list();
    unsafe {
        cmd.ResourceBarrier(&[crate::host::transition(
            &target,
            gpu::READ,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
    }
    bench.copy(whole(&target), laid_out(&upload, layout));
    unsafe {
        cmd.ResourceBarrier(&[crate::host::transition(
            &target,
            D3D12_RESOURCE_STATE_COPY_DEST,
            gpu::READ,
        )]);
    }
    bench.alive.extend([upload, target.clone()]);
    target
}

fn readback_tex(
    bench: &mut Bench,
    picture: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Vec<u8> {
    bench.list.mark_work();
    let bytes = read_back_sized(bench, picture, size, format);
    bench.list = bench.host.new_list().expect("new list");
    bytes
}

struct Step1Outputs {
    signed_depth: ID3D12Resource,
    meta: ID3D12Resource,
    oct_normals: ID3D12Resource,
    spec_hist: ID3D12Resource,
    spec_spatial: ID3D12Resource,
    translucent: ID3D12Resource,
    diffuse: ID3D12Resource,
    half_res: ID3D12Resource,
}

fn make_step1_outputs(
    bench: &mut Bench,
    size: [u32; 2],
    half_size: [u32; 2],
    sentinel_hist: u32,
    sentinel_spatial: u32,
) -> Step1Outputs {
    Step1Outputs {
        signed_depth: make_uav_with_init(bench, size, DXGI_FORMAT_R16_FLOAT, |_, _| {
            half(999.0).to_le_bytes().to_vec()
        }),
        meta: make_uav_with_init(bench, size, DXGI_FORMAT_R8_UINT, |_, _| vec![0xa5]),
        oct_normals: make_uav_with_init(bench, size, DXGI_FORMAT_R8G8_UNORM, |_, _| vec![0x77, 0x88]),
        spec_hist: make_uav_with_init(bench, size, DXGI_FORMAT_R32_UINT, |_, _| {
            sentinel_hist.to_le_bytes().to_vec()
        }),
        spec_spatial: make_uav_with_init(bench, size, DXGI_FORMAT_R11G11B10_FLOAT, |_, _| {
            sentinel_spatial.to_le_bytes().to_vec()
        }),
        translucent: make_uav_with_init(bench, size, DXGI_FORMAT_R32_UINT, |_, _| {
            0x1234_5678u32.to_le_bytes().to_vec()
        }),
        diffuse: make_uav_with_init(bench, size, DXGI_FORMAT_R32_UINT, |_, _| {
            0x8765_4321u32.to_le_bytes().to_vec()
        }),
        half_res: make_uav_with_init(bench, half_size, DXGI_FORMAT_R16_UINT, |_, _| {
            0xbeefu16.to_le_bytes().to_vec()
        }),
    }
}

fn write_raw_srv(device: &ID3D12Device, buf: &ID3D12Resource, bytes: u32, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: bytes / 4,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    unsafe { device.CreateShaderResourceView(buf, Some(&desc), at) };
}

fn write_uint_srv(device: &ID3D12Device, buf: &ID3D12Resource, elems: u32, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: elems,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
    };
    unsafe { device.CreateShaderResourceView(buf, Some(&desc), at) };
}

#[allow(clippy::too_many_arguments)]
fn dispatch_step1_raw(
    rig: &mut Rig,
    pass: &gpu::Pass,
    size: [u32; 2],
    depth: &ID3D12Resource,
    normal: &ID3D12Resource,
    stencil: &ID3D12Resource,
    tile_reject: &ID3D12Resource,
    albedo: &ID3D12Resource,
    out: &Step1Outputs,
    frame_words: &[u32; WORDS],
    meta: &PtSceneMetaCbv,
    params: &Step1Params,
    ic: Option<(&Bound, u32, u32, u32)>,
    exposure_buf: &ID3D12Resource,
    slot_meta_buf: &ID3D12Resource,
    reservoirs: Option<&[[u32; 8]]>,
) -> [u32; gpu::STATS] {
    let device = rig.bench.host.device.clone();
    let host = rig.bench.host;
    let counted = gpu::Counted::new(host, true).expect("counted");
    let block_count = size.map(|v| v.div_ceil(2)).into_iter().product::<u32>() as usize;
    let empty = vec![[0u32; 8]; block_count];
    let reservoirs = reservoirs.unwrap_or(&empty);
    assert_eq!(reservoirs.len(), block_count);
    let gi_bytes: Vec<_> = reservoirs.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
    let filtered = 0x8004_0201u32.to_le_bytes().repeat(block_count);
    let buffers = [&gi_bytes, &filtered].map(|bytes| {
        let uploaded = rig.upload(bytes);
        let buffer = host.uav_buffer(crate::hostmem::Pool::Sharpen, bytes.len() as u64).unwrap();
        let cmd = rig.bench.list.list();
        let common = D3D12_RESOURCE_STATE_COMMON;
        let copy = D3D12_RESOURCE_STATE_COPY_DEST;
        unsafe {
            cmd.ResourceBarrier(&[crate::host::transition(&buffer, common, copy)]);
            cmd.CopyBufferRegion(&buffer, 0, &uploaded, 0, bytes.len() as u64);
            cmd.ResourceBarrier(&[crate::host::transition(&buffer, copy, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        rig.bench.alive.push(uploaded);
        buffer
    });
    let (meta_buf, meta_ptr) = host.upload_buffer(crate::hostmem::Pool::Upload, 512).unwrap();
    unsafe {
        meta_ptr.write_bytes(0, 512);
        meta_ptr.cast::<PtSceneMetaCbv>().write_unaligned(*meta);
    }
    let (params_buf, params_ptr) = host
        .upload_buffer(crate::hostmem::Pool::Upload, 256)
        .expect("params upload");
    unsafe {
        params_ptr.write_bytes(0, 256);
        std::ptr::copy_nonoverlapping(
            (params as *const Step1Params).cast::<u8>(),
            params_ptr,
            std::mem::size_of::<Step1Params>(),
        );
    }
    counted.put(frame_words);

    let heap = gpu::views(&device, 32, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).expect("heap");
    let map = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    gpu::write_srv(&device, depth, DXGI_FORMAT_R32_FLOAT, map, gpu::handle_at(&device, &heap, 0));
    gpu::write_srv(&device, normal, DXGI_FORMAT_R8G8B8A8_UNORM, map, gpu::handle_at(&device, &heap, 1));
    gpu::write_srv(&device, stencil, DXGI_FORMAT_R8G8_UINT, map, gpu::handle_at(&device, &heap, 2));
    gpu::write_srv(&device, tile_reject, DXGI_FORMAT_R8_UINT, map, gpu::handle_at(&device, &heap, 3));
    gpu::write_srv(&device, albedo, DXGI_FORMAT_R8G8B8A8_UNORM, map, gpu::handle_at(&device, &heap, 4));
    gpu::write_uav(&device, &out.signed_depth, DXGI_FORMAT_R16_FLOAT, gpu::handle_at(&device, &heap, 5));
    gpu::write_uav(&device, &out.meta, DXGI_FORMAT_R8_UINT, gpu::handle_at(&device, &heap, 6));
    gpu::write_uav(&device, &out.oct_normals, DXGI_FORMAT_R8G8_UNORM, gpu::handle_at(&device, &heap, 7));
    gpu::write_uav(&device, &out.spec_hist, DXGI_FORMAT_R32_UINT, gpu::handle_at(&device, &heap, 8));
    gpu::write_uav(&device, &out.spec_spatial, DXGI_FORMAT_R11G11B10_FLOAT, gpu::handle_at(&device, &heap, 9));
    gpu::write_uav(&device, &out.translucent, DXGI_FORMAT_R32_UINT, gpu::handle_at(&device, &heap, 10));
    gpu::write_uav(&device, &out.diffuse, DXGI_FORMAT_R32_UINT, gpu::handle_at(&device, &heap, 11));
    gpu::write_uav(&device, &out.half_res, DXGI_FORMAT_R16_UINT, gpu::handle_at(&device, &heap, 12));

    if let Some((bound, consts_len, table_len, sh_len)) = ic {
        write_raw_srv(&device, &bound.constants, consts_len, gpu::handle_at(&device, &heap, 16));
        write_uint_srv(&device, &bound.table, table_len / 4, gpu::handle_at(&device, &heap, 17));
        write_raw_srv(&device, &bound.records, sh_len, gpu::handle_at(&device, &heap, 18));
        gpu::write_srv(&device, &bound.seen, DXGI_FORMAT_R16_FLOAT, map, gpu::handle_at(&device, &heap, 19));
    }

    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let outs = [
        &out.signed_depth,
        &out.meta,
        &out.oct_normals,
        &out.spec_hist,
        &out.spec_spatial,
        &out.translucent,
        &out.diffuse,
        &out.half_res,
    ];
    let cmd = rig.bench.list.list();
    counted.clear(cmd);
    let to_uav: Vec<_> = outs.iter().map(|r| crate::host::transition(r, gpu::READ, uav)).collect();
    let to_read: Vec<_> = outs.iter().map(|r| crate::host::transition(r, uav, gpu::READ)).collect();
    let (start, inc) = unsafe {
        cmd.ResourceBarrier(&to_uav);
        cmd.SetDescriptorHeaps(&[Some(heap.clone())]);
        cmd.SetComputeRootSignature(&pass.root);
        cmd.SetPipelineState(&pass.pso);
        cmd.SetComputeRootConstantBufferView(0, counted.constants());
        cmd.SetComputeRootUnorderedAccessView(3, counted.counters());
        (
            heap.GetGPUDescriptorHandleForHeapStart().ptr,
            gpu::step(&device) as u64,
        )
    };
    unsafe {
        for i in 0..13usize {
            cmd.SetComputeRootDescriptorTable(
                4 + i as u32,
                D3D12_GPU_DESCRIPTOR_HANDLE { ptr: start + i as u64 * inc },
            );
        }
        let reservoirs = crate::pt::reuse::ProbeReservoirs {
            meta_cbv: meta_buf.GetGPUVirtualAddress(),
            gi_final: buffers[0].GetGPUVirtualAddress(),
            filtered: buffers[1].GetGPUVirtualAddress(),
        };
        bind_reuse_inputs(cmd, &reservoirs, slot_meta_buf.GetGPUVirtualAddress(),
            exposure_buf.GetGPUVirtualAddress(), params_buf.GetGPUVirtualAddress());
        cmd.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        cmd.ResourceBarrier(&to_read);
    }
    counted.copy(cmd);
    rig.bench.list.mark_work();
    rig.bench.alive.extend([params_buf, meta_buf]);
    rig.bench.alive.extend(buffers);
    rig.bench.list.close();
    rig.bench.host.wait_for_t4_test(&[&rig.bench.list]);
    rig.bench.list = rig.bench.host.new_list().expect("new list");
    counted.counts().expect("counts")
}

fn analytic_reservoir_ggx(view: [f32; 3], normal: [f32; 3], roughness: f32) -> f64 {
    let dot = |x: [f32; 3], y: [f32; 3]| x.into_iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
    let nov = f64::from(dot(view, normal).max(1e-4));
    let h: [f32; 3] = std::array::from_fn(|i| view[i] + normal[i]);
    let noh = f64::from(dot(h, normal) / dot(h, h).sqrt());
    let a2 = f64::from((roughness * roughness).max(0.25).powi(2));
    let denom = noh * noh * a2 + 1.0 - noh * noh;
    let d = a2 / (std::f64::consts::PI * denom * denom);
    let g2 = 2.0 / (1.0 + (1.0 + a2 * (1.0 - nov * nov) / (nov * nov)).sqrt());
    d * g2 / (4.0 * nov)
}

#[test]
#[ignore = "requires offline D3D12 inline raytracing"]
fn step1_row2_signed_depth_and_aux_outputs_match_retail_across_both_parities() {
    let mut rig = Rig::new(4);
    let size = [32u32, 16u32];
    let half_size = [size[0].div_ceil(2), size[1].div_ceil(2)];
    let camera = northward();
    let pass = gpu::make_single_pass(&rig.bench.host.device, gpu::PROBE_STEP1_SHADER)
        .expect("pt_probe_step1.dxil");

    let ic_spec = Cache::one_probe(&[constant_light([2.0, 4.0, 8.0])]).around(&camera);
    let ic_consts_len = ic_spec.constants.len() as u32;
    let ic_table_len = (ic_spec.table.len() * 4) as u32;
    let ic_sh_len = ic_spec.records.len() as u32;
    let ic_bound = rig.cache(&ic_spec);

    let near = 0.2f32;
    let far = 500.0f32;
    let b = near * far / (far - near);
    let a = -near / (far - near);
    let cam_num = -b;
    let cam_bias = a - 1.0;
    let clear_depth = 500.0f32;
    let depth_for_z = |z: f32| -> f32 { a + b / z };

    let depth_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R32_FLOAT, |x, y| {
        let d = if x == 0 && y == 0 {
            0.0f32
        } else {
            let z = 4.0 + (x as f32) * 0.5 + (y as f32) * 0.25;
            depth_for_z(z)
        };
        d.to_le_bytes().to_vec()
    });
    let test_normal = [0.0f32, -1.0f32, 0.0f32];
    let normal_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |x, _| {
        let rough = if x < 16 { 0.25 } else { 0.85 };
        encode_title_normal_texel(test_normal, rough)
    });
    let stencil_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8_UINT, |x, y| {
        let flags: u8 = if x >= 16 && y < 8 {
            4
        } else if x < 16 && y >= 8 {
            8
        } else if x >= 16 && y >= 8 {
            12
        } else {
            0
        };
        vec![0u8, flags]
    });
    let tile_reject_tex = rig.bench.sized_picture([2, 1], DXGI_FORMAT_R8_UINT, |tx, _| {
        vec![if tx == 1 { 1u8 } else { 0u8 }]
    });
    let albedo_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
        vec![128, 64, 192, 255]
    });

    let exp_buf = rig.upload(
        &[1.0f32, 1.0f32, 1.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let mut slot_metas = vec![PtSlotMeta::invalid(); 20];
    slot_metas[16] = PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ic_consts_len);
    slot_metas[17] = PtSlotMeta::new(PT_SLOT_KIND_TYPED_UINT, true, 1, 4, ic_table_len);
    slot_metas[18] = PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ic_sh_len);
    slot_metas[19] = PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0);
    let slot_meta_buf = rig.upload(
        &slot_metas
            .iter()
            .flat_map(|m| [m.word0, m.raw_bias, m.byte_length])
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    );

    let mut gens = [
        make_step1_outputs(&mut rig.bench, size, half_size, 0xaaaa_1111, pack_r11g11b10_const([5.0, 2.0, 1.0])),
        make_step1_outputs(&mut rig.bench, size, half_size, 0xbbbb_2222, pack_r11g11b10_const([6.0, 3.0, 2.0])),
    ];

    let lens = Lens::of_matrices(&camera.matrices(), size, [0.0; 2], true).unwrap();
    let mut cfg = Params::of_profile(ProfileMode::Full);
    cfg.gi_spp = 1;

    for j in 0usize..2 {
        let write_gen = 1 - j;
        let other_gen = j;
        let tile_enable = j == 1;
        let frame = Frame {
            lane: Lane::Indirect,
            lens,
            size,
            to_sun: [0.0; 3],
            sun_color: [0.0; 3],
            bound: FAR_BOUND | NEAR_POSITIONS,
            index: j as u32,
            seconds: 0.0,
            params: &cfg,
            shifts: Shifts::default(),
            near_radius: 250.0,
            eye: None,
            standalone: None,
        };
        let meta = PtSceneMetaCbv {
            hit_record_count: 0,
            slot_meta_count: slot_metas.len() as u32,
            material_buf_slot: 0,
            pc_light_count: 0,
            near_radius: 250.0,
            far_overlap_scale: 0.92195445,
            probe_mode: 0,
            diag_enabled: 0,
            exposure_word_offset: 0,
            scene_flags: PT_SCENE_FLAG_EXPOSURE_BOUND
                | PT_SCENE_FLAG_POSITIONS_NEAR
                | PT_SCENE_FLAG_FULL_ESTIMATOR
                | PT_SCENE_FLAG_IC_BOUND
                | PT_SCENE_FLAG_SKY_FALLBACK,
            ic_consts_slot: 16,
            ic_table_slot: 17,
            ic_sh_slot: 18,
            ic_depth_slot: 19,
            sky_rgb: [1.0, 1.0, 1.0],
            supported_bins: supported_bins_all(),
            ..PtSceneMetaCbv::default()
        };
        let params = Step1Params {
            cam_num,
            cam_bias,
            clear_depth,
            flags: STEP1_FLAG_USE_CAM_LINEAR_Z
                | STEP1_FLAG_HAS_OCT_NORMALS
                | STEP1_FLAG_HAS_HALF_RES
                | STEP1_FLAG_HAS_TILE_REJECT
                | STEP1_FLAG_HAS_DIFFUSE_OUT
                | STEP1_FLAG_HAS_TRANSLUCENT_OUT
                | STEP1_FLAG_HAS_ALBEDO,
            tile_reject_enable: u32::from(tile_enable),
            half_width: half_size[0],
            half_height: half_size[1],
            pad0: 0,
        };

        let counts = dispatch_step1_raw(
            &mut rig,
            &pass,
            size,
            &depth_tex,
            &normal_tex,
            &stencil_tex,
            &tile_reject_tex,
            &albedo_tex,
            &gens[write_gen],
            &frame.words(),
            &meta,
            &params,
            Some((&ic_bound, ic_consts_len, ic_table_len, ic_sh_len)),
            &exp_buf,
            &slot_meta_buf,
            None,
        );
        assert_eq!(counts[STEP1_STAT_DISPATCHES], 1, "j={j}");
        assert_eq!(counts[STEP1_STAT_SIGNED_DEPTH_PIXELS], size[0] * size[1], "j={j}");
        assert_eq!(counts[STEP1_STAT_HALF_RES_PIXELS], half_size[0] * half_size[1], "j={j}");
        let expected_rejected = if tile_enable { 1 + 16 * 16 } else { 1 };
        assert_eq!(counts[STEP1_STAT_REJECTED_OR_SKY], expected_rejected, "j={j}");
        assert!(counts[STEP1_STAT_TRANSLUCENT_PIXELS] > 0, "j={j}");

        let sd_bytes = readback_tex(&mut rig.bench, &gens[write_gen].signed_depth, size, DXGI_FORMAT_R16_FLOAT);
        let meta_bytes = readback_tex(&mut rig.bench, &gens[write_gen].meta, size, DXGI_FORMAT_R8_UINT);
        let oct_bytes = readback_tex(&mut rig.bench, &gens[write_gen].oct_normals, size, DXGI_FORMAT_R8G8_UNORM);
        let trans_bytes = readback_tex(&mut rig.bench, &gens[write_gen].translucent, size, DXGI_FORMAT_R32_UINT);
        let half_bytes = readback_tex(&mut rig.bench, &gens[write_gen].half_res, half_size, DXGI_FORMAT_R16_UINT);
        let untouched_sd = readback_tex(&mut rig.bench, &gens[other_gen].signed_depth, size, DXGI_FORMAT_R16_FLOAT);

        if j == 0 {
            let sent = u16::from_le_bytes([untouched_sd[0], untouched_sd[1]]);
            assert_eq!(sent, half(999.0), "opposite parity generation must stay untouched");
        }

        let expected_oct = encode_oct_unorm(test_normal);
        for y in 0..size[1] as usize {
            for x in 0..size[0] as usize {
                let idx = y * size[0] as usize + x;
                let got_h = u16::from_le_bytes([sd_bytes[2 * idx], sd_bytes[2 * idx + 1]]);
                let got_z = unhalf(got_h);
                let rejected = (x == 0 && y == 0) || (tile_enable && x >= 16);
                if rejected {
                    assert!(
                        (got_z - clear_depth).abs() <= 0.5,
                        "j={j} ({x},{y}) expected clear_depth={clear_depth}, got {got_z}"
                    );
                    assert_eq!([oct_bytes[2 * idx], oct_bytes[2 * idx + 1]], [0, 0]);
                    let tw = u32::from_le_bytes(trans_bytes[4 * idx..4 * idx + 4].try_into().unwrap());
                    assert_eq!(tw, 0);
                } else {
                    let expected_mag = 4.0 + (x as f32) * 0.5 + (y as f32) * 0.25;
                    let has_spec = x >= 16;
                    let has_trans = y >= 8;
                    let expected_signed = if has_spec { -expected_mag } else { expected_mag };
                    let tol = expected_mag.abs() * 0.005 + 0.02;
                    assert!(
                        (got_z - expected_signed).abs() <= tol,
                        "j={j} ({x},{y}) expected {expected_signed}, got {got_z}"
                    );
                    let m = meta_bytes[idx];
                    let expected_class = if has_trans { 3u8 } else if has_spec { 1u8 } else { 0u8 };
                    let rough = if x < 16 { 0.25f32 } else { 0.85f32 };
                    let r3 = (rough * 7.0 + 0.5).floor().min(7.0) as u32;
                    let r2 = ((0.428571463f32 * r3 as f32) as u8).min(3);
                    assert_eq!(m, (expected_class << 6) | (r2 << 4) | 1, "meta j={j} ({x},{y})");
                    let ox = oct_bytes[2 * idx] as f32 / 255.0;
                    let oy = oct_bytes[2 * idx + 1] as f32 / 255.0;
                    assert!((ox - expected_oct[0]).abs() <= 0.02 && (oy - expected_oct[1]).abs() <= 0.02);
                    let tw = u32::from_le_bytes(trans_bytes[4 * idx..4 * idx + 4].try_into().unwrap());
                    if has_trans {
                        let trgb = unpack_rgb9e5(tw);
                        assert!(trgb[2] > trgb[1] && trgb[1] > trgb[0] && trgb[0] > 0.1, "translucent IC ({x},{y})={trgb:?}");
                    } else {
                        assert_eq!(tw, 0, "non-translucent must write 0 ({x},{y})");
                    }
                }
            }
        }
        let h0 = u16::from_le_bytes([half_bytes[0], half_bytes[1]]);
        assert_eq!(h0, 0, "half-res sky pixel must write 0");
        let h1 = u16::from_le_bytes([half_bytes[2], half_bytes[3]]);
        assert_ne!(h1, 0, "half-res active even pixel must pack non-zero 6-5-5");
        gens[other_gen] = make_step1_outputs(&mut rig.bench, size, half_size, 0xcccc_3333, pack_r11g11b10_const([5.0, 2.0, 1.0]));
    }
}

#[test]
#[ignore = "requires offline D3D12 inline raytracing"]
fn step1_row5_matches_ray_free_ggx_and_preserves_non_bit2() {
    let mut rig = Rig::new(4);
    let size = [32u32, 16u32];
    let half_size = [16u32, 8u32];
    let camera = northward();
    let pass = gpu::make_single_pass(&rig.bench.host.device, gpu::PROBE_STEP1_SHADER)
        .expect("pt_probe_step1.dxil");

    let far = 500.0f32;
    let lens_pre = Lens::of_matrices(&camera.matrices(), size, [0.0; 2], true).unwrap();
    let b = lens_pre.depth[0];
    let a = -lens_pre.depth[2];
    let roughness_bands = [0.15f32, 0.30f32, 0.45f32, 0.90f32];
    let tilted_normal = [0.0f32, -0.5f32, 0.8660254f32];
    let plane_d = tilted_normal[1] * 10.0f32;
    let view_ray = |x: usize, y: usize| -> [f32; 3] {
        let u = (x as f32 + 0.5) * lens_pre.inv_size[0];
        let v = (y as f32 + 0.5) * lens_pre.inv_size[1];
        let sx = 2.0 * u - 1.0;
        let sy = 1.0 - 2.0 * v;
        [
            lens_pre.rays[0][0] * sx + lens_pre.rays[1][0] * sy + lens_pre.rays[2][0],
            lens_pre.rays[0][1] * sx + lens_pre.rays[1][1] * sy + lens_pre.rays[2][1],
            lens_pre.rays[0][2] * sx + lens_pre.rays[1][2] * sy + lens_pre.rays[2][2],
        ]
    };

    let depth_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R32_FLOAT, |x, y| {
        let ray = view_ray(x, y);
        let denom = ray[0] * tilted_normal[0] + ray[1] * tilted_normal[1] + ray[2] * tilted_normal[2];
        let z = (plane_d / denom).clamp(1.0, 200.0);
        let d = a + b / z;
        d.to_le_bytes().to_vec()
    });
    let normal_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |x, _| {
        let band = (x / 8).min(3);
        encode_title_normal_texel(tilted_normal, roughness_bands[band])
    });
    let stencil_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8_UINT, |x, y| {
        let flags: u8 = if y < 8 {
            4
        } else {
            match x % 4 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 8,
            }
        };
        vec![0u8, flags]
    });
    let tile_reject_tex = rig.bench.sized_picture([2, 1], DXGI_FORMAT_R8_UINT, |_, _| vec![0u8]);
    let albedo_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![255; 4]);

    let sentinel_hist = 0x5a3c_1e7fu32;
    let sentinel_spatial = pack_r11g11b10_const([7.5, 3.25, 1.5]);
    let out = make_step1_outputs(&mut rig.bench, size, half_size, sentinel_hist, sentinel_spatial);

    let exp_scale = 2.0f32;
    let exp_buf = rig.upload(
        &[1.0f32, exp_scale, 1.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let slot_meta_buf = rig.upload(&[0u8; 256]);

    let lens = Lens::of_matrices(&camera.matrices(), size, [0.0; 2], true).unwrap();
    let mut cfg = Params::of_profile(ProfileMode::Full);
    cfg.gi_spp = 8;
    let frame = Frame {
        lane: Lane::Indirect,
        lens,
        size,
        to_sun: [0.0; 3],
        sun_color: [0.0; 3],
        bound: FAR_BOUND | NEAR_POSITIONS,
        index: 7,
        seconds: 0.0,
        params: &cfg,
        shifts: Shifts::default(),
        near_radius: 250.0,
        eye: None,
        standalone: None,
    };
    let meta = PtSceneMetaCbv {
        hit_record_count: 0,
        slot_meta_count: 16,
        material_buf_slot: 0,
        pc_light_count: 0,
        near_radius: 250.0,
        far_overlap_scale: 0.92195445,
        probe_mode: 0,
        diag_enabled: 0,
        exposure_word_offset: 0,
        scene_flags: PT_SCENE_FLAG_EXPOSURE_BOUND
            | PT_SCENE_FLAG_POSITIONS_NEAR
            | PT_SCENE_FLAG_FULL_ESTIMATOR
            | PT_SCENE_FLAG_SKY_FALLBACK,
        sky_rgb: [1.0, 1.0, 1.0],
        supported_bins: supported_bins_all(),
        ..PtSceneMetaCbv::default()
    };
    let params = Step1Params {
        cam_num: -b,
        cam_bias: a - 1.0,
        clear_depth: far,
        flags: STEP1_FLAG_USE_CAM_LINEAR_Z | STEP1_FLAG_HAS_DIFFUSE_OUT,
        tile_reject_enable: 0,
        half_width: half_size[0],
        half_height: half_size[1],
        pad0: 0,
    };

    let seeds: Vec<_> = (0..half_size[1]).flat_map(|y| {
        (0..half_size[0]).map(move |x| {
            // Frame index seven selects offset (0, 1).
            let ray = view_ray((2 * x) as usize, (2 * y + 1) as usize);
            let z = (plane_d / (ray[1] * tilted_normal[1] + ray[2] * tilted_normal[2])).clamp(1.0, 200.0);
            let [lx, ly, lz] = tilted_normal.map(f32::to_bits);
            // Unit sky radiance after the ReSTIR scale, weight two.
            [lx, ly, lz, u32::MAX, (10 << 27) | 0x0402_0100, 2.0f32.to_bits(), 1, z.to_bits()]
        })
    }).collect();
    let counts = dispatch_step1_raw(
        &mut rig,
        &pass,
        size,
        &depth_tex,
        &normal_tex,
        &stencil_tex,
        &tile_reject_tex,
        &albedo_tex,
        &out,
        &frame.words(),
        &meta,
        &params,
        None,
        &exp_buf,
        &slot_meta_buf,
        Some(&seeds),
    );
    assert_eq!(counts[STEP1_STAT_DISPATCHES], 1);
    assert_eq!(counts[STEP1_STAT_BIT2_PIXELS], 32 * 8);
    assert_eq!(counts[STEP1_STAT_ROUGHNESS_BINS..][..4], [8 * 8; 4]);
    assert_eq!(counts[STEP1_STAT_BIT2_RAYS], 0);

    let diffuse_bytes = readback_tex(&mut rig.bench, &out.diffuse, size, DXGI_FORMAT_R32_UINT);
    let center = 7 * size[0] as usize + 16;
    let diffuse = unpack_rgb9e5(u32::from_le_bytes(diffuse_bytes[4 * center..4 * center + 4].try_into().unwrap()));
    assert_eq!(diffuse, [0.5; 3], "filtered radiance and exposure");

    let hist_bytes = readback_tex(&mut rig.bench, &out.spec_hist, size, DXGI_FORMAT_R32_UINT);
    let spatial_bytes = readback_tex(&mut rig.bench, &out.spec_spatial, size, DXGI_FORMAT_R11G11B10_FLOAT);

    let mut band_sums = [0.0f64; 4];
    let mut band_counts = [0usize; 4];
    for y in 0..size[1] as usize {
        for x in 0..size[0] as usize {
            let idx = y * size[0] as usize + x;
            let hw = u32::from_le_bytes(hist_bytes[4 * idx..4 * idx + 4].try_into().unwrap());
            let sw = u32::from_le_bytes(spatial_bytes[4 * idx..4 * idx + 4].try_into().unwrap());
            if y >= 8 {
                assert_eq!(hw, sentinel_hist, "non-bit-2 spec_hist corrupted at ({x},{y})");
                assert_eq!(sw, sentinel_spatial, "non-bit-2 spec_spatial corrupted at ({x},{y})");
            } else {
                let hrgb = unpack_rgb9e5(hw);
                let srgb = unpack_r11g11b10(sw);
                for c in 0..3 {
                    assert!(
                        (hrgb[c] - srgb[c]).abs() <= 0.05 * srgb[c].max(1.0),
                        "rgb9e5 vs r11g11b10 mismatch at ({x},{y}): {hrgb:?} vs {srgb:?}"
                    );
                }
                let band = (x / 8).min(3);
                band_sums[band] += f64::from(srgb[0]);
                band_counts[band] += 1;
            }
        }
    }

    let means: [f64; 4] = std::array::from_fn(|i| band_sums[i] / band_counts[i] as f64);
    let expected: [f64; 4] = std::array::from_fn(|i| {
        let mut ref_sum = 0.0f64;
        let mut ref_n = 0usize;
        for y in 0..8usize {
            for x in (i * 8)..((i + 1) * 8) {
                let ray = view_ray(x, y);
                let len = (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).sqrt();
                let v = [-ray[0] / len, -ray[1] / len, -ray[2] / len];
                let rough = 1.0 - ((1.0 - roughness_bands[i]) * 255.0).round() / 255.0;
                ref_sum += analytic_reservoir_ggx(v, tilted_normal, rough) * f64::from(exp_scale) * 2.0;
                ref_n += 1;
            }
        }
        ref_sum / ref_n as f64
    });
    for i in 0..4 {
        let rel = (means[i] - expected[i]).abs() / expected[i].max(1e-3);
        assert!(
            rel <= 0.12,
            "band {i} (r={}): mean={} expected={} rel={rel}",
            roughness_bands[i],
            means[i],
            expected[i]
        );
    }
    assert!(means.iter().all(|&m| m > 0.0), "{means:?}");

    let ic_spec = Cache::one_probe(&[constant_light([3.0, 6.0, 9.0])]).around(&camera);
    let ic_consts_len = ic_spec.constants.len() as u32;
    let ic_table_len = (ic_spec.table.len() * 4) as u32;
    let ic_sh_len = ic_spec.records.len() as u32;
    let ic_bound = rig.cache(&ic_spec);
    let mut ic_metas = vec![PtSlotMeta::invalid(); 20];
    ic_metas[16] = PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ic_consts_len);
    ic_metas[17] = PtSlotMeta::new(PT_SLOT_KIND_TYPED_UINT, true, 1, 4, ic_table_len);
    ic_metas[18] = PtSlotMeta::new(PT_SLOT_KIND_RAW_BUFFER, true, 1, 0, ic_sh_len);
    ic_metas[19] = PtSlotMeta::new(PT_SLOT_KIND_TEX2D, true, 1, 0, 0);
    let ic_slot_buf = rig.upload(
        &ic_metas
            .iter()
            .flat_map(|m| [m.word0, m.raw_bias, m.byte_length])
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let out_ic = make_step1_outputs(&mut rig.bench, size, half_size, sentinel_hist, sentinel_spatial);
    let meta_ic = PtSceneMetaCbv {
        slot_meta_count: ic_metas.len() as u32,
        scene_flags: meta.scene_flags | PT_SCENE_FLAG_IC_BOUND,
        ic_consts_slot: 16,
        ic_table_slot: 17,
        ic_sh_slot: 18,
        ic_depth_slot: 19,
        ..meta
    };
    let _ = dispatch_step1_raw(
        &mut rig,
        &pass,
        size,
        &depth_tex,
        &normal_tex,
        &stencil_tex,
        &tile_reject_tex,
        &albedo_tex,
        &out_ic,
        &frame.words(),
        &meta_ic,
        &Step1Params { flags: params.flags | STEP1_FLAG_HAS_DIFFUSE_OUT, ..params },
        Some((&ic_bound, ic_consts_len, ic_table_len, ic_sh_len)),
        &exp_buf,
        &ic_slot_buf,
        None,
    );
    let ic_spatial = readback_tex(&mut rig.bench, &out_ic.spec_spatial, size, DXGI_FORMAT_R11G11B10_FLOAT);
    let ic_hist = readback_tex(&mut rig.bench, &out_ic.spec_hist, size, DXGI_FORMAT_R32_UINT);
    let center_idx = 7 * size[0] as usize + 16;
    let p_bit2 = unpack_r11g11b10(u32::from_le_bytes(
        ic_spatial[4 * center_idx..4 * center_idx + 4].try_into().unwrap(),
    ));
    assert!(p_bit2[2] > p_bit2[1] && p_bit2[1] > p_bit2[0] && p_bit2[0] > 0.1, "IC spec={p_bit2:?}");
    let non_bit2_idx = 8 * size[0] as usize;
    assert_eq!(
        u32::from_le_bytes(ic_hist[4 * non_bit2_idx..4 * non_bit2_idx + 4].try_into().unwrap()),
        sentinel_hist
    );
}

#[test]
#[ignore = "requires offline D3D12 inline raytracing"]
fn step1_live_toggle_stock_step1_stock_and_same_va_recreate() {
    use crate::pt::probe_step1::{counters_snapshot, observe_active_targets, on_reset};

    let was = retire_probe_resolve_requested();
    request_retire_probe_resolve(false);
    let e_stock = retire_probe_resolve_epoch();
    request_retire_probe_resolve(true);
    let e_step1 = retire_probe_resolve_epoch();
    assert!(e_step1 > e_stock);

    let c0 = counters_snapshot();
    let first = [10, 20, 30, 40, 50, 60, 70, 80];
    let alternate = [11, 21, 31, 42, 50, 61, 71, 81];
    assert!(observe_active_targets(0, [0, 0], first));
    for _ in 0..3 {
        assert!(!observe_active_targets(0, [1, 1], alternate));
        assert!(!observe_active_targets(0, [0, 0], first));
    }
    assert_eq!(counters_snapshot().history_resets, c0.history_resets + 1);
    assert_eq!(counters_snapshot().history_clears, c0.history_clears);

    let recreated = [10, 20, 30, 41, 50, 60, 70, 80];
    assert!(observe_active_targets(0, [0, 0], recreated));
    assert_eq!(counters_snapshot().history_resets, c0.history_resets + 2);

    request_retire_probe_resolve(false);
    let e_back = retire_probe_resolve_epoch();
    assert!(e_back > e_step1);
    request_retire_probe_resolve(true);
    let e_again = retire_probe_resolve_epoch();
    assert!(e_again > e_back);
    assert!(observe_active_targets(0, [0, 0], recreated));
    assert_eq!(counters_snapshot().history_resets, c0.history_resets + 3);
    assert_eq!(counters_snapshot().history_clears, c0.history_clears);
    request_retire_probe_resolve(was);

    let mut rig = Rig::new(4);
    let size = [16u32, 16u32];
    let half_size = [8u32, 8u32];
    let camera = northward();
    let pass = gpu::make_single_pass(&rig.bench.host.device, gpu::PROBE_STEP1_SHADER)
        .expect("pt_probe_step1.dxil");

    let near = 0.2f32;
    let far = 500.0f32;
    let b = near * far / (far - near);
    let a = -near / (far - near);
    let d_ten = a + b / 10.0f32;
    let depth_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R32_FLOAT, |_, _| {
        d_ten.to_le_bytes().to_vec()
    });
    let normal_tex1 = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
        encode_title_normal_texel([0.0, -1.0, 0.0], 0.15)
    });
    let normal_tex2 = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| {
        encode_title_normal_texel([1.0, 0.0, 0.0], 0.95)
    });
    let stencil_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8_UINT, |_, _| vec![0u8, 0u8]);
    let tile_tex = rig.bench.sized_picture([1, 1], DXGI_FORMAT_R8_UINT, |_, _| vec![0u8]);
    let albedo_tex = rig.bench.sized_picture(size, DXGI_FORMAT_R8G8B8A8_UNORM, |_, _| vec![200; 4]);
    let exp_buf = rig.upload(
        &[1.0f32, 1.0f32, 1.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let slot_meta_buf = rig.upload(&[0u8; 256]);

    let lens = Lens::of_matrices(&camera.matrices(), size, [0.0; 2], true).unwrap();
    let mut cfg = Params::of_profile(ProfileMode::Full);
    cfg.gi_spp = 1;
    let frame = Frame {
        lane: Lane::Indirect,
        lens,
        size,
        to_sun: [0.0; 3],
        sun_color: [0.0; 3],
        bound: FAR_BOUND | NEAR_POSITIONS,
        index: 1,
        seconds: 0.0,
        params: &cfg,
        shifts: Shifts::default(),
        near_radius: 250.0,
        eye: None,
        standalone: None,
    };
    let meta = PtSceneMetaCbv {
        slot_meta_count: 16,
        near_radius: 250.0,
        far_overlap_scale: 0.92195445,
        scene_flags: PT_SCENE_FLAG_EXPOSURE_BOUND
            | PT_SCENE_FLAG_POSITIONS_NEAR
            | PT_SCENE_FLAG_FULL_ESTIMATOR
            | PT_SCENE_FLAG_SKY_FALLBACK,
        sky_rgb: [1.0, 1.0, 1.0],
        supported_bins: supported_bins_all(),
        ..PtSceneMetaCbv::default()
    };
    let params = Step1Params {
        cam_num: -b,
        cam_bias: a - 1.0,
        clear_depth: far,
        flags: STEP1_FLAG_USE_CAM_LINEAR_Z | STEP1_FLAG_HAS_OCT_NORMALS | STEP1_FLAG_HAS_HALF_RES,
        tile_reject_enable: 0,
        half_width: half_size[0],
        half_height: half_size[1],
        pad0: 0,
    };

    let out_first = make_step1_outputs(&mut rig.bench, size, half_size, 0x1111_2222, pack_r11g11b10_const([1.0, 1.0, 1.0]));
    let c1 = dispatch_step1_raw(
        &mut rig,
        &pass,
        size,
        &depth_tex,
        &normal_tex1,
        &stencil_tex,
        &tile_tex,
        &albedo_tex,
        &out_first,
        &frame.words(),
        &meta,
        &params,
        None,
        &exp_buf,
        &slot_meta_buf,
        None,
    );
    assert_eq!(c1[STEP1_STAT_DISPATCHES], 1);
    let m1 = readback_tex(&mut rig.bench, &out_first.meta, size, DXGI_FORMAT_R8_UINT);
    assert_eq!(m1[0], 1);

    on_reset();
    let out_recreated = make_step1_outputs(&mut rig.bench, size, half_size, 0x3333_4444, pack_r11g11b10_const([2.0, 2.0, 2.0]));
    let c2 = dispatch_step1_raw(
        &mut rig,
        &pass,
        size,
        &depth_tex,
        &normal_tex2,
        &stencil_tex,
        &tile_tex,
        &albedo_tex,
        &out_recreated,
        &frame.words(),
        &meta,
        &params,
        None,
        &exp_buf,
        &slot_meta_buf,
        None,
    );
    assert_eq!(c2[STEP1_STAT_DISPATCHES], 1);
    let m2 = readback_tex(&mut rig.bench, &out_recreated.meta, size, DXGI_FORMAT_R8_UINT);
    assert_eq!(m2[0], (3 << 4) | 1);
    assert_ne!(m1[0], m2[0]);
}

#[test]
fn step1_pass_and_history_clear_close_their_title_list_with_legal_barriers() {
    use crate::barriers::{ACCESS_SHADER_RESOURCE, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS, WHOLE, around, record_textures, title_texture};
    use crate::rrdecode::frontdoor::{clear_probe_step1_histories, probe_step1_pass};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let host = crate::host::host().unwrap();
    let size = [64; 2];
    let id = |made: &(windows::core::IUnknown, std::sync::Arc<crate::resource::HostTexture>)| made.0.as_raw() as usize;
    let depth = title_texture(DXGI_FORMAT_R32G8X24_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let normal = title_texture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let outputs = [
        DXGI_FORMAT_R16_FLOAT,
        DXGI_FORMAT_R8_UINT,
        DXGI_FORMAT_R8G8_UNORM,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R32_UINT,
        DXGI_FORMAT_R16_UINT,
    ]
    .map(|format| title_texture(format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
    let ids = outputs.each_ref().map(id);
    let list = crate::list::test_direct_list();
    let hosts = outputs.each_ref().map(|(_, output)| output.clone());
    let unordered = hosts.each_ref().map(|output| {
        let [_, mut entry] = around(&output.texture, WHOLE, LAYOUT_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE);
        entry.layout[0] = LAYOUT_COMMON;
        entry
    });
    record_textures(list.host().list(), &unordered);
    list.host().stated_all(&hosts, &unordered, &std::array::from_fn::<_, 8, _>(|i| (i, false)), false);
    let cleared = [ids[0], ids[1], ids[2], ids[5], ids[6], ids[7]];
    assert!(clear_probe_step1_histories(list.as_this(), size, Some(size), 500.0, cleared));
    let mut encoded = false;
    let passed = probe_step1_pass(
        list.as_this(),
        size,
        Some(size),
        [id(&depth), id(&normal), id(&depth), 0, 0],
        ids,
        |_, _| Ok(()),
        |_, ()| { encoded = true; Ok(()) },
    );
    assert!(passed.is_ok() && encoded, "{passed:?}");
    for (_, output) in &outputs {
        assert_eq!(list.host().layout_from(output, 0, None), Some(LAYOUT_UNORDERED_ACCESS));
    }
    list.host().close();
    host.wait_for_t4_test(&[list.host()]);
    assert_eq!(host.log_messages(), None);
}
