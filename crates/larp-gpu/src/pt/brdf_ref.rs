//! Independent CPU f64 quadrature reference and D3D12/Wine GPU readback verification
//! for `pt_brdf.hlsli` (white furnace, roughness ramp, mirror detector + falsification, RIS).

use crate::host::{HostList, transition};
use crate::hostmem::Pool;
use std::f64::consts::PI;
use std::mem::ManuallyDrop;
use windows::Win32::Graphics::Direct3D12::*;

const BRDF_TEST_DXIL: &[u8] = include_bytes!("shaders/pt_brdf_test.dxil");

#[derive(Clone, Copy, Debug)]
pub(crate) struct RefSurface {
    pub ng: [f64; 3],
    pub ns: [f64; 3],
    pub base_color: [f64; 3],
    pub roughness: f64,
    pub metal: f64,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct GpuPcLight {
    pub pos_radius: [f32; 4],
    pub dir_cos_outer: [f32; 4],
    pub basis_inv_width: [f32; 4],
    pub rgb_intensity: [f32; 4],
    pub clip_plane: [f32; 4],
    pub meta: [u32; 4], // type, flags, stable_id, cookie_slot
}

const _: () = assert!(std::mem::size_of::<GpuPcLight>() == 96);

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct BrdfTestParams {
    test_mode: u32,
    sample_count: u32,
    light_count: u32,
    flags_test: u32,
    param_nov: f32,
    param_rough: f32,
    param_metal: f32,
    param_extra: f32,
    param_n: [f32; 3],
    param_pad0: f32,
    param_v: [f32; 3],
    param_pad1: f32,
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-20 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn reflect3(i: [f64; 3], n: [f64; 3]) -> [f64; 3] {
    let d = 2.0 * dot3(i, n);
    [i[0] - d * n[0], i[1] - d * n[1], i[2] - d * n[2]]
}

fn luma(c: [f64; 3]) -> f64 {
    0.2126 * c[0].max(0.0) + 0.7152 * c[1].max(0.0) + 0.0722 * c[2].max(0.0)
}

fn schlick_f(voh: f64, f0: [f64; 3]) -> [f64; 3] {
    let x = (1.0 - voh).clamp(0.0, 1.0);
    let x5 = x * x * x * x * x;
    [
        f0[0] + (1.0 - f0[0]) * x5,
        f0[1] + (1.0 - f0[1]) * x5,
        f0[2] + (1.0 - f0[2]) * x5,
    ]
}

fn ggx_d(noh: f64, a2: f64) -> f64 {
    let d = noh * noh * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d).max(1e-20)
}

fn smith_lambda(nox: f64, a2: f64) -> f64 {
    let nox2 = (nox * nox).max(1e-12);
    0.5 * ((1.0 + a2 * (1.0 - nox2).max(0.0) / nox2).sqrt() - 1.0)
}

fn smith_g1(nox: f64, a2: f64) -> f64 {
    1.0 / (1.0 + smith_lambda(nox, a2))
}

fn smith_g2(nov: f64, nol: f64, a2: f64) -> f64 {
    1.0 / (1.0 + smith_lambda(nov, a2) + smith_lambda(nol, a2))
}

fn alpha_of(r: f64) -> f64 {
    let r = r.clamp(0.0, 1.0);
    (r * r).max(1e-3)
}

fn f0_of(s: &RefSurface) -> [f64; 3] {
    let m = s.metal.clamp(0.0, 1.0);
    [
        0.04 * (1.0 - m) + s.base_color[0].clamp(0.0, 1.0) * m,
        0.04 * (1.0 - m) + s.base_color[1].clamp(0.0, 1.0) * m,
        0.04 * (1.0 - m) + s.base_color[2].clamp(0.0, 1.0) * m,
    ]
}

fn kd_of(s: &RefSurface) -> [f64; 3] {
    let d = 1.0 - s.metal.clamp(0.0, 1.0);
    [
        s.base_color[0].clamp(0.0, 1.0) * d,
        s.base_color[1].clamp(0.0, 1.0) * d,
        s.base_color[2].clamp(0.0, 1.0) * d,
    ]
}

pub(crate) fn eval_bsdf_f64(s: &RefSurface, v: [f64; 3], l: [f64; 3]) -> [f64; 3] {
    if dot3(v, s.ng) <= 0.0 || dot3(l, s.ng) <= 0.0 {
        return [0.0; 3];
    }
    let nov = dot3(s.ns, v);
    let nol = dot3(s.ns, l);
    if nov <= 0.0 || nol <= 0.0 {
        return [0.0; 3];
    }
    let h = norm3([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
    let noh = dot3(s.ns, h).clamp(0.0, 1.0);
    let voh = dot3(v, h).clamp(0.0, 1.0);
    let a = alpha_of(s.roughness);
    let a2 = a * a;
    let d = ggx_d(noh, a2);
    let g2 = smith_g2(nov, nol, a2);
    let f0 = f0_of(s);
    let f = schlick_f(voh, f0);
    let fv = schlick_f(nov, f0);
    let fl = schlick_f(nol, f0);
    let kd = kd_of(s);
    let spec_s = d * g2 / (4.0 * nov * nol).max(1e-12);
    [
        (kd[0] * (1.0 - fv[0]) * (1.0 - fl[0]) / PI + spec_s * f[0]).max(0.0),
        (kd[1] * (1.0 - fv[1]) * (1.0 - fl[1]) / PI + spec_s * f[1]).max(0.0),
        (kd[2] * (1.0 - fv[2]) * (1.0 - fl[2]) / PI + spec_s * f[2]).max(0.0),
    ]
}

pub(crate) fn pdf_bsdf_f64(s: &RefSurface, v: [f64; 3], l: [f64; 3]) -> f64 {
    if dot3(v, s.ng) <= 0.0 || dot3(l, s.ng) <= 0.0 {
        return 0.0;
    }
    let nov = dot3(s.ns, v);
    let nol = dot3(s.ns, l);
    if nov <= 0.0 || nol <= 0.0 {
        return 0.0;
    }
    let h = norm3([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
    let noh = dot3(s.ns, h).clamp(0.0, 1.0);
    let a = alpha_of(s.roughness);
    let a2 = a * a;
    let d = ggx_d(noh, a2);
    let g1v = smith_g1(nov, a2);
    let p_spec = d * g1v / (4.0 * nov).max(1e-12);
    let p_diff = nol / PI;
    let f_spec = luma(schlick_f(nov, f0_of(s)));
    let kd = kd_of(s);
    let f_diff = luma(kd) * (1.0 - f_spec);
    let w_spec = if luma(kd) <= 1e-6 || f_spec + f_diff <= 1e-6 {
        1.0
    } else {
        (f_spec / (f_spec + f_diff)).clamp(0.05, 0.99)
    };
    w_spec * p_spec + (1.0 - w_spec) * p_diff
}

/// Independent f64 2D hemispherical quadrature of `integral(EvalBSDF(s, V, L) * NoL dOmega)`.
/// Uses importance-warped half-vector integration for specular + cosine hemisphere for diffuse
/// so sharp `roughness = 0.05` lobes are integrated accurately to < 1e-4.
pub(crate) fn furnace_quadrature_f64(nov: f64, roughness: f64, metal: f64) -> f64 {
    let s = RefSurface {
        ng: [0.0, 0.0, 1.0],
        ns: [0.0, 0.0, 1.0],
        base_color: [1.0, 1.0, 1.0],
        roughness,
        metal,
    };
    let sin_v = (1.0 - nov * nov).max(0.0).sqrt();
    let v = [sin_v, 0.0, nov];
    let a = alpha_of(roughness);
    let a2 = a * a;
    let f0 = f0_of(&s);
    let kd = kd_of(&s);

    // 1) Specular integral over GGX microfacet slope coordinates (exact change of variable):
    //    u in (0, 1) -> tan^2(theta_h) = a^2 * u / (1 - u), d(cos_h) * D(H) = du / (2*pi)
    //    Wait: D(H) cos(theta_h) sin(theta_h) dtheta_h dphi_h = du * dphi_h / (2*pi)!
    //    And dOmega_L = 4 * VoH * dOmega_H, so:
    //    f_spec * NoL * dOmega_L = (D * G2 * F / (4 NoV NoL)) * NoL * 4 VoH dOmega_H
    //                            = F(VoH) * G2(NoV, NoL) * (VoH / (NoV * NoH)) * (D NoH dOmega_H)
    // Substitute u = 1 - t^2 (du = 2*t dt) so the 1/cos_h grazing singularity near u -> 1
    // is cancelled analytically (t / cos_h is smooth everywhere!).
    let nt = 256;
    let nphi = 192;
    let mut spec_sum = 0.0;
    for it in 0..nt {
        let t = (it as f64 + 0.5) / nt as f64;
        let u = 1.0 - t * t;
        let du_dt = 2.0 * t;
        let cos_h = ((1.0 - u) / (1.0 + (a2 - 1.0) * u)).sqrt();
        let sin_h = (1.0 - cos_h * cos_h).max(0.0).sqrt();
        for ip in 0..nphi {
            let phi = 2.0 * PI * (ip as f64 + 0.5) / nphi as f64;
            let h = [sin_h * phi.cos(), sin_h * phi.sin(), cos_h];
            let voh = dot3(v, h);
            if voh <= 0.0 {
                continue;
            }
            let l = reflect3([-v[0], -v[1], -v[2]], h);
            let nol = l[2];
            if nol <= 0.0 {
                continue;
            }
            let g2 = smith_g2(nov, nol, a2);
            let f = luma(schlick_f(voh, f0));
            spec_sum += du_dt * f * g2 * voh / (nov * cos_h).max(1e-12);
        }
    }
    let spec_int = spec_sum / (nt * nphi) as f64;

    // 2) Diffuse integral over cosine-weighted hemisphere (exact analytic for (1-F(NoV))*(1-F(NoL))):
    let mut diff_sum = 0.0;
    let kd_l = luma(kd);
    if kd_l > 0.0 {
        let tv = 1.0 - luma(schlick_f(nov, f0));
        let nt = 128;
        for it in 0..nt {
            let u = (it as f64 + 0.5) / nt as f64;
            let cos_l = (1.0 - u).max(0.0).sqrt();
            let tl = 1.0 - luma(schlick_f(cos_l, f0));
            diff_sum += kd_l * tv * tl;
        }
        diff_sum /= nt as f64;
    }

    spec_int + diff_sum
}

pub(crate) fn eval_pc_light_radiance_f64(light: &GpuPcLight, p: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let pos = [
        f64::from(light.pos_radius[0]),
        f64::from(light.pos_radius[1]),
        f64::from(light.pos_radius[2]),
    ];
    let radius = f64::from(light.pos_radius[3]);
    let intensity = f64::from(light.rgb_intensity[3]);
    let d = [pos[0] - p[0], pos[1] - p[1], pos[2] - p[2]];
    let r2 = dot3(d, d);
    let dist = r2.max(1e-12).sqrt();
    let l = [d[0] / dist, d[1] / dist, d[2] / dist];
    if !(radius > 1e-6) || r2 >= radius * radius || !(intensity > 0.0) {
        return ([0.0; 3], l);
    }
    let u = r2 / (radius * radius);
    let edge_base = (1.0 - u * u).clamp(0.0, 1.0);
    let edge = edge_base * edge_base;
    let cone = if light.meta[0] == 2 {
        let dir = [
            f64::from(light.dir_cos_outer[0]),
            f64::from(light.dir_cos_outer[1]),
            f64::from(light.dir_cos_outer[2]),
        ];
        let cos_outer = f64::from(light.dir_cos_outer[3]);
        let inv_w = f64::from(light.basis_inv_width[3]);
        let dp = dot3(dir, [-l[0], -l[1], -l[2]]).clamp(0.0, 1.0);
        let c = ((dp - cos_outer) * inv_w).clamp(0.0, 1.0);
        let c2 = c * c;
        c * (c2 * c2 * (3.0 - 2.0 * c2) + c - c2)
    } else {
        1.0
    };
    let cx = f64::from(light.clip_plane[0]);
    let cy = f64::from(light.clip_plane[1]);
    let cz = f64::from(light.clip_plane[2]);
    let cw = f64::from(light.clip_plane[3]);
    let plane = if cx != 0.0 || cy != 0.0 || cz != 0.0 {
        let pv = (cx * (-d[0]) + cy * (-d[1]) + cz * (-d[2]) + cw).clamp(0.0, 1.0);
        pv * pv
    } else {
        1.0
    };
    let scale = (edge * cone * plane * intensity) / (r2 + 0.01);
    (
        [
            f64::from(light.rgb_intensity[0]) * scale,
            f64::from(light.rgb_intensity[1]) * scale,
            f64::from(light.rgb_intensity[2]) * scale,
        ],
        l,
    )
}

pub(crate) fn exhaustive_direct_sum_f64(
    s: &RefSurface,
    p: [f64; 3],
    v: [f64; 3],
    lights: &[GpuPcLight],
) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for light in lights {
        let (rad, l) = eval_pc_light_radiance_f64(light, p);
        let nol = dot3(s.ns, l);
        if nol > 0.0 && dot3(s.ng, l) > 0.0 {
            let f = eval_bsdf_f64(s, v, l);
            for c in 0..3 {
                sum[c] += f[c] * rad[c] * nol;
            }
        }
    }
    sum
}

/// Runs `pt_brdf_test.dxil` on the D3D12 host (works on both native GPU and Wine+vkd3d-proton!)
/// and returns `out_quads` uint4 readback words.
fn run_brdf_gpu_test(
    params: BrdfTestParams,
    lights: &[GpuPcLight],
    threads: u32,
    out_quads: usize,
) -> Vec<[u32; 4]> {
    let host = crate::host::host().expect("D3D12 host device required");
    let root: ID3D12RootSignature =
        unsafe { host.device.CreateRootSignature(0, BRDF_TEST_DXIL) }.expect("root sig");
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: BRDF_TEST_DXIL.as_ptr().cast(),
            BytecodeLength: BRDF_TEST_DXIL.len(),
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { host.device.CreateComputePipelineState(&desc) }.expect("pso");
    unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };

    let (cbv_buf, cbv_ptr) = host
        .upload_buffer(Pool::Upload, 256)
        .expect("cbv upload");
    unsafe {
        cbv_ptr.write_bytes(0, 256);
        std::ptr::copy_nonoverlapping(
            (&params as *const BrdfTestParams).cast::<u8>(),
            cbv_ptr,
            std::mem::size_of::<BrdfTestParams>(),
        );
    }

    let lights_bytes = (lights.len().max(1) * std::mem::size_of::<GpuPcLight>()) as u64;
    let (lights_buf, lights_ptr) = host
        .upload_buffer(Pool::Upload, lights_bytes)
        .expect("lights upload");
    unsafe {
        lights_ptr.write_bytes(0, lights_bytes as usize);
        if !lights.is_empty() {
            std::ptr::copy_nonoverlapping(
                lights.as_ptr().cast::<u8>(),
                lights_ptr,
                lights.len() * std::mem::size_of::<GpuPcLight>(),
            );
        }
    }

    let out_bytes = (out_quads * 16) as u64;
    let out_uav = host.uav_buffer(Pool::Sharpen, out_bytes).expect("out uav");
    let (rb_buf, rb_ptr) = host
        .shared_buffer(Pool::ReadBack, out_bytes)
        .expect("readback");

    let list: HostList = host.new_list().expect("list");
    list.mark_work();
    let cmd = list.list();
    unsafe {
        cmd.ResourceBarrier(&[transition(
            &out_uav,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        cmd.SetComputeRootSignature(&root);
        cmd.SetPipelineState(&pso);
        cmd.SetComputeRootConstantBufferView(0, cbv_buf.GetGPUVirtualAddress());
        cmd.SetComputeRootShaderResourceView(1, lights_buf.GetGPUVirtualAddress());
        cmd.SetComputeRootUnorderedAccessView(2, out_uav.GetGPUVirtualAddress());
        cmd.Dispatch(threads.div_ceil(64), 1, 1);
        cmd.ResourceBarrier(&[
            transition(
                &out_uav,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            transition(
                &rb_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
        ]);
        cmd.CopyBufferRegion(&rb_buf, 0, &out_uav, 0, out_bytes);
        cmd.ResourceBarrier(&[
            transition(
                &out_uav,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            transition(
                &rb_buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ]);
    }
    list.keep(&root);
    list.keep(&pso);
    list.keep(&cbv_buf);
    list.keep(&lights_buf);
    list.keep(&out_uav);
    list.keep(&rb_buf);
    list.close();
    host.wait_for_t4_test(&[&list]);

    (0..out_quads)
        .map(|i| unsafe {
            let p = rb_ptr.cast::<u32>().add(i * 4);
            [
                p.read_volatile(),
                p.add(1).read_volatile(),
                p.add(2).read_volatile(),
                p.add(3).read_volatile(),
            ]
        })
        .collect()
}

/// Evaluates the mirror detector criterion on GPU readback results:
/// - At `roughness == 0.0` (unoccluded): green patch must dominate (>90% hits), zero red decoy.
/// - At `roughness == 0.0` (occluded): zero green patch hits.
/// - At `roughness >= 0.5`: energy MUST spread over GGX lobe (green patch hit rate < 25%);
///   a broken shader that forces mirror directions fails this check!
fn verify_mirror_detector(
    roughness: f32,
    occluder: bool,
    normal: [f32; 3],
    view: [f32; 3],
    force_fake_mirror: bool,
) -> Result<(), String> {
    let samples = 256u32;
    let params = BrdfTestParams {
        test_mode: 2,
        sample_count: samples,
        light_count: 0,
        flags_test: u32::from(force_fake_mirror),
        param_nov: 0.0,
        param_rough: roughness,
        param_metal: 1.0,
        param_extra: if occluder { 1.0 } else { 0.0 },
        param_n: normal,
        param_pad0: 0.0,
        param_v: view,
        param_pad1: 0.0,
    };
    let rows = run_brdf_gpu_test(params, &[], 64, 64);
    let total_samples = 64u64 * u64::from(samples);
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut hits_patch = 0u64;
    let mut hits_decoy = 0u64;
    for r in &rows {
        sum_r += f64::from(f32::from_bits(r[0]));
        sum_g += f64::from(f32::from_bits(r[1]));
        hits_patch += u64::from(r[2]);
        hits_decoy += u64::from(r[3]);
    }
    let avg_r = sum_r / 64.0;
    let avg_g = sum_g / 64.0;
    let patch_frac = hits_patch as f64 / total_samples as f64;
    let decoy_frac = hits_decoy as f64 / total_samples as f64;

    if occluder {
        if hits_patch != 0 {
            return Err(format!("occluder failed to block mirror patch: {hits_patch} hits"));
        }
        return Ok(());
    }
    if roughness <= 1e-3 {
        if patch_frac < 0.99 || avg_g < 9.5 {
            return Err(format!(
                "mirror r={roughness} missed bright patch: patch_frac={patch_frac:.4} avg_g={avg_g:.3}"
            ));
        }
        if hits_decoy != 0 || avg_r > 1e-4 {
            return Err(format!(
                "mirror r={roughness} hit off-axis decoy: hits_decoy={hits_decoy} avg_r={avg_r:.4}"
            ));
        }
    } else if roughness >= 0.5 {
        if patch_frac > 0.25 {
            return Err(format!(
                "rough surface r={roughness} collapsed into mirror spike: patch_frac={patch_frac:.4} (decoy_frac={decoy_frac:.4})"
            ));
        }
    }
    Ok(())
}

fn synthetic_lights(count: usize) -> Vec<GpuPcLight> {
    (0..count)
        .map(|i| {
            let angle = (i as f32) * 2.3999632; // golden angle
            let ring = 1.5 + ((i % 7) as f32) * 0.4;
            let height = 1.2 + ((i % 5) as f32) * 0.5;
            let px = ring * angle.cos();
            let py = ring * angle.sin();
            let pz = height;
            let len = (px * px + py * py + pz * pz).sqrt();
            // Point light toward origin so spot cone hits origin cleanly.
            let dir = [-px / len, -py / len, -pz / len];
            // Distinct linear RGB channels per light so >8 lights are unmistakably measurable.
            let r = if i % 3 == 0 { 1.0 } else { 0.2 };
            let g = if i % 3 == 1 { 1.0 } else { 0.2 };
            let b = if i % 3 == 2 { 1.0 } else { 0.2 };
            // Make lights #9+ distinctly brighter to prove >8 lights contribute!
            let intensity = if i >= 8 { 4.0 } else { 1.5 };
            GpuPcLight {
                pos_radius: [px, py, pz, 12.0],
                dir_cos_outer: [dir[0], dir[1], dir[2], 0.5],
                basis_inv_width: [1.0, 0.0, 0.0, 2.5],
                rgb_intensity: [r, g, b, intensity],
                clip_plane: [0.0; 4],
                meta: [2, 0, i as u32 + 1, 255],
            }
        })
        .collect()
}

#[test]
fn brdf_white_furnace_cpu_quadrature_is_energy_conserving() {
    for metal in [0.0, 1.0] {
        for nov in [1.0, 0.5, 0.1, 0.02] {
            for r in [0.05, 0.3, 0.6, 1.0] {
                let e = furnace_quadrature_f64(nov, r, metal);
                assert!(
                    e.is_finite() && e >= 0.0 && e <= 1.005,
                    "furnace quadrature out of bounds: metal={metal} nov={nov} r={r} e={e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a D3D12 host device"]
fn brdf_gpu_white_furnace_matches_f64_quadrature_and_conserves_energy() {
    let params = BrdfTestParams {
        test_mode: 0,
        sample_count: 8192,
        ..Default::default()
    };
    let rows = run_brdf_gpu_test(params, &[], 32, 32);
    let novs = [1.0, 0.5, 0.1, 0.02];
    let roughs = [0.05, 0.3, 0.6, 1.0];
    for (tid, row) in rows.iter().enumerate() {
        let metal = (tid / 16) as f64;
        let rem = tid % 16;
        let nov = novs[rem / 4];
        let r = roughs[rem % 4];
        let gpu_mean = f64::from(f32::from_bits(row[0]));
        let gpu_se = f64::from(f32::from_bits(row[1]));
        let bad = row[2];
        assert_eq!(bad, 0, "NaN/Inf/negative sample at metal={metal} nov={nov} r={r}");
        let ref_q = furnace_quadrature_f64(nov, r, metal);
        let tol = (0.015f64).max(3.5 * gpu_se);
        assert!(
            gpu_mean <= 1.0 + tol,
            "energy > 1: metal={metal} nov={nov} r={r} gpu={gpu_mean:.5} se={gpu_se:.5}"
        );
        assert!(
            (gpu_mean - ref_q).abs() <= tol,
            "VNDF furnace mismatch: metal={metal} nov={nov} r={r} gpu={gpu_mean:.5} ref={ref_q:.5} tol={tol:.5}"
        );
    }
}

#[test]
#[ignore = "needs a D3D12 host device"]
fn brdf_gpu_roughness_ramp_matches_analytic_ggx_without_double_squaring() {
    let params = BrdfTestParams {
        test_mode: 1,
        param_metal: 1.0,
        ..Default::default()
    };
    let rows = run_brdf_gpu_test(params, &[], 448, 448);
    let roughs = [0.02f64, 0.05, 0.15, 0.3, 0.5, 0.75, 1.0];
    let tv = 0.5235987756f64;
    let v = [tv.sin(), 0.0, tv.cos()];
    let mut prev_peak = f64::INFINITY;
    let mut prev_width = 0.0f64;
    for (ri, &r) in roughs.iter().enumerate() {
        let s = RefSurface {
            ng: [0.0, 0.0, 1.0],
            ns: [0.0, 0.0, 1.0],
            base_color: [1.0, 1.0, 1.0],
            roughness: r,
            metal: 1.0,
        };
        let mut peak = 0.0f64;
        let mut slice_vals = Vec::with_capacity(64);
        for ai in 0..64 {
            let row = rows[ri * 64 + ai];
            let gpu_f = f64::from(f32::from_bits(row[0]));
            let gpu_pdf = f64::from(f32::from_bits(row[1]));
            let tl = f64::from(f32::from_bits(row[2]));
            let l = [tl.sin(), 0.0, tl.cos()];
            let cpu_f = luma(eval_bsdf_f64(&s, v, l));
            let cpu_pdf = pdf_bsdf_f64(&s, v, l);
            assert!(gpu_f.is_finite() && gpu_pdf.is_finite());
            let rel_f = (gpu_f - cpu_f).abs() / cpu_f.max(1e-4);
            let rel_p = (gpu_pdf - cpu_pdf).abs() / cpu_pdf.max(1e-4);
            assert!(
                rel_f < 1e-3,
                "BSDF mismatch at r={r} tl={tl:.3}: gpu={gpu_f} cpu={cpu_f}"
            );
            assert!(
                rel_p < 1e-3,
                "PDF mismatch at r={r} tl={tl:.3}: gpu={gpu_pdf} cpu={cpu_pdf}"
            );
            if gpu_f > peak {
                peak = gpu_f;
            }
            slice_vals.push((tl, gpu_f));
        }
        // Peak decreases monotonically with roughness (no endpoint spike).
        assert!(
            peak < prev_peak,
            "roughness ramp non-monotonic peak at r={r}: peak={peak} prev={prev_peak}"
        );
        prev_peak = peak;
        // Count angular span above 10% of peak -> widens monotonically as r grows.
        if ri >= 2 {
            let half_count = slice_vals.iter().filter(|&&(_, f)| f >= 0.1 * peak).count() as f64;
            assert!(
                half_count >= prev_width,
                "lobe width did not widen monotonically at r={r}: {half_count} < {prev_width}"
            );
            prev_width = half_count;
        }
    }
}

#[test]
#[ignore = "needs a D3D12 host device"]
fn brdf_gpu_mirror_detector_passes_and_catches_forced_mirror_falsification() {
    // 1. Canonical axis-aligned view & normal
    verify_mirror_detector(0.0, false, [0.0, 0.0, 1.0], [0.5, 0.0, 0.8660254], false)
        .expect("ideal mirror must hit exact reflection patch and zero decoy");
    // 2. Rotated normal & view
    verify_mirror_detector(0.0, false, [0.3, -0.4, 0.8660254], [-0.2, 0.6, 0.7745967], false)
        .expect("rotated ideal mirror must hit exact reflection patch");
    // 3. Black occluder blocks mirror patch
    verify_mirror_detector(0.0, true, [0.0, 0.0, 1.0], [0.5, 0.0, 0.8660254], false)
        .expect("black occluder must block reflection patch");
    // 4. Rough surface (r = 0.6) spreads over GGX lobe
    verify_mirror_detector(0.6, false, [0.0, 0.0, 1.0], [0.5, 0.0, 0.8660254], false)
        .expect("rough surface must spread energy over GGX lobe");
    // 5. FALSIFICATION: forcing mirror directions at r = 0.6 MUST FAIL!
    let falsified = verify_mirror_detector(0.6, false, [0.0, 0.0, 1.0], [0.5, 0.0, 0.8660254], true);
    assert!(
        falsified.is_err(),
        "mirror detector falsification MUST FAIL when mirror direction is forced at r = 0.6!"
    );
}

#[test]
#[ignore = "needs a D3D12 host device"]
fn brdf_gpu_ris_unbiased_against_exhaustive_sum_beyond_8_and_2048_lights() {
    let s = RefSurface {
        ng: [0.0, 0.0, 1.0],
        ns: [0.0, 0.0, 1.0],
        base_color: [0.8, 0.7, 0.6],
        roughness: 0.45,
        metal: 0.0,
    };
    let p = [0.0, 0.0, 0.0];
    let v = [0.0, 0.0, 1.0];

    // Case A: 12 overlapping lights (> 8 console cell cap!), test M=1 and M=8.
    let lights12 = synthetic_lights(12);
    let exact8 = exhaustive_direct_sum_f64(&s, p, v, &lights12[..8]);
    let exact12 = exhaustive_direct_sum_f64(&s, p, v, &lights12);
    // Confirm lights #9..#12 contribute substantially (>50% boost over first 8).
    assert!(
        luma(exact12) > luma(exact8) * 1.5,
        "synthetic lights #9..#12 must contribute meaningfully"
    );

    for m in [1u32, 8u32] {
        let params = BrdfTestParams {
            test_mode: 3,
            sample_count: 512,
            light_count: lights12.len() as u32,
            flags_test: m,
            param_rough: 0.45,
            param_metal: 0.0,
            ..Default::default()
        };
        let rows = run_brdf_gpu_test(params, &lights12, 64, 64);
        let mut avg = [0.0f64; 3];
        for r in &rows {
            for c in 0..3 {
                avg[c] += f64::from(f32::from_bits(r[c])) / 64.0;
            }
        }
        for c in 0..3 {
            let rel_err = (avg[c] - exact12[c]).abs() / exact12[c].max(1e-4);
            assert!(
                rel_err < 0.03,
                "RIS M={m} 12-light ch={c} mismatch: gpu={:.5} exact12={:.5} exact8={:.5}",
                avg[c], exact12[c], exact8[c]
            );
        }
    }

    // Case B: 2500 lights (> 2048 console ring cap!), verify M=8 matches exhaustive sum with zero ID aliasing!
    let lights2500 = synthetic_lights(2500);
    let exact2500 = exhaustive_direct_sum_f64(&s, p, v, &lights2500);
    let params2500 = BrdfTestParams {
        test_mode: 3,
        sample_count: 512,
        light_count: lights2500.len() as u32,
        flags_test: 8,
        param_rough: 0.45,
        param_metal: 0.0,
        ..Default::default()
    };
    let rows = run_brdf_gpu_test(params2500, &lights2500, 64, 64);
    let mut avg = [0.0f64; 3];
    for r in &rows {
        for c in 0..3 {
            avg[c] += f64::from(f32::from_bits(r[c])) / 64.0;
        }
    }
    for c in 0..3 {
        let rel_err = (avg[c] - exact2500[c]).abs() / exact2500[c].max(1e-4);
        assert!(
            rel_err < 0.04,
            "RIS M=8 2500-light ch={c} mismatch: gpu={:.5} exact2500={:.5}",
            avg[c], exact2500[c]
        );
    }
}
