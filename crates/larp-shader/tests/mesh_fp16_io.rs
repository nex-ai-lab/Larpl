//! Independent OFF invariance, inter-stage signature linkage, DXV validation,
//! and W6-MESH-F16-INTRINSIC-SRAM composition checks for `W4-MESH-FP16-IO`.

use larp_shader::{Container, FourCC, emit};
use std::path::PathBuf;
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
struct SigRow {
    name: String,
    index: u32,
    sysval: u32,
    comp: u32,
    reg: u32,
    mask: u8,
}

fn parse_sig(dxil: &[u8], fourcc: FourCC) -> Vec<SigRow> {
    let c = Container::parse(dxil).expect("valid container");
    assert_ne!(&dxil[4..20], &[0u8; 16], "container digest must be non-zero");
    assert_eq!(&dxil[4..20], &emit::container_digest(dxil), "container digest must match");
    let Some(part) = c.part(fourcc) else {
        return Vec::new();
    };
    let d = part.data;
    let u32_at = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
    let count = u32_at(0) as usize;
    let base = u32_at(4) as usize;
    let mut rows = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(at + 4) as usize;
        let end = d[name_at..].iter().position(|&b| b == 0).unwrap();
        let name = std::str::from_utf8(&d[name_at..name_at + end]).unwrap().to_owned();
        rows.push(SigRow {
            name,
            index: u32_at(at + 8),
            sysval: u32_at(at + 12),
            comp: u32_at(at + 16),
            reg: u32_at(at + 20),
            mask: d[at + 24],
        });
    }
    rows
}

fn parse_sfi0(dxil: &[u8]) -> u64 {
    let c = Container::parse(dxil).expect("valid container");
    let d = c.part(FourCC::SFI0).expect("SFI0").data;
    u64::from_le_bytes(d[0..8].try_into().unwrap())
}

fn validate_with_dxv(dxil: &[u8], label: &str) {
    let c = Container::parse(dxil).expect(label);
    assert!(c.part(FourCC::DXIL).is_some(), "{label}: missing DXIL");
    let Some(tools) = std::env::var_os("LARP_TOOLS").map(PathBuf::from) else { return };
    let dxv = tools.join("dxc/bin/dxv");
    if !dxv.is_file() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!(
        "larp-fp16io-{}-{}.dxil",
        std::process::id(),
        &blake3::hash(dxil).to_hex()[..12]
    ));
    std::fs::write(&tmp, dxil).unwrap();
    let out = Command::new(dxv).arg(&tmp).output().unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "{label}: dxv failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn mesh_fp16_io_default_off_linkage_and_w6_composition() {
    assert!(!emit::mesh_fp16_io_enabled());
    assert!(emit::mesh_f16_intrinsic_sram_enabled());

    let cases: &[(&str, &[u8])] = &[
        ("ms-fp16-pack2", include_bytes!("mesh-fp16-io/ms-fp16-pack2.bin")),
        ("vs-fp16-pack2", include_bytes!("mesh-fp16-io/vs-fp16-pack2.bin")),
        ("ps-fp16-pack2", include_bytes!("mesh-fp16-io/ps-fp16-pack2.bin")),
        ("ms-flat-mixed16", include_bytes!("mesh-fp16-io/ms-flat-mixed16.bin")),
        ("ps-flat-mixed16", include_bytes!("mesh-fp16-io/ps-flat-mixed16.bin")),
        ("ps-unread-fp16", include_bytes!("mesh-fp16-io/ps-unread-fp16.bin")),
    ];

    for &(name, guest) in cases {
        let def = emit::translate(guest).unwrap();
        let on = emit::with_mesh_f16_intrinsic_sram(true, || emit::translate(guest).unwrap());
        assert_eq!(def.dxil, on.dxil, "{name}: Epoch-2 default must equal W6-MESH-F16-INTRINSIC-SRAM=1");

        let off_base = emit::with_mesh_f16_intrinsic_sram(false, || emit::translate(guest).unwrap());
        let off_explicit = emit::with_mesh_f16_intrinsic_sram(false, || {
            emit::with_mesh_fp16_io(false, || emit::translate(guest).unwrap())
        });
        assert_eq!(off_base.dxil, off_explicit.dxil, "{name}: W6=0 default vs W4=0");

        let solo = emit::with_mesh_f16_intrinsic_sram(false, || {
            emit::with_mesh_fp16_io(true, || emit::translate(guest).unwrap())
        });
        validate_with_dxv(&solo.dxil, &format!("{name}+solo"));

        let w6 = emit::with_mesh_f16_intrinsic_sram(true, || emit::translate(guest).unwrap());
        let composed = emit::with_mesh_f16_intrinsic_sram(true, || {
            emit::with_mesh_fp16_io(true, || emit::translate(guest).unwrap())
        });
        assert_eq!(w6.dxil, composed.dxil, "{name}: W4-MESH-FP16-IO composed with W6-MESH-F16-INTRINSIC-SRAM must be consistent");
        validate_with_dxv(&composed.dxil, &format!("{name}+w6"));
    }

    let ms = emit::with_mesh_fp16_io(true, || {
        emit::translate(include_bytes!("mesh-fp16-io/ms-fp16-pack2.bin")).unwrap()
    });
    let vs = emit::with_mesh_fp16_io(true, || {
        emit::translate(include_bytes!("mesh-fp16-io/vs-fp16-pack2.bin")).unwrap()
    });
    let ps = emit::with_mesh_fp16_io(true, || {
        emit::translate(include_bytes!("mesh-fp16-io/ps-fp16-pack2.bin")).unwrap()
    });
    let ps_unread = emit::with_mesh_fp16_io(true, || {
        emit::translate(include_bytes!("mesh-fp16-io/ps-unread-fp16.bin")).unwrap()
    });
    let gs_on = emit::with_mesh_fp16_io(true, || emit::rect_list_gs(&vs.dxil, Some(&ps.dxil)).unwrap());
    validate_with_dxv(&gs_on, "rect_list_gs+fp16_io");

    let ms_osg1 = parse_sig(&ms.dxil, FourCC::OSG1);
    let vs_osg1 = parse_sig(&vs.dxil, FourCC::OSG1);
    let gs_isg1 = parse_sig(&gs_on, FourCC::ISG1);
    let gs_osg1 = parse_sig(&gs_on, FourCC::OSG1);
    let ps_isg1 = parse_sig(&ps.dxil, FourCC::ISG1);
    let ps_unread_isg1 = parse_sig(&ps_unread.dxil, FourCC::ISG1);

    assert_eq!(ms_osg1, ps_isg1);
    assert_eq!(vs_osg1, ps_isg1);
    assert_eq!(gs_isg1, vs_osg1);
    assert_eq!(gs_osg1, ps_isg1);
    assert_eq!(ms_osg1, ps_unread_isg1);
    assert_eq!([ms_osg1[0].comp, ms_osg1[1].comp, ms_osg1[2].comp, ms_osg1[3].comp], [3, 6, 6, 3]);

    assert!(parse_sig(&vs.dxil, FourCC::ISG1).iter().all(|r| r.comp == 3));
    assert!(parse_sig(&ps.dxil, FourCC::OSG1).iter().all(|r| r.comp == 3));

    let ms_mix = emit::with_mesh_fp16_io(true, || {
        emit::translate(include_bytes!("mesh-fp16-io/ms-flat-mixed16.bin")).unwrap()
    });
    let ps_mix = emit::with_mesh_fp16_io(true, || {
        emit::translate(include_bytes!("mesh-fp16-io/ps-flat-mixed16.bin")).unwrap()
    });
    let mix_osg1 = parse_sig(&ms_mix.dxil, FourCC::OSG1);
    assert_eq!(mix_osg1, parse_sig(&ps_mix.dxil, FourCC::ISG1));
    assert_eq!(mix_osg1.iter().map(|r| r.comp).collect::<Vec<_>>(), vec![3, 4, 5, 6]);

    assert_ne!(parse_sfi0(&ms.dxil) & 0x4_0000, 0);
    assert_ne!(parse_sfi0(&vs.dxil) & 0x4_0000, 0);
    assert_ne!(parse_sfi0(&ps.dxil) & 0x4_0000, 0);
    assert_eq!(parse_sfi0(&ps_unread.dxil) & 0x4_0000, 0);

    let qm_ms = emit::with_mesh_fp16_io(true, || emit::quad_mask_ps(&ms.dxil).unwrap());
    let qm_vs = emit::with_mesh_fp16_io(true, || emit::quad_mask_ps(&vs.dxil).unwrap());
    validate_with_dxv(&qm_ms.dxil, "qm_ms+fp16_io");
    validate_with_dxv(&qm_vs.dxil, "qm_vs+fp16_io");
    assert_eq!(parse_sig(&qm_ms.dxil, FourCC::ISG1)[0].comp, 3);
    assert_eq!(parse_sig(&qm_vs.dxil, FourCC::ISG1)[0].comp, 3);

    if let Some(root) = std::env::var_os("LARP_ORACLE_DIR").map(PathBuf::from) {
        if let Ok(entries) = std::fs::read_dir(root.join("mesh-shaders")) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) != Some("dxbc") {
                    continue;
                }
                let guest = std::fs::read(&path).unwrap();
                let solo = emit::with_mesh_fp16_io(true, || emit::translate(&guest).unwrap());
                validate_with_dxv(&solo.dxil, &format!("{}+fp16io", path.display()));
                let composed = emit::with_mesh_f16_intrinsic_sram(true, || {
                    emit::with_mesh_fp16_io(true, || emit::translate(&guest).unwrap())
                });
                validate_with_dxv(&composed.dxil, &format!("{}+w6+fp16io", path.display()));
            }
        }
    }
}
