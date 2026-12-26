#[allow(dead_code)]
mod pc_tools;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

use larp_shader::emit::*;
use larp_shader_abi::pc::PcPassLayout;

const PIN: [u64; 25] = [
    0x0b5f_4364_e06a_b9c9,
    0x1374_616d_0445_1041,
    0x1cb0_95c7_bc12_6063,
    0x2b8d_09f0_65b4_908f,
    0x3627_5355_4f3a_d60b,
    0x3fe8_21a8_916a_4564,
    0x414c_1700_b5d7_fb36,
    0x4284_8ef4_3117_d945,
    0x4cee_ee66_d35c_7f67,
    0x5355_f05a_838b_b7e0,
    0x571f_e570_756b_c393,
    0x73cf_b2b6_ade7_152b,
    0x78f5_4f95_839e_3adf,
    0x861b_d1a4_67a3_1f9b,
    0x8622_32eb_24a1_ccfd,
    0x9f1f_02d6_a35c_d506,
    0xa521_527a_eacc_fb0e,
    0xa599_24ec_d59c_e5dd,
    0xb233_a46e_b9e0_afed,
    0xcedb_ff47_2d56_2f54,
    0xd3bc_6782_f8b1_de37,
    0xd6cb_1d3a_ba5b_7971,
    0xe112_3392_3e92_d901,
    0xedf5_7b4b_2a27_1c0b,
    0xf7f3_31c8_c5b3_a0d8,
];

fn pin_dir() -> Option<PathBuf> {
    let named = std::env::var_os("LARP_PC_PIN_DIR").map(PathBuf::from);
    if let Some(dir) = named {
        assert!(dir.is_dir(), "LARP_PC_PIN_DIR {} is not a directory", dir.display());
        return Some(dir);
    }
    [Some("./fixtures/w4e/pin".into()), std::env::var_os("LARP_CORPUS_DXBC_DIR")]
        .into_iter()
        .flatten()
        .map(PathBuf::from)
        .find(|dir| dir.join(format!("{:016x}.dxbc", PIN[0])).is_file())
}

fn dxv(dxil: &[u8], tag: &str) -> Option<Result<(), String>> {
    let Some(dxv) = pc_tools::on_path("dxv") else {
        return None;
    };
    let tmp = std::env::temp_dir().join(format!("larp_pc_pin_{tag}_{}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil).expect("write dxil");
    let out = Command::new(&dxv).arg(&tmp).output().expect("run dxv");
    let _ = std::fs::remove_file(&tmp);
    Some(if out.status.success() {
        Ok(())
    } else {
        Err(format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    })
}

fn single_layout(bytes: &[u8], hash: u64) -> Result<PcPassLayout, String> {
    let extracted = extract_pc_program(bytes, 0).map_err(|e| format!("extract: {e:?}"))?;
    if RR_RAW_SIBLING_HASHES.contains(&hash) {
        link_rr_raw_union_schema(&[&extracted], 0).map_err(|e| format!("rr raw union link: {e:?}"))
    } else {
        link_pc_pass(extracted.family, 0, &[&extracted]).map_err(|e| format!("link: {e:?}"))
    }
}

fn check(bytes: &[u8], hash: u64) -> Result<(), String> {
    let layout = single_layout(bytes, hash)?;
    let plan = translate_pc_with_layout(bytes, &layout).map_err(|e| format!("translate: {e:?}"))?;
    let audit = verify_pc_dxil_bindings(&plan.dxil)?;
    if let Some(legacy) = audit.bindings.iter().find(|b| matches!(b.space, 1..=4) || (b.space == 0 && b.lower_bound == 252 && b.kind == 2)) {
        return Err(format!("legacy binding {legacy:?}"));
    }
    if let Some(result) = dxv(&plan.dxil, &format!("{hash:016x}")) {
        result.map_err(|e| format!("dxv: {e}"))?;
    }
    let sourced: BTreeSet<u32> = plan.source_bindings.iter().map(|b| b.semantic_id).collect();
    let missing: Vec<u32> = plan.pass_layout.bindings.iter().map(|b| b.key.semantic_id).filter(|id| !sourced.contains(id)).collect();
    if !missing.is_empty() {
        return Err(format!("bindings without a compiler source {missing:x?}"));
    }
    Ok(())
}

#[test]
fn the_25_pinned_title_shaders_translate_and_validate_through_the_pc_abi() {
    let Some(dir) = pin_dir() else {
        eprintln!("NOTICE: skipping the pinned title corpus: no {:016x}.dxbc in LARP_PC_PIN_DIR or the known corpus dirs", PIN[0]);
        return;
    };
    set_host_nvidia(true);
    set_host_nvidia_windows(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);
    let mut failures = Vec::new();
    for hash in PIN {
        let bytes = std::fs::read(dir.join(format!("{hash:016x}.dxbc"))).expect("pinned shader");
        assert_eq!(&blake3::hash(&bytes).as_bytes()[..8], &hash.to_be_bytes());
        if let Err(why) = check(&bytes, hash) {
            failures.push(format!("{hash:016x}: {why}"));
        }
    }
    eprintln!("pinned corpus: {} passed, {} failed", PIN.len() - failures.len(), failures.len());
    assert!(failures.is_empty(), "{failures:#?}");
}
