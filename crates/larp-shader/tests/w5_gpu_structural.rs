//! Verification of default-OFF structural translator passes (`W5-RAYQUERY-DEAD-LDS` and `W5-T253-BYPASS`).

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit;
use larp_shader::{Container, DxilProgram, FourCC};

static TEMP_FILES: AtomicUsize = AtomicUsize::new(0);

fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn find_tool(name: &str) -> Option<PathBuf> {
    if let Some(tools) = std::env::var_os("LARP_TOOLS") {
        let base = PathBuf::from(tools);
        for sub in [
            base.join("dxc/bin").join(name),
            base.join("bin").join(name),
            base.join("ubuntu/usr/lib/llvm-21/bin").join(name),
            base.join("ubuntu/usr/bin").join(name),
        ] {
            if sub.is_file() {
                return Some(sub);
            }
        }
    }
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|p| p.join(name))
            .find(|p| p.is_file())
    })
}

fn validate_with_dxv(dxil_container: &[u8], label: &str) {
    let c = Container::parse(dxil_container).unwrap_or_else(|e| panic!("{label}: bad DXBC: {e}"));
    let dxil = c
        .part(FourCC::DXIL)
        .unwrap_or_else(|| panic!("{label}: missing DXIL"));
    let prog = DxilProgram::parse(dxil.data).unwrap_or_else(|e| panic!("{label}: bad DXIL: {e}"));
    assert!(prog.bitcode.len() > 4, "{label}: empty bitcode");

    let Some(dxv) = find_tool("dxv") else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!(
        "larp-w5-dxv-{}-{}-{}.dxil",
        std::process::id(),
        blake3_hex(dxil_container)[..12].to_owned(),
        TEMP_FILES.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, dxil_container).unwrap();
    let out = Command::new(dxv).arg(&tmp).output().unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "{label}: dxv failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn disassemble_bitcode_ll(dxil_container: &[u8]) -> Option<String> {
    let dxc = find_tool("dxc")?;
    let tmp_dxil = std::env::temp_dir().join(format!(
        "larp-w5-dump-{}-{}-{}.dxil",
        std::process::id(),
        blake3_hex(dxil_container)[..12].to_owned(),
        TEMP_FILES.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp_dxil, dxil_container).ok()?;
    let mut cmd = Command::new(&dxc);
    if let Some(lib_dir) = dxc.parent().and_then(|p| p.parent()).map(|p| p.join("lib"))
        && lib_dir.is_dir()
    {
        cmd.env("LD_LIBRARY_PATH", lib_dir);
    }
    let out = cmd.arg("-dumpbin").arg(&tmp_dxil).output().ok()?;
    let _ = std::fs::remove_file(&tmp_dxil);
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn w5_rayquery_dead_lds_sound_or_bounds_and_translated_containers() {
    let dead_cs = &include_bytes!("rayquery-dead-lds/dead_lds_cs.bin")[..];
    let dead_off = emit::with_write_only_lds_strip(false, || {
        emit::with_rayquery_dead_lds(false, || emit::translate(dead_cs).unwrap())
    });
    let dead_on = emit::with_rayquery_dead_lds(true, || emit::translate(dead_cs).unwrap());
    validate_with_dxv(&dead_off.dxil, "dead_lds_cs_off");
    validate_with_dxv(&dead_on.dxil, "dead_lds_cs_on");
    assert_ne!(dead_off.dxil, dead_on.dxil);
    if let (Some(ll_off), Some(ll_on)) = (
        disassemble_bitcode_ll(&dead_off.dxil),
        disassemble_bitcode_ll(&dead_on.dxil),
    ) {
        assert!(
            ll_off.contains("[512 x i32]"),
            "expected [512 x i32] in OFF:\n{ll_off}"
        );
        assert!(
            !ll_on.contains("addrspace(3)"),
            "expected 0 B LDS in ON:\n{ll_on}"
        );
    }

    let sparse_cs = &include_bytes!("rayquery-dead-lds/sparse_lds_cs.bin")[..];
    let sparse_off = emit::with_rayquery_dead_lds(false, || emit::translate(sparse_cs).unwrap());
    let sparse_on = emit::with_rayquery_dead_lds(true, || emit::translate(sparse_cs).unwrap());
    validate_with_dxv(&sparse_off.dxil, "sparse_lds_cs_off");
    validate_with_dxv(&sparse_on.dxil, "sparse_lds_cs_on");
    assert_ne!(sparse_off.dxil, sparse_on.dxil);
    if let Some(ll_on) = disassemble_bitcode_ll(&sparse_on.dxil) {
        assert!(
            ll_on.contains("@lds = external addrspace(3) global [1 x i32]"),
            "expected Case 2 compaction of @lds to [1 x i32]:\n{ll_on}"
        );
    }

    let bounded_cs = &include_bytes!("rayquery-dead-lds/bounded_or_lds_cs.bin")[..];
    let bounded_off = emit::with_rayquery_dead_lds(false, || emit::translate(bounded_cs).unwrap());
    let bounded_on = emit::with_rayquery_dead_lds(true, || emit::translate(bounded_cs).unwrap());
    validate_with_dxv(&bounded_off.dxil, "bounded_or_lds_cs_off");
    validate_with_dxv(&bounded_on.dxil, "bounded_or_lds_cs_on");
    assert_ne!(bounded_off.dxil, bounded_on.dxil);
    if cfg!(unix) {
        assert!(
            disassemble_bitcode_ll(&bounded_on.dxil).is_some(),
            "dxc -dumpbin available on Linux"
        );
    }
    if let Some(ll_on) = disassemble_bitcode_ll(&bounded_on.dxil) {
        assert!(
            ll_on.contains("@lds = external addrspace(3) global [4 x i32]"),
            "B2 regression: (min(x, 4) | 4) + 400 must compact @lds to [4 x i32] (404..=407), NOT [1 x i32]:\n{ll_on}"
        );
    }
}

#[test]
fn w5_rayquery_dead_lds_fixtures_cancel_the_lds_readback_with_the_stored_literal() {
    for (name, guest) in [
        (
            "sparse_lds_cs",
            &include_bytes!("rayquery-dead-lds/sparse_lds_cs.bin")[..],
        ),
        (
            "bounded_or_lds_cs",
            &include_bytes!("rayquery-dead-lds/bounded_or_lds_cs.bin")[..],
        ),
    ] {
        let container = Container::parse(guest).unwrap();
        let dxil = container.part(FourCC::DXIL).unwrap().data;
        let text: Vec<String> = larp_shader::native_programs(dxil)
            .unwrap()
            .iter()
            .flat_map(|p| larp_shader::gfx10::decode(&larp_shader::spill::patched_code(p)).unwrap())
            .map(|i| i.text(false))
            .collect();
        assert!(
            text.iter()
                .any(|t| t == "v_xor_b32 v5, lit(0x12345600), v5"),
            "{name} must xor its LDS readback with the stored literal:\n{text:#?}"
        );
        assert!(
            !text.iter().any(|t| t.contains("v255")),
            "{name} reads the never-written v255:\n{text:#?}"
        );
    }
}


#[test]
fn lds_nothing_reads_is_stripped_by_default_and_read_lds_is_left_whole() {
    assert!(emit::write_only_lds_strip_enabled());
    let kept = |bytes: &[u8]| emit::with_write_only_lds_strip(false, || emit::translate(bytes).unwrap()).dxil;
    let dead_cs = &include_bytes!("rayquery-dead-lds/dead_lds_cs.bin")[..];
    let stripped = emit::translate(dead_cs).unwrap().dxil;
    validate_with_dxv(&stripped, "dead_lds_cs_default");
    assert_ne!(stripped, kept(dead_cs));
    assert_eq!(stripped, emit::with_rayquery_dead_lds(true, || emit::translate(dead_cs).unwrap()).dxil);
    let ll = disassemble_bitcode_ll(&stripped).expect("dxc -dumpbin");
    assert!(!ll.contains("addrspace(3)"), "LDS nothing reads is still there:\n{ll}");
    let whole = disassemble_bitcode_ll(&kept(dead_cs)).expect("dxc -dumpbin");
    assert!(whole.contains("[512 x i32]"), "the strip's switch does not bring the LDS back:\n{whole}");
    for read in [
        &include_bytes!("rayquery-dead-lds/sparse_lds_cs.bin")[..],
        &include_bytes!("rayquery-dead-lds/bounded_or_lds_cs.bin")[..],
    ] {
        assert_eq!(emit::translate(read).unwrap().dxil, kept(read));
    }
}

#[test]
fn w5_stage_b2_defaults_opt_in_and_lds_preload_validates() {
    assert!(!emit::rayquery_dead_lds_enabled(), "Epoch 2 keeps W5-RAYQUERY-DEAD-LDS opt-in by default");
    assert!(!emit::w5_e2_lds_preload_enabled(), "Epoch 2 keeps W5-E2-LDS-PRELOAD opt-in by default");

    let dead_cs = &include_bytes!("rayquery-dead-lds/dead_lds_cs.bin")[..];
    let def = emit::translate(dead_cs).unwrap();
    let off = emit::with_rayquery_dead_lds(false, || emit::translate(dead_cs).unwrap());
    let on = emit::with_rayquery_dead_lds(true, || emit::translate(dead_cs).unwrap());
    assert_eq!(def.dxil, off.dxil, "default matches explicit rayquery_dead_lds=false");
    assert!(!on.dxil.is_empty(), "explicit rayquery_dead_lds=true still translates");

    let Some(root) = std::env::var_os("LARP_ORACLE_DIR").map(PathBuf::from) else { return };
    emit::set_host_max_wave(32);
    emit::set_view_heap_limit(999999);
    emit::set_view_title_limit(606782);
    for stem in ["wave64_sum", "lds_barrier", "native_fp16", "desc_waterfall"] {
        let path = root.join("shaders").join(format!("{stem}.bin"));
        if !path.is_file() { continue; }
        let guest = std::fs::read(&path).unwrap();
        let def = emit::translate(&guest).unwrap();
        let off = emit::with_w5_e2_lds_preload(false, || emit::translate(&guest).unwrap());
        let on = emit::with_w5_e2_lds_preload(true, || emit::translate(&guest).unwrap());
        assert_eq!(def.dxil, off.dxil, "{stem}: default matches w5_e2_lds_preload=false");
        validate_with_dxv(&off.dxil, &format!("{stem}_e2_off"));
        validate_with_dxv(&on.dxil, &format!("{stem}_e2_on"));
    }
}
