//! Optional integration coverage for locally captured shader containers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use larp_shader::emit::{self, sites};
use larp_shader::{Container, FourCC};

static HOST_PROFILE: Mutex<()> = Mutex::new(());

fn check(validator: &Path, compiler: &Path, output: &Path, raw: &[u8], hash: u64, native: bool) -> Result<(), String> {
    let shader = emit::translate(raw).map_err(|e| format!("translation: {e}"))?;
    if !shader.root_srvs.iter().copied().any(sites::is_rtas_slot) {
        return Err("translation kept its software traversal".into());
    }
    if sites::heap_views(hash) && !shader.root_srvs.contains(&emit::SLOT_SHIFTS) {
        return Err("heap traversal lacks the structure-marker table".into());
    }
    let pool = shader.root_uavs.contains(&254);
    let instances = shader.root_uavs.iter().any(|&u| (248..252).contains(&u));
    let parsed = Container::parse(&shader.dxil).map_err(|e| e.to_string())?;
    let dxil = parsed.part(FourCC::DXIL).unwrap().data;
    let minor = dxil[0] & 15;
    let psv = parsed.part(FourCC::PSV0).unwrap().data;
    if minor == 10 {
        if !native || pool || instances || psv[0] != 60 {
            return Err("unexpected SM 6.10 feature or binding layout".into());
        }
    } else if minor != 6 || psv[0] != 48 || pool != instances || (native && pool) {
        return Err("unexpected SM 6.6 feature or binding layout".into());
    }
    let path = output.join(format!("{hash:016x}-{minor}.dxil"));
    std::fs::write(&path, shader.dxil).map_err(|e| e.to_string())?;
    let validated = Command::new(validator).arg("-o").arg(path.with_extension("validated.dxil")).arg(&path).output().map_err(|e| e.to_string())?;
    if !validated.status.success() {
        return Err(format!("DXIL validator: {}{}", String::from_utf8_lossy(&validated.stdout), String::from_utf8_lossy(&validated.stderr)));
    }
    let dump = Command::new(compiler).arg("-dumpbin").arg(&path).output().map_err(|e| e.to_string())?;
    let asm = String::from_utf8_lossy(&dump.stdout);
    if !dump.status.success() || !asm.contains("@dx.op.rayQuery_Abort(i32 181,")
        || !(asm.contains(", 4095") || asm.contains(", 4094"))
    {
        return Err("compiled traversal lacks the candidate cap or Abort".into());
    }
    if asm.contains("@dx.op.rayQuery_CommittedTriangleObjectPosition.f32(i32 320,") != (minor == 10) {
        return Err("triangle-position intrinsic does not match the shader model".into());
    }
    Ok(())
}

fn records(mut tail: &[u8]) -> impl Iterator<Item = (u64, &[u8])> {
    tail = &tail[8..];
    std::iter::from_fn(move || {
        let (length, body) = tail.split_at_checked(4)?;
        let length = u32::from_le_bytes(length.try_into().unwrap()) as usize;
        let (raw, remaining) = body.split_at_checked(length)?;
        tail = remaining;
        let hash = u64::from_be_bytes(blake3::hash(raw).as_bytes()[..8].try_into().unwrap());
        Some((hash, raw))
    })
}

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).expect(key))
}

fn profile(native: bool) {
    sites::set_host_rt(true, native, false);
    emit::set_host_max_wave(32);
    emit::set_view_heap_limit(2097151);
    emit::set_view_title_limit(2080768);
}

#[test]
#[ignore = "requires a local capture and DXIL validator"]
fn lane_owned_descriptor_uses_hardware_rayquery() {
    const PROGRAM: u64 = 0xcaf9_6a32_2914_5fa6;
    let catalog = std::fs::read(env_path("LARP_RT_TEST_CATALOG")).unwrap();
    let (_, raw) = records(&catalog).find(|(hash, _)| *hash == PROGRAM).expect("capture contains caf96a3229145fa6");
    let out = env_path("LARP_RT_TEST_OUT");
    let dxc = env_path("DXC");
    let dxv = env_path("LARP_RT_TEST_DXV");
    std::fs::create_dir_all(&out).unwrap();
    let _profile = HOST_PROFILE.lock().unwrap_or_else(|e| e.into_inner());
    for native in [false, true] {
        profile(native);
        check(&dxv, &dxc, &out, raw, PROGRAM, native).unwrap();
    }
}

/// Set LARP_RT_TEST_CATALOG to a captured shader catalog, LARP_RT_TEST_OUT to an
/// output directory, DXC to the SM 6.10 compiler, and LARP_RT_TEST_DXV to its validator.
#[test]
#[ignore = "requires a local capture and DXIL validator"]
fn validates_translated_rayquery_catalog() {
    let catalogs: Vec<_> = std::env::split_paths(&env_path("LARP_RT_TEST_CATALOG"))
        .map(|p| std::fs::read(p).unwrap()).collect();
    let out = env_path("LARP_RT_TEST_OUT");
    let dxc = env_path("DXC");
    let dxv = env_path("LARP_RT_TEST_DXV");
    let native = std::env::var_os("LARP_RT_TEST_SM610").is_some_and(|v| v == "1");
    std::fs::create_dir_all(&out).unwrap();

    let only = std::env::var("LARP_RT_TEST_ONLY").unwrap_or_default();
    let expected: BTreeSet<_> = (0..sites::PROGRAMS).filter_map(sites::program_hash)
        .filter(|h| only.is_empty() || only.split(',').any(|prefix| format!("{h:016x}").starts_with(prefix)))
        .collect();
    let cases: BTreeMap<_, _> = catalogs.iter().flat_map(|data| records(data))
        .filter(|(hash, _)| expected.contains(hash)).collect();
    let missing: Vec<_> = expected.iter().filter(|h| !cases.contains_key(h))
        .map(|h| format!("{h:016x}")).collect();
    eprintln!("Matched {}/{} listed programs. Missing: {}", cases.len(), expected.len(), missing.join(", "));
    assert!(!cases.is_empty(), "no listed programs in the catalog");
    if std::env::var_os("LARP_RT_TEST_INVENTORY").is_some() {
        return;
    }

    let _profile = HOST_PROFILE.lock().unwrap_or_else(|e| e.into_inner());
    profile(native);
    let cases: Vec<_> = cases.into_iter().collect();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let failures = std::thread::scope(|scope| {
        let handles: Vec<_> = cases.chunks(cases.len().div_ceil(workers)).map(|chunk| {
            let (dxv, dxc, out) = (&dxv, &dxc, &out);
            scope.spawn(move || {
                let mut failures = Vec::new();
                for &(hash, raw) in chunk {
                    match check(dxv, dxc, out, raw, hash, native) {
                        Ok(()) => eprintln!("{hash:016x} validated"),
                        Err(e) => failures.push(format!("{hash:016x}: {e}")),
                    }
                }
                failures
            })
        }).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect::<Vec<_>>()
    });
    eprintln!("Validated {}/{} listed programs found in the catalogs.", cases.len() - failures.len(), cases.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
