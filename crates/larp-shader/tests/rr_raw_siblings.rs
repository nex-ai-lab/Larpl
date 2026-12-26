use larp_shader::emit::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static LISTINGS: AtomicU64 = AtomicU64::new(0);

fn corpus(h: u64) -> Option<Vec<u8>> {
    let dir = std::env::var_os("LARP_CORPUS_DXBC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./fixtures/shader-db/corpus-full-26k"));
    if !dir.is_dir() {
        assert!(
            std::env::var("LARP_RR_RAW_REQUIRE").as_deref() != Ok("1")
                && std::env::var_os("LARP_CORPUS_DXBC_DIR").is_none(),
            "missing title corpus at {}",
            dir.display()
        );
        eprintln!("Skipping {h:016x} without the title corpus");
        return None;
    }
    let bytes = std::fs::read(dir.join(format!("{h:016x}.dxbc"))).unwrap();
    assert_eq!(&blake3::hash(&bytes).as_bytes()[..8], &h.to_be_bytes());
    Some(bytes)
}

fn setup() {
    set_host_nvidia(true);
    set_host_nvidia_windows(true);
    set_host_max_wave(32);
    set_host_native_16bit(true);
}

fn abi(a: &HostShader, b: &HostShader) -> Result<(), &'static str> {
    macro_rules! fields {
        ($($field:ident),*) => { $( if a.$field != b.$field { return Err(stringify!($field)); } )* };
    }
    fields!(
        stage,
        user_data,
        samplers,
        static_samplers,
        global_sampler_regs,
        root_cbvs,
        root_srvs,
        root_uavs,
        flat_tables,
        promo_cbvs,
        static_views,
        root_indexed_views,
        half_views,
        slot_views
    );
    Ok(())
}

const MASKS: [u16; 5] = [0x444, 0x244, 0x144, 0x744, 0x440];
const RESOLVE: u64 = 0x4031_c6c0_5fa7_ec48;

fn matrix(h: u64) {
    setup();
    let Some(bytes) = corpus(h) else { return };
    with_static_view_promo(true, || {
        let stock = translate(&bytes).unwrap();
        let key = rules_for(&bytes);
        let off = translate_rr_stripped(&bytes, RrRtBlend::Off).unwrap();
        assert_eq!(stock.dxil, off.dxil);
        assert_eq!(key, rules_for_rr_stripped(&bytes, RrRtBlend::Off));
        let mut variants = std::collections::BTreeSet::new();
        let mut keys = std::collections::BTreeSet::new();
        for keep in MASKS {
            let raw = RrRaw { keep };
            let candidate = translate_rr_raw(&bytes, raw).unwrap();
            let digest = rules_for_rr_raw(&bytes, raw);
            assert_eq!(abi(&stock, &candidate), Ok(()), "{h:016x} {keep:03x}");
            assert_eq!(stock.store_provenance, candidate.store_provenance);
            if h == RR_RAW[3] && matches!(keep, 0x244 | 0x144 | 0x744) {
                assert_eq!(candidate.constant_reads, [(0, 1032, 0x30c, 7)]);
            } else {
                assert_eq!(stock.constant_reads, candidate.constant_reads);
            }
            assert_ne!(digest, key);
            assert_ne!(candidate.dxil, stock.dxil);
            keys.insert(digest);
            variants.insert(*blake3::hash(&candidate.dxil).as_bytes());
        }
        let count = if h == RR_RAW[3] { MASKS.len() } else { 1 };
        assert_eq!(variants.len(), count);
        assert_eq!(keys.len(), count);
        assert_eq!(rules_for(&bytes), key);
        assert_eq!(translate(&bytes).unwrap().dxil, stock.dxil);
    });
}

#[test]
fn rr_raw_opaque() {
    matrix(RR_RAW[0]);
}
#[test]
fn rr_raw_water() {
    matrix(RR_RAW[1]);
}
#[test]
fn rr_raw_water_ssr() {
    matrix(RR_RAW[2]);
}
#[test]
fn rr_raw_cull() {
    matrix(RR_RAW[3]);
}
#[test]
fn rr_raw_material_masks() {
    matrix(RR_RAW[4]);
}

#[test]
fn rr_raw_water_table_feeds_only_the_ray_pair() {
    use larp_shader::ir::{self, Reg};
    for (h, image, scale, convert, mask, extra, pair) in [
        (RR_RAW[1], 0x2c8, 0x404, 0x414, 0x470, 0x484, [0x6e8, 0x6ec]),
        (RR_RAW[2], 0x3a4, 0x3e8, 0x400, 0x40c, 0x510, [0x818, 0x81c]),
    ] {
        let Some(bytes) = corpus(h) else { return };
        let c = larp_shader::Container::parse(&bytes).unwrap();
        let native =
            larp_shader::native_programs(c.part(larp_shader::FourCC::DXIL).unwrap().data).unwrap();
        let p = &native[0];
        let ir = ir::build(&larp_shader::spill::patched_code(p), p.wave64, p.vgprs).unwrap();
        let insts = || ir.blocks.iter().flat_map(|b| &b.insts);
        let at = |pc| insts().find(|i| i.machine.offset == pc).unwrap();
        let input = |pc| {
            let value = at(pc)
                .reads
                .iter()
                .find(|(r, _)| matches!(r, Reg::V(_)))
                .unwrap();
            insts()
                .find(|i| i.writes.contains(value))
                .unwrap()
                .machine
                .offset
        };
        assert_eq!(at(image).name(), "image_sample_lz");
        assert_eq!(at(mask).name(), "v_and_b32");
        assert_eq!(at(extra).name(), "v_cvt_f32_ubyte0");
        assert_eq!(
            [extra, mask, convert, scale].map(input),
            [mask, convert, scale, image]
        );
        let table: Vec<_> = insts()
            .filter(|i| matches!(i.name(), "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1"))
            .map(|i| i.machine.offset)
            .filter(|&pc| at(input(pc)).name() == "buffer_load_format_x")
            .collect();
        assert_eq!(table, pair);
    }
}

#[test]
fn rr_raw_opaque_ssr_and_alpha_ray_pair_sites() {
    use larp_shader::gfx10::Fields;
    use larp_shader::ir::{self, Reg};

    struct Sites {
        hash: u64,
        constants: usize,
        frame: (usize, u8, usize, &'static str),
        lobe_bias: usize,
        table_descriptor: usize,
        table_fetch: usize,
        attempt: (usize, u8),
        byte_pair: [usize; 2],
    }

    let cases = [
        Sites {
            hash: 0x7168_dd78_1ca7_efb9,
            constants: 0x1928,
            frame: (0x0370, 64, 0x1a3c, "s_buffer_load_dwordx4"),
            lobe_bias: 0x19bc,
            table_descriptor: 0x19f0,
            table_fetch: 0x1ae8,
            attempt: (0x1ac8, 29),
            byte_pair: [0x1af8, 0x1af4],
        },
        Sites {
            hash: 0xd2b1_69b8_2f67_ec5b,
            constants: 0x0038,
            frame: (0x0890, 8, 0x0944, "s_buffer_load_dword"),
            lobe_bias: 0x0898,
            table_descriptor: 0x08b8,
            table_fetch: 0x09e4,
            attempt: (0x09c8, 61),
            byte_pair: [0x09f0, 0x09f4],
        },
    ];

    for sites in cases {
        let Some(bytes) = corpus(sites.hash) else { return };
        let container = larp_shader::Container::parse(&bytes).unwrap();
        let native = larp_shader::native_programs(container.part(larp_shader::FourCC::DXIL).unwrap().data).unwrap();
        let program = &native[0];
        let ir = ir::build(&larp_shader::spill::patched_code(program), program.wave64, program.vgprs).unwrap();
        let insts = || ir.blocks.iter().flat_map(|block| &block.insts);
        let at = |pc| insts().find(|inst| inst.machine.offset == pc).unwrap();
        let check_load = |pc, opcode, byte| {
            let inst = at(pc);
            assert_eq!(inst.name(), opcode, "{:016x} +{pc:#x}", sites.hash);
            assert!(matches!(inst.fields, Fields::Smem { offset, .. } if offset == byte));
        };
        let (frame_load, frame_reg, frame_use, frame_opcode) = sites.frame;
        check_load(frame_load, frame_opcode, 0x180);
        let frame = Reg::S(frame_reg);
        assert_eq!(at(frame_load).write(frame).unwrap(), at(frame_use).read(frame).unwrap());

        check_load(sites.constants, "s_load_dwordx4", 0x1020);
        check_load(sites.lobe_bias, "s_buffer_load_dword", 0x1f0);
        check_load(sites.table_descriptor, "s_load_dwordx4", 0x5a0);
        let table = at(sites.table_fetch);
        assert_eq!(table.name(), "buffer_load_format_x");
        let (attempt_use, attempt_reg) = sites.attempt;
        assert_eq!(at(attempt_use).name(), "v_subrev_nc_u32");
        assert!(at(attempt_use).read(Reg::S(attempt_reg)).is_some());

        let mut conversions = insts()
            .filter(|inst| matches!(inst.name(), "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1"))
            .filter(|inst| inst.reads.iter().any(|arg| table.writes.contains(arg)))
            .map(|inst| (inst.name(), inst.machine.offset))
            .collect::<Vec<_>>();
        conversions.sort_unstable();
        assert_eq!(conversions, [
            ("v_cvt_f32_ubyte0", sites.byte_pair[0]),
            ("v_cvt_f32_ubyte1", sites.byte_pair[1]),
        ]);
    }
}

#[test]
fn rr_hashed_native_pc_variants_keep_the_title_path_behind_the_rr_word() {
    use larp_shader::RootType;
    use larp_shader_abi::emit::rr::{
        RR_GLASS_GATE_SLOT, RR_RAW_ALPHA, RR_RAW_MATERIAL, RR_RAW_OPAQUE, RR_RAW_OPAQUE_SSR,
        RR_RAW_WATER, RR_RAW_WATER_SSR, RR_REFLECTION_GATE_SLOT, RR_WATER_GATE_SLOT,
    };
    use larp_shader_abi::emit::sites::sun_shadows_abi::{USER_SUN_RR, USER_SUN_SEED};

    setup();
    for (hash, gate_slot, ray) in [
        (RR_RAW_OPAQUE_SSR, RR_REFLECTION_GATE_SLOT, true),
        (RR_RAW_OPAQUE, RR_REFLECTION_GATE_SLOT, true),
        (RR_RAW_ALPHA, RR_GLASS_GATE_SLOT, true),
        (RR_RAW_WATER, RR_WATER_GATE_SLOT, true),
        (RR_RAW_WATER_SSR, RR_WATER_GATE_SLOT, true),
        (RR_RAW_MATERIAL, RR_REFLECTION_GATE_SLOT, false),
    ] {
        let Some(bytes) = corpus(hash) else { return };
        let stock = translate_pc(&bytes).unwrap();
        let hashed = translate_pc_rr_raw(&bytes, RrRaw::HASHED, None).unwrap();
        verify_pc_dxil_bindings(&hashed.dxil).unwrap();
        assert_eq!(stock.root_blob_sha256, hashed.root_blob_sha256);
        assert_eq!(stock.source_bindings, hashed.source_bindings);
        let gate = |plan: &PcTranslatePlan, root, slot| plan.pass_cbv_words.iter()
            .filter(|word| word.root == RootType::Other(root) && word.slot == slot).count();
        for slot in [RR_REFLECTION_GATE_SLOT, RR_GLASS_GATE_SLOT, RR_WATER_GATE_SLOT] {
            assert_eq!(gate(&stock, USER_SUN_RR, slot), 0);
            assert_eq!(gate(&hashed, USER_SUN_RR, slot), usize::from(slot == gate_slot));
        }
        assert_eq!(gate(&hashed, USER_SUN_SEED, 0), usize::from(ray));
        assert_ne!(stock.dxil, hashed.dxil);
    }
}

#[test]
fn rr_raw_resolve_stays_stock_and_new_word_fails_abi() {
    setup();
    let Some(bytes) = corpus(RESOLVE) else { return };
    let stock = translate(&bytes).unwrap();
    let mut candidate = translate_rr_raw(&bytes, RrRaw::default()).unwrap();
    assert_eq!(candidate.dxil, stock.dxil);
    assert_eq!(
        rules_for_rr_raw(&bytes, RrRaw::default()),
        rules_for(&bytes)
    );
    assert_eq!(abi(&stock, &candidate), Ok(()));
    let mut word = *candidate.user_data.last().unwrap();
    word.index += 1;
    word.sparse += 1;
    word.root = larp_shader::native::RootType::Other(0x10d);
    candidate.user_data.push(word);
    assert_eq!(abi(&stock, &candidate), Err("user_data"));
}

fn disassemble(out: &HostShader, h: u64) -> Option<String> {
    disassemble_dxil(&out.dxil, h)
}

fn disassemble_dxil(dxil: &[u8], h: u64) -> Option<String> {
    let dxc = std::env::var_os("DXC").unwrap_or_else(|| "dxc".into());
    let unique = LISTINGS.fetch_add(1, Ordering::Relaxed);
    let file =
        std::env::temp_dir().join(format!("raw-{}-{h:016x}-{unique}.dxil", std::process::id()));
    std::fs::write(&file, dxil).unwrap();
    let result = std::process::Command::new(dxc)
        .arg("-dumpbin")
        .arg(&file)
        .output();
    std::fs::remove_file(file).unwrap();
    let result = match result {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            assert!(
                std::env::var("LARP_RR_RAW_REQUIRE").as_deref() != Ok("1")
                    && std::env::var_os("DXC").is_none(),
                "missing DXC for {h:016x}"
            );
            eprintln!("Skipping emitted DXIL inspection without DXC");
            return None;
        }
        other => other.unwrap(),
    };
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    Some(String::from_utf8(result.stdout).unwrap())
}

fn pcg_azimuth(defs: &Definitions<'_>, z: &str) -> bool {
    let pair = |name: &str, op: &str| defs.get(name)?.strip_prefix(op)?.split_once(", ");
    let unmix = |word: &str| {
        let (sum, shifted) = pair(word, "xor i32 ")?;
        (pair(shifted, "lshr i32 ")? == (sum, "16")).then_some(sum)
    };
    let check = |op: &str| {
        let (_, angle) = op.split_once("@dx.op.unary.f32(i32 29, float ")?;
        let mut name = angle.split(')').next()?;
        for _ in 0..3 {
            let Some((a, b)) = pair(name, "fmul fast float ") else {
                break;
            };
            name = if a.starts_with('%') { a } else { b };
        }
        let scaled = defs
            .get(name)?
            .strip_prefix("fadd fast float 5.000000e-01, ")?;
        let converted = defs
            .get(scaled)?
            .split_once("(i32 46, float ")?
            .1
            .split_once(", float 0x3EF0000000000000, float -5.000000e-01)")?
            .0;
        let bits = defs
            .get(converted)?
            .strip_prefix("uitofp i32 ")?
            .strip_suffix(" to float")?;
        let (v1, "8") = pair(bits, "lshr i32 ")? else {
            return None;
        };
        let (y, zx) = pair(v1, "add i32 ")?;
        let (z2, v0) = pair(zx, "mul i32 ")?;
        let (x, yz) = pair(v0, "add i32 ")?;
        let (first_z, xy) = pair(unmix(z2)?, "add i32 ")?;
        Some(
            first_z == z
                && pair(yz, "mul i32 ")? == (y, z2)
                && pair(xy, "mul i32 ")? == (unmix(x)?, unmix(y)?),
        )
    };
    defs.values().any(|op| check(op) == Some(true))
}

fn adaptive_tag(ll: &str) -> bool {
    let defs: Definitions<'_> = ll
        .lines()
        .filter_map(|s| s.trim().split_once(" = "))
        .collect();
    let pair = |name: &str, op: &str| defs.get(name)?.strip_prefix(op)?.split_once(", ");
    let check = |store: &str| {
        let value = store.split(", float ").nth(1)?;
        let word = defs
            .get(value)?
            .strip_prefix("bitcast i32 ")?
            .strip_suffix(" to float")?;
        let (active, rest) = defs
            .get(word)?
            .strip_prefix("select i1 ")?
            .split_once(", i32 ")?;
        let (tagged, original) = rest.split_once(", i32 ")?;
        let (base, shifted) = pair(tagged, "or i32 ")?;
        Some(
            pair(base, "and i32 ")? == (original, "-50331649")
                && pair(shifted, "shl i32 ")?.1 == "24"
                && pair(active, "icmp ugt i32 ")?.1 == "4",
        )
    };
    ll.lines()
        .filter(|s| s.contains("call void @dx.op.textureStore.f32("))
        .any(|s| check(s) == Some(true))
}

fn frame_seed(ll: &str) -> bool {
    let defs: std::collections::BTreeMap<_, _> = ll
        .lines()
        .filter_map(|line| line.trim().split_once(" = "))
        .collect();
    let at = |name: &str, op: &str| defs.get(name)?.strip_prefix(op);
    let load = |value: &str| {
        let cast = at(value, "bitcast float ")?.strip_suffix(" to i32")?;
        let extract = at(cast, "extractvalue %dx.types.ResRet.f32 ")?.strip_suffix(", 0")?;
        let read = at(
            extract,
            "call %dx.types.ResRet.f32 @dx.op.rawBufferLoad.f32(",
        )?;
        let (handle, rest) = read.split_once(", i32 ")?;
        let addr = rest.split(',').next()?;
        let (base, byte) = at(addr, "add i32 ")?.split_once(", ")?;
        Some((handle, base, byte))
    };
    defs.iter().any(|(&z, op)| {
        let Some(product) = op
            .strip_prefix("add i32 ")
            .and_then(|s| s.strip_suffix(", 1013904223"))
        else {
            return false;
        };
        let Some(seed) = defs
            .get(product)
            .and_then(|op| op.strip_prefix("mul i32 "))
            .and_then(|s| s.strip_suffix(", 1664525"))
        else {
            return false;
        };
        let Some((render, shift)) = at(seed, "xor i32 ").and_then(|s| s.split_once(", ")) else {
            return false;
        };
        let Some(frame) = at(shift, "shl i32 ").and_then(|s| s.strip_suffix(", 16")) else {
            return false;
        };
        matches!((load(render),load(frame)), (Some((a,x,"776")),Some((b,y,"384"))) if a==b && x==y)
            && pcg_azimuth(&defs, z)
    })
}

#[test]
fn rr_raw_pcg_uses_both_frame_words() {
    setup();
    with_static_view_promo(true, || {
        for &h in &RR_RAW[..3] {
            let Some(bytes) = corpus(h) else { return };
            let out = translate_rr_raw(&bytes, RrRaw::default()).unwrap();
            let Some(ll) = disassemble(&out, h) else {
                return;
            };
            assert!(frame_seed(&ll), "PCG seed or channel order for {h:016x}");
            assert!(!frame_seed(&ll.replace(", 776", ", 384")));
            assert!(!frame_seed(&ll.replace("shl i32", "lshr i32")));
            assert!(!frame_seed(&ll.replace("1013904223", "1013904224")));
            assert!(!frame_seed(&ll.replace("1664525", "1664526")));
        }
    });
}

#[test]
fn rr_raw_cull_immediates() {
    setup();
    let h = RR_RAW[3];
    let Some(bytes) = corpus(h) else { return };
    for keep in MASKS.into_iter().chain([0x544, 0x644]) {
        let out = translate_rr_raw(&bytes, RrRaw { keep }).unwrap();
        let Some(ll) = disassemble(&out, h) else {
            return;
        };
        assert_eq!(
            adaptive_tag(&ll),
            matches!(keep, 0x544 | 0x644 | 0x744),
            "adaptive tag for {keep:03x}"
        );
        if keep == 0x744 {
            assert!(!adaptive_tag(&ll.replace("-50331649", "-50331648")));
            assert!(!adaptive_tag(
                &ll.replace(", 24\n", ", 23\n").replace(", 24\r", ", 23\r")
            ));
        }
        for mask in MASKS.into_iter().chain([0x544, 0x644]) {
            assert_eq!(ll.contains(&format!("lshr i32 {mask}, %")), mask == keep);
        }
    }
}

fn lds_shape(ll: &str) -> [usize; 4] {
    let lds = |l: &&&str| l.contains("addrspace(3)") && !l.contains("getelementptr");
    let lines: Vec<&str> = ll.lines().collect();
    [
        lines
            .iter()
            .filter(lds)
            .filter(|l| l.contains(" = load "))
            .count(),
        lines
            .iter()
            .filter(lds)
            .filter(|l| l.trim_start().starts_with("store "))
            .count(),
        lines
            .iter()
            .filter(lds)
            .filter(|l| l.contains("atomicrmw ") || l.contains("cmpxchg "))
            .count(),
        lines
            .iter()
            .filter(|l| l.contains("@dx.op.barrier(i32 80"))
            .count(),
    ]
}

#[test]
fn rr_raw_cull_keeps_the_stock_guarded_lds() {
    setup();
    let h = RR_RAW[3];
    let Some(bytes) = corpus(h) else { return };
    let Some(stock) = disassemble(&translate(&bytes).unwrap(), h) else {
        return;
    };
    let shape = lds_shape(&stock);
    assert!(shape[0] > 0 && shape[1] > 0 && shape[3] > 0, "{shape:?}");
    for keep in MASKS {
        let out = translate_rr_raw(&bytes, RrRaw { keep }).unwrap();
        let Some(ll) = disassemble(&out, h) else {
            return;
        };
        assert_eq!(lds_shape(&ll), shape, "{keep:03x}");
    }
}

#[test]
fn rr_raw_lane_pairs_keeps_space4_and_removes_eight_dithers() {
    setup();
    if shader_opt() != 0 {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .env("LARP_SHADER_OPT", "0")
            .args([
                "--exact",
                "rr_raw_lane_pairs_keeps_space4_and_removes_eight_dithers",
            ])
            .output()
            .unwrap();
        assert!(
            child.status.success(),
            "{}{}",
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr)
        );
        assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
        return;
    }
    let h = RR_RAW[4];
    let Some(bytes) = corpus(h) else { return };
    with_static_view_promo(true, || {
        let stock = translate(&bytes).unwrap();
        let raw = translate_rr_raw(&bytes, RrRaw::default()).unwrap();
        assert!(raw.static_views.len() >= 12);
        let Some(before) = disassemble(&stock, h) else {
            return;
        };
        let after = disassemble(&raw, h).unwrap();
        let compares = |ll: &str| {
            ll.lines()
                .filter(|l| l.contains("fcmp oge float") && l.ends_with(", 1.000000e+00"))
                .count()
        };
        assert_eq!(compares(&after), compares(&before) + 8);
    });
}

type Definitions<'a> = std::collections::BTreeMap<&'a str, &'a str>;

fn packed_paths<'a>(
    defs: &Definitions<'a>,
    value: &'a str,
    path: &str,
    found: &mut std::collections::BTreeSet<(String, &'a str)>,
    depth: u8,
) {
    if depth == 0 {
        return;
    }
    if matches!(value, "-1" | "0xFFFFFFFFE0000000") {
        found.insert((path.to_owned(), "-1"));
        return;
    }
    let Some(op) = defs.get(value) else { return };
    if op.starts_with("or i32 ") {
        found.insert((path.to_owned(), value));
    } else if let Some(x) = op
        .strip_prefix("bitcast i32 ")
        .and_then(|s| s.strip_suffix(" to float"))
    {
        packed_paths(defs, x, path, found, depth - 1);
    } else if let Some(args) = op.strip_prefix("select i1 ") {
        let mut args = args.split(", ");
        let pred = args.next().unwrap();
        for (arm, arg) in args.enumerate() {
            if let Some((_, x)) = arg.split_once(' ') {
                packed_paths(defs, x, &format!("{path}/{pred}:{arm}"), found, depth - 1);
            }
        }
    } else if op.starts_with("phi i32 ") || op.starts_with("phi float ") {
        for edge in op.split("[ ").skip(1) {
            let (x, label) = edge.split_once(", ").unwrap();
            let label = label.split_whitespace().next().unwrap();
            packed_paths(defs, x, &format!("{path}/{label}"), found, depth - 1);
        }
    }
}

fn packed_stores(ll: &str) -> Vec<(usize, bool)> {
    let defs: Definitions<'_> = ll
        .lines()
        .filter_map(|line| line.trim().split_once(" = "))
        .collect();
    ll.lines()
        .filter(|l| l.contains("call void @dx.op.textureStore."))
        .enumerate()
        .filter_map(|(index, line)| {
            let mut channels = line.split(", ").skip(5).take(4).map(|channel| {
                let mut paths = std::collections::BTreeSet::new();
                let (_, value) = channel.split_once(' ').unwrap();
                packed_paths(&defs, value, "", &mut paths, 12);
                paths
            });
            let mut common = channels.next().unwrap();
            for other in channels {
                common.retain(|a| other.contains(a));
            }
            common.first().map(|(_, v)| (index, *v == "-1"))
        })
        .collect()
}

#[test]
fn rr_raw_packed_words_reach_stores_bitwise() {
    setup();
    let sites: &[(u64, &[(usize, usize, bool)])] = &[
        (
            RR_RAW[0],
            &[(0, 0x1eb0, false), (1, 0x20d0, false), (5, 0x2424, true)],
        ),
        (RR_RAW[1], &[(0, 0xaa0, false), (1, 0xd70, true)]),
        (RR_RAW[2], &[(0, 0x15a4, false), (1, 0x187c, true)]),
        (RR_RAW[3], &[(0, 0xba8, false)]),
        (RR_RAW[4], &[(5, 0x2e9c, false), (8, 0x3fe8, false)]),
        (RESOLVE, &[(0, 0x1fec, false), (1, 0x205c, false)]),
        (0x6338_1c32_50b2_87fa, &[]),
    ];
    with_static_view_promo(true, || {
        for &(h, expected) in sites {
            let Some(bytes) = corpus(h) else { return };
            let c = larp_shader::Container::parse(&bytes).unwrap();
            let native =
                larp_shader::native_programs(c.part(larp_shader::FourCC::DXIL).unwrap().data)
                    .unwrap();
            let stores: Vec<_> = larp_shader::gfx10::decode(&larp_shader::spill::patched_code(&native[0]))
                .unwrap()
                .into_iter()
                .filter(|i| i.text(true).starts_with("image_store "))
                .map(|i| i.offset)
                .collect();
            for &(ordinal, offset, _) in expected {
                assert_eq!(stores[ordinal], offset, "{h:016x}");
            }
            let out = translate_rr_raw(&bytes, RrRaw::default()).unwrap();
            let Some(ll) = disassemble(&out, h) else {
                return;
            };
            let actual = packed_stores(&ll);
            let required = expected
                .iter()
                .map(|&(i, _, ones)| (i, ones))
                .collect::<Vec<_>>();
            assert_eq!(actual, required, "{h:016x} {expected:x?}");
            if !required.is_empty() {
                let converted = ll.replace("bitcast i32 ", "uitofp i32 ");
                assert_ne!(packed_stores(&converted), required, "{h:016x}");
            }
        }
    });
}


#[test]
fn distant_current_bypasses_history_and_keeps_the_stock_packing() {
    setup();
    for h in [0xa1b2_0bc4_7e3c_9597, 0xe8c9_6235_8d86_2e3f] {
        let Some(bytes) = corpus(h) else { return };
        let stock = translate_pc(&bytes).unwrap();
        let extracted = extract_pc_program(&bytes, 0x0003_0000).unwrap();
        let unpatched = link_pc_pass(extracted.family, 0x0003_0000, &[&extracted]).unwrap();
        let layout = distant_shadow::layout(&bytes, 0x0003_0000).unwrap();
        let ids = |layout: &larp_shader_abi::pc::PcPassLayout| -> std::collections::BTreeSet<u32> {
            layout.bindings.iter().map(|binding| binding.key.semantic_id).collect()
        };
        assert!(ids(&layout).is_subset(&ids(&unpatched)), "{h:016x}");
        assert!(ids(&layout).len() < ids(&unpatched).len(), "{h:016x}");
        let current = distant_shadow::translate(&bytes, &layout).unwrap();
        assert_ne!(current.dxil, stock.dxil, "{h:016x}");
        assert_eq!(current.store_provenance, stock.store_provenance, "{h:016x}");
        assert_eq!(stock.dxil, translate_pc(&bytes).unwrap().dxil, "{h:016x}");
        let Some(before) = disassemble_dxil(&stock.dxil, h) else { continue };
        let after = disassemble_dxil(&current.dxil, h).unwrap();
        let gather = |listing: &str| listing.lines().filter(|l| l.contains("call") && l.contains("textureGather")).count();
        assert!(gather(&before) >= 2, "{h:016x}");
        assert_eq!(gather(&after), gather(&before) - 2, "{h:016x}");
        assert!(after.lines().any(|line| line.contains("Sqrt(value)")), "{h:016x}");
    }
}
