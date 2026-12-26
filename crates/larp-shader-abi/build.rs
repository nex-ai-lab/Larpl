use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[allow(dead_code)]
#[path = "../larp-shader/build_normalize.rs"]
mod normalize;
mod stock_parity;

const SOURCES: &[&str] = &[
    "abi/det.rs",
    "abi/dxbc.rs",
    "abi/dxil.rs",
    "abi/emit/container.rs",
    "abi/emit/hdr_join.rs",
    "abi/emit/layout.rs",
    "abi/emit/mod.rs",
    "abi/emit/no_live_quads.rs",
    "abi/emit/roots.rs",
    "abi/emit/rr.rs",
    "abi/emit/sampler.rs",
    "abi/emit/settings.rs",
    "abi/emit/sites.rs",
    "abi/emit/store_provenance.rs",
    "abi/file_rules.rs",
    "abi/lib.rs",
    "abi/native.rs",
    "abi/pack_alias.rs",
    "abi/resource.rs",
    "abi/spill.rs",
    "bvh.rs",
    "emit/bitcode.rs",
    "emit/bitcode/d2.rs",
    "emit/bitcode/d2/vote_lut.rs",
    "emit/bitcode/lds_preload.rs",
    "emit/bitcode/load_vec.rs",
    "emit/bitcode/opt.rs",
    "emit/bitcode/opt/blackwell_reg.rs",
    "emit/bitcode/opt/bounded_loops.rs",
    "emit/bitcode/opt/cbv_remat.rs",
    "emit/bitcode/opt/certain_loads.rs",
    "emit/bitcode/opt/finite_legacy_mul.rs",
    "emit/bitcode/opt/flm3.rs",
    "emit/bitcode/opt/flm_bounds.rs",
    "emit/bitcode/opt/gfx_flow.rs",
    "emit/bitcode/opt/guarded.rs",
    "emit/bitcode/opt/guarded_facts.rs",
    "emit/bitcode/opt/half_lanes.rs",
    "emit/bitcode/opt/hot4k.rs",
    "emit/bitcode/opt/lane_branches.rs",
    "emit/bitcode/opt/lds_init.rs",
    "emit/bitcode/opt/loop_guard_break.rs",
    "emit/bitcode/opt/mask_demand.rs",
    "emit/bitcode/opt/meet_barriers.rs",
    "emit/bitcode/opt/phi_forwarders.rs",
    "emit/bitcode/opt/pressure.rs",
    "emit/bitcode/opt/resolve_reads.rs",
    "emit/bitcode/opt/roll_twins.rs",
    "emit/bitcode/opt/retry.rs",
    "emit/bitcode/opt/sm120_picks.rs",
    "emit/bitcode/opt/trial.rs",
    "emit/bitcode/opt/use_recompute.rs",
    "emit/bitcode/opt/use_recompute/measured.rs",
    "emit/bitcode/opt/wavec_barriers.rs",
    "emit/bitcode/opt/bitcode_passes.rs",
    "emit/bitcode/pairs.rs",
    "emit/bitcode/pass.rs",
    "emit/bitcode/rect_vs.rs",
    "emit/bitcode/reuse.rs",
    "emit/bitcode/structural.rs",
    "emit/bitcode/uniform_analysis.rs",
    "emit/bitcode/uniformity.rs",
    "emit/bitcode/verify.rs",
    "emit/by_hash.rs",
    "emit/by_hash/tune_table.rs",
    "emit/const_fold.rs",
    "emit/container.rs",
    "emit/counted.rs",
    "emit/f16native.rs",
    "emit/halves.rs",
    "emit/interphigh.rs",
    "emit/lower.rs",
    "emit/lower/quad_perm.rs",
    "emit/made.rs",
    "emit/meshcounts.rs",
    "emit/meshexact.rs",
    "emit/mod.rs",
    "emit/pc_buffer_class.rs",
    "emit/pc_inline_pairs.rs",
    "emit/pc_layout.rs",
    "emit/pc_lower.rs",
    "emit/pc_root_blob.rs",
    "emit/pc_uniform.rs",
    "emit/rect.rs",
    "emit/shader.rs",
    "emit/threading.rs",
    "emit/tile_balance.rs",
    "emit/wave.rs",
    "gfx10/fields.rs",
    "gfx10/mod.rs",
    "gfx10/opcodes.rs",
    "gfx10/sp3.rs",
    "io.rs",
    "ir.rs",
    "lib.rs",
    "resource.rs",
    "spill.rs",
    "structure.rs",
    "tile_alloc.rs",
];

const SCOPED_SOURCES: &[&str] = &[
    "emit/distant_shadow.rs",
    "emit/by_hash/rr_raw.rs",
    "emit/lower/rr_raw.rs",
    "emit/hdr_join.rs",
    "emit/join.rs",
    "emit/alike.rs",
    "emit/bitcode/mesh_fold.rs",
    "emit/bitcode/opt/mesh_fold_v2.rs",
    "emit/exchanges.rs",
    "emit/intersect.rs",
    "emit/lower/perm.rs",
    "emit/own_bits.rs",
    "emit/rayquery.rs",
    "emit/sites.rs",
    "emit/sites/sun_shadows.rs",
    "emit/sun_alpha.rs",
    "emit/sun_rr.rs",
    "emit/window_rooms.rs",
    "emit/by_hash/gi_probes.rs",
    "emit/by_hash/gi_probe_activation.rs",
];

const DATA_SOURCES: &[&str] = &[
    "emit/bitcode/opt/blackwell_cliff_table.rs",
    "emit/join/hdr_join.ll",
    "emit/by_hash/alike.rs",
    "emit/by_hash/batched_lane_reads.rs",
    "emit/by_hash/bounded_scalar_reads.rs",
    "emit/by_hash/cascades_alpha_cb.rs",
    "emit/by_hash/chosen_samplers.rs",
    "emit/by_hash/code.rs",
    "emit/by_hash/counted_views.rs",
    "emit/by_hash/cube_arrays.rs",
    "emit/by_hash/defrag_scan.rs",
    "emit/by_hash/exchanged_adds.rs",
    "emit/by_hash/fog_tile_bounds.rs",
    "emit/by_hash/hair_shadows.rs",
    "emit/by_hash/half_wave_lds.rs",
    "emit/by_hash/idle_raw_loads.rs",
    "emit/by_hash/lds_bytes.rs",
    "emit/by_hash/loops_open.rs",
    "emit/by_hash/ordered_views.rs",
    "emit/by_hash/own_barriers.rs",
    "emit/by_hash/rounded_point_samples.rs",
    "abi/emit/rr/rt_opaque.rs",
    "emit/by_hash/rules.rs",
    "emit/by_hash/snapshot_lane_reads.rs",
    "emit/by_hash/sound_legacy_muls.rs",
    "emit/by_hash/stripped_gone.rs",
    "emit/by_hash/tiled_shadow_pairs.rs",
    "emit/by_hash/tune_table_entries.rs",
    "emit/by_hash/whole.rs",
    "emit/sites/table.rs",
    "emit/sites/table/002e93a6cc2aa355.rs",
    "emit/sites/table/02737aba304c298a.rs",
    "emit/sites/table/07c93bfb77fecebb.rs",
    "emit/sites/table/0873f80dd84a3c5c.rs",
    "emit/sites/table/08e50a381bf0a55d.rs",
    "emit/sites/table/0e64f14fae060d04.rs",
    "emit/sites/table/0f9382de73901605.rs",
    "emit/sites/table/0fa0a1fcb90a8d21.rs",
    "emit/sites/table/1250dc0656b3c091.rs",
    "emit/sites/table/17829ac71aab4e8d.rs",
    "emit/sites/table/221925bf9ed4e06e.rs",
    "emit/sites/table/22f3f0f74693bff9.rs",
    "emit/sites/table/306e8053bb5c7b83.rs",
    "emit/sites/table/32ed072b9f845048.rs",
    "emit/sites/table/3592426e3e9142d8.rs",
    "emit/sites/table/36f04a4ed0ad1d9b.rs",
    "emit/sites/table/381ef16494cc782d.rs",
    "emit/sites/table/3adb6fc86da11a5b.rs",
    "emit/sites/table/3d121c93c7f9a057.rs",
    "emit/sites/table/41d9434155880e8a.rs",
    "emit/sites/table/43ce3255529b200a.rs",
    "emit/sites/table/47c46db387f30d7e.rs",
    "emit/sites/table/4e816e1ef600ddcf.rs",
    "emit/sites/table/51ada146938b49a2.rs",
    "emit/sites/table/534b3645dd344ab2.rs",
    "emit/sites/table/559d9f0184e15fe3.rs",
    "emit/sites/table/5f13c9550dc4ab39.rs",
    "emit/sites/table/645f920002a6a43f.rs",
    "emit/sites/table/693d1d787d4a22eb.rs",
    "emit/sites/table/6d7fe7745ab9c6d8.rs",
    "emit/sites/table/7ec122fc9eedf367.rs",
    "emit/sites/table/813783478ebb80e6.rs",
    "emit/sites/table/881646f629ed5b13.rs",
    "emit/sites/table/8e5d070d8d4793ea.rs",
    "emit/sites/table/96ccb14ef981fd85.rs",
    "emit/sites/table/9701445db7a7e2f9.rs",
    "emit/sites/table/9ac4b1d124bf5473.rs",
    "emit/sites/table/9ad3577822ed8af2.rs",
    "emit/sites/table/a1b20bc47e3c9597.rs",
    "emit/sites/table/a41f0b553a07e79d.rs",
    "emit/sites/table/a74a0746279f960d.rs",
    "emit/sites/table/a96bb7e19625fc8d.rs",
    "emit/sites/table/aeb93e0888250bd3.rs",
    "emit/sites/table/afeea48bbb9913ad.rs",
    "emit/sites/table/b0f711280e298008.rs",
    "emit/sites/table/b1e1f8b58b12a8bb.rs",
    "emit/sites/table/b58eb3ca6ee46427.rs",
    "emit/sites/table/be1e7049f0bd75d0.rs",
    "emit/sites/table/be59cd593738e557.rs",
    "emit/sites/table/c2d3fdeffa839418.rs",
    "emit/sites/table/c44697c4f620d86e.rs",
    "emit/sites/table/ca91c1392fd098a4.rs",
    "emit/sites/table/caf96a3229145fa6.rs",
    "emit/sites/table/d50c03da6d935d87.rs",
    "emit/sites/table/d5f6125b52723fc9.rs",
    "emit/sites/table/dbdbf36298727135.rs",
    "emit/sites/table/e8c962358d862e3f.rs",
    "emit/sites/table/e9c39e7efe3c508d.rs",
    "emit/sites/table/f22a76fcb967ee59.rs",
    "emit/sites/table/f607780aa8e502d0.rs",
    "emit/sites/table/f656e96a62bb116b.rs",
    "emit/sites/table/f76abe011ea678b3.rs",
    "emit/sites/table/fb515ca95d694c18.rs",
    "emit/sites/table/ffd9788ba9fec033.rs",
];

const AUX_SOURCES: &[&str] = &[
    "abi/emit/pc.rs",
    "abi/emit/pc_tests.rs",
    "emit/bitcode/cbuffer_rows.rs",
    "emit/bitcode/opt/lane_tests.rs",
    "emit/buffer_tests.rs",
    "emit/by_hash/hsm_cull_tests.rs",
    "emit/by_hash/wide_tiles_tests.rs",
    "emit/execz_tests.rs",
    "emit/host.rs",
    "emit/partial_wave_tests.rs",
    "emit/sites/derive.rs",
    "emit/sites/local.rs",
    "emit/user_zero_rows_tests.rs",
    "emit/validator.rs",
    "ir/tests.rs",
];

fn main() {
    emit_translator_digest();
}

fn read_listed(manifest: &Path, name: &str) -> String {
    let path = match name.strip_prefix("abi/") {
        Some(own) => manifest.join("src").join(own),
        None => manifest.join("../larp-shader/src").join(name),
    };
    println!("cargo:rerun-if-changed={}", path.display());
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("listed source {name} cannot be read: {e}"))
}

fn byte_array(bytes: &[u8; 32]) -> String {
    let mut out = String::from("[");
    for b in bytes {
        write!(out, "{b:#04x},").unwrap();
    }
    out.push(']');
    out
}

fn name_list(out: &mut String, name: &str, names: &[&str]) {
    write!(out, "const {name}: &[&str] = &[").unwrap();
    for n in names {
        write!(out, "{n:?},").unwrap();
    }
    out.push_str("];\n");
}

fn digest_consts(out: &mut String, names: [&str; 2], docs: [&str; 2], translator: &[u8; 32], scoped: &[(&str, [u8; 32])]) {
    writeln!(out, "#[doc = {:?}]\npub const {}: [u8; 32] = {};", docs[0], names[0], byte_array(translator)).unwrap();
    write!(out, "#[doc = {:?}]\npub const {}: &[(&str, [u8; 32])] = &[", docs[1], names[1]).unwrap();
    for (name, digest) in scoped {
        write!(out, "({name:?}, {}),", byte_array(digest)).unwrap();
    }
    out.push_str("];\n");
}

fn emit_translator_digest() {
    let manifest =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=stock_parity.rs");
    println!("cargo:rerun-if-changed=../larp-shader/build_normalize.rs");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=../larp-shader/src");
    let core: Vec<(&str, String)> = SOURCES.iter().map(|&n| (n, read_listed(&manifest, n))).collect();
    let translator = blake3::hash(&normalize::digest_input(
        normalize::TRANSLATOR_DOMAIN,
        core.iter().map(|(n, t)| (*n, t.as_str())),
    ));
    let scoped: stock_parity::Scoped = SCOPED_SOURCES
        .iter()
        .map(|&name| {
            let text = read_listed(&manifest, name);
            let core = core.iter().map(|(n, t)| (*n, t.as_str()));
            (name, *blake3::hash(&normalize::scoped_input(name, &text, core)).as_bytes())
        })
        .collect();
    let mut data = blake3::Hasher::new();
    for &name in DATA_SOURCES {
        let text = read_listed(&manifest, name).replace('\r', "");
        data.update(&(name.len() as u64).to_le_bytes());
        data.update(name.as_bytes());
        data.update(&(text.len() as u64).to_le_bytes());
        data.update(text.as_bytes());
    }
    let data = *data.finalize().as_bytes();
    let mut out = String::new();
    writeln!(out, "pub const DATA_DIGEST: [u8; 32] = {};", byte_array(&data)).unwrap();
    digest_consts(
        &mut out,
        ["TRANSLATOR_SOURCE_DIGEST", "SCOPED_SOURCE_DIGESTS"],
        ["Digest of the translator's normalized sources ([`sources`]).", "Digest of each scoped source ([`scoped_sources`])."],
        translator.as_bytes(),
        &scoped,
    );
    let (stock_translator, stock_scoped) =
        stock_parity::stock_digests(
            &stock_parity::PROVEN,
            *translator.as_bytes(),
            &data,
            scoped.into_iter().filter(|(name, _)| *name != "emit/distant_shadow.rs").collect(),
        );
    digest_consts(
        &mut out,
        ["TRANSLATOR_DIGEST", "SCOPED_DIGESTS"],
        [
            "Translator identity stock translations are keyed by: [`TRANSLATOR_SOURCE_DIGEST`], or the earlier digest these exact sources are proven byte-identical to.",
            "Scoped source identities stock translations are keyed by, fed only for the programs each can apply to.",
        ],
        &stock_translator,
        &stock_scoped,
    );
    for &name in AUX_SOURCES {
        read_listed(&manifest, name);
    }
    let pc_abi_src = read_listed(&manifest, "abi/emit/pc.rs");
    let pc_abi = blake3::hash(&normalize::digest_input(
        b"larp-pc-abi-v1",
        [("abi/emit/pc.rs", pc_abi_src.as_str())],
    ));
    writeln!(
        out,
        "#[doc = \"Digest of the normalized Phase 2 native PC SM 6.6 bindless ABI (`src/emit/pc.rs`).\"]\npub const PC_ABI_DIGEST: [u8; 32] = {};",
        byte_array(pc_abi.as_bytes())
    )
    .unwrap();
    let pc_path = manifest.join("src/emit/pc.rs");
    writeln!(out, "#[path = {:?}]\npub mod pc;", pc_path).unwrap();
    name_list(&mut out, "SOURCE_LIST", SOURCES);
    name_list(&mut out, "SCOPED_SOURCE_LIST", SCOPED_SOURCES);
    name_list(&mut out, "DATA_SOURCE_LIST", DATA_SOURCES);
    name_list(&mut out, "AUX_SOURCE_LIST", AUX_SOURCES);
    let dest =
        PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("translator_digest.rs");
    std::fs::write(dest, out).expect("translator_digest.rs");
}
