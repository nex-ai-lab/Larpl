use super::*;

use std::sync::atomic::{AtomicU32, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("larp-catalog-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TestDir(dir)
    }

    fn with(self, name: &str, bytes: &[u8]) -> Self {
        std::fs::write(self.0.join(name), bytes).unwrap();
        self
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn sub(kind: u32, data: &[u8]) -> Vec<u8> {
    [words(&[kind, data.len() as u32]), data.to_vec()].concat()
}

fn blend(pad: u8) -> Vec<u8> {
    let mut data = words(&[0, 0]);
    for _ in 0..8 {
        data.extend(words(&[1, 0, 5, 6, 1, 2, 1, 1, 4]));
        data.push(15);
        data.extend([pad; 3]);
    }
    data
}

fn rasterizer(depth_bias_clamp: f32) -> Vec<u8> {
    words(&[3, 3, 0, 0, depth_bias_clamp.to_bits(), 0, 1, 0, 0, 0, 0])
}

fn input_layout(names: &[&str]) -> Vec<u8> {
    let mut data = words(&[names.len() as u32]);
    for (i, name) in names.iter().enumerate() {
        data.extend(words(&[name.len() as u32]));
        data.extend(name.as_bytes());
        data.extend(words(&[0, 2, 0, 12 * i as u32, 0, 0]));
    }
    data
}

fn depth_stencil(pad: u8) -> Vec<u8> {
    let mut data = words(&[1, 1, 4, 0]);
    data.extend([0xff, 0xff, pad, pad]);
    data.extend(words(&[1, 1, 1, 8, 1, 1, 1, 8, 0]));
    data.extend([pad; 4]);
    data
}

fn state_with(pad: u8, names: &[&str]) -> Vec<u8> {
    [
        sub(BLEND, &blend(pad)),
        sub(SAMPLE_MASK, &words(&[u32::MAX])),
        sub(RASTERIZER, &rasterizer(0.0)),
        sub(INPUT_LAYOUT, &input_layout(names)),
        sub(TOPOLOGY, &words(&[3])),
        sub(TARGETS, &words(&[28, 0, 0, 0, 0, 0, 0, 0, 1])),
        sub(DEPTH_FORMAT, &words(&[45])),
        sub(SAMPLES, &words(&[1, 0])),
        sub(DEPTH_STENCIL1, &depth_stencil(pad)),
    ]
    .concat()
}

fn state(pad: u8) -> Vec<u8> {
    state_with(pad, &["POSITION", "TEXCOORD", "BLENDINDICES"])
}

fn graphics(vs: u64, ps: u64, state: Vec<u8>) -> Recipe {
    Recipe {
        shaders: vec![(0, vs), (1, ps)],
        state: Some(state),
    }
}

fn compute(cs: u64) -> Recipe {
    Recipe {
        shaders: vec![(5, cs)],
        state: None,
    }
}

fn mesh(ms: u64, ps: u64, state: Vec<u8>) -> Recipe {
    Recipe {
        shaders: vec![(7, ms), (1, ps)],
        state: Some(state),
    }
}

fn parsed(list: &[u8]) -> Result<BTreeSet<Recipe>> {
    let mut recipes = BTreeSet::new();
    parse_recipes(list, |r| {
        recipes.insert(r);
    })?;
    Ok(recipes)
}

fn refusal(state: Vec<u8>) -> String {
    format!(
        "{:#}",
        parsed(&recipe_list([&graphics(1, 2, state)])).unwrap_err()
    )
}

const A: &str = "0123456789abcdef0123456789abcdef";
const B: &str = "fe82fb68eae0270d80818df967132d79";
const C: &str = "ffffffffffffffffffffffffffffffff";

#[test]
fn sanitizing_zeroes_exactly_the_padding_and_keeps_every_field() {
    let dirty = state(0xab);
    let clean = sanitize_state(&dirty).unwrap();
    assert_eq!(clean, state(0));
    assert_eq!(sanitize_state(&clean).unwrap(), clean);
    let changed = dirty.iter().zip(&clean).filter(|(d, c)| d != c).count();
    assert_eq!(changed, 8 * 3 + 2 + 4);
    assert_eq!(clean.len(), dirty.len());
}

#[test]
fn recipes_round_trip_through_the_catalog_with_one_shared_state() {
    let raw = [
        graphics(1, 2, state(0x5a)),
        graphics(3, 2, state(0)),
        mesh(4, 2, state(0x11)),
        compute(5),
        compute(5),
    ];
    let recipes = parsed(&recipe_list(&raw)).unwrap();
    assert_eq!(recipes.len(), 4);
    assert!(
        recipes
            .iter()
            .filter_map(|r| r.state.as_ref())
            .all(|s| *s == state(0))
    );
    let (file, raw_len) = encode(&recipes).unwrap();
    assert!(file.starts_with(b"VICPSOS2") && raw_len > 0);
    let decoded = decode(&file).unwrap();
    assert_eq!(decoded, recipes);
    assert_eq!(parsed(&recipe_list(&decoded)).unwrap(), recipes);
    assert_eq!(encode(&decoded).unwrap().0, file);
    let flags: Vec<u8> = recipes.iter().map(Recipe::tier_flags).collect();
    assert_eq!(flags, [0, 0, TIER_COMPUTE, TIER_MESH]);
}

#[test]
fn a_torn_final_record_is_left_out_and_counted() {
    let mut list = recipe_list([&compute(9), &graphics(1, 2, state(0))]);
    list.extend(100u32.to_le_bytes());
    list.extend([1; 10]);
    let mut seen = 0;
    assert_eq!(parse_recipes(&list, |_| seen += 1).unwrap(), (2, 14));
    assert_eq!(seen, 2);
}

#[test]
fn shader_containers_and_blobs_are_refused_in_every_input_file() {
    for tag in ["VICPSHD1", "VICBLOB1", "VSH2", "DXBC"] {
        for file in [RECIPES_FILE, DRAWN_FILE, QUADS_FILE] {
            let dir = TestDir::new().with(file, format!("{tag}\0\0\0\0").as_bytes());
            let error = merge_dir(&mut Merged::default(), &dir.0).unwrap_err();
            assert!(
                format!("{error:#}").contains(&format!("refused: {tag}")),
                "{tag} {file}"
            );
        }
    }
}

#[test]
fn only_whitelisted_input_semantics_pass() {
    for name in SEMANTICS {
        assert!(sanitize_state(&state_with(0, &[name])).is_ok(), "{name}");
    }
    for name in ["SECRET_GAME_STR", "position", "SV_Position", "COLOR\0"] {
        assert!(
            refusal(state_with(0, &[name])).contains("is not allowed"),
            "{name}"
        );
    }
}

#[test]
fn unknown_or_repeated_kinds_bad_sizes_and_out_of_range_values_are_refused() {
    let base = state(0);
    let with = |extra: Vec<u8>| [base.clone(), extra].concat();
    assert!(refusal(with(sub(1, b"DXBC shader"))).contains("kind 1 is not allowed"));
    assert!(refusal(with(sub(11, &[0; 8]))).contains("kind 11 is not allowed"));
    assert!(refusal(with(sub(TOPOLOGY, &words(&[3])))).contains("kind 14 twice"));
    let mut wide_blend = blend(0);
    wide_blend.push(0);
    assert!(refusal(sub(BLEND, &wide_blend)).contains("bytes past its fields"));
    assert!(refusal(sub(BLEND, &blend(0)[..327])).contains("truncated"));
    let mut bad_factor = blend(0);
    bad_factor[16..20].copy_from_slice(&99u32.to_le_bytes());
    assert!(refusal(sub(BLEND, &bad_factor)).contains("outside"));
    assert!(refusal(sub(RASTERIZER, &rasterizer(f32::NAN))).contains("non-finite"));
    assert!(refusal(sub(SAMPLES, &words(&[0, 0]))).contains("outside"));
}

#[test]
fn compute_recipes_carry_no_state_and_graphics_recipes_need_one() {
    let stateful_compute = Recipe {
        shaders: vec![(5, 1)],
        state: Some(state(0)),
    };
    let stateless_graphics = Recipe {
        shaders: vec![(0, 1), (1, 2)],
        state: None,
    };
    let compute_and_pixel = Recipe {
        shaders: vec![(5, 1), (1, 2)],
        state: None,
    };
    for recipe in [stateful_compute, stateless_graphics, compute_and_pixel] {
        assert!(parsed(&recipe_list([&recipe])).is_err(), "{recipe:?}");
    }
}

#[test]
fn key_lists_take_whole_lowercase_keys_and_drop_only_a_torn_hex_tail() {
    let keys = |text: &str| parse_keys(text.as_bytes());
    let all: BTreeSet<String> = [A, B].map(str::to_owned).into();
    assert_eq!(keys(&format!("{B}\n{A}\n{B}\n")).unwrap(), all);
    assert_eq!(keys(&format!("{B}\n{A}")).unwrap(), all);
    assert_eq!(keys(&format!("{B}\n{A}\nfe82fb")).unwrap(), all);
    assert_eq!(keys("").unwrap(), BTreeSet::new());
    assert!(keys(&format!("{}\n", A.to_uppercase())).is_err());
    assert!(keys(&format!("{A}\n\n{B}\n")).is_err());
    assert!(keys(&format!("{A}0\n")).is_err());
    assert!(keys("SECRET_GAME_STR\n").is_err());
}

#[test]
fn merging_is_byte_identical_in_any_input_order() {
    let one = TestDir::new()
        .with(
            RECIPES_FILE,
            &recipe_list([&graphics(1, 2, state(0x33)), &compute(7)]),
        )
        .with(DRAWN_FILE, format!("{B}\n{A}\n").as_bytes())
        .with(QUADS_FILE, format!("{B}\n").as_bytes());
    let two = TestDir::new()
        .with(
            RECIPES_FILE,
            &recipe_list([&compute(7), &mesh(3, 2, state(0x44))]),
        )
        .with(DRAWN_FILE, format!("{C}\n{A}\n").as_bytes());
    let (out_a, out_b) = (TestDir::new(), TestDir::new());
    let a = merge(&[one.0.clone(), two.0.clone()], &out_a.0).unwrap();
    let b = merge(&[two.0.clone(), one.0.clone()], &out_b.0).unwrap();
    assert_eq!(a, b);
    assert_eq!(
        (a.recipes_read, a.recipes, a.compute, a.states),
        (4, 3, 1, 1)
    );
    assert_eq!((a.drawn, a.quads), (3, 1));
    for file in [DRAWN_FILE, QUADS_FILE, MASTER_FILE] {
        let bytes = std::fs::read(out_a.0.join(file)).unwrap();
        assert_eq!(bytes, std::fs::read(out_b.0.join(file)).unwrap(), "{file}");
    }
    let drawn = std::fs::read_to_string(out_a.0.join(DRAWN_FILE)).unwrap();
    assert_eq!(drawn, format!("{A}\n{B}\n{C}\n"));
    let master = std::fs::read(out_a.0.join(MASTER_FILE)).unwrap();
    assert_eq!(master.len(), a.master_bytes);
    assert_eq!(decode(&master).unwrap().len(), 3);
}

#[test]
fn an_input_without_any_catalog_file_is_refused() {
    let empty = TestDir::new();
    assert!(merge(&[empty.0.clone()], &empty.0.join("out")).is_err());
    assert!(merge(&[], &empty.0.join("out")).is_err());
}

fn record(body: &[u8]) -> Vec<u8> {
    [
        RECIPES_TAG.to_vec(),
        (body.len() as u32).to_le_bytes().to_vec(),
        body.to_vec(),
    ]
    .concat()
}

fn compute_body(cs: u64, marker: u8, tail: &[u8]) -> Vec<u8> {
    [
        vec![1, COMPUTE],
        cs.to_le_bytes().to_vec(),
        vec![marker],
        tail.to_vec(),
    ]
    .concat()
}

#[test]
fn a_forbidden_tag_at_a_record_boundary_is_refused_never_torn() {
    for tag in FORBIDDEN_TAGS {
        let mut after_first = recipe_list([&compute(9)]);
        after_first.extend(tag);
        after_first.extend([0; 6]);
        let mut torn_body = recipe_list([&compute(9)]);
        torn_body.extend(1000u32.to_le_bytes());
        torn_body.extend(tag);
        let mut at_start = RECIPES_TAG.to_vec();
        at_start.extend(tag);
        for list in [after_first, torn_body, at_start] {
            let error = format!("{:#}", parsed(&list).unwrap_err());
            assert!(
                error.contains(&format!("refused: {}", String::from_utf8_lossy(tag))),
                "{error}"
            );
        }
    }
}

#[test]
fn a_compute_stream_with_an_empty_state_vector_is_a_compute_recipe() {
    let expected: BTreeSet<Recipe> = [compute(7)].into();
    assert_eq!(parsed(&record(&compute_body(7, 0, &[]))).unwrap(), expected);
    assert_eq!(parsed(&record(&compute_body(7, 1, &[]))).unwrap(), expected);
    for (marker, tail) in [(1, state(0)), (0, vec![0xaa]), (1, vec![0xaa]), (2, vec![])] {
        assert!(
            parsed(&record(&compute_body(7, marker, &tail))).is_err(),
            "{marker} {tail:?}"
        );
    }
}

#[test]
fn bytes_after_the_zlib_stream_are_refused() {
    let recipes: BTreeSet<Recipe> = [compute(5), graphics(1, 2, state(0))].into();
    let (file, _) = encode(&recipes).unwrap();
    assert_eq!(decode(&file).unwrap(), recipes);
    for extra in [&[0u8][..], b"DXBC", &file[12..]] {
        let longer = [file.as_slice(), extra].concat();
        assert!(
            format!("{:#}", decode(&longer).unwrap_err()).contains("past the zlib stream"),
            "{extra:?}"
        );
    }
    assert!(decode(&file[..file.len() - 1]).is_err());
}

#[test]
fn oversized_lengths_and_counts_are_refused_before_allocating() {
    let mut huge = MASTER_TAG.to_vec();
    huge.extend(u32::MAX.to_le_bytes());
    assert!(format!("{:#}", decode(&huge).unwrap_err()).contains("byte limit"));
    let mut empty_body = MASTER_TAG.to_vec();
    empty_body.extend(64u32.to_le_bytes());
    assert!(decode(&empty_body).is_err());
    let too_many_recipes = [0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat();
    assert!(
        format!(
            "{:#}",
            decode(&pack(&too_many_recipes).unwrap()).unwrap_err()
        )
        .contains("limit")
    );
    let too_many_states = u32::MAX.to_le_bytes();
    assert!(
        format!(
            "{:#}",
            decode(&pack(&too_many_states).unwrap()).unwrap_err()
        )
        .contains("index")
    );
    assert!(pack(&vec![0; MAX_PAYLOAD_BYTES + 1]).is_err());
    assert!(
        sanitize_state(&vec![0; MAX_STATE_BYTES + 1])
            .unwrap_err()
            .to_string()
            .contains("limit")
    );
    let dir = TestDir::new().with(DRAWN_FILE, &[b'a'; 9]);
    assert!(read_capped(&dir.0.join(DRAWN_FILE), 8).is_err());
    assert_eq!(read_capped(&dir.0.join(DRAWN_FILE), 9).unwrap(), [b'a'; 9]);
}

#[test]
fn undefined_or_conflicting_d3d12_values_are_refused() {
    for factor in [12u32, 13] {
        let mut bad = blend(0);
        bad[16..20].copy_from_slice(&factor.to_le_bytes());
        assert!(refusal(sub(BLEND, &bad)).contains("outside"), "{factor}");
    }
    let mut both = blend(0);
    both[8..12].copy_from_slice(&1u32.to_le_bytes());
    both[12..16].copy_from_slice(&1u32.to_le_bytes());
    assert!(refusal(sub(BLEND, &both)).contains("both enabled"));
    let raster = |forced: u32| words(&[3, 3, 0, 0, 0, 0, 1, 0, 0, forced, 0]);
    assert!(refusal(sub(RASTERIZER, &raster(3))).contains("outside"));
    assert!(refusal(sub(TOPOLOGY, &words(&[64]))).contains("outside"));
    assert!(refusal(sub(DEPTH_FORMAT, &words(&[2]))).contains("outside"));
    for ok in [
        sub(RASTERIZER, &raster(16)),
        sub(TOPOLOGY, &words(&[19])),
        sub(TOPOLOGY, &words(&[32])),
        sub(DEPTH_FORMAT, &words(&[118])),
    ] {
        assert_eq!(sanitize_state(&ok).unwrap(), ok);
    }
}

#[test]
fn inactive_render_target_formats_are_zeroed() {
    let dirty = sub(TARGETS, &words(&[28, 10, 87, 0, 0, 0, 0, 999, 1]));
    let clean = sub(TARGETS, &words(&[28, 0, 0, 0, 0, 0, 0, 0, 1]));
    assert_eq!(sanitize_state(&dirty).unwrap(), clean);
    assert!(
        refusal(sub(TARGETS, &words(&[28, 0, 0, 0, 0, 0, 0, 0, 9]))).contains("render targets")
    );
    assert!(refusal(sub(TARGETS, &words(&[999, 0, 0, 0, 0, 0, 0, 0, 1]))).contains("format"));
    let stored: BTreeSet<Recipe> = [graphics(1, 2, clean)].into();
    let (file, _) = encode(&stored).unwrap();
    assert_eq!(parsed(&recipe_list([&graphics(1, 2, dirty)])).unwrap(), stored);
    assert_eq!(decode(&file).unwrap(), stored);
}
