//! Merges pipeline recipe catalogs into a sanitized `VICPSOS2` file and sorted
//! key lists. Every state field is parsed, range-checked and re-encoded, so
//! the output holds no shader bytes and no stray bytes from title memory.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};

pub const RECIPES_FILE: &str = "created-pipelines.bin";
pub const DRAWN_FILE: &str = "drawn-pipelines.txt";
pub const QUADS_FILE: &str = "quad-pipelines.txt";
pub const MASTER_FILE: &str = "master-recipes.vicpsos2";

pub const SEMANTICS: [&str; 7] = [
    "COLOR",
    "POSITION",
    "TEXCOORD",
    "NORMAL",
    "TANGENT",
    "BLENDWEIGHT",
    "BLENDINDICES",
];
pub const SUBOBJECT_KINDS: [u32; 9] = [8, 9, 10, 12, 14, 15, 16, 17, 21];

pub const TIER_COMPUTE: u8 = 1;
pub const TIER_MESH: u8 = 2;

const RECIPES_TAG: &[u8; 8] = b"VICPSOS1";
const MASTER_TAG: &[u8; 8] = b"VICPSOS2";
const FORBIDDEN_TAGS: [&[u8]; 4] = [b"VICPSHD1", b"VICBLOB1", b"VSH2", b"DXBC"];

const STAGES: u8 = 8;
const COMPUTE: u8 = 5;
const MESH: u8 = 7;
const NO_STATE: u16 = u16::MAX;
const KEY_LEN: usize = 32;
const LEVEL: i32 = 9;

const BLEND: u32 = 8;
const SAMPLE_MASK: u32 = 9;
const RASTERIZER: u32 = 10;
const INPUT_LAYOUT: u32 = 12;
const TOPOLOGY: u32 = 14;
const TARGETS: u32 = 15;
const DEPTH_FORMAT: u32 = 16;
const SAMPLES: u32 = 17;
const DEPTH_STENCIL1: u32 = 21;

const MAX_FORMAT: u32 = 255;
const BLEND_FACTORS: [u32; 19] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21,
];
const FORCED_SAMPLE_COUNTS: [u32; 6] = [0, 1, 2, 4, 8, 16];
const TOPOLOGY_TYPES: [u32; 7] = [0, 1, 2, 3, 4, 19, 32];
const DEPTH_FORMATS: [u32; 6] = [0, 20, 40, 45, 55, 118];
const RENDER_TARGETS: u32 = 8;
const MAX_ELEMENTS: u32 = 32;
const MAX_SEMANTIC_INDEX: u32 = 31;
const MAX_SLOT: u32 = 31;
const MAX_SAMPLES: u32 = 32;
const STANDARD_PATTERNS: [u32; 2] = [0xffff_fffe, 0xffff_ffff];

pub const MAX_INPUT_BYTES: u64 = 256 << 20;
pub const MAX_PAYLOAD_BYTES: usize = 64 << 20;
pub const MAX_STATE_BYTES: usize = 16 << 10;
pub const MAX_RECIPES: u32 = 1 << 20;
pub const MAX_DECODED_STATE_BYTES: usize = 512 << 20;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Recipe {
    pub shaders: Vec<(u8, u64)>,
    pub state: Option<Vec<u8>>,
}

impl Recipe {
    pub fn tier_flags(&self) -> u8 {
        let has = |stage| self.shaders.iter().any(|&(s, _)| s == stage);
        (if has(COMPUTE) { TIER_COMPUTE } else { 0 }) | (if has(MESH) { TIER_MESH } else { 0 })
    }

    fn body(&self) -> Vec<u8> {
        let mut body = vec![self.shaders.len() as u8];
        for &(stage, hash) in &self.shaders {
            body.push(stage);
            body.extend(hash.to_le_bytes());
        }
        body.push(u8::from(self.state.is_some()));
        body.extend(self.state.as_deref().unwrap_or_default());
        body
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Merged {
    pub recipes: BTreeSet<Recipe>,
    pub drawn: BTreeSet<String>,
    pub quads: BTreeSet<String>,
    pub recipes_read: u64,
    pub torn_bytes: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Stats {
    pub inputs: usize,
    pub recipes_read: u64,
    pub recipes: usize,
    pub compute: usize,
    pub states: usize,
    pub drawn: usize,
    pub quads: usize,
    pub torn_bytes: u64,
    pub raw_bytes: usize,
    pub master_bytes: usize,
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "inputs           {}", self.inputs)?;
        writeln!(f, "recipes read     {}", self.recipes_read)?;
        writeln!(f, "recipes merged   {}", self.recipes)?;
        writeln!(f, "compute recipes  {}", self.compute)?;
        writeln!(f, "graphics states  {}", self.states)?;
        writeln!(f, "drawn keys       {}", self.drawn)?;
        writeln!(f, "quad keys        {}", self.quads)?;
        writeln!(f, "torn bytes       {}", self.torn_bytes)?;
        writeln!(f, "vicpsos2 raw     {}", self.raw_bytes)?;
        write!(f, "vicpsos2 zlib    {}", self.master_bytes)
    }
}

/// Reads every input directory's recipe and key files, then writes the
/// sorted key lists and the `VICPSOS2` catalog into `out`.
pub fn merge(inputs: &[PathBuf], out: &Path) -> Result<Stats> {
    ensure!(!inputs.is_empty(), "no input directories");
    let mut merged = Merged::default();
    for dir in inputs {
        merge_dir(&mut merged, dir).with_context(|| format!("input {}", dir.display()))?;
    }
    let (master, raw_bytes) = encode(&merged.recipes)?;
    ensure!(
        decode(&master)? == merged.recipes,
        "the encoded catalog does not decode to the merged recipes"
    );
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    std::fs::write(out.join(DRAWN_FILE), key_lines(&merged.drawn))?;
    std::fs::write(out.join(QUADS_FILE), key_lines(&merged.quads))?;
    std::fs::write(out.join(MASTER_FILE), &master)?;
    Ok(Stats {
        inputs: inputs.len(),
        recipes_read: merged.recipes_read,
        recipes: merged.recipes.len(),
        compute: merged.recipes.iter().filter(|r| r.state.is_none()).count(),
        states: merged
            .recipes
            .iter()
            .filter_map(|r| r.state.as_ref())
            .collect::<BTreeSet<_>>()
            .len(),
        drawn: merged.drawn.len(),
        quads: merged.quads.len(),
        torn_bytes: merged.torn_bytes,
        raw_bytes,
        master_bytes: master.len(),
    })
}

pub fn merge_dir(merged: &mut Merged, dir: &Path) -> Result<()> {
    ensure!(dir.is_dir(), "not a directory");
    let read = |name: &str| -> Result<Option<Vec<u8>>> {
        let path = dir.join(name);
        if !path.is_file() {
            return Ok(None);
        }
        let bytes = read_capped(&path, MAX_INPUT_BYTES)
            .with_context(|| format!("reading {}", path.display()))?;
        refuse_forbidden(&bytes).with_context(|| name.to_owned())?;
        Ok(Some(bytes))
    };
    let (recipes, drawn, quads) = (read(RECIPES_FILE)?, read(DRAWN_FILE)?, read(QUADS_FILE)?);
    ensure!(
        recipes.is_some() || drawn.is_some() || quads.is_some(),
        "none of {RECIPES_FILE}, {DRAWN_FILE} or {QUADS_FILE}"
    );
    if let Some(bytes) = recipes {
        let (read, torn) = parse_recipes(&bytes, |recipe| {
            merged.recipes.insert(recipe);
        })
        .context(RECIPES_FILE)?;
        merged.recipes_read += read;
        merged.torn_bytes += torn;
    }
    if let Some(bytes) = drawn {
        merged.drawn.extend(parse_keys(&bytes).context(DRAWN_FILE)?);
    }
    if let Some(bytes) = quads {
        merged.quads.extend(parse_keys(&bytes).context(QUADS_FILE)?);
    }
    Ok(())
}

/// The whole file at `path`, refused when it is longer than `limit` bytes.
pub fn read_capped(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    ensure!(len <= limit, "{len} bytes, over the {limit} byte limit");
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len as usize)?;
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "grew past the {limit} byte limit"
    );
    Ok(bytes)
}

pub fn refuse_forbidden(bytes: &[u8]) -> Result<()> {
    if let Some(tag) = FORBIDDEN_TAGS.iter().find(|tag| bytes.starts_with(tag)) {
        bail!("refused: {} data", String::from_utf8_lossy(tag));
    }
    Ok(())
}

/// The keys of a drawn or quad list, one 32-digit lowercase hex key per
/// line. A short hex tail without its line feed is a torn write and is
/// dropped; any other line is refused.
pub fn parse_keys(bytes: &[u8]) -> Result<BTreeSet<String>> {
    let mut keys = BTreeSet::new();
    let mut lines = bytes.split(|&b| b == b'\n').peekable();
    let mut line_no = 0;
    while let Some(line) = lines.next() {
        line_no += 1;
        let last = lines.peek().is_none();
        if line.is_empty() && last {
            break;
        }
        if is_key(line) {
            keys.insert(String::from_utf8(line.to_vec())?);
        } else if !(last && line.len() < KEY_LEN && line.iter().all(u8::is_ascii_hexdigit)) {
            bail!("line {line_no} is not a 32-digit lowercase hex key");
        }
    }
    Ok(keys)
}

pub fn is_key(line: &[u8]) -> bool {
    line.len() == KEY_LEN && line.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn key_lines(keys: &BTreeSet<String>) -> String {
    keys.iter().flat_map(|k| [k.as_str(), "\n"]).collect()
}

/// Visits the sanitized recipes of a `VICPSOS1` file in order. Returns how
/// many it read and the length of a torn final record, if any. A shader
/// container or blob tag at any record boundary is refused, never torn.
pub fn parse_recipes(bytes: &[u8], mut visit: impl FnMut(Recipe)) -> Result<(u64, u64)> {
    let Some(mut rest) = bytes.strip_prefix(RECIPES_TAG.as_slice()) else {
        bail!("not a VICPSOS1 recipe list");
    };
    let mut read = 0u64;
    while !rest.is_empty() {
        refuse_forbidden(rest).with_context(|| format!("after recipe {read}"))?;
        let Some((len, tail)) = rest.split_first_chunk::<4>() else {
            break;
        };
        let len = u32::from_le_bytes(*len) as usize;
        let Some((body, tail)) = tail.split_at_checked(len) else {
            refuse_forbidden(tail).with_context(|| format!("torn record {read}"))?;
            break;
        };
        visit(recipe(body).with_context(|| format!("recipe {read}"))?);
        read += 1;
        rest = tail;
    }
    Ok((read, rest.len() as u64))
}

fn recipe(body: &[u8]) -> Result<Recipe> {
    let mut at = Reader(body);
    let count = at.u8()?;
    ensure!((1..=STAGES).contains(&count), "{count} shaders");
    let mut shaders = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let stage = at.u8()?;
        ensure!(stage < STAGES, "stage {stage}");
        ensure!(
            shaders.iter().all(|&(s, _)| s != stage),
            "stage {stage} twice"
        );
        shaders.push((stage, at.u64()?));
    }
    let marker = at.u8()?;
    ensure!(marker <= 1, "state marker {marker}");
    let state = if shaders.iter().any(|&(s, _)| s == COMPUTE) {
        ensure!(count == 1, "a compute recipe with other stages");
        ensure!(
            at.0.is_empty(),
            "a compute recipe with {} bytes of graphics state",
            at.0.len()
        );
        None
    } else {
        ensure!(marker == 1, "a graphics recipe without a state");
        Some(sanitize_state(at.0)?)
    };
    Ok(Recipe { shaders, state })
}

/// Re-encodes a stream of `(kind, len, data)` subobjects field by field,
/// with every padding byte zeroed. Refuses kinds, sizes, values and input
/// semantic names outside the allowed sets.
pub fn sanitize_state(raw: &[u8]) -> Result<Vec<u8>> {
    ensure!(
        raw.len() <= MAX_STATE_BYTES,
        "a {} byte state, over the {MAX_STATE_BYTES} byte limit",
        raw.len()
    );
    let mut at = Reader(raw);
    let mut seen = 0u32;
    let mut out = Vec::with_capacity(raw.len());
    while !at.0.is_empty() {
        let kind = at.u32()?;
        let len = at.u32()? as usize;
        let data = at.bytes(len)?;
        ensure!(
            SUBOBJECT_KINDS.contains(&kind),
            "subobject kind {kind} is not allowed"
        );
        ensure!(seen & (1 << kind) == 0, "subobject kind {kind} twice");
        seen |= 1 << kind;
        let clean = subobject(kind, data).with_context(|| format!("subobject kind {kind}"))?;
        out.extend(kind.to_le_bytes());
        out.extend((clean.len() as u32).to_le_bytes());
        out.extend(clean);
    }
    Ok(out)
}

fn subobject(kind: u32, data: &[u8]) -> Result<Vec<u8>> {
    let mut f = Fields {
        at: Reader(data),
        out: Vec::with_capacity(data.len()),
    };
    match kind {
        BLEND => {
            f.flag()?;
            f.flag()?;
            for _ in 0..RENDER_TARGETS {
                let blends = f.flag()?;
                let logic = f.flag()?;
                ensure!(!(blends && logic), "blend and logic op both enabled");
                for _ in 0..2 {
                    f.u32_of(&BLEND_FACTORS)?;
                    f.u32_of(&BLEND_FACTORS)?;
                    f.u32_in(1..=5)?;
                }
                f.u32_in(0..=15)?;
                f.u8_in(0..=15)?;
                f.pad(3)?;
            }
        }
        SAMPLE_MASK => {
            f.u32_in(0..=u32::MAX)?;
        }
        RASTERIZER => {
            f.u32_in(2..=3)?;
            f.u32_in(1..=3)?;
            f.flag()?;
            f.u32_in(0..=u32::MAX)?;
            f.finite()?;
            f.finite()?;
            f.flag()?;
            f.flag()?;
            f.flag()?;
            f.u32_of(&FORCED_SAMPLE_COUNTS)?;
            f.u32_in(0..=1)?;
        }
        INPUT_LAYOUT => {
            let count = f.u32_in(0..=MAX_ELEMENTS)?;
            for _ in 0..count {
                let len = f.u32_in(1..=16)? as usize;
                let name = f.at.bytes(len)?;
                ensure!(
                    SEMANTICS.iter().any(|s| s.as_bytes() == name),
                    "input semantic {:?} is not allowed",
                    String::from_utf8_lossy(name)
                );
                f.out.extend(name);
                f.u32_in(0..=MAX_SEMANTIC_INDEX)?;
                f.u32_in(0..=MAX_FORMAT)?;
                f.u32_in(0..=MAX_SLOT)?;
                f.u32_in(0..=u32::MAX)?;
                let per_instance = f.u32_in(0..=1)? == 1;
                f.u32_in(if per_instance { 0..=u32::MAX } else { 0..=0 })?;
            }
        }
        TOPOLOGY => {
            f.u32_of(&TOPOLOGY_TYPES)?;
        }
        TARGETS => {
            let mut formats = Reader(f.at.bytes(4 * RENDER_TARGETS as usize)?);
            let count = f.at.u32()?;
            ensure!(count <= RENDER_TARGETS, "{count} render targets");
            for target in 0..RENDER_TARGETS {
                let format = formats.u32()?;
                let kept = if target < count { format } else { 0 };
                ensure!(kept <= MAX_FORMAT, "render target format {kept}");
                f.out.extend(kept.to_le_bytes());
            }
            f.out.extend(count.to_le_bytes());
        }
        DEPTH_FORMAT => {
            f.u32_of(&DEPTH_FORMATS)?;
        }
        SAMPLES => {
            f.u32_in(1..=MAX_SAMPLES)?;
            let quality = f.at.u32()?;
            ensure!(
                quality <= MAX_SAMPLES || STANDARD_PATTERNS.contains(&quality),
                "sample quality {quality}"
            );
            f.out.extend(quality.to_le_bytes());
        }
        DEPTH_STENCIL1 => {
            f.flag()?;
            f.u32_in(0..=1)?;
            f.u32_in(0..=8)?;
            f.flag()?;
            f.u8_in(0..=u8::MAX)?;
            f.u8_in(0..=u8::MAX)?;
            f.pad(2)?;
            for _ in 0..2 {
                for range in [1..=8, 1..=8, 1..=8, 0..=8] {
                    f.u32_in(range)?;
                }
            }
            f.flag()?;
            f.pad(4)?;
        }
        _ => bail!("subobject kind {kind} is not allowed"),
    }
    ensure!(f.at.0.is_empty(), "{} bytes past its fields", f.at.0.len());
    Ok(f.out)
}

struct Fields<'a> {
    at: Reader<'a>,
    out: Vec<u8>,
}

impl Fields<'_> {
    fn u32_in(&mut self, range: std::ops::RangeInclusive<u32>) -> Result<u32> {
        let value = self.at.u32()?;
        ensure!(
            range.contains(&value),
            "field value {value} outside {range:?}"
        );
        self.out.extend(value.to_le_bytes());
        Ok(value)
    }

    fn u8_in(&mut self, range: std::ops::RangeInclusive<u8>) -> Result<u8> {
        let value = self.at.u8()?;
        ensure!(
            range.contains(&value),
            "field value {value} outside {range:?}"
        );
        self.out.push(value);
        Ok(value)
    }

    fn u32_of(&mut self, allowed: &[u32]) -> Result<u32> {
        let value = self.at.u32()?;
        ensure!(
            allowed.contains(&value),
            "field value {value} outside {allowed:?}"
        );
        self.out.extend(value.to_le_bytes());
        Ok(value)
    }

    fn flag(&mut self) -> Result<bool> {
        self.u32_in(0..=1).map(|v| v == 1)
    }

    fn finite(&mut self) -> Result<()> {
        let bits = self.at.u32()?;
        ensure!(
            f32::from_bits(bits).is_finite(),
            "non-finite float {bits:#x}"
        );
        self.out.extend(bits.to_le_bytes());
        Ok(())
    }

    fn pad(&mut self, len: usize) -> Result<()> {
        self.at.bytes(len)?;
        self.out.resize(self.out.len() + len, 0);
        Ok(())
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let Some((taken, rest)) = self.0.split_at_checked(len) else {
            bail!("truncated: {len} bytes wanted, {} left", self.0.len());
        };
        self.0 = rest;
        Ok(taken)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into()?))
    }
}

/// The `VICPSOS2` file of `recipes` and its uncompressed payload length:
/// a deduplicated table of states sorted by their bytes, then each recipe
/// as its shaders, its state's index and its tier flags, zlib-compressed.
pub fn encode(recipes: &BTreeSet<Recipe>) -> Result<(Vec<u8>, usize)> {
    ensure!(
        recipes.len() <= MAX_RECIPES as usize,
        "{} recipes, over the {MAX_RECIPES} limit",
        recipes.len()
    );
    let states: BTreeSet<&[u8]> = recipes.iter().filter_map(|r| r.state.as_deref()).collect();
    ensure!(
        states.len() < usize::from(NO_STATE),
        "{} states do not fit the index",
        states.len()
    );
    let ids: BTreeMap<&[u8], u16> = states
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i as u16))
        .collect();
    let mut payload = Vec::new();
    payload.extend((states.len() as u32).to_le_bytes());
    for state in &states {
        payload.extend((state.len() as u32).to_le_bytes());
        payload.extend(*state);
    }
    payload.extend(u32::try_from(recipes.len())?.to_le_bytes());
    for recipe in recipes {
        payload.push(recipe.shaders.len() as u8);
        for &(stage, hash) in &recipe.shaders {
            payload.push(stage);
            payload.extend(hash.to_le_bytes());
        }
        let id = recipe.state.as_deref().map_or(NO_STATE, |s| ids[&s]);
        payload.extend(id.to_le_bytes());
        payload.push(recipe.tier_flags());
    }
    Ok((pack(&payload)?, payload.len()))
}

/// A `VICPSOS2` file around `payload`: the tag, its length and its zlib
/// stream.
pub fn pack(payload: &[u8]) -> Result<Vec<u8>> {
    ensure!(
        payload.len() <= MAX_PAYLOAD_BYTES,
        "a {} byte payload, over the {MAX_PAYLOAD_BYTES} byte limit",
        payload.len()
    );
    let mut compressed = vec![0; zlib_rs::compress_bound(payload.len())];
    let (packed, rc) =
        zlib_rs::compress_slice(&mut compressed, payload, zlib_rs::DeflateConfig::new(LEVEL));
    ensure!(rc == zlib_rs::ReturnCode::Ok, "compression failed: {rc:?}");
    let mut file = MASTER_TAG.to_vec();
    file.extend((payload.len() as u32).to_le_bytes());
    file.extend_from_slice(packed);
    Ok(file)
}

fn unpack(file: &[u8]) -> Result<Vec<u8>> {
    let Some(rest) = file.strip_prefix(MASTER_TAG.as_slice()) else {
        bail!("not a VICPSOS2 catalog");
    };
    let mut at = Reader(rest);
    let raw_len = at.u32()? as usize;
    ensure!(
        raw_len <= MAX_PAYLOAD_BYTES,
        "a {raw_len} byte payload, over the {MAX_PAYLOAD_BYTES} byte limit"
    );
    let mut payload = vec![0; raw_len];
    let mut inflate = zlib_rs::Inflate::new(true, 15);
    let status = inflate
        .decompress(at.0, &mut payload, zlib_rs::InflateFlush::Finish)
        .map_err(|e| anyhow!("decompression failed: {}", e.as_str()))?;
    ensure!(
        status == zlib_rs::Status::StreamEnd && inflate.total_out() == raw_len as u64,
        "decompression ended early: {status:?}, {} of {raw_len} bytes",
        inflate.total_out()
    );
    ensure!(
        inflate.total_in() == at.0.len() as u64,
        "{} bytes past the zlib stream",
        at.0.len() as u64 - inflate.total_in()
    );
    Ok(payload)
}

/// The recipes of a `VICPSOS2` file, each state sanitized again on the way.
pub fn decode(file: &[u8]) -> Result<BTreeSet<Recipe>> {
    let payload = unpack(file)?;
    let mut at = Reader(&payload);
    let state_count = at.u32()?;
    ensure!(
        state_count < u32::from(NO_STATE),
        "{state_count} states do not fit the index"
    );
    let mut states = Vec::new();
    for _ in 0..state_count {
        let len = at.u32()? as usize;
        let state = at.bytes(len)?;
        ensure!(
            sanitize_state(state)? == state,
            "state {} is not canonical",
            states.len()
        );
        states.push(state.to_vec());
    }
    let recipe_count = at.u32()?;
    ensure!(
        recipe_count <= MAX_RECIPES,
        "{recipe_count} recipes, over the {MAX_RECIPES} limit"
    );
    let mut state_bytes = 0usize;
    let mut recipes = BTreeSet::new();
    for i in 0..recipe_count {
        let count = at.u8()?;
        let mut body = vec![count];
        for _ in 0..count {
            body.push(at.u8()?);
            body.extend(at.u64()?.to_le_bytes());
        }
        let id = at.u16()?;
        let tier = at.u8()?;
        let state = match id {
            NO_STATE => None,
            id => Some(
                states
                    .get(usize::from(id))
                    .with_context(|| format!("recipe {i}: state {id}"))?,
            ),
        };
        state_bytes += state.map_or(0, Vec::len);
        ensure!(
            state_bytes <= MAX_DECODED_STATE_BYTES,
            "recipe {i}: over {MAX_DECODED_STATE_BYTES} bytes of decoded state"
        );
        body.push(u8::from(state.is_some()));
        body.extend(state.map(Vec::as_slice).unwrap_or_default());
        let recipe = recipe(&body).with_context(|| format!("recipe {i}"))?;
        ensure!(
            tier == recipe.tier_flags(),
            "recipe {i}: tier flags {tier:#x}"
        );
        ensure!(recipes.insert(recipe), "recipe {i} twice");
    }
    ensure!(at.0.is_empty(), "{} bytes past the recipes", at.0.len());
    Ok(recipes)
}

/// The recipes as a `VICPSOS1` list, in order.
pub fn recipe_list<'a>(recipes: impl IntoIterator<Item = &'a Recipe>) -> Vec<u8> {
    let mut list = RECIPES_TAG.to_vec();
    for recipe in recipes {
        let body = recipe.body();
        list.extend((body.len() as u32).to_le_bytes());
        list.extend(body);
    }
    list
}

#[cfg(test)]
#[path = "catalog/tests.rs"]
mod tests;
