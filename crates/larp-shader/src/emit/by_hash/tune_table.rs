//! Per-shader Blackwell `sm_120` pass-vector tuning table (`Cache: PARTIAL`).
//!
//! Each entry in [`ShaderTuneVec`] overrides a subset of the compiler pass knobs for a single
//! shader hash (exact 16-hex `u64` or 8-hex prefix). Entries default to the compiled-in
//! [`STATIC_TUNE_TABLE`] (yielding to explicit off switches) and may be overridden via a
//! `shader_tune_table.json` next to `larp.exe` or `LARP_SHADER_TUNE_JSON=<path>`. Passing
//! `LARP_SHADER_TUNE_JSON=0`/`off`/`false`/`no` disables all tuning, including [`STATIC_TUNE_TABLE`].
//!
//! Changing or adding an entry for hash `H` ONLY updates `by_hash::rules_for(c)` for `H`,
//! leaving every other shader's cache key bit-identical (`Cache: PARTIAL`).

use crate::det::HashMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::{Feed, Rule};

/// Knob 1: Compute Wave64 -> Wave32 lowering mode (`CS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaveMode {
    Default,
    WaveWide,
    WaveWideMade,
    LocalWaves,
    LanePairs,
}

impl WaveMode {
    pub(super) fn to_rule(self) -> Option<Rule> {
        match self {
            Self::Default => None,
            Self::WaveWide => Some(Rule::WaveWide),
            Self::WaveWideMade => Some(Rule::WaveWideMade),
            Self::LocalWaves => Some(Rule::LocalWaves),
            Self::LanePairs => Some(Rule::LanePairs),
        }
    }

    fn tag(self) -> u64 {
        match self {
            Self::Default => 1,
            Self::WaveWide => 2,
            Self::WaveWideMade => 3,
            Self::LocalWaves => 4,
            Self::LanePairs => 5,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "Default" | "default" => Some(Self::Default),
            "WaveWide" | "wave_wide" => Some(Self::WaveWide),
            "WaveWideMade" | "wave_wide_made" => Some(Self::WaveWideMade),
            "LocalWaves" | "local_waves" => Some(Self::LocalWaves),
            "LanePairs" | "lane_pairs" => Some(Self::LanePairs),
            _ => None,
        }
    }
}

/// Knob 2: Mesh workgroup Wave32 folding mode (`MS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MeshFoldMode {
    Off,
    V1,
    V1DynTrip,
    V2UniformHoist,
}

impl MeshFoldMode {
    fn tag(self) -> u64 {
        match self {
            Self::Off => 1,
            Self::V1 => 2,
            Self::V1DynTrip => 3,
            Self::V2UniformHoist => 4,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "Off" | "off" => Some(Self::Off),
            "V1" | "v1" => Some(Self::V1),
            "V1DynTrip" | "v1_dyn_trip" => Some(Self::V1DynTrip),
            "V2UniformHoist" | "v2_uniform_hoist" => Some(Self::V2UniformHoist),
            _ => None,
        }
    }
}

/// Knob 3: `licm()` hoisting aggressiveness (All stages).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LicmMode {
    Off,
    PureOnly,
    GuaranteedReads,
}

impl LicmMode {
    fn tag(self) -> u64 {
        match self {
            Self::Off => 1,
            Self::PureOnly => 2,
            Self::GuaranteedReads => 3,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "Off" | "off" => Some(Self::Off),
            "PureOnly" | "pure_only" => Some(Self::PureOnly),
            "GuaranteedReads" | "guaranteed_reads" => Some(Self::GuaranteedReads),
            _ => None,
        }
    }
}

/// Knob 4: `d2::pass_deschoist` loop descriptor/CBV hoisting mode (All stages).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum D2DeschoistMode {
    Off,
    HandlesOnly,
    Full,
}

impl D2DeschoistMode {
    fn tag(self) -> u64 {
        match self {
            Self::Off => 1,
            Self::HandlesOnly => 2,
            Self::Full => 3,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "Off" | "off" => Some(Self::Off),
            "HandlesOnly" | "handles_only" => Some(Self::HandlesOnly),
            "Full" | "full" => Some(Self::Full),
            _ => None,
        }
    }
}

/// Knob 5: `sink_to_lca()` sinking mode (All stages).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SinkLcaMode {
    Off,
    CbvOnly,
    Full,
}

impl SinkLcaMode {
    fn tag(self) -> u64 {
        match self {
            Self::Off => 1,
            Self::CbvOnly => 2,
            Self::Full => 3,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "Off" | "off" => Some(Self::Off),
            "CbvOnly" | "cbv_only" => Some(Self::CbvOnly),
            "Full" | "full" => Some(Self::Full),
            _ => None,
        }
    }
}

/// Knob 6: Pure load-only exit-path sinking (`ALU_sunk == 0`, strict exit-path reduction).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DemandSinkMode {
    Off,
    ExitLoadsOnly,
    CertainLoads,
}

impl DemandSinkMode {
    fn tag(self) -> u64 {
        match self {
            Self::Off => 1,
            Self::ExitLoadsOnly => 2,
            Self::CertainLoads => 3,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "Off" | "off" => Some(Self::Off),
            "ExitLoadsOnly" | "exit_loads_only" => Some(Self::ExitLoadsOnly),
            "CertainLoads" | "certain_loads" => Some(Self::CertainLoads),
            _ => None,
        }
    }
}

/// Knob 7: Native SM 6.2 `half` ALU lowering mode (All stages).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeF16Mode {
    Off,
    Basic6,
    ExpandedFma,
}

impl NativeF16Mode {
    fn tag(self) -> u64 {
        match self {
            Self::Off => 1,
            Self::Basic6 => 2,
            Self::ExpandedFma => 3,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "Off" | "off" => Some(Self::Off),
            "Basic6" | "basic6" => Some(Self::Basic6),
            "ExpandedFma" | "expanded_fma" => Some(Self::ExpandedFma),
            _ => None,
        }
    }
}

/// Knob 8: `f32 -> f16` narrowing implementation (All stages).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum F16NarrowMode {
    W6Intrinsic,
    ShortExact,
}

impl F16NarrowMode {
    fn tag(self) -> u64 {
        match self {
            Self::W6Intrinsic => 1,
            Self::ShortExact => 2,
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "W6Intrinsic" | "w6_intrinsic" => Some(Self::W6Intrinsic),
            "ShortExact" | "short_exact" => Some(Self::ShortExact),
            _ => None,
        }
    }
}

/// Per-shader pass vector.
/// `None` on any field preserves the baseline default behavior for that knob.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShaderTuneVec {
    pub wave_mode: Option<WaveMode>,
    pub mesh_fold: Option<MeshFoldMode>,
    pub licm_mode: Option<LicmMode>,
    pub d2_deschoist: Option<D2DeschoistMode>,
    pub sink_lca: Option<SinkLcaMode>,
    pub demand_sink: Option<DemandSinkMode>,
    pub native_f16: Option<NativeF16Mode>,
    pub f16_narrow: Option<F16NarrowMode>,
    /// Allowed values: `0 | 32 | 64 | 192`.
    pub load_vec_span: Option<u16>,
    /// Allowed values: `0 | 2 | 4 | 8`.
    pub promo_cap: Option<u8>,
    /// Profile input for an explicitly latency-limited sm_120 shader.
    /// Never infer a hardware allocation from IR size or a hash prefix.
    pub sm120_latency_gprs: Option<u8>,
    /// Per-shader override for wave32 pressure-aware loop hoisting (`Cache: PARTIAL`).
    /// `None` preserves the global `LARP_W32_PRESSURE_HOIST` policy without digest drift.
    pub pressure_hoist: Option<bool>,
    /// Native NVIDIA wave32 only. Absent fields inherit the W4 switches.
    pub byte_loop: Option<bool>,
    pub early_counts: Option<bool>,
}

impl ShaderTuneVec {
    const EMPTY: Self = Self {
        wave_mode: None,
        mesh_fold: None,
        licm_mode: None,
        d2_deschoist: None,
        sink_lca: None,
        demand_sink: None,
        native_f16: None,
        f16_narrow: None,
        load_vec_span: None,
        promo_cap: None,
        sm120_latency_gprs: None,
        pressure_hoist: None,
        byte_loop: None,
        early_counts: None,
    };

    fn yielding_to(mut self, explicitly_off: impl Fn(&str) -> bool) -> Self {
        if explicitly_off("LARP_E3_DEMAND_SINK") && self.demand_sink == Some(DemandSinkMode::ExitLoadsOnly) {
            self.demand_sink = None;
        }
        if explicitly_off("LARP_SINK_CERTAIN_LOADS") && self.demand_sink == Some(DemandSinkMode::CertainLoads) {
            self.demand_sink = None;
        }
        if explicitly_off("LARP_E3_MESH_FOLD_DYN")
            && matches!(self.mesh_fold, Some(MeshFoldMode::V1DynTrip | MeshFoldMode::V2UniformHoist))
        {
            self.mesh_fold = Some(MeshFoldMode::V1);
        }
        if explicitly_off("LARP_E3_NATIVE_F16_EXT") && self.native_f16 == Some(NativeF16Mode::ExpandedFma) {
            self.native_f16 = Some(NativeF16Mode::Basic6);
        }
        if explicitly_off("LARP_SHADER_SINK_LCA")
            && matches!(self.sink_lca, Some(SinkLcaMode::CbvOnly | SinkLcaMode::Full))
        {
            self.sink_lca = None;
        }
        self
    }

    pub(crate) fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Canonical digest encoding into `by_hash::rules_for` (`Cache: PARTIAL`).
    pub(super) fn feed(&self, f: &mut Feed) {
        f.u64(12);
        f.u64(self.wave_mode.map_or(0, WaveMode::tag));
        f.u64(self.mesh_fold.map_or(0, MeshFoldMode::tag));
        f.u64(self.licm_mode.map_or(0, LicmMode::tag));
        f.u64(self.d2_deschoist.map_or(0, D2DeschoistMode::tag));
        f.u64(self.sink_lca.map_or(0, SinkLcaMode::tag));
        f.u64(self.demand_sink.map_or(0, DemandSinkMode::tag));
        f.u64(self.native_f16.map_or(0, NativeF16Mode::tag));
        f.u64(self.f16_narrow.map_or(0, F16NarrowMode::tag));
        f.u64(self.load_vec_span.map_or(u64::MAX, u64::from));
        f.u64(self.promo_cap.map_or(u64::MAX, u64::from));
        if let Some(regs) = self.sm120_latency_gprs {
            f.u64(0x12000 + u64::from(regs));
            f.u64(u64::from(crate::emit::w4_cliff()));
        }
        if let Some(ph) = self.pressure_hoist {
            f.u64(0x5048_0000 + u64::from(ph));
        }
        if let Some(on) = self.byte_loop {
            f.u64(0x424c_0000 + u64::from(on));
        }
        if let Some(on) = self.early_counts {
            f.u64(0x4543_0000 + u64::from(on));
        }
    }
}

const TUNE_NO_HOIST_SHORT_F16: ShaderTuneVec = ShaderTuneVec {
    licm_mode: Some(LicmMode::Off),
    d2_deschoist: Some(D2DeschoistMode::Off),
    sink_lca: Some(SinkLcaMode::Off),
    f16_narrow: Some(F16NarrowMode::ShortExact),
    load_vec_span: Some(0),
    ..ShaderTuneVec::EMPTY
};

const TUNE_DEMAND_SINK_192: ShaderTuneVec = ShaderTuneVec {
    licm_mode: Some(LicmMode::GuaranteedReads),
    demand_sink: Some(DemandSinkMode::ExitLoadsOnly),
    load_vec_span: Some(192),
    ..ShaderTuneVec::EMPTY
};

const TUNE_NO_PRESSURE_HOIST: ShaderTuneVec = ShaderTuneVec {
    pressure_hoist: Some(false),
    ..ShaderTuneVec::EMPTY
};

const TUNE_WAVE_DEFAULT: ShaderTuneVec = ShaderTuneVec {
    wave_mode: Some(WaveMode::Default),
    ..ShaderTuneVec::EMPTY
};

const TUNE_MESH_BYTE_EARLY: ShaderTuneVec = ShaderTuneVec {
    byte_loop: Some(true),
    early_counts: Some(true),
    ..ShaderTuneVec::EMPTY
};

/// Verified compiled-in tune entries baked from `packaging/shader_tune_table.json` (verified 1:1 by unit test).
const STATIC_TUNE_TABLE: &[(u64, ShaderTuneVec)] = include!("tune_table_entries.rs");

#[derive(Default)]
struct LoadedTable {
    exact: HashMap<u64, ShaderTuneVec>,
    prefix32: HashMap<u32, ShaderTuneVec>,
    static_fallback: HashMap<u64, ShaderTuneVec>,
}

impl LoadedTable {
    fn yielding_to(mut self, explicitly_off: impl Fn(&str) -> bool) -> Self {
        for tv in self.exact.values_mut().chain(self.prefix32.values_mut()) {
            *tv = tv.yielding_to(&explicitly_off);
        }
        self.exact.retain(|_, tv| !tv.is_empty());
        self.prefix32.retain(|_, tv| !tv.is_empty());
        self
    }

    fn with_static_fallback(mut self, explicitly_off: impl Fn(&str) -> bool) -> Self {
        self.static_fallback.reserve(STATIC_TUNE_TABLE.len());
        for &(hash, tv) in STATIC_TUNE_TABLE {
            let tv = tv.yielding_to(&explicitly_off);
            if !tv.is_empty() {
                self.static_fallback.insert(hash, tv);
            }
        }
        self
    }

    fn lookup(&self, hash: u64) -> Option<ShaderTuneVec> {
        self.exact
            .get(&hash)
            .or_else(|| self.static_fallback.get(&hash))
            .or_else(|| self.prefix32.get(&((hash >> 32) as u32)))
            .copied()
    }
}

static LOADED: OnceLock<LoadedTable> = OnceLock::new();

const TUNE_JSON_NEXT_TO_EXE: &str = "shader_tune_table.json";

#[derive(Debug, PartialEq, Eq)]
struct TuneJson {
    path: PathBuf,
    next_to_exe: bool,
}

fn tune_json_disabled(raw: Option<&OsStr>) -> bool {
    turned_off(raw.and_then(OsStr::to_str))
}

fn tune_json(raw: Option<&OsStr>, exe: Option<&Path>) -> Option<TuneJson> {
    if tune_json_disabled(raw) {
        return None;
    }
    let named = |path: PathBuf| Some(TuneJson { path, next_to_exe: false });
    match raw.map(|v| v.to_str().map(str::trim).ok_or(v)) {
        Some(Err(not_unicode)) => named(PathBuf::from(not_unicode)),
        Some(Ok(v)) if !v.is_empty() => named(PathBuf::from(v)),
        _ => exe
            .and_then(Path::parent)
            .map(|dir| dir.join(TUNE_JSON_NEXT_TO_EXE))
            .filter(|p| p.is_file())
            .map(|path| TuneJson { path, next_to_exe: true }),
    }
}

fn turned_off(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn env_explicitly_off(var: &str) -> bool {
    match var {
        "LARP_SHADER_SINK_LCA" => !crate::emit::sink_lca(),
        _ => turned_off(std::env::var(var).ok().as_deref()),
    }
}

fn table_from(json: &TuneJson, text: &str, explicitly_off: impl Fn(&str) -> bool) -> Result<LoadedTable, String> {
    let table = parse_tune_json(text)?;
    let table = if json.next_to_exe { table.yielding_to(&explicitly_off) } else { table };
    Ok(table.with_static_fallback(explicitly_off))
}

fn load_table(raw: Option<&OsStr>, exe: Option<&Path>, explicitly_off: impl Fn(&str) -> bool) -> LoadedTable {
    if tune_json_disabled(raw) {
        return LoadedTable::default();
    }
    let Some(json) = tune_json(raw, exe) else {
        return LoadedTable::default().with_static_fallback(explicitly_off);
    };
    let shown = json.path.display();
    match std::fs::read_to_string(&json.path) {
        Ok(txt) => match table_from(&json, &txt, &explicitly_off) {
            Ok(tbl) => tbl,
            Err(err) => {
                eprintln!(
                    "larp-shader: failed to parse the shader tune table ({shown}): {err}; falling back to compiled-in table"
                );
                LoadedTable::default().with_static_fallback(explicitly_off)
            }
        },
        Err(err) => {
            eprintln!(
                "larp-shader: failed to read the shader tune table ({shown}): {err}; falling back to compiled-in table"
            );
            LoadedTable::default().with_static_fallback(explicitly_off)
        }
    }
}

fn loaded_table() -> &'static LoadedTable {
    LOADED.get_or_init(|| {
        let exe = std::env::current_exe().ok();
        load_table(
            std::env::var_os("LARP_SHADER_TUNE_JSON").as_deref(),
            exe.as_deref(),
            env_explicitly_off,
        )
    })
}

/// Look up the tuning vector for `hash` (exact 16-hex match, then 8-hex prefix, then static table).
pub(crate) fn tune_for(hash: u64) -> Option<ShaderTuneVec> {
    if hash == 0 {
        return None;
    }
    override_for(hash).or_else(|| loaded_table().lookup(hash).filter(|tv| !tv.is_empty()))
}

const OVERRIDES_NEXT_TO_EXE: &str = "shader_overrides";

static OVERRIDES: OnceLock<Vec<(u64, ShaderTuneVec)>> = OnceLock::new();

fn overrides_in(dir: &Path, explicitly_off: impl Fn(&str) -> bool) -> Vec<(u64, ShaderTuneVec)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))
        .collect();
    files.sort();
    let mut merged = std::collections::BTreeMap::new();
    for path in files {
        match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| parse_tune_json(&t)) {
            Ok(table) => merged.extend(table.exact.into_iter().map(|(h, tv)| (h, tv.yielding_to(&explicitly_off)))),
            Err(err) => eprintln!("larp-shader: ignoring shader override pack {}: {err}", path.display()),
        }
    }
    merged.into_iter().filter(|(h, tv)| *h != 0 && !tv.is_empty()).collect()
}

fn overrides() -> &'static [(u64, ShaderTuneVec)] {
    OVERRIDES.get_or_init(|| {
        std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|dir| dir.join(OVERRIDES_NEXT_TO_EXE)))
            .map(|dir| overrides_in(&dir, env_explicitly_off))
            .unwrap_or_default()
    })
}

pub(crate) fn override_for(hash: u64) -> Option<ShaderTuneVec> {
    let table = overrides();
    table.binary_search_by_key(&hash, |e| e.0).ok().map(|i| table[i].1)
}

/// Look up the tuning vector for the shader currently being translated on this thread.
pub(crate) fn current_tune() -> Option<ShaderTuneVec> {
    tune_for(super::current_hash())
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser for `LARP_SHADER_TUNE_JSON`
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool(bool),
    Num(i64),
    Float,
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

const MAX_DEPTH: usize = 64;

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0, depth: 0 }
    }

    fn nested(&mut self, parse: fn(&mut Self) -> Result<JVal, String>) -> Result<JVal, String> {
        if self.depth == MAX_DEPTH {
            return Err(format!("nested deeper than {MAX_DEPTH} at byte {}", self.pos));
        }
        self.depth += 1;
        let val = parse(self);
        self.depth -= 1;
        val
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JVal, String> {
        match self.peek() {
            Some(b'{') => self.nested(Self::parse_obj),
            Some(b'[') => self.nested(Self::parse_arr),
            Some(b'"') => self.parse_str().map(JVal::Str),
            Some(b't') => self.expect_lit(b"true", JVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            other => Err(format!("unexpected token {other:?} at byte {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JVal) -> Result<JVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at byte {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or("unterminated escape")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => out.push(esc as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_num(&mut self) -> Result<JVal, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        if let Ok(v) = s.parse::<i64>() {
            Ok(JVal::Num(v))
        } else if s.parse::<f64>().is_ok() {
            Ok(JVal::Float)
        } else {
            Err(format!("invalid number {s:?}"))
        }
    }

    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']' in array, got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JVal::Obj(entries));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key {k:?}"));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            entries.push((k, v));
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JVal::Obj(entries));
                }
                other => return Err(format!("expected ',' or '}}' in object, got {other:?}")),
            }
        }
    }
}

fn parse_hash_key(raw: &str) -> Option<(Option<u64>, Option<u32>)> {
    let mut s = raw.trim();
    if let Some((_, rhs)) = s.split_once(':') {
        s = rhs.trim();
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        s = hex;
    }
    if s.len() == 16 {
        u64::from_str_radix(s, 16).ok().map(|v| (Some(v), None))
    } else if s.len() == 8 {
        u32::from_str_radix(s, 16).ok().map(|v| (None, Some(v)))
    } else {
        None
    }
}

fn parse_vec(fields: &[(String, JVal)]) -> Result<ShaderTuneVec, String> {
    let mut tv = ShaderTuneVec::default();
    for (k, v) in fields {
        if matches!(v, JVal::Null) {
            continue;
        }
        match k.as_str() {
            "wave_mode" => {
                let JVal::Str(s) = v else { return Err("wave_mode must be string".into()) };
                tv.wave_mode = Some(WaveMode::parse(s).ok_or_else(|| format!("bad wave_mode {s:?}"))?);
            }
            "mesh_fold" => {
                let JVal::Str(s) = v else { return Err("mesh_fold must be string".into()) };
                tv.mesh_fold = Some(MeshFoldMode::parse(s).ok_or_else(|| format!("bad mesh_fold {s:?}"))?);
            }
            "licm_mode" => {
                let JVal::Str(s) = v else { return Err("licm_mode must be string".into()) };
                tv.licm_mode = Some(LicmMode::parse(s).ok_or_else(|| format!("bad licm_mode {s:?}"))?);
            }
            "d2_deschoist" => {
                let JVal::Str(s) = v else { return Err("d2_deschoist must be string".into()) };
                tv.d2_deschoist = Some(D2DeschoistMode::parse(s).ok_or_else(|| format!("bad d2_deschoist {s:?}"))?);
            }
            "sink_lca" => {
                let JVal::Str(s) = v else { return Err("sink_lca must be string".into()) };
                tv.sink_lca = Some(SinkLcaMode::parse(s).ok_or_else(|| format!("bad sink_lca {s:?}"))?);
            }
            "demand_sink" => {
                let JVal::Str(s) = v else { return Err("demand_sink must be string".into()) };
                tv.demand_sink = Some(DemandSinkMode::parse(s).ok_or_else(|| format!("bad demand_sink {s:?}"))?);
            }
            "native_f16" => {
                let JVal::Str(s) = v else { return Err("native_f16 must be string".into()) };
                tv.native_f16 = Some(NativeF16Mode::parse(s).ok_or_else(|| format!("bad native_f16 {s:?}"))?);
            }
            "f16_narrow" => {
                let JVal::Str(s) = v else { return Err("f16_narrow must be string".into()) };
                tv.f16_narrow = Some(F16NarrowMode::parse(s).ok_or_else(|| format!("bad f16_narrow {s:?}"))?);
            }
            "load_vec_span" => {
                let JVal::Num(n) = v else { return Err("load_vec_span must be integer".into()) };
                let n = u16::try_from(*n).map_err(|_| format!("bad load_vec_span {n}"))?;
                if !matches!(n, 0 | 32 | 64 | 192) {
                    return Err(format!("load_vec_span={n} not in {{0, 32, 64, 192}}"));
                }
                tv.load_vec_span = Some(n);
            }
            "sm120_latency_gprs" => {
                let JVal::Num(n) = v else { return Err("sm120_latency_gprs must be integer".into()) };
                tv.sm120_latency_gprs = Some(u8::try_from(*n).map_err(|_| "invalid sm_120 GPR count")?);
            }
            "promo_cap" => {
                let JVal::Num(n) = v else { return Err("promo_cap must be integer".into()) };
                let n = u8::try_from(*n).map_err(|_| format!("bad promo_cap {n}"))?;
                if !matches!(n, 0 | 2 | 4 | 8) {
                    return Err(format!("promo_cap={n} not in {{0, 2, 4, 8}}"));
                }
                tv.promo_cap = Some(n);
            }
            "byte_loop" => {
                let JVal::Bool(on) = v else { return Err("byte_loop must be bool".into()) };
                tv.byte_loop = Some(*on);
            }
            "early_counts" => {
                let JVal::Bool(on) = v else { return Err("early_counts must be bool".into()) };
                tv.early_counts = Some(*on);
            }
            "pressure_hoist" => {
                let JVal::Bool(b) = v else {
                    return Err("pressure_hoist must be bool".into());
                };
                tv.pressure_hoist = Some(*b);
            }
            // Ignore non-knob metadata keys (e.g. stage, win_us, note, source)
            _ => {}
        }
    }
    Ok(tv)
}

fn string_field<'a>(fields: &'a [(String, JVal)], key: &str) -> Option<&'a str> {
    fields.iter().find_map(|(k, v)| match v {
        JVal::Str(s) if k == key && !s.trim().is_empty() => Some(s.as_str()),
        _ => None,
    })
}

fn parse_tune_json(src: &str) -> Result<LoadedTable, String> {
    let mut p = Parser::new(src);
    let root = p.parse_val()?;
    if p.peek().is_some() {
        return Err(format!("trailing garbage at byte {}", p.pos));
    }
    let JVal::Obj(top) = root else {
        return Err("top-level JSON must be an object".into());
    };
    let entries: &[(String, JVal)] = if let Some((_, JVal::Obj(inner))) =
        top.iter().find(|(k, _)| k == "shaders")
    {
        inner.as_slice()
    } else {
        top.as_slice()
    };

    let mut tbl = LoadedTable::default();
    for (k, v) in entries {
        let Some((exact, pref)) = parse_hash_key(k) else {
            continue;
        };
        let JVal::Obj(fields) = v else {
            return Err(format!("entry for {k:?} must be an object"));
        };
        // Support nested `"knobs": { ... }` or flat fields directly on the shader object
        let knob_fields = if let Some((_, JVal::Obj(inner))) =
            fields.iter().find(|(fk, _)| fk == "knobs")
        {
            inner.as_slice()
        } else {
            fields.as_slice()
        };
        let mut tv = match parse_vec(knob_fields) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("larp-shader: ignoring malformed tune entry for {k}: {err}");
                continue;
            }
        };
        if let Some(regs) = tv.sm120_latency_gprs {
            let commit = string_field(&top, "base_commit");
            // Never apply a measured budget to a family, or silently
            // override explicit scheduling policies from a different run.
            let eligible = matches!(regs, 81..=88 | 97..=112 | 129..=152 | 169..=192)
                && exact.is_some()
                && commit.is_some_and(|s| s.len() == 40 && s.bytes().all(|x| x.is_ascii_hexdigit()))
                && string_field(fields, "measurement_commit") == commit
                && string_field(fields, "architecture") == Some("sm_120")
                && string_field(fields, "measurement_backend") == Some("D3D12")
                && string_field(fields, "driver").is_some()
                && string_field(fields, "switches").is_some()
                && !matches!(tv.licm_mode, Some(LicmMode::GuaranteedReads))
                && !matches!(tv.sink_lca, Some(SinkLcaMode::Full | SinkLcaMode::CbvOnly))
                && tv.demand_sink != Some(DemandSinkMode::Off);
            if !eligible {
                eprintln!("larp-shader: ignoring ineligible sm_120 budget for {k}");
                tv.sm120_latency_gprs = None;
            }
        }
        if tv.is_empty() {
            continue;
        }
        if let Some(h) = exact {
            tbl.exact.insert(h, tv);
        } else if let Some(p32) = pref {
            tbl.prefix32.insert(p32, tv);
        }
    }
    Ok(tbl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_packs_merge_by_file_order_and_skip_what_does_not_parse() {
        let dir = std::env::temp_dir().join(format!("larp-overrides-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.json"), r#"{"1111111122222222":{"wave_mode":"LanePairs"},"3333333344444444":{"licm_mode":"PureOnly"}}"#).unwrap();
        std::fs::write(dir.join("b.json"), r#"{"1111111122222222":{"wave_mode":"WaveWide"},"55555555":{"licm_mode":"PureOnly"}}"#).unwrap();
        std::fs::write(dir.join("c.json"), "{not json").unwrap();
        std::fs::write(dir.join("d.txt"), r#"{"6666666677777777":{"licm_mode":"PureOnly"}}"#).unwrap();
        let got = overrides_in(&dir, |_| false);
        let _ = std::fs::remove_dir_all(&dir);
        let hashes: Vec<u64> = got.iter().map(|e| e.0).collect();
        assert_eq!(hashes, [0x1111111122222222, 0x3333333344444444]);
        assert_eq!(got[0].1.wave_mode, Some(WaveMode::WaveWide));
        assert_eq!(got[1].1.licm_mode, Some(LicmMode::PureOnly));
        assert!(overrides_in(Path::new("/nonexistent/larp/overrides"), |_| false).is_empty());
    }

    #[test]
    fn blackwell_profiles_require_exact_keys_and_fit_in_one_byte() {
        let sample = r#"{"base_commit":"1111111111111111111111111111111111111111","shaders":{
            "1111111122222222":{"knobs":{"sm120_latency_gprs":134,"licm_mode":"PureOnly"},
            "measurement_commit":"1111111111111111111111111111111111111111",
            "architecture":"sm_120","driver":"test","switches":"default","measurement_backend":"D3D12"}
        }}"#;
        let key = 0x1111111122222222;
        assert_eq!(parse_tune_json(sample).unwrap().lookup(key).unwrap().sm120_latency_gprs, Some(134));
        for invalid in [
            sample.replace("1111111122222222", "11111111"),
            sample.replace("PureOnly", "GuaranteedReads"),
            sample.replace("134", "153"),
            sample.replace("D3D12", "Vulkan"),
            sample.replacen("11111111111111111111", "22222222222222222222", 1),
        ] {
            let v = parse_tune_json(&invalid).unwrap().lookup(key).unwrap();
            assert_eq!(v.sm120_latency_gprs, None);
            assert!(v.licm_mode.is_some());
        }
        assert!(parse_tune_json(&sample.replace("134", "256")).unwrap().lookup(key).is_none());
    }

    #[test]
    fn clean_101_table_loads_all_exact_overrides() {
        let table = parse_tune_json(include_str!("../../../shader_tune_table_w4.json")).unwrap();
        assert!(table.prefix32.is_empty());
        assert_eq!(table.exact.len(), 92);
        let meshes = table.exact.values().filter(|t| t.byte_loop == Some(true) && t.early_counts == Some(true));
        assert_eq!(meshes.count(), 78);
        assert_eq!(table.exact.values().filter(|t| t.pressure_hoist == Some(false)).count(), 10);
        assert_eq!(table.lookup(0x9938c251a313fe28).unwrap().demand_sink, Some(DemandSinkMode::ExitLoadsOnly));
    }

    #[test]
    fn tune_json_is_the_named_file_or_the_one_next_to_the_exe_unless_turned_off() {
        let scratch = FreshDir::new();
        let dir = &scratch.0;
        let exe = dir.join("larp.exe");
        let next_to = dir.join(TUNE_JSON_NEXT_TO_EXE);
        let found = |path: &Path| Some(TuneJson { path: path.to_path_buf(), next_to_exe: true });
        let named = |path: &str| Some(TuneJson { path: PathBuf::from(path), next_to_exe: false });
        assert_eq!(tune_json(None, Some(&exe)), None);
        std::fs::write(&next_to, "{}").unwrap();
        assert_eq!(tune_json(None, Some(&exe)), found(&next_to));
        assert_eq!(tune_json(Some(OsStr::new("  ")), Some(&exe)), found(&next_to));
        assert_eq!(tune_json(Some(OsStr::new("0")), Some(&exe)), None);
        assert_eq!(tune_json(Some(OsStr::new(" OFF ")), Some(&exe)), None);
        assert_eq!(tune_json(Some(OsStr::new(" other.json ")), Some(&exe)), named("other.json"));
        assert_eq!(tune_json(None, None), None);
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            let unpaired = std::ffi::OsString::from_wide(&[u16::from(b'x'), 0xD800]);
            assert_eq!(tune_json(Some(unpaired.as_os_str()), Some(&exe)), Some(TuneJson { path: PathBuf::from(&unpaired), next_to_exe: false }));
        }
    }

    const EVERY_SWITCHED_KNOB_ON: &str = r#"{"shaders": {
        "0x0123456789abcdef": {"mesh_fold": "V1DynTrip", "sink_lca": "CbvOnly", "demand_sink": "ExitLoadsOnly", "native_f16": "ExpandedFma", "licm_mode": "Off"},
        "0x89abcdef": {"mesh_fold": "V2UniformHoist", "sink_lca": "Full", "demand_sink": "ExitLoadsOnly", "native_f16": "ExpandedFma"}
    }}"#;
    const EXACT: u64 = 0x0123_4567_89ab_cdef;
    const BY_PREFIX: u64 = 0x89ab_cdef_0000_0001;

    fn found_next_to_exe(explicitly_off: impl Fn(&str) -> bool) -> LoadedTable {
        let json = TuneJson { path: PathBuf::from(TUNE_JSON_NEXT_TO_EXE), next_to_exe: true };
        table_from(&json, EVERY_SWITCHED_KNOB_ON, explicitly_off).unwrap()
    }

    #[test]
    fn a_table_found_next_to_the_exe_yields_to_each_switch_turned_off() {
        const SWITCHES: [&str; 4] =
            ["LARP_E3_DEMAND_SINK", "LARP_E3_MESH_FOLD_DYN", "LARP_E3_NATIVE_F16_EXT", "LARP_SHADER_SINK_LCA"];
        let as_written = found_next_to_exe(|_| false);
        let all_off = found_next_to_exe(|var| SWITCHES.contains(&var));
        let yielded = ShaderTuneVec {
            mesh_fold: Some(MeshFoldMode::V1),
            native_f16: Some(NativeF16Mode::Basic6),
            ..ShaderTuneVec::default()
        };
        assert_eq!(all_off.lookup(EXACT), Some(ShaderTuneVec { licm_mode: Some(LicmMode::Off), ..yielded }));
        assert_eq!(all_off.lookup(BY_PREFIX), Some(yielded));
        let only = |switch: &str, from: ShaderTuneVec, rest: ShaderTuneVec| ShaderTuneVec {
            demand_sink: if switch == SWITCHES[0] { from.demand_sink } else { rest.demand_sink },
            mesh_fold: if switch == SWITCHES[1] { from.mesh_fold } else { rest.mesh_fold },
            native_f16: if switch == SWITCHES[2] { from.native_f16 } else { rest.native_f16 },
            sink_lca: if switch == SWITCHES[3] { from.sink_lca } else { rest.sink_lca },
            ..rest
        };
        for switch in SWITCHES {
            let one_off = found_next_to_exe(|var| var == switch);
            for hash in [EXACT, BY_PREFIX] {
                let written = as_written.lookup(hash).unwrap();
                let masked = one_off.lookup(hash).unwrap();
                assert_ne!(masked, written, "{switch} off changes shader {hash:#x}");
                assert_eq!(masked, only(switch, all_off.lookup(hash).unwrap(), written), "{switch} off, shader {hash:#x}");
            }
        }
    }

    #[test]
    fn a_switch_is_turned_off_only_by_one_of_the_four_off_spellings() {
        for off in ["0", "off", " OFF ", "false", "False", "no", "NO"] {
            assert!(turned_off(Some(off)), "{off:?}");
        }
        for not_off in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes"), Some("nope")] {
            assert!(!turned_off(not_off), "{not_off:?}");
        }
    }

    #[test]
    fn an_exact_entry_left_empty_by_a_switch_gives_way_to_its_prefix_entry() {
        let text = r#"{"01234567": {"native_f16": "Off"}, "0123456789abcdef": {"demand_sink": "ExitLoadsOnly"}}"#;
        let json = TuneJson { path: PathBuf::from(TUNE_JSON_NEXT_TO_EXE), next_to_exe: true };
        let table = table_from(&json, text, |var| var == "LARP_E3_DEMAND_SINK").unwrap();
        let prefix_only = ShaderTuneVec { native_f16: Some(NativeF16Mode::Off), ..ShaderTuneVec::default() };
        assert_eq!(table.lookup(EXACT), Some(prefix_only));
    }

    #[test]
    fn an_entry_asks_for_the_certain_load_sink_until_its_switch_reads_off() {
        let text = r#"{"0123456789abcdef": {"demand_sink": "CertainLoads"}}"#;
        let json = TuneJson { path: PathBuf::from(TUNE_JSON_NEXT_TO_EXE), next_to_exe: true };
        let asked = ShaderTuneVec { demand_sink: Some(DemandSinkMode::CertainLoads), ..ShaderTuneVec::default() };
        let as_written = table_from(&json, text, |_| false).unwrap();
        assert_eq!(as_written.lookup(EXACT), Some(asked));
        let other_switch_off = table_from(&json, text, |var| var == "LARP_E3_DEMAND_SINK").unwrap();
        assert_eq!(other_switch_off.lookup(EXACT), Some(asked));
        let switched_off = table_from(&json, text, |var| var == "LARP_SINK_CERTAIN_LOADS").unwrap();
        assert_eq!(switched_off.lookup(EXACT), None);
    }

    #[test]
    fn a_found_table_yields_sink_lca_exactly_when_sink_lca_reads_off() {
        let json = TuneJson { path: PathBuf::from(TUNE_JSON_NEXT_TO_EXE), next_to_exe: true };
        let table = table_from(&json, EVERY_SWITCHED_KNOB_ON, env_explicitly_off).unwrap();
        let from_table = table.lookup(EXACT).unwrap().sink_lca;
        assert_eq!(from_table.is_none(), !crate::emit::sink_lca(), "{:?}", std::env::var("LARP_SHADER_SINK_LCA"));
    }

    #[test]
    fn every_sink_lca_spelling_yields_a_found_table_exactly_when_sink_lca_reads_off() {
        let (_, here) = module_path!().split_once("::").unwrap();
        let inner = format!("{here}::a_found_table_yields_sink_lca_exactly_when_sink_lca_reads_off");
        for spelling in [None, Some("0"), Some("off"), Some("OFF"), Some(" false "), Some("False"), Some("no"), Some("NO"), Some("1")] {
            let mut run = std::process::Command::new(std::env::current_exe().unwrap());
            run.args([inner.as_str(), "--exact", "--test-threads=1"]);
            match spelling {
                Some(raw) => run.env("LARP_SHADER_SINK_LCA", raw),
                None => run.env_remove("LARP_SHADER_SINK_LCA"),
            };
            let out = run.output().unwrap();
            let said = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && said.contains("1 passed"), "{spelling:?}: {said}");
        }
    }

    #[test]
    fn a_named_table_is_used_as_written_whatever_the_switches_say() {
        let every_switch_off = |_: &str| true;
        let json = TuneJson { path: PathBuf::from("named.json"), next_to_exe: false };
        let named = table_from(&json, EVERY_SWITCHED_KNOB_ON, every_switch_off).unwrap();
        let as_written = parse_tune_json(EVERY_SWITCHED_KNOB_ON).unwrap();
        for hash in [EXACT, BY_PREFIX] {
            assert_eq!(named.lookup(hash), as_written.lookup(hash));
        }
        assert_eq!(
            as_written.lookup(EXACT),
            Some(ShaderTuneVec {
                mesh_fold: Some(MeshFoldMode::V1DynTrip),
                sink_lca: Some(SinkLcaMode::CbvOnly),
                demand_sink: Some(DemandSinkMode::ExitLoadsOnly),
                native_f16: Some(NativeF16Mode::ExpandedFma),
                licm_mode: Some(LicmMode::Off),
                ..ShaderTuneVec::default()
            })
        );
    }

    #[test]
    fn a_table_nested_past_the_limit_is_refused_instead_of_overflowing_the_stack() {
        let nested = |depth: usize| format!("{{\"note\": {}{}, \"shaders\": {{}}}}", "[".repeat(depth), "]".repeat(depth));
        assert!(parse_tune_json(&nested(MAX_DEPTH - 1)).is_ok());
        let err = parse_tune_json(&nested(MAX_DEPTH)).err().expect("one level too deep");
        assert!(err.starts_with("nested deeper than 64"), "{err}");
        let err = parse_tune_json(&nested(1_000_000)).err().expect("a million levels");
        assert!(err.starts_with("nested deeper than 64"), "{err}");
    }

    struct FreshDir(PathBuf);

    impl FreshDir {
        fn new() -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            (0..64)
                .find_map(|n| {
                    let dir = std::env::temp_dir()
                        .join(format!("larp-tune-next-to-exe-{}-{stamp}-{n}", std::process::id()));
                    std::fs::create_dir(&dir).ok().map(|()| Self(dir))
                })
                .expect("a fresh temp dir")
        }
    }

    impl Drop for FreshDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn parse_flat_and_enveloped_json_and_cache_isolation() {
        let js = r#"{
            "version": 1,
            "shaders": {
                "b7a81f5b": {
                    "mesh_fold": "Off",
                    "licm_mode": "PureOnly",
                    "d2_deschoist": "HandlesOnly",
                    "f16_narrow": "W6Intrinsic",
                    "load_vec_span": 32,
                    "promo_cap": 0
                },
                "4a399c41deadbeef": {
                    "knobs": {
                        "native_f16": "Off",
                        "sink_lca": "CbvOnly",
                        "demand_sink": "ExitLoadsOnly",
                        "wave_mode": "WaveWide"
                    },
                    "note": "pilot test"
                }
            }
        }"#;
        let tbl = parse_tune_json(js).expect("parse ok");
        let tv1 = tbl.lookup(0xb7a8_1f5b_1234_5678).expect("prefix match");
        assert_eq!(tv1.mesh_fold, Some(MeshFoldMode::Off));
        assert_eq!(tv1.licm_mode, Some(LicmMode::PureOnly));
        assert_eq!(tv1.d2_deschoist, Some(D2DeschoistMode::HandlesOnly));
        assert_eq!(tv1.f16_narrow, Some(F16NarrowMode::W6Intrinsic));
        assert_eq!(tv1.load_vec_span, Some(32));
        assert_eq!(tv1.promo_cap, Some(0));

        let tv2 = tbl.lookup(0x4a39_9c41_dead_beef).expect("exact match");
        assert_eq!(tv2.native_f16, Some(NativeF16Mode::Off));
        assert_eq!(tv2.sink_lca, Some(SinkLcaMode::CbvOnly));
        assert_eq!(tv2.demand_sink, Some(DemandSinkMode::ExitLoadsOnly));
        assert_eq!(tv2.wave_mode, Some(WaveMode::WaveWide));

        // Unrelated hash must get None (Cache: PARTIAL isolation!)
        assert_eq!(tbl.lookup(0x1111_2222_3333_4444), None);

        // Distinct vectors must yield distinct Feed digests
        let mut f1 = Feed(blake3::Hasher::new());
        tv1.feed(&mut f1);
        let mut f2 = Feed(blake3::Hasher::new());
        tv2.feed(&mut f2);
        assert_ne!(f1.0.finalize().as_bytes(), f2.0.finalize().as_bytes());
    }

    #[test]
    fn rejects_out_of_domain_span_or_promo_cap_without_poisoning_other_hashes() {
        let mixed = r#"{
            "b7a81f5b": {"load_vec_span": 99},
            "4a399c41": {"promo_cap": 2.9},
            "59b1ba49": {"native_f16": "Off"}
        }"#;
        let tbl = parse_tune_json(mixed).expect("valid root with isolated bad entries");
        assert_eq!(tbl.lookup(0xb7a8_1f5b_0000_0000), None);
        assert_eq!(tbl.lookup(0x4a39_9c41_0000_0000), None);
        assert_eq!(
            tbl.lookup(0x59b1_ba49_0000_0000).and_then(|v| v.native_f16),
            Some(NativeF16Mode::Off)
        );
    }

    #[test]
    fn mesh_switches_have_distinct_partial_cache_tags() {
        let tbl = parse_tune_json(r#"{"shaders":{
            "0123456789abcdef":{"knobs":{"early_counts":true,"byte_loop":false}},
            "1111111111111111":{"byte_loop":1},
            "2222222222222222":{"early_counts":"false"}
        }}"#).unwrap();
        let tv = tbl.lookup(0x0123_4567_89ab_cdef).unwrap();
        assert_eq!((tv.byte_loop, tv.early_counts), (Some(false), Some(true)));
        assert!(tbl.lookup(0x1111_1111_1111_1111).is_none());
        assert!(tbl.lookup(0x2222_2222_2222_2222).is_none());
        let mut digests = Vec::new();
        for byte_loop in [None, Some(false), Some(true)] {
            for early_counts in [None, Some(false), Some(true)] {
                let mut f = Feed(blake3::Hasher::new());
                ShaderTuneVec { byte_loop, early_counts, ..Default::default() }.feed(&mut f);
                let digest = f.0.finalize();
                assert!(!digests.contains(&digest));
                digests.push(digest);
            }
        }
    }

    #[test]
    fn pressure_hoist_override_parses_and_preserves_partial_cache_digest() {
        let raw = r#"{
            "shaders": {
                "0123456789abcdef": { "pressure_hoist": true },
                "fedcba9876543210": { "pressure_hoist": false },
                "1111111111111111": { "licm_mode": "off" },
                "2222222222222222": { "pressure_hoist": "bad" }
            }
        }"#;
        let tbl = parse_tune_json(raw).expect("valid JSON");
        assert_eq!(
            tbl.lookup(0x0123_4567_89ab_cdef),
            Some(ShaderTuneVec { pressure_hoist: Some(true), ..ShaderTuneVec::default() })
        );
        assert_eq!(
            tbl.lookup(0xfedc_ba98_7654_3210),
            Some(ShaderTuneVec { pressure_hoist: Some(false), ..ShaderTuneVec::default() })
        );
        assert_eq!(
            tbl.lookup(0x1111_1111_1111_1111),
            Some(ShaderTuneVec { licm_mode: Some(LicmMode::Off), ..ShaderTuneVec::default() })
        );
        assert_eq!(tbl.lookup(0x2222_2222_2222_2222), None);

        let digest_of = |tv: ShaderTuneVec| {
            let mut f = Feed(blake3::Hasher::new());
            tv.feed(&mut f);
            *f.0.finalize().as_bytes()
        };
        let d_none = digest_of(ShaderTuneVec::default());
        let d_true = digest_of(ShaderTuneVec { pressure_hoist: Some(true), ..ShaderTuneVec::default() });
        let d_false = digest_of(ShaderTuneVec { pressure_hoist: Some(false), ..ShaderTuneVec::default() });
        assert_ne!(d_none, d_true);
        assert_ne!(d_none, d_false);
        assert_ne!(d_true, d_false);
    }

    #[test]
    fn static_tune_table_matches_packaging_json_1_to_1() {
        let packaging_raw = include_str!("../../../../../packaging/shader_tune_table.json");
        let crate_raw = include_str!("../../../shader_tune_table_w4.json");
        assert_eq!(packaging_raw, crate_raw, "packaging and crate tune tables must stay identical");

        let parsed = parse_tune_json(packaging_raw).expect("packaging shader_tune_table.json must parse");
        assert!(parsed.prefix32.is_empty());
        assert_eq!(STATIC_TUNE_TABLE.len(), 92);
        assert_eq!(parsed.exact.len(), STATIC_TUNE_TABLE.len());

        let mut seen = HashMap::default();
        for &(hash, tv) in STATIC_TUNE_TABLE {
            assert!(
                seen.insert(hash, tv).is_none(),
                "duplicate hash {hash:016x} in STATIC_TUNE_TABLE"
            );
            assert!(!tv.is_empty(), "empty tune vector for {hash:016x}");
            assert_eq!(
                parsed.exact.get(&hash).copied(),
                Some(tv),
                "mismatch for hash {hash:016x}"
            );
        }
        assert_eq!(seen.len(), parsed.exact.len());
    }

    #[test]
    fn three_entry_next_to_exe_json_falls_back_to_all_92_static_entries_with_yielding() {
        let scratch = FreshDir::new();
        let exe = scratch.0.join("larp.exe");
        let next_to = scratch.0.join(TUNE_JSON_NEXT_TO_EXE);
        let legacy_3 = r#"{
            "schema": "larp.shader_tune_table.v1",
            "version": 1,
            "shaders": {
                "5e197ce95da2d6ad": {
                    "knobs": {
                        "licm_mode": "Off",
                        "d2_deschoist": "Off",
                        "sink_lca": "Off",
                        "f16_narrow": "ShortExact",
                        "load_vec_span": 0
                    }
                },
                "6697dff15287e544": {
                    "knobs": {
                        "licm_mode": "Off",
                        "d2_deschoist": "Off",
                        "sink_lca": "Off",
                        "f16_narrow": "ShortExact",
                        "load_vec_span": 0
                    }
                },
                "9938c251a313fe28": {
                    "knobs": {
                        "licm_mode": "GuaranteedReads",
                        "demand_sink": "ExitLoadsOnly",
                        "load_vec_span": 192
                    }
                }
            }
        }"#;
        std::fs::write(&next_to, legacy_3).unwrap();

        let full = load_table(None, Some(&exe), |_| false);
        assert_eq!(full.exact.len(), 3);
        for &(hash, expected) in STATIC_TUNE_TABLE {
            assert_eq!(full.lookup(hash), Some(expected), "hash {hash:016x}");
        }
        assert_eq!(full.lookup(0x1111_2222_3333_4444), None);

        // Absent JSON next to exe also resolves all 92 static entries and applies yielding_to.
        let absent_exe = scratch.0.join("empty_dir").join("larp.exe");
        let static_only_yielded = load_table(None, Some(&absent_exe), |var| var == "LARP_E3_DEMAND_SINK");
        assert!(static_only_yielded.exact.is_empty());
        let expected_9938_yielded = ShaderTuneVec {
            licm_mode: Some(LicmMode::GuaranteedReads),
            demand_sink: None,
            load_vec_span: Some(192),
            ..ShaderTuneVec::EMPTY
        };
        assert_eq!(static_only_yielded.lookup(0x9938_c251_a313_fe28), Some(expected_9938_yielded));

        // 3-entry JSON next to exe with LARP_E3_DEMAND_SINK=0 yields both JSON and static fallback.
        let legacy_yielded = load_table(None, Some(&exe), |var| var == "LARP_E3_DEMAND_SINK");
        assert_eq!(legacy_yielded.lookup(0x9938_c251_a313_fe28), Some(expected_9938_yielded));
        for &(hash, expected) in STATIC_TUNE_TABLE {
            let want = expected.yielding_to(|var| var == "LARP_E3_DEMAND_SINK");
            assert_eq!(legacy_yielded.lookup(hash), Some(want), "yielded hash {hash:016x}");
        }

        // Next-to-exe JSON override beats static for its hash while still yielding to env switches.
        std::fs::write(
            &next_to,
            r#"{"shaders":{"5e197ce95da2d6ad":{"demand_sink":"ExitLoadsOnly","load_vec_span":64}}}"#,
        )
        .unwrap();
        let next_override = load_table(None, Some(&exe), |var| var == "LARP_E3_DEMAND_SINK");
        assert_eq!(
            next_override.lookup(0x5e19_7ce9_5da2_d6ad),
            Some(ShaderTuneVec { load_vec_span: Some(64), ..ShaderTuneVec::EMPTY })
        );
        assert_eq!(next_override.lookup(0x9938_c251_a313_fe28), Some(expected_9938_yielded));
    }

    #[test]
    fn named_json_overrides_exact_static_exact_beats_prefix_and_errors_fall_back() {
        let scratch = FreshDir::new();
        let named_path = scratch.0.join("override.json");
        let named_json = r#"{
            "shaders": {
                "9938c251a313fe28": {
                    "demand_sink": "ExitLoadsOnly",
                    "load_vec_span": 64
                },
                "89771a8c": {
                    "licm_mode": "Off"
                }
            }
        }"#;
        std::fs::write(&named_path, named_json).unwrap();

        let tbl = load_table(Some(named_path.as_os_str()), None, |var| var == "LARP_E3_DEMAND_SINK");
        // Named exact entry is used as written (not yielded to env off switches) and overrides static.
        assert_eq!(
            tbl.lookup(0x9938_c251_a313_fe28),
            Some(ShaderTuneVec {
                demand_sink: Some(DemandSinkMode::ExitLoadsOnly),
                load_vec_span: Some(64),
                ..ShaderTuneVec::EMPTY
            })
        );
        // Static exact entry (89771a8c9b01b095) beats JSON prefix32 ("89771a8c") just like full JSON.
        assert_eq!(tbl.lookup(0x8977_1a8c_9b01_b095), Some(TUNE_MESH_BYTE_EARLY));
        // Unlisted hash sharing the prefix hits the JSON prefix32 entry.
        assert_eq!(
            tbl.lookup(0x8977_1a8c_0000_0001),
            Some(ShaderTuneVec { licm_mode: Some(LicmMode::Off), ..ShaderTuneVec::EMPTY })
        );
        // Remaining 91 static hashes fall back cleanly.
        for &(hash, expected) in STATIC_TUNE_TABLE {
            if hash == 0x9938_c251_a313_fe28 {
                continue;
            }
            assert_eq!(tbl.lookup(hash), Some(expected), "hash {hash:016x}");
        }

        // Missing or corrupt named file falls back to all 92 static entries (yielded).
        let missing_path = scratch.0.join("does_not_exist.json");
        let corrupt_path = scratch.0.join("corrupt.json");
        std::fs::write(&corrupt_path, "{").unwrap();
        for bad_path in [&missing_path, &corrupt_path] {
            let fallback = load_table(Some(bad_path.as_os_str()), None, |var| var == "LARP_E3_DEMAND_SINK");
            for &(hash, expected) in STATIC_TUNE_TABLE {
                let want = expected.yielding_to(|var| var == "LARP_E3_DEMAND_SINK");
                assert_eq!(fallback.lookup(hash), Some(want), "bad_path={bad_path:?} hash {hash:016x}");
            }
        }
    }

    #[test]
    fn explicit_zero_or_off_disables_all_92_static_entries() {
        let scratch = FreshDir::new();
        let exe = scratch.0.join("larp.exe");
        std::fs::write(
            scratch.0.join(TUNE_JSON_NEXT_TO_EXE),
            include_str!("../../../../../packaging/shader_tune_table.json"),
        )
        .unwrap();

        for off in ["0", "off", "OFF", " OFF ", " 0 ", "false", "no"] {
            let tbl = load_table(Some(OsStr::new(off)), Some(&exe), |_| false);
            for &(hash, _) in STATIC_TUNE_TABLE {
                assert_eq!(tbl.lookup(hash), None, "off={off:?} must disable {hash:016x}");
            }
        }
    }

    #[test]
    fn tune_for_subprocess_respects_env_disable_and_default_static_table() {
        if let Ok(mode) = std::env::var("LARP_TEST_STATIC_TUNE_MODE") {
            match mode.as_str() {
                "off" => {
                    for &(hash, _) in STATIC_TUNE_TABLE {
                        assert_eq!(tune_for(hash), None, "expected None for {hash:016x}");
                    }
                }
                "default" => {
                    for &(hash, expected) in STATIC_TUNE_TABLE {
                        assert_eq!(tune_for(hash), Some(expected), "expected static for {hash:016x}");
                    }
                    assert_eq!(tune_for(0x1111_2222_3333_4444), None);
                }
                "demand_sink_off" => {
                    for &(hash, expected) in STATIC_TUNE_TABLE {
                        let want = expected.yielding_to(|var| var == "LARP_E3_DEMAND_SINK");
                        assert_eq!(tune_for(hash), Some(want), "expected yielded static for {hash:016x}");
                    }
                }
                other => panic!("unexpected mode {other}"),
            }
            return;
        }

        let (_, here) = module_path!().split_once("::").unwrap();
        let inner = format!("{here}::tune_for_subprocess_respects_env_disable_and_default_static_table");
        let cases: &[(&str, Option<&str>, Option<&str>)] = &[
            ("off", Some("0"), None),
            ("off", Some("off"), None),
            ("off", Some(" OFF "), None),
            ("off", Some("false"), None),
            ("off", Some("no"), None),
            ("default", None, None),
            ("demand_sink_off", None, Some("0")),
        ];
        for &(mode, tune_env, demand_sink_env) in cases {
            let mut run = std::process::Command::new(std::env::current_exe().unwrap());
            run.args([inner.as_str(), "--exact", "--test-threads=1"]);
            run.env("LARP_TEST_STATIC_TUNE_MODE", mode);
            for var in ["LARP_SHADER_SINK_LCA", "LARP_E3_MESH_FOLD_DYN", "LARP_E3_NATIVE_F16_EXT"] {
                run.env_remove(var);
            }
            match tune_env {
                Some(v) => run.env("LARP_SHADER_TUNE_JSON", v),
                None => run.env_remove("LARP_SHADER_TUNE_JSON"),
            };
            match demand_sink_env {
                Some(v) => run.env("LARP_E3_DEMAND_SINK", v),
                None => run.env_remove("LARP_E3_DEMAND_SINK"),
            };
            let out = run.output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "mode={mode} tune_env={tune_env:?} demand_sink_env={demand_sink_env:?}: stdout={stdout} stderr={stderr}"
            );
        }
    }
}
