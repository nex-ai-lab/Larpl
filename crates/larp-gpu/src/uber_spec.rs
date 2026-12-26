use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use crate::uber_guard::{ConstAssumption, ConstAssumptions, ConstKind};

pub(crate) const SPEC_ENV: &str = "LARP_UBER_CONSTS_SPEC";
pub(crate) const MIN_DRAWS_ENV: &str = "LARP_UBER_CONSTS_MIN_DRAWS";
pub(crate) const SINGLE_WORD_ONLY_ENV: &str = "LARP_UBER_SINGLE_WORD_ONLY";
pub(crate) const MAX_WORDS_PER_HASH_ENV: &str = "LARP_UBER_MAX_WORDS_PER_HASH";
pub(crate) const DEFAULT_MIN_DRAWS: u64 = 10;
pub(crate) const MAX_ASSUMPTIONS_PER_HASH: usize = 8;
const DOMINANT_PERCENT: u64 = 95;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Record {
    pub(crate) hash: String,
    pub(crate) stage: String,
    pub(crate) kind: ConstKind,
    pub(crate) slot: u8,
    pub(crate) ud_index: u8,
    pub(crate) entry_idx: u16,
    pub(crate) cbv_byte_off: u32,
    pub(crate) total_draws: u64,
    pub(crate) gpu_written_skipped: u64,
    pub(crate) unmapped_or_oob: u64,
    pub(crate) values: Vec<(u32, u64)>,
    pub(crate) overflow_draws: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Json {
    Str(String),
    Num(u64),
    List(Vec<Json>),
}

struct Cursor<'a> {
    s: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn skip_ws(&mut self) {
        while self.at < self.s.len() && self.s[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.skip_ws();
        if self.s.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected `{}` at byte {}", c as char, self.at))
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.s.get(self.at).copied()
    }

    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let start = self.at;
        while self.at < self.s.len() && self.s[self.at] != b'"' {
            if self.s[self.at] == b'\\' {
                return Err(format!("escape at byte {}", self.at));
            }
            self.at += 1;
        }
        let text = std::str::from_utf8(&self.s[start..self.at]).map_err(|e| e.to_string())?.to_owned();
        self.eat(b'"')?;
        Ok(text)
    }

    fn value(&mut self) -> Result<Json, String> {
        match self.peek() {
            Some(b'"') => self.string().map(Json::Str),
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.at += 1;
                    return Ok(Json::List(items));
                }
                loop {
                    items.push(self.value()?);
                    match self.peek() {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::List(items));
                        }
                        _ => return Err(format!("expected `,` or `]` at byte {}", self.at)),
                    }
                }
            }
            Some(c) if c.is_ascii_digit() => {
                let start = self.at;
                while self.at < self.s.len() && self.s[self.at].is_ascii_digit() {
                    self.at += 1;
                }
                std::str::from_utf8(&self.s[start..self.at])
                    .ok()
                    .and_then(|t| t.parse().ok())
                    .map(Json::Num)
                    .ok_or_else(|| format!("number out of range at byte {start}"))
            }
            _ => Err(format!("unexpected value at byte {}", self.at)),
        }
    }

    fn object(&mut self) -> Result<BTreeMap<String, Json>, String> {
        self.eat(b'{')?;
        let mut fields = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(fields);
        }
        loop {
            let key = self.string()?;
            self.eat(b':')?;
            let value = self.value()?;
            if fields.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate key `{key}`"));
            }
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    break;
                }
                _ => return Err(format!("expected `,` or `}}` at byte {}", self.at)),
            }
        }
        self.skip_ws();
        if self.at != self.s.len() {
            return Err(format!("trailing bytes at {}", self.at));
        }
        Ok(fields)
    }
}

fn num<T: TryFrom<u64>>(fields: &BTreeMap<String, Json>, key: &str) -> Result<T, String> {
    match fields.get(key) {
        Some(Json::Num(n)) => T::try_from(*n).map_err(|_| format!("`{key}` out of range")),
        Some(_) => Err(format!("`{key}` is not a number")),
        None => Err(format!("missing `{key}`")),
    }
}

fn text(fields: &BTreeMap<String, Json>, key: &str) -> Result<String, String> {
    match fields.get(key) {
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(_) => Err(format!("`{key}` is not a string")),
        None => Err(format!("missing `{key}`")),
    }
}

pub(crate) fn parse_line(line: &str) -> Result<Record, String> {
    let fields = Cursor { s: line.trim().as_bytes(), at: 0 }.object()?;
    if fields.contains_key("schema") && text(&fields, "schema")? != "larp-w11-v1" {
        return Err("unsupported W11 profile schema".to_owned());
    }
    let hash = text(&fields, "hash")?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("`hash` `{hash}` is not 16 hex digits"));
    }
    let kind = match text(&fields, "source_kind")?.as_str() {
        "cbv" => ConstKind::Cbv,
        "ud" => ConstKind::Ud,
        other => return Err(format!("`source_kind` `{other}` is neither cbv nor ud")),
    };
    let values = match fields.get("unique_values_capped_8") {
        Some(Json::List(pairs)) => pairs
            .iter()
            .map(|pair| match pair {
                Json::List(p) => match p.as_slice() {
                    [Json::Num(v), Json::Num(c)] => {
                        Ok((u32::try_from(*v).map_err(|_| "value out of range".to_owned())?, *c))
                    }
                    _ => Err("a value pair is not [value,count]".to_owned()),
                },
                _ => Err("a value pair is not a list".to_owned()),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err("missing `unique_values_capped_8`".to_owned()),
    };
    Ok(Record {
        hash: hash.to_ascii_lowercase(),
        stage: text(&fields, "stage")?,
        kind,
        slot: num(&fields, "slot")?,
        ud_index: num(&fields, "ud_index")?,
        entry_idx: num(&fields, "entry_idx")?,
        cbv_byte_off: num(&fields, "cbv_byte_off")?,
        total_draws: num(&fields, "total_draws")?,
        gpu_written_skipped: num(&fields, "gpu_written_skipped")?,
        unmapped_or_oob: num(&fields, "unmapped_or_oob")?,
        values,
        overflow_draws: num(&fields, "overflow_draws")?,
    })
}

fn admitted_with_count(r: &Record, min_draws: u64) -> Option<(u32, u64)> {
    if r.gpu_written_skipped != 0 || r.total_draws < min_draws || r.total_draws == 0 {
        return None;
    }
    if r.kind == ConstKind::Ud && r.entry_idx != 0 {
        return None;
    }
    let &(value, count) = r.values.iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))?;
    let seen: u64 = r.values.iter().map(|v| v.1).sum::<u64>().saturating_add(r.overflow_draws);
    if seen > r.total_draws {
        return None;
    }
    (u128::from(count) * 100 >= u128::from(r.total_draws) * u128::from(DOMINANT_PERCENT)).then_some((value, count))
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct UberProfile {
    pub(crate) by_hash: HashMap<String, ConstAssumptions>,
    pub(crate) records: usize,
    pub(crate) rejected: usize,
}

impl UberProfile {
    pub(crate) fn assumptions(&self, hash: &str) -> Option<&ConstAssumptions> {
        self.by_hash.get(hash)
    }
}

pub(crate) fn profile_of_capped(
    text: &str,
    min_draws: u64,
    max_words_per_hash: usize,
) -> Result<UberProfile, String> {
    let cap = max_words_per_hash.clamp(1, MAX_ASSUMPTIONS_PER_HASH);
    let mut by_location: BTreeMap<(String, ConstKind, u8, u16, u32), (Option<u32>, u64, u8, u64)> = BTreeMap::new();
    let mut records = 0;
    let mut rejected = 0;
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let r = parse_line(line).map_err(|e| format!("{SPEC_ENV}: line {}: {e}", n + 1))?;
        records += 1;
        let admitted_val = admitted_with_count(&r, min_draws);
        let value = admitted_val.map(|(v, _)| v);
        let count = admitted_val.map_or(0, |(_, c)| c);
        if value.is_none() {
            rejected += 1;
        }
        let key = (r.hash.clone(), r.kind, r.slot, r.entry_idx, r.cbv_byte_off);
        match by_location.get_mut(&key) {
            Some(seen) if seen.0 != value => seen.0 = None,
            Some(_) => {}
            None => {
                by_location.insert(key, (value, count, r.ud_index, r.total_draws));
            }
        }
    }
    let mut grouped: BTreeMap<String, Vec<(u64, u64, ConstAssumption)>> = BTreeMap::new();
    for ((hash, kind, table_slot, entry_idx, byte_off), (value, count, ud_index, draws)) in by_location {
        let Some(value) = value else { continue };
        grouped
            .entry(hash)
            .or_default()
            .push((count, draws, ConstAssumption { kind, table_slot, ud_index, entry_idx, byte_off, value }));
    }
    let mut by_hash = HashMap::new();
    for (hash, mut list) in grouped {
        // Rank highest dominance ratio first (`count / draws`), then draw count DESC, then key ASC
        // so single-word caps always select the most stable (e.g. 100% invariant) guard per hash.
        list.sort_by(|a, b| {
            let lhs = u128::from(b.0) * u128::from(a.1);
            let rhs = u128::from(a.0) * u128::from(b.1);
            lhs.cmp(&rhs).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2))
        });
        list.truncate(cap);
        let a = ConstAssumptions::new(list.into_iter().map(|(_, _, a)| a).collect());
        if !a.is_empty() {
            by_hash.insert(hash, a);
        }
    }
    Ok(UberProfile { by_hash, records, rejected })
}

fn min_draws_from(value: Option<&str>) -> Result<u64, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(DEFAULT_MIN_DRAWS),
        Some(v) => v.parse().map_err(|_| format!("{MIN_DRAWS_ENV}: `{v}` is not a draw count")),
    }
}

fn max_words_per_hash_from(single_only: Option<&str>, max_words: Option<&str>) -> Result<usize, String> {
    let parsed_max = match max_words.map(str::trim) {
        None | Some("") => None,
        Some(v) => {
            let n: usize = v
                .parse()
                .map_err(|_| format!("{MAX_WORDS_PER_HASH_ENV}: `{v}` is not a valid word cap"))?;
            if n == 0 || n > MAX_ASSUMPTIONS_PER_HASH {
                return Err(format!(
                    "{MAX_WORDS_PER_HASH_ENV}: `{v}` must be in 1..={MAX_ASSUMPTIONS_PER_HASH}"
                ));
            }
            Some(n)
        }
    };
    if crate::uber_guard::parse_predicate_cbv_env(single_only) {
        return Ok(1);
    }
    Ok(parsed_max.unwrap_or(MAX_ASSUMPTIONS_PER_HASH))
}

static PROFILE: OnceLock<Result<Option<UberProfile>, String>> = OnceLock::new();

pub(crate) fn open() -> Result<Option<&'static UberProfile>, String> {
    PROFILE
        .get_or_init(|| {
            let Some(path) = std::env::var_os(SPEC_ENV) else { return Ok(None) };
            let min_draws = min_draws_from(std::env::var(MIN_DRAWS_ENV).ok().as_deref())?;
            let max_words_per_hash = max_words_per_hash_from(
                std::env::var(SINGLE_WORD_ONLY_ENV).ok().as_deref(),
                std::env::var(MAX_WORDS_PER_HASH_ENV).ok().as_deref(),
            )?;
            let text = std::fs::read_to_string(&path)
                .map_err(|e| format!("{SPEC_ENV}: {}: {e}", std::path::Path::new(&path).display()))?;
            let profile = profile_of_capped(&text, min_draws, max_words_per_hash)?;
            tracing::info!(
                records = profile.records,
                rejected = profile.rejected,
                hashes = profile.by_hash.len(),
                min_draws,
                max_words_per_hash,
                "uber const fold: profile admitted"
            );
            Ok(Some(profile))
        })
        .as_ref()
        .map(Option::as_ref)
        .map_err(Clone::clone)
}

pub(crate) fn profile() -> Option<&'static UberProfile> {
    match open() {
        Ok(profile) => profile,
        Err(error) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(%error, "W11 profile refused"));
            None
        }
    }
}
