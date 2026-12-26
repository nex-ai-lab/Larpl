use crate::*;
use rust_decimal::Decimal;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeSet;
fn non_null<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: String,
    pub major: u32,
    pub minor: u32,
    pub release: String,
    pub commit: String,
    pub min_launcher: String,
    pub required: Vec<String>,
    pub features: Vec<String>,
    pub binaries: Map<Binary>,
    pub select: String,
    pub files: Map<String>,
    pub requires: Requires,
    pub paths: Paths,
    pub launch: Launch,
    pub catalog: Sidecars,
    pub cache: Identity,
    pub updates: Updates,
    pub issues: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub extensions: Option<Map<Value>>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Binary {
    pub path: String,
    pub sha256: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Requires {
    pub always: Vec<String>,
    pub streamline: Vec<String>,
    pub skodar: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Paths {
    pub title_hint: String,
    pub options: String,
    pub game_settings: String,
    pub bindings: String,
    pub controls: String,
    pub env: String,
    pub ui: String,
    pub data: String,
    pub saves: String,
    pub logs: String,
    pub cache_default: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Launch {
    pub protocol: String,
    pub cwd: String,
    pub console: String,
    pub mutex: String,
    pub channel: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Sidecars {
    pub schema: String,
    pub conflicts: String,
    pub presets: Vec<String>,
    pub query: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    pub shader_hash: String,
    pub pack: String,
    pub tune: String,
    pub abi: String,
    pub segments: Map<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Updates {
    pub channel: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub feed: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    pub format: String,
    pub major: u32,
    pub minor: u32,
    pub release: String,
    pub commit: String,
    pub policy: u32,
    pub settings: Vec<SettingDef>,
    pub facts: Map<Domain>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub extensions: Option<Map<Value>>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SettingDef {
    pub key: String,
    pub label: String,
    pub help: String,
    pub page: String,
    pub group: String,
    pub order: u32,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub after: Option<String>,
    pub tier: String,
    pub surfaces: Vec<String>,
    pub owner: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub ini: Option<IniKey>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub env: Option<String>,
    pub codec: String,
    pub lock_env: bool,
    pub domain: Domain,
    pub default: Value,
    pub default_by: Vec<Branch>,
    pub when: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub reason: Option<String>,
    pub preset: bool,
    pub rebuilds_shaders: bool,
    pub consumer_verified: Consumer,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IniKey {
    pub file: String,
    pub section: String,
    pub key: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Branch {
    pub r#if: Expr,
    pub value: Value,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Consumer {
    pub id: String,
    pub route: String,
    pub test: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Conflicts {
    pub format: String,
    pub major: u32,
    pub minor: u32,
    pub policy: u32,
    pub rules: Vec<Rule>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub extensions: Option<Map<Value>>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    pub id: String,
    pub kind: String,
    pub priority: u32,
    pub when: Expr,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub require: Option<Expr>,
    pub reason: String,
    pub fix: Map<Value>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub action: Option<String>,
    pub evidence: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Preset {
    pub format: String,
    pub major: u32,
    pub minor: u32,
    pub id: String,
    pub label: String,
    pub policy: u32,
    pub requires: Expr,
    pub set: Map<Value>,
    pub unset: Vec<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "non_null"
    )]
    pub extensions: Option<Map<Value>>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Domain {
    Bool {},
    Enum { values: Vec<String> },
    Int { min: i64, max: i64, step: i64 },
    Decimal { min: f64, max: f64, step: f64 },
    Text { max_bytes: u32 },
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(untagged, deny_unknown_fields)]
pub enum Expr {
    All {
        all: Vec<Expr>,
    },
    Any {
        any: Vec<Expr>,
    },
    Not {
        not: Box<Expr>,
    },
    Compare {
        r#ref: String,
        op: String,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "non_null"
        )]
        value: Option<Value>,
    },
}
fn id(s: &str) -> bool {
    (1..=96).contains(&s.len())
        && s.as_bytes()[0].is_ascii_lowercase()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_.-".contains(&b))
}
pub fn hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
pub fn relative(s: &str) -> bool {
    s.split('/').all(|p| {
        !p.is_empty()
            && !p.ends_with(['.', ' '])
            && !p.contains(['\\', ':', '?', '*', '"', '<', '>', '|'])
            && !p.chars().any(char::is_control)
            && !matches!(
                p.split('.').next().unwrap().to_ascii_uppercase().as_str(),
                "CON" | "PRN" | "AUX" | "NUL" | "COM1" | "LPT1"
            )
    })
}
fn distinct<T: Ord>(v: &[T]) -> bool {
    v.iter().collect::<BTreeSet<_>>().len() == v.len()
}
impl Manifest {
    pub fn validate(&self, supported: &[&str]) -> Result<()> {
        ensure!(
            self.format == "larp.launcher"
                && self.major == 1
                && !self.commit.is_empty()
                && !self.release.is_empty()
        );
        ensure!(
            semver::Version::parse(&self.min_launcher)?
                <= semver::Version::parse(env!("CARGO_PKG_VERSION"))?
        );
        ensure!(
            self.features.iter().chain(&self.required).all(|s| id(s))
                && self
                    .required
                    .iter()
                    .all(|s| supported.contains(&s.as_str()))
        );
        ensure!(
            matches!(self.select.as_str(), "cpu-variant" | "fixed")
                && if self.select == "fixed" {
                    self.binaries.len() == 1
                } else {
                    self.binaries.contains_key("x86-64-v3")
                }
        );
        let mut names = BTreeSet::new();
        for (k, v) in &self.files {
            ensure!(
                relative(k)
                    && hash(v)
                    && names.insert(k.to_lowercase())
                    && !k.split('/').any(|x| matches!(
                        x.to_ascii_lowercase().as_str(),
                        "cache" | "saves" | "logs" | "data"
                    ))
            )
        }
        for (k, b) in &self.binaries {
            ensure!(
                matches!(k.as_str(), "x86-64-v3" | "znver5" | "alderlake")
                    && self.files.get(&b.path) == Some(&b.sha256)
                    && b.path.starts_with("bin/")
                    && b.path.ends_with(".exe")
            )
        }
        let c = &self.catalog;
        let r = &self.requires;
        for name in [&c.schema, &c.conflicts]
            .into_iter()
            .chain(&c.presets)
            .chain(&r.always)
            .chain(&r.streamline)
            .chain(&r.skodar)
        {
            ensure!(self.files.contains_key(name), "missing {name}")
        }
        let paths = serde_json::to_value(&self.paths)?;
        let mut seen = BTreeSet::new();
        for p in paths.as_object().unwrap().values() {
            let p = p.as_str().unwrap();
            ensure!(
                relative(p) && seen.insert(p.to_lowercase()) && !names.contains(&p.to_lowercase())
            )
        }
        let l = &self.launch;
        ensure!(
            l.protocol == "run-v1"
                && l.cwd == "root"
                && matches!(l.console.as_str(), "series-x" | "series-s")
                && l.channel <= 1
                && !l.mutex.is_empty()
        );
        ensure!(
            matches!(self.updates.channel.as_str(), "off" | "stable" | "preview")
                && self.issues.starts_with("https://")
                && self
                    .updates
                    .feed
                    .as_ref()
                    .is_none_or(|s| s.starts_with("https://"))
        );
        self.cache.validate()
    }
    pub fn signed(bytes: &[u8], sig: &[u8], key: &[u8; 32], supported: &[&str]) -> Result<Self> {
        ed25519_dalek::VerifyingKey::from_bytes(key)?
            .verify_strict(bytes, &ed25519_dalek::Signature::from_slice(sig)?)?;
        let m: Self = parse(bytes)?;
        m.validate(supported)?;
        Ok(m)
    }
}
impl Identity {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            hash(&self.pack)
                && hash(&self.tune)
                && hash(&self.shader_hash)
                && !self.abi.is_empty()
                && self.segments.iter().all(|(k, v)| id(k) && hash(v))
        );
        Ok(())
    }
}
fn dec(v: f64) -> Option<Decimal> {
    v.to_string().parse().ok()
}
impl Domain {
    pub fn valid(&self) -> bool {
        match self {
            Self::Bool {} => true,
            Self::Enum { values } => !values.is_empty() && distinct(values),
            Self::Text { max_bytes } => *max_bytes > 0,
            Self::Int { min, max, step } => min <= max && *step > 0,
            Self::Decimal { min, max, step } => {
                min <= max
                    && *step > 0.
                    && [*min, *max, *step].into_iter().all(|n| dec(n).is_some())
            }
        }
    }
    pub fn accepts(&self, v: &Value) -> bool {
        match self {
            Self::Bool {} => v.is_boolean(),
            Self::Enum { values } => values.iter().any(|x| v == x),
            Self::Text { max_bytes } => v
                .as_str()
                .is_some_and(|s| s.len() <= *max_bytes as usize && !s.contains(['\0', '\n', '\r'])),
            Self::Int { min, max, step } => v.as_i64().is_some_and(|n| {
                n >= *min
                    && n <= *max
                    && *step > 0
                    && (i128::from(n) - i128::from(*min)) % i128::from(*step) == 0
            }),
            Self::Decimal { min, max, step } => v.as_f64().is_some_and(|n| {
                n >= *min
                    && n <= *max
                    && dec(n)
                        .and_then(|x| x.checked_sub(dec(*min)?))
                        .and_then(|x| x.checked_rem(dec(*step)?))
                        .is_some_and(|r| r.is_zero())
            }),
        }
    }
}
pub fn dormant(k: &str, legacy: bool) -> bool {
    matches!(
        k.trim_start_matches("LARP_").to_ascii_lowercase().as_str(),
        "desired_fps" | "frame_pacing" | "frame_pacing_fps" | "max_refresh"
    ) || legacy
        && k.trim_start_matches("LARP_")
            .eq_ignore_ascii_case("frame_cap")
}
impl Catalog {
    pub fn get(&self, k: &str) -> Result<&SettingDef> {
        self.settings
            .iter()
            .find(|s| s.key == k)
            .ok_or_else(|| anyhow!("unknown key {k}"))
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format == "larp.settings"
                && self.major == 1
                && self.policy == 1
                && !self.release.is_empty()
                && !self.commit.is_empty()
        );
        ensure!(self.facts.iter().all(|(k, d)| id(k) && d.valid()));
        let mut keys = BTreeSet::new();
        let mut consumers = BTreeSet::new();
        let mut locations = BTreeSet::new();
        let mut envs = BTreeSet::new();
        for s in &self.settings {
            let c = &s.consumer_verified;
            ensure!(
                [&s.key, &s.label, &s.help, &s.page, &s.group, &c.id, &c.test]
                    .iter()
                    .all(|k| id(k))
                    && s.reason.as_ref().is_none_or(|k| id(k))
            );
            ensure!(keys.insert(&s.key) && consumers.insert(&c.id) && !dormant(&s.key, false));
            ensure!(
                matches!(s.tier.as_str(), "simple" | "advanced" | "experimental")
                    && matches!(
                        s.owner.as_str(),
                        "game" | "options" | "bindings" | "ui" | "nv-profile"
                    )
                    && matches!(c.route.as_str(), "game" | "env" | "arg" | "driver" | "ui")
                    && matches!(s.when.as_str(), "now" | "reset" | "start")
            );
            ensure!(
                !s.surfaces.is_empty()
                    && distinct(&s.surfaces)
                    && s.surfaces
                        .iter()
                        .all(|x| matches!(x.as_str(), "launcher" | "f10" | "quick"))
            );
            ensure!(
                matches!(
                    s.codec.as_str(),
                    "one_zero" | "on_off" | "literal" | "shown_fps" | "fg_multiplier"
                ) && s.domain.valid()
                    && (s.default.is_null() || s.domain.accepts(&s.default))
            );
            if let Some(e) = &s.env {
                ensure!(
                    envs.insert(e)
                        && e.starts_with("LARP_")
                        && e.len() > 5
                        && !dormant(e, false)
                        && e.bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                )
            }
            if let Some(i) = &s.ini {
                ensure!(
                    id(&i.key)
                        && !dormant(&i.key, false)
                        && !i.section.contains(['\r', '\n', '[', ']'])
                        && locations.insert((&i.file, i.section.to_lowercase(), &i.key))
                        && matches!(
                            (s.owner.as_str(), i.file.as_str()),
                            ("options", "options")
                                | ("game", "game_settings")
                                | ("bindings", "bindings" | "controls")
                                | ("ui", "ui")
                        )
                )
            }
            for b in &s.default_by {
                self.check(&b.r#if)?;
                ensure!(s.domain.accepts(&b.value))
            }
            let mut at = s;
            let mut visited = BTreeSet::new();
            while let Some(k) = &at.after {
                ensure!(visited.insert(k), "cycle");
                at = self.get(k)?;
            }
        }
        Ok(())
    }
    pub fn check(&self, e: &Expr) -> Result<()> {
        match e {
            Expr::All { all: v } | Expr::Any { any: v } => {
                for x in v {
                    self.check(x)?
                }
            }
            Expr::Not { not } => self.check(not)?,
            Expr::Compare {
                r#ref: k,
                op,
                value,
            } => {
                let d = if let Some(n) = k.strip_prefix("s.") {
                    &self.get(n)?.domain
                } else {
                    self.facts
                        .get(k.strip_prefix("f.").context("ref")?)
                        .context("unknown fact")?
                };
                match op.as_str() {
                    "known" => ensure!(value.is_none()),
                    "in" => {
                        let a = value
                            .as_ref()
                            .and_then(Value::as_array)
                            .context("expected array")?;
                        ensure!(!a.is_empty() && a.iter().all(|x| d.accepts(x)))
                    }
                    "eq" | "ne" | "lt" | "gt" | "le" | "ge" => ensure!(
                        value.as_ref().is_some_and(|x| d.accepts(x))
                            && (matches!(op.as_str(), "eq" | "ne")
                                || matches!(d, Domain::Int { .. } | Domain::Decimal { .. }))
                    ),
                    _ => bail!("operator"),
                }
            }
        }
        Ok(())
    }
    pub fn rules(&self, r: &Conflicts) -> Result<()> {
        ensure!(r.major == 1 && r.format == "larp.conflicts" && r.policy == self.policy);
        let mut ids = BTreeSet::new();
        for x in &r.rules {
            ensure!(
                id(&x.id)
                    && matches!(
                        (x.kind.as_str(), x.priority),
                        ("H", 10 | 20 | 30 | 50) | ("R", 20 | 40) | ("S", 20 | 30 | 50)
                    )
                    && id(&x.reason)
                    && ids.insert(&x.id)
                    && matches!(x.kind.as_str(), "H" | "S" | "R")
                    && matches!(x.evidence.as_str(), "engine" | "policy" | "field")
                    && x.action.as_deref().is_none_or(id)
            );
            self.check(&x.when)?;
            if let Some(req) = &x.require {
                self.check(req)?
            } else {
                ensure!(x.kind != "R")
            }
            for (k, v) in &x.fix {
                let s = self.get(k)?;
                ensure!(s.owner != "nv-profile" && (v.is_null() || s.domain.accepts(v)))
            }
        }
        Ok(())
    }
    pub fn preset(&self, p: &Preset) -> Result<()> {
        ensure!(
            p.major == 1
                && p.format == "larp.preset"
                && p.policy == self.policy
                && id(&p.id)
                && id(&p.label)
                && distinct(&p.unset)
        );
        self.check(&p.requires)?;
        for k in p.set.keys().chain(&p.unset) {
            let s = self.get(k)?;
            ensure!(
                s.preset
                    && !matches!(s.owner.as_str(), "bindings" | "nv-profile")
                    && !(p.set.contains_key(k) && p.unset.contains(k))
            );
            if let Some(v) = p.set.get(k) {
                ensure!(s.domain.accepts(v) && (k != "sync_interval" || v == 1 || v == "1"))
            }
        }
        Ok(())
    }
}
