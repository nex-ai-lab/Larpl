use std::collections::BTreeMap;

use larp_game::settings::{Page, SETTINGS, Setting, Target, When};
use larp_hle::settings::StartRow;

const FORMAT: &str = "larp.settings";
const MAJOR: i64 = 1;
const MINOR: i64 = 0;
const POLICY: i64 = 1;
const FRAME_CAP_TAB: &str = "look.tab.frames";
const COMMIT: &str = env!("LARP_SOURCE_COMMIT");

#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    List(Vec<Json>),
    Map(BTreeMap<&'static str, Json>),
}

impl From<&str> for Json {
    fn from(s: &str) -> Self {
        Json::Str(s.to_owned())
    }
}

impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(v: Option<T>) -> Self {
        v.map_or(Json::Null, Into::into)
    }
}

fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write(out: &mut String, v: &Json) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(n) => out.push_str(&n.to_string()),
        Json::Str(s) => write_str(out, s),
        Json::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                write(out, item);
            }
            out.push(']');
        }
        Json::Map(fields) => {
            out.push('{');
            for (i, (k, item)) in fields.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                write_str(out, k);
                out.push(':');
                write(out, item);
            }
            out.push('}');
        }
    }
}

fn enum_domain(values: impl IntoIterator<Item = &'static str>) -> Json {
    Json::Map(BTreeMap::from([
        ("kind", "enum".into()),
        ("values", Json::List(values.into_iter().map(Json::from).collect())),
    ]))
}

fn file_domain(s: &Setting) -> Json {
    let mut values: Vec<Json> = s.choices.iter().map(|c| Json::from(c.text)).collect();
    if s.env.is_some() && let Some(numbers) = larp_hle::settings::env_numbers(s) {
        for n in numbers {
            let text = Json::Str(n.to_string());
            if !values.contains(&text) {
                values.push(text);
            }
        }
    }
    Json::Map(BTreeMap::from([("kind", "enum".into()), ("values", Json::List(values))]))
}

fn int_domain() -> Json {
    Json::Map(BTreeMap::from([
        ("kind", "int".into()),
        ("max", Json::Int(1_000_000)),
        ("min", Json::Int(0)),
        ("step", Json::Int(1)),
    ]))
}

fn texts(items: &[&'static str]) -> Json {
    Json::List(items.iter().copied().map(Json::from).collect())
}

struct Ini {
    file: &'static str,
    section: &'static str,
}

struct Consumer {
    scope: &'static str,
    route: &'static str,
    test: &'static str,
}

struct Row {
    key: &'static str,
    label: String,
    page: &'static str,
    group: &'static str,
    order: i64,
    tier: &'static str,
    surfaces: &'static [&'static str],
    owner: &'static str,
    ini: Option<Ini>,
    env: Option<&'static str>,
    codec: &'static str,
    lock_env: bool,
    domain: Json,
    default: Json,
    when: &'static str,
    reason: Option<&'static str>,
    preset: bool,
    rebuilds_shaders: bool,
    consumer: Consumer,
}

impl Row {
    fn json(self) -> Json {
        let mut row = BTreeMap::from([
            ("key", self.key.into()),
            ("help", Json::Str(format!("{}.help", self.label))),
            ("label", Json::Str(self.label)),
            ("page", self.page.into()),
            ("group", self.group.into()),
            ("order", Json::Int(self.order)),
            ("tier", self.tier.into()),
            ("surfaces", texts(self.surfaces)),
            ("owner", self.owner.into()),
            ("codec", self.codec.into()),
            ("lock_env", Json::Bool(self.lock_env)),
            ("domain", self.domain),
            ("default", self.default),
            ("default_by", Json::List(Vec::new())),
            ("when", self.when.into()),
            ("preset", Json::Bool(self.preset)),
            ("rebuilds_shaders", Json::Bool(self.rebuilds_shaders)),
            (
                "consumer_verified",
                Json::Map(BTreeMap::from([
                    ("id", Json::Str(format!("{}.{}", self.consumer.scope, self.key))),
                    ("route", self.consumer.route.into()),
                    ("test", self.consumer.test.into()),
                ])),
            ),
        ]);
        if let Some(ini) = self.ini {
            row.insert(
                "ini",
                Json::Map(BTreeMap::from([("file", ini.file.into()), ("section", ini.section.into()), ("key", self.key.into())])),
            );
        }
        if let Some(env) = self.env {
            row.insert("env", env.into());
        }
        if let Some(reason) = self.reason {
            row.insert("reason", reason.into());
        }
        Json::Map(row)
    }
}

fn when_text(when: When) -> &'static str {
    match when {
        When::Now => "now",
        When::Reset => "reset",
        When::Start(_) => "start",
    }
}

fn shader_switch(env: Option<&str>) -> bool {
    env.is_some_and(|e| larp_shader::SWITCHES.contains(&e))
}

fn file_default(s: &Setting) -> Json {
    let Some(text) = s.target.layer_default() else { return Json::Null };
    s.choices
        .iter()
        .find(|c| c.text.eq_ignore_ascii_case(text) || text.strip_suffix(" EV") == Some(c.text))
        .map_or(Json::Null, |c| c.text.into())
}

fn file_row(order: usize, s: &Setting) -> Row {
    let (page, group, tier) = match s.page {
        Page::Picture => match larp_hle::settings::layout_tab(s.key) {
            Some(tab) => ("picture", tab, "simple"),
            None => ("picture", larp_hle::settings::OTHER_TAB, "advanced"),
        },
        Page::Untested => ("untested", larp_hle::settings::untested_tab(s.key), "experimental"),
    };
    let env = s.env.filter(|_| larp_hle::settings::env_takes_every_choice(s));
    Row {
        key: s.key,
        label: s.key.to_owned(),
        page,
        group,
        order: order as i64,
        tier,
        surfaces: &["launcher", "f10"],
        owner: "game",
        ini: Some(Ini { file: "game_settings", section: larp_hle::settings::section_of(s.page) }),
        env,
        codec: "literal",
        lock_env: env.is_some() && larp_hle::settings::env_locks(s),
        domain: if env.is_some() { file_domain(s) } else { enum_domain(s.choices.iter().map(|c| c.text)) },
        default: file_default(s),
        when: if larp_hle::settings::restarts_title(s) { "start" } else { when_text(s.when) },
        reason: None,
        preset: s.target != Target::Language,
        rebuilds_shaders: shader_switch(s.env),
        consumer: Consumer { scope: "game", route: "game", test: "every_choice_reaches_its_readers" },
    }
}

fn menu_variable(key: &str) -> Option<fn(&str) -> Option<&'static str>> {
    crate::run::MENU_VARS.iter().find(|(k, _, _)| *k == key).map(|(_, _, to)| *to)
}

fn literal(s: &StartRow, to: fn(&str) -> Option<&'static str>) -> bool {
    s.values.iter().filter(|v| !v.is_empty()).all(|&v| to(v) == Some(v) || (to(v).is_none() && s.default == Some(v)))
}

fn start_row(order: usize, s: StartRow) -> Row {
    let (group, tier) = match larp_hle::settings::layout_tab(&format!("+{}", s.key)) {
        Some(tab) => (tab, "simple"),
        None => (larp_hle::settings::OTHER_TAB, "advanced"),
    };
    let menu = menu_variable(s.key);
    let env = s.variable.filter(|_| menu.is_none_or(|to| literal(&s, to)));
    let (owner, file) = if s.menu_file { ("ui", "ui") } else { ("bindings", "controls") };
    Row {
        key: s.key,
        label: s.key.to_owned(),
        page: "start",
        group,
        order: order as i64,
        tier,
        surfaces: if s.kept { &["launcher", "f10"] } else { &["f10"] },
        owner,
        ini: s.kept.then_some(Ini { file, section: "" }),
        env,
        codec: "literal",
        lock_env: env.is_some() && s.first == env,
        domain: enum_domain(s.values.iter().copied().filter(|v| !v.is_empty())),
        default: s.default.into(),
        when: if s.live { "now" } else { "start" },
        reason: None,
        preset: false,
        rebuilds_shaders: shader_switch(env),
        consumer: Consumer {
            scope: owner,
            route: if s.menu_file { "ui" } else { "game" },
            test: if menu.is_some() { "menu_variables_take_kept_values_literally" } else { "start_rows_reach_their_readers" },
        },
    }
}

fn frame_cap_row(order: usize) -> Row {
    Row {
        key: "frame_cap",
        label: "fps.shown".to_owned(),
        page: "start",
        group: FRAME_CAP_TAB,
        order: order as i64,
        tier: "advanced",
        surfaces: &["launcher", "f10"],
        owner: "options",
        ini: Some(Ini { file: "options", section: "" }),
        env: Some(larp_gpu::pacing::ENV),
        codec: "shown_fps",
        lock_env: true,
        domain: Json::Map(BTreeMap::from([("kind", "text".into()), ("max_bytes", Json::Int(8))])),
        default: "off".into(),
        when: "start",
        reason: Some("fps.start"),
        preset: true,
        rebuilds_shaders: false,
        consumer: Consumer { scope: "gpu", route: "env", test: "cap_reaches_sleep" },
    }
}

const NO_READER: [&str; 4] = ["desired_fps", "graphics_quality_preset", "sharpen_intensity", "texture_quality"];

fn rows() -> Vec<Row> {
    let mut rows: Vec<Row> = SETTINGS.iter().filter(|s| !NO_READER.contains(&s.key)).enumerate().map(|(i, s)| file_row(i, s)).collect();
    let starts = larp_hle::settings::start_rows();
    rows.extend(starts.into_iter().enumerate().map(|(i, s)| start_row(i, s)));
    rows.push(frame_cap_row(30));
    rows.sort_by_key(|r| r.key);
    rows
}

const BOOL_FACTS: [&str; 26] = [
    "assets", "budget_low", "budget_safe", "cap_collision", "compatible_upscaler", "duplicate_chord", "external_cap", "force_sync", "hdr_capable",
    "hdr_requested", "heavy", "mouse", "reflex_forced", "rtss", "rtx50", "smooth_motion", "static_limit", "supported", "tearing", "unknown_menu",
    "unlock_verified", "unsupported_sync", "unverified_reader", "vectors", "xefg", "xell_exclusive",
];
const COUNT_FACTS: [&str; 7] = ["base", "dxgi_owners", "hz", "max_multiplier", "owners", "vram_mib", "winmm_owners"];

fn facts() -> Json {
    let bool_domain = || Json::Map(BTreeMap::from([("kind", "bool".into())]));
    Json::Map(BOOL_FACTS.iter().map(|&k| (k, bool_domain())).chain(COUNT_FACTS.iter().map(|&k| (k, int_domain()))).collect())
}

fn document() -> Json {
    Json::Map(BTreeMap::from([
        ("format", FORMAT.into()),
        ("major", Json::Int(MAJOR)),
        ("minor", Json::Int(MINOR)),
        ("policy", Json::Int(POLICY)),
        ("release", env!("CARGO_PKG_VERSION").into()),
        ("commit", COMMIT.into()),
        ("settings", Json::List(rows().into_iter().map(Row::json).collect())),
        ("facts", facts()),
    ]))
}

/// The schema as canonical JSON text, ending in one LF.
pub fn render() -> String {
    let mut out = String::new();
    write(&mut out, &document());
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rendered_rows() -> Vec<BTreeMap<&'static str, Json>> {
        rows()
            .into_iter()
            .map(|r| match r.json() {
                Json::Map(m) => m,
                other => panic!("{other:?}"),
            })
            .collect()
    }

    fn row(key: &str) -> BTreeMap<&'static str, Json> {
        rendered_rows().into_iter().find(|r| r["key"] == Json::from(key)).unwrap_or_else(|| panic!("{key}"))
    }

    fn text(row: &BTreeMap<&'static str, Json>, k: &str) -> String {
        match &row[k] {
            Json::Str(s) => s.clone(),
            other => panic!("{k}: {other:?}"),
        }
    }

    fn id(s: &str) -> bool {
        (1..=96).contains(&s.len())
            && s.as_bytes()[0].is_ascii_lowercase()
            && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_.-".contains(&b))
    }

    #[test]
    fn every_setting_appears_exactly_once() {
        let rows = rows();
        let keys: Vec<&str> = rows.iter().map(|r| r.key).collect();
        let starts = larp_hle::settings::start_rows();
        let standalone = ["frame_cap"];
        assert_eq!(keys.len(), SETTINGS.len() - NO_READER.len() + starts.len() + standalone.len());
        for s in SETTINGS {
            assert_eq!(keys.contains(&s.key), !NO_READER.contains(&s.key), "{}", s.key);
        }
        for s in &starts {
            assert!(keys.contains(&s.key), "{}", s.key);
        }
        for key in standalone {
            assert!(keys.contains(&key), "{key}");
        }
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn only_rows_without_a_reader_are_left_out() {
        let unread: Vec<&str> = SETTINGS.iter().filter(|s| s.about.contains("no reader")).map(|s| s.key).collect();
        assert_eq!(unread.len(), NO_READER.len());
        assert!(NO_READER.iter().all(|k| unread.contains(k)));
        assert!(!rendered_rows().iter().any(|r| r["key"] == Json::from("desired_fps")));
    }

    #[test]
    fn rows_follow_the_strict_v1_rules() {
        let required = [
            "codec", "consumer_verified", "default", "default_by", "domain", "group", "help", "key", "label", "lock_env", "order", "owner", "page",
            "preset", "rebuilds_shaders", "surfaces", "tier", "when",
        ];
        let mut consumers = Vec::new();
        let mut envs = Vec::new();
        let mut places = Vec::new();
        for row in rendered_rows() {
            let keys: Vec<&str> = row.keys().copied().collect();
            assert!(required.iter().all(|k| keys.contains(k)), "{keys:?}");
            assert!(keys.iter().all(|k| required.contains(k) || ["ini", "env", "reason"].contains(k)), "{keys:?}");
            for k in ["key", "label", "help", "page", "group"] {
                assert!(id(&text(&row, k)), "{k} {}", text(&row, k));
            }
            assert!(["simple", "advanced", "experimental"].contains(&text(&row, "tier").as_str()));
            assert!(["now", "reset", "start"].contains(&text(&row, "when").as_str()));
            assert!(["literal", "shown_fps"].contains(&text(&row, "codec").as_str()));
            let owner = text(&row, "owner");
            assert!(["game", "options", "bindings", "ui"].contains(&owner.as_str()));
            let Json::List(surfaces) = &row["surfaces"] else { panic!("surfaces") };
            assert!(!surfaces.is_empty() && surfaces.iter().all(|s| [Json::from("launcher"), Json::from("f10")].contains(s)));
            let Json::Map(consumer) = &row["consumer_verified"] else { panic!("consumer") };
            assert_eq!(consumer.keys().copied().collect::<Vec<_>>(), ["id", "route", "test"]);
            assert!(id(&text(consumer, "id")) && id(&text(consumer, "test")));
            assert!(["game", "env", "arg", "driver", "ui"].contains(&text(consumer, "route").as_str()));
            consumers.push(text(consumer, "id"));
            let Json::Map(domain) = &row["domain"] else { panic!("domain") };
            match (&domain["kind"], &row["default"]) {
                (Json::Str(k), Json::Null) => assert!(k == "enum" || k == "text"),
                (Json::Str(k), default) if k == "enum" => {
                    let Json::List(values) = &domain["values"] else { panic!("values") };
                    assert!(values.contains(default), "{} {default:?}", text(&row, "key"));
                    let mut distinct = values.clone();
                    distinct.dedup();
                    assert_eq!(distinct.len(), values.len());
                }
                (Json::Str(k), Json::Str(_)) => assert_eq!(k, "text"),
                other => panic!("{other:?}"),
            }
            if let Some(Json::Str(env)) = row.get("env") {
                assert!(env.starts_with("LARP_") && env.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'));
                envs.push(env.clone());
            } else {
                assert_eq!(row["lock_env"], Json::Bool(false));
            }
            if let Some(Json::Map(ini)) = row.get("ini") {
                let file = text(ini, "file");
                assert!(matches!(
                    (owner.as_str(), file.as_str()),
                    ("options", "options") | ("game", "game_settings") | ("bindings", "bindings" | "controls") | ("ui", "ui")
                ));
                places.push((file, text(ini, "section"), text(ini, "key")));
            }
        }
        for list in [&mut consumers, &mut envs] {
            let total = list.len();
            list.sort();
            list.dedup();
            assert_eq!(list.len(), total);
        }
        let total = places.len();
        places.sort();
        places.dedup();
        assert_eq!(places.len(), total);
    }

    #[test]
    fn frame_cap_row_is_exact() {
        let mut out = String::new();
        write(&mut out, &frame_cap_row(30).json());
        assert_eq!(
            out,
            "{\"codec\":\"shown_fps\",\"consumer_verified\":{\"id\":\"gpu.frame_cap\",\"route\":\"env\",\"test\":\"cap_reaches_sleep\"},\"default\":\"off\",\"default_by\":[],\"domain\":{\"kind\":\"text\",\"max_bytes\":8},\"env\":\"LARP_FRAME_CAP\",\"group\":\"look.tab.frames\",\"help\":\"fps.shown.help\",\"ini\":{\"file\":\"options\",\"key\":\"frame_cap\",\"section\":\"\"},\"key\":\"frame_cap\",\"label\":\"fps.shown\",\"lock_env\":true,\"order\":30,\"owner\":\"options\",\"page\":\"start\",\"preset\":true,\"reason\":\"fps.start\",\"rebuilds_shaders\":false,\"surfaces\":[\"launcher\",\"f10\"],\"tier\":\"advanced\",\"when\":\"start\"}"
        );
    }

    #[test]
    fn metadata_matches_the_live_readers() {
        for key in ["tessellation", "tree_tessellation_enabled", "water_tessellation_quality", "frame_generator"] {
            assert_eq!(text(&row(key), "when"), "start", "{key}");
        }
        assert_eq!(row("panel_scale")["default"], Json::from("100"));
        for key in ["mixed_input", "depth_of_field", "panel_scale", "display_mode", "sensitivity"] {
            assert_eq!(text(&row(key), "when"), "now", "{key}");
        }
        assert_eq!(text(&row("fg_backend"), "when"), "start");
        assert_eq!(row("depth_of_field").get("env"), Some(&Json::from("LARP_DOF")));
        assert_eq!(row("mixed_input")["default"], Json::Null);
        for key in ["advisor", "perf_overlay"] {
            let r = row(key);
            assert_eq!((r.get("env"), &r["lock_env"]), (None, &Json::Bool(false)), "{key}");
            assert_eq!(r.get("ini").map(|i| matches!(i, Json::Map(m) if m["file"] == Json::from("ui"))), Some(true));
        }
        assert_eq!(row("exposure")["default"], Json::from("0.0"));
        assert_eq!(row("rr_preset")["default"], Json::from("f"));
        assert_eq!(row("upscaler")["default"], Json::Null);
        let budget = row("stream_budget");
        assert_eq!((budget.get("env"), &budget["default"]), (None, &Json::Null));
        let Json::Map(domain) = &budget["domain"] else { panic!("domain") };
        assert!(!matches!(&domain["values"], Json::List(v) if v.contains(&Json::from(""))));
        let shown = row("panel_shown");
        assert_eq!((shown.get("ini"), &shown["surfaces"]), (None, &texts(&["f10"])));
        let sens = row("sensitivity");
        assert_eq!((sens.get("env"), text(&sens, "owner"), &sens["default"]), (Some(&Json::from("LARP_MOUSE_SENS")), "bindings".to_owned(), &Json::from("1")));
        let hdr = row("hdr_tonemap");
        assert_eq!(hdr["lock_env"], Json::Bool(false));
        assert_eq!(row("frame_rate")["lock_env"], Json::Bool(true));
        assert_eq!(row("depth_of_field")["lock_env"], Json::Bool(false));
        assert_eq!(row("sensitivity")["lock_env"], Json::Bool(true));
    }

    #[test]
    fn the_frame_rate_domain_takes_every_value_its_variable_decodes() {
        let def = larp_game::settings::SETTINGS.iter().find(|s| s.key == "frame_rate").expect("frame_rate");
        let Json::Map(domain) = &row("frame_rate")["domain"] else { panic!("domain") };
        let Json::List(values) = &domain["values"] else { panic!("values") };
        let texts: Vec<String> = values.iter().map(|v| match v {
            Json::Str(t) => t.clone(),
            other => panic!("{other:?}"),
        }).collect();
        for c in def.choices {
            assert!(texts.iter().any(|t| t == c.text), "{}", c.text);
        }
        for n in 0..=1000u32 {
            assert!(texts.contains(&n.to_string()), "{n}");
        }
        assert!(texts.iter().all(|t| larp_hle::settings::env_value(def, t).is_some()), "{texts:?}");
        for outside in ["1001", "-1", "abc", "69.5"] {
            assert!(!texts.iter().any(|t| t == outside));
            assert_eq!(larp_hle::settings::env_value(def, outside), None, "{outside}");
        }
        assert_eq!(larp_hle::settings::env_value(def, "69"), Some(69.0));
        assert_eq!(larp_hle::settings::env_value(def, "0"), Some(1000.0));
    }

    #[test]
    fn menu_variables_take_kept_values_literally() {
        let starts = larp_hle::settings::start_rows();
        let mut translated = Vec::new();
        for (key, var, to) in crate::run::MENU_VARS {
            let s = starts.iter().find(|s| s.key == key).unwrap_or_else(|| panic!("{key}"));
            assert_eq!(s.variable, Some(var), "{key}");
            if !literal(s, to) {
                translated.push(key);
            }
        }
        assert_eq!(translated, ["perf_overlay", "advisor"]);
        let advisor = starts.iter().find(|s| s.key == "advisor").expect("advisor");
        let (_, var, to) = crate::run::MENU_VARS.iter().find(|(k, _, _)| *k == "advisor").expect("advisor");
        assert_eq!((*var, to("0"), to("1")), ("LARP_NO_ADVISOR", Some("1"), None));
        assert_eq!(advisor.default, Some("1"));
    }

    #[test]
    fn output_is_canonical_json() {
        let text = render();
        assert!(text.starts_with(&format!("{{\"commit\":\"{COMMIT}\",\"facts\":{{\"assets\":{{\"kind\":\"bool\"}},")));
        assert!(text.contains("\"format\":\"larp.settings\",\"major\":1,\"minor\":0,\"policy\":1,\"release\":\""));
        assert!(text.ends_with("]}\n"));
        assert!(!COMMIT.is_empty());
        assert_eq!(text.matches('\n').count(), 1);
        assert!(!text.starts_with('\u{feff}'));
        assert_eq!(text, render());
        let mut escaped = String::new();
        write_str(&mut escaped, "a\"b\\c\nd\u{1}é");
        assert_eq!(escaped, "\"a\\\"b\\\\c\\nd\\u0001é\"");
    }
}
