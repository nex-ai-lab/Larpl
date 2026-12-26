use crate::*;
use std::collections::BTreeSet;
pub type Values = Map<Value>;
fn fold(mut iter: impl Iterator<Item = Option<bool>>, all: bool) -> Option<bool> {
    let mut result = Some(all);
    for b in &mut iter {
        match b {
            Some(v) if v != all => return b,
            None => result = None,
            _ => {}
        }
    }
    result
}
impl Expr {
    pub fn eval(&self, s: &Values, f: &Values) -> Option<bool> {
        match self {
            Self::All { all } => fold(all.iter().map(|e| e.eval(s, f)), true),
            Self::Any { any } => fold(any.iter().map(|e| e.eval(s, f)), false),
            Self::Not { not } => not.eval(s, f).map(|b| !b),
            Self::Compare {
                r#ref: k,
                op,
                value,
            } => {
                let actual = if let Some(k) = k.strip_prefix("s.") {
                    s.get(k)
                } else {
                    f.get(k.strip_prefix("f.")?)
                };
                if op == "known" {
                    return Some(actual.is_some());
                }
                let (a, v) = (actual?, value.as_ref()?);
                Some(match op.as_str() {
                    "eq" => a == v,
                    "ne" => a != v,
                    "in" => v.as_array()?.contains(a),
                    "lt" => a.as_f64()? < v.as_f64()?,
                    "gt" => a.as_f64()? > v.as_f64()?,
                    "le" => a.as_f64()? <= v.as_f64()?,
                    "ge" => a.as_f64()? >= v.as_f64()?,
                    _ => return None,
                })
            }
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct Change {
    pub key: String,
    pub before: Option<Value>,
    pub after: Option<Value>,
}
#[derive(Debug)]
pub struct Preview {
    pub suppressed: Vec<(String, String)>,
    pub changes: Vec<Change>,
    pub findings: Vec<String>,
    pub blockers: Vec<String>,
    pub initial_blockers: Vec<String>,
}
impl Preview {
    pub fn apply(&self, current: &mut Values, undo: bool) -> Result<()> {
        ensure!(
            undo || self.blockers.is_empty(),
            "unresolved hard conflict or missing proof"
        );
        for c in &self.changes {
            ensure!(
                current.get(&c.key)
                    == if undo {
                        c.after.as_ref()
                    } else {
                        c.before.as_ref()
                    },
                "stale proposal"
            )
        }
        for c in &self.changes {
            if let Some(v) = if undo { &c.before } else { &c.after } {
                current.insert(c.key.clone(), v.clone());
            } else {
                current.remove(&c.key);
            }
        }
        Ok(())
    }
}
pub fn solve(
    c: &Catalog,
    r: &Conflicts,
    input: &Values,
    facts: &Values,
    pins: &BTreeSet<String>,
) -> Result<Preview> {
    solve_mode(c, r, input, facts, pins, false)
}
pub fn solve_mode(
    c: &Catalog,
    r: &Conflicts,
    input: &Values,
    facts: &Values,
    pins: &BTreeSet<String>,
    play: bool,
) -> Result<Preview> {
    c.validate()?;
    c.rules(r)?;
    for (k, v) in input {
        ensure!(c.get(k)?.domain.accepts(v), "invalid {k}")
    }
    for (k, v) in facts {
        ensure!(
            c.facts.get(k).is_some_and(|d| d.accepts(v)),
            "invalid fact {k}"
        )
    }
    let mut rules: Vec<_> = r.rules.iter().collect();
    rules.sort_by_key(|x| (x.priority, &x.id));
    let mut state = input.clone();
    let mut seen = BTreeSet::new();
    let mut findings = vec![];
    let mut suppressed = vec![];
    let mut initial_blockers = vec![];
    for iteration in 0..=8 {
        ensure!(seen.insert(canonical(&state)?), "rule cycle");
        let mut proposals: Map<(u32, String, Value)> = Map::new();
        let mut blockers = vec![];
        for rule in &rules {
            if rule.when.eval(&state, facts) != Some(true)
                || rule
                    .require
                    .as_ref()
                    .is_some_and(|req| req.eval(&state, facts) == Some(true))
            {
                continue;
            }
            if !findings.contains(&rule.id) {
                findings.push(rule.id.clone())
            }
            if play
                && (rule.kind == "S"
                    || (rule.kind == "R"
                        && rule
                            .require
                            .as_ref()
                            .is_some_and(|req| req.eval(&state, facts).is_none())))
            {
                continue;
            }
            if rule.kind != "S" {
                blockers.push(rule.id.clone())
            }
            if rule.fix.keys().any(|k| pins.contains(k)) {
                continue;
            }
            for (k, v) in &rule.fix {
                // Ownership (10) precedes support (20), pacing (30), display (40), controls (50).
                if let Some((priority, _, prev)) = proposals.get(k) {
                    if prev != v {
                        ensure!(*priority != rule.priority, "conflicting proposals for {k}");
                        let item = (rule.id.clone(), k.clone());
                        if !suppressed.contains(&item) {
                            suppressed.push(item)
                        }
                    }
                } else {
                    proposals.insert(k.clone(), (rule.priority, rule.id.clone(), v.clone()));
                }
            }
        }
        if iteration == 0 {
            initial_blockers = blockers.clone()
        }
        let before = state.clone();
        for (k, (_, _, v)) in proposals {
            if v.is_null() {
                state.remove(&k);
            } else {
                state.insert(k, v);
            }
        }
        if state == before {
            let mut changes = vec![];
            for key in input.keys().chain(state.keys()).collect::<BTreeSet<_>>() {
                if input.get(key) != state.get(key) {
                    changes.push(Change {
                        key: key.clone(),
                        before: input.get(key).cloned(),
                        after: state.get(key).cloned(),
                    })
                }
            }
            return Ok(Preview {
                suppressed,
                changes,
                findings,
                blockers,
                initial_blockers,
            });
        }
    }
    bail!("eight-pass limit")
}
pub fn patch(c: &Catalog, p: &Preset, s: &Values, f: &Values) -> Result<Values> {
    c.validate()?;
    c.preset(p)?;
    ensure!(p.requires.eval(s, f) == Some(true));
    let mut out = s.clone();
    for k in &p.unset {
        out.remove(k);
    }
    out.extend(p.set.clone());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn map(v: Value) -> Values {
        serde_json::from_value(v).unwrap()
    }
    #[test]
    fn inventory() {
        let l = legacy::load().unwrap();
        for (id, s, f) in [
            ("fg.owner", json!({}), json!({"owners":2})),
            (
                "skodar.proxy",
                json!({"frame_generator":"skodar","streamline":"on"}),
                json!({}),
            ),
            (
                "fg.warp",
                json!({"frame_warp":"on","streamline":"on"}),
                json!({}),
            ),
            ("fg.assets", json!({"frame_generation":"2x"}), json!({})),
            (
                "fg.reflex",
                json!({"frame_generation":"2x","frame_generator":"dlss"}),
                json!({}),
            ),
            (
                "fg.hardware",
                json!({"frame_generation":"3x","frame_generator":"fsr"}),
                json!({"supported":true,"max_multiplier":4}),
            ),
            (
                "fg.unlock",
                json!({"mfg_unlocker":"on"}),
                json!({"rtx50":true}),
            ),
            (
                "fg.dynamic",
                json!({"fg_target":"auto","frame_generator":"skodar"}),
                json!({}),
            ),
            (
                "fg.sync",
                json!({"vsync":"on","frame_generation":"3x"}),
                json!({"hz":60}),
            ),
            ("fg.external", json!({}), json!({"rtss":true})),
            (
                "fg.quality",
                json!({"frame_generator":"skodar","upscaler":"dlss-rr","upscaler_mode":"quality"}),
                json!({}),
            ),
            (
                "fg.memory",
                json!({"frame_generation":"4x"}),
                json!({"vram_mib":12288}),
            ),
            (
                "fg.base",
                json!({"frame_generation":"2x"}),
                json!({"base":50,"mouse":true}),
            ),
            ("hdr.persist", json!({}), json!({"hdr_requested":true})),
            (
                "input.collision",
                json!({}),
                json!({"duplicate_chord":true}),
            ),
            ("mods.loader", json!({}), json!({"winmm_owners":2})),
            ("dead.reader", json!({}), json!({"unverified_reader":true})),
        ] {
            let p = solve(&l.catalog, &l.rules, &map(s), &map(f), &BTreeSet::new()).unwrap();
            assert!(p.findings.contains(&id.to_string()), "{id}")
        }
    }
    #[test]
    fn undo_and_pin() {
        let l = legacy::load().unwrap();
        let orig = map(json!({"frame_generator":"skodar","streamline":"on"}));
        let mut s = orig.clone();
        let plan = solve(&l.catalog, &l.rules, &s, &Values::new(), &BTreeSet::new()).unwrap();
        plan.apply(&mut s, false).unwrap();
        assert_eq!(s["streamline"], "off");
        plan.apply(&mut s, true).unwrap();
        assert_eq!(s, orig);
        let p = solve(
            &l.catalog,
            &l.rules,
            &s,
            &Values::new(),
            &BTreeSet::from(["streamline".into()]),
        )
        .unwrap();
        assert!(p.apply(&mut s, false).is_err());
    }
    #[test]
    fn cycle() {
        let mut l = legacy::load().unwrap();
        let mut r = l
            .rules
            .rules
            .iter()
            .find(|r| r.id == "skodar.proxy")
            .unwrap()
            .clone();
        r.id = "cycle".into();
        r.when =
            serde_json::from_value(json!({"ref":"s.streamline","op":"eq","value":"off"})).unwrap();
        r.fix = map(json!({"streamline":"on"}));
        l.rules.rules.push(r);
        let s = map(json!({"frame_generator":"skodar","streamline":"on"}));
        assert!(
            solve(&l.catalog, &l.rules, &s, &Values::new(), &BTreeSet::new())
                .unwrap_err()
                .to_string()
                .contains("cycle")
        )
    }
}

#[test]
fn precedence_bands() {
    let mut l = legacy::load().unwrap();
    let a = l.rules.rules[1].clone();
    let mut b = a.clone();
    b.id = "second".into();
    b.fix.insert("streamline".into(), "on".into());
    l.rules.rules = vec![a, b];
    let v = Map::from([
        ("streamline".into(), "on".into()),
        ("frame_generator".into(), "skodar".into()),
    ]);
    let run = |r: &Conflicts| solve(&l.catalog, r, &v, &Map::new(), &Default::default());
    assert!(run(&l.rules).is_err());
    l.rules.rules[1].priority = 20;
    let p = run(&l.rules).unwrap();
    assert_eq!(p.suppressed.len(), 1);
    assert_eq!(p.changes[0].after.as_ref().unwrap(), "off");
    for n in [9, 11, 40, 51] {
        l.rules.rules[1].priority = n;
        assert!(l.catalog.rules(&l.rules).is_err())
    }
}
