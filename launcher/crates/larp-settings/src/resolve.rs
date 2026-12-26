use crate::*;
use conflicts::Values;
#[derive(Clone, Debug, PartialEq)]
pub enum Provenance {
    Default,
    Preset,
    Owner,
    Cli,
    Inherited,
    EnvIni,
}
#[derive(Default)]
pub struct Layers {
    pub preset: Values,
    pub owner: Values,
    pub cli: Values,
    pub inherited: Values,
    pub env_ini: Values,
}
#[derive(Default)]
pub struct ResolvePlan {
    pub saved: Values,
    pub effective: Values,
    pub source: Map<Provenance>,
    pub pins: std::collections::BTreeSet<String>,
}
pub fn resolve(c: &Catalog, l: &Layers, f: &Values) -> Result<ResolvePlan> {
    c.validate()?;
    let mut plan = ResolvePlan::default();
    for s in &c.settings {
        let default = s
            .default_by
            .iter()
            .find(|b| b.r#if.eval(&l.owner, f) == Some(true))
            .map_or(&s.default, |b| &b.value);
        if !default.is_null() {
            plan.effective.insert(s.key.clone(), default.clone());
            plan.source.insert(s.key.clone(), Provenance::Default);
        }
    }
    for (layer, source) in [
        (&l.preset, Provenance::Preset),
        (&l.owner, Provenance::Owner),
        (&l.cli, Provenance::Cli),
        (&l.inherited, Provenance::Inherited),
        (&l.env_ini, Provenance::EnvIni),
    ] {
        for (k, v) in layer {
            let def = c.get(k)?;
            let env = matches!(source, Provenance::Inherited | Provenance::EnvIni);
            if env {
                ensure!(def.env.is_some());
                if v == ""
                    || v.is_null()
                    || source == Provenance::Inherited && l.env_ini.contains_key(k)
                {
                    continue;
                }
            }
            ensure!(
                def.domain.accepts(v) && (!matches!(source, Provenance::Preset) || def.preset),
                "invalid {k}"
            );
            if matches!(source, Provenance::Preset | Provenance::Owner) {
                plan.saved.insert(k.clone(), v.clone());
            }
            if env && def.lock_env || source == Provenance::Cli {
                plan.pins.insert(k.clone());
            }
            plan.effective.insert(k.clone(), v.clone());
            plan.source.insert(k.clone(), source.clone());
        }
    }
    Ok(plan)
}
#[test]
fn precedence() {
    let c = legacy::load().unwrap().catalog;
    let mut l = Layers::default();
    let k = "frame_rate";
    l.owner.insert(k.into(), "60".into());
    l.inherited.insert(k.into(), "30".into());
    l.env_ini.insert(k.into(), "120".into());
    let p = resolve(&c, &l, &Map::new()).unwrap();
    assert_eq!(p.effective[k], "120");
    assert_eq!(p.saved[k], "60");
    assert!(p.pins.contains(k));
    l.env_ini.insert(k.into(), "".into());
    let p = resolve(&c, &l, &Map::new()).unwrap();
    assert_eq!(p.effective[k], "60");
    assert!(p.pins.is_empty())
}
