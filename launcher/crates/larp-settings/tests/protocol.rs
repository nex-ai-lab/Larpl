use ed25519_dalek::{Signer, SigningKey};
use larp_settings::*;
use serde_json::json;
fn manifest() -> Manifest {
    let h = "1".repeat(64);
    serde_json::from_value(json!({
"format":"larp.launcher","major":1,"minor":4,"release":"0.6.0","commit":"fixture","min_launcher":"0.1.0",
"required":["run-v1"],"features":["run-v1"],"binaries":{"x86-64-v3":{"path":"bin/larp.exe","sha256":h}},
"select":"cpu-variant","files":{"bin/larp.exe":h,"bin/settings-schema.json":h,"bin/conflicts.json":h},
"requires":{"always":[],"streamline":[],"skodar":[]},
"paths":{"title_hint":"game-dir.txt","options":"options.ini","game_settings":"data/1234ABCD/settings.ini","bindings":"bindings.ini","controls":"controls.ini","env":"env.ini","ui":"launcher.ini","data":"data","saves":"saves","logs":"logs","cache_default":"cache"},
"launch":{"protocol":"run-v1","cwd":"root","console":"series-x","mutex":"one","channel":0},
"catalog":{"schema":"bin/settings-schema.json","conflicts":"bin/conflicts.json","presets":[],"query":false},
"cache":{"shader_hash":h,"pack":h,"tune":h,"abi":"v1","segments":{}},
"updates":{"channel":"off"},"issues":"https://github.com/larp-more-better/larp-more-better/issues/new","extensions":{"future":[]}
})).unwrap()
}
#[test]
fn duplicate_depth_and_finite() {
    for bad in [
        r#"{"a":1,"\u0061":2}"#,
        r#"{"extensions":{"k":false,"k":true}}"#,
        "1e999",
        "NaN",
        "\u{feff}{}",
        &format!("{}0{}", "[".repeat(33), "]".repeat(33)),
    ] {
        assert!(parse::<Value>(bad.as_bytes()).is_err())
    }
    assert!(parse::<Value>(&vec![b' '; (4 << 20) + 1]).is_err())
}
#[test]
fn traversal() {
    for p in [
        "",
        "/root",
        "bin//exe",
        "bin/../exe",
        "C:/exe",
        "host:file",
        "bin\\a",
        ".. /x",
        "aux.txt",
        "./a",
        "x/",
    ] {
        assert!(!relative(p), "{p}")
    }
}
#[test]
fn signature_negotiation() {
    let mut m = manifest();
    let b = canonical(&m).unwrap();
    assert_eq!(b.last(), Some(&b'\n'));
    let signing = SigningKey::from_bytes(&[9; 32]);
    let sig = signing.sign(&b).to_bytes();
    let pk = signing.verifying_key().to_bytes();
    assert!(Manifest::signed(&b, &sig, &pk, &["run-v1"]).is_ok());
    assert!(Manifest::signed(&b, &sig, &pk, &[]).is_err());
    assert!(Manifest::signed(&b, &[0; 64], &pk, &["run-v1"]).is_err());
    m.major = 2;
    assert!(m.validate(&["run-v1"]).is_err());
    m.major = 1;
    m.requires.skodar.push("missing.dll".into());
    assert!(m.validate(&["run-v1"]).is_err())
}
#[test]
fn unknown_and_type() {
    let mut m = serde_json::to_value(manifest()).unwrap();
    m["launch"]["extra"] = json!(true);
    assert!(parse::<Manifest>(&canonical(&m).unwrap()).is_err());
    let d = Domain::Decimal {
        min: 0.1,
        max: 1.0,
        step: 0.1,
    };
    assert!(d.accepts(&json!(0.3)));
    assert!(!d.accepts(&json!(0.31)));
    assert!(!d.accepts(&json!("0.3")))
}
#[test]
fn dead_and_sparse() {
    let l = legacy::load().unwrap();
    for k in [
        "desired_fps",
        "max_refresh",
        "frame_pacing",
        "LARP_FRAME_PACING_FPS",
    ] {
        let mut p = l.preset.clone();
        p.set.insert(k.into(), "auto".into());
        assert!(l.catalog.preset(&p).is_err());
        let mut c = l.catalog.clone();
        c.settings[0].key = k.into();
        assert!(c.validate().is_err())
    }
    let mut p = l.preset.clone();
    let orig = Map::from([("vsync".into(), "on".into())]);
    let after = conflicts::patch(&l.catalog, &p, &orig, &Map::new()).unwrap();
    assert_eq!(after["vsync"], "on");
    assert_eq!(after["frame_rate"], "unlimited");
    p.unset.push("frame_rate".into());
    assert!(l.catalog.preset(&p).is_err());
    p.set.clear();
    assert_eq!(
        conflicts::patch(&l.catalog, &p, &after, &Map::new()).unwrap(),
        orig
    );
}
#[test]
fn strict_rules() {
    let l = legacy::load().unwrap();
    let mut r = l.rules.clone();
    r.rules[0].when =
        serde_json::from_value(json!({"ref":"f.base","op":"in","value":[1,true]})).unwrap();
    assert!(l.catalog.rules(&r).is_err());
    r.rules[0].when = Expr::All { all: vec![] };
    r.rules[0].fix.insert("desired_fps".into(), Value::Null);
    assert!(l.catalog.rules(&r).is_err())
}
#[test]
fn immutable_mapping() {
    let keys: Value = parse(include_bytes!("../../../contracts/keys.lock")).unwrap();
    let c = legacy::load().unwrap().catalog;
    assert_eq!(keys.as_object().unwrap().len(), c.settings.len());
    for s in c.settings {
        assert_eq!(
            keys[&s.key],
            json!({"codec":s.codec,"ini":s.ini,"owner":s.owner,"env":s.env})
        )
    }
}
#[test]
fn bounded_chain() {
    let mut l = legacy::load().unwrap();
    let template = l.rules.rules[0].clone();
    l.rules.rules.clear();
    for n in 0..9 {
        let mut rule = template.clone();
        rule.id = format!("link{n}");
        rule.when = serde_json::from_value(
            json!({"ref":"s.fg_target","op":"eq","value":format!("{}",n+10)}),
        )
        .unwrap();
        rule.fix = Map::from([("fg_target".into(), format!("{}", n + 11).into())]);
        l.rules.rules.push(rule)
    }
    let values = Map::from([("fg_target".into(), "10".into())]);
    let run = |rules: &Conflicts| {
        conflicts::solve(&l.catalog, rules, &values, &Map::new(), &Default::default())
    };
    assert!(
        run(&l.rules)
            .unwrap_err()
            .to_string()
            .contains("eight-pass")
    );
    l.rules.rules.pop();
    let p = run(&l.rules).unwrap();
    assert_eq!(p.changes[0].after, Some(json!("18")))
}
