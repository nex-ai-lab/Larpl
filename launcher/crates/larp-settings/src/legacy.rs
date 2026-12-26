use crate::*;
pub const V06: &str = "v0.6";
pub const V07: &str = "v0.7";
pub const V08: &str = "v0.8";
pub const V09: &str = "v0.9";
pub const V06_V3: &str = "516ab4598a7ffec2cd3be7a88606a6dc07d7fd79845cc230afef5a9852207405";
pub const V06_ZEN: &str = "5d0e3b2dc0fe6e9b36a988041c08bc15e5d77393da1495e5be8fdcb29d0a4764";

pub const REQUIREMENT: &str =
    "This launcher requires a v0.9.x (or compatible v0.8.x, v0.7.x or v0.6.x) runtime install.";

/// Parse an engine version tag (`"v0.7.0"`, `"0.7.1-rc1"`, `"v0.7"`, `"v0.6.3"`, etc.) into semver.
pub fn parse_engine_version(tag: &str) -> Option<semver::Version> {
    let trimmed = tag.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    if let Ok(v) = semver::Version::parse(stripped) {
        return Some(v);
    }
    // Support short major.minor tags like "v0.6", "v0.7", "v0.6-rc1", "v0.7-dev"
    let (core, rest) = match stripped.find(['-', '+']) {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, ""),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    semver::Version::parse(&format!("{major}.{minor}.0{rest}")).ok()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineCompat {
    V09(semver::Version),
    V08(semver::Version),
    V07(semver::Version),
    V06Legacy(semver::Version),
    Unsupported(String),
}

impl EngineCompat {
    pub fn native_series(&self) -> Option<(u64, u64)> {
        match self {
            EngineCompat::V09(v) | EngineCompat::V08(v) | EngineCompat::V07(v) => {
                Some((v.major, v.minor))
            }
            EngineCompat::V06Legacy(_) | EngineCompat::Unsupported(_) => None,
        }
    }

    pub fn is_native(&self) -> bool {
        self.native_series().is_some()
    }
}

pub fn check_engine_version(tag: &str) -> EngineCompat {
    match parse_engine_version(tag) {
        Some(v) if v.major == 0 && v.minor == 9 => EngineCompat::V09(v),
        Some(v) if v.major == 0 && v.minor == 8 => EngineCompat::V08(v),
        Some(v) if v.major == 0 && v.minor == 7 => EngineCompat::V07(v),
        Some(v) if v.major == 0 && v.minor == 6 => EngineCompat::V06Legacy(v),
        _ => EngineCompat::Unsupported(tag.trim().to_string()),
    }
}

pub fn canonical(tag: &str) -> &str {
    match check_engine_version(tag) {
        EngineCompat::V09(_) => V09,
        EngineCompat::V08(_) => V08,
        EngineCompat::V07(_) => V07,
        EngineCompat::V06Legacy(_) => V06,
        EngineCompat::Unsupported(_) => tag,
    }
}

/// Identifies a known CPU variant leaf binary.
/// For v0.7.x builds, SHA-256 pinning is unlocked (any valid rebuilt binary is accepted);
/// for legacy v0.6.x pin checks, `identify_pinned` preserves strict hash matching.
pub fn identify(version: &str, leaf: &str, sha: &str) -> Option<&'static str> {
    match check_engine_version(version) {
        EngineCompat::V09(_) | EngineCompat::V08(_) | EngineCompat::V07(_) => match leaf {
            "larp.exe" => Some("x86-64-v3"),
            "larp-znver5.exe" => Some("znver5"),
            "larp-alderlake.exe" => Some("alderlake"),
            _ => None,
        },
        EngineCompat::V06Legacy(_) => match (leaf, sha) {
            ("larp.exe", V06_V3) => Some("x86-64-v3"),
            ("larp-znver5.exe", V06_ZEN) => Some("znver5"),
            ("larp-alderlake.exe", _) if crate::hash(sha) => Some("alderlake"),
            _ => None,
        },
        EngineCompat::Unsupported(_) => None,
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Index {
    pub release: String,
    pub commit: String,
    pub universal_zip: Option<String>,
    pub files: Map<String>,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    pub key: String,
    pub env: String,
    pub skip: String,
    pub values: Map<String>,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quality {
    pub source: String,
    pub sha256: String,
    pub launcher: Map<String>,
    pub game: Map<String>,
}
impl Quality {
    // Compile Frontier's wildcard resets once per release. Only preset-owned
    // keys participate, so applying a preset never resets unrelated settings.
    fn complete(presets: &mut Map<Self>) {
        // Fix Cinematic (High End PC) preset self-conflict:
        // remove sync_interval = 2 alongside frame_generation = 2x,
        // and remove clamped alpha_transmission = ultra.
        if let Some(cinematic) = presets.get_mut("Cinematic") {
            cinematic.game.remove("sync_interval");
            cinematic.game.remove("alpha_transmission");
        }
        let mut launcher = Map::new();
        let mut game = Map::new();
        for p in presets.values() {
            for key in p.launcher.keys() {
                launcher.insert(key.clone(), String::from("default"));
            }
            for key in p.game.keys() {
                game.insert(key.clone(), String::from("default"));
            }
        }
        // Keep sync_interval and alpha_transmission in the preset reset set so switching
        // presets cleanly clears any stale values from older installs.
        game.entry("sync_interval".into())
            .or_insert_with(|| String::from("default"));
        game.entry("alpha_transmission".into())
            .or_insert_with(|| String::from("default"));
        for p in presets.values_mut() {
            let mut options = launcher.clone();
            let mut settings = game.clone();
            options.append(&mut p.launcher);
            settings.append(&mut p.game);
            p.launcher = options;
            p.game = settings;
        }
    }

    /// Replace every preset-owned value, including resets for omitted keys.
    pub fn patch(&self, options: &mut Map<String>, game: &mut Map<String>) {
        options.extend(self.launcher.clone());
        game.extend(self.game.clone());
    }
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub sources: Map<String>,
    pub defaults: Map<String>,
    pub inherit: Vec<String>,
    pub options: Map<[String; 2]>,
    pub shipped: Map<String>,
    pub mapping: Vec<Mapping>,
    pub computed: Map<String>,
    pub protocol: String,
    pub title: String,
    pub paths: Map<String>,
}
pub struct Legacy {
    pub quality: Map<Quality>,
    pub index: Index,
    pub catalog: Catalog,
    pub rules: Conflicts,
    pub plan: Plan,
    pub preset: Preset,
}
pub fn load() -> Result<Legacy> {
    load_for(V06)
}
pub fn load_for(release: &str) -> Result<Legacy> {
    let compat = check_engine_version(release);
    ensure!(!matches!(compat, EngineCompat::Unsupported(_)), REQUIREMENT);
    macro_rules! embedded {
        ($name:literal) => {
            include_bytes!(concat!("../../../compat/v0.6/", $name)).as_slice()
        };
    }
    let signed = embedded!("index.sha256");
    ed25519_dalek::VerifyingKey::from_bytes(embedded!("fixture.pub").try_into()?)?.verify_strict(
        signed,
        &ed25519_dalek::Signature::from_bytes(embedded!("index.sig").try_into()?),
    )?;
    macro_rules! read {
        ($name:literal) => {{
            let b = embedded!($name);
            ensure!(
                std::str::from_utf8(signed)?
                    .lines()
                    .any(|l| l == format!("{}  {}", digest(b), $name))
            );
            parse(b)?
        }};
    }
    let mut quality = read!("quality.json");
    Quality::complete(&mut quality);
    let mut index: Index = read!("manifest.json");
    let catalog: Catalog = read!("settings-schema.json");
    ensure!(index.release == V06 && catalog.release == V06);
    let (v3, zen) = (V06_V3, V06_ZEN);
    ensure!(v3 != zen && hash(v3) && hash(zen));
    for (path, token, pin) in [
        ("bin/larp.exe", "V06_V3", v3),
        ("bin/larp-znver5.exe", "V06_ZEN", zen),
    ] {
        let slot = index.files.get_mut(path).context("missing v0.6 pin")?;
        ensure!(slot == token);
        *slot = pin.into();
    }
    let legacy = Legacy {
        quality,
        index,
        catalog,
        rules: read!("conflicts.json"),
        plan: read!("launch-plan.json"),
        preset: read!("preset.json"),
    };
    let c = &legacy.catalog;
    ensure!(
        c.release == V06
            && legacy.index.commit == c.commit
            && legacy.index.release == c.release
            && legacy
                .index
                .files
                .get("bin/larp.exe")
                .is_some_and(|v| identify(V06, "larp.exe", v).is_some())
            && legacy
                .index
                .files
                .get("bin/larp-znver5.exe")
                .is_some_and(|v| identify(V06, "larp-znver5.exe", v).is_some())
    );
    c.validate()?;
    c.rules(&legacy.rules)?;
    c.preset(&legacy.preset)?;
    Ok(legacy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_engine_compat_unlocks_v07_and_keeps_v06_while_rejecting_v05() {
        assert!(matches!(
            check_engine_version("v0.7.0"),
            EngineCompat::V07(_)
        ));
        assert!(matches!(
            check_engine_version("v0.7.4-hotfix.1"),
            EngineCompat::V07(_)
        ));
        assert!(matches!(
            check_engine_version("0.7.99"),
            EngineCompat::V07(_)
        ));
        assert!(matches!(
            check_engine_version("v0.6.3"),
            EngineCompat::V06Legacy(_)
        ));
        assert!(matches!(
            check_engine_version("v0.5.3"),
            EngineCompat::Unsupported(_)
        ));
        assert!(matches!(
            check_engine_version("v0.10.0"),
            EngineCompat::Unsupported(_)
        ));
        assert!(load_for("v0.7.0").is_ok());
        assert!(load_for("v0.7.2-rc1").is_ok());
        assert!(load_for("v0.6.0").is_ok());
        assert!(load_for("v0.5.3").is_err());
        assert_eq!(
            identify("v0.7.0", "larp-alderlake.exe", "anyhash"),
            Some("alderlake")
        );
        assert_eq!(
            identify("v0.7.0", "larp-znver5.exe", "anyhash"),
            Some("znver5")
        );
        assert_eq!(identify("v0.7.0", "larp.exe", "anyhash"), Some("x86-64-v3"));
    }

    #[test]
    fn v09_and_v08_runtimes_are_native_while_v07_and_v06_stay_supported() {
        for tag in ["v0.9.0", "0.9.0", "0.9.0-moonshot", "v0.9.1-rc1", "v0.9"] {
            let compat = check_engine_version(tag);
            assert!(matches!(compat, EngineCompat::V09(_)), "{tag}");
            assert_eq!(compat.native_series(), Some((0, 9)), "{tag}");
            assert_eq!(canonical(tag), V09, "{tag}");
            assert!(load_for(tag).is_ok(), "{tag}");
            assert_eq!(
                identify(tag, "larp-znver5.exe", "anyhash"),
                Some("znver5"),
                "{tag}"
            );
        }
        for tag in [
            "v0.8.0",
            "0.8.1",
            "v0.8.3",
            "v0.8.1-hotfix.1",
            "v0.8.0-rc1",
            "v0.8",
        ] {
            let compat = check_engine_version(tag);
            assert!(matches!(compat, EngineCompat::V08(_)), "{tag}");
            assert!(compat.is_native(), "{tag}");
            assert_eq!(compat.native_series(), Some((0, 8)), "{tag}");
            assert_eq!(canonical(tag), V08, "{tag}");
            assert!(load_for(tag).is_ok(), "{tag}");
            assert_eq!(
                identify(tag, "larp.exe", "anyhash"),
                Some("x86-64-v3"),
                "{tag}"
            );
            assert_eq!(
                identify(tag, "larp-znver5.exe", "anyhash"),
                Some("znver5"),
                "{tag}"
            );
            assert_eq!(
                identify(tag, "larp-alderlake.exe", "anyhash"),
                Some("alderlake"),
                "{tag}"
            );
            assert_eq!(identify(tag, "title.exe", "anyhash"), None, "{tag}");
        }
        for tag in ["v0.7.0", "v0.7.1", "0.7.2-rc1"] {
            let compat = check_engine_version(tag);
            assert!(matches!(compat, EngineCompat::V07(_)), "{tag}");
            assert_eq!(compat.native_series(), Some((0, 7)), "{tag}");
            assert_eq!(canonical(tag), V07, "{tag}");
            assert!(load_for(tag).is_ok(), "{tag}");
            assert_eq!(
                identify(tag, "larp.exe", "anyhash"),
                Some("x86-64-v3"),
                "{tag}"
            );
        }
        for tag in ["v0.6.0", "v0.6.3"] {
            let compat = check_engine_version(tag);
            assert!(matches!(compat, EngineCompat::V06Legacy(_)), "{tag}");
            assert!(!compat.is_native(), "{tag}");
            assert_eq!(canonical(tag), V06, "{tag}");
            assert_eq!(load_for(tag).unwrap().index.release, V06, "{tag}");
            assert_eq!(
                identify(tag, "larp.exe", V06_V3),
                Some("x86-64-v3"),
                "{tag}"
            );
            assert_eq!(identify(tag, "larp.exe", "anyhash"), None, "{tag}");
        }
        for tag in ["v0.5.0", "v0.10.0", "1.0.0", "v1.9.0", "v0.90.0", "garbage"] {
            let compat = check_engine_version(tag);
            assert!(matches!(compat, EngineCompat::Unsupported(_)), "{tag}");
            assert!(!compat.is_native(), "{tag}");
            assert_eq!(canonical(tag), tag, "{tag}");
            let err = load_for(tag).err().map(|e| e.to_string());
            assert_eq!(err.as_deref(), Some(REQUIREMENT), "{tag}");
            assert_eq!(identify(tag, "larp.exe", "anyhash"), None, "{tag}");
        }
        assert!(REQUIREMENT.contains("v0.9.x"));
        assert!(!REQUIREMENT.contains("requires a v0.7.x (or compatible v0.6.x)"));
    }

    #[test]
    fn quality_targets() {
        let l = load().unwrap();
        assert_eq!(l.quality.len(), 6);
        for (label, console, res, rate, scale) in [
            ("Low-End PC", "s", "1920x1080", "30", "performance"),
            ("Series S (XSS)", "s", "2560x1440", "unlimited", "balanced"),
            ("Series X (XSX)", "x", "2560x1440", "unlimited", "quality"),
            ("PS5 Pro", "x", "default", "unlimited", "quality"),
            ("Cinematic", "x", "3840x2160", "unlimited", "balanced"),
        ] {
            let p = &l.quality[label];
            let mut o = Map::new();
            let mut g = Map::from([("sync_interval".into(), "1".into())]);
            p.patch(&mut o, &mut g);
            assert_eq!(o["_console"], console);
            assert_eq!(g["resolution"], res);
            assert_eq!(g["frame_rate"], rate);
            assert_eq!(g["upscaler_mode"], scale);
            // Cinematic self-conflict removed: sync_interval and alpha_transmission are both default.
            assert_eq!(g["sync_interval"], "default");
            assert_eq!(g["alpha_transmission"], "default");
            assert!(!g.contains_key("desired_fps") && !g.contains_key("*") && !o.contains_key("*"));
        }
    }

    #[test]
    fn cinematic_to_low_end_resets_both_layers() {
        let l = load().unwrap();
        let low = &l.quality["Low-End PC"];
        let mut clean = (Map::new(), Map::new());
        low.patch(&mut clean.0, &mut clean.1);
        let mut switched = (Map::new(), Map::new());
        l.quality["Cinematic"].patch(&mut switched.0, &mut switched.1);
        assert_eq!(switched.1["tex_lod_scale_global"], "4");
        assert_eq!(switched.1["bvh_quality"], "ultra+");
        low.patch(&mut switched.0, &mut switched.1);
        assert_eq!(switched, clean);
        assert_eq!(switched.1["tex_lod_scale_global"], "default");
        assert_eq!(switched.1["bvh_quality"], "default");

        let mut options = Map::from([
            ("bindings".into(), "custom".into()),
            ("game_path".into(), "custom".into()),
        ]);
        let mut game = Map::from([
            ("hdr".into(), "on".into()),
            ("save_slot".into(), "2".into()),
        ]);
        for p in l.quality.values() {
            p.patch(&mut options, &mut game);
            assert_eq!(options["bindings"], "custom");
            assert_eq!(options["game_path"], "custom");
            assert_eq!(game["hdr"], "on");
            assert_eq!(game["save_slot"], "2");
        }
    }
}
