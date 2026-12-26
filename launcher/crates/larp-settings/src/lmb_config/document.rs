use super::*;
use larp_settings_core::{
    pipeline::{FgBackend, LatencyMode, PipelineIntent},
    registry::{Backend, RAW_BLOCK_REGISTRY, REGISTRY, SettingId},
    toml::{LmbDoc, LmbValue, migrate_in_place},
};

const SECTIONS: &[&str] = &[
    "",
    "meta",
    "display",
    "graphics",
    "graphics.game",
    "controls",
    "controls.bindings",
    "addons",
    "ui",
    "launcher",
    "updates",
    "mods",
    "achievements",
    "overrides",
    "raw_block",
];

fn remove_override_spellings(doc: &mut LmbDoc, section: &str, key: &str) {
    if section != "overrides" {
        return;
    }
    let spellings: Vec<String> = doc
        .section(section)
        .map(|(spelling, _)| spelling)
        .filter(|spelling| spelling.eq_ignore_ascii_case(key))
        .map(str::to_owned)
        .collect();
    for spelling in spellings {
        doc.remove(section, &spelling);
    }
}

fn project_changes(target: &mut LmbDoc, before: &LmbDoc, after: &LmbDoc, section: &str) {
    for (key, _) in before.section(section) {
        if after.get(section, key).is_none() {
            remove_override_spellings(target, section, key);
            target.remove(section, key);
        }
    }
    for (key, value) in after.section(section) {
        if before.get(section, key) != Some(value) {
            remove_override_spellings(target, section, key);
            target.set(section, key, value.clone());
        }
    }
}

fn legacy_value(value: &LmbValue) -> Option<TomlValue> {
    Some(match value {
        LmbValue::Bool(value) => TomlValue::Bool(*value),
        LmbValue::Int(value) => TomlValue::Int(*value),
        LmbValue::Float(value) => TomlValue::Float(*value),
        LmbValue::Str(value) => TomlValue::Str(value.clone()),
        LmbValue::Array(values) => TomlValue::Array(
            values
                .iter()
                .map(|value| value.as_str().map(str::to_owned))
                .collect::<Option<_>>()?,
        ),
        _ => return None,
    })
}

impl LmbConfig {
    /// Provide the structured document and a typed view for existing launcher services.
    pub fn from_document(mut doc: LmbDoc) -> Self {
        migrate_in_place(&mut doc);
        let mut cfg = Self::default();
        cfg.controls.bindings_rev = 0;
        for &section in SECTIONS {
            for (key, value) in doc.section(section) {
                if let Some(value) = legacy_value(value) {
                    cfg.apply_parsed_entry(section, key, value);
                }
            }
        }
        let intent = PipelineIntent::from_lmb(&doc);
        if intent.ray_reconstruction && cfg.graphics.upscaler == "dlss" {
            cfg.graphics.upscaler = "dlss-rr".into();
        }
        cfg.graphics.frame_generation = intent.fg_multiplier.as_str().into();
        let (generator, streamline) = match intent.fg_backend {
            FgBackend::Auto => ("dlss", "auto"),
            FgBackend::Off => ("off", "auto"),
            FgBackend::DlssStreamline => ("dlss", "on"),
            FgBackend::DlssNgx => ("dlss", "off"),
            FgBackend::Fsr => ("fsr", "auto"),
            FgBackend::Xess => ("xess", "auto"),
            FgBackend::Mvfg => ("mvfg", "auto"),
        };
        cfg.graphics.frame_generator = generator.into();
        cfg.graphics.streamline = streamline.into();
        if intent.fg_backend == FgBackend::Xess {
            cfg.graphics.xess_fg = intent.fg_multiplier.as_str().into();
        }
        let (reflex, warp) = match intent.latency_mode {
            LatencyMode::Off => ("off", "off"),
            LatencyMode::Reflex => ("on", "off"),
            LatencyMode::ReflexBoost => ("boost", "off"),
            LatencyMode::FrameWarp => ("on", "on"),
        };
        cfg.graphics.reflex = reflex.into();
        cfg.graphics.frame_warp = warp.into();

        // These values are still read by legacy launcher services and reports.
        for def in REGISTRY.iter().filter(|def| {
            def.section == "graphics"
                && def.id != SettingId::TreeTessellation
                && matches!(def.backend, Backend::GameBlock { .. })
        }) {
            if let Some(value) = doc
                .get(def.section, def.key)
                .and_then(LmbValue::scalar_text)
            {
                cfg.graphics.game.insert(def.key.into(), value);
            }
        }
        for def in RAW_BLOCK_REGISTRY {
            if let Some(value) = doc
                .get("raw_block", def.key)
                .and_then(LmbValue::scalar_text)
            {
                cfg.graphics.game.insert(def.key.into(), value);
            }
        }
        cfg.dedup_canonical_game_keys();
        cfg.ui.check_updates = cfg.updates.check_on_startup;
        cfg.migrate_legacy_controls_bindings();
        cfg.document = Some(doc);
        cfg
    }

    pub fn document(&self) -> LmbDoc {
        let mut doc = self.document.clone().unwrap_or_default();
        let baseline = self
            .document
            .as_ref()
            .map_or_else(Self::default, |source| Self::from_document(source.clone()));
        // Apply only changes made through the compatibility view. The source owns
        // canonical values, absent settings and tables the typed view cannot represent.
        let before = baseline.compatibility_projection();
        let after = self.compatibility_projection();
        for section in SECTIONS.iter().copied().chain(
            baseline
                .extra_sections
                .keys()
                .chain(self.extra_sections.keys())
                .map(String::as_str),
        ) {
            project_changes(&mut doc, &before, &after, section);
        }
        if !self.controls.bindings.is_empty()
            && before
                .section("controls.bindings")
                .ne(after.section("controls.bindings"))
        {
            doc.set(
                "controls",
                "bindings_rev",
                LmbValue::Int(i64::from(
                    self.controls.bindings_rev.max(CONTROLS_BINDINGS_REV),
                )),
            );
        }
        doc
    }

    fn compatibility_projection(&self) -> LmbDoc {
        let mut output = ConfigOutput::Document {
            doc: LmbDoc::new(),
            section: String::new(),
        };
        self.write_fields(&mut output);
        let ConfigOutput::Document { mut doc, .. } = output else {
            unreachable!()
        };
        migrate_in_place(&mut doc);
        doc
    }

    /// Returns true if any `(section, key)` was modified differently by both `self` and `disk`
    /// relative to `previous`.
    pub fn has_rebase_conflict(&self, previous: &Self, disk: &Self) -> bool {
        let before = previous.document();
        let mine = self.document();
        let latest = disk.document();
        let sections: std::collections::BTreeSet<&str> = SECTIONS
            .iter()
            .copied()
            .chain(previous.extra_sections.keys().map(String::as_str))
            .chain(self.extra_sections.keys().map(String::as_str))
            .chain(disk.extra_sections.keys().map(String::as_str))
            .collect();
        for section in sections {
            let keys: std::collections::BTreeSet<&str> = before
                .section(section)
                .map(|(k, _)| k)
                .chain(mine.section(section).map(|(k, _)| k))
                .chain(latest.section(section).map(|(k, _)| k))
                .collect();
            for key in keys {
                let b = before.get(section, key);
                let m = mine.get(section, key);
                let l = latest.get(section, key);
                if m != b && l != b && m != l {
                    return true;
                }
            }
        }
        false
    }

    /// Keep local edits while retaining unrelated changes made by an external writer.
    pub fn rebase_document(&mut self, previous: &Self, disk: &Self) {
        let before = previous.document();
        let mine = self.document();
        let mut latest = disk.document();
        for section in SECTIONS.iter().copied().chain(
            previous
                .extra_sections
                .keys()
                .chain(self.extra_sections.keys())
                .map(String::as_str),
        ) {
            project_changes(&mut latest, &before, &mine, section);
        }
        *self = Self::from_document(latest);
    }

    pub fn edit_document(&mut self, change: impl FnOnce(&mut LmbDoc)) {
        let mut doc = self.document();
        change(&mut doc);
        *self = Self::from_document(doc);
    }
}
