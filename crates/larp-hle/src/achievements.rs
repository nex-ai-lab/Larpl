//! Built-in offline achievements capture, persistence, quiet-import state machine,
//! mod coexistence, and overlay bridge.
//!
//! Achievement progress updates emitted by the title's statically linked XSAPI
//! layer are observed read-only inside `modules/xuser.rs::token_async` before
//! returning `FAILED_TO_GET_TOKEN`. No guest memory or `libHttpClient.GDK.dll`
//! IAT slots are patched, keeping third-party achievement DLLs compatible.

pub mod catalog;
pub mod sound;

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use larp_ingame_ui::achievements::{
    AchievementNotice, AchievementRowView, AchievementSettingsView, AchievementTier,
    AchievementToastPosition, AchievementToastsMode, AchievementsSnapshot, MAX_ACHIEVEMENTS,
};
use larp_ingame_ui::line::Line;

use crate::runtime::Title;
use crate::settings::lmb_config;

use self::catalog::{BASE_COUNT, Catalog, CatalogEntry, PLATINUM_ID};

pub type ToastsMode = AchievementToastsMode;
pub type ToastPosition = AchievementToastPosition;

/// Hard upper bound on inspected HTTP request bodies from `token_async`.
pub const MAX_PAYLOAD_BYTES: usize = 64 * 1024;
/// Maximum accepted numeric achievement ID (`1..=4096`).
pub const MAX_ACHIEVEMENT_ID: u32 = 4096;
/// First-run quiet-import window suppressing retro-reported unlock bombardment.
pub const QUIET_IMPORT_WINDOW: Duration = Duration::from_secs(60);
/// Maximum queued toast notices waiting for the overlay shell to drain.
const MAX_PENDING_NOTICES: usize = 32;

/// User configuration mapped from `[achievements]` in `lmb.toml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AchievementsConfig {
    pub enabled: bool,
    pub toasts: ToastsMode,
    pub sound: bool,
    pub volume: u8,
    pub position: ToastPosition,
    pub hide_secrets: bool,
    pub progress_toasts: bool,
}

impl Default for AchievementsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            toasts: ToastsMode::Auto,
            sound: true,
            volume: 50,
            position: ToastPosition::TopCenter,
            hide_secrets: true,
            progress_toasts: false,
        }
    }
}

impl AchievementsConfig {
    pub const fn to_ui_view(self) -> AchievementSettingsView {
        AchievementSettingsView {
            enabled: self.enabled,
            toasts: self.toasts,
            sound: self.sound,
            volume: self.volume,
            position: self.position,
            hide_secrets: self.hide_secrets,
            progress_toasts: self.progress_toasts,
        }
    }

    pub fn from_ui_view(v: AchievementSettingsView) -> Self {
        Self {
            enabled: v.enabled,
            toasts: v.toasts,
            sound: v.sound,
            volume: v.volume.min(100),
            position: v.position,
            hide_secrets: v.hide_secrets,
            progress_toasts: v.progress_toasts,
        }
    }

    /// Returns whether built-in live unlock toasts should display given external mod presence.
    pub const fn should_show_live_toast(self, external_mod_active: bool) -> bool {
        if !self.enabled {
            return false;
        }
        match self.toasts {
            ToastsMode::Auto => !external_mod_active,
            ToastsMode::On => true,
            ToastsMode::Off => false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AchievementEntry {
    pub percent: u8,
    pub unlocked_at: Option<u64>,
    pub imported: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpdateOutcome {
    pub dirty: bool,
    pub notices: Vec<AchievementNotice>,
    pub chime_tier: Option<AchievementTier>,
}

/// Fast URL gate for Xbox Live achievements update URLs (`achievements/<scid>/update`).
///
/// Accepts case-insensitive scheme and host plus optional `:443`, and rejects
/// query strings, fragments, empty segments, or unexpected paths.
pub fn is_achievements_update_url(url: &str) -> bool {
    if url.len() < 50 || url.contains('?') || url.contains('#') {
        return false;
    }
    let Some(rest) = strip_ascii_prefix(url, "https://") else {
        return false;
    };
    let Some((authority, path)) = rest.split_once('/') else {
        return false;
    };
    if !(authority.eq_ignore_ascii_case("achievements.xboxlive.com")
        || authority.eq_ignore_ascii_case("achievements.xboxlive.com:443"))
    {
        return false;
    }
    let mut parts = path.split('/');
    let Some("users") = parts.next() else {
        return false;
    };
    let Some(user) = parts.next() else {
        return false;
    };
    let Some("achievements") = parts.next() else {
        return false;
    };
    let Some(scid) = parts.next() else {
        return false;
    };
    let Some("update") = parts.next() else {
        return false;
    };
    if parts.next().is_some() {
        return false;
    }
    valid_path_segment(user) && valid_path_segment(scid)
}

fn strip_ascii_prefix<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        s.get(prefix.len()..)
    } else {
        None
    }
}

fn valid_path_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && seg.bytes().all(|b| b.is_ascii_graphic() && b != b'\\' && b != b'?')
}

/// Parses an XSAPI `progressUpdate` JSON payload using a strict RFC 8259 parser.
///
/// Expects `{"action":"progressUpdate",...,"achievements":[{"id":"<N>","percentComplete":<P>}]}`.
/// Accepts string or numeric IDs, ignores IDs `0` or `> 4096`, and clamps percent to `0..=100`.
pub fn parse_progress_update(body: &[u8]) -> Option<Vec<(u32, u8)>> {
    if body.is_empty() || body.len() > MAX_PAYLOAD_BYTES {
        return None;
    }
    let text = std::str::from_utf8(body).ok()?;
    let root = json::parse(text).ok()?;
    let obj = root.as_object()?;
    let action = obj.get("action")?.as_str()?;
    if action != "progressUpdate" {
        return None;
    }
    let list = obj.get("achievements")?.as_array()?;
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let Some(entry) = item.as_object() else {
            continue;
        };
        let Some(id) = entry.get("id").and_then(parse_achievement_id) else {
            continue;
        };
        if id == 0 || id > MAX_ACHIEVEMENT_ID {
            continue;
        }
        let Some(pct) = entry.get("percentComplete").and_then(parse_percent) else {
            continue;
        };
        out.push((id, pct));
    }
    Some(out)
}

fn parse_achievement_id(val: &json::Value) -> Option<u32> {
    match val {
        json::Value::Str(s) => {
            if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            s.parse::<u32>().ok()
        }
        json::Value::Int(i) if *i >= 0 => u32::try_from(*i).ok(),
        json::Value::Float(f) if f.is_finite() && *f >= 0.0 && f.fract() == 0.0 => {
            (*f <= u32::MAX as f64).then_some(*f as u32)
        }
        _ => None,
    }
}

fn parse_percent(val: &json::Value) -> Option<u8> {
    match val {
        json::Value::Int(i) => Some((*i).clamp(0, 100) as u8),
        json::Value::Float(f) if f.is_finite() => {
            if *f <= 0.0 {
                Some(0)
            } else if *f >= 100.0 {
                Some(100)
            } else {
                // Floor below 100.0 so 99.6 never unlocks prematurely.
                Some(f.floor() as u8)
            }
        }
        _ => None,
    }
}

/// Parses LarpCity-compatible `achievements.txt` (`<id>\t<percent>` per line).
pub fn parse_achievements_txt(text: &str) -> BTreeMap<u32, u8> {
    let mut out = BTreeMap::new();
    for raw in text.lines() {
        let line = raw.trim_start_matches('\u{feff}').trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(id_str) = parts.next() else { continue };
        let Some(pct_str) = parts.next() else { continue };
        let Ok(id) = id_str.parse::<u32>() else { continue };
        let Ok(pct) = pct_str.parse::<u32>() else { continue };
        if id == 0 || id > MAX_ACHIEVEMENT_ID {
            continue;
        }
        let clamped = pct.min(100) as u8;
        out.entry(id)
            .and_modify(|prev: &mut u8| {
                if clamped > *prev {
                    *prev = clamped;
                }
            })
            .or_insert(clamped);
    }
    out
}

/// Per-title achievement state, quiet-import state machine, and serializer.
#[derive(Clone, Debug)]
pub struct AchievementStore {
    pub title_id: u32,
    pub seeded_quiet_import: bool,
    quiet_window_started: Option<Instant>,
    pub json_path: Option<PathBuf>,
    pub catalog: Catalog,
    pub entries: BTreeMap<u32, AchievementEntry>,
}

impl AchievementStore {
    pub fn new(title_id: u32, json_path: Option<PathBuf>, catalog: Catalog) -> Self {
        Self {
            title_id,
            seeded_quiet_import: false,
            quiet_window_started: None,
            json_path,
            catalog,
            entries: BTreeMap::new(),
        }
    }

    /// Loads `<data>/<title_id>/achievements.json` or falls back to sibling `achievements.txt`.
    pub fn load_for_title(title: &Title) -> Self {
        let json_path = (!title.storage.as_os_str().is_empty()).then(|| title.achievements_file());
        let tsv_path = json_path
            .as_ref()
            .map(|p| p.with_file_name("achievements-catalog.tsv"));
        let catalog = Catalog::for_title(title.id, tsv_path.as_deref());
        let mut store = Self::new(title.id, json_path.clone(), catalog);

        let Some(path) = json_path else {
            return store;
        };

        match std::fs::read(&path) {
            Ok(bytes) => {
                if std::str::from_utf8(&bytes)
                    .ok()
                    .is_some_and(|text| store.load_json_str(text))
                {
                    return store;
                }
                let backup = backup_corrupt_json(&path);
                tracing::warn!(
                    path = %path.display(),
                    backup = ?backup.as_ref().map(|p| p.display().to_string()),
                    "achievements: could not parse achievements.json; backed up and starting clean"
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let txt_path = path.with_file_name("achievements.txt");
                if let Ok(text) = std::fs::read_to_string(&txt_path) {
                    let imported = parse_achievements_txt(&text);
                    if !imported.is_empty() {
                        let count = imported.len();
                        for (id, percent) in imported {
                            store.entries.insert(
                                id,
                                AchievementEntry {
                                    percent,
                                    unlocked_at: None,
                                    imported: true,
                                },
                            );
                        }
                        store.check_platinum_quiet();
                        tracing::info!(
                            path = %txt_path.display(),
                            count,
                            "achievements: silently imported existing achievements.txt"
                        );
                    }
                }
            }
            Err(e) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %e,
                    "achievements: could not read achievements.json; starting clean"
                );
            }
        }

        store
    }

    /// Parses schema v1 `achievements.json` into `self`.
    pub fn load_json_str(&mut self, text: &str) -> bool {
        let Ok(root) = json::parse(text) else {
            return false;
        };
        let Some(obj) = root.as_object() else {
            return false;
        };
        if let Some(schema) = obj.get("schema").and_then(|v| v.as_i64())
            && schema != 1
        {
            return false;
        }
        self.seeded_quiet_import = obj
            .get("seeded_quiet_import")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        self.entries.clear();
        if let Some(entries_obj) = obj.get("entries").and_then(|v| v.as_object()) {
            for (k, v) in entries_obj {
                let Ok(id) = k.parse::<u32>() else { continue };
                if id == 0 || id > MAX_ACHIEVEMENT_ID {
                    continue;
                }
                let Some(eobj) = v.as_object() else { continue };
                let Some(pct) = eobj.get("percent").and_then(parse_percent) else {
                    continue;
                };
                let unlocked_at = eobj
                    .get("unlocked_at")
                    .and_then(|u| u.as_i64())
                    .and_then(|u| u64::try_from(u).ok());
                let imported = eobj
                    .get("imported")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                self.entries.insert(
                    id,
                    AchievementEntry {
                        percent: pct,
                        unlocked_at,
                        imported,
                    },
                );
            }
        }
        true
    }

    /// Applies monotonic progress updates through the 60s quiet-import state machine.
    pub fn apply_updates(
        &mut self,
        updates: &[(u32, u8)],
        now: Instant,
        unix_now: u64,
        cfg: &AchievementsConfig,
        external_mod_active: bool,
    ) -> UpdateOutcome {
        let mut outcome = UpdateOutcome::default();
        if !cfg.enabled || updates.is_empty() {
            return outcome;
        }

        if !self.seeded_quiet_import {
            let started = *self.quiet_window_started.get_or_insert(now);
            if now.duration_since(started) >= QUIET_IMPORT_WINDOW {
                self.seeded_quiet_import = true;
                outcome.dirty = true;
            }
        }

        let quiet = !self.seeded_quiet_import;
        let allow_toast = !quiet && cfg.should_show_live_toast(external_mod_active);
        let allow_sound = allow_toast && cfg.sound && cfg.volume > 0;
        let mut unlocked_any_base = false;

        for &(id, raw_pct) in updates {
            if id == 0 || id > MAX_ACHIEVEMENT_ID {
                continue;
            }
            let new_pct = raw_pct.min(100);
            let old = self.entries.get(&id).copied().unwrap_or_default();
            if new_pct <= old.percent {
                continue;
            }
            let unlocked_now = old.percent < 100 && new_pct == 100;
            let entry = if quiet {
                AchievementEntry {
                    percent: new_pct,
                    unlocked_at: old.unlocked_at,
                    imported: true,
                }
            } else if unlocked_now {
                AchievementEntry {
                    percent: 100,
                    unlocked_at: Some(unix_now),
                    imported: false,
                }
            } else {
                AchievementEntry {
                    percent: new_pct,
                    unlocked_at: old.unlocked_at,
                    imported: old.imported,
                }
            };
            self.entries.insert(id, entry);
            outcome.dirty = true;

            if unlocked_now && (1..=BASE_COUNT).contains(&id) {
                unlocked_any_base = true;
            }

            if !quiet && allow_toast {
                let meta = self.catalog.resolve(id);
                if unlocked_now {
                    outcome
                        .notices
                        .push(build_unlock_notice(&meta, cfg.position, false));
                    if allow_sound {
                        outcome.chime_tier = Some(pick_higher_tier(outcome.chime_tier, meta.tier));
                    }
                } else if cfg.progress_toasts && crossed_progress_milestone(old.percent, new_pct) {
                    outcome
                        .notices
                        .push(build_progress_notice(&meta, new_pct, cfg.position));
                }
            }
        }

        if unlocked_any_base && self.all_base_unlocked() && self.percent_of(PLATINUM_ID) < 100 {
            self.entries.insert(
                PLATINUM_ID,
                AchievementEntry {
                    percent: 100,
                    unlocked_at: if quiet { None } else { Some(unix_now) },
                    imported: quiet,
                },
            );
            outcome.dirty = true;
            if !quiet && allow_toast {
                let meta = self.catalog.resolve(PLATINUM_ID);
                outcome
                    .notices
                    .push(build_unlock_notice(&meta, cfg.position, false));
                if allow_sound {
                    outcome.chime_tier = Some(AchievementTier::Mythic);
                }
            }
        }

        outcome
    }

    /// Flips `seeded_quiet_import` to `true` once 60s have elapsed since the first burst.
    /// Returns `true` when state transitioned and should be persisted.
    pub fn maybe_finish_quiet_window(&mut self, now: Instant) -> bool {
        if self.seeded_quiet_import {
            return false;
        }
        let Some(started) = self.quiet_window_started else {
            return false;
        };
        if now.duration_since(started) >= QUIET_IMPORT_WINDOW {
            self.seeded_quiet_import = true;
            return true;
        }
        false
    }

    fn check_platinum_quiet(&mut self) {
        if self.catalog.has_platinum
            && self.all_base_unlocked()
            && self.percent_of(PLATINUM_ID) < 100
        {
            self.entries.insert(
                PLATINUM_ID,
                AchievementEntry {
                    percent: 100,
                    unlocked_at: None,
                    imported: true,
                },
            );
        }
    }

    fn all_base_unlocked(&self) -> bool {
        self.catalog.has_platinum
            && (1..=BASE_COUNT).all(|id| self.percent_of(id) >= 100)
    }

    pub fn percent_of(&self, id: u32) -> u8 {
        self.entries.get(&id).map_or(0, |e| e.percent)
    }

    /// Serializes Schema v1 `achievements.json` deterministically.
    pub fn serialize_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.entries.len() * 72);
        out.push_str("{\n");
        out.push_str("  \"schema\": 1,\n");
        out.push_str(&format!("  \"title_id\": \"{:08X}\",\n", self.title_id));
        out.push_str(&format!(
            "  \"seeded_quiet_import\": {},\n",
            if self.seeded_quiet_import { "true" } else { "false" }
        ));
        if self.entries.is_empty() {
            out.push_str("  \"entries\": {}\n");
        } else {
            out.push_str("  \"entries\": {\n");
            let total = self.entries.len();
            for (idx, (id, entry)) in self.entries.iter().enumerate() {
                let unlocked_str = match entry.unlocked_at {
                    Some(ts) => ts.to_string(),
                    None => "null".to_owned(),
                };
                let comma = if idx + 1 < total { "," } else { "" };
                out.push_str(&format!(
                    "    \"{id}\": {{ \"percent\": {}, \"unlocked_at\": {unlocked_str}, \"imported\": {} }}{comma}\n",
                    entry.percent.min(100),
                    if entry.imported { "true" } else { "false" }
                ));
            }
            out.push_str("  }\n");
        }
        out.push_str("}\n");
        out
    }

    /// Serializes LarpCity-compatible `achievements.txt` (`<id>\t<percent>\n`) for
    /// base achievements `1..=54` (skipping synthetic Platinum `1000`).
    pub fn serialize_txt(&self) -> String {
        let mut out = String::with_capacity(self.entries.len() * 12);
        for (&id, entry) in &self.entries {
            if (1..=BASE_COUNT).contains(&id) && entry.percent > 0 {
                out.push_str(&format!("{id}\t{}\n", entry.percent.min(100)));
            }
        }
        out
    }

    /// Builds a zero-allocation snapshot for the in-game F10 Achievements tab.
    pub fn ui_snapshot(
        &self,
        cfg: &AchievementsConfig,
        external_mod: Option<&str>,
    ) -> AchievementsSnapshot {
        let mut snap = AchievementsSnapshot {
            settings: cfg.to_ui_view(),
            unlocked_base: 0,
            total_base: self.catalog.base_total_count(),
            earned_gamerscore: 0,
            total_gamerscore: self.catalog.total_gamerscore(),
            external_mod: external_mod
                .map(|m| Line::format(format_args!("{m}")))
                .unwrap_or_default(),
            rows: [AchievementRowView::default(); MAX_ACHIEVEMENTS],
            len: 0,
        };

        // Union of catalog IDs and any extra recorded IDs, sorted numerically
        // with Platinum (1000) placed cleanly at the end.
        let mut ids: Vec<u32> = self.catalog.iter().map(|e| e.id).collect();
        for &id in self.entries.keys() {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids.sort_unstable();
        if let Some(pos) = ids.iter().position(|&id| id == PLATINUM_ID) {
            let plat = ids.remove(pos);
            ids.push(plat);
        }

        let mut base_total_fallback: u16 = 0;
        for id in ids {
            let meta = self.catalog.resolve(id);
            let st = self.entries.get(&id).copied().unwrap_or_default();
            if id != PLATINUM_ID {
                base_total_fallback = base_total_fallback.saturating_add(1);
                if st.percent >= 100 {
                    snap.unlocked_base = snap.unlocked_base.saturating_add(1);
                    snap.earned_gamerscore =
                        snap.earned_gamerscore.saturating_add(u32::from(meta.gamerscore));
                }
            }
            if snap.len < MAX_ACHIEVEMENTS {
                let unlocked_date = if st.percent >= 100 {
                    match st.unlocked_at {
                        Some(ts) => format_local_date(ts),
                        None if st.imported => Line::format(format_args!("Imported")),
                        None => Line::format(format_args!("Unlocked")),
                    }
                } else {
                    Line::new()
                };
                snap.rows[snap.len] = AchievementRowView {
                    id: meta.id,
                    title: Line::format(format_args!("{}", meta.title)),
                    description: Line::format(format_args!("{}", meta.description)),
                    gamerscore: meta.gamerscore,
                    tier: meta.tier,
                    percent: st.percent.min(100),
                    max_value: meta.max_value.max(1),
                    hidden: meta.hidden,
                    imported: st.imported,
                    unlocked_date,
                };
                snap.len += 1;
            }
        }
        if snap.total_base == 0 {
            snap.total_base = base_total_fallback;
        }
        snap
    }
}

fn crossed_progress_milestone(old_pct: u8, new_pct: u8) -> bool {
    new_pct < 100 && (new_pct / 25) > (old_pct / 25)
}

fn pick_higher_tier(prev: Option<AchievementTier>, next: AchievementTier) -> AchievementTier {
    let rank = |t: AchievementTier| match t {
        AchievementTier::Bronze => 0u8,
        AchievementTier::Silver => 1,
        AchievementTier::Gold => 2,
        AchievementTier::Mythic => 3,
    };
    match prev {
        Some(p) if rank(p) >= rank(next) => p,
        _ => next,
    }
}

fn build_unlock_notice(
    meta: &CatalogEntry,
    position: ToastPosition,
    is_test: bool,
) -> AchievementNotice {
    let subtitle = if is_test {
        if meta.gamerscore > 0 {
            Line::format(format_args!("Test Preview · {}G", meta.gamerscore))
        } else {
            Line::format(format_args!("Test Preview · {}", meta.tier.label()))
        }
    } else if meta.hidden {
        if meta.gamerscore > 0 {
            Line::format(format_args!("Secret Achievement Unlocked · {}G", meta.gamerscore))
        } else {
            Line::format(format_args!("Secret Achievement Unlocked"))
        }
    } else if meta.tier == AchievementTier::Mythic {
        Line::format(format_args!("All Achievements Unlocked · Mythic"))
    } else if meta.gamerscore > 0 {
        Line::format(format_args!("Achievement Unlocked · {}G", meta.gamerscore))
    } else {
        Line::format(format_args!("Achievement Unlocked"))
    };
    AchievementNotice {
        id: meta.id,
        title: Line::format(format_args!("{}", meta.title)),
        subtitle,
        gamerscore: meta.gamerscore,
        tier: meta.tier,
        secret: meta.hidden,
        progress_only: false,
        position,
    }
}

fn build_progress_notice(
    meta: &CatalogEntry,
    percent: u8,
    position: ToastPosition,
) -> AchievementNotice {
    let subtitle = if meta.max_value > 1 {
        let cur = ((u64::from(meta.max_value) * u64::from(percent)) / 100) as u32;
        Line::format(format_args!("Progress · {cur} / {} ({percent}%)", meta.max_value))
    } else {
        Line::format(format_args!("Progress · {percent}%"))
    };
    AchievementNotice {
        id: meta.id,
        title: Line::format(format_args!("{}", meta.title)),
        subtitle,
        gamerscore: meta.gamerscore,
        tier: meta.tier,
        secret: meta.hidden,
        progress_only: true,
        position,
    }
}

// ---------------------------------------------------------------------------
// Global runtime state + non-blocking coalesced disk writer
// ---------------------------------------------------------------------------

struct RuntimeState {
    config: AchievementsConfig,
    external_mod: Option<String>,
    store: AchievementStore,
    pending_toasts: VecDeque<AchievementNotice>,
}

impl Default for RuntimeState {
    fn default() -> Self {
        Self {
            config: AchievementsConfig::default(),
            external_mod: None,
            store: AchievementStore::new(0, None, Catalog::default()),
            pending_toasts: VecDeque::new(),
        }
    }
}

static STATE: OnceLock<Mutex<RuntimeState>> = OnceLock::new();
static ENABLED: AtomicBool = AtomicBool::new(true);
static HAS_TOAST: AtomicBool = AtomicBool::new(false);

/// Parses `LARP_ACHIEVEMENTS` (`0`/`off`/`false` vs `1`/`on`/`true`).
pub fn parse_env_enabled(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" | "disabled" => Some(false),
        "1" | "on" | "true" | "yes" | "enabled" => Some(true),
        _ => None,
    }
}

/// Applies `LARP_ACHIEVEMENTS` override onto `cfg` when set to a recognized value.
/// Returns `true` if `env` carried a valid override.
pub fn apply_env_override(cfg: &mut AchievementsConfig, env: Option<&str>) -> bool {
    let Some(enabled) = env.and_then(parse_env_enabled) else {
        return false;
    };
    cfg.enabled = enabled;
    true
}

fn state() -> &'static Mutex<RuntimeState> {
    STATE.get_or_init(|| Mutex::new(RuntimeState::default()))
}

struct SaveJob {
    json_path: PathBuf,
    json_bytes: Vec<u8>,
    txt_path: PathBuf,
    txt_bytes: Vec<u8>,
}

struct WriterChannel {
    pending: Mutex<Option<SaveJob>>,
    cv: Condvar,
}

static WRITER: OnceLock<WriterChannel> = OnceLock::new();

fn writer() -> &'static WriterChannel {
    WRITER.get_or_init(|| {
        let ch = WriterChannel {
            pending: Mutex::new(None),
            cv: Condvar::new(),
        };
        let _ = std::thread::Builder::new()
            .name("larp-ach-save".to_owned())
            .spawn(writer_loop);
        ch
    })
}

fn writer_loop() {
    let ch = writer();
    loop {
        let job = {
            let mut guard = ch.pending.lock().unwrap_or_else(|e| e.into_inner());
            while guard.is_none() {
                guard = ch.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            guard.take()
        };
        if let Some(job) = job {
            if let Err(e) = lmb_config::write_atomic_bytes(&job.json_path, &job.json_bytes) {
                tracing::warn!(path = %job.json_path.display(), error = %e, "achievements: failed to write achievements.json");
            }
            if let Err(e) = lmb_config::write_atomic_bytes(&job.txt_path, &job.txt_bytes) {
                tracing::debug!(path = %job.txt_path.display(), error = %e, "achievements: failed to mirror achievements.txt");
            }
        }
    }
}

fn enqueue_save(store: &AchievementStore) {
    let Some(json_path) = store.json_path.clone() else {
        return;
    };
    let txt_path = json_path.with_file_name("achievements.txt");
    let job = SaveJob {
        json_path,
        json_bytes: store.serialize_json().into_bytes(),
        txt_path,
        txt_bytes: store.serialize_txt().into_bytes(),
    };
    let ch = writer();
    let mut guard = ch.pending.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(job);
    ch.cv.notify_one();
}

/// Binds the process-wide achievement store when the title storage folder is ready.
pub fn bind_title(title: &Title) {
    if title.storage.as_os_str().is_empty() {
        return;
    }
    let loaded = AchievementStore::load_for_title(title);
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard.store = loaded;
}

/// Sets the active runtime configuration (typically loaded from `lmb.toml` `[achievements]`).
pub fn set_config(cfg: AchievementsConfig) {
    let normalized = AchievementsConfig {
        volume: cfg.volume.min(100),
        ..cfg
    };
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard.config = normalized;
    if !normalized.enabled {
        guard.pending_toasts.clear();
        HAS_TOAST.store(false, Ordering::Release);
    }
    ENABLED.store(normalized.enabled, Ordering::Release);
}

/// Returns a copy of the active runtime configuration.
pub fn config() -> AchievementsConfig {
    state().lock().unwrap_or_else(|e| e.into_inner()).config
}

/// Updates live achievement settings and persists `[achievements]` to `lmb.toml` if active.
pub fn update_config(cfg: AchievementsConfig) -> std::io::Result<()> {
    let normalized = AchievementsConfig {
        volume: cfg.volume.min(100),
        ..cfg
    };
    {
        let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
        guard.config = normalized;
        if !normalized.enabled {
            guard.pending_toasts.clear();
            HAS_TOAST.store(false, Ordering::Release);
        }
        ENABLED.store(normalized.enabled, Ordering::Release);
    }
    if let Some(path) = lmb_config::active_path() {
        lmb_config::update_atomic(&path, |doc| {
            lmb_config::write_achievements_config(doc, &normalized);
        })?;
    }
    Ok(())
}

/// Records whether an external achievement mod DLL was detected during mod planning.
pub fn set_external_mod_detected(mod_dll: Option<String>) {
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard.external_mod = mod_dll;
}

/// Returns the detected external achievement DLL filename, if any.
pub fn external_mod_detected() -> Option<String> {
    state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .external_mod
        .clone()
}

/// Read-only hook invoked by `modules/xuser.rs::token_async` before returning `FAILED_TO_GET_TOKEN`.
///
/// Never blocks on disk I/O: state updates happen in memory and disk writes are
/// coalesced onto the background writer thread.
pub fn on_token_request(method: &str, url: &str, body: &[u8]) {
    if !ENABLED.load(Ordering::Acquire) {
        return;
    }
    if !method.eq_ignore_ascii_case("POST") || !is_achievements_update_url(url) {
        return;
    }
    let Some(updates) = parse_progress_update(body) else {
        return;
    };
    if updates.is_empty() {
        return;
    }

    let bench = larp_gpu::overlay::ingame::bench();
    let now = Instant::now();
    let unix_now = current_unix_secs();

    let (chime_tier, volume, sound_overrides, notify_overlay) = {
        let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
        let cfg = guard.config;
        if !cfg.enabled {
            return;
        }
        let external = guard.external_mod.is_some();
        let outcome = guard
            .store
            .apply_updates(&updates, now, unix_now, &cfg, external);
        if outcome.dirty {
            enqueue_save(&guard.store);
        }
        let mut pushed = false;
        if !bench {
            for notice in outcome.notices {
                if guard.pending_toasts.len() >= MAX_PENDING_NOTICES {
                    guard.pending_toasts.pop_front();
                }
                guard.pending_toasts.push_back(notice);
                pushed = true;
            }
        }
        if pushed {
            HAS_TOAST.store(true, Ordering::Release);
        }
        let overrides = sound_override_paths(guard.store.json_path.as_deref());
        let tier = if bench { None } else { outcome.chime_tier };
        (tier, cfg.volume, overrides, pushed)
    };

    if notify_overlay {
        larp_gpu::overlay::ingame::notify_achievement_pending();
    }
    if let Some(tier) = chime_tier {
        let refs: Vec<&Path> = sound_overrides.iter().map(PathBuf::as_path).collect();
        sound::play_chime(tier, volume, &refs);
    }
}

/// Triggers an immediate sample achievement toast and chime preview (from F10 "Test Toast").
pub fn trigger_test_toast() -> bool {
    let bench = larp_gpu::overlay::ingame::bench();
    if bench {
        return false;
    }
    let (play_sound, volume, overrides) = {
        let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
        let cfg = guard.config;
        if !cfg.enabled {
            return false;
        }
        let sample = CatalogEntry {
            id: 14,
            title: "Daredevil Circuit".to_owned(),
            description: "Sample preview for toast position and chime volume.".to_owned(),
            gamerscore: 40,
            tier: AchievementTier::Silver,
            max_value: 250,
            hidden: false,
        };
        let notice = build_unlock_notice(&sample, cfg.position, true);
        if guard.pending_toasts.len() >= MAX_PENDING_NOTICES {
            guard.pending_toasts.pop_front();
        }
        guard.pending_toasts.push_back(notice);
        HAS_TOAST.store(true, Ordering::Release);
        let overrides = sound_override_paths(guard.store.json_path.as_deref());
        (cfg.sound && cfg.volume > 0, cfg.volume, overrides)
    };
    larp_gpu::overlay::ingame::notify_achievement_pending();
    if play_sound {
        let refs: Vec<&Path> = overrides.iter().map(PathBuf::as_path).collect();
        sound::play_chime(AchievementTier::Silver, volume, &refs);
    }
    true
}

/// Drains the next pending FIFO achievement toast for `OverlayShell`.
pub fn poll_toast() -> Option<AchievementNotice> {
    if !ENABLED.load(Ordering::Acquire) || !HAS_TOAST.load(Ordering::Acquire) {
        return None;
    }
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    if !guard.config.enabled {
        guard.pending_toasts.clear();
        HAS_TOAST.store(false, Ordering::Release);
        return None;
    }
    let next = guard.pending_toasts.pop_front();
    if guard.pending_toasts.is_empty() {
        HAS_TOAST.store(false, Ordering::Release);
    }
    next
}

/// Returns a snapshot of achievement settings, progress, and rows for the F10 Achievements tab.
pub fn ui_snapshot() -> AchievementsSnapshot {
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    let cfg = guard.config;
    if cfg.enabled && guard.store.maybe_finish_quiet_window(Instant::now()) {
        enqueue_save(&guard.store);
    }
    let ext = guard.external_mod.clone();
    guard.store.ui_snapshot(&cfg, ext.as_deref())
}

fn sound_override_paths(json_path: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(jp) = json_path {
        if let Some(title_dir) = jp.parent() {
            out.push(title_dir.join("achievement-sound.wav"));
            if let Some(data_dir) = title_dir.parent() {
                out.push(data_dir.join("achievement-sound.wav"));
            }
        }
    }
    out
}

fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn backup_corrupt_json(path: &Path) -> Option<PathBuf> {
    let ts = current_unix_secs();
    let parent = path.parent()?;
    let base_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("achievements.json");
    let mut candidate = parent.join(format!("{base_name}.corrupt-{ts}"));
    let mut suffix = 1u32;
    while candidate.exists() && suffix < 1000 {
        candidate = parent.join(format!("{base_name}.corrupt-{ts}-{suffix}"));
        suffix += 1;
    }
    if std::fs::rename(path, &candidate).is_ok() {
        return Some(candidate);
    }
    if std::fs::copy(path, &candidate).is_ok() {
        return Some(candidate);
    }
    None
}

/// Formats a Unix UTC timestamp as a local calendar date (`YYYY-MM-DD`).
pub fn format_local_date(unix_utc: u64) -> Line<24> {
    let offset = local_utc_offset_secs();
    format_date_with_offset(unix_utc, offset)
}

fn format_date_with_offset(unix_utc: u64, offset_secs: i64) -> Line<24> {
    let local = (unix_utc as i64).saturating_add(offset_secs);
    let days = local.div_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    Line::format(format_args!("{year:04}-{month:02}-{day:02}"))
}

/// Formats a Unix UTC timestamp as local `YYYYMMDD-HHMMSS`, safe in a file name.
pub fn format_local_stamp(unix_utc: u64) -> Line<24> {
    let local = (unix_utc as i64).saturating_add(local_utc_offset_secs());
    let (year, month, day) = civil_from_days(local.div_euclid(86_400));
    let secs = local.rem_euclid(86_400);
    Line::format(format_args!("{year:04}{month:02}{day:02}-{:02}{:02}{:02}", secs / 3_600, secs / 60 % 60, secs % 60))
}

/// Howard Hinnant's civil-from-days conversion (days since 1970-01-01).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = u64::from(m);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + u64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

#[cfg(windows)]
fn local_utc_offset_secs() -> i64 {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    use windows_sys::Win32::System::SystemInformation::{GetLocalTime, GetSystemTime};

    let mut utc = SYSTEMTIME::default();
    let mut loc = SYSTEMTIME::default();
    // SAFETY: plain out-structs valid for the duration of the Win32 calls.
    unsafe {
        GetSystemTime(&mut utc);
        GetLocalTime(&mut loc);
    }
    let to_secs = |st: &SYSTEMTIME| -> i64 {
        let days = days_from_civil(i64::from(st.wYear), u32::from(st.wMonth), u32::from(st.wDay));
        days * 86_400
            + i64::from(st.wHour) * 3_600
            + i64::from(st.wMinute) * 60
            + i64::from(st.wSecond)
    };
    let diff = to_secs(&loc) - to_secs(&utc);
    // Round to nearest minute so a 1-second boundary tick between calls cannot skew the offset.
    ((diff + if diff >= 0 { 30 } else { -30 }) / 60) * 60
}

#[cfg(not(windows))]
fn local_utc_offset_secs() -> i64 {
    0
}

// ---------------------------------------------------------------------------
// Strict RFC 8259 JSON parser (zero external dependencies)
// ---------------------------------------------------------------------------

mod json {
    use std::collections::BTreeMap;

    const MAX_DEPTH: usize = 32;

    #[derive(Clone, Debug, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Int(i64),
        Float(f64),
        Str(String),
        Array(Vec<Value>),
        Object(BTreeMap<String, Value>),
    }

    impl Value {
        pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
            match self {
                Self::Object(map) => Some(map),
                _ => None,
            }
        }

        pub fn as_array(&self) -> Option<&[Value]> {
            match self {
                Self::Array(arr) => Some(arr),
                _ => None,
            }
        }

        pub fn as_str(&self) -> Option<&str> {
            match self {
                Self::Str(s) => Some(s.as_str()),
                _ => None,
            }
        }

        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Self::Bool(b) => Some(*b),
                _ => None,
            }
        }

        pub fn as_i64(&self) -> Option<i64> {
            match self {
                Self::Int(i) => Some(*i),
                _ => None,
            }
        }
    }

    pub fn parse(input: &str) -> Result<Value, ()> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let val = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(());
        }
        Ok(val)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn bump(&mut self) -> Option<u8> {
            let b = self.peek()?;
            self.pos += 1;
            Some(b)
        }

        fn skip_ws(&mut self) {
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn parse_value(&mut self, depth: usize) -> Result<Value, ()> {
            if depth > MAX_DEPTH {
                return Err(());
            }
            match self.peek().ok_or(())? {
                b'{' => self.parse_object(depth + 1),
                b'[' => self.parse_array(depth + 1),
                b'"' => self.parse_string().map(Value::Str),
                b't' => self.expect_literal(b"true", Value::Bool(true)),
                b'f' => self.expect_literal(b"false", Value::Bool(false)),
                b'n' => self.expect_literal(b"null", Value::Null),
                b'-' | b'0'..=b'9' => self.parse_number(),
                _ => Err(()),
            }
        }

        fn expect_literal(&mut self, lit: &[u8], val: Value) -> Result<Value, ()> {
            if self.bytes[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(val)
            } else {
                Err(())
            }
        }

        fn parse_object(&mut self, depth: usize) -> Result<Value, ()> {
            self.pos += 1; // '{'
            self.skip_ws();
            let mut map = BTreeMap::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Value::Object(map));
            }
            loop {
                self.skip_ws();
                if self.peek() != Some(b'"') {
                    return Err(());
                }
                let key = self.parse_string()?;
                self.skip_ws();
                if self.bump() != Some(b':') {
                    return Err(());
                }
                self.skip_ws();
                let val = self.parse_value(depth)?;
                map.insert(key, val);
                self.skip_ws();
                match self.bump() {
                    Some(b',') => continue,
                    Some(b'}') => return Ok(Value::Object(map)),
                    _ => return Err(()),
                }
            }
        }

        fn parse_array(&mut self, depth: usize) -> Result<Value, ()> {
            self.pos += 1; // '['
            self.skip_ws();
            let mut arr = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Value::Array(arr));
            }
            loop {
                self.skip_ws();
                arr.push(self.parse_value(depth)?);
                self.skip_ws();
                match self.bump() {
                    Some(b',') => continue,
                    Some(b']') => return Ok(Value::Array(arr)),
                    _ => return Err(()),
                }
            }
        }

        fn parse_string(&mut self) -> Result<String, ()> {
            if self.bump() != Some(b'"') {
                return Err(());
            }
            let mut out = String::new();
            while let Some(b) = self.peek() {
                if b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if b < 0x20 {
                    return Err(());
                }
                if b == b'\\' {
                    self.pos += 1;
                    match self.bump().ok_or(())? {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err(());
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(());
                                }
                                let combined = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                out.push(char::from_u32(combined).ok_or(())?);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(());
                            } else {
                                out.push(char::from_u32(u32::from(code)).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                } else {
                    let start = self.pos;
                    while let Some(c) = self.peek() {
                        if c == b'"' || c == b'\\' || c < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| ())?;
                    out.push_str(slice);
                }
            }
            Err(())
        }

        fn parse_hex4(&mut self) -> Result<u16, ()> {
            let mut val = 0u16;
            for _ in 0..4 {
                let b = self.bump().ok_or(())?;
                let d = match b {
                    b'0'..=b'9' => u16::from(b - b'0'),
                    b'a'..=b'f' => u16::from(b - b'a' + 10),
                    b'A'..=b'F' => u16::from(b - b'A' + 10),
                    _ => return Err(()),
                };
                val = (val << 4) | d;
            }
            Ok(val)
        }

        fn parse_number(&mut self) -> Result<Value, ()> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek().ok_or(())? {
                b'0' => {
                    self.pos += 1;
                    if matches!(self.peek(), Some(b'0'..=b'9')) {
                        return Err(()); // Leading zeros forbidden by RFC 8259.
                    }
                }
                b'1'..=b'9' => {
                    self.pos += 1;
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(()),
            }
            let mut is_float = false;
            if self.peek() == Some(b'.') {
                is_float = true;
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(());
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                is_float = true;
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(());
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| ())?;
            if !is_float {
                if let Ok(i) = raw.parse::<i64>() {
                    return Ok(Value::Int(i));
                }
            }
            let f = raw.parse::<f64>().map_err(|_| ())?;
            if !f.is_finite() {
                return Err(());
            }
            Ok(Value::Float(f))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_gate_accepts_valid_and_rejects_malformed_urls() {
        assert!(is_achievements_update_url(
            concat!("https://achievements.xboxlive.com/us", "ers/xuid(2533274790395905)/achievements/00000000-0000-0000-0000-00007952987a/update")
        ));
        assert!(is_achievements_update_url(
            concat!("HTTPS://ACHIEVEMENTS.XBOXLIVE.COM:443/us", "ers/1234/achievements/scid-1/update")
        ));
        // Reject HTTP, wrong host, query, fragment, wrong path, traversal.
        assert!(!is_achievements_update_url(
            concat!("http://achievements.xboxlive.com/us", "ers/1234/achievements/scid-1/update")
        ));
        assert!(!is_achievements_update_url(
            concat!("https://achievements.xboxlive.com:8443/us", "ers/1234/achievements/scid-1/update")
        ));
        assert!(!is_achievements_update_url(
            concat!("https://achievements.xboxlive.com/us", "ers/1234/achievements/scid-1/update?foo=1")
        ));
        assert!(!is_achievements_update_url(
            concat!("https://achievements.xboxlive.com/us", "ers/1234/achievements/scid-1/update#frag")
        ));
        assert!(!is_achievements_update_url(
            concat!("https://achievements.xboxlive.com/us", "ers//achievements/scid-1/update")
        ));
        assert!(!is_achievements_update_url(
            concat!("https://evil.example.com/us", "ers/1234/achievements/scid-1/update")
        ));
    }

    #[test]
    fn strict_json_parser_handles_progress_updates_and_clamping() {
        let body = br#"{"action":"progressUpdate","serviceConfigId":"scid","titleId":2035456122,"achievements":[{"id":"1","percentComplete":100},{"id":14,"percentComplete":48.9},{"id":"0","percentComplete":100},{"id":"4097","percentComplete":100},{"id":"5","percentComplete":150},{"id":"6","percentComplete":-12},{"id":"7","percentComplete":99.8}]}"#;
        let parsed = parse_progress_update(body).expect("valid payload");
        assert_eq!(parsed, vec![(1, 100), (14, 48), (5, 100), (6, 0), (7, 99)]);

        // Reject wrong action, trailing garbage, leading zeros, unescaped control chars.
        assert!(parse_progress_update(br#"{"action":"other","achievements":[]}"#).is_none());
        assert!(parse_progress_update(br#"{"action":"progressUpdate","achievements":[]} trailing"#).is_none());
        assert!(parse_progress_update(br#"{"action":"progressUpdate","achievements":[{"id":01,"percentComplete":100}]}"#).is_none());
        assert!(parse_progress_update(b"{\"action\":\"progressUpdate\n\",\"achievements\":[]}").is_none());
    }

    #[test]
    fn quiet_import_monotonic_dedup_and_platinum_auto_unlock() {
        let mut store = AchievementStore::new(0x7952_987A, None, Catalog::builtin_primary());
        let cfg = AchievementsConfig::default();
        let t0 = Instant::now();

        // First boot burst (< 60s): silently imported, zero toasts, zero chime.
        let r1 = store.apply_updates(&[(1, 100), (14, 40)], t0, 1_797_494_400, &cfg, false);
        assert!(r1.dirty);
        assert!(r1.notices.is_empty());
        assert!(r1.chime_tier.is_none());
        assert!(!store.seeded_quiet_import);
        assert_eq!(store.entries[&1], AchievementEntry { percent: 100, unlocked_at: None, imported: true });
        assert_eq!(store.entries[&14], AchievementEntry { percent: 40, unlocked_at: None, imported: true });

        // Still inside 60s grace window at +30s -> still quiet.
        let r2 = store.apply_updates(&[(2, 100)], t0 + Duration::from_secs(30), 1_797_494_430, &cfg, false);
        assert!(r2.notices.is_empty());
        assert!(!store.seeded_quiet_import);

        // Monotonic guard: lower percent is ignored.
        let r_reg = store.apply_updates(&[(14, 20), (1, 100)], t0 + Duration::from_secs(35), 1_797_494_435, &cfg, false);
        assert!(!r_reg.dirty);
        assert_eq!(store.percent_of(14), 40);

        // After 60s: window closes, seeded_quiet_import flips true, fresh unlock produces toast + chime.
        let r3 = store.apply_updates(&[(3, 100)], t0 + Duration::from_secs(61), 1_797_494_461, &cfg, false);
        assert!(store.seeded_quiet_import);
        assert_eq!(r3.notices.len(), 1);
        assert_eq!(r3.notices[0].id, 3);
        assert_eq!(r3.chime_tier, Some(AchievementTier::Bronze));
        assert_eq!(store.entries[&3], AchievementEntry { percent: 100, unlocked_at: Some(1_797_494_461), imported: false });

        // Re-sending already-unlocked ID 1 or 3 produces zero repeat popups.
        let r_dup = store.apply_updates(&[(1, 100), (3, 100)], t0 + Duration::from_secs(65), 1_797_494_465, &cfg, false);
        assert!(!r_dup.dirty);
        assert!(r_dup.notices.is_empty());

        // Unlock remaining 4..=54 -> auto-unlocks Platinum 1000 right behind ID 54!
        let remaining: Vec<(u32, u8)> = (4..=54).map(|id| (id, 100)).collect();
        let r_all = store.apply_updates(&remaining, t0 + Duration::from_secs(70), 1_797_494_470, &cfg, false);
        assert_eq!(store.percent_of(PLATINUM_ID), 100);
        assert_eq!(store.entries[&PLATINUM_ID].unlocked_at, Some(1_797_494_470));
        assert!(!store.entries[&PLATINUM_ID].imported);
        assert_eq!(r_all.notices.last().map(|n| n.id), Some(PLATINUM_ID));
        assert_eq!(r_all.chime_tier, Some(AchievementTier::Mythic));

        // JSON schema v1 round-trip.
        let json_text = store.serialize_json();
        let mut reloaded = AchievementStore::new(0x7952_987A, None, Catalog::builtin_primary());
        assert!(reloaded.load_json_str(&json_text));
        assert!(reloaded.seeded_quiet_import);
        assert_eq!(reloaded.entries, store.entries);
    }

    #[test]
    fn external_mod_yields_under_auto_but_not_under_on() {
        let mut store = AchievementStore::new(0x7952_987A, None, Catalog::builtin_primary());
        store.seeded_quiet_import = true;
        let t = Instant::now();

        let auto_cfg = AchievementsConfig::default();
        let r_auto = store.apply_updates(&[(19, 100)], t, 1_797_494_500, &auto_cfg, true);
        assert!(r_auto.dirty);
        assert!(r_auto.notices.is_empty());
        assert!(r_auto.chime_tier.is_none());
        assert_eq!(store.percent_of(19), 100);

        let on_cfg = AchievementsConfig {
            toasts: ToastsMode::On,
            ..AchievementsConfig::default()
        };
        let r_on = store.apply_updates(&[(20, 100)], t, 1_797_494_510, &on_cfg, true);
        assert_eq!(r_on.notices.len(), 1);
        assert_eq!(r_on.notices[0].id, 20);
        assert_eq!(r_on.chime_tier, Some(AchievementTier::Bronze));
    }

    #[test]
    fn larpcity_achievements_txt_auto_imports_quietly() {
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-ach-import-{nonce}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("achievements.txt"), "1\t100\n14\t48\n14\t30\n# comment\n9999\t100\n").unwrap();

        let title = Title {
            id: 0x7952_987A,
            store_id: String::new(),
            storage: dir.join("storage"),
            storage_bytes: 0,
        };
        let store = AchievementStore::load_for_title(&title);
        assert_eq!(store.percent_of(1), 100);
        assert_eq!(store.entries[&1].unlocked_at, None);
        assert!(store.entries[&1].imported);
        assert_eq!(store.percent_of(14), 48);
        assert!(!store.entries.contains_key(&9999));

        let snap = store.ui_snapshot(&AchievementsConfig::default(), Some("Achievements.dll"));
        assert_eq!(snap.unlocked_base, 1);
        assert_eq!(snap.total_base, 54);
        assert_eq!(snap.earned_gamerscore, 10);
        assert_eq!(snap.total_gamerscore, 1000);
        assert_eq!(snap.external_mod.as_str(), "Achievements.dll");
        assert_eq!(snap.rows[0].unlocked_date.as_str(), "Imported");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn civil_date_conversion_handles_leap_years_and_offsets() {
        // 2026-12-17 03:00:00 UTC == 2026-12-16 21:00:00 CST (-6h)
        let ts = (days_from_civil(2026, 12, 17) * 86_400 + 3 * 3_600) as u64;
        assert_eq!(format_date_with_offset(ts, 0).as_str(), "2026-12-17");
        assert_eq!(format_date_with_offset(ts, -6 * 3_600).as_str(), "2026-12-16");
        // Leap day 2028-02-29
        let leap = (days_from_civil(2028, 2, 29) * 86_400 + 12 * 3_600) as u64;
        assert_eq!(format_date_with_offset(leap, 0).as_str(), "2028-02-29");
    }

    #[test]
    fn strip_ascii_prefix_handles_multibyte_utf8_without_panic() {
        // "€€€" is 9 bytes (3 bytes/char), so byte index 8 ("https://".len()) is NOT a char boundary.
        assert_eq!(strip_ascii_prefix("€€€", "https://"), None);
        assert_eq!(strip_ascii_prefix("€€€", "€"), Some("€€"));
        assert!(!is_achievements_update_url(concat!("€€€/us", "ers/1/achievements/scid/update")));
        assert_eq!(strip_ascii_prefix("HTTPS://example", "https://"), Some("example"));
    }

    #[test]
    fn corrupt_or_future_schema_json_is_backed_up_before_starting_clean() {
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        for (label, payload) in [
            ("malformed", b"{not valid json".as_slice()),
            ("future-schema", br#"{"schema":2,"entries":{"1":{"percent":100}}}"#.as_slice()),
            ("utf8-bom", "\u{FEFF}{\"schema\":1,\"entries\":{\"1\":{\"percent\":100}}}".as_bytes()),
        ] {
            let dir = std::env::temp_dir().join(format!("larp-ach-corrupt-{label}-{nonce}"));
            std::fs::create_dir_all(&dir).unwrap();
            let json_path = dir.join("achievements.json");
            std::fs::write(&json_path, payload).unwrap();

            let title = Title {
                id: 0x7952_987A,
                store_id: String::new(),
                storage: dir.join("storage"),
                storage_bytes: 0,
            };
            let store = AchievementStore::load_for_title(&title);
            assert!(store.entries.is_empty(), "{label}: should start clean");
            assert!(!json_path.exists(), "{label}: corrupt json should be moved aside");

            let backups: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .filter(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with("achievements.json.corrupt-")
                })
                .collect();
            assert_eq!(backups.len(), 1, "{label}: expected 1 corrupt backup");
            assert_eq!(std::fs::read(backups[0].path()).unwrap(), payload, "{label}: backup bytes");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn serialize_txt_writes_only_base_1_to_54_and_skips_platinum() {
        let mut store = AchievementStore::new(0x7952_987A, None, Catalog::builtin_primary());
        store.seeded_quiet_import = true;
        let all_base: Vec<(u32, u8)> = (1..=BASE_COUNT).map(|id| (id, 100)).collect();
        let _ = store.apply_updates(
            &all_base,
            Instant::now(),
            1_797_494_400,
            &AchievementsConfig::default(),
            false,
        );
        assert_eq!(store.percent_of(PLATINUM_ID), 100);
        // Zero-percent entry and synthetic 1000 must both be excluded from achievements.txt.
        store.entries.insert(
            999,
            AchievementEntry {
                percent: 50,
                unlocked_at: None,
                imported: false,
            },
        );
        let txt = store.serialize_txt();
        let lines: Vec<&str> = txt.lines().collect();
        assert_eq!(lines.len(), BASE_COUNT as usize);
        assert_eq!(lines.first().copied(), Some("1\t100"));
        assert_eq!(lines.last().copied(), Some("54\t100"));
        assert!(!txt.contains("1000\t"));
        assert!(!txt.contains("999\t"));
    }

    static GLOBAL_ACH_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_toast_sample_matches_catalog_silver_tier_for_id_14() {
        let _lock = GLOBAL_ACH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_config(AchievementsConfig {
            enabled: true,
            sound: false,
            ..AchievementsConfig::default()
        });
        {
            let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
            guard.pending_toasts.clear();
            HAS_TOAST.store(false, Ordering::Release);
        }
        assert!(trigger_test_toast());
        let notice = poll_toast().expect("queued test toast");
        assert_eq!(notice.id, 14);
        assert_eq!(notice.tier, AchievementTier::Silver);
        assert_eq!(notice.gamerscore, 40);
        assert_eq!(
            notice.tier,
            Catalog::builtin_primary().get(14).unwrap().tier
        );
    }

    #[test]
    fn disabled_master_kill_switch_skips_tracking_and_disk_writes() {
        let _lock = GLOBAL_ACH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("larp_ach_killswitch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let json_path = dir.join("achievements.json");

        // 1. Store-level apply_updates is a complete no-op when cfg.enabled == false.
        let mut store = AchievementStore::new(0x7952_987A, Some(json_path.clone()), Catalog::builtin_primary());
        store.seeded_quiet_import = true;
        let disabled = AchievementsConfig {
            enabled: false,
            ..AchievementsConfig::default()
        };
        let outcome = store.apply_updates(&[(1, 100)], Instant::now(), 1_700_000_000, &disabled, false);
        assert!(!outcome.dirty);
        assert!(outcome.notices.is_empty());
        assert!(store.entries.is_empty());

        // 2. Process-level on_token_request short-circuits via ENABLED atomic with zero disk writes.
        {
            let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
            guard.store = store;
            guard.pending_toasts.clear();
            HAS_TOAST.store(false, Ordering::Release);
        }
        set_config(disabled);
        let url = concat!("https://achievements.xboxlive.com/us", "ers/xuid(123)/achievements/scid/update");
        let body = br#"{"action":"progressUpdate","achievements":[{"id":"1","percentComplete":100}]}"#;
        on_token_request("POST", url, body);
        assert!(state().lock().unwrap_or_else(|e| e.into_inner()).store.entries.is_empty());
        assert!(!json_path.exists(), "disabled achievements must never write achievements.json");
        assert!(!dir.join("achievements.txt").exists(), "disabled achievements must never write achievements.txt");

        // 3. Re-enabling restores tracking cleanly (without touching disk on the test's temp store).
        set_config(AchievementsConfig {
            enabled: true,
            sound: false,
            ..AchievementsConfig::default()
        });
        {
            let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
            guard.store.json_path = None;
        }
        on_token_request("POST", url, body);
        assert_eq!(
            state().lock().unwrap_or_else(|e| e.into_inner()).store.entries.get(&1).map(|e| e.percent),
            Some(100)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_env_enabled_handles_all_bool_forms() {
        for raw in ["0", "off", "FALSE", " no ", "disabled"] {
            assert_eq!(parse_env_enabled(raw), Some(false), "{raw}");
        }
        for raw in ["1", "on", "TRUE", " yes ", "enabled"] {
            assert_eq!(parse_env_enabled(raw), Some(true), "{raw}");
        }
        assert_eq!(parse_env_enabled("auto"), None);
        let mut cfg = AchievementsConfig::default();
        assert!(apply_env_override(&mut cfg, Some("0")));
        assert!(!cfg.enabled);
        assert!(apply_env_override(&mut cfg, Some("on")));
        assert!(cfg.enabled);
        assert!(!apply_env_override(&mut cfg, None));
    }
}
