//! Unified v0.7.0 `lmb.toml` parser, lossless atomic serializer, and engine-mapping helpers.
//!
//! Zero external dependencies (`Cargo.lock` stays untouched). Preserves unknown sections and
//! unknown keys losslessly, tolerates Notepad hand-edits (UTF-8 BOM, `#`/`;` comments,
//! unescaped Windows backslashes inside `"..."`, unquoted tokens, `on`/`off`/`1`/`0` bools),
//! and serializes strictly valid TOML v1.0 with `'...'` literal strings for Windows paths.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Canonical section ordering for deterministic TOML output.
pub static CANONICAL_SECTIONS: &[&str] = &[
    "meta",
    "display",
    "graphics",
    "graphics.game",
    "audio",
    "controls",
    "controls.bindings",
    "ui",
    "achievements",
    "overrides",
];

static ACTIVE_CONFIG_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);
static IO_LOCK: Mutex<()> = Mutex::new(());
static READ_ONLY: Mutex<Option<PathBuf>> = Mutex::new(None);
static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Sets (or clears) the active `lmb.toml` path for this process.
pub fn set_active_path(path: Option<PathBuf>) {
    *ACTIVE_CONFIG_PATH.lock().unwrap_or_else(|e| e.into_inner()) = path;
}

/// Returns the active `lmb.toml` path if `--config` or `LARP_CONFIG` enabled unified config.
pub fn active_path() -> Option<PathBuf> {
    ACTIVE_CONFIG_PATH.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Resolves `--config <path>` with `LARP_CONFIG` env var fallback.
pub fn resolve_active_path(cli_config: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = cli_config {
        if !p.as_os_str().is_empty() {
            return Some(p.to_path_buf());
        }
    }
    std::env::var_os("LARP_CONFIG")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

#[derive(Clone, Debug, PartialEq)]
pub enum LmbValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<String>),
}

impl LmbValue {
    pub fn as_str(&self) -> Option<String> {
        match self {
            LmbValue::Str(s) => Some(s.clone()),
            LmbValue::Bool(b) => Some(if *b { "true" } else { "false" }.to_owned()),
            LmbValue::Int(i) => Some(i.to_string()),
            LmbValue::Float(f) => Some(format_float(*f)),
            LmbValue::Array(_) => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            LmbValue::Bool(b) => Some(*b),
            LmbValue::Int(0) => Some(false),
            LmbValue::Int(1) => Some(true),
            LmbValue::Str(s) => parse_tolerant_bool(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            LmbValue::Int(i) => Some(*i),
            LmbValue::Float(f) if f.is_finite() => Some(f.round() as i64),
            LmbValue::Str(s) => s.trim().parse::<i64>().ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            LmbValue::Float(f) if f.is_finite() => Some(*f),
            LmbValue::Int(i) => Some(*i as f64),
            LmbValue::Str(s) => s.trim().parse::<f64>().ok().filter(|f| f.is_finite()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<Vec<String>> {
        match self {
            LmbValue::Array(items) => Some(items.clone()),
            LmbValue::Str(s) => {
                let items: Vec<String> = s
                    .split(',')
                    .map(|p| p.trim().to_owned())
                    .filter(|p| !p.is_empty())
                    .collect();
                Some(items)
            }
            _ => None,
        }
    }
}

pub fn parse_tolerant_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "on" | "1" | "yes" => Some(true),
        "false" | "off" | "0" | "no" => Some(false),
        _ => None,
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct LmbSection {
    name: String,
    entries: Vec<(String, LmbValue)>,
}

/// Lossless, ordered TOML-subset document preserving unknown sections and keys.
#[derive(Clone, Debug, Default)]
pub struct LmbDocument {
    sections: Vec<LmbSection>,
    canonical: Option<Box<super::canonical::Canonical>>,
}

impl PartialEq for LmbDocument {
    fn eq(&self, other: &Self) -> bool {
        self.sections == other.sections
    }
}

impl LmbDocument {
    pub fn new() -> Self {
        Self::default()
    }

    /// Tolerant parser for `lmb.toml` supporting UTF-8 BOM, `#`/`;` comments,
    /// `[section]`/`[section.sub]`, `'...'` literal strings, Windows-backslash-tolerant
    /// `"..."` strings, unquoted tokens, numbers, booleans, and string arrays.
    pub fn parse(text: &str) -> Self {
        let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
        let mut doc = Self::new();
        let mut current_section = String::new();

        for raw_line in text.lines() {
            let line = strip_comment_outside_quotes(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') && !line.starts_with("[[") {
                let name = line[1..line.len() - 1].trim();
                if !name.is_empty() {
                    current_section = name.to_owned();
                    doc.ensure_section(&current_section);
                }
                continue;
            }
            let Some((raw_key, raw_val)) = split_key_value(line) else {
                continue;
            };
            let key = unquote_key(raw_key.trim());
            if key.is_empty() {
                continue;
            }
            let val = parse_value(raw_val.trim());
            doc.set(&current_section, &key, val);
        }
        doc
    }

    pub fn load_file(path: &Path) -> std::io::Result<Self> {
        if let Some(doc) = async_dirty_doc(path) {
            return Ok(doc);
        }
        let text = std::fs::read_to_string(path)?;
        Ok(Self::from_file_text(&text))
    }

    /// Parses `lmb.toml` text in any supported layout into the engine view of its canonical form.
    pub fn from_file_text(text: &str) -> Self {
        super::canonical::load(text)
    }

    /// Canonical `lmb.toml` text with this document's edits folded onto the loaded file.
    pub fn to_file_text(&self) -> String {
        super::canonical::save(self)
    }

    /// This document in the shared canonical model, with every edit folded in.
    pub fn canonical_doc(&self) -> larp_settings_core::toml::LmbDoc {
        larp_settings_core::toml::LmbDoc::parse(&self.to_file_text())
    }

    pub(super) fn set_canonical(&mut self, canonical: super::canonical::Canonical) {
        self.canonical = Some(Box::new(canonical));
    }

    pub(super) fn canonical(&self) -> Option<&super::canonical::Canonical> {
        self.canonical.as_deref()
    }

    pub(super) fn changed_since(&self, before: &LmbDocument) -> Vec<(String, String, Option<LmbValue>)> {
        let mut changes = Vec::new();
        for section in &self.sections {
            for (key, value) in &section.entries {
                if before.get(&section.name, key) != Some(value) {
                    changes.push((section.name.clone(), key.clone(), Some(value.clone())));
                }
            }
        }
        for section in &before.sections {
            for (key, _) in &section.entries {
                if self.get(&section.name, key).is_none() {
                    changes.push((section.name.clone(), key.clone(), None));
                }
            }
        }
        changes
    }

    fn ensure_section(&mut self, section: &str) -> usize {
        if let Some(idx) = self.sections.iter().position(|s| s.name == section) {
            idx
        } else {
            self.sections.push(LmbSection {
                name: section.to_owned(),
                entries: Vec::new(),
            });
            self.sections.len() - 1
        }
    }

    pub fn get(&self, section: &str, key: &str) -> Option<&LmbValue> {
        self.sections
            .iter()
            .find(|s| s.name == section)?
            .entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn get_str(&self, section: &str, key: &str) -> Option<String> {
        self.get(section, key).and_then(LmbValue::as_str)
    }

    pub fn get_bool(&self, section: &str, key: &str) -> Option<bool> {
        self.get(section, key).and_then(LmbValue::as_bool)
    }

    pub fn get_i64(&self, section: &str, key: &str) -> Option<i64> {
        self.get(section, key).and_then(LmbValue::as_i64)
    }

    pub fn get_f64(&self, section: &str, key: &str) -> Option<f64> {
        self.get(section, key).and_then(LmbValue::as_f64)
    }

    pub fn get_array(&self, section: &str, key: &str) -> Option<Vec<String>> {
        self.get(section, key).and_then(LmbValue::as_array)
    }

    pub fn set(&mut self, section: &str, key: &str, value: LmbValue) {
        let idx = self.ensure_section(section);
        let entries = &mut self.sections[idx].entries;
        if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k == key) {
            *existing = value;
        } else {
            entries.push((key.to_owned(), value));
        }
    }

    pub fn remove(&mut self, section: &str, key: &str) {
        if let Some(sec) = self.sections.iter_mut().find(|s| s.name == section) {
            sec.entries.retain(|(k, _)| k != key);
        }
    }

    pub fn clear_section(&mut self, section: &str) -> bool {
        if let Some(sec) = self.sections.iter_mut().find(|s| s.name == section) {
            let had = !sec.entries.is_empty();
            sec.entries.clear();
            had
        } else {
            false
        }
    }

    pub fn section_entries(&self, section: &str) -> Vec<(&str, &LmbValue)> {
        self.sections
            .iter()
            .find(|s| s.name == section)
            .map(|s| s.entries.iter().map(|(k, v)| (k.as_str(), v)).collect())
            .unwrap_or_default()
    }

    /// Strict valid TOML v1.0 serializer preserving unknown sections and keys losslessly.
    pub fn serialize(&self) -> String {
        let mut out = String::new();
        let mut emitted = Vec::new();

        if let Some(root) = self.sections.iter().find(|s| s.name.is_empty()) {
            for (k, v) in &root.entries {
                out.push_str(&format_key(k));
                out.push_str(" = ");
                out.push_str(&format_value(v));
                out.push('\n');
            }
            if !root.entries.is_empty() {
                emitted.push("");
            }
        }

        for &sec_name in CANONICAL_SECTIONS {
            if let Some(sec) = self.sections.iter().find(|s| s.name == sec_name) {
                if sec.entries.is_empty() {
                    continue;
                }
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push('[');
                out.push_str(&sec.name);
                out.push_str("]\n");
                for (k, v) in &sec.entries {
                    out.push_str(&format_key(k));
                    out.push_str(" = ");
                    out.push_str(&format_value(v));
                    out.push('\n');
                }
                emitted.push(sec_name);
            }
        }

        for sec in &self.sections {
            if sec.name.is_empty() || sec.entries.is_empty() || emitted.contains(&sec.name.as_str()) {
                continue;
            }
            if !out.is_empty() {
                out.push('\n');
            }
            out.push('[');
            out.push_str(&sec.name);
            out.push_str("]\n");
            for (k, v) in &sec.entries {
                out.push_str(&format_key(k));
                out.push_str(" = ");
                out.push_str(&format_value(v));
                out.push('\n');
            }
        }

        out
    }

    /// Atomically writes `self` to `path` via sibling temp file + `sync_all` + replace.
    pub fn save_atomic(&self, path: &Path) -> std::io::Result<()> {
        let text = self.to_file_text();
        write_atomic_bytes(path, text.as_bytes())
    }
}

const ASYNC_COALESCE_DELAY: Duration = Duration::from_millis(250);
const ASYNC_ERROR_BACKOFF_INITIAL: Duration = Duration::from_secs(2);
const ASYNC_ERROR_BACKOFF_MAX: Duration = Duration::from_secs(30);

struct AsyncSlot {
    doc: LmbDocument,
    base: LmbDocument,
    dirty: bool,
    generation: u64,
    flushed_generation: u64,
    flush_count: u64,
    deadline: Instant,
    consecutive_errors: u32,
    backoff_until: Option<Instant>,
}

fn error_backoff_delay(consecutive_errors: u32, initial: Duration, max: Duration) -> Duration {
    let shift = consecutive_errors.saturating_sub(1).min(16);
    let mult = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
    initial.saturating_mul(mult).min(max)
}

fn record_async_write_error(
    writer: &AsyncWriter,
    path: &Path,
    now: Instant,
    initial: Duration,
    max: Duration,
) -> Option<(u32, Duration, bool)> {
    let mut guard = writer.state.lock().unwrap_or_else(|e| e.into_inner());
    let slot = guard.get_mut(path)?;
    if !slot.dirty {
        return None;
    }
    let first_failure = slot.consecutive_errors == 0;
    let backoff_elapsed = slot.backoff_until.is_none_or(|until| now >= until);
    let should_warn = first_failure || backoff_elapsed;
    slot.consecutive_errors = slot.consecutive_errors.saturating_add(1);
    let backoff = error_backoff_delay(slot.consecutive_errors, initial, max);
    let next_deadline = now + backoff;
    slot.deadline = slot.deadline.max(next_deadline);
    slot.backoff_until = Some(next_deadline);
    Some((slot.consecutive_errors, backoff, should_warn))
}

struct AsyncWriter {
    state: Mutex<HashMap<PathBuf, AsyncSlot>>,
    cv: Condvar,
}

static ASYNC_WRITER: OnceLock<Arc<AsyncWriter>> = OnceLock::new();
static ASYNC_FLUSH_COUNT: AtomicU64 = AtomicU64::new(0);

fn async_writer() -> &'static Arc<AsyncWriter> {
    ASYNC_WRITER.get_or_init(|| {
        let writer = Arc::new(AsyncWriter {
            state: Mutex::new(HashMap::new()),
            cv: Condvar::new(),
        });
        let bg = Arc::clone(&writer);
        let _ = std::thread::Builder::new()
            .name("larp-lmb-writer".to_owned())
            .spawn(move || async_writer_loop(&bg));
        writer
    })
}

fn async_dirty_doc(path: &Path) -> Option<LmbDocument> {
    let writer = ASYNC_WRITER.get()?;
    let guard = writer.state.lock().unwrap_or_else(|e| e.into_inner());
    guard.get(path).filter(|slot| slot.dirty).map(|slot| slot.doc.clone())
}

#[cfg(test)]
fn slot_flush_count(path: &Path) -> u64 {
    ASYNC_WRITER
        .get()
        .and_then(|writer| {
            let guard = writer.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.get(path).map(|slot| slot.flush_count)
        })
        .unwrap_or(0)
}

fn flush_slot_under_io_lock_with(
    writer: &AsyncWriter,
    path: &Path,
    mut write_fn: impl FnMut(&Path, &[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let _io = IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let snapshot = {
            let guard = writer.state.lock().unwrap_or_else(|e| e.into_inner());
            match guard.get(path) {
                Some(slot) if slot.dirty => {
                    Some((canonical_changes(&slot.base, &slot.doc), slot.doc.clone(), slot.generation))
                }
                _ => None,
            }
        };
        let Some((edits, flushed_doc, target_gen)) = snapshot else {
            return Ok(());
        };
        let merged = apply_canonical_edits(&disk_doc(path)?, edits);
        let text = merged.to_file_text();
        let res = write_fn(path, text.as_bytes());
        let mut guard = writer.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = guard.get_mut(path) {
            match &res {
                Ok(()) => {
                    ASYNC_FLUSH_COUNT.fetch_add(1, Ordering::Relaxed);
                    slot.flush_count = slot.flush_count.saturating_add(1);
                    slot.flushed_generation = slot.flushed_generation.max(target_gen);
                    slot.consecutive_errors = 0;
                    slot.backoff_until = None;
                    if slot.generation == target_gen {
                        let base = LmbDocument::from_file_text(&text);
                        slot.base = base.clone();
                        slot.doc = base;
                        slot.dirty = false;
                        return Ok(());
                    }
                    rebase(slot, &flushed_doc, &text);
                }
                Err(_) => return res,
            }
        } else {
            return res;
        }
    }
}

fn disk_doc(path: &Path) -> std::io::Result<LmbDocument> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(LmbDocument::from_file_text(&text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(LmbDocument::new()),
        Err(e) => Err(e),
    }
}

fn to_core_value(value: &LmbValue) -> larp_settings_core::toml::LmbValue {
    match value {
        LmbValue::Bool(b) => larp_settings_core::toml::LmbValue::Bool(*b),
        LmbValue::Int(i) => larp_settings_core::toml::LmbValue::Int(*i),
        LmbValue::Float(f) => larp_settings_core::toml::LmbValue::Float(*f),
        LmbValue::Str(s) => larp_settings_core::toml::LmbValue::Str(s.clone()),
        LmbValue::Array(items) => larp_settings_core::toml::LmbValue::Array(
            items.iter().cloned().map(larp_settings_core::toml::LmbValue::Str).collect(),
        ),
    }
}

fn canonical_changes(before: &LmbDocument, after: &LmbDocument) -> Vec<(String, String, Option<LmbValue>)> {
    let before_raw = LmbDocument::parse(&before.to_file_text());
    let after_raw = LmbDocument::parse(&after.to_file_text());
    after_raw.changed_since(&before_raw)
}

fn apply_canonical_edits(disk: &LmbDocument, edits: Vec<(String, String, Option<LmbValue>)>) -> LmbDocument {
    if edits.is_empty() {
        return disk.clone();
    }
    let mut canonical = disk.canonical_doc();
    for (section, key, value) in edits {
        match value {
            Some(value) => canonical.set(&section, &key, to_core_value(&value)),
            None => {
                canonical.remove(&section, &key);
            }
        }
    }
    LmbDocument::from_file_text(&canonical.to_toml())
}

fn rebase(slot: &mut AsyncSlot, flushed_doc: &LmbDocument, written: &str) {
    let base = LmbDocument::from_file_text(written);
    let doc = apply_canonical_edits(&base, canonical_changes(flushed_doc, &slot.doc));
    slot.base = base;
    slot.doc = doc;
}

fn new_slot(doc: LmbDocument, deadline: Instant) -> AsyncSlot {
    AsyncSlot {
        base: doc.clone(),
        doc,
        dirty: false,
        generation: 0,
        flushed_generation: 0,
        flush_count: 0,
        deadline,
        consecutive_errors: 0,
        backoff_until: None,
    }
}

/// Keeps this session from writing `path` because another live larp process owns it.
pub fn refuse_writes(path: &Path) {
    *READ_ONLY.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_path_buf());
}

fn writes_refused(path: &Path) -> std::io::Result<()> {
    match READ_ONLY.lock().unwrap_or_else(|e| e.into_inner()).as_deref() {
        Some(owned) if owned == path => Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!("{} belongs to another running larp; settings are read-only this session", path.display()),
        )),
        _ => Ok(()),
    }
}

fn flush_slot_under_io_lock(writer: &AsyncWriter, path: &Path) -> std::io::Result<()> {
    flush_slot_under_io_lock_with(writer, path, write_atomic_bytes)
}

fn async_writer_loop_with(
    writer: &AsyncWriter,
    stop: Option<&AtomicBool>,
    initial_backoff: Duration,
    max_backoff: Duration,
    mut write_fn: impl FnMut(&Path, &[u8]) -> std::io::Result<()>,
    mut on_warn: impl FnMut(&Path, u32, Duration, &std::io::Error),
) {
    loop {
        let due_paths: Vec<PathBuf> = {
            let mut guard = writer.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return;
                }
                let now = Instant::now();
                let mut due = Vec::new();
                let mut earliest: Option<Instant> = None;
                for (path, slot) in guard.iter() {
                    if !slot.dirty {
                        continue;
                    }
                    if now >= slot.deadline {
                        due.push(path.clone());
                    } else {
                        earliest = Some(earliest.map_or(slot.deadline, |e| e.min(slot.deadline)));
                    }
                }
                if !due.is_empty() {
                    break due;
                }
                match earliest {
                    Some(deadline) => {
                        let wait = deadline.saturating_duration_since(Instant::now());
                        let (next, _) = writer
                            .cv
                            .wait_timeout(guard, wait)
                            .unwrap_or_else(|e| e.into_inner());
                        guard = next;
                    }
                    None => {
                        guard = writer.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                }
            }
        };
        for path in due_paths {
            if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return;
            }
            if let Err(error) = flush_slot_under_io_lock_with(writer, &path, &mut write_fn) {
                if let Some((failures, backoff, should_warn)) = record_async_write_error(
                    writer,
                    &path,
                    Instant::now(),
                    initial_backoff,
                    max_backoff,
                ) {
                    if should_warn {
                        on_warn(&path, failures, backoff, &error);
                    }
                }
            }
        }
    }
}

fn async_writer_loop(writer: &AsyncWriter) {
    async_writer_loop_with(
        writer,
        None,
        ASYNC_ERROR_BACKOFF_INITIAL,
        ASYNC_ERROR_BACKOFF_MAX,
        write_atomic_bytes,
        |path, failures, backoff, error| {
            tracing::warn!(
                path = %path.display(),
                failures,
                backoff_secs = backoff.as_secs(),
                %error,
                "lmb.toml async background write failed; backing off"
            );
        },
    );
}

/// Mutates the in-memory `LmbDocument` for `path` immediately (zero disk flush on the
/// caller thread) and schedules a coalesced atomic disk write (`250 ms` debounce) on a
/// background writer thread.
pub fn update_async_returning<R>(
    path: &Path,
    mutate: impl FnOnce(&mut LmbDocument) -> R,
) -> std::io::Result<R> {
    writes_refused(path)?;
    let writer = async_writer();
    let mut guard = writer.state.lock().unwrap_or_else(|e| e.into_inner());
    let slot = if let Some(slot) = guard.get_mut(path) {
        if !slot.dirty {
            let doc = disk_doc(path)?;
            slot.base = doc.clone();
            slot.doc = doc;
        }
        slot
    } else {
        let doc = disk_doc(path)?;
        guard.entry(path.to_path_buf()).or_insert_with(|| new_slot(doc, Instant::now()))
    };
    let result = mutate(&mut slot.doc);
    slot.dirty = true;
    slot.generation = slot.generation.wrapping_add(1);
    slot.deadline = Instant::now() + ASYNC_COALESCE_DELAY;
    drop(guard);
    writer.cv.notify_one();
    Ok(result)
}

/// Mutates `path` in memory and schedules a coalesced atomic background write (`250 ms` debounce).
pub fn update_async(path: &Path, mutate: impl FnOnce(&mut LmbDocument)) -> std::io::Result<()> {
    update_async_returning(path, mutate)
}

/// Synchronously flushes all pending coalesced `lmb.toml` writes to disk via atomic replace.
/// Safe to call on Settings close and clean process shutdown.
pub fn flush_lmb_writes_sync() -> std::io::Result<()> {
    let Some(writer) = ASYNC_WRITER.get() else {
        return Ok(());
    };
    let dirty_paths: Vec<PathBuf> = {
        let guard = writer.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .filter_map(|(path, slot)| slot.dirty.then(|| path.clone()))
            .collect()
    };
    let mut first_err: Option<std::io::Error> = None;
    for path in dirty_paths {
        if let Err(err) = flush_slot_under_io_lock(writer, &path) {
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn update_atomic_with(
    path: &Path,
    mutate: impl FnOnce(&mut LmbDocument),
    write_fn: impl FnOnce(&Path, &[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let _guard = IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(writer) = ASYNC_WRITER.get() {
        let (text, target_gen, flushed_doc, prev_doc, prev_base, prev_dirty, was_new) = {
            let mut state = writer.state.lock().unwrap_or_else(|e| e.into_inner());
            let was_new = !state.contains_key(path);
            let disk = disk_doc(path)?;
            let slot = state
                .entry(path.to_path_buf())
                .or_insert_with(|| new_slot(disk.clone(), Instant::now() + ASYNC_COALESCE_DELAY));
            let prev_doc = slot.doc.clone();
            let prev_base = slot.base.clone();
            let prev_dirty = slot.dirty;
            let mut merged = if slot.dirty {
                apply_canonical_edits(&disk, canonical_changes(&slot.base, &slot.doc))
            } else {
                disk.clone()
            };
            mutate(&mut merged);
            let flushed_doc = merged.clone();
            slot.doc = merged;
            slot.base = disk;
            slot.generation = slot.generation.wrapping_add(1);
            let target_gen = slot.generation;
            if !slot.dirty {
                slot.dirty = true;
                slot.deadline = Instant::now() + ASYNC_COALESCE_DELAY;
            }
            let text = slot.doc.to_file_text();
            (text, target_gen, flushed_doc, prev_doc, prev_base, prev_dirty, was_new)
        };
        let res = write_fn(path, text.as_bytes());
        let mut state = writer.state.lock().unwrap_or_else(|e| e.into_inner());
        match res {
            Ok(()) => {
                if let Some(slot) = state.get_mut(path) {
                    slot.flushed_generation = slot.flushed_generation.max(target_gen);
                    slot.consecutive_errors = 0;
                    slot.backoff_until = None;
                    if slot.generation == target_gen {
                        let base = LmbDocument::from_file_text(&text);
                        slot.base = base.clone();
                        slot.doc = base;
                        slot.dirty = false;
                    } else {
                        rebase(slot, &flushed_doc, &text);
                    }
                }
                Ok(())
            }
            Err(err) => {
                if let Some(slot) = state.get_mut(path) {
                    if slot.generation == target_gen {
                        if was_new {
                            state.remove(path);
                        } else {
                            slot.doc = prev_doc;
                            slot.base = prev_base;
                            slot.dirty = prev_dirty;
                        }
                    }
                }
                Err(err)
            }
        }
    } else {
        let mut doc = match std::fs::read_to_string(path) {
            Ok(text) => LmbDocument::from_file_text(&text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => LmbDocument::new(),
            Err(e) => return Err(e),
        };
        mutate(&mut doc);
        let text = doc.to_file_text();
        write_fn(path, text.as_bytes())
    }
}

/// Atomically loads (or creates) `path`, applies `mutate`, and writes back under `IO_LOCK`.
/// Merges with any pending coalesced async edits for `path` so writes never race or drop.
pub fn update_atomic(path: &Path, mutate: impl FnOnce(&mut LmbDocument)) -> std::io::Result<()> {
    update_atomic_with(path, mutate, write_atomic_bytes)
}

/// Like `update_atomic`, but `mutate` edits the shared canonical model, so grouped keys such as
/// `upscaler`, `ray_reconstruction` and `fg_backend` keep exactly the values it gives them.
pub fn update_canonical_atomic(
    path: &Path,
    mutate: impl FnOnce(&mut larp_settings_core::toml::LmbDoc),
) -> std::io::Result<()> {
    update_atomic(path, |doc| {
        let mut canonical = doc.canonical_doc();
        mutate(&mut canonical);
        *doc = LmbDocument::from_file_text(&canonical.to_toml());
    })
}

/// `path` in the shared canonical model, pending in-memory edits included; empty when missing.
pub fn canonical_snapshot(path: &Path) -> std::io::Result<larp_settings_core::toml::LmbDoc> {
    match LmbDocument::load_file(path) {
        Ok(doc) => Ok(doc.canonical_doc()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(larp_settings_core::toml::LmbDoc::new()),
        Err(e) => Err(e),
    }
}

/// Writes `bytes` to a sibling temp file, calls `sync_all`, and atomically replaces `path`.
pub fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    writes_refused(path)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("lmb.toml");
    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!("{file_name}.tmp.{}.{nonce}", std::process::id());
    let tmp_path = path.with_file_name(tmp_name);

    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = replace_file_atomic(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

#[cfg(windows)]
fn replace_file_atomic(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };

    let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: NUL-terminated UTF-16 paths valid for the duration of the Win32 call.
    let ok = unsafe {
        MoveFileExW(
            src_w.as_ptr(),
            dst_w.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(windows))]
fn replace_file_atomic(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(src, dst)
}

fn strip_comment_outside_quotes(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'"' || bytes[i + 1] == b'\\' {
                    i += 2;
                    continue;
                }
            } else if b == b'"' {
                in_double = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'#' | b';' => return &line[..i],
                _ => {}
            }
        }
        i += 1;
    }
    line
}

fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else if in_double {
            if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
                in_double = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'=' => return Some((&line[..i], &line[i + 1..])),
                _ => {}
            }
        }
    }
    None
}

fn unquote_key(raw: &str) -> String {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        parse_double_quoted(&raw[1..raw.len() - 1])
    } else if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        raw[1..raw.len() - 1].to_owned()
    } else {
        raw.to_owned()
    }
}

fn parse_double_quoted(inner: &str) -> String {
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_value(raw: &str) -> LmbValue {
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return LmbValue::Str(raw[1..raw.len() - 1].to_owned());
    }
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        return LmbValue::Str(parse_double_quoted(&raw[1..raw.len() - 1]));
    }
    if raw.starts_with('[') && raw.ends_with(']') {
        return LmbValue::Array(parse_array(&raw[1..raw.len() - 1]));
    }
    let lower = raw.to_ascii_lowercase();
    if lower == "true" {
        return LmbValue::Bool(true);
    }
    if lower == "false" {
        return LmbValue::Bool(false);
    }
    if let Ok(i) = raw.parse::<i64>() {
        return LmbValue::Int(i);
    }
    if raw.contains('.') {
        if let Ok(f) = raw.parse::<f64>() {
            if f.is_finite() {
                return LmbValue::Float(f);
            }
        }
    }
    LmbValue::Str(raw.to_owned())
}

fn parse_array(inner: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = inner.chars().peekable();

    while let Some(c) = chars.next() {
        if in_single {
            if c == '\'' {
                in_single = false;
            }
            cur.push(c);
        } else if in_double {
            if c == '\\' {
                cur.push(c);
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            } else {
                if c == '"' {
                    in_double = false;
                }
                cur.push(c);
            }
        } else {
            match c {
                '\'' => {
                    in_single = true;
                    cur.push(c);
                }
                '"' => {
                    in_double = true;
                    cur.push(c);
                }
                ',' => {
                    push_array_item(&mut items, cur.trim());
                    cur.clear();
                }
                _ => cur.push(c),
            }
        }
    }
    push_array_item(&mut items, cur.trim());
    items
}

fn push_array_item(items: &mut Vec<String>, token: &str) {
    if token.is_empty() {
        return;
    }
    match parse_value(token) {
        LmbValue::Str(s) => items.push(s),
        other => {
            if let Some(s) = other.as_str() {
                items.push(s);
            }
        }
    }
}

fn format_key(key: &str) -> String {
    let bare_ok = !key.is_empty()
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if bare_ok {
        key.to_owned()
    } else {
        format_string(key)
    }
}

fn format_string(s: &str) -> String {
    let has_bs = s.contains('\\');
    let has_sq = s.contains('\'');
    let has_ctrl = s.contains('\n') || s.contains('\r') || s.contains('\t');
    if has_bs && !has_sq && !has_ctrl {
        format!("'{s}'")
    } else {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for c in s.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                other => out.push(other),
            }
        }
        out.push('"');
        out
    }
}

fn format_float(f: f64) -> String {
    if !f.is_finite() {
        return "0.00".to_owned();
    }
    let scaled = f * 100.0;
    if (scaled - scaled.round()).abs() < 1e-6 {
        format!("{f:.2}")
    } else {
        let s = format!("{f}");
        if s.contains('.') { s } else { format!("{s}.0") }
    }
}

fn format_value(val: &LmbValue) -> String {
    match val {
        LmbValue::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        LmbValue::Int(i) => i.to_string(),
        LmbValue::Float(f) => format_float(*f),
        LmbValue::Str(s) => format_string(s),
        LmbValue::Array(items) => {
            if items.is_empty() {
                "[]".to_owned()
            } else {
                let joined: Vec<String> = items.iter().map(|s| format_string(s)).collect();
                format!("[{}]", joined.join(", "))
            }
        }
    }
}

/// Canonical `(section, key)` where a `larp-game::settings::SETTINGS` key lives in `lmb.toml`.
pub fn game_setting_location<'a>(key: &'a str) -> (&'static str, &'a str) {
    match key {
        "resolution" | "frame_rate" | "hdr_peak_nits" => ("display", key),
        "hdr_game_nits" => ("display", "hdr_paper_white"),
        "first_person" | "first_person_fov" => ("controls", key),
        "manual_mip_bias" => ("raw_block", key),
        "upscaler"
        | "upscaler_mode"
        | "rr_mode"
        | "frame_generator"
        | "frame_generation"
        | "reflex"
        | "vram_limit"
        | "tree_tessellation_enabled" => ("graphics", key),
        _ => ("graphics.game", key),
    }
}

/// Whole degrees `[controls] first_person_fov` accepts; `0` and anything else keep the game's own FOV.
pub const FIRST_PERSON_FOV_DEGREES: std::ops::RangeInclusive<i64> = 60..=120;

/// Canonical `(section, key, engine_key)` for canonical game settings outside `[graphics.game]`.
pub static CANONICAL_GAME_KEYS: &[(&str, &str, &str)] = &[
    ("display", "resolution", "resolution"),
    ("display", "frame_rate", "frame_rate"),
    ("display", "hdr_peak_nits", "hdr_peak_nits"),
    ("display", "hdr_paper_white", "hdr_game_nits"),
    ("controls", "first_person", "first_person"),
    ("controls", "first_person_fov", "first_person_fov"),
    ("raw_block", "manual_mip_bias", "manual_mip_bias"),
    ("graphics", "upscaler", "upscaler"),
    ("graphics", "upscaler_mode", "upscaler_mode"),
    ("graphics", "rr_mode", "rr_mode"),
    ("graphics", "frame_generator", "frame_generator"),
    ("graphics", "frame_generation", "frame_generation"),
    ("graphics", "reflex", "reflex"),
    ("graphics", "vram_limit", "vram_limit"),
    ("graphics", "tree_tessellation_enabled", "tree_tessellation_enabled"),
];

/// Converts an `lmb.toml` value for a `SETTINGS` key into the text token expected by
/// `settings::parse(def, text)`. Returns `None` when the key should remain at engine default.
pub fn toml_to_engine_game_value(key: &str, val: &LmbValue) -> Option<String> {
    match key {
        "resolution" => {
            let s = val.as_str()?;
            let t = s.trim();
            if t.is_empty()
                || t.eq_ignore_ascii_case("match_monitor")
                || t.eq_ignore_ascii_case("default")
            {
                None
            } else {
                Some(t.to_ascii_lowercase())
            }
        }
        "frame_rate" => {
            if let Some(n) = val.as_i64() {
                if n == 0 {
                    Some("unlimited".to_owned())
                } else {
                    Some(n.to_string())
                }
            } else {
                let s = val.as_str()?;
                let t = s.trim();
                if t.is_empty() || t == "0" || t.eq_ignore_ascii_case("unlimited") {
                    Some("unlimited".to_owned())
                } else {
                    Some(t.to_owned())
                }
            }
        }
        "sync_interval" if val.as_i64() == Some(0) => None,
        "hdr_peak_nits" => {
            if let Some(n) = val.as_i64() {
                if n <= 0 {
                    Some("display".to_owned())
                } else {
                    Some(n.to_string())
                }
            } else {
                let s = val.as_str()?;
                let t = s.trim();
                if t.is_empty() || t == "0" || t.eq_ignore_ascii_case("display") {
                    Some("display".to_owned())
                } else {
                    Some(t.to_owned())
                }
            }
        }
        "hdr_game_nits" => {
            if let Some(n) = val.as_i64() {
                if (80..=500).contains(&n) {
                    Some(n.to_string())
                } else {
                    None
                }
            } else {
                let s = val.as_str()?;
                let t = s.trim();
                if t.is_empty() || t.eq_ignore_ascii_case("default") {
                    None
                } else {
                    Some(t.to_owned())
                }
            }
        }
        "upscaler_mode" => {
            let s = val.as_str()?;
            match s.trim().to_ascii_lowercase().as_str() {
                "" | "default" => None,
                "ultra-perf" | "ultra_perf" | "ultra performance" => Some("ultra performance".to_owned()),
                "perf" | "performance" => Some("performance".to_owned()),
                "ultra-quality" | "ultra_quality" | "ultra quality" => Some("ultra quality".to_owned()),
                other => Some(other.to_owned()),
            }
        }
        "rr_mode" => {
            let s = val.as_str()?;
            match s.trim().to_ascii_lowercase().as_str() {
                "" | "default" | "auto" => None,
                "ultra-perf" | "ultra_perf" | "ultra performance" => Some("ultra performance".to_owned()),
                "perf" | "performance" => Some("performance".to_owned()),
                other => Some(other.to_owned()),
            }
        }
        "vram_limit" => {
            let s = val.as_str()?;
            let t = s.trim().to_ascii_lowercase();
            if t.is_empty() || t == "off" || t == "0" || t == "default" {
                Some("off".to_owned())
            } else if t.ends_with('%') {
                Some(t)
            } else {
                Some(format!("{t}%"))
            }
        }
        "manual_mip_bias" => val.as_f64().filter(|v| v.is_finite()).map(|v| v.to_string()),
        "frame_generator" if val.as_str().is_some_and(|s| s.trim().eq_ignore_ascii_case("off")) => None,
        "first_person_fov" => {
            let degrees = val.as_i64()?;
            FIRST_PERSON_FOV_DEGREES.contains(&degrees).then(|| degrees.to_string())
        }
        "tree_tessellation_enabled" | "motion_blur" | "first_person" => {
            let b = val.as_bool()?;
            Some(if b { "on" } else { "off" }.to_owned())
        }
        _ => {
            if let LmbValue::Bool(on) = val {
                return Some(if *on { "on" } else { "off" }.to_owned());
            }
            let s = val.as_str()?;
            let t = s.trim();
            if t.is_empty() || t.eq_ignore_ascii_case("default") {
                None
            } else {
                Some(t.to_owned())
            }
        }
    }
}

/// Converts an engine `SETTINGS` text choice into the canonical `LmbValue` for `lmb.toml`.
/// Returns `None` when a `[graphics.game]` key is reset to `"default"` (remove from file).
pub fn engine_game_value_to_toml(key: &str, text: &str) -> Option<LmbValue> {
    let t = text.trim();
    match key {
        "resolution" => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") {
                Some(LmbValue::Str("match_monitor".to_owned()))
            } else {
                Some(LmbValue::Str(t.to_ascii_lowercase()))
            }
        }
        "frame_rate" => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") || t.eq_ignore_ascii_case("unlimited") {
                Some(LmbValue::Int(0))
            } else if let Ok(n) = t.parse::<i64>() {
                Some(LmbValue::Int(n))
            } else {
                Some(LmbValue::Str(t.to_owned()))
            }
        }
        "hdr_peak_nits" => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") || t.eq_ignore_ascii_case("display") {
                Some(LmbValue::Int(0))
            } else if let Ok(n) = t.parse::<i64>() {
                Some(LmbValue::Int(n))
            } else {
                Some(LmbValue::Str(t.to_owned()))
            }
        }
        "hdr_game_nits" => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") {
                Some(LmbValue::Int(203))
            } else if let Ok(n) = t.parse::<i64>() {
                Some(LmbValue::Int(n))
            } else {
                Some(LmbValue::Str(t.to_owned()))
            }
        }
        "upscaler" => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") {
                Some(LmbValue::Str("dlss".to_owned()))
            } else {
                Some(LmbValue::Str(t.to_ascii_lowercase()))
            }
        }
        "upscaler_mode" => match t.to_ascii_lowercase().as_str() {
            "" | "default" => Some(LmbValue::Str("quality".to_owned())),
            "ultra performance" => Some(LmbValue::Str("ultra-perf".to_owned())),
            "performance" => Some(LmbValue::Str("perf".to_owned())),
            "ultra quality" | "ultra_quality" | "ultra-quality" => Some(LmbValue::Str("ultra-quality".to_owned())),
            other => Some(LmbValue::Str(other.to_owned())),
        },
        "rr_mode" => match t.to_ascii_lowercase().as_str() {
            "" | "default" | "auto" => Some(LmbValue::Str("default".to_owned())),
            "ultra performance" => Some(LmbValue::Str("ultra-perf".to_owned())),
            "performance" => Some(LmbValue::Str("perf".to_owned())),
            other => Some(LmbValue::Str(other.to_owned())),
        },
        "frame_generator" => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") {
                Some(LmbValue::Str("dlss".to_owned()))
            } else {
                Some(LmbValue::Str(t.to_ascii_lowercase()))
            }
        }
        "frame_generation" => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") {
                Some(LmbValue::Str("off".to_owned()))
            } else {
                Some(LmbValue::Str(t.to_ascii_lowercase()))
            }
        }
        "reflex" => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") {
                Some(LmbValue::Str("on".to_owned()))
            } else {
                Some(LmbValue::Str(t.to_ascii_lowercase()))
            }
        }
        "vram_limit" => {
            let trimmed = t.trim_end_matches('%').trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") || trimmed.eq_ignore_ascii_case("off") {
                Some(LmbValue::Str("off".to_owned()))
            } else {
                Some(LmbValue::Str(trimmed.to_owned()))
            }
        }
        "tree_tessellation_enabled" | "first_person" => Some(LmbValue::Bool(parse_tolerant_bool(t).unwrap_or(false))),
        "first_person_fov" => Some(LmbValue::Int(
            t.parse::<i64>().ok().filter(|degrees| FIRST_PERSON_FOV_DEGREES.contains(degrees)).unwrap_or(0),
        )),
        _ => {
            if t.is_empty() || t.eq_ignore_ascii_case("default") {
                None
            } else {
                Some(LmbValue::Str(t.to_owned()))
            }
        }
    }
}

/// Applies a single `SETTINGS` key edit to `doc`, placing canonical keys in `[display]`/`[graphics]`
/// and cleaning any duplicate copy in `[graphics.game]`.
pub fn set_game_setting(doc: &mut LmbDocument, key: &str, text: &str) {
    let (section, canonical_key) = game_setting_location(key);
    if section != "graphics.game" {
        doc.remove("graphics.game", key);
    }
    match engine_game_value_to_toml(key, text) {
        Some(val) => doc.set(section, canonical_key, val),
        None => doc.remove(section, canonical_key),
    }
}

/// Reads all `SETTINGS` entries from `doc` as `(engine_key, engine_value_text)`.
/// Canonical `[display]`/`[graphics]` entries win over duplicates in `[graphics.game]`.
pub fn read_game_settings(doc: &LmbDocument) -> Vec<(String, String)> {
    let mut map: BTreeMap<String, String> = BTreeMap::new();

    for (k, v) in doc.section_entries("graphics.game") {
        if let Some(val) = toml_to_engine_game_value(k, v) {
            map.insert(k.to_owned(), val);
        }
    }
    for &(sec, toml_key, engine_key) in CANONICAL_GAME_KEYS {
        if let Some(v) = doc.get(sec, toml_key) {
            match toml_to_engine_game_value(engine_key, v) {
                Some(val) => {
                    map.insert(engine_key.to_owned(), val);
                }
                None => {
                    map.remove(engine_key);
                }
            }
        }
    }
    if !map.contains_key("upscaler_mode") {
        let default = larp_settings_core::registry::setting(larp_settings_core::registry::SettingId::UpscalerMode).default;
        if let Some(mode) = toml_to_engine_game_value("upscaler_mode", &LmbValue::Str(default.to_owned())) {
            map.insert("upscaler_mode".to_owned(), mode);
        }
    }
    map.into_iter().collect()
}

/// DLSS Super Resolution choices shared by the in-game menu and startup.
pub fn dlss_preset_choice(raw: &str) -> Option<&'static str> {
    Some(match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "default" | "0" => "",
        "j" | "10" => "j",
        "k" | "11" => "k",
        "l" | "12" => "l",
        "m" | "13" => "m",
        _ => return None,
    })
}

/// Canonical controller prompt selector shared by the menu and startup plan.
pub(super) fn prompt_choice(raw: &str) -> Option<&'static str> {
    Some(match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "" => "",
        "xbox" => "xbox",
        "playstation" | "ps" | "ps4" | "ps5" | "dualsense" => "playstation",
        "keys" | "keycaps" | "keyboard" | "kb" | "kbm" | "mnk" => "keys",
        "steam" | "steamdeck" | "sc" => "steam",
        _ => return None,
    })
}

static MENU_BOOL_KEYS: &[(&str, &str, &str, bool)] = &[
    ("display", "vsync", "vsync", false),
    ("graphics", "heatwave", "heatwave", true),
    ("graphics", "vignette", "vignette", true),
    ("graphics", "aim_vignette", "aim_vignette", true),
    ("graphics", "weather_fix", "weather_fix", true),
    ("graphics", "rain_fix", "rain_fix", true),
    ("graphics", "rt_gi_ultra", "rt_gi_ultra", false),
    ("controls", "ds_touchpad_map", "ds_touchpad_map", true),
    ("controls", "ds_haptics", "ds_haptics", true),
    ("ui", "pad_chord", "overlay_pad_chord", true),
    ("ui", "shader_toast", "shader_toast", true),
];

pub(super) fn perf_overlay_style_choice(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "modern" | "0" => Some("modern"),
        "classic" | "v063" | "v0.6.3" | "legacy" | "1" => Some("classic"),
        _ => None,
    }
}

pub(super) fn overlay_style_choice(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "modern" | "quick" | "new" | "v0.8" | "0" => Some("modern"),
        "classic" | "legacy" | "og" | "v0.6.3" | "v063" | "full" | "1" => Some("classic"),
        _ => None,
    }
}

pub(super) fn panel_corner_choice(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "top-right" | "top_right" | "right" => Some("top-right"),
        "top-center" | "top_center" | "center" => Some("top-center"),
        "top-left" | "top_left" | "left" => Some("top-left"),
        "bottom-right" | "bottom_right" => Some("bottom-right"),
        "bottom-left" | "bottom_left" => Some("bottom-left"),
        _ => None,
    }
}

pub(super) const HDR_BRIGHTNESS_RANGE: (f64, f64) = (0.25, 4.0);

fn parse_sync_interval_setting(value: Option<&LmbValue>) -> Option<u32> {
    match value? {
        LmbValue::Int(n) if *n >= 0 => Some((*n).clamp(0, 4) as u32),
        LmbValue::Str(s) => {
            let t = s.trim().to_ascii_lowercase();
            if t.is_empty() || matches!(t.as_str(), "auto" | "default") {
                return None;
            }
            t.parse::<i64>().ok().filter(|&n| n >= 0).map(|n| n.clamp(0, 4) as u32)
        }
        _ => None,
    }
}

fn forced_sync_interval(value: Option<&LmbValue>) -> Option<u32> {
    parse_sync_interval_setting(value).filter(|&refreshes| refreshes > 0)
}

pub(super) fn hdr_brightness_choice(raw: f64) -> Option<String> {
    let (min, max) = HDR_BRIGHTNESS_RANGE;
    (raw.is_finite() && (min..=max).contains(&raw)).then(|| format!("{raw:.2}"))
}

pub(super) fn sharpen_mode_choice(raw: &str) -> Option<&'static str> {
    Some(match raw.trim().to_ascii_lowercase().as_str() {
        "nis" | "nvidia" | "default" => "nis",
        "cas" | "fidelityfx" | "ffx" => "cas",
        _ => return None,
    })
}

pub(super) fn hud_mode(raw: &str) -> Option<&'static str> {
    Some(match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "0" => "off",
        "compact" | "mini" | "small" => "compact",
        "expanded" | "medium" | "detail" | "detailed" | "full" | "1" => "expanded",
        _ => return None,
    })
}

fn get_section_ci<'a>(doc: &'a LmbDocument, section: &str, key: &str) -> Option<&'a LmbValue> {
    doc.sections
        .iter()
        .rev()
        .filter(|s| s.name.eq_ignore_ascii_case(section))
        .find_map(|s| {
            s.entries
                .iter()
                .rev()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v)
        })
}

/// Reads `[achievements]` settings out of `lmb.toml`, falling back to defaults.
pub fn read_achievements_config(doc: &LmbDocument) -> crate::achievements::AchievementsConfig {
    use crate::achievements::{AchievementsConfig, ToastPosition, ToastsMode};

    let mut cfg = AchievementsConfig::default();
    if let Some(enabled) = get_section_ci(doc, "achievements", "enabled").and_then(LmbValue::as_bool)
    {
        cfg.enabled = enabled;
    }
    if let Some(toasts) = get_section_ci(doc, "achievements", "toasts").and_then(LmbValue::as_str) {
        cfg.toasts = match toasts.trim().to_ascii_lowercase().as_str() {
            "on" | "always" | "yes" | "force" | "true" | "1" => ToastsMode::On,
            "off" | "never" | "no" | "false" | "0" => ToastsMode::Off,
            _ => ToastsMode::Auto,
        };
    }
    if let Some(sound) = get_section_ci(doc, "achievements", "sound").and_then(LmbValue::as_bool) {
        cfg.sound = sound;
    }
    if let Some(vol) = get_section_ci(doc, "achievements", "volume").and_then(LmbValue::as_i64) {
        cfg.volume = vol.clamp(0, 100) as u8;
    }
    if let Some(pos) = get_section_ci(doc, "achievements", "position").and_then(LmbValue::as_str) {
        cfg.position = match pos.trim().to_ascii_lowercase().as_str() {
            "bottom_center" | "bottom-center" | "bottomcenter" => ToastPosition::BottomCenter,
            "top_right" | "top-right" | "topright" => ToastPosition::TopRight,
            "bottom_right" | "bottom-right" | "bottomright" => ToastPosition::BottomRight,
            _ => ToastPosition::TopCenter,
        };
    }
    if let Some(hide) =
        get_section_ci(doc, "achievements", "hide_secrets").and_then(LmbValue::as_bool)
    {
        cfg.hide_secrets = hide;
    }
    if let Some(progress) =
        get_section_ci(doc, "achievements", "progress_toasts").and_then(LmbValue::as_bool)
    {
        cfg.progress_toasts = progress;
    }
    cfg
}

/// Writes `[achievements]` settings into `lmb.toml`.
pub fn write_achievements_config(
    doc: &mut LmbDocument,
    cfg: &crate::achievements::AchievementsConfig,
) {
    doc.set("achievements", "enabled", LmbValue::Bool(cfg.enabled));
    doc.set(
        "achievements",
        "toasts",
        LmbValue::Str(cfg.toasts.as_toml_str().to_owned()),
    );
    doc.set("achievements", "sound", LmbValue::Bool(cfg.sound));
    doc.set(
        "achievements",
        "volume",
        LmbValue::Int(i64::from(cfg.volume.min(100))),
    );
    doc.set(
        "achievements",
        "position",
        LmbValue::Str(cfg.position.as_toml_str().to_owned()),
    );
    doc.set("achievements", "hide_secrets", LmbValue::Bool(cfg.hide_secrets));
    doc.set(
        "achievements",
        "progress_toasts",
        LmbValue::Bool(cfg.progress_toasts),
    );
}

/// Reads legacy `menu_style.ini`-compatible values out of `lmb.toml`.
pub fn read_menu_values(doc: &LmbDocument) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for &(section, key, menu_key, _) in MENU_BOOL_KEYS {
        if let Some(enabled) = doc.get_bool(section, key) {
            out.insert(menu_key.to_owned(), if enabled { "1" } else { "0" }.to_owned());
        }
    }
    for key in ["preset", "pad_first_person"] {
        if let Some(choice) = doc.get_str("controls", key) {
            out.insert(key.to_owned(), choice.trim().to_ascii_lowercase());
        }
    }
    if let Some(c) = doc.get_str("meta", "console") {
        let c = c.trim().to_ascii_lowercase();
        if matches!(c.as_str(), "series-x" | "series-s") {
            out.insert("console".to_owned(), c);
        }
    }
    if let Some(b) = doc.get_bool("display", "hdr") {
        if b {
            out.insert("hdr".to_owned(), "1".to_owned());
        }
    }
    if let Some(b) = doc.get_bool("display", "stretch") {
        if b {
            out.insert("stretch".to_owned(), "1".to_owned());
        }
    }
    if let Some(wm) = doc.get_str("display", "window_mode") {
        let wm = wm.trim().to_ascii_lowercase();
        if matches!(wm.as_str(), "borderless" | "windowed" | "fullscreen") {
            out.insert("display_mode".to_owned(), wm);
        }
    }
    if let Some(brightness) = doc.get_f64("display", "hdr_brightness").and_then(hdr_brightness_choice) {
        out.insert("hdr_brightness".to_owned(), brightness);
    }
    if let Some(mode) = doc.get_str("graphics", "sharpen_mode").as_deref().and_then(sharpen_mode_choice) {
        out.insert("sharpen_mode".to_owned(), mode.to_owned());
    }
    if let Some(rt) = doc.get_str("graphics", "rt_ultra") {
        let rt = rt.trim().to_ascii_lowercase();
        if !rt.is_empty() && rt != "off" {
            out.insert("rt_ultra".to_owned(), rt);
        }
    }
    if let Some(preset) = doc.get_str("graphics", "dlss_preset").as_deref().and_then(dlss_preset_choice) {
        let saved = if preset.is_empty() { "default" } else { preset };
        out.insert("dlss_preset".to_owned(), saved.to_owned());
    }
    if let Some(fw) = doc.get_str("graphics", "frame_warp") {
        if parse_tolerant_bool(&fw) == Some(true) {
            out.insert("frame_warp".to_owned(), "on".to_owned());
        }
    }
    if let Some(b) = doc.get_bool("graphics", "dlss_nr") {
        if b {
            out.insert("dlss_nr".to_owned(), "1".to_owned());
        }
    }
    if let Some(b) = doc.get_bool("graphics", "depth_of_field") {
        out.insert("depth_of_field".to_owned(), if b { "on" } else { "off" }.to_owned());
    }
    if let Some(sl) = doc.get_str("graphics", "streamline").or_else(|| doc.get_str("graphics", "fg_backend")) {
        let sl = sl.trim().to_ascii_lowercase();
        if matches!(sl.as_str(), "on" | "streamline") {
            out.insert("fg_backend".to_owned(), "streamline".to_owned());
        } else if matches!(sl.as_str(), "off" | "ngx") {
            out.insert("fg_backend".to_owned(), "ngx".to_owned());
        }
    }
    if let Some(mfg) = doc.get_str("graphics", "mfg_unlocker") {
        match mfg.trim().to_ascii_lowercase().as_str() {
            "on" | "1" | "true" => {
                out.insert("mfg_unlocker".to_owned(), "1".to_owned());
            }
            "off" | "0" | "false" => {
                out.insert("mfg_unlocker".to_owned(), "0".to_owned());
            }
            _ => {}
        }
    }
    if let Some(sb) = doc.get_i64("graphics", "stream_budget") {
        if sb > 0 {
            out.insert("stream_budget".to_owned(), sb.to_string());
        }
    }
    if let Some(cb) = doc.get_i64("graphics", "card_budget") {
        if cb > 0 {
            out.insert("card_budget".to_owned(), cb.to_string());
        }
    }
    if let Some(choice) = doc.get_str("controls", "prompts").as_deref().and_then(prompt_choice) {
        out.insert("prompts".to_owned(), choice.to_owned());
    }
    if let Some(b) = doc.get_bool("controls", "ds_triggers") {
        out.insert("ds_triggers".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(choice) = doc.get_str("controls", "ds_ps5_feel") {
        out.insert("ds_ps5_feel".to_owned(), crate::modules::gameinput::ps5_feel_choice(&choice).to_owned());
    }
    if let Some(b) = doc.get_bool("controls", "mixed_input") {
        out.insert("mixed_input".to_owned(), if b { "on" } else { "off" }.to_owned());
    }
    // Prefer the launcher key; accept the earlier engine spelling on existing files.
    if let Some(mode) = doc.get_str("ui", "perf_overlay")
        .or_else(|| doc.get_str("ui", "overlay_hud"))
        .as_deref()
        .and_then(hud_mode)
    {
        out.insert("overlay_hud".to_owned(), mode.to_owned());
        let legacy = match mode { "compact" => "mini", "expanded" => "1", _ => "0" };
        out.insert("perf_overlay".to_owned(), legacy.to_owned());
    }
    if !out.contains_key("overlay_pad_chord")
        && let Some(legacy) = doc.get_str("ui", "overlay_pad_chord")
    {
        out.insert("overlay_pad_chord".to_owned(), legacy);
    }
    if let Some(b) = doc.get_bool("ui", "hud_specs") {
        out.insert("hud_specs".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(style) = doc.get_str("ui", "perf_overlay_style").as_deref().and_then(perf_overlay_style_choice) {
        out.insert("perf_overlay_style".to_owned(), style.to_owned());
    }
    if let Some(style) = doc.get_str("ui", "overlay_style").as_deref().and_then(overlay_style_choice) {
        out.insert("overlay_style".to_owned(), style.to_owned());
    }
    if let Some(v) = doc.get_str("ui", "panel_corner").as_deref().and_then(panel_corner_choice) {
        out.insert("panel_corner".to_owned(), v.to_owned());
    }
    if let Some(v) = doc.get_i64("ui", "panel_opacity") {
        out.insert("panel_opacity".to_owned(), v.to_string());
    }
    if let Some(v) = doc.get_i64("ui", "panel_scale") {
        out.insert("panel_scale".to_owned(), v.to_string());
    }
    if let Some(v) = doc.get_str("ui", "panel_color") {
        out.insert("panel_color".to_owned(), v);
    }
    if let Some(b) = doc.get_bool("ui", "advisor") {
        out.insert("advisor".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(b) = doc.get_bool("ui", "reduce_motion") {
        if b {
            out.insert("overlay_reduce_motion".to_owned(), "1".to_owned());
        }
    }
    if doc.get_bool("ui", "boot_hint") == Some(false) {
        out.insert("overlay_hint".to_owned(), "0".to_owned());
    }
    for extra_ui_key in [
        "overlay_hint",
        "panel_small_detail",
        "see",
        "style",
        "text",
        "performance_preset_backup",
        "performance_preset_backup_upscaler_mode",
        "performance_preset_backup_texture_detail",
    ] {
        if let Some(v) = doc.get_str("ui", extra_ui_key) {
            out.insert(extra_ui_key.to_owned(), v);
        }
    }
    out
}

/// Writes a `store::set_value` key/value pair into the canonical section of `lmb.toml`.
pub fn set_menu_value(doc: &mut LmbDocument, key: &str, to: Option<&str>) {
    if let Some(&(section, canonical, _, default)) = MENU_BOOL_KEYS.iter().find(|&&(_, _, menu, _)| menu == key) {
        doc.set(section, canonical, LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(default)));
        if canonical != key {
            doc.remove(section, key);
        }
        return;
    }
    match key {
        "preset" => set_control_entry(doc, key, to),
        "pad_first_person" => doc.set("controls", key, LmbValue::Str(to.unwrap_or("off").to_owned())),
        "console" => match to {
            Some(v) => doc.set("meta", "console", LmbValue::Str(v.to_owned())),
            None => doc.set("meta", "console", LmbValue::Str("series-x".to_owned())),
        },
        "hdr" => doc.set("display", "hdr", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(false))),
        "stretch" => doc.set("display", "stretch", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(false))),
        "display_mode" => {
            let v = to.unwrap_or("borderless");
            doc.set("display", "window_mode", LmbValue::Str(v.to_owned()));
        }
        "rt_ultra" => {
            let v = to.filter(|s| !s.is_empty()).unwrap_or("off");
            doc.set("graphics", "rt_ultra", LmbValue::Str(v.to_owned()));
        }
        "dlss_preset" => {
            let preset = to.and_then(dlss_preset_choice).filter(|p| !p.is_empty()).unwrap_or("default");
            doc.set("graphics", "dlss_preset", LmbValue::Str(preset.to_owned()));
        }
        "fg_backend" => {
            let v = match to {
                Some("streamline") => "on",
                Some("ngx") => "off",
                Some("") | None => "auto",
                Some(other) => other,
            };
            doc.set("graphics", "streamline", LmbValue::Str(v.to_owned()));
        }
        "frame_warp" => {
            let on = to.and_then(parse_tolerant_bool).unwrap_or(false);
            doc.set("graphics", "frame_warp", LmbValue::Str(if on { "on" } else { "off" }.to_owned()));
        }
        "hdr_brightness" => {
            let brightness = to.and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| hdr_brightness_choice(*v).is_some());
            doc.set("display", "hdr_brightness", LmbValue::Float(brightness.unwrap_or(1.0)));
        }
        "sharpen_mode" => {
            let mode = to.and_then(sharpen_mode_choice).unwrap_or("cas");
            doc.set("graphics", "sharpen_mode", LmbValue::Str(mode.to_owned()));
        }
        "dlss_nr" => doc.set("graphics", "dlss_nr", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(false))),
        "depth_of_field" => doc.set("graphics", "depth_of_field", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(true))),
        "mfg_unlocker" => {
            let v = match to {
                Some("1") | Some("on") => "on",
                Some("0") | Some("off") => "off",
                _ => "auto",
            };
            doc.set("graphics", "mfg_unlocker", LmbValue::Str(v.to_owned()));
        }
        "stream_budget" => {
            let n = to.and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
            doc.set("graphics", "stream_budget", LmbValue::Int(n));
        }
        "card_budget" => {
            let n = to.and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
            doc.set("graphics", "card_budget", LmbValue::Int(n));
        }
        "prompts" => {
            let choice = to.and_then(prompt_choice).filter(|s| !s.is_empty()).unwrap_or("auto");
            doc.set("controls", "prompts", LmbValue::Str(choice.to_owned()));
        }
        "ds_triggers" => doc.set("controls", "ds_triggers", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(true))),
        "ds_ps5_feel" => {
            let choice = crate::modules::gameinput::ps5_feel_choice(to.unwrap_or_default());
            doc.set("controls", key, LmbValue::Str(choice.to_owned()));
        }
        "mixed_input" => doc.set("controls", "mixed_input", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(true))),
        "perf_overlay" | "overlay_hud" => {
            let value = match to.and_then(hud_mode) {
                Some("compact") => "mini",
                Some("expanded") => "medium",
                _ => "off",
            };
            doc.set("ui", "perf_overlay", LmbValue::Str(value.to_owned()));
            doc.remove("ui", "overlay_hud");
        }
        "hud_specs" => doc.set("ui", "hud_specs", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(false))),
        "perf_overlay_style" => {
            let style = to.and_then(perf_overlay_style_choice).unwrap_or("modern");
            doc.set("ui", "perf_overlay_style", LmbValue::Str(style.to_owned()));
        }
        "overlay_style" => {
            let style = to.and_then(overlay_style_choice).unwrap_or("modern");
            doc.set("ui", "overlay_style", LmbValue::Str(style.to_owned()));
        }
        "panel_corner" => {
            let corner = to.and_then(panel_corner_choice).unwrap_or("top-right");
            doc.set("ui", "panel_corner", LmbValue::Str(corner.to_owned()));
        }
        "panel_opacity" => {
            let n = to.and_then(|s| s.parse::<i64>().ok()).unwrap_or(75);
            doc.set("ui", "panel_opacity", LmbValue::Int(n));
        }
        "panel_scale" => {
            let n = to.and_then(|s| s.parse::<i64>().ok()).unwrap_or(100);
            doc.set("ui", "panel_scale", LmbValue::Int(n));
        }
        "panel_color" => doc.set("ui", "panel_color", LmbValue::Str(to.unwrap_or("graphite").to_owned())),
        "advisor" => doc.set("ui", "advisor", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(true))),
        "overlay_reduce_motion" => {
            doc.set("ui", "reduce_motion", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(false)));
        }
        "overlay_hint" => {
            doc.set("ui", "boot_hint", LmbValue::Bool(to.and_then(parse_tolerant_bool).unwrap_or(true)));
            doc.remove("ui", "overlay_hint");
        }
        other => match to {
            Some(v) => doc.set("ui", other, LmbValue::Str(v.to_owned())),
            None => doc.remove("ui", other),
        },
    }
}

/// The variables `[graphics] low_memory = "on"` sets, the same bundle the launcher applies for Low RAM.
pub const LOW_MEMORY_VARS: [(&str, &str); 6] = [
    ("LARP_KEEP_DRAWN_PIPELINES", "1"),
    ("LARP_KEEP_LASTING_PIPELINES", "0"),
    ("LARP_SHED_DXIL", "1"),
    ("LARP_INFLATE_CACHE_MB", "0"),
    ("LARP_TEX_UPLOAD_BOUND_MB", "64"),
    ("LARP_WC_KEEP", "16"),
];

/// One change startup makes to the process environment, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartupEnv {
    /// An `[overrides]` entry left empty: the variable is removed and nothing else may set it.
    Unset(String),
    /// An `[overrides]` entry, applied without `set_by_menu` so its F10 row stays locked.
    Override(String, String),
    /// A normal `lmb.toml` setting, applied with `set_by_menu` so its F10 row stays editable.
    Menu(&'static str, String),
}

/// Ordered startup environment variables derived from `lmb.toml`.
#[derive(Clone, Debug, Default)]
pub struct LmbStartupPlan {
    /// Raw `[overrides]` entries applied WITHOUT `set_by_menu` (these lock F10 rows).
    pub overrides: Vec<(String, Option<String>)>,
    /// Normal `lmb.toml` settings applied WITH `set_by_menu` (F10 rows stay 100% unlocked).
    pub menu_vars: Vec<(&'static str, String)>,
    pub heatwave_off: bool,
    pub auto_vrr: bool,
    pub stream_budget_mb: Option<u64>,
    pub card_budget_mb: Option<u64>,
    pub skodar_at_start: bool,
}

impl LmbStartupPlan {
    /// Whether `[overrides]` clears `var` with an empty entry.
    pub fn clears(&self, var: &str) -> bool {
        self.overrides.iter().any(|(key, value)| value.is_none() && key.eq_ignore_ascii_case(var))
    }

    /// The environment changes startup makes, given which variables the process already has. The
    /// shell wins over `[overrides]`, `[overrides]` wins over normal settings, a cleared variable is
    /// never set again.
    /// Automatic frame pacing is skipped when a frame rate cap is already effective.
    pub fn resolve(&self, inherited: impl Fn(&str) -> bool) -> Vec<StartupEnv> {
        let mut out = Vec::new();
        let mut set: Vec<String> = Vec::new();
        for (key, value) in &self.overrides {
            match value {
                None => out.push(StartupEnv::Unset(key.clone())),
                Some(value) if !inherited(key) && !set.iter().any(|s| s.eq_ignore_ascii_case(key)) => {
                    set.push(key.clone());
                    out.push(StartupEnv::Override(key.clone(), value.clone()));
                }
                Some(_) => {}
            }
        }
        let effective =
            |set: &[String], var: &str| !self.clears(var) && (inherited(var) || set.iter().any(|s| s.eq_ignore_ascii_case(var)));
        for (var, value) in &self.menu_vars {
            if self.clears(var) || effective(&set, var) {
                continue;
            }
            set.push((*var).to_owned());
            out.push(StartupEnv::Menu(var, value.clone()));
        }
        if effective(&set, "LARP_FRAME_RATE") {
            let auto_pacing = |var: &str, value: &str| {
                var.eq_ignore_ascii_case("LARP_FRAME_PACING") && value.trim().eq_ignore_ascii_case("auto")
            };
            out.retain(|change| match change {
                StartupEnv::Override(var, value) => !auto_pacing(var, value),
                StartupEnv::Menu(var, value) => !auto_pacing(var, value),
                StartupEnv::Unset(_) => true,
            });
        }
        out
    }
}

fn nr_fraction(value: &LmbValue) -> Option<String> {
    let fraction = match value {
        LmbValue::Int(percent) => *percent as f64 / 100.0,
        other => {
            let v = other.as_f64()?;
            if v > 1.0 { v / 100.0 } else { v }
        }
    };
    Some(format!("{:.2}", fraction.clamp(0.0, 1.0)))
}

pub fn build_startup_plan(doc: &LmbDocument, bench: bool) -> LmbStartupPlan {
    let mut plan = LmbStartupPlan::default();

    for (k, v) in doc.section_entries("overrides") {
        let val = v.as_str().unwrap_or_default();
        if val.trim().is_empty() {
            plan.overrides.push((k.to_owned(), None));
        } else {
            plan.overrides.push((k.to_owned(), Some(val)));
        }
    }

    let mut push = |var: &'static str, val: String| {
        if !val.is_empty() {
            plan.menu_vars.push((var, val));
        }
    };

    if let Some(cache_dir) = doc.get_str("meta", "cache_dir") {
        let trimmed = cache_dir.trim();
        if !trimmed.is_empty() {
            push("LARP_CACHE_DIR", trimmed.to_owned());
        }
    }

    if let Some(monitor) = doc.get_str("display", "monitor") {
        let t = monitor.trim();
        if !t.is_empty() && !t.eq_ignore_ascii_case("primary") {
            push("LARP_MONITOR", t.to_owned());
        }
    }
    match doc.get_str("display", "window_mode").map(|wm| wm.trim().to_ascii_lowercase()).as_deref() {
        Some("windowed") => push("LARP_DISPLAY_MODE", "windowed".to_owned()),
        Some("fullscreen") => push("LARP_DISPLAY_MODE", "fullscreen".to_owned()),
        Some("borderless") | None => push("LARP_DISPLAY_MODE", "borderless".to_owned()),
        Some(_) => {}
    }
    let frame_rate = doc.get_i64("display", "frame_rate").unwrap_or(0);
    if let Some(fp) = doc.get_str("display", "frame_pacing") {
        let auto_vrr = fp.trim().eq_ignore_ascii_case("auto_vrr");
        plan.auto_vrr = auto_vrr;
        if auto_vrr && frame_rate <= 0 {
            push("LARP_FRAME_PACING", "auto".to_owned());
        }
    }
    if let Some(vsync) = doc.get_bool("display", "vsync") {
        push("LARP_VSYNC", if vsync { "1" } else { "0" }.to_owned());
    }
    if let Some(sync_interval) =
        forced_sync_interval(doc.get("display", "sync_interval").or_else(|| doc.get("graphics.game", "sync_interval")))
    {
        push("LARP_SYNC_INTERVAL", sync_interval.to_string());
    }
    if let Some(no_tear) = doc.get_bool("display", "no_tearing") {
        if no_tear {
            push("LARP_NO_TEARING", "1".to_owned());
        }
    }
    let hdr_on = doc.get_bool("display", "hdr").unwrap_or(false);
    if !bench && hdr_on {
        push("LARP_HDR", "1".to_owned());
    }
    if let Some(hdr_auto) = doc.get_bool("display", "hdr_auto") {
        push("LARP_HDR_AUTO", if hdr_auto { "1" } else { "0" }.to_owned());
    }
    if let Some(tm) = doc.get_str("display", "hdr_tonemap") {
        let t = tm.trim().to_ascii_lowercase();
        if !t.is_empty() {
            push("LARP_HDR_TONEMAP", t);
        }
    }
    if let Some(pw) = doc.get_i64("display", "hdr_paper_white") {
        if (80..=500).contains(&pw) {
            push("LARP_HDR_PAPER_WHITE", pw.to_string());
            push("LARP_HDR_GAME_NITS", pw.to_string());
        }
    }
    if let Some(peak) = doc.get_i64("display", "hdr_peak_nits") {
        if peak > 0 {
            push("LARP_HDR_MAX_NITS", peak.to_string());
            push("LARP_HDR_PEAK_NITS", peak.to_string());
        }
    }
    if let Some(brightness) = doc.get_f64("display", "hdr_brightness").and_then(hdr_brightness_choice) {
        push("LARP_HDR_BRIGHTNESS", brightness);
    }
    if let Some(bg_fps) = doc.get_i64("display", "background_fps").filter(|fps| *fps >= 0) {
        push(larp_gpu::frame::UNFOCUSED_FPS_VAR, bg_fps.to_string());
    }
    if let Some(stretch) = doc.get_bool("display", "stretch") {
        if stretch {
            push("LARP_STRETCH", "1".to_owned());
        }
    }

    // Publish renderer choices before any adapter, interposer or presenter can
    // snapshot startup state. The settings manager reads the same normalized
    // choices later and owns edits to them for the rest of the session.
    if !bench {
        for (key, value) in read_game_settings(doc) {
            let Some(def) = super::SETTINGS.iter().find(|def| def.key == key) else { continue };
            if matches!(def.target, super::Target::FrameGeneration | super::Target::FrameGenerator
                | super::Target::Upscaler | super::Target::UpscalerScale | super::Target::RrScale
                | super::Target::RrPreset | super::Target::Reflex | super::Target::Sharpening)
                && let Some(var) = def.env
                && super::env_value(def, &value).is_some()
            {
                push(var, value);
            }
        }
    }

    let frame_generator = doc
        .get_str("graphics", "frame_generator")
        .unwrap_or_else(|| "dlss".to_owned())
        .trim()
        .to_ascii_lowercase();
    let frame_warp_on = doc
        .get_str("graphics", "frame_warp")
        .and_then(|s| parse_tolerant_bool(&s))
        .unwrap_or(false);
    // Legacy `frame_generator = "skodar"` aliases the unified Streamline DLSS-G backend.
    plan.skodar_at_start = false;

    if !bench {
        if let Some(preset) = doc
            .get_str("graphics", "dlss_preset")
            .as_deref()
            .and_then(dlss_preset_choice)
            .filter(|p| !p.is_empty())
        {
            push("LARP_DLSS_PRESET", preset.to_owned());
        }
        if frame_warp_on {
            push("LARP_FRAME_WARP", "on".to_owned());
        }
        if let Some(rt_ultra) = doc.get_str("graphics", "rt_ultra") {
            let r = rt_ultra.trim().to_ascii_lowercase();
            if matches!(r.as_str(), "auto" | "crisp" | "max" | "raw" | "rr") {
                push("LARP_RT_ULTRA", r);
            }
        }
        let dlss_nr_on = match doc.get("graphics", "dlss_nr") {
            Some(LmbValue::Bool(b)) => *b,
            Some(LmbValue::Int(n)) => *n != 0,
            Some(LmbValue::Str(s)) => parse_tolerant_bool(s).unwrap_or(false),
            _ => false,
        };
        if dlss_nr_on {
            push("LARP_DLSS_NR", "1".to_owned());
            if let Some(b) = doc.get_str("graphics", "dlss_nr_build") {
                let b = b.trim().to_ascii_lowercase();
                if matches!(b.as_str(), "fp8" | "fp16" | "standard") {
                    push("LARP_DLSS_NR_BUILD", b);
                }
            }
            for (key, var) in [
                ("dlss_nr_intensity", "LARP_DLSS_NR_INTENSITY"),
                ("dlss_nr_structure", "LARP_DLSS_NR_STRUCTURE"),
                ("dlss_nr_tone", "LARP_DLSS_NR_TONE"),
                ("dlss_nr_skin", "LARP_DLSS_NR_SKIN"),
            ] {
                if let Some(fraction) = doc.get("graphics", key).and_then(nr_fraction) {
                    push(var, fraction);
                }
            }
        }
    }
    if doc.get_bool("graphics", "frame_warp_with_fg").unwrap_or(false) {
        push("LARP_FRAME_WARP_WITH_FG", "1".to_owned());
    }

    if let Some(camera) = doc.get_str("graphics", "fg_camera") {
        let camera = camera.trim().to_ascii_lowercase();
        match camera.as_str() {
            "projection" => push("LARP_FG_CAMERA", camera),
            "real" | "synced" | "gpu" | "auto" | "default" => push("LARP_FG_CAMERA", "real".to_owned()),
            _ => {}
        }
    }

    let streamline = doc
        .get_str("graphics", "streamline")
        .or_else(|| doc.get_str("graphics", "fg_backend"))
        .unwrap_or_else(|| "auto".to_owned())
        .trim()
        .to_ascii_lowercase();
    if !frame_warp_on {
        match streamline.as_str() {
            "off" | "ngx" | "dlss_ngx" => push("LARP_FG_BACKEND", "ngx".to_owned()),
            "streamline" | "on" | "skodar" | "dlss_streamline" => push("LARP_FG_BACKEND", "streamline".to_owned()),
            // Leave `LARP_FG_BACKEND` unset for `"auto"` so `slfg` keeps `PICKED_BY_DEFAULT = true`
            // (auto-activates Streamline on RTX 40/50 + HAGS, fails soft cleanly on RTX 20/30 / HAGS-off / AMD).
            _ => {}
        }
    }

    let mfg = doc
        .get_str("graphics", "mfg_unlocker")
        .unwrap_or_else(|| "auto".to_owned())
        .trim()
        .to_ascii_lowercase();
    match mfg.as_str() {
        "on" | "1" | "true" => {
            if !frame_warp_on {
                push("LARP_MFG_UNLOCKER", "1".to_owned());
            } else {
                push("LARP_MFG_UNLOCKER", "0".to_owned());
            }
        }
        "off" | "0" | "false" => push("LARP_MFG_UNLOCKER", "0".to_owned()),
        _ => {
            if frame_warp_on {
                push("LARP_MFG_UNLOCKER", "0".to_owned());
            }
        }
    }

    let fg_explicit = doc
        .get_str("graphics", "frame_generation")
        .map(|s| s.trim().to_ascii_lowercase());
    let xess_mult = match fg_explicit.as_deref() {
        Some("off" | "0") => Some("0"),
        Some("2x" | "2") => Some("2"),
        Some("3x" | "3") => Some("3"),
        Some("4x" | "4") => Some("4"),
        Some(other) if other.trim_end_matches('x').parse::<u32>().is_ok_and(|n| n > 4) => Some("4"),
        Some(_) => Some("2"),
        None => None,
    };
    let xess_fg = doc
        .get_str("graphics", "xess_fg")
        .unwrap_or_else(|| "auto".to_owned())
        .trim()
        .to_ascii_lowercase();
    match xess_fg.as_str() {
        "2" | "2x" | "3" | "3x" | "4" | "4x" if !frame_warp_on => {
            let mult = if xess_mult == Some("0") { "0" } else { xess_fg.trim_end_matches('x') };
            push("LARP_XESS_FG", mult.to_owned());
        }
        "on" | "1" | "true" if !frame_warp_on => {
            push("LARP_XESS_FG", xess_mult.unwrap_or("2").to_owned());
        }
        "off" | "0" | "false" => push("LARP_XESS_FG", "0".to_owned()),
        "auto" if frame_generator == "xess" && !frame_warp_on => {
            push("LARP_XESS_FG", xess_mult.unwrap_or("2").to_owned());
        }
        _ => {}
    }

    if let Some(mode) = doc.get_str("graphics", "sharpen_mode").as_deref().and_then(sharpen_mode_choice) {
        push("LARP_SHARPEN_MODE", mode.to_owned());
    }
    if doc.get_bool("graphics", "rt_gi_ultra").unwrap_or(false) {
        push("LARP_RT_GI_ULTRA", "1".to_owned());
    }
    if doc.get_bool("graphics", "standalone_rtao").unwrap_or(false) {
        push("LARP_STANDALONE_RTAO", "1".to_owned());
    }
    if doc.get_bool("graphics", "rt_distant_full").unwrap_or(false) {
        push("LARP_RT_DISTANT_FULL", "1".to_owned());
    }
    if let Some(dof) = doc.get_bool("graphics", "depth_of_field") {
        push("LARP_DOF", if dof { "1" } else { "0" }.to_owned());
    }
    if let Some(vig) = doc.get_bool("graphics", "vignette") {
        push("LARP_VIGNETTE", if vig { "1" } else { "0" }.to_owned());
        if !vig {
            push("LARP_HDR_VIGNETTE", "0".to_owned());
        }
    }
    if let Some(avig) = doc.get_bool("graphics", "aim_vignette") {
        push("LARP_AIM_VIGNETTE", if avig { "1" } else { "0" }.to_owned());
    }
    if doc.get_bool("graphics", "heatwave") == Some(false) {
        plan.heatwave_off = true;
    }
    if doc.get("graphics", "water_disturber_order").and_then(LmbValue::as_bool) == Some(false) {
        push("LARP_WATER_DISTURBER_ORDER", "0".to_owned());
    }
    if doc.get("audio", "legacy_audio_clamp").and_then(LmbValue::as_bool) == Some(true) {
        push("LARP_AUDIO_RING_8", "0".to_owned());
    }
    if let Some(vd) = doc.get_str("graphics", "view_distance") {
        let t = vd.trim();
        if !t.is_empty() {
            push("LARP_LOD_SCALE_DEFAULT", t.to_owned());
        }
    }
    if let Some(movies) = doc.get_str("graphics", "movies") {
        match movies.trim().to_ascii_lowercase().as_str() {
            "intro" => push("LARP_SKIP_INTRO", "1".to_owned()),
            "off" => push("LARP_SKIP_BINK", "all".to_owned()),
            "once" => push("LARP_SKIP_BINK", "1".to_owned()),
            _ => {}
        }
    }
    if let Some(hair) = doc.get_bool("graphics", "hair_tile_shadows") {
        push("LARP_HAIR_TILE_SHADOWS", if hair { "1" } else { "0" }.to_owned());
    }
    if let Some(aniso) = doc.get_bool("graphics", "aniso_16") {
        push("LARP_ANISO_16", if aniso { "1" } else { "0" }.to_owned());
    }
    if let Some(wfix) = doc.get_bool("graphics", "weather_fix") {
        push("LARP_WEATHER_FIX", if wfix { "1" } else { "0" }.to_owned());
    }
    if let Some(rfix) = doc.get_bool("graphics", "rain_fix") {
        push("LARP_RAIN_FIX", if rfix { "1" } else { "0" }.to_owned());
    }
    // Treat saved v0.8.0 half-resolution profiles as default. Users can
    // still force half resolution via [overrides].
    if doc.get_str("graphics", "ui_half").is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0")) {
        push("LARP_UI_HALF", "0".to_owned());
    }
    let low_memory_mode = doc
        .get_str("graphics", "low_memory")
        .map(|v| v.trim().to_ascii_lowercase());
    let low_memory = low_memory_mode.as_deref() == Some("on");
    match low_memory_mode.as_deref() {
        Some("on") => {
            push("LARP_LOW_MEMORY", "1".to_owned());
            for (var, value) in LOW_MEMORY_VARS {
                push(var, value.to_owned());
            }
        }
        Some("off") => {
            push("LARP_LOW_MEMORY", "0".to_owned());
        }
        _ => {}
    }
    let prewarm = doc.get_str("graphics", "prewarm_tier").map(|pt| pt.trim().to_ascii_lowercase());
    match prewarm.as_deref() {
        Some("full" | "smart") | None if low_memory => push("LARP_PREWARM_TIER", "essential".to_owned()),
        Some(tier @ ("full" | "smart" | "essential" | "fast" | "off")) => push("LARP_PREWARM_TIER", tier.to_owned()),
        Some("none") => push("LARP_PREWARM_TIER", "off".to_owned()),
        _ => {}
    }
    if let Some(speed) = doc.get_str("graphics", "compile_speed") {
        if let speed @ ("max" | "high" | "low") = speed.trim().to_ascii_lowercase().as_str() {
            push("LARP_PIPELINE_WORKERS", speed.to_owned());
        }
    }
    if let Some(sr) = doc.get_str("graphics", "shader_replace") {
        match sr.trim().to_ascii_lowercase().as_str() {
            // Enabled uses automatic discovery. A nonzero value names a folder.
            "off" | "0" => push("LARP_SHADER_REPLACE", "0".to_owned()),
            _ => {}
        }
    }
    if let Some(percent) = doc.get_str("graphics", "vram_limit")
        .and_then(|value| value.trim().parse::<u32>().ok())
        .filter(|percent| (50..=95).contains(percent))
    {
        push("LARP_CARD_BUDGET_PERCENT", percent.to_string());
    }
    if let Some(sb) = doc.get_i64("graphics", "stream_budget") {
        if (1..=65536).contains(&sb) {
            plan.stream_budget_mb = Some(sb as u64);
        }
    }
    if let Some(cb) = doc.get_i64("graphics", "card_budget") {
        if (1..=65536).contains(&cb) {
            plan.card_budget_mb = Some(cb as u64);
        }
    }

    if let Some(mi) = doc.get_bool("controls", "mixed_input") {
        push("LARP_MIXED_INPUT", if mi { "1" } else { "0" }.to_owned());
    }
    if let Some(choice) = doc.get_str("controls", "prompts").as_deref().and_then(prompt_choice)
        && !choice.is_empty()
    {
        push("LARP_PROMPTS", choice.to_owned());
    }
    if let Some(enabled) = doc.get_bool("controls", "ds_touchpad_map") {
        push("LARP_DS_TOUCHPAD_MAP", if enabled { "1" } else { "0" }.to_owned());
    }
    if let Some(choice) = doc.get_str("controls", "pad_first_person") {
        push("LARP_PAD_FIRST_PERSON", choice.trim().to_ascii_lowercase());
    }
    if let Some(b) = doc.get_bool("controls", "ds_haptics") {
        push("LARP_DS_HAPTICS", if b { "1" } else { "0" }.to_owned());
    }
    if let Some(choice) = doc.get_str("controls", "ds_ps5_feel") {
        let value = match crate::modules::gameinput::ps5_feel_choice(&choice) {
            "on" => Some("1"),
            "off" => Some("0"),
            _ => None,
        };
        if let Some(value) = value {
            push("LARP_DS_PS5_FEEL", value.to_owned());
        }
    }
    if let Some(g) = doc.get_i64("controls", "ds_haptics_gain").filter(|g| *g != 0) {
        push("LARP_HAPTICS_GAIN_DB", g.to_string());
    }
    if let Some(b) = doc.get_bool("controls", "ds_triggers") {
        push("LARP_DS_TRIGGERS", if b { "1" } else { "0" }.to_owned());
    }
    if let Some(s) = doc.get_i64("controls", "ds_trigger_strength") {
        push("LARP_DS_TRIGGER_STRENGTH", s.clamp(0, 100).to_string());
    }
    if doc.get_bool("controls", "ds_trigger_rumble") == Some(false) {
        push("LARP_DS_TRIGGER_RUMBLE", "0".to_owned());
    }
    if let Some(b) = doc.get_bool("controls", "ds_speaker") {
        push("LARP_DS_SPEAKER", if b { "1" } else { "0" }.to_owned());
    }
    if let Some(g) = doc.get_f64("controls", "ds_speaker_gain") {
        let clamped = g.clamp(-24.0, 24.0);
        if clamped.fract() == 0.0 {
            push("LARP_DS_SPEAKER_GAIN_DB", (clamped as i64).to_string());
        } else {
            push("LARP_DS_SPEAKER_GAIN_DB", format_float(clamped));
        }
    }
    if let Some(b) = doc.get_bool("controls", "ds_police_radio") {
        push("LARP_DS_POLICE_RADIO", if b { "1" } else { "0" }.to_owned());
    }
    if doc.get_bool("controls", "ds_lightbar") == Some(false) {
        push("LARP_DS_LIGHTBAR", "off".to_owned());
    }

    if !bench {
        let menu = read_menu_values(doc);
        if let Some(mode) = menu.get("perf_overlay") {
            push("LARP_PERF_OVERLAY", if mode == "1" { "medium".to_owned() } else { mode.clone() });
        }
        if let Some(chord) = menu.get("overlay_pad_chord") {
            push("LARP_OVERLAY_PAD_CHORD", chord.clone());
        }
    }
    if let Some(b) = doc.get_bool("ui", "hud_specs") {
        if b {
            push("LARP_HUD_SPECS", "1".to_owned());
        }
    }
    if let Some(style) = doc.get_str("ui", "perf_overlay_style").as_deref().and_then(perf_overlay_style_choice) {
        push("LARP_PERF_OVERLAY_STYLE", style.to_owned());
    }
    if let Some(style) = doc.get_str("ui", "overlay_style").as_deref().and_then(overlay_style_choice) {
        push("LARP_OVERLAY_STYLE", style.to_owned());
    }
    if let Some(b) = doc.get_bool("ui", "shader_toast") {
        push("LARP_SHADER_TOAST", if b { "1" } else { "0" }.to_owned());
    }
    if let Some(pc) = doc.get_str("ui", "panel_corner").as_deref().and_then(panel_corner_choice) {
        push("LARP_PANEL_CORNER", pc.to_owned());
    }
    if let Some(op) = doc.get_i64("ui", "panel_opacity") {
        if matches!(op, 0 | 25 | 50 | 75 | 100) {
            push("LARP_PANEL_OPACITY", op.to_string());
        }
    }
    if let Some(sc) = doc.get_i64("ui", "panel_scale") {
        if (50..=150).contains(&sc) {
            push("LARP_PANEL_SCALE", sc.to_string());
        }
    }
    if let Some(col) = doc.get_str("ui", "panel_color") {
        let t = col.trim().to_ascii_lowercase();
        if matches!(
            t.as_str(),
            "graphite" | "navy" | "plum" | "petrol" | "forest" | "wine" | "violet" | "brown" | "midnight"
        ) {
            push("LARP_PANEL_COLOR", t);
        }
    }
    if doc.get_bool("ui", "advisor") == Some(false) {
        push("LARP_NO_ADVISOR", "1".to_owned());
    }
    if doc.get_bool("ui", "boot_hint") == Some(false) {
        push("LARP_OVERLAY_HINT", "0".to_owned());
    }

    plan
}

/// Reads `[controls]` and `[controls.bindings]` from `lmb.toml` as `controls.ini`-style key/value pairs.
pub fn read_controls_entries(doc: &LmbDocument) -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    let mut controls = BTreeMap::new();
    let mut bindings = BTreeMap::new();

    if let Some(b) = doc.get_bool("controls", "kbm_enabled") {
        controls.insert("enabled".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(b) = doc.get_bool("controls", "keyboard_driving") {
        controls.insert("keyboard_driving".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(f) = doc.get_f64("controls", "sensitivity") {
        controls.insert("sensitivity".to_owned(), format_float(f));
    }
    if let Some(b) = doc.get_bool("controls", "invert_y") {
        controls.insert("invert_y".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(b) = doc.get_bool("controls", "wheel_invert") {
        controls.insert("wheel_invert".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(b) = doc.get_bool("controls", "native_aim") {
        controls.insert("native_aim".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(b) = doc.get_bool("controls", "menu_mouse") {
        controls.insert("menu_mouse".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    if let Some(s) = doc.get_str("controls", "preset") {
        let t = s.trim();
        if !t.is_empty() {
            controls.insert("profile".to_owned(), t.to_ascii_lowercase());
        }
    }
    if let Some(s) = doc.get_str("controls", "vehicle_auto_center") {
        let t = s.trim();
        if !t.is_empty() {
            controls.insert("vehicle_auto_center".to_owned(), t.to_ascii_lowercase());
        }
    }
    if let Some(b) = doc.get_bool("controls", "shift_sprint_toggle") {
        controls.insert("shift_sprint_toggle".to_owned(), if b { "1" } else { "0" }.to_owned());
    }
    for (k, v) in doc.section_entries("controls.bindings") {
        if let Some(s) = v.as_str() {
            bindings.insert(k.to_owned(), s);
        }
    }
    (controls, bindings)
}

/// Applies `controls.ini`-style key updates into `[controls]` / `[controls.bindings]` of `lmb.toml`.
pub fn set_control_entry(doc: &mut LmbDocument, key: &str, value: Option<&str>) {
    let k = key.trim();
    match k {
        "enabled" | "kbm_enabled" => {
            doc.set(
                "controls",
                "kbm_enabled",
                LmbValue::Bool(value.and_then(parse_tolerant_bool).unwrap_or(true)),
            );
        }
        "keyboard_driving" => {
            doc.set(
                "controls",
                "keyboard_driving",
                LmbValue::Bool(value.and_then(parse_tolerant_bool).unwrap_or(false)),
            );
        }
        "sensitivity" => {
            if let Some(f) = value.and_then(|v| v.trim().parse::<f64>().ok()).filter(|f| f.is_finite()) {
                doc.set("controls", "sensitivity", LmbValue::Float(f));
            }
        }
        "invert_y" => {
            doc.set(
                "controls",
                "invert_y",
                LmbValue::Bool(value.and_then(parse_tolerant_bool).unwrap_or(false)),
            );
        }
        "wheel_invert" => {
            doc.set(
                "controls",
                "wheel_invert",
                LmbValue::Bool(value.and_then(parse_tolerant_bool).unwrap_or(false)),
            );
        }
        "native_aim" => {
            doc.set(
                "controls",
                "native_aim",
                LmbValue::Bool(value.and_then(parse_tolerant_bool).unwrap_or(true)),
            );
        }
        "menu_mouse" => {
            doc.set(
                "controls",
                "menu_mouse",
                LmbValue::Bool(value.and_then(parse_tolerant_bool).unwrap_or(true)),
            );
        }
        "profile" | "preset" => {
            let v = value.unwrap_or("default").trim().to_ascii_lowercase();
            let normalized = if v == "modern" { "default".to_owned() } else { v };
            doc.set("controls", "preset", LmbValue::Str(normalized));
        }
        "vehicle_auto_center" => {
            if let Some(v) = value {
                doc.set("controls", "vehicle_auto_center", LmbValue::Str(v.trim().to_owned()));
            } else {
                doc.remove("controls", "vehicle_auto_center");
            }
        }
        "shift_sprint_toggle" => {
            doc.set(
                "controls",
                "shift_sprint_toggle",
                LmbValue::Bool(value.and_then(parse_tolerant_bool).unwrap_or(false)),
            );
        }
        _ => match value {
            Some(v) => doc.set("controls.bindings", k, LmbValue::Str(v.to_owned())),
            None => doc.remove("controls.bindings", k),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlss_auto_leaves_startup_unset_and_preset_m_stays_explicit() {
        for (input, saved, env) in [
            ("", "default", None),
            ("default", "default", None),
            ("m", "m", Some("m")),
        ] {
            let mut doc = LmbDocument::new();
            set_menu_value(&mut doc, "dlss_preset", Some(input));
            let doc = LmbDocument::parse(&doc.serialize());
            assert_eq!(doc.get_str("graphics", "dlss_preset").as_deref(), Some(saved));
            assert_eq!(read_menu_values(&doc)["dlss_preset"], saved);
            let plan = build_startup_plan(&doc, false);
            let actual = plan.menu_vars.iter().find(|(key, _)| *key == "LARP_DLSS_PRESET");
            assert_eq!(actual.map(|(_, value)| value.as_str()), env);
        }
    }

    #[test]
    fn native_pc_port_keys_roundtrip_and_reach_startup() {
        let mut doc = LmbDocument::new();
        for (key, value) in [
            ("hdr_brightness", "1.35"),
            ("sharpen_mode", "cas"),
            ("ds_haptics", "0"),
            ("ds_triggers", "0"),
            ("display_mode", "fullscreen"),
            ("pad_first_person", "steam_grip"),
        ] {
            set_menu_value(&mut doc, key, Some(value));
        }
        let doc = LmbDocument::parse(&doc.serialize());
        let menu = read_menu_values(&doc);
        assert_eq!(menu["hdr_brightness"], "1.35");
        assert_eq!(menu["sharpen_mode"], "cas");
        assert_eq!(menu["ds_haptics"], "0");
        assert_eq!(menu["ds_triggers"], "0");
        assert_eq!(menu["display_mode"], "fullscreen");
        let plan = build_startup_plan(&doc, false);
        let vars: BTreeMap<&str, &str> = plan.menu_vars.iter().map(|(k, v)| (*k, v.as_str())).collect();
        assert_eq!(vars.get("LARP_HDR_BRIGHTNESS"), Some(&"1.35"));
        assert_eq!(vars.get("LARP_SHARPEN_MODE"), Some(&"cas"));
        assert_eq!(vars.get("LARP_DS_HAPTICS"), Some(&"0"));
        assert_eq!(vars.get("LARP_DS_TRIGGERS"), Some(&"0"));
        assert_eq!(doc.get_str("controls", "pad_first_person").as_deref(), Some("steam_grip"));
    }

    #[test]
    fn cleared_pc_port_keys_fall_back_to_their_defaults() {
        let mut doc = LmbDocument::new();
        for key in ["hdr_brightness", "sharpen_mode", "display_mode", "pad_first_person", "ds_haptics"] {
            set_menu_value(&mut doc, key, None);
        }
        set_menu_value(&mut doc, "hdr_brightness", Some("9.0"));
        let doc = LmbDocument::parse(&doc.serialize());
        assert_eq!(doc.get_f64("display", "hdr_brightness"), Some(1.0));
        assert_eq!(doc.get_str("graphics", "sharpen_mode").as_deref(), Some("cas"));
        assert_eq!(doc.get_str("display", "window_mode").as_deref(), Some("borderless"));
        assert_eq!(doc.get_str("controls", "pad_first_person").as_deref(), Some("off"));
        assert_eq!(doc.get_bool("controls", "ds_haptics"), Some(true));
        for (raw, expected) in [(0.5, Some("0.50")), (4.0, Some("4.00")), (0.2, None), (f64::NAN, None)] {
            assert_eq!(hdr_brightness_choice(raw).as_deref(), expected);
        }
        for (raw, expected) in [("NIS", Some("nis")), (" fidelityfx ", Some("cas")), ("xess", None)] {
            assert_eq!(sharpen_mode_choice(raw), expected);
        }
    }

    #[test]
    fn parses_bom_comments_windows_paths_and_roundtrips_losslessly() {
        let raw = "\u{FEFF}# Top comment\n\
            [meta]\n\
            schema_version = 1 ; inline semicolon comment\n\
            game_dir = \"D:\\Games\\Title\\Content\" # unescaped Windows backslashes\n\
            cache_dir = 'C:\\Users\\Alice\\AppData\\Local\\larp\\cache-v07'\n\
            setup_done = on\n\
            custom_meta_keep = \"stay\"\n\
            \n\
            [display]\n\
            resolution = 2560x1080\n\
            hdr = true\n\
            hdr_peak_nits = 1200\n\
            \n\
            [addons]\n\
            ultimate_edition = true\n\
            extra_ids = [\"9AAA\", \"9BBB\"]\n\
            \n\
            [user.custom_section]\n\
            mystery_flag = 42\n";

        let doc = LmbDocument::parse(raw);
        assert_eq!(doc.get_i64("meta", "schema_version"), Some(1));
        assert_eq!(doc.get_str("meta", "game_dir").as_deref(), Some(r"D:\Games\Title\Content"));
        assert_eq!(
            doc.get_str("meta", "cache_dir").as_deref(),
            Some(r"C:\Users\Alice\AppData\Local\larp\cache-v07")
        );
        assert_eq!(doc.get_bool("meta", "setup_done"), Some(true));
        assert_eq!(doc.get_str("display", "resolution").as_deref(), Some("2560x1080"));
        assert_eq!(doc.get_i64("display", "hdr_peak_nits"), Some(1200));
        assert_eq!(
            doc.get_array("addons", "extra_ids"),
            Some(vec!["9AAA".to_owned(), "9BBB".to_owned()])
        );
        assert_eq!(doc.get_i64("user.custom_section", "mystery_flag"), Some(42));

        let serialized = doc.serialize();
        assert!(serialized.contains("game_dir = 'D:\\Games\\Title\\Content'"), "{serialized}");
        assert!(serialized.contains("custom_meta_keep = \"stay\""), "{serialized}");
        assert!(serialized.contains("[user.custom_section]\nmystery_flag = 42"), "{serialized}");

        let reparsed = LmbDocument::parse(&serialized);
        assert_eq!(reparsed.get_str("meta", "game_dir"), doc.get_str("meta", "game_dir"));
        assert_eq!(reparsed.get_i64("user.custom_section", "mystery_flag"), Some(42));
        assert_eq!(reparsed.get_str("meta", "custom_meta_keep").as_deref(), Some("stay"));
    }

    #[test]
    fn a_dirty_flush_keeps_what_another_writer_saved_and_writes_only_this_sessions_edits() {
        let dir = std::env::temp_dir().join(format!("larp-lmb-merge-test-{}", TMP_NONCE.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("lmb.toml");
        std::fs::write(&path, "[graphics]\nvignette = true\n").unwrap();
        let writer = AsyncWriter { state: Mutex::new(HashMap::new()), cv: Condvar::new() };
        let mut slot = new_slot(disk_doc(&path).unwrap(), Instant::now());
        slot.doc.set("display", "hdr_peak_nits", LmbValue::Int(900));
        slot.dirty = true;
        slot.generation = 1;
        writer.state.lock().unwrap().insert(path.clone(), slot);
        std::fs::write(&path, "[graphics]\nvignette = false\n[ui]\nhud_specs = true\n").unwrap();

        flush_slot_under_io_lock_with(&writer, &path, write_atomic_bytes).unwrap();

        let disk = LmbDocument::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(disk.get_i64("display", "hdr_peak_nits"), Some(900));
        assert_eq!(disk.get_bool("graphics", "vignette"), Some(false));
        assert_eq!(disk.get_bool("ui", "hud_specs"), Some(true));
        let state = writer.state.lock().unwrap();
        let slot = state.get(&path).unwrap();
        assert!(!slot.dirty);
        assert_eq!(slot.doc.get_bool("graphics", "vignette"), Some(false));
        drop(state);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_atomic_update_over_pending_edits_keeps_what_another_writer_saved() {
        let dir = std::env::temp_dir().join(format!("larp-lmb-merge-test-{}", TMP_NONCE.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("lmb.toml");
        std::fs::write(&path, "[graphics]\nvignette = true\n").unwrap();
        update_async(&path, |doc| doc.set("display", "hdr_peak_nits", LmbValue::Int(900))).unwrap();
        std::fs::write(&path, "[graphics]\nvignette = false\n[ui]\nhud_specs = true\n").unwrap();

        update_atomic(&path, |doc| doc.set("display", "hdr_paper_white_nits", LmbValue::Int(240))).unwrap();

        let disk = LmbDocument::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(disk.get_i64("display", "hdr_peak_nits"), Some(900));
        assert_eq!(disk.get_i64("display", "hdr_paper_white_nits"), Some(240));
        assert_eq!(disk.get_bool("graphics", "vignette"), Some(false));
        assert_eq!(disk.get_bool("ui", "hud_specs"), Some(true));
        flush_lmb_writes_sync().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_writer_coalesces_burst_edits_and_flushes_synchronously_without_loss() {
        let dir = std::env::temp_dir().join(format!(
            "larp-lmb-async-test-{}",
            TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("lmb.toml");
        std::fs::write(&path, "[graphics]
vignette = true
").unwrap();

        let flushes_before = slot_flush_count(&path);
        for i in 0..20i64 {
            update_async(&path, |doc| {
                doc.set("display", "hdr_peak_nits", LmbValue::Int(400 + i * 100));
            })
            .unwrap();
        }
        // In-memory read-after-write immediately reflects the 20th edit before disk flush.
        let mem = LmbDocument::load_file(&path).unwrap();
        assert_eq!(mem.get_i64("display", "hdr_peak_nits"), Some(2300));
        assert_eq!(mem.get_bool("graphics", "vignette"), Some(true));

        // Explicit sync flush writes atomically to disk immediately with zero data loss.
        flush_lmb_writes_sync().unwrap();
        let disk = LmbDocument::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(disk.get_i64("display", "hdr_peak_nits"), Some(2300));
        assert_eq!(disk.get_bool("graphics", "vignette"), Some(true));
        let flushes_after_sync = slot_flush_count(&path);
        assert!(flushes_after_sync >= flushes_before + 1);

        // Background coalescing: 10 rapid edits coalesce into 1 disk write after the 250ms debounce.
        let before_bg = slot_flush_count(&path);
        for i in 0..10i64 {
            update_async(&path, |doc| {
                doc.set("display", "hdr_paper_white_nits", LmbValue::Int(100 + i * 20));
            })
            .unwrap();
        }
        std::thread::sleep(Duration::from_millis(450));
        let disk_bg = LmbDocument::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(disk_bg.get_i64("display", "hdr_paper_white_nits"), Some(280));
        assert_eq!(
            slot_flush_count(&path) - before_bg,
            1,
            "10 rapid writes should coalesce into a single background flush"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_update_preserves_unknowns_and_canonical_game_keys() {
        let dir = std::env::temp_dir().join(format!("larp-lmb-cfg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("lmb.toml");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            "[meta]\nschema_version = 1\n[graphics.game]\nupscaler = \"fsr\"\nshadow_quality = \"high\"\n[custom]\nkeep = \"yes\"\n",
        )
        .unwrap();

        update_atomic(&path, |doc| {
            set_game_setting(doc, "upscaler", "dlss-rr");
            set_game_setting(doc, "resolution", "2560x1080");
            set_menu_value(doc, "dlss_preset", Some("m"));
        })
        .unwrap();

        let reloaded = LmbDocument::load_file(&path).unwrap();
        assert_eq!(reloaded.get_str("graphics", "upscaler").as_deref(), Some("dlss-rr"));
        assert_eq!(reloaded.get("graphics.game", "upscaler"), None, "duplicate cleaned");
        assert_eq!(reloaded.get_str("graphics.game", "shadow_quality").as_deref(), Some("high"));
        assert_eq!(reloaded.get_str("display", "resolution").as_deref(), Some("2560x1080"));
        assert_eq!(reloaded.get_str("graphics", "dlss_preset").as_deref(), Some("m"));
        assert_eq!(reloaded.get_str("custom", "keep").as_deref(), Some("yes"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn startup_plan_turns_the_water_disturber_order_off_only_when_saved_off() {
        for (saved, want) in [
            ("false", Some("0")),
            ("\"off\"", Some("0")),
            ("0", Some("0")),
            ("true", None),
            ("\"on\"", None),
        ] {
            let doc = LmbDocument::parse(&format!("[graphics]\nwater_disturber_order = {saved}\n"));
            let plan = build_startup_plan(&doc, false);
            let got = plan.menu_vars.iter().find(|(k, _)| *k == "LARP_WATER_DISTURBER_ORDER").map(|(_, v)| v.as_str());
            assert_eq!(got, want, "{saved}");
        }
        let plan = build_startup_plan(&LmbDocument::parse(""), false);
        assert!(plan.menu_vars.iter().all(|(k, _)| *k != "LARP_WATER_DISTURBER_ORDER"));
    }

    #[test]
    fn startup_plan_asks_for_the_two_slot_audio_buffer_only_when_the_clamp_is_saved_on() {
        let asked = |text: &str| {
            build_startup_plan(&LmbDocument::parse(text), false)
                .menu_vars
                .iter()
                .find(|(key, _)| *key == "LARP_AUDIO_RING_8")
                .map(|(_, value)| value.clone())
        };
        for saved in ["true", "\"on\"", "1"] {
            assert_eq!(asked(&format!("[audio]\nlegacy_audio_clamp = {saved}\n")).as_deref(), Some("0"), "{saved}");
        }
        for text in ["", "[audio]\n", "[audio]\nlegacy_audio_clamp = false\n", "[audio]\nlegacy_audio_clamp = \"off\"\n"] {
            assert_eq!(asked(text), None, "{text}");
        }
    }

    #[test]
    fn an_audio_ring_variable_outranks_the_saved_clamp() {
        let doc = LmbDocument::parse("[audio]\nlegacy_audio_clamp = true\n");
        let changes = |is_set: bool| {
            build_startup_plan(&doc, false)
                .resolve(|var| is_set && var == "LARP_AUDIO_RING_8")
                .into_iter()
                .filter(|change| matches!(change, StartupEnv::Menu("LARP_AUDIO_RING_8", _)))
                .count()
        };
        assert_eq!((changes(false), changes(true)), (1, 0));
    }

    #[test]
    fn startup_plan_separates_overrides_and_keeps_mfg_off_for_skodar_and_frame_warp() {
        let doc = LmbDocument::parse(
            "[display]\n\
             hdr = true\n\
             hdr_peak_nits = 1400\n\
             vsync = true\n\
             [graphics]\n\
             dlss_preset = \"m\"\n\
             frame_generator = \"skodar\"\n\
             frame_generation = \"4x\"\n\
             streamline = \"auto\"\n\
             mfg_unlocker = \"auto\"\n\
             heatwave = false\n\
             [addons]\n\
             ultimate_edition = true\n\
             addon_content_pack = true\n\
             extra_ids = [\"9EXTRA\"]\n\
             [ui]\n\
             hud_specs = true\n\
             [overrides]\n\
             LARP_CUSTOM_PIN = \"42\"\n\
             LARP_CLEAR_ME = \"\"\n",
        );

        let plan = build_startup_plan(&doc, false);
        assert!(!plan.skodar_at_start, "skodar is retired and aliases unified Streamline");
        assert!(plan.heatwave_off);
        assert_eq!(
            plan.overrides,
            vec![
                ("LARP_CUSTOM_PIN".to_owned(), Some("42".to_owned())),
                ("LARP_CLEAR_ME".to_owned(), None),
            ]
        );
        let menu_map: BTreeMap<&str, &str> = plan
            .menu_vars
            .iter()
            .map(|(k, v)| (*k, v.as_str()))
            .collect();
        assert_eq!(menu_map.get("LARP_DLSS_PRESET"), Some(&"m"));
        assert_eq!(menu_map.get("LARP_MFG_UNLOCKER"), None, "aliased skodar does not conflict with MFG");
        assert_eq!(menu_map.get("LARP_FG_BACKEND"), None, "streamline=auto leaves LARP_FG_BACKEND unset for soft fallback");
        assert_eq!(menu_map.get("LARP_HUD_SPECS"), Some(&"1"));
        assert_eq!(menu_map.get("LARP_HDR"), Some(&"1"));
        assert_eq!(menu_map.get("LARP_HDR_PEAK_NITS"), Some(&"1400"));
        assert!(!menu_map.values().any(|value| value.contains("9EXTRA")), "{menu_map:?}");
    }

    #[test]
    fn the_startup_plan_uses_the_saved_fg_camera_and_honors_overrides() {
        for (saved, camera) in [("projection", "projection"), ("synced", "real"), ("auto", "real"), ("real", "real")] {
            let doc = LmbDocument::parse(&format!("[graphics]\nfg_camera = \"{saved}\"\n"));
            assert!(build_startup_plan(&doc, false).resolve(|_| false)
                .contains(&StartupEnv::Menu("LARP_FG_CAMERA", camera.to_owned())));
        }
        let unset = build_startup_plan(&LmbDocument::parse("[graphics]\n"), false).resolve(|_| false);
        assert!(!unset.iter().any(|change| matches!(change, StartupEnv::Menu("LARP_FG_CAMERA", _))));
        let doc = LmbDocument::parse("[graphics]\nfg_camera = \"synced\"\n[overrides]\nLARP_FG_CAMERA = \"real\"\n");
        let env = build_startup_plan(&doc, false).resolve(|_| false);
        assert!(env.contains(&StartupEnv::Override("LARP_FG_CAMERA".to_owned(), "real".to_owned())));
        assert!(!env.iter().any(|change| matches!(change, StartupEnv::Menu("LARP_FG_CAMERA", _))));
    }

    #[test]
    fn the_startup_plan_takes_the_canonical_fg_backend_names() {
        for (fg_backend, wanted) in [
            ("dlss_ngx", Some("ngx")),
            ("dlss_streamline", Some("streamline")),
            ("ngx", Some("ngx")),
            ("streamline", Some("streamline")),
            ("auto", None),
        ] {
            let doc = LmbDocument::parse(&format!("[graphics]\nfg_backend = \"{fg_backend}\"\n"));
            let plan = build_startup_plan(&doc, false);
            let pushed = plan.menu_vars.iter().find(|(k, _)| *k == "LARP_FG_BACKEND").map(|(_, v)| v.as_str());
            assert_eq!(pushed, wanted, "{fg_backend}");
        }
    }

    fn startup(doc: &str, inherited: &[&str]) -> Vec<StartupEnv> {
        let plan = build_startup_plan(&LmbDocument::parse(doc), false);
        plan.resolve(|var| inherited.iter().any(|v| v.eq_ignore_ascii_case(var)))
    }

    fn set_by(changes: &[StartupEnv], var: &str) -> Option<String> {
        changes.iter().find_map(|change| match change {
            StartupEnv::Override(k, v) if k.eq_ignore_ascii_case(var) => Some(v.clone()),
            StartupEnv::Menu(k, v) if k.eq_ignore_ascii_case(var) => Some(v.clone()),
            _ => None,
        })
    }

    #[test]
    fn numeric_hdr_vignette_survives_unrelated_native_and_f10_writes() {
        let mut doc = LmbDocument::parse("[graphics]\nvignette = true\n[graphics.game]\nhdr_vignette = \"0.50\"\nmotion_blur = \"on\"\n");
        set_menu_value(&mut doc, "sharpen_mode", Some("cas"));
        set_menu_value(&mut doc, "display_mode", Some("fullscreen"));
        set_menu_value(&mut doc, "vignette", Some("1"));
        set_menu_value(&mut doc, "ds_haptics", Some("0"));
        set_game_setting(&mut doc, "upscaler", "dlss");
        set_game_setting(&mut doc, "hdr_peak_nits", "1500");
        set_game_setting(&mut doc, "motion_blur", "off");
        let doc = LmbDocument::parse(&doc.serialize());
        assert_eq!(doc.get_str("graphics.game", "hdr_vignette").as_deref(), Some("0.50"));
        let game: BTreeMap<String, String> = read_game_settings(&doc).into_iter().collect();
        assert_eq!(game.get("hdr_vignette").map(String::as_str), Some("0.50"));
        assert_eq!(game.get("hdr_peak_nits").map(String::as_str), Some("1500"));
    }

    #[test]
    fn a_sparse_file_starts_at_the_registry_upscaler_mode_and_saved_modes_and_overrides_still_win() {
        let mode = |text: &str| read_game_settings(&LmbDocument::parse(text)).into_iter().find(|(k, _)| k == "upscaler_mode").map(|(_, v)| v);
        for sparse in [
            "",
            "[graphics]\nupscaler = \"dlss\"\n",
            "[graphics]\nupscaler_mode = \"\"\n",
            "[graphics]\nupscaler_mode = \"default\"\n",
        ] {
            assert_eq!(mode(sparse).as_deref(), Some("quality"), "{sparse:?}");
            assert_eq!(set_by(&startup(sparse, &[]), "LARP_UPSCALER_SCALE").as_deref(), Some("quality"), "{sparse:?}");
        }
        for (saved, engine) in [("perf", "performance"), ("ultra-quality", "ultra quality"), ("balanced", "balanced")] {
            let text = format!("[graphics]\nupscaler_mode = \"{saved}\"\n");
            assert_eq!(mode(&text).as_deref(), Some(engine), "{saved}");
            assert_eq!(set_by(&startup(&text, &[]), "LARP_UPSCALER_SCALE").as_deref(), Some(engine), "{saved}");
        }
        let pinned = "[overrides]\nLARP_UPSCALER_SCALE = \"performance\"\n";
        assert_eq!(set_by(&startup(pinned, &[]), "LARP_UPSCALER_SCALE").as_deref(), Some("performance"));
    }

    #[test]
    fn first_person_fov_round_trips_through_controls_and_defaults_to_off() {
        let game = |text: &str| -> BTreeMap<String, String> { read_game_settings(&LmbDocument::parse(text)).into_iter().collect() };
        assert_eq!(game("").get("first_person_fov"), None);
        assert_eq!(game("[controls]\nfirst_person_fov = 0\n").get("first_person_fov"), None);
        for degrees in [60, 95, 120] {
            let read = game(&format!("[controls]\nfirst_person_fov = {degrees}\n"));
            assert_eq!(read.get("first_person_fov").map(String::as_str), Some(degrees.to_string().as_str()));
        }
        for invalid in ["59", "121", "-1", "\"wide\"", "true"] {
            assert_eq!(game(&format!("[controls]\nfirst_person_fov = {invalid}\n")).get("first_person_fov"), None, "{invalid}");
        }

        let mut doc = LmbDocument::parse("[graphics.game]\nfirst_person_fov = 80\n");
        set_game_setting(&mut doc, "first_person_fov", "95");
        let doc = LmbDocument::parse(&doc.serialize());
        assert_eq!(doc.get("controls", "first_person_fov"), Some(&LmbValue::Int(95)));
        assert_eq!(doc.get("graphics.game", "first_person_fov"), None);
        assert_eq!(read_game_settings(&doc).into_iter().find(|(k, _)| k == "first_person_fov").map(|(_, v)| v).as_deref(), Some("95"));

        let mut doc = doc;
        set_game_setting(&mut doc, "first_person_fov", "default");
        let doc = LmbDocument::parse(&doc.serialize());
        assert_eq!(doc.get("controls", "first_person_fov"), Some(&LmbValue::Int(0)));
        assert!(read_game_settings(&doc).iter().all(|(k, _)| k != "first_person_fov"));
        assert!(startup("[controls]\nfirst_person_fov = 95\n", &[]).iter().all(|change| !format!("{change:?}").contains("FOV")));
    }

    #[test]
    fn auto_vrr_pacing_never_joins_an_effective_frame_rate() {
        let auto_vrr = "[display]\nframe_pacing = \"auto_vrr\"\nframe_rate = 0\n";
        assert_eq!(set_by(&startup(auto_vrr, &[]), "LARP_FRAME_PACING").as_deref(), Some("auto"));
        assert_eq!(set_by(&startup(auto_vrr, &["LARP_FRAME_RATE"]), "LARP_FRAME_PACING"), None);
        assert!(build_startup_plan(&LmbDocument::parse(auto_vrr), false).auto_vrr);
        let pinned = format!("{auto_vrr}[overrides]\nLARP_FRAME_RATE = \"141\"\nLARP_FRAME_PACING = \"auto\"\n");
        let changes = startup(&pinned, &[]);
        assert_eq!(set_by(&changes, "LARP_FRAME_RATE").as_deref(), Some("141"));
        assert_eq!(set_by(&changes, "LARP_FRAME_PACING"), None);
        let cleared = format!("{auto_vrr}[overrides]\nLARP_FRAME_RATE = \"\"\n");
        assert_eq!(set_by(&startup(&cleared, &["LARP_FRAME_RATE"]), "LARP_FRAME_PACING").as_deref(), Some("auto"));
    }

    #[test]
    fn saved_ui_half_defaults_unless_explicitly_overridden() {
        let graphics = "[graphics]\nui_half = \"half\"\n";
        let saved = startup(graphics, &[]);
        assert_eq!(set_by(&saved, "LARP_UI_HALF"), None);
        let forced = startup(&format!("{graphics}[overrides]\nLARP_UI_HALF = \"1\"\n"), &[]);
        assert_eq!(set_by(&forced, "LARP_UI_HALF").as_deref(), Some("1"));

        let upgraded = LmbDocument::from_file_text(graphics);
        assert_eq!(upgraded.get_str("graphics", "ui_half").as_deref(), Some("default"));
        assert_eq!(set_by(&build_startup_plan(&upgraded, false).resolve(|_| false), "LARP_UI_HALF"), None);
    }

    #[test]
    fn an_empty_override_keeps_its_variable_unset_through_every_startup_export() {
        for key in ["LARP_SHARPEN_MODE", "larp_sharpen_mode"] {
            let changes = startup(&format!("[graphics]\nsharpen_mode = \"cas\"\n[overrides]\n{key} = \"\"\n"), &[]);
            assert_eq!(changes.first(), Some(&StartupEnv::Unset(key.to_owned())));
            assert_eq!(set_by(&changes, "LARP_SHARPEN_MODE"), None);
        }
        let low = "[graphics]\nlow_memory = \"on\"\nheatwave = false\n[overrides]\nLARP_WC_KEEP = \"\"\nLARP_SKIP_PIPELINES = \"\"\n";
        let plan = build_startup_plan(&LmbDocument::parse(low), false);
        assert!(plan.clears("larp_skip_pipelines"));
        assert_eq!(set_by(&plan.resolve(|_| false), "LARP_WC_KEEP"), None);
        assert_eq!(set_by(&plan.resolve(|_| false), "LARP_SHED_DXIL").as_deref(), Some("1"));
    }

    #[test]
    fn dualsense_rows_export_what_the_pad_code_reads() {
        let vars = |doc: &str| startup(&format!("[controls]\n{doc}"), &[]);
        let custom = vars("ds_haptics_gain = -6\nds_trigger_strength = 50\nds_trigger_rumble = false\nds_lightbar = false\n");
        assert_eq!(set_by(&custom, "LARP_HAPTICS_GAIN_DB").as_deref(), Some("-6"));
        assert_eq!(set_by(&custom, "LARP_DS_HAPTICS_GAIN_DB"), None);
        assert_eq!(set_by(&custom, "LARP_DS_TRIGGER_STRENGTH").as_deref(), Some("50"));
        assert_eq!(set_by(&custom, "LARP_DS_TRIGGER_RUMBLE").as_deref(), Some("0"));
        assert_eq!(set_by(&custom, "LARP_DS_LIGHTBAR").as_deref(), Some("off"));
        let defaults = vars("ds_haptics_gain = 0\nds_trigger_strength = 100\nds_trigger_rumble = true\nds_lightbar = true\n");
        assert_eq!(set_by(&defaults, "LARP_HAPTICS_GAIN_DB"), None);
        assert_eq!(set_by(&defaults, "LARP_DS_TRIGGER_RUMBLE"), None);
        assert_eq!(set_by(&defaults, "LARP_DS_LIGHTBAR"), None);
    }

    #[test]
    fn neural_rendering_percentages_reach_the_runtime_as_fractions() {
        let changes = startup(
            "[graphics]\ndlss_nr = true\ndlss_nr_build = \"fp8\"\ndlss_nr_intensity = 100\ndlss_nr_structure = 50\ndlss_nr_tone = 5\ndlss_nr_skin = 0.25\n",
            &[],
        );
        for (var, expected) in [
            ("LARP_DLSS_NR_BUILD", "fp8"),
            ("LARP_DLSS_NR_INTENSITY", "1.00"),
            ("LARP_DLSS_NR_STRUCTURE", "0.50"),
            ("LARP_DLSS_NR_TONE", "0.05"),
            ("LARP_DLSS_NR_SKIN", "0.25"),
        ] {
            assert_eq!(set_by(&changes, var).as_deref(), Some(expected), "{var}");
        }
        for (raw, expected) in [(LmbValue::Int(250), "1.00"), (LmbValue::Str("75".into()), "0.75"), (LmbValue::Float(-3.0), "0.00")] {
            assert_eq!(nr_fraction(&raw).as_deref(), Some(expected));
        }
    }

    #[test]
    fn background_cap_uses_the_frame_clock_variable() {
        let changes = startup("[display]\nbackground_fps = 30\n", &[]);
        assert_eq!(set_by(&changes, "LARP_UNFOCUSED_FPS").as_deref(), Some("30"));
        assert_eq!(set_by(&changes, "LARP_BACKGROUND_FPS"), None);
        assert_eq!(
            larp_gpu::frame::parse_unfocused_fps(set_by(&changes, larp_gpu::frame::UNFOCUSED_FPS_VAR).as_deref()),
            Some(30)
        );
    }

    #[test]
    fn low_memory_applies_the_launcher_bundle_and_prewarm_off_is_kept() {
        let low = startup("[graphics]\nlow_memory = \"on\"\nprewarm_tier = \"full\"\n", &[]);
        for (var, value) in LOW_MEMORY_VARS {
            assert_eq!(set_by(&low, var).as_deref(), Some(value), "{var}");
        }
        assert_eq!(set_by(&low, "LARP_PREWARM_TIER").as_deref(), Some("essential"));
        let auto = startup("[graphics]\nlow_memory = \"auto\"\nprewarm_tier = \"full\"\n", &[]);
        assert_eq!(set_by(&auto, "LARP_SHED_DXIL"), None);
        assert_eq!(set_by(&auto, "LARP_PREWARM_TIER").as_deref(), Some("full"));
        for (tier, expected) in [("off", "off"), ("none", "off"), ("fast", "fast"), ("smart", "essential")] {
            let doc = format!("[graphics]\nlow_memory = \"on\"\nprewarm_tier = \"{tier}\"\n");
            assert_eq!(set_by(&startup(&doc, &[]), "LARP_PREWARM_TIER").as_deref(), Some(expected));
        }
    }

    #[test]
    fn low_memory_reduces_default_prewarm_and_respects_overrides() {
        const PREWARM: &str = "LARP_PREWARM_TIER";
        let low = "[graphics]\nlow_memory = \"on\"\n";
        let loaded = |text| build_startup_plan(&LmbDocument::from_file_text(text), false).resolve(|_| false);

        assert_eq!(set_by(&loaded("[graphics]\n"), PREWARM).as_deref(), Some("smart"));
        assert_eq!(set_by(&loaded(low), PREWARM).as_deref(), Some("essential"));
        assert_eq!(set_by(&startup(low, &[PREWARM]), PREWARM), None);
        let explicit = format!("{low}[overrides]\n{PREWARM} = \"full\"\n");
        assert_eq!(set_by(&loaded(&explicit), PREWARM).as_deref(), Some("full"));
    }

    #[test]
    fn launcher_cache_preferences_load_without_overriding_the_environment() {
        const VAR: &str = "LARP_PIPELINE_WORKERS";
        for (speed, expected) in [("auto", None), ("max", Some("max")), ("high", Some("high")), ("low", Some("low"))] {
            let config = format!("[meta]\nsmart_prewarm_offered = true\n[graphics]\ncompile_speed = '{speed}'\nprewarm_tier = 'smart'\n");
            let doc = LmbDocument::parse(&config);
            assert_eq!(doc.get_bool("meta", "smart_prewarm_offered"), Some(true));
            assert_eq!(set_by(&startup(&config, &[]), VAR).as_deref(), expected);
            assert_eq!(set_by(&startup(&config, &[VAR]), VAR), None);
        }
    }

    #[test]
    fn vram_limit_exports_a_percentage_and_respects_startup_priority() {
        const VAR: &str = "LARP_CARD_BUDGET_PERCENT";
        const CAPPED: &str = "[graphics]\nvram_limit = '80'\n";
        assert_eq!(set_by(&startup(CAPPED, &[]), VAR).as_deref(), Some("80"));
        assert_eq!(set_by(&startup(CAPPED, &[VAR]), VAR), None);

        let overridden = format!("{CAPPED}[overrides]\nlarp_card_budget_percent = '90'\n");
        let changes = startup(&overridden, &[]);
        assert!(changes.contains(&StartupEnv::Override("larp_card_budget_percent".to_owned(), "90".to_owned())));
        assert!(!changes.iter().any(|change| matches!(change, StartupEnv::Menu(VAR, _))));

        let cleared = format!("{CAPPED}[overrides]\n{VAR} = ''\n");
        assert!(startup(&cleared, &[]).contains(&StartupEnv::Unset(VAR.to_owned())));
        assert_eq!(set_by(&startup(&cleared, &[]), VAR), None);
    }

    #[test]
    fn vram_limit_off_or_outside_bounds_does_not_export_a_percentage() {
        for value in ["off", "49", "96"] {
            let text = format!("[graphics]\nvram_limit = '{value}'\n");
            assert_eq!(set_by(&startup(&text, &[]), "LARP_CARD_BUDGET_PERCENT"), None);
        }
    }

    #[test]
    fn a_missing_window_mode_starts_borderless_like_the_launcher() {
        assert_eq!(set_by(&startup("[display]\n", &[]), "LARP_DISPLAY_MODE").as_deref(), Some("borderless"));
        assert_eq!(
            set_by(&startup("[display]\nwindow_mode = \"windowed\"\n", &[]), "LARP_DISPLAY_MODE").as_deref(),
            Some("windowed")
        );
    }

    #[test]
    fn preset_parity_ps5_pro_applies_and_boots_expected_settings() {
        use larp_settings_core::presets::{BUILTIN_PRESETS, apply_preset, detect_active_preset};
        use larp_settings_core::toml::LmbDoc;

        let ps5 = BUILTIN_PRESETS.iter().find(|p| p.name == "ps5_pro").expect("ps5_pro");
        let mut doc = LmbDoc::parse("[graphics]\nlod_scale = \"4\"\n[display]\nframe_rate = 90\n");
        apply_preset(&mut doc, ps5);
        assert_eq!(detect_active_preset(&doc, &*BUILTIN_PRESETS), "ps5_pro");
        assert_eq!(doc.get("graphics", "lod_scale"), None, "quality key cleared by preset");
        assert_eq!(doc.get("display", "frame_rate"), Some(&larp_settings_core::toml::LmbValue::Int(90)), "personal key preserved");

        let loaded = LmbDocument::from_file_text(&doc.to_toml());
        let read: BTreeMap<String, String> = read_game_settings(&loaded).into_iter().collect();
        assert_eq!(read.get("volumetrics_quality").map(String::as_str), Some("high"));

        let launcher = include_str!("../../../../packaging/frontier-launcher/bin/presets/launcher/PS5 Pro.ini");
        let snapshots = [include_str!("preset_parity/launcher_s.txt"), include_str!("preset_parity/launcher_x.txt")];
        assert!(launcher.lines().any(|line| line == "launcher.rt_ultra = crisp"));
        for snapshot in snapshots {
            assert!(snapshot.lines().any(|line| line == "ps5-pro|graphics|rt_ultra|s:crisp"));
        }
        for key in [
            "directional_shadow_quality",
            "local_shadow_quality",
            "ped_max_texture_quality",
            "ped_prop_max_texture_quality",
            "weapon_max_texture_quality",
            "max_tex_upgrades_per_frame",
        ] {
            let value = read.get(key).unwrap_or_else(|| panic!("missing boot value for {key}"));
            let ini_line = format!("{key} = {value}");
            assert!(launcher.lines().any(|line| line == ini_line), "{ini_line}");
            let snapshot_line = format!("ps5-pro|graphics.game|{key}|s:{value}");
            for snapshot in snapshots {
                assert!(snapshot.lines().any(|line| line == snapshot_line), "{snapshot_line}");
            }
        }
    }

    #[test]
    fn boot_hint_and_low_memory_off_emit_expected_startup_vars() {
        let hint_off = startup("[ui]\nboot_hint = false\n", &[]);
        assert_eq!(set_by(&hint_off, "LARP_OVERLAY_HINT").as_deref(), Some("0"));
        let hint_on = startup("[ui]\nboot_hint = true\n", &[]);
        assert_eq!(set_by(&hint_on, "LARP_OVERLAY_HINT"), None);

        let lm_off = startup("[graphics]\nlow_memory = \"off\"\n", &[]);
        assert_eq!(set_by(&lm_off, "LARP_LOW_MEMORY").as_deref(), Some("0"));
        assert_eq!(set_by(&lm_off, "LARP_SHED_DXIL"), None);
        let lm_auto = startup("[graphics]\nlow_memory = \"auto\"\n", &[]);
        assert_eq!(set_by(&lm_auto, "LARP_LOW_MEMORY"), None);
        let lm_on = startup("[graphics]\nlow_memory = \"on\"\n", &[]);
        assert_eq!(set_by(&lm_on, "LARP_LOW_MEMORY").as_deref(), Some("1"));
    }

    #[test]
    fn achievements_section_round_trips_and_clamps_values() {
        use crate::achievements::{AchievementsConfig, ToastPosition, ToastsMode};

        let mut doc = LmbDocument::new();
        assert_eq!(read_achievements_config(&doc), AchievementsConfig::default());

        let custom = AchievementsConfig {
            enabled: true,
            toasts: ToastsMode::On,
            sound: false,
            volume: 85,
            position: ToastPosition::BottomRight,
            hide_secrets: false,
            progress_toasts: true,
        };
        write_achievements_config(&mut doc, &custom);
        let text = doc.serialize();
        assert!(text.contains("[achievements]"));
        let reparsed = LmbDocument::parse(&text);
        assert_eq!(read_achievements_config(&reparsed), custom);

        let noisy = LmbDocument::parse(
            "[achievements]\nenabled = off\ntoasts = off\nsound = 0\nvolume = 250\nposition = bottom_center\nhide_secrets = false\nprogress_toasts = on\n",
        );
        let parsed = read_achievements_config(&noisy);
        assert!(!parsed.enabled);
        assert_eq!(parsed.toasts, ToastsMode::Off);
        assert!(!parsed.sound);
        assert_eq!(parsed.volume, 100);
        assert_eq!(parsed.position, ToastPosition::BottomCenter);
        assert!(!parsed.hide_secrets);
        assert!(parsed.progress_toasts);

        // Unified toast aliases + case-insensitive section/key matching.
        for (raw, expected) in [
            ("auto", ToastsMode::Auto),
            ("AUTO", ToastsMode::Auto),
            ("on", ToastsMode::On),
            ("always", ToastsMode::On),
            ("ALWAYS", ToastsMode::On),
            ("yes", ToastsMode::On),
            ("force", ToastsMode::On),
            ("true", ToastsMode::On),
            ("1", ToastsMode::On),
            ("off", ToastsMode::Off),
            ("never", ToastsMode::Off),
            ("NEVER", ToastsMode::Off),
            ("no", ToastsMode::Off),
            ("false", ToastsMode::Off),
            ("0", ToastsMode::Off),
        ] {
            let alias_doc = LmbDocument::parse(&format!("[Achievements]\nTOASTS = \"{raw}\"\n"));
            assert_eq!(read_achievements_config(&alias_doc).toasts, expected, "alias {raw}");
        }
    }

    #[test]
    fn async_writer_backs_off_on_persistent_error_and_recovers_on_success() {
        // Production backoff schedule doubles from 2s up to 30s.
        assert_eq!(
            error_backoff_delay(1, ASYNC_ERROR_BACKOFF_INITIAL, ASYNC_ERROR_BACKOFF_MAX),
            Duration::from_secs(2)
        );
        assert_eq!(
            error_backoff_delay(2, ASYNC_ERROR_BACKOFF_INITIAL, ASYNC_ERROR_BACKOFF_MAX),
            Duration::from_secs(4)
        );
        assert_eq!(
            error_backoff_delay(3, ASYNC_ERROR_BACKOFF_INITIAL, ASYNC_ERROR_BACKOFF_MAX),
            Duration::from_secs(8)
        );
        assert_eq!(
            error_backoff_delay(4, ASYNC_ERROR_BACKOFF_INITIAL, ASYNC_ERROR_BACKOFF_MAX),
            Duration::from_secs(16)
        );
        assert_eq!(
            error_backoff_delay(5, ASYNC_ERROR_BACKOFF_INITIAL, ASYNC_ERROR_BACKOFF_MAX),
            Duration::from_secs(30)
        );
        assert_eq!(
            error_backoff_delay(9, ASYNC_ERROR_BACKOFF_INITIAL, ASYNC_ERROR_BACKOFF_MAX),
            Duration::from_secs(30)
        );

        let writer = Arc::new(AsyncWriter {
            state: Mutex::new(HashMap::new()),
            cv: Condvar::new(),
        });
        let path = PathBuf::from("mock-readonly-lmb.toml");
        {
            let mut guard = writer.state.lock().unwrap();
            let mut doc = LmbDocument::new();
            doc.set("graphics", "vignette", LmbValue::Bool(false));
            guard.insert(
                path.clone(),
                AsyncSlot {
                    base: LmbDocument::new(),
                    doc,
                    dirty: true,
                    generation: 1,
                    flushed_generation: 0,
                    flush_count: 0,
                    deadline: Instant::now(),
                    consecutive_errors: 0,
                    backoff_until: None,
                },
            );
        }

        let stop = Arc::new(AtomicBool::new(false));
        let allow_success = Arc::new(AtomicBool::new(false));
        let attempts = Arc::new(AtomicU64::new(0));
        let warns = Arc::new(AtomicU64::new(0));

        let bg_writer = Arc::clone(&writer);
        let bg_stop = Arc::clone(&stop);
        let bg_allow = Arc::clone(&allow_success);
        let bg_attempts = Arc::clone(&attempts);
        let bg_warns = Arc::clone(&warns);
        let handle = std::thread::spawn(move || {
            async_writer_loop_with(
                &bg_writer,
                Some(&bg_stop),
                Duration::from_millis(60),
                Duration::from_millis(240),
                move |_p, _bytes| {
                    bg_attempts.fetch_add(1, Ordering::Relaxed);
                    if bg_allow.load(Ordering::Acquire) {
                        Ok(())
                    } else {
                        Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "simulated read-only lmb.toml",
                        ))
                    }
                },
                move |_p, _failures, _backoff, _err| {
                    bg_warns.fetch_add(1, Ordering::Relaxed);
                },
            );
        });

        // Over ~220ms with 60ms -> 120ms -> 240ms backoff, persistent failure must only
        // attempt ~2-3 times (never hot-spin hundreds/thousands of times).
        std::thread::sleep(Duration::from_millis(220));
        let count_during_failure = attempts.load(Ordering::Relaxed);
        let warns_during_failure = warns.load(Ordering::Relaxed);
        assert!(
            (1..=4).contains(&count_during_failure),
            "expected exponential backoff (1..=4 attempts), got {count_during_failure}"
        );
        assert!(
            (1..=count_during_failure).contains(&warns_during_failure),
            "expected warnings on first failure and post-backoff only, got {warns_during_failure}"
        );
        // Slot stays dirty so a final sync flush on exit can still make one last attempt.
        {
            let guard = writer.state.lock().unwrap();
            let slot = guard.get(&path).unwrap();
            assert!(slot.dirty);
            assert!(slot.consecutive_errors >= 1);
            assert!(slot.deadline > Instant::now());
        }

        // Flip to writable and verify explicit sync flush clears dirty & resets error backoff.
        allow_success.store(true, Ordering::Release);
        flush_slot_under_io_lock_with(&writer, &path, |_p, _bytes| Ok(())).unwrap();
        {
            let guard = writer.state.lock().unwrap();
            let slot = guard.get(&path).unwrap();
            assert!(!slot.dirty);
            assert_eq!(slot.consecutive_errors, 0);
            assert!(slot.backoff_until.is_none());
        }

        stop.store(true, Ordering::Release);
        writer.cv.notify_all();
        handle.join().unwrap();
    }

    fn canonical_test_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "larp-lmb-canonical-{name}-{}-{}",
            std::process::id(),
            TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("lmb.toml")
    }

    #[test]
    fn a_canonical_upscaler_and_ray_reconstruction_edit_is_written_as_given() {
        let path = canonical_test_path("rr");
        std::fs::write(&path, "[graphics]\nupscaler = \"fsr\"\nray_reconstruction = false\n").unwrap();
        update_canonical_atomic(&path, |doc| {
            doc.set("graphics", "upscaler", "dlss");
            doc.set("graphics", "ray_reconstruction", larp_settings_core::toml::LmbValue::Bool(true));
        })
        .unwrap();
        let saved = larp_settings_core::toml::LmbDoc::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(saved.get("graphics", "upscaler").and_then(|v| v.as_str()), Some("dlss"));
        assert_eq!(saved.get("graphics", "ray_reconstruction").and_then(|v| v.as_bool()), Some(true));
        let snapshot = canonical_snapshot(&path).unwrap();
        assert_eq!(snapshot.get("graphics", "ray_reconstruction").and_then(|v| v.as_bool()), Some(true));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_canonical_fg_backend_survives_a_later_legacy_frame_generation_edit() {
        let path = canonical_test_path("fg");
        std::fs::write(&path, "[graphics]\nfg_backend = \"auto\"\n").unwrap();
        update_canonical_atomic(&path, |doc| doc.set("graphics", "fg_backend", "dlss_ngx")).unwrap();
        update_atomic(&path, |doc| set_game_setting(doc, "frame_generation", "3x")).unwrap();
        let saved = larp_settings_core::toml::LmbDoc::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(saved.get("graphics", "fg_backend").and_then(|v| v.as_str()), Some("dlss_ngx"));
        assert_eq!(canonical_snapshot(&path).unwrap(), saved);
        assert!(canonical_snapshot(&path.with_file_name("missing.toml")).unwrap().get("graphics", "fg_backend").is_none());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_canonical_edit_keeps_every_other_key_overrides_and_raw_block_entries() {
        use larp_settings_core::toml::{LmbDoc, LmbValue as Core};
        let seed = "[meta]\nprofile = \"custom\"\n\n[display]\nhdr_peak_nits = 1500\n\n[graphics]\nupscaler = \"dlss\"\nray_reconstruction = true\nfg_backend = \"dlss_ngx\"\nfg_multiplier = \"3x\"\nlatency_mode = \"frame_warp\"\nview_distance = 1.25\ntree_tessellation = true\nsharpening = 0.4\n\n[raw_block]\nmirror_quality = \"high\"\n\n[overrides]\nLARP_TEST_OVERRIDE = \"1\"\n";
        let path = canonical_test_path("lossless");
        std::fs::write(&path, seed).unwrap();
        update_canonical_atomic(&path, |doc| doc.set("graphics", "texture_detail", "1 level down")).unwrap();
        let mut expected = LmbDoc::parse(seed);
        expected.set("graphics", "texture_detail", Core::Str("1 level down".to_owned()));
        let saved = LmbDoc::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(saved, expected);
        update_canonical_atomic(&path, |doc| doc.set("raw_block", "particle_quality", "low")).unwrap();
        expected.set("raw_block", "particle_quality", Core::Str("low".to_owned()));
        assert_eq!(LmbDoc::parse(&std::fs::read_to_string(&path).unwrap()), expected);
        assert_eq!(canonical_snapshot(&path).unwrap(), expected);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn update_atomic_preserves_concurrent_async_update_during_fsync_window() {
        let dir = std::env::temp_dir().join(format!(
            "larp-lmb-atomic-race-test-{}",
            TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("lmb.toml");
        std::fs::write(&path, "[graphics]\nvignette = true\n").unwrap();

        // Prime the async slot for this path and flush it clean first.
        update_async(&path, |doc| {
            doc.set("graphics", "vignette", LmbValue::Bool(true));
        })
        .unwrap();
        flush_lmb_writes_sync().unwrap();

        // Run update_atomic_with and inject a concurrent update_async right inside the
        // fsync window (while writer.state is unlocked and generation can advance).
        let path_for_async = path.clone();
        update_atomic_with(
            &path,
            |doc| {
                doc.set("controls", "mouse_sens", LmbValue::Int(42));
            },
            |p, bytes| {
                write_atomic_bytes(p, bytes)?;
                update_async(&path_for_async, |doc| {
                    doc.set("display", "hdr_peak_nits", LmbValue::Int(1400));
                })?;
                Ok(())
            },
        )
        .unwrap();

        // Because slot.generation advanced during fsync, dirty must stay true!
        assert!(
            async_dirty_doc(&path).is_some(),
            "dirty flag must stay set when update_async advanced generation during fsync"
        );

        // Flushing now must preserve BOTH the atomic edit and the concurrent async edit.
        flush_lmb_writes_sync().unwrap();
        let on_disk = LmbDocument::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(on_disk.get_i64("controls", "mouse_sens"), Some(42));
        assert_eq!(on_disk.get_i64("display", "hdr_peak_nits"), Some(1400));
        assert_eq!(on_disk.get_bool("graphics", "vignette"), Some(true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn aim_vignette_round_trips_and_leaves_var_unset_when_absent_so_vignette_off_disables_it() {
        let mut doc = LmbDocument::new();
        set_menu_value(&mut doc, "vignette", Some("1"));
        set_menu_value(&mut doc, "aim_vignette", Some("0"));
        let reparsed = LmbDocument::parse(&doc.serialize());
        assert_eq!(reparsed.get_bool("graphics", "vignette"), Some(true));
        assert_eq!(reparsed.get_bool("graphics", "aim_vignette"), Some(false));
        let menu = read_menu_values(&reparsed);
        assert_eq!(menu.get("vignette").map(String::as_str), Some("1"));
        assert_eq!(menu.get("aim_vignette").map(String::as_str), Some("0"));
        let plan = build_startup_plan(&reparsed, false);
        assert!(plan.menu_vars.contains(&("LARP_VIGNETTE", "1".to_owned())));
        assert!(plan.menu_vars.contains(&("LARP_AIM_VIGNETTE", "0".to_owned())));

        // When only `[graphics] vignette = false` is written (launcher default when turning
        // Dark Edges off), `LARP_AIM_VIGNETTE` is omitted so `LARP_VIGNETTE=0` also disables
        // AimVignette unless the user explicitly overrides `LARP_AIM_VIGNETTE=1`.
        let only_vig_off = LmbDocument::parse("[graphics]\nvignette = false\n");
        let plan_off = build_startup_plan(&only_vig_off, false);
        assert!(plan_off.menu_vars.contains(&("LARP_VIGNETTE", "0".to_owned())));
        assert!(!plan_off.menu_vars.iter().any(|(k, _)| *k == "LARP_AIM_VIGNETTE"));

        // Explicit `[graphics] aim_vignette = true` emits `LARP_AIM_VIGNETTE=1`.
        set_menu_value(&mut doc, "vignette", Some("0"));
        set_menu_value(&mut doc, "aim_vignette", None);
        let toggled = LmbDocument::parse(&doc.serialize());
        assert_eq!(toggled.get_bool("graphics", "vignette"), Some(false));
        assert_eq!(toggled.get_bool("graphics", "aim_vignette"), Some(true));
        let plan_explicit = build_startup_plan(&toggled, false);
        assert!(plan_explicit.menu_vars.contains(&("LARP_VIGNETTE", "0".to_owned())));
        assert!(plan_explicit.menu_vars.contains(&("LARP_AIM_VIGNETTE", "1".to_owned())));
    }

    #[test]
    fn perf_overlay_aliases_map_detailed_detail_full_and_compact_consistently() {
        for raw in ["expanded", "medium", "detail", "detailed", "full", "1", " Detailed "] {
            assert_eq!(hud_mode(raw), Some("expanded"), "{raw:?}");
            let doc = LmbDocument::parse(&format!("[ui]\nperf_overlay = \"{raw}\"\n"));
            let menu = read_menu_values(&doc);
            assert_eq!(menu.get("overlay_hud").map(String::as_str), Some("expanded"), "{raw:?}");
            assert_eq!(menu.get("perf_overlay").map(String::as_str), Some("1"), "{raw:?}");
        }
        for raw in ["compact", "mini", "small"] {
            assert_eq!(hud_mode(raw), Some("compact"), "{raw:?}");
        }
        for raw in ["off", "0"] {
            assert_eq!(hud_mode(raw), Some("off"), "{raw:?}");
        }
    }

    #[test]
    fn xess_fg_emits_multiplier_two_to_four_and_respects_frame_generation_off() {
        let xess_var = |toml: &str| {
            let doc = LmbDocument::parse(toml);
            let plan = build_startup_plan(&doc, false);
            plan.menu_vars
                .iter()
                .rev()
                .find(|(k, _)| *k == "LARP_XESS_FG")
                .map(|(_, v)| v.clone())
        };
        assert_eq!(
            xess_var("[graphics]\nframe_generator = \"xess\"\nframe_generation = \"2x\"\n"),
            Some("2".to_owned())
        );
        assert_eq!(
            xess_var("[graphics]\nframe_generator = \"xess\"\nframe_generation = \"3x\"\n"),
            Some("3".to_owned())
        );
        assert_eq!(
            xess_var("[graphics]\nframe_generator = \"xess\"\nframe_generation = \"4x\"\n"),
            Some("4".to_owned())
        );
        assert_eq!(
            xess_var("[graphics]\nframe_generator = \"xess\"\nframe_generation = \"off\"\n"),
            Some("0".to_owned())
        );
        assert_eq!(
            xess_var("[graphics]\nframe_generator = \"xess\"\n"),
            Some("2".to_owned())
        );
        assert_eq!(
            xess_var("[graphics]\nxess_fg = \"on\"\nframe_generation = \"3x\"\n"),
            Some("3".to_owned())
        );
        assert_eq!(
            xess_var("[graphics]\nxess_fg = \"on\"\n"),
            Some("2".to_owned())
        );
        assert_eq!(
            xess_var("[graphics]\nxess_fg = \"on\"\nframe_generation = \"off\"\n"),
            Some("0".to_owned())
        );
        assert_eq!(
            xess_var("[graphics]\nxess_fg = \"off\"\nframe_generation = \"4x\"\n"),
            Some("0".to_owned())
        );
    }

    #[test]
    fn sync_interval_reads_display_or_game_table_and_clamps_to_dxgi_range() {
        let sync_var = |toml: &str| {
            let doc = LmbDocument::parse(toml);
            let plan = build_startup_plan(&doc, false);
            plan.menu_vars
                .iter()
                .rev()
                .find(|(k, _)| *k == "LARP_SYNC_INTERVAL")
                .map(|(_, v)| v.clone())
        };
        assert_eq!(sync_var("[display]\nsync_interval = 2\n"), Some("2".to_owned()));
        assert_eq!(sync_var("[display]\nsync_interval = \"2\"\n"), Some("2".to_owned()));
        assert_eq!(sync_var("[display]\nsync_interval = 0\n"), None);
        assert_eq!(sync_var("[display]\nsync_interval = 9\n"), Some("4".to_owned()));
        assert_eq!(sync_var("[display]\nsync_interval = \"auto\"\n"), None);
        assert_eq!(sync_var("[display]\nsync_interval = -1\n"), None);
        assert_eq!(sync_var("[graphics.game]\nsync_interval = \"2\"\n"), Some("2".to_owned()));
        assert_eq!(
            sync_var("[display]\nsync_interval = 3\n[graphics.game]\nsync_interval = \"2\"\n"),
            Some("3".to_owned())
        );
    }

    fn presented(toml: &str) -> (Option<String>, Option<String>) {
        let changes = build_startup_plan(&LmbDocument::parse(toml), false).resolve(|_| false);
        let var = |name: &str| {
            changes.iter().find_map(|change| match change {
                StartupEnv::Menu(var, value) if *var == name => Some(value.clone()),
                StartupEnv::Override(var, value) if var == name => Some(value.clone()),
                _ => None,
            })
        };
        (var("LARP_VSYNC"), var("LARP_SYNC_INTERVAL"))
    }

    #[test]
    fn vsync_on_stays_on_when_the_saved_sync_interval_is_unset_zero_or_auto() {
        let text = |value: &str| Some(value.to_owned());
        for sync in ["", "sync_interval = 0\n", "sync_interval = \"0\"\n", "sync_interval = \"auto\"\n", "sync_interval = \"\"\n"] {
            assert_eq!(presented(&format!("[display]\nvsync = true\n{sync}")), (text("1"), None), "{sync:?}");
            assert_eq!(presented(&format!("[display]\nvsync = false\n{sync}")), (text("0"), None), "{sync:?}");
            assert_eq!(presented(&format!("[display]\nvsync = true\n[graphics.game]\n{sync}")), (text("1"), None), "{sync:?}");
        }
    }

    #[test]
    fn a_saved_sync_interval_of_one_or_more_and_an_explicit_override_still_reach_the_runtime() {
        let text = |value: &str| Some(value.to_owned());
        assert_eq!(presented("[display]\nvsync = true\nsync_interval = 2\n"), (text("1"), text("2")));
        assert_eq!(presented("[display]\nvsync = false\nsync_interval = 2\n"), (text("0"), text("2")));
        assert_eq!(presented("[display]\nvsync = true\nsync_interval = 1\n"), (text("1"), text("1")));
        assert_eq!(
            presented("[display]\nvsync = true\nsync_interval = 0\n[overrides]\nLARP_SYNC_INTERVAL = \"0\"\n"),
            (text("1"), text("0"))
        );
    }

    #[test]
    fn overrides_reach_the_runtime_verbatim_after_a_canonical_rewrite_and_the_boot_migration() {
        let seed = "[graphics]\nvignette = true\n\n[overrides]\nLARP_RESIDENCY_PRIORITY = 1\nLARP_WEATHER = \"varied\"\nLARP_WEATHER_VARIANCE = 0.5\nLARP_TEXTURE_BIAS = \"nyquist\"\n";
        let path = canonical_test_path("overrides-pass");
        std::fs::write(&path, seed).unwrap();
        update_canonical_atomic(&path, |doc| doc.set("graphics", "vignette", larp_settings_core::toml::LmbValue::Bool(false))).unwrap();
        super::super::boot::migrate_file(&path).unwrap();
        let doc = LmbDocument::load_file(&path).unwrap();
        let overrides: BTreeMap<String, String> = build_startup_plan(&doc, false)
            .resolve(|_| false)
            .into_iter()
            .filter_map(|change| match change {
                StartupEnv::Override(var, value) => Some((var, value)),
                _ => None,
            })
            .collect();
        let want: BTreeMap<String, String> = [
            ("LARP_RESIDENCY_PRIORITY", "1"),
            ("LARP_TEXTURE_BIAS", "nyquist"),
            ("LARP_WEATHER", "varied"),
            ("LARP_WEATHER_VARIANCE", "0.50"),
        ]
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
        assert_eq!(overrides, want);
        assert_eq!(doc.get_bool("graphics", "vignette"), Some(false));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn an_unlimited_frame_rate_survives_saving_other_f10_rows_and_saves_as_zero() {
        let path = canonical_test_path("unlimited-fps");
        std::fs::write(&path, "[display]\nframe_rate = 0\nvsync = true\n\n[graphics]\nupscaler_mode = \"perf\"\n").unwrap();
        update_atomic(&path, |doc| {
            set_game_setting(doc, "upscaler_mode", "quality");
            set_game_setting(doc, "frame_generation", "4x");
            set_menu_value(doc, "prompts", Some("steam"));
        })
        .unwrap();
        let saved = LmbDocument::load_file(&path).unwrap();
        assert_eq!(saved.get_i64("display", "frame_rate"), Some(0));
        let shown: BTreeMap<String, String> = read_game_settings(&saved).into_iter().collect();
        assert_eq!(shown.get("frame_rate").map(String::as_str), Some("unlimited"));
        update_atomic(&path, |doc| set_game_setting(doc, "frame_rate", "60")).unwrap();
        update_atomic(&path, |doc| set_game_setting(doc, "frame_rate", "unlimited")).unwrap();
        assert_eq!(LmbDocument::load_file(&path).unwrap().get_i64("display", "frame_rate"), Some(0));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn dlss_nr_accepts_bool_int_and_string_switches() {
        for toml in [
            "[graphics]\ndlss_nr = true\n",
            "[graphics]\ndlss_nr = \"true\"\n",
            "[graphics]\ndlss_nr = \"on\"\n",
            "[graphics]\ndlss_nr = \"1\"\n",
            "[graphics]\ndlss_nr = 1\n",
        ] {
            let doc = LmbDocument::parse(toml);
            let plan = build_startup_plan(&doc, false);
            assert!(
                plan.menu_vars.iter().any(|(k, v)| *k == "LARP_DLSS_NR" && v == "1"),
                "expected LARP_DLSS_NR=1 for {toml:?}"
            );
        }
    }

    #[test]
    fn perf_overlay_style_corner_and_shader_toast_round_trip() {
        let var_of = |toml: &str, name: &str| {
            let doc = LmbDocument::parse(toml);
            let plan = build_startup_plan(&doc, false);
            plan.menu_vars
                .iter()
                .rev()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.clone())
        };
        assert_eq!(
            var_of("[ui]\nperf_overlay_style = \"v063\"\n", "LARP_PERF_OVERLAY_STYLE"),
            Some("classic".to_owned())
        );
        assert_eq!(
            var_of("[ui]\nperf_overlay_style = \"legacy\"\n", "LARP_PERF_OVERLAY_STYLE"),
            Some("classic".to_owned())
        );
        assert_eq!(
            var_of("[ui]\nperf_overlay_style = \"modern\"\n", "LARP_PERF_OVERLAY_STYLE"),
            Some("modern".to_owned())
        );
        assert_eq!(
            var_of("[ui]\npanel_corner = \"top_center\"\n", "LARP_PANEL_CORNER"),
            Some("top-center".to_owned())
        );
        assert_eq!(
            var_of("[ui]\npanel_corner = \"top-left\"\n", "LARP_PANEL_CORNER"),
            Some("top-left".to_owned())
        );
        assert_eq!(
            var_of("[ui]\nshader_toast = false\n", "LARP_SHADER_TOAST"),
            Some("0".to_owned())
        );
        assert_eq!(
            var_of("[ui]\nshader_toast = true\n", "LARP_SHADER_TOAST"),
            Some("1".to_owned())
        );
        let mut doc = LmbDocument::parse("");
        set_menu_value(&mut doc, "perf_overlay_style", Some("classic"));
        set_menu_value(&mut doc, "panel_corner", Some("top-center"));
        set_menu_value(&mut doc, "shader_toast", Some("0"));
        let vals = read_menu_values(&doc);
        assert_eq!(vals.get("perf_overlay_style").map(String::as_str), Some("classic"));
        assert_eq!(vals.get("panel_corner").map(String::as_str), Some("top-center"));
        assert_eq!(vals.get("shader_toast").map(String::as_str), Some("0"));
    }

    #[test]
    fn f10_menu_style_round_trips_and_exports_its_variable() {
        let var_of = |toml: &str| {
            let doc = LmbDocument::parse(toml);
            build_startup_plan(&doc, false)
                .menu_vars
                .iter()
                .rev()
                .find(|(k, _)| *k == "LARP_OVERLAY_STYLE")
                .map(|(_, v)| v.clone())
        };
        for (raw, want) in [
            ("classic", "classic"),
            ("Legacy", "classic"),
            ("og", "classic"),
            ("v0.6.3", "classic"),
            ("full", "classic"),
            ("modern", "modern"),
            ("quick", "modern"),
        ] {
            assert_eq!(var_of(&format!("[ui]\noverlay_style = \"{raw}\"\n")).as_deref(), Some(want), "{raw}");
        }
        assert_eq!(var_of("[ui]\noverlay_style = \"sideways\"\n"), None);
        assert_eq!(var_of(""), None);

        let mut doc = LmbDocument::parse("");
        set_menu_value(&mut doc, "overlay_style", Some("og"));
        assert_eq!(doc.get_str("ui", "overlay_style").as_deref(), Some("classic"));
        assert_eq!(read_menu_values(&doc).get("overlay_style").map(String::as_str), Some("classic"));
        set_menu_value(&mut doc, "overlay_style", Some("modern"));
        assert_eq!(doc.get_str("ui", "overlay_style").as_deref(), Some("modern"));
        set_menu_value(&mut doc, "overlay_style", None);
        assert_eq!(doc.get_str("ui", "overlay_style").as_deref(), Some("modern"));
    }

    #[test]
    fn dualsense_speaker_off_and_plus_12db_gain_export_cleanly() {
        let doc = LmbDocument::parse(
            "[controls]\nds_speaker = false\nds_speaker_gain = 12\nds_police_radio = false\n",
        );
        let plan = build_startup_plan(&doc, false);
        let find = |k: &str| plan.menu_vars.iter().rev().find(|(n, _)| *n == k).map(|(_, v)| v.as_str());
        assert_eq!(find("LARP_DS_SPEAKER"), Some("0"));
        assert_eq!(find("LARP_DS_SPEAKER_GAIN_DB"), Some("12"));
        assert_eq!(find("LARP_DS_POLICE_RADIO"), Some("0"));

        let float_doc = LmbDocument::parse("[controls]\nds_speaker_gain = 12.0\n");
        let float_plan = build_startup_plan(&float_doc, false);
        let val = float_plan.menu_vars.iter().rev().find(|(n, _)| *n == "LARP_DS_SPEAKER_GAIN_DB").map(|(_, v)| v.as_str());
        assert_eq!(val, Some("12"));
    }

    #[test]
    fn weather_fix_and_rain_fix_round_trip_and_export_startup_env() {
        let mut doc = LmbDocument::new();
        set_menu_value(&mut doc, "weather_fix", Some("0"));
        set_menu_value(&mut doc, "rain_fix", Some("0"));
        let reparsed = LmbDocument::parse(&doc.serialize());
        assert_eq!(reparsed.get_bool("graphics", "weather_fix"), Some(false));
        assert_eq!(reparsed.get_bool("graphics", "rain_fix"), Some(false));
        let menu = read_menu_values(&reparsed);
        assert_eq!(menu.get("weather_fix").map(String::as_str), Some("0"));
        assert_eq!(menu.get("rain_fix").map(String::as_str), Some("0"));
        let plan = build_startup_plan(&reparsed, false);
        assert!(plan.menu_vars.contains(&("LARP_WEATHER_FIX", "0".to_owned())));
        assert!(plan.menu_vars.contains(&("LARP_RAIN_FIX", "0".to_owned())));

        // Resetting to None writes default true for both keys.
        set_menu_value(&mut doc, "weather_fix", None);
        set_menu_value(&mut doc, "rain_fix", None);
        let on = LmbDocument::parse(&doc.serialize());
        assert_eq!(on.get_bool("graphics", "weather_fix"), Some(true));
        assert_eq!(on.get_bool("graphics", "rain_fix"), Some(true));
        let plan = build_startup_plan(&on, false);
        assert!(plan.menu_vars.contains(&("LARP_WEATHER_FIX", "1".to_owned())));
        assert!(plan.menu_vars.contains(&("LARP_RAIN_FIX", "1".to_owned())));

        // Built-in core presets own PresetScope::Quality keys including rain_fix & weather_fix.
        let high = larp_settings_core::presets::BUILTIN_PRESETS
            .iter()
            .find(|p| p.name == "high_end_pc")
            .expect("high_end_pc");
        let mut canon = larp_settings_core::toml::LmbDoc::parse("[graphics]
rain_fix = false
[display]
frame_rate = 90
");
        larp_settings_core::presets::apply_preset(&mut canon, high);
        let custom = LmbDocument::from_file_text(&canon.to_toml());
        assert_eq!(custom.get_bool("graphics", "rain_fix"), Some(true));
        assert_eq!(custom.get_bool("graphics", "weather_fix"), Some(true));
        assert_eq!(custom.get_i64("display", "frame_rate"), Some(90));
    }

    const SPARSE: &str = "[meta]\nlast_version = \"0.8.0\"\n";

    fn every_registry_default() -> String {
        use larp_settings_core::registry::{Kind, REGISTRY};
        let mut sections: BTreeMap<&str, String> = BTreeMap::new();
        for def in REGISTRY {
            let literal = match def.kind {
                Kind::Text => continue,
                Kind::Bool => parse_tolerant_bool(def.default).unwrap().to_string(),
                Kind::IntRange { .. } => def.default.parse::<i64>().unwrap().to_string(),
                Kind::FloatStep { .. } => format!("{:?}", def.default.parse::<f64>().unwrap()),
                Kind::Enum(_) => format!("{:?}", def.default),
            };
            let body = sections.entry(def.section).or_default();
            body.push_str(&format!("{} = {literal}\n", def.key));
        }
        sections.into_iter().map(|(section, body)| format!("[{section}]\n{body}\n")).collect()
    }

    type Startup = (Vec<(&'static str, String)>, Vec<(String, Option<String>)>, (bool, bool, Option<u64>, Option<u64>, bool));

    fn planned(text: &str, bench: bool) -> Startup {
        let plan = build_startup_plan(&LmbDocument::from_file_text(text), bench);
        let (mut menu, mut overrides) = (plan.menu_vars, plan.overrides);
        menu.sort();
        overrides.sort();
        (menu, overrides, (plan.heatwave_off, plan.auto_vrr, plan.stream_budget_mb, plan.card_budget_mb, plan.skodar_at_start))
    }

    fn game(text: &str) -> BTreeMap<String, String> {
        read_game_settings(&LmbDocument::from_file_text(text)).into_iter().collect()
    }

    fn menu_var(startup: &Startup, var: &str) -> Option<String> {
        startup.0.iter().find(|(name, _)| *name == var).map(|(_, value)| value.clone())
    }

    #[test]
    fn sparse_files_use_registry_defaults_except_title_calibration() {
        let full = every_registry_default();
        for bench in [false, true] {
            assert_eq!(planned(SPARSE, bench), planned(&full, bench), "bench={bench}");
        }
        let mut explicit = game(&full);
        assert_eq!(explicit.remove("gamma").as_deref(), Some("15"));
        assert_eq!(game(SPARSE), explicit);

        let sparse = planned(SPARSE, false);
        let set = |var: &str| menu_var(&sparse, var);
        assert_eq!(set("LARP_SKIP_INTRO").as_deref(), Some("1"));
        assert_eq!(set("LARP_VSYNC").as_deref(), Some("0"));
        assert_eq!(set("LARP_UNFOCUSED_FPS").as_deref(), Some("30"));
        assert_eq!(set("LARP_HDR_PAPER_WHITE").as_deref(), Some("203"));
        assert_eq!(set("LARP_SHARPEN_MODE").as_deref(), Some("cas"));
        assert_eq!(set("LARP_LOD_SCALE_DEFAULT").as_deref(), Some("1.00"));
        assert_eq!(set("LARP_DS_TRIGGER_STRENGTH").as_deref(), Some("100"));
        assert_eq!(set("LARP_PAD_FIRST_PERSON").as_deref(), Some("off"));
        assert_eq!(set("LARP_PREWARM_TIER").as_deref(), Some("smart"));
        assert_eq!(set("LARP_SYNC_INTERVAL"), None);
        let settings = game(SPARSE);
        assert_eq!(settings.get("frame_rate").map(String::as_str), Some("unlimited"));
        assert_eq!(settings.get("upscaler_mode").map(String::as_str), Some("quality"));
        assert_eq!(settings.get("motion_blur").map(String::as_str), Some("on"));
        assert!(!settings.contains_key("gamma"));
        assert_eq!(settings.get("sync_interval"), None);
        assert_eq!(game("[display]\nsync_interval = 2\n").get("sync_interval").map(String::as_str), Some("2"));
    }

    #[test]
    fn gamma_requires_an_explicit_override_and_survives_f10_save() {
        assert!(!game("[display]\nhdr_brightness = 1.0\n").contains_key("gamma"));
        for value in ["0", "15", "30"] {
            for section in ["display", "raw_block"] {
                let text = format!("[{section}]\ngamma = {value}\n");
                assert_eq!(game(&text).get("gamma").map(String::as_str), Some(value), "{text}");
            }
            let mut doc = LmbDocument::from_file_text(SPARSE);
            set_game_setting(&mut doc, "gamma", value);
            assert_eq!(game(&doc.to_file_text()).get("gamma").map(String::as_str), Some(value));
        }
    }

    #[test]
    fn shader_replace_enabled_leaves_folder_discovery_to_the_runtime() {
        for (value, expected) in [("on", None), ("1", None), ("off", Some("0")), ("0", Some("0"))] {
            let startup = planned(&format!("[graphics]\nshader_replace = \"{value}\"\n"), false);
            assert_eq!(menu_var(&startup, "LARP_SHADER_REPLACE").as_deref(), expected, "{value}");
        }
    }

    #[test]
    fn explicit_values_and_overrides_still_win_over_registry_defaults() {
        let intro = |text: &str| menu_var(&planned(text, false), "LARP_SKIP_INTRO");
        assert_eq!(intro("[graphics]\nmovies = \"all\"\n"), None);
        assert_eq!(
            game("[display]\nframe_rate = 60\n").get("frame_rate").map(String::as_str),
            Some("60")
        );
        let vsync = planned("[display]\nvsync = true\n[overrides]\nLARP_UNFOCUSED_FPS = \"0\"\n", false);
        assert_eq!(menu_var(&vsync, "LARP_VSYNC").as_deref(), Some("1"));
        let resolved = build_startup_plan(
            &LmbDocument::from_file_text("[overrides]\nLARP_UNFOCUSED_FPS = \"0\"\n"),
            false,
        )
        .resolve(|var| var == "LARP_SKIP_INTRO");
        assert!(resolved.contains(&StartupEnv::Override("LARP_UNFOCUSED_FPS".to_owned(), "0".to_owned())));
        assert!(!resolved.iter().any(|change| matches!(change, StartupEnv::Menu(var, _) if *var == "LARP_UNFOCUSED_FPS" || *var == "LARP_SKIP_INTRO")));
    }

    #[test]
    fn registry_defaults_stay_out_of_the_saved_file() {
        let loaded = LmbDocument::from_file_text(SPARSE);
        assert_eq!(loaded.to_file_text(), larp_settings_core::toml::LmbDoc::parse(SPARSE).to_toml());
        let mut edited = loaded.clone();
        edited.set("display", "vsync", LmbValue::Bool(true));
        let saved = larp_settings_core::toml::LmbDoc::parse(&edited.to_file_text());
        let mut want = larp_settings_core::toml::LmbDoc::parse(SPARSE);
        want.set("display", "vsync", larp_settings_core::toml::LmbValue::Bool(true));
        assert_eq!(saved.to_toml(), want.to_toml());
    }
}
