//! Atomic JSON startup & shader-prewarm progress writer (`--progress-file` / `LARP_PROGRESS_FILE`).
//!
//! Polled by `larp-launcher.exe` on the Launching screen until `phase == "window_ready"`.
//! Zero external dependencies; writes atomically via sibling temp file + `sync_all` + replace,
//! throttled to ~4 Hz within the same phase and immediate on phase transitions.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const THROTTLE: Duration = Duration::from_millis(250);

struct ProgressState {
    path: PathBuf,
    last_phase: String,
    last_sent: Option<Instant>,
}

static STATE: Mutex<Option<ProgressState>> = Mutex::new(None);
static WINDOW_READY_EMITTED: AtomicBool = AtomicBool::new(false);
static NONCE: AtomicU64 = AtomicU64::new(1);

/// Initializes the progress writer from `LARP_PROGRESS_FILE` if set and non-empty.
pub fn init_from_env() {
    let path = std::env::var_os("LARP_PROGRESS_FILE")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    set_path(path);
}

/// Sets (or clears) the active progress JSON output path.
pub fn set_path(path: Option<PathBuf>) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = path.map(|p| ProgressState {
        path: p,
        last_phase: String::new(),
        last_sent: None,
    });
    WINDOW_READY_EMITTED.store(false, Ordering::Relaxed);
}

/// Formats a single progress JSON payload.
pub fn format_json(phase: &str, done: u64, total: u64, message: &str, pid: u32) -> String {
    let mut out = String::with_capacity(128);
    out.push_str("{\"phase\":\"");
    push_json_escaped(&mut out, phase);
    out.push_str("\",\"done\":");
    out.push_str(&done.to_string());
    out.push_str(",\"total\":");
    out.push_str(&total.to_string());
    out.push_str(",\"message\":\"");
    push_json_escaped(&mut out, message);
    out.push_str("\",\"pid\":");
    out.push_str(&pid.to_string());
    out.push('}');
    out
}

fn push_json_escaped(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            other => out.push(other),
        }
    }
}

/// Emits a progress update if a progress file is configured.
/// Phase transitions and completion (`total > 0 && done >= total`) flush immediately;
/// repeated updates within the same phase are throttled to ~4 Hz.
pub fn emit(phase: &str, done: u64, total: u64, message: &str) {
    let path = {
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = guard.as_mut() else {
            return;
        };
        let now = Instant::now();
        let phase_changed = st.last_phase != phase;
        let finished = total > 0 && done >= total;
        let throttle_ok = st
            .last_sent
            .is_none_or(|prev| now.duration_since(prev) >= THROTTLE);
        if !phase_changed && !finished && !throttle_ok {
            return;
        }
        st.last_phase.clear();
        st.last_phase.push_str(phase);
        st.last_sent = Some(now);
        st.path.clone()
    };

    let json = format_json(phase, done, total, message, std::process::id());
    if let Err(e) = write_atomic(&path, json.as_bytes()) {
        tracing::debug!(path = %path.display(), error = %e, "progress file write skipped");
    }
}

/// Emits `"window_ready"` once when the game window presents its first frame.
pub fn emit_window_ready_once() {
    if !WINDOW_READY_EMITTED.swap(true, Ordering::AcqRel) {
        emit("window_ready", 1, 1, "Game window ready");
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("progress.json");
    let nonce = NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!("{name}.tmp.{}.{nonce}", std::process::id()));
    let res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = replace_file(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

#[cfg(windows)]
fn replace_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(src: *const u16, dst: *const u16, flags: u32) -> i32;
    }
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
fn replace_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(src, dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_valid_escaped_json_and_emits_atomically() {
        let j = format_json("prewarm", 412, 1280, "Warming \"shaders\" (412 / 1280)...", 12345);
        assert_eq!(
            j,
            r#"{"phase":"prewarm","done":412,"total":1280,"message":"Warming \"shaders\" (412 / 1280)...","pid":12345}"#
        );

        let dir = std::env::temp_dir().join(format!("larp-prog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("prewarm-progress.json");
        set_path(Some(path.clone()));

        emit("starting", 0, 0, "Starting engine...");
        let text1 = std::fs::read_to_string(&path).unwrap();
        assert!(text1.contains("\"phase\":\"starting\""), "{text1}");

        emit("loading_cache", 10, 100, "Loading cache...");
        let text2 = std::fs::read_to_string(&path).unwrap();
        assert!(text2.contains("\"phase\":\"loading_cache\""), "{text2}");
        assert!(text2.contains("\"done\":10,\"total\":100"), "{text2}");

        emit_window_ready_once();
        let text3 = std::fs::read_to_string(&path).unwrap();
        assert!(text3.contains("\"phase\":\"window_ready\""), "{text3}");

        set_path(None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
