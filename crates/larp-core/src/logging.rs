//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Writing
//!
//! The thread that logs does not write: each line, once formatted, goes
//! into a queue of [`QUEUE_LINES`] lines, and one thread, `larp-log`,
//! writes them to stderr in order. A write to stderr can stall for tens of
//! milliseconds (a console being scrolled, a pipe or file whose reader is
//! slow), and the thread that logs is often the one presenting frames.
//! `LARP_LOG_SYNC=1` writes every line from the thread that logs it,
//! as before, with nothing dropped.
//!
//! `LARP_LOG_FILE` (an absolute path outside the source tree) also mirrors
//! every formatted line (with ANSI sequences stripped) to that file, truncated
//! anew each run: useful under Proton/Linux where stderr can be dropped.

use std::borrow::Cow;
use std::cell::Cell;
use std::fs::File;
use std::io::{IsTerminal, Write};
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::time::{Duration, Instant};

use std::str::FromStr;

use tracing_subscriber::filter::{LevelFilter, Targets};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

/// Lines the writer can be behind by before a line has to wait for room.
pub const QUEUE_LINES: usize = 8192;

/// How long a line waits for room in a full queue before it is dropped.
const FULL_WAIT: Duration = Duration::from_millis(2);

/// The longest [`flush`] waits, whatever it is asked.
pub const FLUSH_LIMIT: Duration = Duration::from_millis(200);

/// How long the writer waits for a line before it reports dropped lines anyway.
const IDLE_REPORT: Duration = Duration::from_millis(250);

static QUEUE: OnceLock<SyncSender<Vec<u8>>> = OnceLock::new();
static LOG_FILE: OnceLock<Mutex<File>> = OnceLock::new();
static QUEUED: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static DROPPING: AtomicBool = AtomicBool::new(false);
static WRITER_ID: AtomicU32 = AtomicU32::new(0);
/// Whether stderr is an interactive terminal (keep ANSI colors); redirected
/// stderr such as `play.log.err` strips ANSI escape sequences for clean logs.
static STDERR_ANSI: AtomicBool = AtomicBool::new(false);

thread_local! {
    static ON_WRITER: Cell<bool> = const { Cell::new(false) };
}

fn open_log(path: &Path) -> Result<File, String> {
    if !path.is_absolute() {
        return Err("expected an absolute log path".to_owned());
    }
    crate::ensure_outside_repo(path).map_err(|e| e.to_string())?;
    File::create(path).map_err(|e| e.to_string())
}

fn strip_ansi(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !bytes.contains(&0x1b) {
        return Cow::Borrowed(bytes);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1b && bytes.get(i + 1) == Some(&b'[') {
            i += 2;
            while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Cow::Owned(out)
}

fn write_to_file(file: &Mutex<File>, line: &[u8]) {
    let clean = strip_ansi(line);
    let _ = file.lock().unwrap_or_else(|e| e.into_inner()).write_all(&clean);
}

fn write_sink_to(stderr: &mut impl Write, file: Option<&Mutex<File>>, line: &[u8], stderr_ansi: bool) {
    if stderr_ansi {
        let _ = stderr.write_all(line);
    } else {
        let clean = strip_ansi(line);
        let _ = stderr.write_all(&clean);
    }
    if let Some(file) = file {
        write_to_file(file, line);
    }
}

fn write_sink(stderr: &mut std::io::Stderr, file: Option<&Mutex<File>>, line: &[u8]) {
    write_sink_to(stderr, file, line, STDERR_ANSI.load(Ordering::Relaxed));
}

fn parse_filter(spec: &str) -> Result<Targets, tracing_subscriber::filter::ParseError> {
    let directives = spec.split(',').map(str::trim).filter(|part| !part.is_empty()).collect::<Vec<_>>();
    if directives.is_empty() {
        Targets::from_str(DEFAULT)
    } else {
        Targets::from_str(&directives.join(","))
    }
}

pub fn init() {
    let filter = std::env::var("LARP_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| parse_filter(&v).ok())
        .unwrap_or_else(|| parse_filter(DEFAULT).expect("default log filter is valid"));
    if LOG_FILE.get().is_none()
        && let Some(path) = std::env::var_os("LARP_LOG_FILE").filter(|p| !p.is_empty())
    {
        let path = Path::new(&path);
        match open_log(path) {
            Ok(file) => {
                let _ = LOG_FILE.set(Mutex::new(file));
            }
            Err(error) => {
                eprintln!("logging: cannot open {}: {error}; stderr only", path.display());
            }
        }
    }
    let stderr_ansi = std::io::stderr().is_terminal();
    STDERR_ANSI.store(stderr_ansi, Ordering::Relaxed);
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_ansi(stderr_ansi)
                .with_writer(Writer)
                .log_internal_errors(false),
        )
        .try_init();
    if !crate::switch::on("LARP_LOG_SYNC") {
        start_writer();
    }
    if QUEUE.get().is_some() {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            flush(FLUSH_LIMIT);
            print(info);
        }));
    }
    tracing::info!(
        "log: lines written by {}",
        if QUEUE.get().is_some() {
            "the larp-log thread"
        } else {
            "the thread that logs them (LARP_LOG_SYNC=1)"
        }
    );
}

fn start_writer() {
    if QUEUE.get().is_some() {
        return;
    }
    let (send, receive) = std::sync::mpsc::sync_channel(QUEUE_LINES);
    let started = std::thread::Builder::new()
        .name("larp-log".into())
        .spawn(move || write_lines(receive));
    if started.is_ok() {
        let _ = QUEUE.set(send);
    }
}

fn write_lines(lines: Receiver<Vec<u8>>) {
    ON_WRITER.with(|w| w.set(true));
    WRITER_ID.store(os_thread_id(), Ordering::SeqCst);
    let mut stderr = std::io::stderr();
    loop {
        match lines.recv_timeout(IDLE_REPORT) {
            Ok(line) => {
                write_sink(&mut stderr, LOG_FILE.get(), &line);
                WRITTEN.fetch_add(1, Ordering::SeqCst);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        let behind = QUEUED
            .load(Ordering::SeqCst)
            .saturating_sub(WRITTEN.load(Ordering::SeqCst));
        if behind <= QUEUE_LINES as u64 / 2 {
            DROPPING.store(false, Ordering::SeqCst);
        }
        report_dropped();
    }
}

fn report_dropped() {
    let dropped = DROPPED.swap(0, Ordering::SeqCst);
    if dropped > 0 {
        tracing::warn!(
            "log: {dropped} lines dropped, the queue of {QUEUE_LINES} lines was full \
             (expected 0; LARP_LOG_SYNC=1 writes every line)"
        );
    }
}

pub fn flush(limit: Duration) -> bool {
    if QUEUE.get().is_none() || ON_WRITER.with(Cell::get) {
        return true;
    }
    report_dropped();
    let target = QUEUED.load(Ordering::SeqCst);
    let limit = limit.min(FLUSH_LIMIT);
    let began = Instant::now();
    while WRITTEN.load(Ordering::SeqCst) < target {
        if began.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    if let Some(file) = LOG_FILE.get() {
        let _ = file.lock().unwrap_or_else(|e| e.into_inner()).flush();
    }
    true
}

pub fn writer_thread_id() -> Option<u32> {
    match WRITER_ID.load(Ordering::SeqCst) {
        0 => None,
        id => Some(id),
    }
}

#[cfg(windows)]
fn os_thread_id() -> u32 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }
    // SAFETY: a plain query of the calling thread.
    unsafe { GetCurrentThreadId() }
}

#[cfg(not(windows))]
fn os_thread_id() -> u32 {
    0
}

fn send(line: Vec<u8>) {
    let Some(queue) = QUEUE.get() else {
        write_sink(&mut std::io::stderr(), LOG_FILE.get(), &line);
        return;
    };
    QUEUED.fetch_add(1, Ordering::SeqCst);
    let mut line = line;
    let mut full_since = None;
    loop {
        match queue.try_send(line) {
            Ok(()) => return,
            Err(TrySendError::Full(back)) => {
                if ON_WRITER.with(Cell::get) {
                    QUEUED.fetch_sub(1, Ordering::SeqCst);
                    write_sink(&mut std::io::stderr(), LOG_FILE.get(), &back);
                    return;
                }
                let since = *full_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= FULL_WAIT || DROPPING.load(Ordering::SeqCst) {
                    QUEUED.fetch_sub(1, Ordering::SeqCst);
                    DROPPED.fetch_add(1, Ordering::SeqCst);
                    DROPPING.store(true, Ordering::SeqCst);
                    return;
                }
                line = back;
                std::thread::yield_now();
            }
            Err(TrySendError::Disconnected(back)) => {
                QUEUED.fetch_sub(1, Ordering::SeqCst);
                write_sink(&mut std::io::stderr(), LOG_FILE.get(), &back);
                return;
            }
        }
    }
}

struct Writer;

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Writer {
    type Writer = Line;

    fn make_writer(&'a self) -> Line {
        if QUEUE.get().is_some() {
            Line::Queued(Vec::new())
        } else {
            Line::Direct(Vec::new())
        }
    }
}

enum Line {
    Queued(Vec<u8>),
    Direct(Vec<u8>),
}

impl Write for Line {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let (Line::Queued(line) | Line::Direct(line)) = self;
        line.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        let (Line::Queued(line) | Line::Direct(line)) = self;
        line.extend_from_slice(buf);
        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        match self {
            Line::Queued(line) if !line.is_empty() => send(std::mem::take(line)),
            Line::Direct(line) if !line.is_empty() => {
                write_sink(&mut std::io::stderr(), LOG_FILE.get(), line);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_lines_are_written_by_the_flush() {
        start_writer();
        assert!(QUEUE.get().is_some());
        let before = WRITTEN.load(Ordering::SeqCst);
        for i in 0..3 {
            let mut line = Writer.make_writer_line();
            writeln!(line, "logging test line {i}").unwrap();
        }
        assert!(flush(FLUSH_LIMIT));
        assert!(WRITTEN.load(Ordering::SeqCst) >= before + 3);
        assert!(writer_thread_id().is_some() || cfg!(not(windows)));
    }

    #[test]
    fn flush_waits_no_longer_than_the_limit() {
        let began = Instant::now();
        flush(Duration::from_secs(60));
        assert!(began.elapsed() < Duration::from_secs(2));
    }

    impl Writer {
        fn make_writer_line(&self) -> Line {
            tracing_subscriber::fmt::MakeWriter::make_writer(self)
        }
    }

    #[test]
    fn open_log_enforces_absolute_outside_repo_and_mirrors_without_ansi() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-log-test-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("run.log");
        std::fs::write(&path, "previous run\n").unwrap();

        assert!(open_log(Path::new("relative.log")).is_err());

        let file = Mutex::new(open_log(&path).unwrap());
        write_to_file(&file, b"\x1b[32mINFO\x1b[0m current run\n");
        write_to_file(&file, b"plain line\n");
        drop(file);

        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content, "INFO current run\nplain line\n");
        assert!(!content.contains("previous run"));
        assert!(!content.contains('\x1b'));

        // Marking the directory as a repo root causes open_log to refuse it.
        std::fs::write(dir.join(crate::policy::ROOT_MARKER), "").unwrap();
        assert!(open_log(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_sink_strips_ansi_for_non_tty_stderr_and_preserves_for_tty() {
        let line = b"[2m2026-12-18T12:00:00Z[0m [32m INFO[0m larp: clean log\n";
        let mut redirected = Vec::new();
        write_sink_to(&mut redirected, None, line, false);
        assert_eq!(redirected, b"2026-12-18T12:00:00Z  INFO larp: clean log\n");
        assert!(!redirected.contains(&0x1b));

        let mut tty = Vec::new();
        write_sink_to(&mut tty, None, line, true);
        assert_eq!(tty, line);
    }

    #[test]
    fn targets_filter_uses_project_defaults_for_empty_directives() {
        let expected = parse_filter(DEFAULT).unwrap().to_string();
        for spec in ["", " ", " , , "] {
            assert_eq!(parse_filter(spec).unwrap().to_string(), expected);
        }
    }

    #[test]
    fn targets_filter_trims_directives_without_changing_the_default_level() {
        let filter = parse_filter(" info, , larp_gpu=trace, ").unwrap();
        assert_eq!(filter.default_level(), Some(LevelFilter::INFO));
        assert_eq!(filter.to_string(), parse_filter("info,larp_gpu=trace").unwrap().to_string());
    }

    #[test]
    fn targets_filter_parses_larp_log_directives_without_regex() {
        let f = parse_filter("info,larp_gpu::pc_dstorage=info,larp_gpu::ttpf_packs=info").unwrap();
        assert_eq!(f.default_level(), Some(LevelFilter::INFO));
        let d = parse_filter(DEFAULT).unwrap();
        assert_eq!(d.default_level(), Some(LevelFilter::INFO));
        let t = parse_filter("larp_loader=trace,info").unwrap();
        assert_eq!(t.default_level(), Some(LevelFilter::INFO));
        assert!(parse_filter("not=a=valid=level").is_err());
    }
}
