mod save;
use super::*;
use larp_settings::lmb_config::LmbConfig;
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde_json::{Value, json};
use std::io::{Cursor, Seek, SeekFrom};
use std::sync::LazyLock;

const LOG: u64 = 2 << 20;
const ZIP: usize = 16 << 20;
const MAX_CACHE_WALK: usize = 20_000;

pub fn decode(code: u32, gpu_vendor: &str) -> &'static str {
    match code {
        0x887a0005 if gpu_vendor == "nvidia" => {
            "Graphics device removed. Check GPU driver and NVIDIA shader heap size."
        }
        0x887a0005 => {
            "Graphics device removed. Update the GPU driver, then check video memory use and GPU overclocks."
        }
        0x887a0006 => "Graphics device hung. Try a clean session without frame generation or mods.",
        0xc0000005 => "Access violation. Try the last working settings.",
        1 => "Generic exit 1. Verify signed files and check Windows Security for matching events.",
        0 => "Clean exit",
        _ => "Unclassified exit",
    }
}

fn code(s: &str) -> Option<u32> {
    if let Some(v) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(v, 16).ok()
    } else {
        s.parse::<i32>()
            .map(|n| n as u32)
            .ok()
            .or_else(|| s.parse().ok())
    }
}

pub fn issue_url(build: &str, crash: u32) -> Result<String> {
    ensure!(
        !build.is_empty()
            && build.len() <= 48
            && build
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b".-_".contains(&b))
    );
    let title = format!("Launch problem {build}");
    let body = format!(
        "Build {build}\nExit 0x{crash:08X}\n{}",
        decode(crash, "unknown")
    );
    let s = format!(
        "https://github.com/larp-more-better/larp-more-better/issues/new?title={}&body={}",
        utf8_percent_encode(&title, NON_ALPHANUMERIC),
        utf8_percent_encode(&body, NON_ALPHANUMERIC)
    );
    ensure!(s.len() <= 1800);
    Ok(s)
}

const GENERIC_USERNAMES: &[&str] = &[
    "user",
    "users",
    "admin",
    "administrator",
    "root",
    "player",
    "gamer",
    "owner",
    "default",
    "system",
    "desktop",
    "public",
    "windows",
    "guest",
];

fn generic_username(s: &str) -> bool {
    GENERIC_USERNAMES
        .iter()
        .any(|g| g.eq_ignore_ascii_case(s.trim()))
}

fn replace_ci(hay: &str, needle: &str, with: &str) -> String {
    if needle.is_empty() {
        return hay.to_owned();
    }
    if !needle.is_ascii() {
        return hay.replace(needle, with);
    }
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    let mut out = String::with_capacity(hay.len());
    let (mut i, mut copied) = (0, 0);
    while i + n.len() <= h.len() {
        if h[i..i + n.len()].eq_ignore_ascii_case(n) {
            out.push_str(&hay[copied..i]);
            out.push_str(with);
            i += n.len();
            copied = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&hay[copied..]);
    out
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn push_path_variants(out: &mut Vec<String>, p: &str) {
    let trimmed = p.trim().trim_end_matches(['\\', '/']);
    if trimmed.len() < 3 {
        return;
    }
    for form in [
        trimmed.to_owned(),
        trimmed.replace('\\', "/"),
        trimmed.replace('/', "\\"),
        trimmed.replace(['/', '\\'], "\\\\"),
    ] {
        if !out.iter().any(|x| x.eq_ignore_ascii_case(&form)) {
            out.push(form);
        }
    }
}

fn strip_ansi(s: &str) -> String {
    static ANSI_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?:\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\))")
            .unwrap()
    });
    ANSI_RE.replace_all(s, "").into_owned()
}

struct Redactor {
    sources: Vec<String>,
    roots: Vec<String>,
    homes: Vec<String>,
    host: Option<String>,
    user: Option<String>,
}

impl Redactor {
    fn for_root(root: &Path) -> Self {
        let mut roots = Vec::new();
        push_path_variants(&mut roots, &root.to_string_lossy());
        if let Ok(canon) = root.canonicalize() {
            push_path_variants(&mut roots, &canon.to_string_lossy());
        }
        roots.sort_by_key(|s| std::cmp::Reverse(s.len()));

        let mut sources = Vec::new();
        let configured = store::load_lmb(root)
            .ok()
            .map(|cfg| PathBuf::from(cfg.meta.game_dir.trim()));
        for source in native_setup::recorded_source(root)
            .into_iter()
            .chain(configured)
            .filter(|path| path.is_absolute())
        {
            push_path_variants(&mut sources, &source.to_string_lossy());
        }
        sources.sort_by_key(|s| std::cmp::Reverse(s.len()));

        let mut homes = Vec::new();
        for key in [
            "USERPROFILE",
            "HOME",
            "HOMEPATH",
            "LOCALAPPDATA",
            "APPDATA",
            "PROGRAMDATA",
        ] {
            if let Ok(v) = std::env::var(key) {
                push_path_variants(&mut homes, &v);
            }
        }
        homes.sort_by_key(|s| std::cmp::Reverse(s.len()));

        let host = std::env::var("COMPUTERNAME")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| v.len() >= 2 && !generic_username(v));
        let user = ["USERNAME", "USER"]
            .into_iter()
            .filter_map(|k| std::env::var(k).ok())
            .map(|v| v.trim().to_owned())
            .find(|v| include_canary("USERNAME", v) && !generic_username(v));

        Self {
            sources,
            roots,
            homes,
            host,
            user,
        }
    }

    #[cfg(test)]
    fn with_identity(mut self, host: Option<&str>, user: Option<&str>) -> Self {
        self.host = host
            .map(|v| v.trim().to_owned())
            .filter(|v| v.len() >= 2 && !generic_username(v));
        self.user = user
            .map(|v| v.trim().to_owned())
            .filter(|v| include_canary("USERNAME", v) && !generic_username(v));
        self
    }

    fn text(&self, raw: &str) -> String {
        static DISPLAY_DEV: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"(?i)\\\\\.\\(DISPLAY\d+)").unwrap());
        static URL_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r#"(?i)\b(?:https?|ftp|file)://[^\s"'<>|]+"#).unwrap()
        });
        static QUOTED_DQ_PATH: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(
                r#"(?i)"(?:\\\\\?\\)?(?:[a-z]:[\\/]|\\\\|/(?:home|users|var|tmp|mnt|root|private|volumes|opt)/)[^"\r\n]+""#,
            )
            .unwrap()
        });
        static QUOTED_SQ_PATH: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(
                r#"(?i)'(?:\\\\\?\\)?(?:[a-z]:[\\/]|\\\\|/(?:home|users|var|tmp|mnt|root|private|volumes|opt)/)[^'\r\n]+'"#,
            )
            .unwrap()
        });
        static WIN_PATH: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r#"(?i)(?:\\\\\?\\)?(?:[a-z]:[\\/]|\\\\)[^\s"'<>|,;)\]]+"#).unwrap()
        });
        static UNIX_PATH: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(
                r#"(?i)(?:/(?:home|users|var|tmp|mnt|root|private|volumes|opt)/[^\s"'<>|,;)\]]+|\\(?:users|home)\\[^\s"'<>|,;)\]]+)"#,
            )
            .unwrap()
        });
        static STEAM_USERDATA: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"(?i)userdata[\\/]\d+").unwrap());
        static STEAM3_RE: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"(?i)\[u:1:\d+(?::\d+)?\]").unwrap());
        static STEAM64_RE: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"\b7656119\d{10}\b").unwrap());
        static BEARER_RE: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r#"(?i)\bbearer\s+[^\s"'<>|,;)\]]+"#).unwrap());
        static TOKEN_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(
                r#"(?i)\b(?:[a-z0-9_]+_)?token\s*=\s*(?:"(?:\\[^\r\n]|[^"\\\r\n])*"|[^\s"'<>|,;)\]]+)"#,
            )
            .unwrap()
        });
        static SECRET_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(
                r#"(?i)\b(?:[a-z0-9_]+_)?(?:password|passwd|secret|api_key|apikey)\s*=\s*(?:"(?:\\[^\r\n]|[^"\\\r\n])*"|[^\s"'<>|,;)\]]+)"#,
            )
            .unwrap()
        });
        static REFRESH_AT: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"(\d+x\d+)@(\d+(?:\.\d+)?[Hh][Zz])").unwrap());
        static EMAIL_RE: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r#"[^\s@"'<>|,;)\]]+@[^\s@"'<>|,;)\]]+"#).unwrap());
        static CI_USERS_SLASH: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"(?i)/[u]sers/").unwrap());
        static CI_HOME_SLASH: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"(?i)/[h]ome/").unwrap());
        static CI_BEARER_SPACE: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"(?i)bearer ").unwrap());
        static CI_TOKEN_EQ: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"(?i)token=").unwrap());

        let mut s = strip_ansi(raw);

        // Preserve Win32 display identifiers (\\.\DISPLAY1 -> DISPLAY1) before path scrubbing.
        s = DISPLAY_DEV.replace_all(&s, "$1").into_owned();

        // Replace explicit install root and user home roots first (including paths with spaces).
        for source in &self.sources {
            s = replace_ci(&s, source, "<source>");
        }
        for root in &self.roots {
            s = replace_ci(&s, root, "<root>");
        }
        for home in &self.homes {
            s = replace_ci(&s, home, "<home>");
        }

        // Scrub URLs, quoted paths, generic Windows/UNC/Unix paths, Steam IDs, and credentials.
        s = URL_RE.replace_all(&s, "<url>").into_owned();
        s = QUOTED_DQ_PATH.replace_all(&s, "\"<path>\"").into_owned();
        s = QUOTED_SQ_PATH.replace_all(&s, "'<path>'").into_owned();
        s = WIN_PATH.replace_all(&s, "<path>").into_owned();
        s = UNIX_PATH.replace_all(&s, "<path>").into_owned();
        s = STEAM_USERDATA.replace_all(&s, "userdata/<id>").into_owned();
        s = STEAM3_RE.replace_all(&s, "[U:1:<id>]").into_owned();
        s = STEAM64_RE.replace_all(&s, "<steam64>").into_owned();
        s = BEARER_RE.replace_all(&s, "bearer:<redacted>").into_owned();
        s = TOKEN_RE.replace_all(&s, "token:<redacted>").into_owned();
        s = SECRET_RE.replace_all(&s, "<secret>").into_owned();

        // Normalize refresh-rate '@' (e.g. 2560x1440@144Hz -> 2560x1440 144Hz) before email scrubbing.
        s = REFRESH_AT.replace_all(&s, "$1 $2").into_owned();
        s = EMAIL_RE.replace_all(&s, "<email>").into_owned();
        if s.contains('@') {
            s = s.replace('@', " at ");
        }

        if let Some(host) = &self.host {
            s = replace_ci(&s, host, "<host>");
        }
        if let Some(user) = &self.user {
            s = replace_ci(&s, user, "<user>");
        }

        // Normalize any leftover path/token markers so benign diagnostic lines don't trip `scan()`.
        if s.contains("\\\\") {
            s = s.replace("\\\\", "/");
        }
        if s.contains(":/") {
            s = s.replace(":/", ":");
        }
        s = CI_USERS_SLASH.replace_all(&s, "/<users>/").into_owned();
        s = CI_HOME_SLASH.replace_all(&s, "/<home>/").into_owned();
        s = CI_BEARER_SPACE.replace_all(&s, "bearer:").into_owned();
        s = CI_TOKEN_EQ.replace_all(&s, "token:").into_owned();
        s
    }
}

fn sanitize_device_name(raw: &str, redactor: &Redactor) -> String {
    let trimmed = raw
        .trim()
        .strip_prefix(r"\\.\")
        .or_else(|| raw.trim().strip_prefix(r"\\?\"))
        .unwrap_or(raw.trim());
    redactor.text(trimmed)
}

fn is_fatal_hex_code(n: u32) -> bool {
    matches!(
        n,
        0x887a_0005
            | 0x887a_0006
            | 0x887a_0007
            | 0x887a_0020
            | 0xc000_0005
            | 0xc000_001d
            | 0xc000_00fd
            | 0xc000_0409
    )
}

fn trim_token(tok: &str) -> &str {
    tok.trim_matches(|c: char| {
        matches!(
            c,
            '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '"' | '\''
        )
    })
}

fn extract_crash_from_line(clean_line: &str) -> Option<u32> {
    let mut crash = None;
    let tokens: Vec<&str> = clean_line.split_whitespace().collect();
    for (idx, &raw_tok) in tokens.iter().enumerate() {
        let tok = trim_token(raw_tok);
        if tok.is_empty() {
            continue;
        }
        if let Some((k, v)) = tok.split_once('=') {
            let kl = k.trim_end_matches(':').to_ascii_lowercase();
            let v = trim_token(v);
            match kl.as_str() {
                "exit" | "exit_code" | "exception" | "exception_code" => {
                    if let Some(n) = code(v) {
                        crash = Some(n);
                    }
                }
                "hr" | "hresult" => {
                    if let Some(n) = code(v).filter(|n| *n >= 0x8000_0000) {
                        crash = Some(n);
                    }
                }
                _ => {}
            }
            continue;
        }
        let lowered = tok.trim_end_matches(':').to_ascii_lowercase();
        if matches!(lowered.as_str(), "exit" | "exit_code" | "exception")
            && let Some(&next) = tokens.get(idx + 1)
            && let Some(n) = code(trim_token(next))
        {
            crash = Some(n);
            continue;
        }
        if (tok.starts_with("0x") || tok.starts_with("0X"))
            && let Some(n) = code(tok).filter(|n| is_fatal_hex_code(*n))
        {
            crash = Some(n);
        }
    }
    crash
}

/// Scrub a bounded log tail via PII redaction (preserving diagnostic text) and extract any crash/exit code.
fn sanitize(raw: &[u8], redactor: &Redactor) -> (String, Option<u32>) {
    let text = String::from_utf8_lossy(raw);
    let mut out = String::with_capacity(text.len().min(LOG as usize));
    let mut crash = None;
    for line in text.lines() {
        let stripped = strip_ansi(line);
        if let Some(n) = extract_crash_from_line(&stripped) {
            crash = Some(n);
        }
        let scrubbed = redactor.text(&stripped);
        let cleaned = scrubbed.trim_end_matches('\r');
        if out.len() + cleaned.len() + 1 <= LOG as usize {
            out.push_str(cleaned);
            out.push('\n');
        }
    }
    (out, crash)
}

fn sanitize_mod_token(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        .take(64)
        .collect()
}

/// Scrub `bin/vise.log` or `bin/ViceHook.log` of absolute paths, usernames, and secrets,
/// keeping only diagnostic text that passes `scan()`.
fn sanitize_mod_log(raw: &[u8], redactor: &Redactor, canaries: &[&str]) -> String {
    let mut out = String::new();
    for line in String::from_utf8_lossy(raw).lines() {
        let scrubbed = redactor.text(line);
        let cleaned = scrubbed.trim();
        if cleaned.is_empty() {
            continue;
        }
        if scan(cleaned.as_bytes(), canaries).is_ok() && out.len() + cleaned.len() + 1 < (256 << 10)
        {
            out.push_str(cleaned);
            out.push('\n');
        }
    }
    out
}

fn tail(p: &Path) -> Result<Vec<u8>> {
    clean(p)?;
    let mut f = fs::File::open(p)?;
    let meta = f.metadata()?;
    ensure!(meta.is_file());
    let start = meta.len().saturating_sub(LOG);
    f.seek(SeekFrom::Start(start))?;
    let mut b = vec![];
    f.take(LOG).read_to_end(&mut b)?;
    Ok(b)
}

pub struct ReportPlan<'a> {
    pub include_save: bool,
    pub version: &'a str,
    pub root: &'a Path,
    pub canaries: &'a [&'a str],
    pub hardware: Option<&'a discover::Hardware>,
}

const STEAM_ACCOUNT: &str = "STEAM_ACCOUNT";
fn include_canary(key: &str, value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return false;
    }
    match key {
        "USERNAME" | "USER" => trimmed.chars().count() >= 5 && !generic_username(trimmed),
        "COMPUTERNAME" => trimmed.chars().count() >= 2 && !generic_username(trimmed),
        STEAM_ACCOUNT => trimmed.chars().count() >= 5,
        _ => true,
    }
}
fn account_canaries(account: u32) -> Vec<String> {
    let id = account.to_string();
    let mut values = vec![
        (76561197960265728u64 + u64::from(account)).to_string(),
        format!("userdata/{id}"),
        format!("[U:1:{id}]"),
        format!("[U:1:{id}:"),
    ];
    if include_canary(STEAM_ACCOUNT, &id) {
        values.push(id)
    }
    values
}

#[test]
fn short_usernames_keep_path_checks() {
    for name in ["User", "root", "Léa"] {
        assert!(!include_canary("USERNAME", name));
    }
    assert!(include_canary("USERNAME", "Alice"));
    assert!(include_canary("USERPROFILE", r"C:\U"));
    assert!(scan(b"Steam/UserData", &[]).is_ok());
    assert!(scan(b"steam/userdata", &[r"Steam\User"]).is_err());
}

#[test]
fn short_steam_accounts_keep_path_and_steam64_checks() {
    let report = br#"{"launcher":"0.7.1","logical_cpus":24}"#;
    for account in [0, 7, 42, 9999] {
        let owned = account_canaries(account);
        let canaries: Vec<_> = owned.iter().map(String::as_str).collect();
        assert!(!owned.contains(&account.to_string()));
        assert!(scan(report, &canaries).is_ok(), "{account}");
        let path = format!(r"Steam\UserData\{account}\config");
        assert!(scan(path.as_bytes(), &canaries).is_err(), "{account}");
        let steam64 = (76561197960265728u64 + u64::from(account)).to_string();
        assert!(scan(steam64.as_bytes(), &canaries).is_err(), "{account}");
        for steam3 in [
            format!("[U:1:{account}]"),
            format!("[u:1:{account}]"),
            format!("[U:1:{account}:1]"),
        ] {
            assert!(scan(steam3.as_bytes(), &canaries).is_err(), "{steam3}");
        }
    }
    let owned = account_canaries(10000);
    let canaries: Vec<_> = owned.iter().map(String::as_str).collect();
    assert!(scan(report, &canaries).is_ok());
    assert!(scan(b"known_bytes=4100002", &canaries).is_ok());
    assert!(scan(b"steam_account=10000", &canaries).is_err());
}

#[test]
fn runtime_canaries_read_only_the_supplied_steam_roots() {
    let d = tempfile::tempdir().unwrap();
    let steam = d.path().join("steam");
    for account in ["0", "123456789"] {
        fs::create_dir_all(steam.join("userdata").join(account)).unwrap();
    }
    let root = d.path().join("root");
    let none = runtime_canaries(&root, &[]);
    assert_eq!(none[0], root.to_string_lossy());
    assert!(
        none.iter()
            .all(|v| !v.contains("userdata") && !v.starts_with("7656119"))
    );
    let found = runtime_canaries(&root, std::slice::from_ref(&steam));
    for expected in [
        steam.to_string_lossy().into_owned(),
        "userdata/0".into(),
        "[U:1:0]".into(),
        "[U:1:0:".into(),
        "76561197960265728".into(),
        "123456789".into(),
        "76561198083722517".into(),
    ] {
        assert!(found.contains(&expected), "{expected}");
    }
}

pub fn runtime_canaries(root: &Path, steam: &[PathBuf]) -> Vec<String> {
    let mut values = vec![root.to_string_lossy().into_owned()];
    for k in ["USERNAME", "USERPROFILE", "COMPUTERNAME"] {
        if let Ok(s) = std::env::var(k)
            && include_canary(k, &s)
        {
            values.push(s)
        }
    }
    for steam in steam {
        values.push(steam.to_string_lossy().into_owned());
        if let Ok(ids) = steam_shortcut::accounts(steam) {
            values.extend(ids.into_iter().flat_map(account_canaries))
        }
    }
    values
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrivacyRule {
    KnownPath,
    LocalAccount,
    SteamAccount,
    Credential,
    CustomCanary,
}

impl PrivacyRule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::KnownPath => "KnownPath",
            Self::LocalAccount => "LocalAccount",
            Self::SteamAccount => "SteamAccount",
            Self::Credential => "Credential",
            Self::CustomCanary => "CustomCanary",
        }
    }
}

struct PrivacyPolicy {
    known_paths: Vec<String>,
    local_accounts: Vec<String>,
    steam_markers: Vec<String>,
    steam_bare_ids: Vec<String>,
    credentials: Vec<String>,
    custom_canaries: Vec<String>,
}

fn normalize_path_for_privacy(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/").to_ascii_lowercase();
    while let Some(rest) = s.strip_prefix("//?/") {
        s = rest.to_owned();
    }
    while let Some(rest) = s.strip_prefix("//./") {
        s = rest.to_owned();
    }
    s.trim_end_matches('/').to_owned()
}

fn is_steam64_token(s: &str) -> bool {
    s.len() == 17 && s.starts_with("7656119") && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_identifier_canary(s: &str) -> bool {
    s.len() >= 2
        && !s.contains(['/', '\\', ':', '@', '='])
        && !s.chars().any(char::is_whitespace)
}

impl PrivacyPolicy {
    fn from_canaries(extra: &[&str]) -> Self {
        let mut policy = Self {
            known_paths: Vec::new(),
            local_accounts: Vec::new(),
            steam_markers: Vec::new(),
            steam_bare_ids: Vec::new(),
            credentials: Vec::new(),
            custom_canaries: Vec::new(),
        };
        for raw in extra {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let norm = lower.replace('\\', "/");
            if lower.contains("privacy_canary")
                || lower.contains('@')
                || lower.contains("bearer ")
                || lower.contains("token=")
                || lower.contains("password=")
                || lower.contains("secret=")
                || lower.contains("api_key=")
            {
                policy.credentials.push(lower);
            } else if is_steam64_token(trimmed) {
                policy.steam_markers.push(lower);
            } else if norm.starts_with("userdata/")
                && norm["userdata/".len()..]
                    .bytes()
                    .all(|b| b.is_ascii_digit())
                && !norm["userdata/".len()..].is_empty()
            {
                policy.steam_markers.push(norm);
            } else if norm.starts_with("[u:1:") {
                policy.steam_markers.push(norm);
            } else if trimmed.len() >= 5 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
                policy.steam_bare_ids.push(lower);
            } else if trimmed.contains(['/', '\\'])
                || (trimmed.len() >= 2
                    && trimmed.as_bytes()[0].is_ascii_alphabetic()
                    && trimmed.as_bytes()[1] == b':')
            {
                let p = normalize_path_for_privacy(trimmed);
                if p.len() >= 3 {
                    policy.known_paths.push(p);
                }
            } else if is_identifier_canary(trimmed) {
                policy.local_accounts.push(lower);
            } else {
                policy.custom_canaries.push(lower);
            }
        }
        policy
    }
}

fn has_version_prefix_before(hay: &str, pos: usize) -> bool {
    static VER_SUFFIX: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)(?:^|[^a-z0-9_])v?\d+\.\d+(?:\.\d+)?(?:-[a-z0-9._-]+)?[-_]$")
            .unwrap()
    });
    VER_SUFFIX.is_match(&hay[..pos])
}

fn has_identity_prefix_before(hay: &str, pos: usize) -> bool {
    static ID_PREFIX: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            r#"(?i)(?:(?:/(?:[u]sers|[h]ome)/)|(?:\\(?:[u]sers|[h]ome)\\)|(?:\\\\)|(?:\b(?:user|username|owner|host|hostname|computer|computername|login|profile|account)\s*[=:]\s*["']?))$"#,
        )
        .unwrap()
    });
    ID_PREFIX.is_match(&hay[..pos])
}

fn has_steam_account_prefix_before(hay: &str, pos: usize) -> bool {
    static STEAM_PREFIX: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            r#"(?i)(?:userdata[\\/]|\[u:1:|\b(?:steam|steamid|steam_id|steam_account|steamaccount|account|account_id|accountid|userid|user_id|friendcode|friend_code|partner|persona)\s*(?:[=:/\\]|\s+)\s*["']?)$"#,
        )
        .unwrap()
    });
    STEAM_PREFIX.is_match(&hay[..pos])
}

fn matches_local_account(hay: &str, acct: &str) -> bool {
    let generic = generic_username(acct);
    if !acct.is_ascii() {
        let lower_hay = hay.to_lowercase();
        let lower_acct = acct.to_lowercase();
        if !lower_hay.contains(&lower_acct) {
            return false;
        }
        return !generic;
    }
    let (h, n) = (hay.as_bytes(), acct.as_bytes());
    let mut i = 0;
    while i + n.len() <= h.len() {
        if h[i..i + n.len()].eq_ignore_ascii_case(n) {
            let left_ok = i == 0 || !is_word_byte(h[i - 1]);
            let right_ok = i + n.len() == h.len() || !is_word_byte(h[i + n.len()]);
            if left_ok && right_ok {
                if generic {
                    if has_identity_prefix_before(hay, i) {
                        return true;
                    }
                } else if !has_version_prefix_before(hay, i) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn matches_bare_steam_id(hay: &str, id: &str) -> bool {
    let (h, n) = (hay.as_bytes(), id.as_bytes());
    let mut i = 0;
    while i + n.len() <= h.len() {
        if &h[i..i + n.len()] == n {
            let left_ok = i == 0 || !h[i - 1].is_ascii_digit();
            let right_ok = i + n.len() == h.len() || !h[i + n.len()].is_ascii_digit();
            if left_ok && right_ok && has_steam_account_prefix_before(hay, i) {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn matches_digit_bounded(hay: &str, digits: &str) -> bool {
    let (h, n) = (hay.as_bytes(), digits.as_bytes());
    let mut i = 0;
    while i + n.len() <= h.len() {
        if &h[i..i + n.len()] == n {
            let left_ok = i == 0 || !h[i - 1].is_ascii_digit();
            let right_ok = i + n.len() == h.len() || !h[i + n.len()].is_ascii_digit();
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn scan_text_value(
    text: &str,
    field_is_schema_safe: bool,
    policy: &PrivacyPolicy,
) -> std::result::Result<(), PrivacyRule> {
    static REFRESH_RATE_RE: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"\b\d+x\d+@\d+(?:\.\d+)?[Hh][Zz]\b").unwrap());
    static BEARER_CRED_RE: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?i)\bbearer\s+\S+").unwrap());
    static SECRET_KV_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            r"(?i)(?:^|[^a-z0-9_])(?:[a-z0-9_]+_)?(?:token|password|passwd|secret|api_key|apikey)\s*=\s*\S+",
        )
        .unwrap()
    });
    static PERSONAL_HOME_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            r#"(?i)(?:^|[^a-z0-9_<]|/(?:device/harddiskvolume[^/\s"'<>|,;)\]}]*|mnt/[a-z]|cygdrive/[a-z]))/(?:[u]sers|[h]ome)/([^/\s"'<>|,;)\]}]+)"#,
        )
        .unwrap()
    });
    static WIN_DRIVE_PATH_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r#"(?i)(?:^|[^a-z0-9_])[a-z]:/[^\s"'<>|,;)\]}]+"#).unwrap()
    });
    static UNC_PATH_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            r#"(?i)(?:^|[\s"'(=,;:{\[])\\\\(?:\?\\)?[a-z0-9._-]+\\[^\s"'<>|,;)\]}]+"#,
        )
        .unwrap()
    });
    static STEAM64_BOUNDED_RE: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?:^|[^0-9])7656119\d{10}(?:$|[^0-9])").unwrap());
    static STEAM_USERDATA_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)(?:^|[^a-z0-9_])userdata/\d+(?:$|[^0-9])").unwrap()
    });
    static STEAM3_TOKEN_RE: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?i)\[u:1:\d+(?::\d*)?\]?").unwrap());

    let lower = text.to_lowercase();
    let canonical = lower.replace('\\', "/");
    let canonical_no_ext = canonical.replace("//?/", "").replace("//./", "");

    // 1. Credentials & explicit privacy canary
    if lower.contains("privacy_canary")
        || BEARER_CRED_RE.is_match(text)
        || SECRET_KV_RE.is_match(text)
    {
        return Err(PrivacyRule::Credential);
    }
    if text.contains('@') {
        let without_refresh = REFRESH_RATE_RE.replace_all(text, "");
        if without_refresh.contains('@') {
            return Err(PrivacyRule::Credential);
        }
    }
    for cred in &policy.credentials {
        if lower.contains(cred) {
            return Err(PrivacyRule::Credential);
        }
    }

    // 2. Known / personal paths
    for cap in PERSONAL_HOME_RE.captures_iter(&canonical_no_ext) {
        let seg = cap.get(1).map_or("", |m| m.as_str());
        if !matches!(seg, "<users>" | "<home>" | "<user>" | "<redacted>") {
            return Err(PrivacyRule::KnownPath);
        }
    }
    if WIN_DRIVE_PATH_RE.is_match(&canonical_no_ext) || UNC_PATH_RE.is_match(text) {
        return Err(PrivacyRule::KnownPath);
    }
    for path in &policy.known_paths {
        if canonical_no_ext.contains(path) {
            return Err(PrivacyRule::KnownPath);
        }
    }

    if field_is_schema_safe {
        return Ok(());
    }

    // 3. Steam account tokens & account-boundary bare IDs
    if STEAM64_BOUNDED_RE.is_match(text)
        || STEAM_USERDATA_RE.is_match(&canonical)
        || STEAM3_TOKEN_RE.is_match(text)
    {
        return Err(PrivacyRule::SteamAccount);
    }
    for marker in &policy.steam_markers {
        if is_steam64_token(marker) {
            if matches_digit_bounded(text, marker) {
                return Err(PrivacyRule::SteamAccount);
            }
        } else if canonical.contains(marker) {
            return Err(PrivacyRule::SteamAccount);
        }
    }
    for bare in &policy.steam_bare_ids {
        if matches_bare_steam_id(text, bare) {
            return Err(PrivacyRule::SteamAccount);
        }
    }

    // 4. Local accounts (username / hostname) at identity/word boundaries
    for acct in &policy.local_accounts {
        if matches_local_account(text, acct) {
            return Err(PrivacyRule::LocalAccount);
        }
    }

    // 5. Caller-supplied custom canaries
    for custom in &policy.custom_canaries {
        if lower.contains(custom) || canonical.contains(&custom.replace('\\', "/")) {
            return Err(PrivacyRule::CustomCanary);
        }
    }
    Ok(())
}

fn is_schema_safe_json_field(entry_name: &str, key_path: &str, value: &str) -> bool {
    match (entry_name, key_path) {
        ("build.json", "launcher") => {
            !value.is_empty()
                && value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        }
        ("build.json", "release") => issue_url(value, 1).is_ok(),
        ("build.json", "sha256") => larp_settings::hash(value),
        ("logs/session.json" | "logs/session.json.prev", "build") => issue_url(value, 1).is_ok(),
        ("logs/session.json" | "logs/session.json.prev", "sha256") => larp_settings::hash(value),
        ("logs/session.json" | "logs/session.json.prev", "launch_id") => {
            !value.is_empty()
                && value.len() <= 64
                && value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        }
        ("logs/session.json" | "logs/session.json.prev", "cpu_variant") => {
            matches!(value, "x86-64-v3" | "znver5" | "alderlake" | "native")
        }
        ("logs/session.json" | "logs/session.json.prev", "image") => {
            !value.contains(['/', '\\', ':'])
                && value.ends_with(".exe")
                && value.len() <= 64
        }
        (_, path)
            if (path.ends_with("sha256")
                || path.starts_with("output_sha256.")
                || path.starts_with("input_sha256."))
                && larp_settings::hash(value) =>
        {
            true
        }
        _ => false,
    }
}

fn is_steam_account_json_key(key_path: &str) -> bool {
    let leaf = key_path.rsplit('.').next().unwrap_or(key_path);
    matches!(
        leaf.to_ascii_lowercase().as_str(),
        "steam_id" | "steamid" | "steam_account" | "steamaccount" | "account_id" | "accountid"
    )
}

fn scan_json_value(
    entry_name: &str,
    key_path: &str,
    val: &Value,
    policy: &PrivacyPolicy,
) -> std::result::Result<(), PrivacyRule> {
    match val {
        Value::Null | Value::Bool(_) => Ok(()),
        Value::Number(num) => {
            if let Some(n) = num.as_u64() {
                if (76_561_190_000_000_000..=76_561_199_999_999_999).contains(&n) {
                    return Err(PrivacyRule::SteamAccount);
                }
                if is_steam_account_json_key(key_path) {
                    let s = n.to_string();
                    if policy.steam_bare_ids.iter().any(|id| id == &s) {
                        return Err(PrivacyRule::SteamAccount);
                    }
                }
            }
            Ok(())
        }
        Value::String(s) => {
            let safe = is_schema_safe_json_field(entry_name, key_path, s);
            if !safe && is_steam_account_json_key(key_path) {
                let trimmed = s.trim();
                if policy.steam_bare_ids.iter().any(|id| id == trimmed) {
                    return Err(PrivacyRule::SteamAccount);
                }
            }
            scan_text_value(s, safe, policy)
        }
        Value::Array(items) => {
            for item in items {
                scan_json_value(entry_name, key_path, item, policy)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                let child = if key_path.is_empty() {
                    k.clone()
                } else {
                    format!("{key_path}.{k}")
                };
                if !is_schema_safe_json_field(entry_name, &child, "") {
                    scan_text_value(k, false, policy)?;
                }
                scan_json_value(entry_name, &child, v, policy)?;
            }
            Ok(())
        }
    }
}

pub(crate) fn scan_entry(
    entry_name: &str,
    data: &[u8],
    extra: &[&str],
) -> std::result::Result<(), PrivacyRule> {
    let Ok(text) = std::str::from_utf8(data) else {
        return Err(PrivacyRule::CustomCanary);
    };
    let policy = PrivacyPolicy::from_canaries(extra);
    if entry_name.ends_with(".json")
        && let Ok(val) = serde_json::from_str::<Value>(text)
    {
        return scan_json_value(entry_name, "", &val, &policy);
    }
    scan_text_value(text, false, &policy)
}

fn scan(b: &[u8], extra: &[&str]) -> Result<()> {
    let _ = std::str::from_utf8(b)?;
    match scan_entry("<inline>", b, extra) {
        Ok(()) => Ok(()),
        Err(rule) => bail!("report blocked by privacy check (rule={})", rule.as_str()),
    }
}

fn metrics(path: &Path, fields: &[&str]) -> Result<Option<serde_json::Map<String, Value>>> {
    clean(path)?;
    if !path.try_exists()? {
        return Ok(None);
    }
    let v: Value = parse(&read(path, LOG)?)?;
    let mut out = serde_json::Map::new();
    for k in fields {
        let x = &v[k];
        if x.is_u64() || x.is_boolean() {
            out.insert((*k).into(), x.clone());
        }
    }
    Ok((!out.is_empty()).then_some(out))
}

fn is_path_like_override(key: &str, val: &str) -> bool {
    let ku = key.to_ascii_uppercase();
    let key_is_path = [
        "_DIR", "_PATH", "_DLL", "_FILE", "_LOG", "_ROOT", "_EXE", "_BIN", "_HOME", "_SHOTS",
    ]
    .iter()
    .any(|suf| ku.ends_with(suf));
    key_is_path
        || val.contains('\\')
        || val.contains('/')
        || val.contains(":/")
        || val.contains('@')
}

fn scrub_lmb_config(cfg: &LmbConfig, redactor: &Redactor) -> LmbConfig {
    let mut scrubbed = cfg.clone();
    if !scrubbed.meta.game_dir.trim().is_empty() {
        scrubbed.meta.game_dir = "<redacted>".into();
    }
    if !scrubbed.meta.cache_dir.trim().is_empty() {
        scrubbed.meta.cache_dir = "<redacted>".into();
    }
    for (k, v) in &mut scrubbed.overrides {
        if is_path_like_override(k, v) {
            *v = "<redacted>".into();
        } else {
            *v = redactor.text(v);
        }
    }
    scrubbed
}

fn parse_flat_toml(text: &str) -> Map<String> {
    let mut out = Map::new();
    let mut section = String::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_owned();
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().trim_matches('"');
            let val = v.trim();
            if key.is_empty() {
                continue;
            }
            let full = if section.is_empty() {
                key.to_owned()
            } else {
                format!("{section}.{key}")
            };
            out.insert(full, val.to_owned());
        }
    }
    out
}

fn parse_toml_scalar(raw: &str) -> Value {
    let t = raw.trim();
    if t == "true" {
        return Value::Bool(true);
    }
    if t == "false" {
        return Value::Bool(false);
    }
    if let Ok(n) = t.parse::<i64>() {
        return Value::Number(n.into());
    }
    if t.starts_with('"')
        && t.ends_with('"')
        && t.len() >= 2
        && let Ok(s) = serde_json::from_str::<String>(t)
    {
        return Value::String(s);
    }
    Value::String(t.trim_matches('"').to_owned())
}

fn synthesize_settings_diff(scrubbed_toml: &str) -> serde_json::Map<String, Value> {
    let def_map = parse_flat_toml(&LmbConfig::default().serialize());
    let cur_map = parse_flat_toml(scrubbed_toml);
    let mut diff = serde_json::Map::new();
    for (k, v) in &cur_map {
        if def_map.get(k) != Some(v) {
            diff.insert(k.clone(), parse_toml_scalar(v));
        }
    }
    for k in def_map.keys() {
        if !cur_map.contains_key(k) {
            diff.insert(k.clone(), Value::Null);
        }
    }
    diff
}

fn scrub_session_json(v: &Value, redactor: &Redactor) -> Value {
    let mut out = serde_json::Map::new();
    for key in [
        "build",
        "cpu_variant",
        "image",
        "sha256",
        "custom_frame_rate",
        "launch_id",
    ] {
        if let Some(s) = v.get(key).and_then(Value::as_str) {
            out.insert(key.into(), Value::String(redactor.text(s)));
        }
    }
    for key in ["start", "exit_code"] {
        if let Some(n) = v.get(key).and_then(Value::as_i64) {
            out.insert(key.into(), Value::Number(n.into()));
        }
    }
    for key in ["pending", "spawn_failed", "mods_active", "clean_launch"] {
        if let Some(b) = v.get(key).and_then(Value::as_bool) {
            out.insert(key.into(), Value::Bool(b));
        }
    }
    if let Some(arr) = v.get("warnings").and_then(Value::as_array) {
        let cleaned: Vec<Value> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(|w| Value::String(redactor.text(w)))
            .collect();
        out.insert("warnings".into(), Value::Array(cleaned));
    }
    Value::Object(out)
}

fn parse_pacing_value(raw: &str) -> Option<Value> {
    let v = trim_token(raw);
    if v.is_empty() || v.len() > 48 {
        return None;
    }
    if v == "true" {
        return Some(Value::Bool(true));
    }
    if v == "false" {
        return Some(Value::Bool(false));
    }
    if let Ok(n) = v.parse::<u64>() {
        return Some(Value::Number(n.into()));
    }
    if v.bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Some(Value::String(v.to_owned()));
    }
    None
}

fn parse_pacing_kv(tokens: &[&str]) -> serde_json::Map<String, Value> {
    let mut kv = serde_json::Map::new();
    for &tok in tokens {
        let Some((k, v)) = trim_token(tok).split_once('=') else {
            continue;
        };
        let keep = matches!(
            k,
            "R" | "generator"
                | "backend"
                | "base"
                | "shown"
                | "base_cap"
                | "shown_cap"
                | "interval_us"
                | "on"
                | "tearing"
                | "vrr"
                | "frame"
                | "grace"
                | "untagged_streak"
                | "reason"
                | "target"
                | "multiplier"
                | "mode"
                | "active"
                | "supported"
        );
        if keep && let Some(parsed) = parse_pacing_value(v) {
            kv.insert(k.to_owned(), parsed);
        }
    }
    kv
}

fn synthesize_pacing(
    legacy_metrics: Option<serde_json::Map<String, Value>>,
    log_texts: &[&str],
) -> Option<Value> {
    let mut out = legacy_metrics.unwrap_or_default();
    let mut last_boot: Option<serde_json::Map<String, Value>> = None;
    let mut last_cap: Option<serde_json::Map<String, Value>> = None;
    let mut transitions: Vec<Value> = Vec::new();
    let mut transition_count: u64 = 0;

    for text in log_texts {
        for line in text.lines() {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            for (idx, &raw_tok) in tokens.iter().enumerate() {
                let event = trim_token(raw_tok).trim_end_matches(':');
                match event {
                    "fg_boot" => {
                        let kv = parse_pacing_kv(&tokens[idx + 1..]);
                        if !kv.is_empty() {
                            last_boot = Some(kv);
                        }
                        break;
                    }
                    "fg_cap" => {
                        let kv = parse_pacing_kv(&tokens[idx + 1..]);
                        if !kv.is_empty() {
                            last_cap = Some(kv);
                        }
                        break;
                    }
                    "fg_transition" | "fg_transition_failed" => {
                        let mut kv = parse_pacing_kv(&tokens[idx + 1..]);
                        kv.insert("event".into(), Value::String(event.to_owned()));
                        transition_count += 1;
                        if transitions.len() >= 32 {
                            transitions.remove(0);
                        }
                        transitions.push(Value::Object(kv));
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    if let Some(boot) = last_boot {
        out.insert("fg_boot".into(), Value::Object(boot));
    }
    if let Some(cap) = last_cap {
        out.insert("fg_cap".into(), Value::Object(cap));
    }
    if transition_count > 0 {
        out.insert(
            "transition_count".into(),
            Value::Number(transition_count.into()),
        );
        out.insert("recent_transitions".into(), Value::Array(transitions));
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

fn cache_dir_stats(dir: &Path) -> Option<(u64, u64)> {
    if clean(dir).is_err() || !dir.is_dir() {
        return None;
    }
    let mut stack = vec![dir.to_path_buf()];
    let mut files = 0u64;
    let mut bytes = 0u64;
    let mut visited = 0usize;
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            visited += 1;
            if visited > MAX_CACHE_WALK {
                return Some((files, bytes));
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_file() {
                files += 1;
                if let Ok(m) = entry.metadata() {
                    bytes = bytes.saturating_add(m.len());
                }
            } else if ft.is_dir() {
                stack.push(entry.path());
            }
        }
    }
    Some((files, bytes))
}

fn build_system_json(hw: Option<&discover::Hardware>, redactor: &Redactor) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("os".into(), Value::String(std::env::consts::OS.into()));
    obj.insert("arch".into(), Value::String(std::env::consts::ARCH.into()));
    obj.insert(
        "logical_cpus".into(),
        match std::thread::available_parallelism().ok().map(|n| n.get()) {
            Some(n) => Value::Number((n as u64).into()),
            None => Value::Null,
        },
    );
    if let Some(hw) = hw {
        if let Some(gpu) = hw.gpu.as_deref() {
            obj.insert("gpu".into(), Value::String(redactor.text(gpu)));
        }
        obj.insert("vendor".into(), Value::String(hw.vendor_name().into()));
        if let Some(vid) = hw.vendor {
            obj.insert("vendor_id".into(), Value::Number(u64::from(vid).into()));
        }
        obj.insert("gpu_arch".into(), Value::String(hw.arch_name().into()));
        if let Some(vram) = hw.dedicated_mib {
            obj.insert("dedicated_mib".into(), Value::Number((vram as u64).into()));
        }
        if let Some(drv) = hw.driver_version.as_deref() {
            obj.insert("driver_version".into(), Value::String(redactor.text(drv)));
        }
        obj.insert("ram_mib".into(), Value::Number(hw.ram_mib.into()));
        if let Some(pf) = hw.pagefile_mib {
            obj.insert("pagefile_mib".into(), Value::Number(pf.into()));
        }
        if let Some(hags) = hw.hags_enabled {
            obj.insert("hags_enabled".into(), Value::Bool(hags));
        }
        if let Some(dev) = hw.developer_mode {
            obj.insert("developer_mode".into(), Value::Bool(dev));
        }
        for (key, state) in [
            ("vbs_enabled", hw.vbs_enabled),
            ("hvci_enabled", hw.hvci_enabled),
            ("power_saver_active", hw.power_saver_active),
        ] {
            if let Some(enabled) = state {
                obj.insert(key.into(), Value::Bool(enabled));
            }
        }
        let monitors: Vec<Value> = hw
            .monitors
            .iter()
            .map(|m| {
                json!({
                    "index": m.index,
                    "device": sanitize_device_name(&m.device, redactor),
                    "name": redactor.text(&m.name),
                    "width": m.width,
                    "height": m.height,
                    "refresh": m.refresh,
                    "primary": m.primary,
                    "hdr_capable": m.hdr_capable,
                })
            })
            .collect();
        obj.insert("monitors".into(), Value::Array(monitors));
    }
    Value::Object(obj)
}

fn is_full_path(text: &str) -> bool {
    let bytes = text.as_bytes();
    text.starts_with(['/', '\\'])
        || (bytes.len() > 2
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && matches!(bytes[2], b'/' | b'\\'))
}

fn scrub_paths(value: &Value, redactor: &Redactor) -> Value {
    let text = |raw: &str| {
        if is_full_path(raw) {
            "<path>".to_owned()
        } else {
            redactor.text(raw)
        }
    };
    match value {
        Value::String(raw) => text(raw).into(),
        Value::Array(items) => items
            .iter()
            .map(|item| scrub_paths(item, redactor))
            .collect(),
        Value::Object(fields) => fields
            .iter()
            .map(|(key, field)| (text(key), scrub_paths(field, redactor)))
            .collect(),
        other => other.clone(),
    }
}

fn add_native_install(
    root: &Path,
    redactor: &Redactor,
    canaries: &[&str],
    entries: &mut Map<Vec<u8>>,
) -> Result<()> {
    use native_setup::{GENERATIONS, JOURNAL_FILE, NativeNames};
    let names = NativeNames::of_install(root);
    let present = |name: &str| root.join(name).is_file();
    if ![JOURNAL_FILE, names.manifest, names.exe]
        .into_iter()
        .any(present)
    {
        return Ok(());
    }
    for name in [JOURNAL_FILE, names.manifest] {
        if let Ok(bytes) = read(&root.join(name), LOG)
            && let Ok(value) = parse::<Value>(&bytes)
            && let Ok(scrubbed) = canonical(&scrub_paths(&value, redactor))
            && scan_entry(name, &scrubbed, canaries).is_ok()
        {
            entries.insert(name.into(), scrubbed);
        }
    }
    let layout = native_setup::inspect_layout(root);
    entries.insert(
        "native-install.json".into(),
        canonical(&json!({
            "converted": layout.is_converted(),
            "missing_files": layout.missing,
            "missing_tools": layout.missing_tools,
            "shader_baker": layout.shader_baker,
            "txp_count": layout.textures.packs.len(),
            "txp_bytes": layout.textures.bytes,
            "dstorage_dll": present(native_setup::DIRECT_STORAGE_DLLS[0]),
            "dstoragecore_dll": present(native_setup::DIRECT_STORAGE_DLLS[1]),
            "d3d12core_dll": layout.agility,
        }))?,
    );
    let startup_logs = GENERATIONS.map(|names| (names.startup_log, root.join(names.startup_log)));
    let setup_log = (
        native_setup::SETUP_LOG,
        root.join("logs").join(native_setup::SETUP_LOG),
    );
    for (name, path) in startup_logs.into_iter().chain([setup_log]) {
        if path.is_file() {
            let (text, _) = sanitize(&tail(&path)?, redactor);
            entries.insert(format!("logs/{name}"), text.into_bytes());
        }
    }
    Ok(())
}

struct SessionFiles {
    session: PathBuf,
    play_log: PathBuf,
    play_log_err: PathBuf,
    include_prev: bool,
}

fn session_launch_id(path: &Path) -> Option<String> {
    if clean(path).is_err() || !path.is_file() {
        return None;
    }
    let raw = read(path, 65536).ok()?;
    let val = parse::<Value>(&raw).ok()?;
    val["launch_id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn resolve_session_files(logs: &Path, target_launch_id: Option<&str>) -> SessionFiles {
    let current = SessionFiles {
        session: logs.join("session.json"),
        play_log: logs.join("play.log"),
        play_log_err: logs.join("play.log.err"),
        include_prev: true,
    };
    let Some(want) = target_launch_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return current;
    };
    if session_launch_id(&current.session).as_deref() == Some(want) {
        return current;
    }
    let prev_session = logs.join("session.json.prev");
    if session_launch_id(&prev_session).as_deref() == Some(want) {
        return SessionFiles {
            session: prev_session,
            play_log: logs.join("play.log.prev"),
            play_log_err: logs.join("play.log.err.prev"),
            include_prev: false,
        };
    }
    let crashed_dir = logs.join("crashed-session");
    let crashed_session = crashed_dir.join("session.json");
    if session_launch_id(&crashed_session).as_deref() == Some(want) {
        return SessionFiles {
            session: crashed_session,
            play_log: crashed_dir.join("play.log"),
            play_log_err: crashed_dir.join("play.log.err"),
            include_prev: false,
        };
    }
    current
}

pub fn build(plan: ReportPlan<'_>) -> Result<PathBuf> {
    build_for_launch(plan, None)
}

pub fn build_for_launch(
    plan: ReportPlan<'_>,
    target_launch_id: Option<&str>,
) -> Result<PathBuf> {
    let redactor = Redactor::for_root(plan.root);
    build_with_redactor(plan, target_launch_id, redactor)
}

fn build_with_redactor(
    plan: ReportPlan<'_>,
    target_launch_id: Option<&str>,
    redactor: Redactor,
) -> Result<PathBuf> {
    let root = plan.root;
    clean(root)?;
    let logs = inside(root, Path::new("logs"))?;
    let session_files = resolve_session_files(&logs, target_launch_id);
    let mut entries = Map::<Vec<u8>>::new();
    let mut crash = None;
    let mut play_log_err_clean = String::new();
    let mut play_log_clean = String::new();

    for (entry_name, p, is_primary) in [
        ("logs/play.log", session_files.play_log.clone(), true),
        ("logs/play.log.err", session_files.play_log_err.clone(), true),
        ("logs/system.log", logs.join("system.log"), true),
        ("logs/launcher.log", logs.join("launcher.log"), true),
        ("logs/plugins.log", logs.join("plugins.log"), true),
        (
            "logs/pipelines-in-flight.txt",
            logs.join("pipelines-in-flight.txt"),
            true,
        ),
        ("logs/session.log", logs.join("session.log"), true),
    ] {
        clean(&p)?;
        if !p.try_exists()? {
            continue;
        }
        let (s, n) = sanitize(&tail(&p)?, &redactor);
        if is_primary {
            crash = n.or(crash);
        }
        if entry_name == "logs/play.log.err" {
            play_log_err_clean = s.clone();
        } else if entry_name == "logs/play.log" {
            play_log_clean = s.clone();
        }
        entries.insert(entry_name.into(), s.into_bytes());
    }

    if session_files.include_prev {
        for prev_name in ["play.log.prev", "play.log.err.prev"] {
            let p = logs.join(prev_name);
            if clean(&p).is_ok() && p.try_exists().unwrap_or(false) {
                let (s, _) = sanitize(&tail(&p)?, &redactor);
                entries.insert(format!("logs/{prev_name}"), s.into_bytes());
            }
        }
        let prev_session = logs.join("session.json.prev");
        if clean(&prev_session).is_ok()
            && prev_session.try_exists().unwrap_or(false)
            && let Ok(raw) = read(&prev_session, 65536)
            && let Ok(v) = parse::<Value>(&raw)
        {
            let scrubbed_prev = scrub_session_json(&v, &redactor);
            entries.insert("logs/session.json.prev".into(), canonical(&scrubbed_prev)?);
        }
    }

    add_native_install(root, &redactor, plan.canaries, &mut entries)?;

    // Include data/<8-hex-title-id>/crashes.log when present.
    let data_dir = inside(root, Path::new("data"))?;
    if data_dir.try_exists()? && clean(&data_dir).is_ok() && data_dir.is_dir() {
        let mut tids: Vec<String> = fs::read_dir(&data_dir)?
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_str()?.to_owned();
                (name.len() == 8 && name.bytes().all(|b| b.is_ascii_hexdigit())).then_some(name)
            })
            .collect();
        tids.sort();
        for tid in tids {
            let crashes_path = data_dir.join(&tid).join("crashes.log");
            if clean(&crashes_path).is_ok() && crashes_path.try_exists().unwrap_or(false) {
                let (s, n) = sanitize(&tail(&crashes_path)?, &redactor);
                crash = n.or(crash);
                entries.insert(format!("data/{tid}/crashes.log"), s.into_bytes());
            }
        }
    }

    // Include scrubbed logs/prewarm-progress.json when present.
    let mut prewarm_obj: Option<serde_json::Map<String, Value>> = None;
    let prewarm_path = logs.join("prewarm-progress.json");
    clean(&prewarm_path)?;
    if prewarm_path.try_exists()?
        && let Ok(v) = parse::<Value>(&read(&prewarm_path, 65536)?)
    {
        let mut scrubbed = serde_json::Map::new();
        if let Some(phase) = v.get("phase").and_then(Value::as_str) {
            scrubbed.insert("phase".into(), Value::String(redactor.text(phase)));
        }
        for key in ["done", "total", "pid"] {
            if let Some(n) = v.get(key).and_then(Value::as_u64) {
                scrubbed.insert(key.into(), Value::Number(n.into()));
            }
        }
        if let Some(msg) = v.get("message").and_then(Value::as_str) {
            scrubbed.insert("message".into(), Value::String(redactor.text(msg)));
        }
        entries.insert(
            "logs/prewarm-progress.json".into(),
            canonical(&Value::Object(scrubbed.clone()))?,
        );
        prewarm_obj = Some(scrubbed);
    }

    // Parse and include scrubbed logs/session.json + build.json version reporting.
    let mut release = json!({"launcher": env!("CARGO_PKG_VERSION")});
    let session = session_files.session;
    clean(&session)?;
    if session.try_exists()? {
        let v: Value = parse(&read(&session, 65536)?)?;
        if let Some(b) = v["build"].as_str().filter(|v| issue_url(v, 1).is_ok()) {
            release["release"] = b.into();
        }
        if let Some(h) = v["sha256"].as_str().filter(|h| larp_settings::hash(h)) {
            release["sha256"] = h.into();
        }
        if let Some(n) = v["exit_code"].as_i64().and_then(|v| code(&v.to_string())) {
            crash = Some(n);
        }
        let scrubbed_session = scrub_session_json(&v, &redactor);
        entries.insert("logs/session.json".into(), canonical(&scrubbed_session)?);
    }
    if release.get("release").is_none() {
        if !plan.version.is_empty() && issue_url(plan.version, 1).is_ok() {
            release["release"] = plan.version.into();
        } else if let Ok(vp) = inside(root, Path::new("bin/version.json"))
            && vp.try_exists().unwrap_or(false)
            && let Ok(v) = parse::<Value>(&read(&vp, 65536)?)
            && let Some(b) = v["version"].as_str().filter(|v| issue_url(v, 1).is_ok())
        {
            release["release"] = b.into();
        }
    }

    // Load lmb.toml (if present), emit scrubbed lmb.toml + synthesized settings.diff.json.
    let lmb_path = inside(root, Path::new("lmb.toml"))?;
    let has_lmb = lmb_path.try_exists()?;
    let cfg_mods = if has_lmb {
        store::load_lmb(root).unwrap_or_default()
    } else {
        LmbConfig::default()
    };
    let mut settings_diff: Option<serde_json::Map<String, Value>> = None;
    if has_lmb {
        let scrubbed_cfg = scrub_lmb_config(&cfg_mods, &redactor);
        let scrubbed_toml = redactor.text(&scrubbed_cfg.serialize());
        settings_diff = Some(synthesize_settings_diff(&scrubbed_toml));
        entries.insert("lmb.toml".into(), scrubbed_toml.into_bytes());
    } else if let Some(legacy_diff) = metrics(
        &logs.join("settings.diff.json"),
        &["vsync", "no_tearing", "frame_rate", "sync_interval"],
    )? {
        settings_diff = Some(legacy_diff);
    }

    let mod_inv = mods::inventory::scan(root, &cfg_mods, None);
    let mut mods_summary = format!(
        "\n[mods]\nvise_state = {}\nvise_version = {}\nclean_launch = {}\nactive_mods = {}\n",
        mod_inv.vise.slug(),
        mod_inv
            .vise
            .version()
            .map(sanitize_mod_token)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "none".into()),
        cfg_mods.mods.clean_launch,
        mod_inv.active_count(),
    );
    for m in mod_inv.mods.iter().filter(|m| m.enabled) {
        let safe_n = sanitize_mod_token(&m.name);
        if safe_n.is_empty() {
            continue;
        }
        if let Some(sha) = &m.sha256_prefix {
            mods_summary.push_str(&format!("- {} {} sha256={}\n", m.kind.slug(), safe_n, sha));
        } else {
            mods_summary.push_str(&format!("- {} {}\n", m.kind.slug(), safe_n));
        }
    }
    if scan(mods_summary.as_bytes(), plan.canaries).is_err() {
        mods_summary = format!(
            "\n[mods]\nvise_state = {}\nclean_launch = {}\nactive_mods = {}\n",
            mod_inv.vise.slug(),
            cfg_mods.mods.clean_launch,
            mod_inv.active_count(),
        );
    }

    // Include scrubbed bin/vise.log and bin/ViceHook.log when present (strictly path/PII-free)
    for mod_log in ["vise.log", "ViceHook.log"] {
        if let Ok(p) = inside(root, &Path::new("bin").join(mod_log))
            && p.is_file()
            && let Ok(raw) = tail(&p)
        {
            let scrubbed = sanitize_mod_log(&raw, &redactor, plan.canaries);
            if !scrubbed.is_empty() && scan(scrubbed.as_bytes(), plan.canaries).is_ok() {
                entries.insert(format!("logs/{mod_log}"), scrubbed.into_bytes());
            }
        }
    }

    entries.insert(
        "summary.md".into(),
        format!(
            "# Launch report\n{}\n{}",
            crash.map_or("No recorded exit code.".into(), |n| format!(
                "0x{n:08X} {}",
                decode(
                    n,
                    plan.hardware
                        .map_or("unknown", discover::Hardware::vendor_name)
                )
            )),
            mods_summary
        )
        .into_bytes(),
    );
    entries.insert("build.json".into(), canonical(&release)?);
    entries.insert(
        "system.json".into(),
        canonical(&build_system_json(plan.hardware, &redactor))?,
    );

    // Synthesize cache-summary.json from legacy cache-status.json, prewarm-progress.json, and cache dir stats.
    let mut cache_summary = metrics(
        &logs.join("cache-status.json"),
        &["known_bytes", "prepared", "total", "complete", "elapsed_ms"],
    )?
    .unwrap_or_default();
    if let Some(pw) = &prewarm_obj {
        if let Some(phase) = pw.get("phase").cloned() {
            cache_summary.insert("phase".into(), phase);
        }
        let done = pw.get("done").and_then(Value::as_u64);
        let total = pw.get("total").and_then(Value::as_u64);
        if let Some(d) = done {
            cache_summary.insert("prepared".into(), Value::Number(d.into()));
        }
        if let Some(t) = total {
            cache_summary.insert("total".into(), Value::Number(t.into()));
        }
        let phase_done = pw
            .get("phase")
            .and_then(Value::as_str)
            .is_some_and(|p| matches!(p, "ready" | "window_ready" | "complete" | "done"));
        let complete = phase_done || matches!((done, total), (Some(d), Some(t)) if t > 0 && d >= t);
        cache_summary.insert("complete".into(), Value::Bool(complete));
    }
    let cache_dir_candidate = if !cfg_mods.meta.cache_dir.trim().is_empty() {
        PathBuf::from(cfg_mods.meta.cache_dir.trim())
    } else {
        root.join("cache")
    };
    if let Some((file_count, total_bytes)) = cache_dir_stats(&cache_dir_candidate) {
        cache_summary.insert("file_count".into(), Value::Number(file_count.into()));
        cache_summary.insert("total_bytes".into(), Value::Number(total_bytes.into()));
    }
    if !cache_summary.is_empty() {
        entries.insert(
            "cache-summary.json".into(),
            canonical(&Value::Object(cache_summary))?,
        );
    }

    // Synthesize pacing.json from legacy logs/pacing.json + fg_boot/fg_cap/fg_transition in logs.
    let legacy_pacing = metrics(&logs.join("pacing.json"), &["base", "shown", "interval_us"])?;
    let pacing_sources = if !play_log_err_clean.is_empty() {
        vec![play_log_err_clean.as_str(), play_log_clean.as_str()]
    } else {
        vec![play_log_clean.as_str()]
    };
    if let Some(pacing_val) = synthesize_pacing(legacy_pacing, &pacing_sources) {
        entries.insert("pacing.json".into(), canonical(&pacing_val)?);
    }

    if let Some(diff) = settings_diff {
        entries.insert(
            "settings.diff.json".into(),
            canonical(&Value::Object(diff))?,
        );
    }

    let blocked = if plan.include_save {
        save::load(root, &mut entries)?;
        Some(save::patterns(plan.canaries)?)
    } else {
        None
    };

    ensure!(entries.len() < u16::MAX as usize, "Too many report files");
    ensure!(
        entries.values().map(Vec::len).sum::<usize>() <= ZIP,
        "Report exceeds 16 MiB"
    );

    let check = |name: &str, data: &[u8]| -> Result<()> {
        if name.starts_with("save/") {
            let patterns = blocked.as_ref().context("Unexpected save entry")?;
            if let Err(err) = save::scan(name.as_bytes(), patterns)
                .and_then(|_| save::scan(data, patterns))
            {
                launch::launcher_log(
                    root,
                    &format!("report privacy check blocked entry={name} rule=SaveCanary"),
                );
                return Err(err);
            }
            Ok(())
        } else if let Err(rule) = scan_entry(name, data, plan.canaries) {
            launch::launcher_log(
                root,
                &format!(
                    "report privacy check blocked entry={name} rule={}",
                    rule.as_str()
                ),
            );
            bail!(
                "report blocked by privacy check (entry={name}, rule={})",
                rule.as_str()
            );
        } else {
            Ok(())
        }
    };
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in entries {
        check(&name, &data)?;
        zip.start_file(
            name,
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated),
        )?;
        zip.write_all(&data)?
    }
    let bytes = zip.finish()?.into_inner();
    ensure!(bytes.len() <= ZIP, "Report exceeds 16 MiB");
    let mut archive = zip::ZipArchive::new(Cursor::new(&bytes))?;
    for i in 0..archive.len() {
        let mut b = vec![];
        let mut entry = archive.by_index(i)?;
        entry.read_to_end(&mut b)?;
        check(entry.name(), &b)?
    }
    let dir = root.join("reports");
    clean(&dir)?;
    fs::create_dir_all(&dir)?;
    let now = time::OffsetDateTime::now_utc();
    let timestamp = format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        now.year(),
        now.month() as u8,
        now.day(),
        now.hour(),
        now.minute(),
        now.second()
    );
    let version = [
        plan.version,
        release["release"].as_str().unwrap_or(""),
        env!("CARGO_PKG_VERSION"),
    ]
    .into_iter()
    .filter_map(|v| v.split('-').next())
    .map(|v| v.trim_start_matches('v'))
    .find(|v| {
        !v.is_empty()
            && v.len() <= 32
            && v.split('.')
                .all(|part| !part.is_empty() && part.bytes().all(|c| c.is_ascii_digit()))
    })
    .context("Missing build version")?;
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    tmp.write_all(&bytes)?;
    tmp.as_file().sync_all()?;
    for i in 0..100 {
        let suffix = if i == 0 {
            String::new()
        } else {
            format!("-{i}")
        };
        let path = dir.join(format!(
            "larp-bug-report-v{version}-{timestamp}{suffix}.zip"
        ));
        match tmp.persist_noclobber(&path) {
            Ok(_) => return Ok(path),
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => tmp = e.file,
            Err(e) => return Err(e.into()),
        }
    }
    bail!("Too many reports in one second")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes() {
        for vendor in ["nvidia", "amd", "intel", "unknown"] {
            let removed = decode(0x887a0005, vendor);
            assert!(removed.contains("driver"), "{vendor}: {removed}");
            assert_eq!(removed.contains("NVIDIA"), vendor == "nvidia", "{removed}");
            assert!(decode(0x887a0006, vendor).contains("hung"));
        }
        assert!(decode(code("-1073741819").unwrap(), "amd").contains("Access violation"));
        assert!(decode(1, "amd").starts_with("Generic"));
        assert!(issue_url("v0.6.0", 1).unwrap().len() <= 1800);
        assert!(issue_url("v0.7.0-experimental", 1).is_ok());
        assert!(issue_url("v0.7.1_rc1", 1).is_ok());
        assert!(issue_url("", 1).is_err());
        assert!(issue_url("user@host", 1).is_err());
    }

    #[test]
    fn system_json_omits_unknown_windows_preflight_states() -> Result<()> {
        let d = tempfile::tempdir()?;
        let hw = discover::Hardware::default();
        let json = build_system_json(Some(&hw), &Redactor::for_root(d.path()));
        for key in ["vbs_enabled", "hvci_enabled", "power_saver_active"] {
            assert!(json.get(key).is_none(), "{key}");
        }
        Ok(())
    }

    #[test]
    fn privacy() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        fs::create_dir(root.join("logs")).unwrap();
        fs::write(
            root.join("logs/play.log"),
            b"fg_boot base=60 C:\\Users\\PRIVACY_CANARY\\title\nemail=a@b.com\nexit 1",
        )
        .unwrap();
        assert!(
            build(ReportPlan {
                include_save: false,
                version: "",
                root,
                canaries: &["base=60"],
                hardware: None,
            })
            .is_err()
        );
        assert!(!root.join("reports").exists());
        let p = build(ReportPlan {
            include_save: false,
            version: "",
            root,
            canaries: &["a@b.com"],
            hardware: None,
        })
        .unwrap();
        assert!(p.metadata().unwrap().len() < ZIP as u64);
    }

    #[test]
    fn bounded_tail() {
        let f = tempfile::NamedTempFile::new().unwrap();
        f.as_file().set_len(3 << 20).unwrap();
        assert_eq!(tail(f.path()).unwrap().len(), LOG as usize);
    }

    #[cfg(unix)]
    #[test]
    fn reject_link() {
        let d = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink("/tmp", d.path().join("logs")).unwrap();
        assert!(
            build(ReportPlan {
                include_save: false,
                version: "",
                root: d.path(),
                canaries: &[],
                hardware: None,
            })
            .is_err()
        );
    }

    #[test]
    fn end_to_end_v070_logs_hardware_metrics_and_prerelease_version() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("logs"))?;
        fs::create_dir_all(root.join("data/1234ABCD"))?;
        fs::create_dir_all(root.join("cache"))?;
        fs::write(root.join("cache/pso0.bin"), vec![0u8; 4096])?;

        let hw = discover::Hardware {
            ram_mib: 32768,
            gpu: Some("NVIDIA GeForce RTX 4080".into()),
            vendor: Some(0x10de),
            dedicated_mib: Some(16048),
            driver_version: Some("621.47".into()),
            gpu_arch: Some("ada".into()),
            pagefile_mib: Some(49152),
            hags_enabled: Some(true),
            developer_mode: Some(true),
            vbs_enabled: Some(true),
            hvci_enabled: Some(false),
            power_saver_active: Some(true),
            monitors: vec![discover::MonitorInfo {
                index: 1,
                device: r"\\.\DISPLAY1".into(),
                name: "ROG PG27AQDM".into(),
                width: 2560,
                height: 1440,
                refresh: 240,
                primary: true,
                hdr_capable: Some(true),
            }],
            ..Default::default()
        };

        let mut cfg = LmbConfig::default();
        cfg.apply_profile("high-end")?;
        cfg.meta.game_dir = r"C:\Users\AliceSecret\Games\Title".into();
        cfg.meta.cache_dir = r"D:\Users\AliceSecret\Cache".into();
        cfg.overrides
            .insert("LARP_DLSS_PATH".into(), r"C:\Users\AliceSecret\dlss".into());
        cfg.overrides
            .insert("LARP_TEXTURE_BIAS".into(), "nvidia".into());
        fs::write(root.join("lmb.toml"), cfg.serialize())?;

        // Produce real preflight logs/system.log.
        preflight::run_health_checks(root, &cfg, &hw, Some(2048), None)?;

        // Write real engine stdout, ANSI-escaped tracing stderr, launcher.log, prewarm-progress, session.json, crashes.log.
        fs::write(
            root.join("logs/play.log"),
            "settings       lmb.toml: loaded from C:\\Users\\AliceSecret\\LMB\\lmb.toml\n\
             resolution     2560x1440@240Hz\n",
        )?;
        fs::write(
            root.join("logs/play.log.err"),
            "\x1b[2m2026-12-18T06:38:56.898366Z\x1b[0m \x1b[32m INFO\x1b[0m larp_gpu::pacing: fg_boot R=unknown generator=dlss_sl backend=streamline base_cap=120 shown_cap=240\n\
             \x1b[2m2026-12-18T06:38:57.100000Z\x1b[0m \x1b[32m INFO\x1b[0m larp_gpu::pacing: fg_cap base_cap=116 shown_cap=232 interval_us=4310\n\
             \x1b[2m2026-12-18T06:38:58.200000Z\x1b[0m \x1b[33m WARN\x1b[0m larp_gpu::pacing: fg_transition frame=42 on=true reason=toggle\n\
             \x1b[2m2026-12-18T06:39:10.000000Z\x1b[0m \x1b[31mERROR\x1b[0m larp_gpu: DXGI_ERROR_DEVICE_HUNG 0x887A0006 user=alice@example.com Authorization: Bearer SuperSecretTok99 steam=76561198083722517\n",
        )?;
        fs::write(
            root.join("logs/launcher.log"),
            "2026-12-18T06:38:50Z Opened C:\\Users\\AliceSecret\\LMB\\lmb.toml token=xyz987\n",
        )?;
        fs::write(
            root.join("logs/prewarm-progress.json"),
            r#"{"phase":"window_ready","done":120,"total":120,"message":"Done at C:\\Users\\AliceSecret\\cache","pid":4242}"#,
        )?;
        fs::write(
            root.join("logs/session.json"),
            r#"{"build":"v0.7.0-experimental","cpu_variant":"znver5","image":"larp.exe","warnings":["checked C:\\Users\\AliceSecret\\LMB"],"pending":false,"mods_active":false,"clean_launch":false}"#,
        )?;
        fs::write(
            root.join("data/1234ABCD/crashes.log"),
            "2026-12-18T06:39:10Z unhandled exception 0x887A0006 in /home/alicesecret/work\n",
        )?;

        let zip_path = build(ReportPlan {
            include_save: false,
            version: "v0.7.0-experimental",
            root,
            canaries: &[
                "AliceSecret",
                "alice@example.com",
                "SuperSecretTok99",
                "xyz987",
                "76561198083722517",
            ],
            hardware: Some(&hw),
        })?;

        let mut archive = zip::ZipArchive::new(fs::File::open(&zip_path)?)?;
        let read_entry = |arc: &mut zip::ZipArchive<fs::File>, name: &str| -> Result<String> {
            let mut s = String::new();
            arc.by_name(name)?.read_to_string(&mut s)?;
            Ok(s)
        };

        // 1. All logs are non-empty, ANSI-free, and scrubbed.
        let play_log = read_entry(&mut archive, "logs/play.log")?;
        assert!(play_log.contains("settings       lmb.toml: loaded from <path>"));
        assert!(play_log.contains("2560x1440 240Hz"));

        let play_err = read_entry(&mut archive, "logs/play.log.err")?;
        assert!(!play_err.contains('\x1b'));
        assert!(play_err.contains("fg_boot R=unknown generator=dlss_sl backend=streamline"));
        assert!(play_err.contains("0x887A0006"));

        let sys_log = read_entry(&mut archive, "logs/system.log")?;
        assert!(sys_log.contains("gpu=NVIDIA GeForce RTX 4080"));
        assert!(sys_log.contains("driver=621.47"));
        assert!(sys_log.contains("monitor[1]=DISPLAY1 2560x1440 240Hz"));

        let launcher_log = read_entry(&mut archive, "logs/launcher.log")?;
        assert!(launcher_log.contains("Opened <path>"));
        assert!(launcher_log.contains("token:<redacted>"));

        let crashes_log = read_entry(&mut archive, "data/1234ABCD/crashes.log")?;
        assert!(crashes_log.contains("unhandled exception 0x887A0006"));

        // 2. Summary extracted timestamped crash code 0x887A0006.
        let summary = read_entry(&mut archive, "summary.md")?;
        assert!(summary.contains("0x887A0006"));

        // 3. build.json records the launcher version and the runtime prerelease tag.
        let build_json: Value = serde_json::from_str(&read_entry(&mut archive, "build.json")?)?;
        assert_eq!(build_json["launcher"], env!("CARGO_PKG_VERSION"));
        assert_eq!(build_json["release"], "v0.7.0-experimental");

        // 4. system.json has GPU, VRAM, driver, HAGS, Dev Mode, and sanitized monitor.
        let sys_json: Value = serde_json::from_str(&read_entry(&mut archive, "system.json")?)?;
        assert_eq!(sys_json["gpu"], "NVIDIA GeForce RTX 4080");
        assert_eq!(sys_json["vendor"], "nvidia");
        assert_eq!(sys_json["gpu_arch"], "ada");
        assert_eq!(sys_json["dedicated_mib"], 16048);
        assert_eq!(sys_json["driver_version"], "621.47");
        assert_eq!(sys_json["ram_mib"], 32768);
        assert_eq!(sys_json["pagefile_mib"], 49152);
        assert_eq!(sys_json["hags_enabled"], true);
        assert_eq!(sys_json["developer_mode"], true);
        assert_eq!(sys_json["vbs_enabled"], true);
        assert_eq!(sys_json["hvci_enabled"], false);
        assert_eq!(sys_json["power_saver_active"], true);
        assert_eq!(sys_json["monitors"][0]["device"], "DISPLAY1");
        assert_eq!(sys_json["monitors"][0]["refresh"], 240);

        // 5. Scrubbed lmb.toml, session.json, prewarm-progress.json included.
        let lmb_toml = read_entry(&mut archive, "lmb.toml")?;
        assert!(lmb_toml.contains("game_dir = \"<redacted>\""));
        assert!(lmb_toml.contains("cache_dir = \"<redacted>\""));
        assert!(lmb_toml.contains("LARP_DLSS_PATH = \"<redacted>\""));
        assert!(lmb_toml.contains("LARP_TEXTURE_BIAS = \"nvidia\""));

        let session_json: Value =
            serde_json::from_str(&read_entry(&mut archive, "logs/session.json")?)?;
        assert_eq!(session_json["build"], "v0.7.0-experimental");
        assert_eq!(session_json["cpu_variant"], "znver5");

        // 6. Synthesized non-null metrics JSONs.
        let diff_json: Value =
            serde_json::from_str(&read_entry(&mut archive, "settings.diff.json")?)?;
        assert!(diff_json.is_object());
        assert_eq!(diff_json["meta.profile"], "high_end_pc");
        assert_eq!(diff_json["overrides.LARP_TEXTURE_BIAS"], "nvidia");

        let cache_json: Value =
            serde_json::from_str(&read_entry(&mut archive, "cache-summary.json")?)?;
        assert!(cache_json.is_object());
        assert_eq!(cache_json["phase"], "window_ready");
        assert_eq!(cache_json["prepared"], 120);
        assert_eq!(cache_json["total"], 120);
        assert_eq!(cache_json["complete"], true);

        let pacing_json: Value = serde_json::from_str(&read_entry(&mut archive, "pacing.json")?)?;
        assert!(pacing_json.is_object());
        assert_eq!(pacing_json["fg_boot"]["backend"], "streamline");
        assert_eq!(pacing_json["fg_boot"]["base_cap"], 120);
        assert_eq!(pacing_json["fg_boot"]["shown_cap"], 240);
        assert_eq!(pacing_json["fg_cap"]["base_cap"], 116);
        assert_eq!(pacing_json["transition_count"], 1);

        // 7. Zero PII leaks across every entry in the zip.
        for i in 0..archive.len() {
            let mut content = String::new();
            let mut entry = archive.by_index(i)?;
            entry.read_to_string(&mut content)?;
            for forbidden in [
                "AliceSecret",
                "alicesecret",
                "alice@example.com",
                "SuperSecretTok99",
                "xyz987",
                "76561198083722517",
            ] {
                assert!(
                    !content.contains(forbidden),
                    "entry {} leaked {}",
                    entry.name(),
                    forbidden
                );
            }
        }
        Ok(())
    }

    #[test]
    fn absent_metric_sources_are_omitted_instead_of_null() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        fs::create_dir_all(root.join("logs"))?;
        let zip_path = build(ReportPlan {
            include_save: false,
            version: "v0.7.1",
            root,
            canaries: &[],
            hardware: None,
        })?;
        let mut archive = zip::ZipArchive::new(fs::File::open(&zip_path)?)?;
        assert!(archive.by_name("cache-summary.json").is_err());
        assert!(archive.by_name("pacing.json").is_err());
        assert!(archive.by_name("settings.diff.json").is_err());
        let mut b = String::new();
        archive.by_name("build.json")?.read_to_string(&mut b)?;
        let bj: Value = serde_json::from_str(&b)?;
        assert_eq!(bj["release"], "v0.7.1");
        Ok(())
    }
}

#[test]
fn extra_canaries() {
    assert_eq!(code("0X887A0006"), Some(0x887a0006));
    assert!(scan(b"Steam/UserData/42", &[r"STEAM\userdata"]).is_err());
    assert!(scan(br"sTeAm\DATA", &["steam/data"]).is_err());
}

#[test]
fn report_includes_scrubbed_mods_summary_and_vise_log() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    fs::create_dir_all(root.join("logs"))?;
    fs::create_dir_all(root.join("bin/scripts"))?;
    fs::write(root.join("bin/scripts/sprint.luau"), b"print('hi')")?;
    fs::write(root.join("bin/dxgi.dll"), mods::pe::synthetic_reshade_dll())?;
    fs::write(
        root.join("bin/vise.log"),
        b"[VISE] loaded sprint.luau from C:\\Users\\SecretName\\LMB\\bin\\scripts\\sprint.luau\n[VISE] ready\n",
    )?;

    let zip_path = build(ReportPlan {
        include_save: false,
        version: "0.7.0",
        root,
        canaries: &["SecretName"],
        hardware: None,
    })?;
    let mut archive = zip::ZipArchive::new(fs::File::open(&zip_path)?)?;
    let mut summary = String::new();
    archive
        .by_name("summary.md")?
        .read_to_string(&mut summary)?;
    assert!(summary.contains("[mods]"));
    assert!(summary.contains("sprint.luau"));
    assert!(summary.contains("dxgi.dll sha256="));

    let mut vise_log = String::new();
    archive
        .by_name("logs/vise.log")?
        .read_to_string(&mut vise_log)?;
    assert!(vise_log.contains("[VISE] ready"));
    assert!(!vise_log.contains("SecretName"));
    assert!(!vise_log.contains("C:\\"));
    Ok(())
}

#[test]
fn native_installs_report_setup_state_without_personal_paths() -> Result<()> {
    use native_setup::{
        DIRECT_STORAGE_DLLS, GENERATIONS, JOURNAL_FILE, SETUP_LOG,
        testing::{Install, put},
    };
    for names in GENERATIONS {
        let install = Install::named(names);
        install.set_up();
        put(&install.root.join(names.startup_log), "started");
        let root = &install.root;
        put(&root.join(DIRECT_STORAGE_DLLS[0]), "library");
        let journal = fs::read_to_string(root.join(JOURNAL_FILE))?;
        let real = serde_json::to_string(&install.source)?;
        let personal = [
            r"C:\Users\Private Person\Target Files",
            &["", "Users", "Private Person", "Target Files"].join("/"),
        ];
        for source in personal {
            put(
                &root.join(JOURNAL_FILE),
                journal.replace(&real, &serde_json::to_string(source)?),
            );
            put(
                &root.join("logs").join(SETUP_LOG),
                format!("ERROR: cannot open \"{source}/common.rpf\"\nstill readable\n"),
            );
            let path = build(ReportPlan {
                include_save: false,
                version: "0.8.3",
                root,
                canaries: &[],
                hardware: None,
            })?;
            let mut archive = zip::ZipArchive::new(fs::File::open(path)?)?;
            let mut entries = Map::new();
            for index in 0..archive.len() {
                let mut entry = archive.by_index(index)?;
                let mut bytes = Vec::new();
                entry.read_to_end(&mut bytes)?;
                entries.insert(
                    entry.name().to_owned(),
                    String::from_utf8_lossy(&bytes).into_owned(),
                );
            }
            for (name, text) in &entries {
                for secret in ["Private", "Person", "Target Title Files", "Direct Launch"] {
                    assert!(!text.contains(secret), "{name} {secret}: {text}");
                }
            }
            let install: Value = serde_json::from_str(&entries["native-install.json"])?;
            assert_eq!(install["txp_count"], 5);
            assert_eq!(install["converted"], true);
            assert_eq!(install["dstorage_dll"], true);
            assert_eq!(install["dstoragecore_dll"], false);
            let journal: Value = serde_json::from_str(&entries[JOURNAL_FILE])?;
            assert_eq!(journal["source"]["dir"], "<path>");
            let manifest: Value = serde_json::from_str(&entries[names.manifest])?;
            assert_eq!(manifest["schema_version"], 1);
            assert!(entries[&format!("logs/{SETUP_LOG}")].contains("still readable"));
            assert!(
                entries
                    .iter()
                    .any(|(name, text)| name.ends_with(names.startup_log)
                        && text.contains("started"))
            );
        }
    }
    Ok(())
}


#[test]
fn typed_privacy_rules_pass_all_four_false_positives_and_block_real_leaks() -> Result<()> {
    // 1. "moonshot" username colliding with schema-validated build.json release tag
    let build_json = br#"{"launcher":"0.8.3","release":"v0.8.3-moonshot","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#;
    assert_eq!(scan_entry("build.json", build_json, &["moonshot"]), Ok(()));
    assert_eq!(
        scan_entry("logs/play.log", b"build=v0.8.3-moonshot ready\n", &["moonshot"]),
        Ok(())
    );
    // Real username leak outside version tag or schema field MUST block as LocalAccount.
    assert_eq!(
        scan_entry("logs/play.log", b"logged in as moonshot\n", &["moonshot"]),
        Err(PrivacyRule::LocalAccount)
    );

    // 2. Generic "admin" in "run as admin" must pass, while real user=admin / path must block.
    assert!(!include_canary("USERNAME", "admin"));
    assert_eq!(
        scan_entry("logs/play.log.err", b"Please run as admin to update driver\n", &["admin"]),
        Ok(())
    );
    assert_eq!(
        scan_entry("logs/play.log.err", b"user=admin failed\n", &["admin"]),
        Err(PrivacyRule::LocalAccount)
    );
    let admin_home = format!("opened {}admin/file.txt\n", ["", "Users", ""].join("/"));
    assert_eq!(
        scan_entry("logs/play.log.err", admin_home.as_bytes(), &["admin"]),
        Err(PrivacyRule::KnownPath)
    );

    // 3. Steam account digits embedded in byte counts must pass, while account boundaries block.
    let owned_steam = account_canaries(123456789);
    let steam_canaries: Vec<&str> = owned_steam.iter().map(String::as_str).collect();
    assert_eq!(
        scan_entry(
            "cache-summary.json",
            br#"{"file_count":41234567890,"total_bytes":1234567890}"#,
            &steam_canaries
        ),
        Ok(())
    );
    assert_eq!(
        scan_entry(
            "logs/play.log",
            b"known_bytes=41234567890 elapsed_ms=123456789\n",
            &steam_canaries
        ),
        Ok(())
    );
    assert_eq!(
        scan_entry("logs/play.log", b"userdata/123456789/config\n", &steam_canaries),
        Err(PrivacyRule::SteamAccount)
    );
    assert_eq!(
        scan_entry("logs/play.log", b"steam_account=123456789\n", &steam_canaries),
        Err(PrivacyRule::SteamAccount)
    );
    assert_eq!(
        scan_entry("logs/play.log", b"steam64=76561198083722517\n", &steam_canaries),
        Err(PrivacyRule::SteamAccount)
    );
    assert_eq!(
        scan_entry("logs/play.log", b"actor=[U:1:123456789]\n", &steam_canaries),
        Err(PrivacyRule::SteamAccount)
    );

    // 4. Escaped single backslashes in structured JSON strings must pass, while real UNC/drive paths block.
    assert_eq!(
        scan_entry(
            "logs/prewarm-progress.json",
            br#"{"phase":"ready","message":"shader\\cache\\ok"}"#,
            &[]
        ),
        Ok(())
    );
    assert_eq!(
        scan_entry(
            "logs/prewarm-progress.json",
            br#"{"phase":"ready","message":"\\\\fileserver\\private\\secret.bin"}"#,
            &[]
        ),
        Err(PrivacyRule::KnownPath)
    );
    assert_eq!(
        scan_entry(
            "logs/play.log",
            br"opened C:\Users\PrivateUser\Documents\save.bin",
            &[]
        ),
        Err(PrivacyRule::KnownPath)
    );

    // 5. Real credentials must block as Credential.
    assert_eq!(
        scan_entry("logs/play.log", b"Authorization: Bearer topsecretvalue\n", &[]),
        Err(PrivacyRule::Credential)
    );
    assert_eq!(
        scan_entry("logs/play.log", b"token=abcd1234\n", &[]),
        Err(PrivacyRule::Credential)
    );
    assert_eq!(
        scan_entry("logs/play.log", b"contact=person@example.com\n", &[]),
        Err(PrivacyRule::Credential)
    );
    Ok(())
}

#[test]
fn privacy_block_logs_entry_and_rule_without_secret_value() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    fs::create_dir_all(root.join("logs"))?;
    let secret = "VeryUniquePersonToken99";
    fs::write(
        root.join("logs/play.log"),
        format!("crash line mentioning {secret} happened\n"),
    )?;
    let err = build(ReportPlan {
        include_save: false,
        version: "0.8.3",
        root,
        canaries: &[secret],
        hardware: None,
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("report blocked by privacy check"), "{err}");
    assert!(err.contains("entry=logs/play.log"), "{err}");
    assert!(err.contains("rule=LocalAccount"), "{err}");
    assert!(!err.contains(secret), "{err}");

    let diag = fs::read_to_string(root.join("logs/launcher.log"))?;
    assert!(diag.contains("entry=logs/play.log"), "{diag}");
    assert!(diag.contains("rule=LocalAccount"), "{diag}");
    assert!(!diag.contains(secret), "secret leaked to launcher.log: {diag}");
    assert!(!diag.contains("crash line mentioning"), "raw line leaked: {diag}");
    Ok(())
}

#[test]
fn crash_report_selects_matching_launch_id_after_subsequent_clean_launch() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    fs::create_dir_all(root.join("logs"))?;

    // Launch 1 crashes with 0xC0000005.
    fs::write(
        root.join("logs/session.json"),
        r#"{"build":"v0.8.3-moonshot","exit_code":-1073741819,"launch_id":"crash-run-1","pending":false,"start":100}"#,
    )?;
    fs::write(root.join("logs/play.log"), b"run1 stdout marker\n")?;
    fs::write(
        root.join("logs/play.log.err"),
        b"ERROR access violation 0xC0000005 in run1\n",
    )?;

    // Launch 2 rotates logs and exits cleanly (code 0).
    let (mut f_out, mut f_err) = launch::rotate_logs_for_launch(root)?;
    f_out.write_all(b"run2 clean stdout\n")?;
    f_err.write_all(b"run2 clean stderr\n")?;
    drop((f_out, f_err));
    fs::write(
        root.join("logs/session.json"),
        r#"{"build":"v0.8.3-moonshot","exit_code":0,"launch_id":"clean-run-2","pending":false,"start":200}"#,
    )?;

    // Even after Launch 3 rotates again, crashed-session preserves crash-run-1!
    let (mut f_out3, mut f_err3) = launch::rotate_logs_for_launch(root)?;
    f_out3.write_all(b"run3 clean stdout\n")?;
    f_err3.write_all(b"run3 clean stderr\n")?;
    drop((f_out3, f_err3));
    fs::write(
        root.join("logs/session.json"),
        r#"{"build":"v0.8.3-moonshot","exit_code":0,"launch_id":"clean-run-3","pending":false,"start":300}"#,
    )?;

    let zip_path = build_for_launch(
        ReportPlan {
            include_save: false,
            version: "0.8.3",
            root,
            canaries: &["moonshot", "admin"],
            hardware: None,
        },
        Some("crash-run-1"),
    )?;
    let mut archive = zip::ZipArchive::new(fs::File::open(&zip_path)?)?;
    let mut play_err = String::new();
    archive
        .by_name("logs/play.log.err")?
        .read_to_string(&mut play_err)?;
    assert!(play_err.contains("0xC0000005 in run1"), "{play_err}");
    assert!(!play_err.contains("run3 clean"), "{play_err}");

    let mut summary = String::new();
    archive
        .by_name("summary.md")?
        .read_to_string(&mut summary)?;
    assert!(summary.contains("0xC0000005"), "{summary}");

    let mut session = String::new();
    archive
        .by_name("logs/session.json")?
        .read_to_string(&mut session)?;
    assert!(session.contains("crash-run-1"), "{session}");

    // Default report (no target launch_id) includes current + .prev logs.
    let default_zip = build(ReportPlan {
        include_save: false,
        version: "0.8.3",
        root,
        canaries: &[],
        hardware: None,
    })?;
    let mut default_archive = zip::ZipArchive::new(fs::File::open(&default_zip)?)?;
    assert!(default_archive.by_name("logs/play.log.prev").is_ok());
    assert!(default_archive.by_name("logs/play.log.err.prev").is_ok());
    assert!(default_archive.by_name("logs/session.json.prev").is_ok());
    Ok(())
}

#[test]
fn glued_username_and_host_are_redacted_while_false_positives_pass() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    fs::create_dir_all(root.join("logs"))?;

    let user = "alexm";
    let host = "alexmpc";
    fs::write(
        root.join("logs/play.log"),
        format!(
            "build=v0.8.3-moonshot ready\n             audio={user}_x laptop={user}s-pc slot={user}2 prefix=x{user}\n             host={host}_dock alt=my{host}2\n             Please run as admin to update driver\n             known_bytes=41234567890\n"
        ),
    )?;
    fs::write(
        root.join("logs/prewarm-progress.json"),
        r#"{"phase":"ready","message":"shader\\cache\\ok"}"#,
    )?;
    fs::write(
        root.join("logs/session.json"),
        format!(
            r#"{{"build":"v0.8.3-moonshot","warnings":["device {user}_headset on {user}s-laptop"]}}"#
        ),
    )?;

    let owned_steam = account_canaries(123456789);
    let mut canaries: Vec<&str> = vec![user, host, "moonshot", "admin"];
    canaries.extend(owned_steam.iter().map(String::as_str));

    let redactor = Redactor::for_root(root).with_identity(Some(host), Some(user));
    let zip_path = build_with_redactor(
        ReportPlan {
            include_save: false,
            version: "v0.8.3-moonshot",
            root,
            canaries: &canaries,
            hardware: None,
        },
        None,
        redactor,
    )?;

    let mut archive = zip::ZipArchive::new(fs::File::open(&zip_path)?)?;
    for i in 0..archive.len() {
        let mut file = archive.by_index(i)?;
        let name = file.name().to_owned();
        let mut contents = String::new();
        file.read_to_string(&mut contents)?;
        let lower = contents.to_ascii_lowercase();
        assert!(!lower.contains(user), "username leaked in {name}: {contents}");
        assert!(!lower.contains(host), "hostname leaked in {name}: {contents}");
    }
    Ok(())
}

#[test]
fn report_redacts_quoted_credentials() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir_all(root.join("logs"))?;
    fs::write(
        root.join("logs/play.log"),
        concat!(
            "auth access_token=\"abc\" client_secret=\"def\" ready\n",
            "auth refresh_token = \"two words\" db_password = \"with\\\"quote\" ready\n",
        ),
    )?;
    let zip_path = build(ReportPlan {
        include_save: false,
        version: "0.8.3",
        root,
        canaries: &[],
        hardware: None,
    })?;
    let mut archive = zip::ZipArchive::new(fs::File::open(zip_path)?)?;
    let mut log = String::new();
    archive.by_name("logs/play.log")?.read_to_string(&mut log)?;
    assert_eq!(log, "auth token:<redacted> <secret> ready\n".repeat(2));
    Ok(())
}

#[test]
fn scanner_blocks_nt_device_wsl_home_and_prefixed_token_keys() {
    let nt_device = ["", "Device", "HarddiskVolume3", "Users", "alexm", "save.dat"].join("\\");
    let wsl_home = ["", "mnt", "c", "Users", "alexm", "file.txt"].join("/");
    assert_eq!(
        scan_entry("logs/play.log", nt_device.as_bytes(), &[]),
        Err(PrivacyRule::KnownPath)
    );
    assert_eq!(
        scan_entry(
            "build.json",
            format!(r#"{{"path":"{}"}}"#, nt_device.replace("\\", "\\\\")).as_bytes(),
            &[]
        ),
        Err(PrivacyRule::KnownPath)
    );
    assert_eq!(
        scan_entry("logs/play.log", wsl_home.as_bytes(), &[]),
        Err(PrivacyRule::KnownPath)
    );
    assert_eq!(
        scan_entry(
            "build.json",
            format!(r#"{{"path":"{wsl_home}"}}"#).as_bytes(),
            &[]
        ),
        Err(PrivacyRule::KnownPath)
    );
    assert_eq!(
        scan_entry("logs/play.log", b"access_token=topsecret123\n", &[]),
        Err(PrivacyRule::Credential)
    );
    assert_eq!(
        scan_entry(
            "build.json",
            br#"{"auth":"refresh_token=xyz987"}"#,
            &[]
        ),
        Err(PrivacyRule::Credential)
    );
}
