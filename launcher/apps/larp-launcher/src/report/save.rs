use super::*;
use std::time::SystemTime;

const MAX_SAVE: u64 = 8 << 20;
const COMPANION: u64 = 128 << 10;

fn container_folder(name: &str) -> String {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    const SAFE: &percent_encoding::AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'_');
    let readable: String = utf8_percent_encode(name, SAFE)
        .flat_map(str::chars)
        .take(100)
        .collect();
    format!("{readable}~{hash:016x}")
}

fn manifest_blobs(mut bytes: &[u8], folder: &str) -> Option<usize> {
    let mut count = 0usize;
    while !bytes.is_empty() {
        let (len, tail) = bytes.split_first_chunk::<4>()?;
        let (value, rest) = tail.split_at_checked(u32::from_le_bytes(*len) as usize)?;
        let text = std::str::from_utf8(value).ok()?;
        if count == 0 && !container_folder(text).eq_ignore_ascii_case(folder) {
            return None;
        }
        count += 1;
        bytes = rest;
    }
    count.checked_sub(2)
}

fn version_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix('v')?;
    if digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

#[cfg(unix)]
fn open_plain(root: &Path, relative: &Path) -> Result<fs::File> {
    use rustix::fs::{Mode, OFlags, openat};
    let mut handle = fs::File::open(root)?;
    for part in relative {
        handle = openat(
            &handle,
            part,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )?
        .into();
    }
    Ok(handle)
}

#[cfg(windows)]
fn open_plain(root: &Path, relative: &Path) -> Result<fs::File> {
    use std::os::windows::{
        ffi::OsStringExt,
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    };
    use windows::Win32::{
        Foundation::HANDLE,
        Storage::FileSystem::{
            FILE_FLAG_OPEN_REPARSE_POINT, FILE_NAME_NORMALIZED, GetFinalPathNameByHandleW,
        },
    };
    let path = root.join(relative);
    let file = fs::File::options()
        .read(true)
        .share_mode(1)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT.0)
        .open(&path)?;
    ensure!(
        file.metadata()?.file_attributes() & 0x400 == 0,
        "Save is a reparse point"
    );
    let mut buf = vec![0; 32768];
    let n = unsafe {
        GetFinalPathNameByHandleW(HANDLE(file.as_raw_handle()), &mut buf, FILE_NAME_NORMALIZED)
    } as usize;
    ensure!(
        n > 0
            && n < buf.len()
            && std::ffi::OsString::from_wide(&buf[..n]) == path.canonicalize()?.as_os_str(),
        "Save path changed"
    );
    Ok(file)
}

#[derive(PartialEq)]
struct Stamp {
    len: u64,
    modified: SystemTime,
}

fn checked_file(root: &Path, relative: &Path) -> Result<Option<(fs::File, Stamp)>> {
    let path = inside(root, relative)?;
    if !path.try_exists()? || path.is_dir() {
        return Ok(None);
    }
    ensure!(path.is_file(), "Expected a plain save file");
    let file = open_plain(root, relative)?;
    let meta = file.metadata()?;
    ensure!(meta.is_file(), "Expected a plain save file");
    inside(root, relative)?;
    Ok(Some((
        file,
        Stamp {
            len: meta.len(),
            modified: meta.modified()?,
        },
    )))
}

fn read_file(file: fs::File, stamp: &Stamp) -> Result<Vec<u8>> {
    ensure!(stamp.len <= MAX_SAVE, "Save snapshot exceeds 8 MiB");
    let mut data = Vec::new();
    (&file).take(stamp.len + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() as u64 == stamp.len && file.metadata()?.modified()? == stamp.modified,
        "Save changed while reading"
    );
    Ok(data)
}

struct Committed {
    config: String,
    folder: String,
    version: u64,
    modified: SystemTime,
    size: u64,
    manifest_hash: String,
    files: Vec<Stamp>,
}

fn committed(root: &Path, base: &Path, config: &str, folder: &str) -> Result<Option<Committed>> {
    let container = base.join(config).join(folder);
    let mut versions = Vec::new();
    for entry in fs::read_dir(inside(root, &container)?)? {
        if let Some(n) = entry?.file_name().to_str().and_then(version_number) {
            versions.push(n);
        }
    }
    versions.sort_unstable_by(|a, b| b.cmp(a));
    'versions: for version in versions {
        let dir = container.join(format!("v{version}"));
        if !inside(root, &dir)?.is_dir() {
            continue;
        }
        let Some((file, stamp)) = checked_file(root, &dir.join("manifest"))? else {
            continue;
        };
        let bytes = read_file(file, &stamp)?;
        let Some(blobs) = manifest_blobs(&bytes, folder) else {
            continue;
        };
        ensure!(blobs < u16::MAX as usize, "Too many save files");
        let mut size = stamp.len;
        let mut modified = stamp.modified;
        let mut files = vec![stamp];
        for i in 0..blobs {
            let Some((_, stamp)) = checked_file(root, &dir.join(i.to_string()))? else {
                continue 'versions;
            };
            modified = modified.max(stamp.modified);
            size = size.checked_add(stamp.len).context("Save size overflow")?;
            files.push(stamp);
        }
        return Ok(Some(Committed {
            config: config.to_owned(),
            folder: folder.to_owned(),
            version,
            modified,
            size,
            manifest_hash: digest(&bytes),
            files,
        }));
    }
    Ok(None)
}

pub(super) fn load(root: &Path, entries: &mut Map<Vec<u8>>) -> Result<()> {
    no_cache(root)?;
    for path in root.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        no_link(path)?;
    }
    let root = resolved_root(root)?;
    let id = discover::title_id(&root, None);
    let scid = discover::scid(&id);
    let base = PathBuf::from(discover::saves_rel(&id));
    let mut found = Vec::new();
    for entry in fs::read_dir(inside(&root, &base)?).context("No local saves found")? {
        let Ok(config) = entry?.file_name().into_string() else {
            continue;
        };
        if !config.eq_ignore_ascii_case(&scid) && !config.eq_ignore_ascii_case("default") {
            continue;
        }
        let dir = base.join(&config);
        for entry in fs::read_dir(inside(&root, &dir)?)? {
            let Ok(folder) = entry?.file_name().into_string() else {
                continue;
            };
            if folder.contains('.')
                || !folder.contains('~')
                || !inside(&root, &dir.join(&folder))?.is_dir()
            {
                continue;
            }
            if let Some(v) = committed(&root, &base, &config, &folder)? {
                found.push(v);
            }
        }
    }
    let active = &found
        .iter()
        .max_by_key(|v| (v.modified, v.config.eq_ignore_ascii_case(&scid), &v.config))
        .context("No complete local save found")?
        .config;
    let main = found
        .iter()
        .filter(|v| &v.config == active && v.size > COMPANION)
        .max_by_key(|v| (v.modified, &v.folder))
        .map(|v| &v.folder);
    let mut remaining = MAX_SAVE;
    for v in found
        .iter()
        .filter(|v| &v.config == active && (v.size <= COMPANION || Some(&v.folder) == main))
    {
        remaining = remaining
            .checked_sub(v.size)
            .context("Save snapshot exceeds 8 MiB")?;
        ensure!(
            entries.len() + v.files.len() < u16::MAX as usize,
            "Too many report files"
        );
        let dir = format!("{}/{}/v{}", v.config, v.folder, v.version);
        let names = std::iter::once("manifest".to_owned()).chain((0..).map(|i| i.to_string()));
        for (stamp, name) in v.files.iter().zip(names) {
            let rel = format!("{dir}/{name}");
            let (file, now) = checked_file(&root, &base.join(&rel))?.context("Save disappeared")?;
            ensure!(&now == stamp, "Save changed during report");
            let data = read_file(file, stamp)?;
            if name == "manifest" {
                ensure!(digest(&data) == v.manifest_hash, "Save manifest changed");
            }
            entries.insert(format!("save/{rel}"), data);
        }
    }
    Ok(())
}

pub(super) fn patterns(canaries: &[&str]) -> Result<regex::bytes::RegexSet> {
    let mut patterns = Vec::new();
    let user = std::env::var("USERNAME")
        .ok()
        .filter(|s| include_canary("USERNAME", s));
    let user_dir = ["", "users", ""].join("/");
    let home_dir = ["", "home", ""].join("/");
    for needle in [
        "privacy_canary",
        &user_dir,
        &home_dir,
        "bearer ",
        "token=",
        "/unattend/",
    ]
    .into_iter()
    .chain(canaries.iter().copied())
    .chain(user.as_deref())
    .filter(|n| !n.is_empty())
    {
        for form in [needle.replace('\\', "/"), needle.replace('/', r"\")] {
            for text in [form.to_lowercase(), form.to_uppercase()] {
                patterns.push(regex::escape(&text));
                patterns.push(
                    text.encode_utf16()
                        .flat_map(u16::to_le_bytes)
                        .map(|b| format!(r"\x{b:02x}"))
                        .collect(),
                );
            }
        }
    }
    patterns.push(r"(?:[\w.+-]\x00)+@\x00(?:[\w.-]\x00)+\.\x00(?:[a-z]\x00){2,}".into());
    let blocked = regex::bytes::RegexSetBuilder::new(patterns)
        .unicode(false)
        .case_insensitive(true)
        .build()?;
    Ok(blocked)
}

fn contains_email(data: &[u8]) -> bool {
    static EMAIL: std::sync::LazyLock<regex::bytes::Regex> = std::sync::LazyLock::new(|| {
        regex::bytes::Regex::new(r"(?i-u)[\w.+-]+@[\w.-]+\.[a-z]{2,}").unwrap()
    });
    fn text_edge(mut edge: &[u8], before: bool) -> bool {
        if before {
            while edge.first().is_some_and(|b| b & 0xc0 == 0x80) {
                edge = &edge[1..];
            }
        } else if let Err(e) = std::str::from_utf8(edge)
            && e.error_len().is_none()
        {
            edge = &edge[..e.valid_up_to()];
        }
        std::str::from_utf8(edge).is_ok_and(|text| {
            text.chars()
                .all(|c| !c.is_control() || c.is_whitespace() || c == '\0')
        })
    }
    EMAIL.find_iter(data).any(|address| {
        let before = &data[..address.start()];
        let after = &data[address.end()..];
        let len = address.len();
        len >= 11
            || before.ends_with(&[0])
            || after.starts_with(&[0])
            || before.ends_with(&[len as u8])
            || (text_edge(&before[before.len().saturating_sub(4)..], true)
                && text_edge(&after[..after.len().min(4)], false))
    })
}

pub(super) fn scan(data: &[u8], blocked: &regex::bytes::RegexSet) -> Result<()> {
    ensure!(
        !blocked.is_match(data) && !contains_email(data),
        "Save blocked by privacy check. Turn off Include latest save and try again."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    const SCID: &str = "00000000-0000-0000-0000-00001234abcd";
    const SLOT: &str = "slot~6a771618f6fe31d1";

    fn plan(root: &Path, include_save: bool) -> ReportPlan<'_> {
        ReportPlan {
            root,
            include_save,
            version: "v0.6.0",
            canaries: &["PersonalName", "OfficeHost"],
            hardware: None,
        }
    }

    fn config(root: &Path) -> PathBuf {
        root.join("data/1234ABCD/saves/0009000000000001").join(SCID)
    }

    fn manifest(name: &str, display: &str, count: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for s in [name.to_owned(), display.to_owned()]
            .into_iter()
            .chain((0..count).map(|i| format!("blob{i}")))
        {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        out
    }

    fn version(config: &Path, name: &str, v: &str, blobs: &[&[u8]], time: u64) -> Result<PathBuf> {
        let path = config.join(container_folder(name)).join(v);
        fs::create_dir_all(&path)?;
        fs::write(path.join("manifest"), manifest(name, "", blobs.len()))?;
        for (i, data) in blobs.iter().enumerate() {
            fs::write(path.join(i.to_string()), data)?;
        }
        for entry in fs::read_dir(&path)? {
            fs::File::options()
                .write(true)
                .open(entry?.path())?
                .set_modified(UNIX_EPOCH + Duration::from_secs(1_600_000_000 + time))?;
        }
        Ok(path)
    }

    fn read_snapshot(root: &Path, enabled: bool) -> Result<Map<Vec<u8>>> {
        let file = build(plan(root, enabled))?;
        assert!(
            file.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("larp-bug-report-v0.6.0-")
        );
        let mut zip = zip::ZipArchive::new(fs::File::open(file)?)?;
        let mut files = Map::new();
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i)?;
            let mut bytes = vec![];
            entry.read_to_end(&mut bytes)?;
            if entry.name().starts_with("save/") {
                assert!(files.insert(entry.name().to_owned(), bytes).is_none());
            } else if matches!(entry.name(), "logs/play.log" | "logs/system.log") {
                let text = std::str::from_utf8(&bytes)?;
                assert!(text.contains("fg_boot base=60"), "{text}");
                assert!(
                    !text.contains("PersonalName") && !text.contains("OfficeHost"),
                    "{text}"
                );
            }
        }
        if root.join("logs").exists() {
            zip.by_name("logs/system.log")?;
            zip.by_name("logs/play.log")?;
        }
        Ok(files)
    }

    #[test]
    fn complete_drop_in_snapshot_is_opt_in_and_preserves_companions() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let cfg = config(root);
        let small = vec![1; 2048];
        let settings = vec![2; 8192];
        let slot = vec![3; 220 * 1024];
        version(&cfg, "Profile", "v1", &[&small], 50)?;
        version(&cfg, "Settings", "v3", &[&settings], 30)?;
        version(&cfg, "older", "v2", &[&vec![4; 200 * 1024]], 10)?;
        version(&cfg, "slot", "v10", &[&slot, b"metadata"], 20)?;
        for v in ["v9", "v11.new", "v0", "v012", "v+13", "v-14"] {
            version(&cfg, "slot", v, &[b"PersonalName"], 60)?;
        }
        let deleted = version(&cfg, "deleted", "v2", &[b"OfficeHost"], 70)?;
        let folder = deleted.parent().unwrap();
        fs::rename(folder, folder.with_extension("gone"))?;
        version(
            &cfg.with_file_name("default"),
            "previous",
            "v2",
            &[b"OfficeHost"],
            40,
        )?;
        version(
            &cfg.with_file_name("unrelated"),
            "other",
            "v9",
            &[b"OfficeHost"],
            100,
        )?;
        fs::create_dir(root.join("logs"))?;
        for log in ["play.log", "system.log"] {
            fs::write(
                root.join("logs").join(log),
                b"fg_boot base=60 path=C:\\Users\\PersonalName\\game\n\\\\OfficeHost\\share\\log",
            )?;
        }
        assert!(read_snapshot(root, false)?.is_empty());
        let files = read_snapshot(root, true)?;
        assert_eq!(files.len(), 7);
        for (name, v, data) in [
            ("Profile", "v1", small),
            ("Settings", "v3", settings),
            ("slot", "v10", slot),
        ] {
            let dir = format!("save/{SCID}/{}/{v}", container_folder(name));
            assert_eq!(files[&format!("{dir}/0")], data);
            assert_eq!(
                files[&format!("{dir}/manifest")],
                manifest(name, "", if name == "slot" { 2 } else { 1 })
            );
        }
        assert_eq!(files[&format!("save/{SCID}/{SLOT}/v10/1")], b"metadata");
        Ok(())
    }

    #[test]
    fn dynamic_title_and_newest_config_select_only_complete_versions() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        version(&config(root), "wrong-title", "v1", &[b"PersonalName"], 100)?;
        fs::write(
            root.join("MicrosoftGame.config"),
            "<TitleId>deadc0de</TitleId>",
        )?;
        let cfg = root.join("data/DEADC0DE/saves/0009000000000001/default");
        version(
            &cfg.with_file_name("00000000-0000-0000-0000-0000deadc0de"),
            "old",
            "v1",
            &[b"OfficeHost"],
            1,
        )?;
        version(&cfg, "slot", "v2", &[b"complete"], 2)?;
        let torn = version(&cfg, "slot", "v3", &[b"OfficeHost", b"missing"], 3)?;
        fs::remove_file(torn.join("1"))?;
        let bad = version(&cfg, "slot", "v4", &[b"OfficeHost"], 4)?;
        fs::write(bad.join("manifest"), manifest("other", "", 1))?;
        let broken = version(&cfg, "slot", "v5", &[b"OfficeHost"], 5)?;
        fs::write(broken.join("manifest"), b"\xff\xff\xff\xff")?;
        let files = read_snapshot(root, true)?;
        assert_eq!(files.len(), 2);
        assert_eq!(files[&format!("save/default/{SLOT}/v2/0")], b"complete");
        Ok(())
    }

    #[test]
    fn engine_manifest_and_folder_rules() {
        assert_eq!(
            container_folder("a b/c.d"),
            "a%20b%2Fc%2Ed~4d6e6b9eb7a610c6"
        );
        assert_eq!(container_folder("ç-_").split('~').next(), Some("%C3%A7-_"));
        assert_eq!(container_folder(&".".repeat(90)).find('~'), Some(100));
        assert_eq!(
            manifest_blobs(&manifest("slot", "", 0), &SLOT.to_uppercase()),
            Some(0)
        );
        let mut bad = manifest("slot", "", 1);
        *bad.last_mut().unwrap() = 255;
        for data in [&bad[..], &bad[..8], &bad[..bad.len() - 1], &[]] {
            assert_eq!(manifest_blobs(data, SLOT), None);
        }
        for bad in ["v0", "v01", "v+1", "v-1", "v1.new", "v18446744073709551616"] {
            assert_eq!(version_number(bad), None);
        }
    }
    fn binary_save(len: usize) -> Vec<u8> {
        let mut seed = 0x1234_abcd_u32;
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect()
    }

    #[test]
    fn email_checks_distinguish_text_from_binary_noise() -> Result<()> {
        let blocked = patterns(&[])?;
        let mut bytes = binary_save(7 << 20);
        scan(&bytes, &blocked)?;
        let offset = bytes.len() / 2 + 1;
        let fragment = b"\xe1UXS@n.WX\x04";
        bytes[offset..offset + fragment.len()].copy_from_slice(fragment);
        scan(&bytes, &blocked)?;
        for text in ["alice@example.com", "Alice+test@Sub.Example.ORG"] {
            for encoded in [
                text.as_bytes().to_vec(),
                text.encode_utf16().flat_map(u16::to_le_bytes).collect(),
            ] {
                let mut payload = bytes.clone();
                payload[offset..offset + encoded.len()].copy_from_slice(&encoded);
                assert!(scan(&payload, &blocked).is_err());
            }
        }
        for short in [
            "x@y.co",
            "contact <x@y.io>",
            "\0x@y.co\0",
            "“li@qq.com”",
            "für:jo@gmx.de\n",
            "Grüße:jo@gmx.de ",
            "邮箱:li@qq.com。",
            "用户：li@qq.com。谢谢",
            "\x09\0\0\0jo@gmx.de\x01",
            "\x09\0jo@gmx.de\x01",
            "\x09jo@gmx.de\x01",
            "\x01tom@me.com\0",
            "\0tom@me.com\x01",
        ] {
            assert!(scan(short.as_bytes(), &blocked).is_err(), "{short:?}");
        }
        Ok(())
    }

    #[test]
    fn binary_save_round_trips_in_report() -> Result<()> {
        let d = tempfile::tempdir()?;
        let data = binary_save(512 * 1024);
        assert!((0..=255).all(|b| data.contains(&b)));
        assert!(data.windows(2).any(|w| w == b":/"));
        assert!(data.windows(2).any(|w| w == br":\"));
        version(&config(d.path()), "slot", "v1", &[&data], 1)?;
        assert_eq!(
            read_snapshot(d.path(), true)?[&format!("save/{SCID}/{SLOT}/v1/0")],
            data
        );
        Ok(())
    }

    #[test]
    fn private_bytes_anywhere_block_the_entire_report() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let cfg = config(root);
        let small = version(&cfg, "profile", "v1", &[b"ok", b"ok"], 1)?;
        let large = version(&cfg, "slot", "v1", &[&binary_save(512 * 1024), b"ok"], 2)?;
        for dir in [&small, &large] {
            for leaf in ["0", "1"] {
                let path = dir.join(leaf);
                let original = fs::read(&path)?;
                let secret = r"C:\Users\alice\";
                for marker in [
                    secret.as_bytes().to_vec(),
                    secret.encode_utf16().flat_map(u16::to_le_bytes).collect(),
                ] {
                    fs::write(&path, [b"x".as_slice(), &marker, &original].concat())?;
                    assert!(
                        build(plan(root, true))
                            .unwrap_err()
                            .to_string()
                            .contains("privacy")
                    );
                    assert!(!root.join("reports").exists());
                }
                fs::write(&path, &original)?;
            }
        }
        for secret in [
            "OfficeHost",
            "PersonalName",
            "privacy_canary",
            "/home/alice/",
            "/unattend/",
        ] {
            fs::write(small.join("manifest"), manifest("profile", secret, 2))?;
            assert!(
                build(plan(root, true))
                    .unwrap_err()
                    .to_string()
                    .contains("privacy")
            );
        }
        fs::write(small.join("manifest"), manifest("profile", "", 2))?;
        let mut report = plan(root, true);
        let path_only = format!("{SLOT}/v1/1");
        let canaries = [path_only.as_str()];
        report.canaries = &canaries;
        assert!(build(report).unwrap_err().to_string().contains("privacy"));
        assert!(!root.join("reports").exists());
        Ok(())
    }

    #[test]
    fn steam_id3_in_a_save_blocks_the_report_for_short_and_long_accounts() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path().join("root");
        let clean = binary_save(64 * 1024);
        let blob = version(&config(&root), "slot", "v1", &[&clean], 1)?.join("0");
        let entry = format!("save/{SCID}/{SLOT}/v1/0");
        for account in [0, 7, 42, 9999, 123456789] {
            let steam = d.path().join(format!("steam-{account}"));
            fs::create_dir_all(steam.join("userdata").join(account.to_string()))?;
            let owned = runtime_canaries(&root, std::slice::from_ref(&steam));
            let canaries: Vec<_> = owned.iter().map(String::as_str).collect();
            let blocked = patterns(&canaries)?;
            for id in [
                format!("[U:1:{account}]"),
                format!("[u:1:{account}]"),
                format!("[U:1:{account}:1]"),
            ] {
                for marker in [
                    id.as_bytes().to_vec(),
                    id.encode_utf16().flat_map(u16::to_le_bytes).collect(),
                ] {
                    let leaked = [&clean[..1001], &marker, &clean[1001..]].concat();
                    assert!(scan(&leaked, &blocked).is_err(), "{id}");
                    fs::write(&blob, &leaked)?;
                    let mut report = plan(&root, true);
                    report.canaries = &canaries;
                    let refused = build(report).unwrap_err().to_string();
                    assert!(refused.contains("privacy"), "{id}: {refused}");
                    assert!(!root.join("reports").exists(), "{id}");
                }
            }
            fs::write(&blob, &clean)?;
            scan(&clean, &blocked)?;
            for include_save in [false, true] {
                let mut report = plan(&root, include_save);
                report.canaries = &canaries;
                let mut zip = zip::ZipArchive::new(fs::File::open(build(report)?)?)?;
                let mut saved = vec![];
                if include_save {
                    zip.by_name(&entry)?.read_to_end(&mut saved)?;
                    assert_eq!(saved, clean, "{account}");
                } else {
                    assert!(zip.by_name(&entry).is_err(), "{account}");
                }
            }
            fs::remove_dir_all(root.join("reports"))?;
        }
        Ok(())
    }

    #[test]
    fn combined_snapshot_and_classic_zip_limits_are_enforced() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let cfg = config(root);
        let slot = version(&cfg, "slot", "v1", &[b"ok"], 1)?;
        version(&cfg, "profile", "v1", &[&[1; 2048]], 2)?;
        fs::File::create(slot.join("0"))?.set_len(MAX_SAVE - 1024)?;
        assert!(
            build(plan(root, true))
                .unwrap_err()
                .to_string()
                .contains("8 MiB")
        );
        fs::write(
            slot.join("manifest"),
            manifest("slot", "", u16::MAX as usize),
        )?;
        assert!(
            build(plan(root, true))
                .unwrap_err()
                .to_string()
                .contains("Too many")
        );
        assert!(!root.join("reports").exists());
        Ok(())
    }

    #[test]
    fn exact_companion_boundary_and_report_cap() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let cfg = config(root);
        for (time, name) in [(1, "boundary"), (2, "over"), (3, "main")] {
            let dir = version(&cfg, name, "v1", &[b""], time)?;
            let size = if time == 3 {
                7 << 20
            } else {
                COMPANION + time - 1
            };
            fs::File::create(dir.join("0"))?
                .set_len(size - dir.join("manifest").metadata()?.len())?;
            fs::File::options()
                .write(true)
                .open(dir.join("0"))?
                .set_modified(UNIX_EPOCH + Duration::from_secs(1_600_000_000 + time))?;
        }
        let mut entries = Map::new();
        load(root, &mut entries)?;
        assert_eq!(entries.len(), 4);
        assert!(
            entries
                .keys()
                .all(|p| p.contains("/boundary~") || p.contains("/main~"))
        );
        let logs = root.join("logs");
        fs::create_dir(&logs)?;
        let sample = "game_ready\n".repeat(LOG as usize / 11);
        for name in [
            "play.log",
            "play.log.err",
            "system.log",
            "plugins.log",
            "session.log",
        ] {
            fs::write(logs.join(name), &sample)?;
        }
        assert!(
            build(plan(root, true))
                .unwrap_err()
                .to_string()
                .contains("16 MiB")
        );
        assert!(!root.join("reports").exists());
        Ok(())
    }

    #[test]
    fn linked_save_refused() -> Result<()> {
        let d = tempfile::tempdir()?;
        let root = d.path();
        let dir = version(&config(root), "slot", "v1", &[b"ok"], 1)?;
        let outside = tempfile::tempdir()?;
        let payload = outside.path().join("0");
        fs::write(&payload, "private")?;
        fs::copy(dir.join("manifest"), outside.path().join("manifest"))?;
        fs::remove_file(dir.join("0"))?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(&payload, dir.join("0"))?;
        #[cfg(windows)]
        {
            let junction = resolved_root(&dir)?;
            fs::remove_file(dir.join("manifest"))?;
            fs::remove_dir(&dir)?;
            ensure!(
                std::process::Command::new("cmd")
                    .args(["/c", "mklink", "/J"])
                    .arg(&junction)
                    .arg(outside.path())
                    .status()?
                    .success()
            );
        }
        assert!(build(plan(root, true)).is_err());
        assert!(!root.join("reports").exists());
        assert!(build(plan(root, false)).is_ok());
        #[cfg(windows)]
        fs::remove_dir(&dir)?;
        assert_eq!(fs::read_to_string(payload)?, "private");
        Ok(())
    }
}
