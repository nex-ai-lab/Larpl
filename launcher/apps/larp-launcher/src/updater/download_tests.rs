use super::*;
use std::{
    io::{BufRead, BufReader},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

const ZIP: &str = "/release.zip";
const SUMS: &str = "/SHA256SUMS.txt";
const ARCHIVE: &str = "LarpMoreBetter-v0.7.1.zip";
const OLD_VERSION: &str = r#"{"version":"v0.7.0"}"#;
const NEW_VERSION: &str = r#"{"version":"v0.7.1"}"#;
const DEADLINE: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, PartialEq)]
enum Behavior {
    Ranges,
    IgnoresRange,
    WrongRange,
    ShortRange,
    TricklesAfter(usize),
    DropsAfter(usize),
}

#[derive(Default)]
struct Served {
    files: BTreeMap<String, Vec<u8>>,
    requests: Vec<(String, Option<u64>)>,
}

struct Server {
    address: SocketAddr,
    served: Arc<Mutex<Served>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    fn start(behavior: Behavior, files: &[(&str, &[u8])]) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let served = Arc::new(Mutex::new(Served {
            files: files
                .iter()
                .map(|(path, bytes)| (path.to_string(), bytes.to_vec()))
                .collect(),
            requests: Vec::new(),
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let (shared, stopping) = (served.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            for connection in listener.incoming() {
                if stopping.load(Ordering::SeqCst) {
                    return;
                }
                if let Ok(stream) = connection {
                    let _ = reply(stream, behavior, &shared, &stopping);
                }
            }
        });
        Ok(Self {
            address,
            served,
            stop,
            thread: Some(thread),
        })
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.address)
    }

    fn ranges(&self, path: &str) -> Vec<Option<u64>> {
        let served = self.served.lock().unwrap();
        let matching = served.requests.iter().filter(|(asked, _)| asked == path);
        matching.map(|(_, range)| *range).collect()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.address);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn reply(
    mut stream: TcpStream,
    behavior: Behavior,
    served: &Mutex<Served>,
    stopping: &AtomicBool,
) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request = String::new();
    reader.read_line(&mut request)?;
    let path = request.split(' ').nth(1).unwrap_or_default().to_owned();
    let mut range = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let line = line.trim();
        if line.is_empty() {
            break;
        }
        if let Some(from) = line.strip_prefix("Range: bytes=") {
            range = from.trim_end_matches('-').parse::<u64>().ok();
        }
    }
    let body = {
        let mut served = served.lock().unwrap();
        served.requests.push((path.clone(), range));
        served.files.get(&path).cloned()
    };
    let Some(body) = body else {
        stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")?;
        return Ok(());
    };
    let start = match (behavior, range) {
        (Behavior::IgnoresRange, _) | (_, None) => 0,
        (_, Some(from)) => from as usize,
    };
    let status = if start > 0 {
        let stated = if behavior == Behavior::WrongRange {
            start + 1
        } else {
            start
        };
        let last = match behavior {
            Behavior::ShortRange => body.len() - 2,
            _ => body.len() - 1,
        };
        format!(
            "206 Partial Content\r\nContent-Range: bytes {stated}-{last}/{}",
            body.len()
        )
    } else {
        "200 OK".into()
    };
    let rest = &body[start..];
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\n\r\n",
        rest.len()
    )?;
    match behavior {
        Behavior::DropsAfter(count) if path == ZIP => {
            stream.write_all(&rest[..count.min(rest.len())])?
        }
        Behavior::TricklesAfter(count) if path == ZIP => {
            let (first, trickle) = rest.split_at(count.min(rest.len()));
            stream.write_all(first)?;
            for byte in trickle {
                if stopping.load(Ordering::SeqCst) {
                    break;
                }
                stream.write_all(&[*byte])?;
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        _ => stream.write_all(rest)?,
    }
    Ok(())
}

struct TcpHttp;

impl HttpClient for TcpHttp {
    fn get_bytes(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>> {
        let mut sink = BytesSink::new(max_bytes);
        self.stream(url, max_bytes, &[], &mut sink, &CancelToken::default())?;
        Ok(sink.out)
    }

    fn stream(
        &self,
        url: &str,
        _max_bytes: usize,
        headers: &[(&str, &str)],
        sink: &mut dyn ResponseSink,
        _cancel: &CancelToken,
    ) -> Result<()> {
        let (host, path) = url
            .strip_prefix("http://")
            .and_then(|rest| rest.split_once('/'))
            .context("Bad test URL")?;
        let mut stream = TcpStream::connect(host)?;
        write!(stream, "GET /{path} HTTP/1.1\r\nHost: {host}\r\n")?;
        for (name, value) in headers {
            write!(stream, "{name}: {value}\r\n")?;
        }
        write!(stream, "\r\n")?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let mut head = ResponseHead {
            status: line.split(' ').nth(1).context("No status")?.parse()?,
            ..Default::default()
        };
        loop {
            let mut line = String::new();
            reader.read_line(&mut line)?;
            match line.trim().split_once(": ") {
                Some(("Content-Length", value)) => head.content_length = Some(value.parse()?),
                Some(("Content-Range", value)) => head.content_range = Some(value.into()),
                Some(_) => {}
                None => break,
            }
        }
        sink.head(&head)?;
        let mut buffer = [0; 8192];
        loop {
            let count = reader.read(&mut buffer)?;
            if count == 0 {
                return Ok(());
            }
            sink.chunk(&buffer[..count])?;
        }
    }
}

struct Fixture {
    dir: tempfile::TempDir,
    archive: Vec<u8>,
    sums: String,
}

impl Fixture {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        fs::create_dir_all(dir.path().join("bin"))?;
        fs::write(dir.path().join("bin/version.json"), OLD_VERSION)?;
        let mut state = 0x9e37_79b9_u32;
        let noise: Vec<u8> = (0..600_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        for (name, bytes) in [
            ("bin/version.json", NEW_VERSION.as_bytes()),
            ("bin/payload.bin", noise.as_slice()),
        ] {
            zip.start_file(name, options)?;
            zip.write_all(bytes)?;
        }
        let archive = zip.finish()?.into_inner();
        let sums = format!("{:x}  {ARCHIVE}\n", Sha256::digest(&archive));
        Ok(Self { dir, archive, sums })
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn serve(&self, behavior: Behavior) -> Result<(Server, ReleaseInfo)> {
        self.serve_bytes(behavior, &self.archive)
    }

    fn serve_bytes(&self, behavior: Behavior, archive: &[u8]) -> Result<(Server, ReleaseInfo)> {
        let server = Server::start(behavior, &[(ZIP, archive), (SUMS, self.sums.as_bytes())])?;
        let info = ReleaseInfo {
            tag: "v0.7.1".into(),
            version: "0.7.1".into(),
            notes: String::new(),
            prerelease: false,
            html_url: None,
            asset_name: Some(ARCHIVE.into()),
            asset_url: Some(server.url(ZIP)),
            asset_sha256: None,
            asset_parts: vec![],
            checksums_url: Some(server.url(SUMS)),
            total_bytes: Some(archive.len() as u64),
            source: None,
        };
        Ok((server, info))
    }

    fn part_path(&self) -> PathBuf {
        let name = format!("{PART_PREFIX}{}.part", &self.sums[..16]);
        self.root().join(name)
    }

    fn leave_part(&self, length: usize) -> Result<()> {
        Ok(fs::write(self.part_path(), &self.archive[..length])?)
    }

    fn update(&self, info: &ReleaseInfo) -> Result<UpdateApplyReport> {
        download_and_apply_update(self.root(), info, &TcpHttp, None, &CancelToken::default())
    }

    fn installed_version(&self) -> Result<String> {
        Ok(fs::read_to_string(self.root().join("bin/version.json"))?)
    }

    fn assert_updated(&self) -> Result<()> {
        assert_eq!(self.installed_version()?, NEW_VERSION);
        assert!(!self.part_path().exists());
        Ok(())
    }
}

#[test]
fn download_streams_the_full_archive_to_disk_and_verifies_it() -> Result<()> {
    let fixture = Fixture::new()?;
    let (server, info) = fixture.serve(Behavior::Ranges)?;
    let (part, digest) = download_and_verify_release(
        fixture.root(),
        &info,
        &TcpHttp,
        None,
        &CancelToken::default(),
    )?;
    assert_eq!(digest, fixture.sums[..64]);
    drop(part);
    assert_eq!(fs::read(fixture.part_path())?, fixture.archive);
    assert_eq!(server.ranges(ZIP), [None]);

    fixture.update(&info)?;
    assert_eq!(server.ranges(ZIP), [None]);
    fixture.assert_updated()
}

#[test]
fn cancel_stops_a_slow_download_and_keeps_the_partial_file() -> Result<()> {
    let fixture = Fixture::new()?;
    let received = 200_000;
    let (server, info) = fixture.serve(Behavior::TricklesAfter(received))?;
    let cancel = CancelToken::default();
    let (root, token, release) = (fixture.root().to_owned(), cancel.clone(), info.clone());
    let worker = std::thread::spawn(move || {
        download_and_apply_update(&root, &release, &TcpHttp, None, &token).map(|_| ())
    });
    let started = Instant::now();
    while fs::metadata(fixture.part_path()).map_or(0, |meta| meta.len()) < received as u64 {
        assert!(started.elapsed() < DEADLINE && !worker.is_finished());
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(cancel.cancel());
    let canceled = Instant::now();
    while !worker.is_finished() {
        assert!(canceled.elapsed() < Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(2));
    }
    let error = worker.join().unwrap().unwrap_err();
    assert!(format!("{error:#}").contains("canceled"), "{error:#}");
    assert_eq!(fixture.installed_version()?, OLD_VERSION);
    let kept = fs::read(fixture.part_path())?;
    assert!(kept.len() >= received && fixture.archive.starts_with(&kept));
    drop(server);

    let (server, info) = fixture.serve(Behavior::Ranges)?;
    fixture.update(&info)?;
    assert_eq!(server.ranges(ZIP), [Some(kept.len() as u64)]);
    fixture.assert_updated()
}

#[test]
fn interrupted_download_resumes_with_a_range_request() -> Result<()> {
    let fixture = Fixture::new()?;
    let (server, info) = fixture.serve(Behavior::DropsAfter(150_000))?;
    let error = fixture.update(&info).unwrap_err();
    assert!(format!("{error:#}").contains("stopped early"), "{error:#}");
    drop(server);
    assert_eq!(fs::metadata(fixture.part_path())?.len(), 150_000);

    let (server, info) = fixture.serve(Behavior::Ranges)?;
    fixture.update(&info)?;
    assert_eq!(server.ranges(ZIP), [Some(150_000)]);
    fixture.assert_updated()
}

#[test]
fn servers_without_usable_ranges_restart_from_zero() -> Result<()> {
    for (behavior, requests) in [
        (Behavior::IgnoresRange, vec![Some(150_000)]),
        (Behavior::WrongRange, vec![Some(150_000), None]),
        (Behavior::ShortRange, vec![Some(150_000), None]),
    ] {
        let fixture = Fixture::new()?;
        fixture.leave_part(150_000)?;
        let (server, info) = fixture.serve(behavior)?;
        fixture.update(&info)?;
        assert_eq!(server.ranges(ZIP), requests);
        fixture.assert_updated()?;
    }
    Ok(())
}

#[test]
fn damaged_partial_file_is_replaced_before_unpacking() -> Result<()> {
    let fixture = Fixture::new()?;
    fs::write(fixture.part_path(), vec![0xaa; 150_000])?;
    let (server, info) = fixture.serve(Behavior::Ranges)?;
    fixture.update(&info)?;
    assert_eq!(server.ranges(ZIP), [Some(150_000), None]);
    fixture.assert_updated()
}

#[test]
fn tampered_archive_is_rejected_fresh_or_resumed() -> Result<()> {
    for resumed in [0, 150_000] {
        let fixture = Fixture::new()?;
        if resumed > 0 {
            fixture.leave_part(resumed)?;
        }
        let mut tampered = fixture.archive.clone();
        let last = tampered.len() - 200_000;
        tampered[last] ^= 1;
        let (_server, info) = fixture.serve_bytes(Behavior::Ranges, &tampered)?;
        let error = fixture.update(&info).unwrap_err();
        assert!(format!("{error:#}").contains("SHA-256"), "{error:#}");
        assert_eq!(fixture.installed_version()?, OLD_VERSION);
        assert!(!fixture.root().join("bin/payload.bin").exists());
        assert!(!fixture.part_path().exists());
    }
    Ok(())
}

#[test]
fn stale_partial_files_are_removed() -> Result<()> {
    let fixture = Fixture::new()?;
    let stale = fixture
        .root()
        .join(format!("{PART_PREFIX}0123456789abcdef.part"));
    fs::write(&stale, b"old release")?;
    fixture.leave_part(1000)?;
    let (_server, info) = fixture.serve(Behavior::DropsAfter(10))?;
    assert!(fixture.update(&info).is_err());
    assert!(!stale.exists() && fixture.part_path().exists());
    discard_partial_downloads(fixture.root());
    assert!(!fixture.part_path().exists());
    Ok(())
}

#[test]
fn content_ranges_need_a_complete_and_possible_byte_range() {
    let bytes = |first, end, total| Some(ContentRange::Bytes { first, end, total });
    for (raw, expected) in [
        ("bytes 5-9/10", bytes(5, 10, Some(10))),
        (" bytes 0-0/1 ", bytes(0, 1, Some(1))),
        ("bytes 5-7/10", bytes(5, 8, Some(10))),
        ("bytes 5-9/*", bytes(5, 10, None)),
        ("bytes */10", Some(ContentRange::Unsatisfied { total: 10 })),
        ("bytes */*", None),
        ("bytes 5-/10", None),
        ("bytes 5/10", None),
        ("bytes -9/10", None),
        ("bytes 9-5/10", None),
        ("bytes 5-10/10", None),
        ("bytes 5-9/", None),
        ("bytes 5-9", None),
        ("bytes +5-9/10", None),
        ("bytes 5-18446744073709551615/*", None),
        ("bytes 5-9/18446744073709551616", None),
        ("items 5-9/10", None),
        ("bytes5-9/10", None),
        ("", None),
    ] {
        assert_eq!(parse_content_range(raw), expected, "{raw:?}");
    }
}

#[test]
fn a_resumed_response_has_to_match_the_requested_range_exactly() -> Result<()> {
    let mut file = tempfile::tempfile()?;
    let cancel = CancelToken::default();
    for (length, range, accepted) in [
        (Some(50), Some("bytes 50-99/100"), true),
        (None, Some("bytes 50-99/100"), true),
        (Some(50), Some("bytes 50-99/*"), true),
        (Some(49), Some("bytes 50-99/100"), false),
        (Some(u64::MAX), Some("bytes 50-99/100"), false),
        (Some(50), Some("bytes 49-98/100"), false),
        (Some(50), None, false),
    ] {
        let mut sink = PartSink {
            file: &mut file,
            start: 0,
            offset: 50,
            done: 0,
            total: None,
            already_complete: false,
            range_rejected: false,
            cancel: &cancel,
            on_progress: &mut |_, _| {},
        };
        let head = ResponseHead {
            status: 206,
            content_length: length,
            content_range: range.map(str::to_owned),
        };
        assert_eq!(sink.head(&head).is_ok(), accepted, "{length:?} {range:?}");
        assert_eq!(sink.range_rejected, !accepted);
        if accepted {
            assert_eq!((sink.done, sink.total), (50, Some(100)));
            sink.chunk(&[0; 50])?;
            assert!(sink.chunk(&[0]).is_err());
        }
    }
    Ok(())
}

#[test]
fn a_cancel_and_the_commit_never_both_win() {
    for _ in 0..200 {
        let token = CancelToken::default();
        let (canceler, start) = (token.clone(), Arc::new(std::sync::Barrier::new(2)));
        let ready = start.clone();
        let worker = std::thread::spawn(move || {
            ready.wait();
            canceler.cancel()
        });
        start.wait();
        let committed = token.commit().is_ok();
        let canceled = worker.join().unwrap();
        assert_ne!(committed, canceled);
        assert_eq!(token.is_canceled(), canceled);
        assert_eq!(token.can_cancel(), canceled);
    }
}

#[test]
fn cancel_is_refused_once_files_are_being_replaced() {
    let token = CancelToken::default();
    assert!(token.can_cancel() && token.commit().is_ok());
    assert!(!token.can_cancel() && !token.cancel());
}
