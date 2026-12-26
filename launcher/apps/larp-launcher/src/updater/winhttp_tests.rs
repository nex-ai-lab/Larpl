use super::*;
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

const TIMEOUTS: Timeouts = Timeouts {
    resolve_ms: 60_000,
    connect_ms: 60_000,
    send_ms: 60_000,
    receive_ms: 60_000,
};
const SETTLES_WITHIN: Duration = Duration::from_secs(5);

#[derive(Default)]
struct Collected {
    head: ResponseHead,
    body: Vec<u8>,
    progress: Arc<AtomicUsize>,
}

impl ResponseSink for Collected {
    fn head(&mut self, head: &ResponseHead) -> Result<()> {
        self.head = head.clone();
        self.progress.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn chunk(&mut self, bytes: &[u8]) -> Result<()> {
        self.body.extend_from_slice(bytes);
        self.progress.fetch_add(bytes.len(), Ordering::SeqCst);
        Ok(())
    }
}

fn serve(
    reply: impl Fn(&mut TcpStream) -> std::io::Result<()> + Send + 'static,
) -> Result<SocketAddr> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?;
    std::thread::spawn(move || {
        let mut open = Vec::new();
        for mut stream in listener.incoming().flatten() {
            let _ = reply(&mut stream);
            open.push(stream);
        }
    });
    Ok(address)
}

fn request(stream: &mut TcpStream) -> std::io::Result<String> {
    let mut request = Vec::new();
    let mut byte = [0];
    while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte)? == 1 {
        request.push(byte[0]);
    }
    Ok(String::from_utf8_lossy(&request).into_owned())
}

fn cancel_once(url: &str, stalled_after: usize) -> Result<Duration> {
    let target = Target::parse(url)?;
    let cancel = CancelToken::default();
    let progress = Arc::new(AtomicUsize::new(0));
    let mut sink = Collected {
        progress: progress.clone(),
        ..Default::default()
    };
    let token = cancel.clone();
    let worker =
        std::thread::spawn(move || stream(&target, &TIMEOUTS, &[], &mut sink, &token).err());
    let started = Instant::now();
    while progress.load(Ordering::SeqCst) < stalled_after {
        ensure!(
            started.elapsed() < Duration::from_secs(20),
            "Nothing arrived"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    std::thread::sleep(Duration::from_millis(100));
    ensure!(
        !worker.is_finished(),
        "The transfer ended before the cancel"
    );
    assert!(cancel.cancel());
    let canceled = Instant::now();
    let error = worker.join().unwrap().context("The transfer finished")?;
    assert!(
        format!("{error:#}").contains("Update canceled"),
        "{error:#}"
    );
    Ok(canceled.elapsed())
}

#[test]
fn canceling_a_stalled_transfer_returns_at_once_at_every_stage() -> Result<()> {
    let silent = serve(|_| Ok(()))?;
    let stalled_body = serve(|stream| {
        request(stream)?;
        stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\npartial")
    })?;
    for (stage, url, stalled_after) in [
        ("TLS handshake", format!("https://{silent}/a"), 0),
        ("response", format!("http://{silent}/a"), 0),
        (
            "body",
            format!("http://{stalled_body}/a"),
            1 + "partial".len(),
        ),
    ] {
        for _ in 0..10 {
            let took = cancel_once(&url, stalled_after).context(stage)?;
            assert!(took < SETTLES_WITHIN, "{stage} took {took:?}");
        }
    }
    Ok(())
}

#[test]
fn a_transfer_delivers_the_head_and_every_byte() -> Result<()> {
    let body: Vec<u8> = (0..300_000u32).map(|n| (n * 31 >> 3) as u8).collect();
    let served = body.clone();
    let address = serve(move |stream| {
        let request = request(stream)?;
        assert!(
            request.starts_with("GET /file?x=1 HTTP/1.1\r\n"),
            "{request}"
        );
        assert!(request.contains("\r\nRange: bytes=5-\r\n"), "{request}");
        write!(
            stream,
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-300004/300005\r\nContent-Length: {}\r\n\r\n",
            served.len()
        )?;
        stream.write_all(&served)
    })?;
    let target = Target::parse(&format!("http://{address}/file?x=1"))?;
    let mut sink = Collected::default();
    let headers = [("Range", "bytes=5-")];
    stream(
        &target,
        &TIMEOUTS,
        &headers,
        &mut sink,
        &CancelToken::default(),
    )?;
    assert_eq!(
        sink.head,
        ResponseHead {
            status: 206,
            content_length: Some(300_000),
            content_range: Some("bytes 5-300004/300005".into()),
        }
    );
    assert!(sink.body == body);
    Ok(())
}

#[test]
fn a_dropped_connection_is_an_error() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?;
    drop(listener);
    let target = Target::parse(&format!("http://{address}/a"))?;
    let refused = stream(
        &target,
        &TIMEOUTS,
        &[],
        &mut Collected::default(),
        &CancelToken::default(),
    );
    assert!(format!("{:#}", refused.unwrap_err()).contains("No response from 127.0.0.1"));
    Ok(())
}
