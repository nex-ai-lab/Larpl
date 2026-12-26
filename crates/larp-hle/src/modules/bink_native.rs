//! Native Bink 2 player for the direct Native-VI HAL route: the title's 23 `Bink2Scarlett.dll`
//! imports, served without that DLL. Movies are read through the title's own file callbacks and
//! decoded into the planes it registers; a movie the decoder cannot read plays as a neutral
//! picture that still advances in real time.
#![allow(non_snake_case)]

use std::collections::{HashMap, VecDeque};
use std::ffi::{OsStr, c_void};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc;
#[cfg(test)]
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Threading::GetCurrentThreadId;

mod bink2;

/// RVA of the first of the 23 retail Bink IAT slots.
pub const IAT_START: u32 = 0x0679_41c0;
/// The retail Bink imports in IAT order.
pub const IMPORTS: [&str; 23] = [
    "BinkClose",
    "BinkDoFrame",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkFreeGlobals",
    "BinkGetFrameBuffersInfo",
    "BinkGetKeyFrame",
    "BinkGetPlatformInfo",
    "BinkGoto",
    "BinkNextFrame",
    "BinkOpenWithOptions",
    "BinkPause",
    "BinkRegisterFrameBuffers",
    "BinkRequestStopAsyncThreadsMulti",
    "BinkSetMemory",
    "BinkSetOSFileCallbacks",
    "BinkSetSoundSystem",
    "BinkSetVolume",
    "BinkSetWillLoop",
    "BinkShouldSkip",
    "BinkStartAsyncThread",
    "BinkWait",
    "BinkWaitStopAsyncThreadsMulti",
];

/// Function addresses in IAT order, behind the wrappers that skip movies when `LARP_SKIP_BINK`
/// or `LARP_SKIP_INTRO` ask for it.
pub fn hal_table() -> [usize; 23] {
    let native = [
        BinkClose as *const () as usize,
        BinkDoFrame as *const () as usize,
        BinkDoFrameAsyncMulti as *const () as usize,
        BinkDoFrameAsyncWait as *const () as usize,
        BinkFreeGlobals as *const () as usize,
        BinkGetFrameBuffersInfo as *const () as usize,
        BinkGetKeyFrame as *const () as usize,
        BinkGetPlatformInfo as *const () as usize,
        BinkGoto as *const () as usize,
        BinkNextFrame as *const () as usize,
        BinkOpenWithOptions as *const () as usize,
        BinkPause as *const () as usize,
        BinkRegisterFrameBuffers as *const () as usize,
        BinkRequestStopAsyncThreadsMulti as *const () as usize,
        BinkSetMemory as *const () as usize,
        BinkSetOSFileCallbacks as *const () as usize,
        BinkSetSoundSystem as *const () as usize,
        BinkSetVolume as *const () as usize,
        BinkSetWillLoop as *const () as usize,
        BinkShouldSkip as *const () as usize,
        BinkStartAsyncThread as *const () as usize,
        BinkWait as *const () as usize,
        BinkWaitStopAsyncThreadsMulti as *const () as usize,
    ];
    std::array::from_fn(|slot| super::bink::wrap("Bink2Scarlett.dll", IMPORTS[slot], native[slot]))
}

const FROM_MEMORY: u32 = 0x0400_0000;
const WILL_LOOP: u32 = 0x80;
const HAS_ALPHA: u32 = 0x0010_0000;
const NOT_DECODED: u32 = u32::MAX;
const ASYNC_THREAD_INFO: i32 = 0x400;
const MAX_WORKERS: usize = 8;
const FRAME_SETS: usize = 2;
const MAX_FRAME_SETS: usize = 3;
const TABLE_HEAD_BYTES: usize = 24;
const PLANES_PER_SET: usize = 5;
const HEAD_BYTES: usize = 44;
const MAX_FRAMES: u32 = 1_000_000;
const MAX_TRACKS: u32 = 256;
const MAX_WIDTH: u32 = 7680;
const MAX_HEIGHT: u32 = 4800;
const MAX_PACKET_BYTES: u64 = 256 << 20;
const NEUTRAL_Y: u8 = 16;
const NEUTRAL_CHROMA: u8 = 128;
const OPAQUE: u8 = 255;
const MAX_SKIPS: u32 = 3;
const LATE_PERIODS: u32 = 4;
const TITLE_SOUND_MARK: usize = 0x638;
const SOUND_STATE_BYTES: usize = 0x400;
const SOUND_READY: usize = 0x170;
const SOUND_LOCK: usize = 0x178;
const SOUND_UNLOCK: usize = 0x180;
const SOUND_PAUSE: usize = 0x198;
const SOUND_CLOSE: usize = 0x1a8;
const UNITY_VOLUME: i32 = 0x8000;
const MAX_VOLUME: i32 = 0x1_0000;
const MAX_SOUNDS: usize = 16;
const MAX_FEEDS: usize = 4;
const MAX_FEED_BYTES: u32 = 1 << 20;
const QUEUED_SECONDS: usize = 2;
const MAX_QUEUED_SECONDS: usize = 8;
const MIX_PERIOD: Duration = Duration::from_millis(5);

#[repr(C)]
#[allow(dead_code)]
struct Header {
    width: AtomicU32,
    height: AtomicU32,
    frames: AtomicU32,
    frame_num: AtomicU32,
    last_frame_num: AtomicU32,
    frame_rate: AtomicU32,
    frame_rate_div: AtomicU32,
    read_error: AtomicU32,
    open_flags: AtomicU32,
    reserved_24: [u32; 5],
    num_tracks: AtomicU32,
    reserved_3c: [u32; 56],
    paused: AtomicU32,
    reserved_120: [AtomicU32; 440],
}
const _: () = assert!(std::mem::offset_of!(Header, last_frame_num) == 0x10);
const _: () = assert!(std::mem::offset_of!(Header, open_flags) == 0x20);
const _: () = assert!(std::mem::offset_of!(Header, num_tracks) == 0x38);
const _: () = assert!(std::mem::offset_of!(Header, paused) == 0x11c);
const _: () = assert!(std::mem::size_of::<Header>() == 0x800);
const _: () = assert!(TITLE_SOUND_MARK + 4 <= std::mem::size_of::<Header>());

#[repr(C)]
#[derive(Clone, Copy)]
struct RawPlane {
    base: usize,
    allocate: u32,
    pitch: u32,
}
const _: () = assert!(std::mem::size_of::<[RawPlane; PLANES_PER_SET]>() == 80);

type OpenFile = unsafe extern "win64" fn(*mut usize, *const c_void) -> u8;
type ReadFile = unsafe extern "win64" fn(*mut usize, *mut c_void, u64) -> u64;
type SeekFile = unsafe extern "win64" fn(*mut usize, u64);
type CloseFile = unsafe extern "win64" fn(*mut usize);
type OpenSound = unsafe extern "win64" fn(*mut c_void, u32, i32, u32, *mut c_void) -> i32;
type SoundSystem = unsafe extern "win64" fn(usize) -> Option<OpenSound>;
type SoundReady = unsafe extern "win64" fn(*mut c_void) -> i32;
type SoundLock = unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> i32;
type SoundUnlock = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
type SoundPause = unsafe extern "win64" fn(*mut c_void, i32) -> i32;
type SoundClose = unsafe extern "win64" fn(*mut c_void);

#[derive(Clone, Copy)]
struct FileCallbacks {
    open: OpenFile,
    read: ReadFile,
    seek: SeekFile,
    close: CloseFile,
}

enum Source {
    File { calls: FileCallbacks, slot: Box<[usize; 4]>, at: u64 },
    Memory { base: usize, len: u64 },
}

impl Source {
    fn read(&mut self, from: u64, out: &mut [u8]) -> bool {
        match self {
            Self::File { calls, slot, at } => {
                let _io = lock(&FILE_IO);
                if *at != from {
                    unsafe { (calls.seek)(slot.as_mut_ptr(), from) };
                }
                let mut done = 0;
                while done < out.len() {
                    let rest = &mut out[done..];
                    let got = unsafe {
                        (calls.read)(slot.as_mut_ptr(), rest.as_mut_ptr().cast(), rest.len() as u64)
                    };
                    if got == 0 || got > rest.len() as u64 {
                        break;
                    }
                    done += got as usize;
                }
                *at = from + done as u64;
                done == out.len()
            }
            Self::Memory { base, len } => {
                let inside = from.checked_add(out.len() as u64).is_some_and(|end| end <= *len);
                if inside {
                    let from = (*base + from as usize) as *const u8;
                    unsafe { std::ptr::copy_nonoverlapping(from, out.as_mut_ptr(), out.len()) };
                }
                inside
            }
        }
    }

    fn close(&mut self) {
        if let Self::File { calls, slot, .. } = self {
            let _io = lock(&FILE_IO);
            unsafe { (calls.close)(slot.as_mut_ptr()) };
        }
    }
}

fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    let field = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([field[0], field[1], field[2], field[3]]))
}

#[derive(Clone, Copy)]
struct Span {
    start: u64,
    len: u32,
    key: bool,
}

struct Container {
    fourcc: [u8; 4],
    width: u32,
    height: u32,
    rate: u32,
    rate_div: u32,
    video_flags: u32,
    tracks: u32,
    sounds: Vec<bink2::AudioTrack>,
    spans: Vec<Span>,
}

impl Container {
    fn read(source: &mut Source) -> Option<Self> {
        let mut head = [0; HEAD_BYTES];
        if !source.read(0, &mut head) {
            return None;
        }
        let field = |at| le32(&head, at).unwrap_or(0);
        let fourcc = [head[0], head[1], head[2], head[3]];
        let (bink1, bink2) = (fourcc.starts_with(b"BIK"), fourcc.starts_with(b"KB2"));
        let (frames, width, height, tracks) = (field(8), field(20), field(24), field(40));
        let stated = (bink1 || bink2)
            && (1..=MAX_FRAMES).contains(&frames)
            && (1..=MAX_WIDTH).contains(&width)
            && (1..=MAX_HEIGHT).contains(&height)
            && tracks <= MAX_TRACKS;
        if !stated {
            return None;
        }
        let file_bytes = u64::from(field(4)) + 8;
        if let Source::Memory { len, .. } = source {
            *len = file_bytes;
        }
        let revised = (bink1 && fourcc[3] == b'k')
            || (bink2 && (b'i'..=b'n').contains(&fourcc[3]));
        let tables_at = HEAD_BYTES + if revised { 4 } else { 0 };
        let index_at = tracks as usize * 12;
        let mut tables = vec![0; index_at + frames as usize * 4];
        if !source.read(tables_at as u64, &mut tables) {
            return None;
        }
        let sounds = (0..tracks as usize).map(|track| {
            let column = |column: usize| le32(&tables, (column * tracks as usize + track) * 4);
            let stated = column(1)?;
            Some(bink2::AudioTrack {
                max_decoded_size: column(0)?,
                sample_rate: stated as u16,
                flags: (stated >> 16) as u16,
                id: column(2)?,
            })
        });
        let sounds = sounds.collect::<Option<Vec<_>>>()?;
        let mut spans = Vec::with_capacity(frames as usize);
        for frame in 0..frames as usize {
            let raw = le32(&tables, index_at + frame * 4)?;
            let next = le32(&tables, index_at + frame * 4 + 4).map_or(file_bytes, u64::from);
            let (start, end) = (u64::from(raw & !1), next & !1);
            if end <= start || end > file_bytes || end - start > MAX_PACKET_BYTES {
                return None;
            }
            spans.push(Span { start, len: (end - start) as u32, key: frame == 0 || raw & 1 != 0 });
        }
        let (rate, rate_div) = match (field(28), field(32)) {
            (0, _) | (_, 0) => (30, 1),
            stated => stated,
        };
        let video_flags = field(36);
        Some(Self { fourcc, width, height, rate, rate_div, video_flags, tracks, sounds, spans })
    }

    fn frames(&self) -> u32 {
        self.spans.len() as u32
    }

    fn name(&self) -> String {
        String::from_utf8_lossy(&self.fourcc).into_owned()
    }

    fn decodes(&self) -> bool {
        self.fourcc.starts_with(b"KB2") && bink2::container::is_known_revision(self.fourcc[3])
    }

    fn key(&self, frame: u32) -> bool {
        self.spans[frame as usize - 1].key
    }

    fn key_before(&self, frame: u32) -> u32 {
        (1..=frame).rev().find(|&at| self.key(at)).unwrap_or(1)
    }

    fn key_after(&self, frame: u32) -> Option<u32> {
        (frame..=self.frames()).find(|&at| self.key(at))
    }

    fn plane_sizes(&self) -> [(usize, usize); 4] {
        let (width, height) = (self.width as usize, self.height as usize);
        let chroma = (width.div_ceil(2), height.div_ceil(2));
        [(width, height), chroma, chroma, (width, height)]
    }

    unsafe fn wanted_tracks(&self, wanted: u32, ids: *const u32) -> (u32, Option<usize>) {
        let wanted = wanted.min(self.tracks) as usize;
        if ids.is_null() {
            return (wanted as u32, (wanted != 0).then_some(0));
        }
        let mut found = (0..wanted).filter_map(|at| {
            let id = unsafe { ids.add(at).read_unaligned() };
            self.sounds.iter().position(|sound| sound.id == id)
        });
        let first = found.next();
        (u32::from(first.is_some()) + found.count() as u32, first)
    }
}

#[derive(Clone, Copy)]
struct Target {
    base: usize,
    pitch: usize,
    width: usize,
    height: usize,
}

impl Target {
    fn row(&self, row: usize) -> *mut u8 {
        (self.base + row * self.pitch) as *mut u8
    }

    fn copy(&self, plane: &bink2::PlaneRows<'_>) {
        let width = plane.width.min(self.width);
        for row in 0..plane.height.min(self.height) {
            let from = plane.row(row).as_ptr();
            unsafe { std::ptr::copy_nonoverlapping(from, self.row(row), width) };
        }
    }

    fn fill(&self, value: u8) {
        for row in 0..self.height {
            unsafe { std::ptr::write_bytes(self.row(row), value, self.width) };
        }
    }
}

struct Targets {
    table: usize,
    sets: Vec<[Option<Target>; 4]>,
    next: usize,
}

impl Targets {
    unsafe fn read(table: *mut c_void, container: &Container, next: usize) -> Option<Self> {
        let head = unsafe { table.cast::<[u32; 6]>().read_unaligned() };
        let sizes = container.plane_sizes();
        let stated = [sizes[0].0, sizes[0].1, sizes[1].0, sizes[1].1].map(|size| size as u32);
        let total = head[0] as usize;
        if !(1..=MAX_FRAME_SETS).contains(&total) || head[1..5] != stated {
            return None;
        }
        let sets = (0..total).map(|set| {
            let at = TABLE_HEAD_BYTES + set * std::mem::size_of::<[RawPlane; PLANES_PER_SET]>();
            let planes = unsafe {
                table.cast::<u8>().add(at).cast::<[RawPlane; PLANES_PER_SET]>().read_unaligned()
            };
            std::array::from_fn(|plane| {
                let (RawPlane { base, allocate, pitch }, (width, height)) = (planes[plane], sizes[plane]);
                let pitch = pitch as usize;
                (allocate != 0 && base >= 0x10000 && pitch >= width)
                    .then_some(Target { base, pitch, width, height })
            })
        });
        Some(Self { table: table as usize, sets: sets.collect(), next })
    }

    fn paint(set: &[Option<Target>; 4], planes: Option<[Option<bink2::PlaneRows<'_>>; 4]>) {
        let planes = planes.unwrap_or([None; 4]);
        let blank = [NEUTRAL_Y, NEUTRAL_CHROMA, NEUTRAL_CHROMA, OPAQUE];
        for ((target, plane), blank) in set.iter().copied().zip(planes).zip(blank) {
            match (target, plane) {
                (Some(target), Some(plane)) => target.copy(&plane),
                (Some(target), None) => target.fill(blank),
                (None, _) => {}
            }
        }
    }

    fn present(&mut self, picture: Option<[Option<bink2::PlaneRows<'_>>; 4]>) {
        let set = self.next % self.sets.len();
        Self::paint(&self.sets[set], picture);
        unsafe { (self.table as *mut u32).add(5).write_unaligned(set as u32) };
        self.next = set + 1;
    }

    fn blank(&self) {
        for set in &self.sets {
            Self::paint(set, None);
        }
    }
}

struct Speaker {
    state: Box<[u128; SOUND_STATE_BYTES / 16]>,
    ready: SoundReady,
    lock: SoundLock,
    unlock: SoundUnlock,
    pause: Option<SoundPause>,
    close: Option<SoundClose>,
}

impl Speaker {
    unsafe fn open(open: OpenSound, rate: u32, channels: usize, movie: *mut c_void) -> Option<Self> {
        let mut state = Box::new([0; SOUND_STATE_BYTES / 16]);
        let block = state.as_mut_ptr().cast::<c_void>();
        if unsafe { open(block, rate, channels as i32, 0, movie) } == 0 {
            return None;
        }
        let slot = |at: usize| unsafe { block.cast::<u8>().add(at) };
        let (ready, lock, unlock, pause, close) = unsafe {
            (
                slot(SOUND_READY).cast::<Option<SoundReady>>().read_unaligned(),
                slot(SOUND_LOCK).cast::<Option<SoundLock>>().read_unaligned(),
                slot(SOUND_UNLOCK).cast::<Option<SoundUnlock>>().read_unaligned(),
                slot(SOUND_PAUSE).cast::<Option<SoundPause>>().read_unaligned(),
                slot(SOUND_CLOSE).cast::<Option<SoundClose>>().read_unaligned(),
            )
        };
        let (Some(ready), Some(lock), Some(unlock)) = (ready, lock, unlock) else {
            if let Some(close) = close {
                unsafe { close(block) };
            }
            return None;
        };
        Some(Self { state, ready, lock, unlock, pause, close })
    }

    fn block(&mut self) -> *mut c_void {
        self.state.as_mut_ptr().cast()
    }
}

struct Queue {
    samples: Box<[i16]>,
    start: usize,
    len: usize,
}

impl Queue {
    fn push(&mut self, pcm: &[i16]) {
        let room = self.samples.len();
        let pcm = &pcm[pcm.len().saturating_sub(room)..];
        let dropped = (self.len + pcm.len()).saturating_sub(room);
        self.start = (self.start + dropped) % room;
        self.len -= dropped;
        let at = (self.start + self.len) % room;
        let head = pcm.len().min(room - at);
        self.samples[at..at + head].copy_from_slice(&pcm[..head]);
        self.samples[..pcm.len() - head].copy_from_slice(&pcm[head..]);
        self.len += pcm.len();
    }

    unsafe fn pop(&mut self, out: *mut u8, bytes: usize, channels: usize, volume: i32) -> usize {
        let samples = (bytes / 2).min(self.len) / channels * channels;
        for at in 0..samples {
            let sample = i32::from(self.samples[(self.start + at) % self.samples.len()]);
            let scaled = (sample * volume) >> 15;
            let scaled = scaled.clamp(i16::MIN.into(), i16::MAX.into()) as i16;
            unsafe { out.add(at * 2).cast::<i16>().write_unaligned(scaled) };
        }
        self.start = (self.start + samples) % self.samples.len();
        self.len -= samples;
        samples * 2
    }

    fn clear(&mut self) {
        (self.start, self.len) = (0, 0);
    }
}

struct Line {
    queue: Queue,
    speaker: Option<Speaker>,
}

struct Sound {
    line: Mutex<Line>,
    channels: usize,
    volume: AtomicI32,
    paused: AtomicBool,
    next: AtomicU32,
    seeks: AtomicU32,
}

impl Sound {
    fn queue(&self, pcm: &[i16], seeks: u32, frame: u32) {
        let mut line = lock(&self.line);
        if self.seeks.load(Relaxed) == seeks {
            line.queue.push(pcm);
            self.next.store(frame + 1, Relaxed);
        }
    }

    fn restart(&self, seeks: u32) {
        let mut line = lock(&self.line);
        if self.seeks.load(Relaxed) == seeks {
            line.queue.clear();
        }
    }

    fn seek(&self, frame: u32, frames: u32) {
        let mut line = lock(&self.line);
        let next = self.next.load(Relaxed);
        let continues = frame == next || frame + 1 == next || (frame == 1 && next == frames + 1);
        if !continues {
            self.seeks.fetch_add(1, Relaxed);
            line.queue.clear();
        }
    }

    fn pause(&self, paused: bool) {
        let mut line = lock(&self.line);
        self.paused.store(paused, Relaxed);
        if let Some(speaker) = line.speaker.as_mut()
            && let Some(pause) = speaker.pause
        {
            unsafe { pause(speaker.block(), i32::from(paused)) };
        }
    }

    fn close(&self) {
        let mut line = lock(&self.line);
        line.queue.clear();
        if let Some(mut speaker) = line.speaker.take()
            && let Some(close) = speaker.close
        {
            unsafe { close(speaker.block()) };
        }
    }

    fn mix(&self) {
        let mut line = lock(&self.line);
        let Line { queue, speaker } = &mut *line;
        let Some(speaker) = speaker.as_mut().filter(|_| !self.paused.load(Relaxed)) else { return };
        let (block, volume) = (speaker.block(), self.volume.load(Relaxed));
        for _ in 0..MAX_FEEDS {
            if queue.len < self.channels || unsafe { (speaker.ready)(block) } == 0 {
                return;
            }
            let (mut out, mut room) = (std::ptr::null_mut(), 0);
            let locked = unsafe { (speaker.lock)(block, &raw mut out, &raw mut room) } != 0;
            if !locked || (out as usize) < 0x10000 || room > MAX_FEED_BYTES {
                return;
            }
            let fed = unsafe { queue.pop(out, room as usize, self.channels, volume) };
            unsafe { (speaker.unlock)(block, fed as u32) };
            if fed == 0 {
                return;
            }
        }
    }
}

struct Voice {
    sound: Arc<Sound>,
    track: usize,
    decoder: bink2::AudioDecoder,
    pcm: Vec<i16>,
    seeks: u32,
    silenced: bool,
}

impl Voice {
    unsafe fn open(container: &Container, track: usize, movie: *mut c_void) -> Option<Self> {
        let open = (*lock(&SOUND_SYSTEM))?;
        let stated = container.sounds[track];
        let decoder = match bink2::AudioDecoder::new(&stated, container.fourcc[3]) {
            Ok(decoder) => decoder,
            Err(why) => {
                tracing::warn!(track, %why, "native Bink: the movie's sound stays silent");
                return None;
            }
        };
        let (rate, channels) = (decoder.sample_rate(), usize::from(decoder.channels()));
        let Some(speaker) = (unsafe { Speaker::open(open, rate, channels, movie) }) else {
            tracing::warn!(track, rate, channels, "native Bink: the title opened no sound output");
            return None;
        };
        let second = rate as usize * channels;
        let longest = (stated.max_decoded_size as usize / 2).min(second * MAX_QUEUED_SECONDS);
        let queued = (second * QUEUED_SECONDS).max(longest * 2).min(second * MAX_QUEUED_SECONDS);
        let queue = Queue { samples: vec![0; queued / channels * channels].into(), start: 0, len: 0 };
        let sound = Sound {
            line: Mutex::new(Line { queue, speaker: Some(speaker) }),
            channels,
            volume: AtomicI32::new(UNITY_VOLUME),
            paused: AtomicBool::new(false),
            next: AtomicU32::new(1),
            seeks: AtomicU32::new(0),
        };
        let pcm = Vec::with_capacity(queued + decoder.block_samples() * channels * 2);
        Some(Self { sound: Arc::new(sound), track, decoder, pcm, seeks: 0, silenced: false })
    }

    fn hear(&mut self, frame: u32, frames: u32, payload: &[u8], shown: bool, seeks: u32) {
        if self.silenced {
            return;
        }
        let next = self.sound.next.load(Relaxed);
        let sought = seeks != self.seeks;
        if sought || frame != next {
            if !shown || (!sought && frame + 1 == next) {
                return;
            }
            self.decoder.reset();
            if sought || frame != 1 || next != frames + 1 {
                self.sound.restart(seeks);
            }
        }
        self.seeks = seeks;
        self.pcm.clear();
        let (decoder, pcm) = (&mut self.decoder, &mut self.pcm);
        let decoded = catch_unwind(AssertUnwindSafe(|| decoder.decode_bounded(payload, pcm)));
        let why = match decoded {
            Ok(Ok(())) => {
                self.sound.queue(&self.pcm, seeks, frame);
                return;
            }
            Ok(Err(why)) => why,
            Err(_) => bink2::Error::InvalidData("the sound decoder panicked"),
        };
        self.silenced = true;
        tracing::warn!(frame, %why, "native Bink: the movie's sound stays silent");
    }
}

struct Mixer {
    sounds: Vec<Arc<Sound>>,
    thread: Option<JoinHandle<()>>,
    stops: u32,
}

impl Mixer {
    fn run(stops: u32) {
        loop {
            let mut playing = [const { None }; MAX_SOUNDS];
            {
                let idle = |mixer: &mut Mixer| mixer.stops == stops && mixer.sounds.is_empty();
                let mixer = MIXING.wait_while(lock(&MIXER), idle)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if mixer.stops != stops {
                    return;
                }
                for (slot, sound) in playing.iter_mut().zip(&mixer.sounds) {
                    *slot = Some(Arc::clone(sound));
                }
            }
            for sound in playing.iter().flatten() {
                sound.mix();
            }
            drop(playing);
            std::thread::sleep(MIX_PERIOD);
        }
    }

    fn add(sound: &Arc<Sound>) {
        let mut mixer = lock(&MIXER);
        mixer.sounds.push(Arc::clone(sound));
        if mixer.thread.is_none() {
            let stops = mixer.stops;
            let run = move || Self::run(stops);
            mixer.thread = std::thread::Builder::new().name("bink-sound".into()).spawn(run).ok();
        }
        MIXING.notify_all();
    }

    fn remove(sound: &Arc<Sound>) {
        lock(&MIXER).sounds.retain(|mixed| !Arc::ptr_eq(mixed, sound));
    }

    fn stop() {
        let thread = {
            let mut mixer = lock(&MIXER);
            mixer.sounds.clear();
            mixer.stops = mixer.stops.wrapping_add(1);
            mixer.thread.take()
        };
        MIXING.notify_all();
        if thread.is_some_and(|thread| thread.join().is_err()) {
            tracing::error!("native Bink: the sound thread panicked");
        }
    }
}

struct Video {
    source: Source,
    container: Arc<Container>,
    decoder: Option<bink2::Decoder>,
    decoded: u32,
    degraded: bool,
    targets: Option<Targets>,
    packet: Arc<Vec<u8>>,
    voice: Option<Voice>,
}

impl Video {
    fn degrade(&mut self, frame: u32, why: &str) {
        if !std::mem::replace(&mut self.degraded, true) {
            let fourcc = self.container.name();
            tracing::warn!(frame, why, fourcc, "native Bink: the movie plays as a neutral picture");
        }
        self.decoder = None;
    }

    fn read(&mut self, frame: u32, shown: bool, seeks: u32) -> Option<Range<usize>> {
        let span = self.container.spans[frame as usize - 1];
        let packet = Arc::make_mut(&mut self.packet);
        packet.resize(span.len as usize, 0);
        if !self.source.read(span.start, packet) {
            return None;
        }
        let mut at = 0usize;
        let mut heard = 0..0;
        for track in 0..self.container.tracks as usize {
            let sound = le32(&self.packet, at)? as usize;
            let end = at.checked_add(4 + sound).filter(|&end| end <= self.packet.len())?;
            if self.voice.as_ref().is_some_and(|voice| voice.track == track) {
                heard = at + 4..end;
            }
            at = end;
        }
        if let Some(voice) = self.voice.as_mut() {
            voice.hear(frame, self.container.frames(), &self.packet[heard], shown, seeks);
        }
        Some(at..self.packet.len())
    }

    fn decode(&mut self, frame: u32, picture: Range<usize>, show: bool, threads: usize) -> bool {
        let container = &self.container;
        let key = container.key(frame);
        if self.decoder.is_none() {
            let (revision, flags) = (container.fourcc[3], container.video_flags);
            match bink2::Decoder::with_params(revision, container.width, container.height, flags) {
                Ok(decoder) => self.decoder = Some(decoder),
                Err(why) => {
                    self.degrade(frame, &why.to_string());
                    return false;
                }
            }
        }
        let Some(decoder) = self.decoder.as_mut() else { return false };
        decoder.set_options(bink2::DecoderOptions { threads, ..Default::default() });
        if self.decoded + 1 != frame {
            decoder.reset();
        }
        let targets = self.targets.as_mut();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            decoder.decode_shared_planes(&self.packet, picture, key).map(|decoded| {
                if let (true, Some(targets)) = (show, targets) {
                    targets.present(Some(decoded));
                }
            })
        }));
        match outcome {
            Ok(Ok(())) => {
                self.decoded = frame;
                true
            }
            Ok(Err(why)) => {
                self.degrade(frame, &why.to_string());
                false
            }
            Err(_) => {
                self.degrade(frame, "the decoder panicked");
                false
            }
        }
    }

    fn queue(&mut self, frame: u32, threads: usize, seeks: u32) -> Option<Range<usize>> {
        if self.degraded {
            return None;
        }
        let key = self.container.key_before(frame);
        let first = if (key..frame).contains(&self.decoded) { self.decoded + 1 } else { key };
        for earlier in first..frame {
            let Some(picture) = self.read(earlier, false, seeks) else {
                self.degrade(earlier, "a frame could not be read");
                return None;
            };
            if !self.decode(earlier, picture, false, threads) {
                return None;
            }
        }
        let picture = self.read(frame, true, seeks);
        if picture.is_none() {
            self.degrade(frame, "a frame could not be read");
        }
        picture
    }

    fn show(&mut self, frame: u32, picture: Option<Range<usize>>, threads: usize) {
        let shown = picture.is_some_and(|picture| self.decode(frame, picture, true, threads));
        if !shown && let Some(targets) = self.targets.as_mut() {
            targets.present(None);
        }
    }
}

struct Clock {
    period: Duration,
    played: Duration,
    since: Option<Instant>,
    advances: u32,
    skips: u32,
}

impl Clock {
    fn elapsed(&self) -> Duration {
        self.played + self.since.map_or(Duration::ZERO, |since| since.elapsed())
    }

    fn due(&self) -> Duration {
        self.period * self.advances.saturating_add(1)
    }

    fn rewind(&mut self, played: Duration) {
        self.played = played;
        self.since = self.since.map(|_| Instant::now());
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Activity {
    Idle,
    Running,
    Closed,
}

struct Player {
    header: Box<Header>,
    video: Mutex<Video>,
    container: Arc<Container>,
    clock: Mutex<Clock>,
    activity: Mutex<Activity>,
    idle: Condvar,
    show_micros: AtomicU32,
    sound: Option<Arc<Sound>>,
}

impl Player {
    fn frames(&self) -> u32 {
        self.header.frames.load(Relaxed)
    }

    fn frame(&self) -> u32 {
        self.header.frame_num.load(Relaxed).clamp(1, self.frames())
    }

    fn paused(&self) -> bool {
        self.header.paused.load(Relaxed) != 0
    }

    fn seeks(&self) -> u32 {
        self.sound.as_ref().map_or(0, |sound| sound.seeks.load(Relaxed))
    }

    fn wait_idle(&self, limit: Option<Duration>) -> bool {
        let deadline = limit.map(|limit| Instant::now() + limit);
        let mut activity = lock(&self.activity);
        while *activity == Activity::Running {
            activity = match deadline.map(|deadline| deadline.saturating_duration_since(Instant::now())) {
                None => self.idle.wait(activity).unwrap_or_else(|poisoned| poisoned.into_inner()),
                Some(left) if left.is_zero() => return false,
                Some(left) => {
                    self.idle.wait_timeout(activity, left).unwrap_or_else(|poisoned| poisoned.into_inner()).0
                }
            };
        }
        true
    }

    fn begin(&self, wait: bool) -> bool {
        let mut activity = lock(&self.activity);
        if wait {
            activity = self.idle.wait_while(activity, |a| *a == Activity::Running)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if *activity != Activity::Idle {
            return false;
        }
        *activity = Activity::Running;
        true
    }

    fn close(&self) {
        let mut activity = lock(&self.activity);
        while *activity == Activity::Running {
            activity = self.idle.wait(activity).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        *activity = Activity::Closed;
        drop(activity);
        lock(&self.video).source.close();
        if let Some(sound) = &self.sound {
            sound.close();
        }
    }

    fn finish(&self) {
        *lock(&self.activity) = Activity::Idle;
        self.idle.notify_all();
    }

    fn show_and_wake(&self, frame: u32, threads: usize, seeks: u32) {
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut video = lock(&self.video);
            let picture = video.queue(frame, threads, seeks);
            let began = Instant::now();
            video.show(frame, picture, threads);
            self.header.last_frame_num.store(frame, Relaxed);
            self.show_micros.store(began.elapsed().as_micros().min(u128::from(u32::MAX)) as u32, Relaxed);
        }));
        if result.is_err() {
            tracing::error!("native Bink: showing a frame panicked");
        }
        #[cfg(test)]
        tests::SHOWN_ON.store(unsafe { GetCurrentThreadId() }, Relaxed);
        self.finish();
    }
}

struct Job {
    player: Arc<Player>,
    seeks: u32,
    frame: u32,
    threads: usize,
}

struct JobQueue {
    pending: VecDeque<Job>,
    stopping: bool,
}

struct WorkerQueue {
    jobs: Mutex<JobQueue>,
    ready: Condvar,
}

impl WorkerQueue {
    fn new() -> Self {
        Self {
            jobs: Mutex::new(JobQueue { pending: VecDeque::with_capacity(256), stopping: false }),
            ready: Condvar::new(),
        }
    }

    fn submit(&self, job: Job) -> Result<(), Job> {
        let mut jobs = lock(&self.jobs);
        if jobs.stopping || jobs.pending.len() == jobs.pending.capacity() {
            return Err(job);
        }
        jobs.pending.push_back(job);
        self.ready.notify_one();
        Ok(())
    }

    fn next(&self) -> Option<Job> {
        let mut jobs = self.ready.wait_while(lock(&self.jobs), |jobs| {
            !jobs.stopping && jobs.pending.is_empty()
        }).unwrap_or_else(|poisoned| poisoned.into_inner());
        jobs.pending.pop_front()
    }

    fn stop(&self) {
        lock(&self.jobs).stopping = true;
        self.ready.notify_one();
    }
}

struct Worker {
    queue: Arc<WorkerQueue>,
    thread: JoinHandle<()>,
    thread_id: u32,
}

static FILES: Mutex<Option<FileCallbacks>> = Mutex::new(None);
// The Win64 VFS callbacks can run on the Bink worker. A movie's video mutex
// keeps its slot, seek and read together and close waits for that job to finish.
// Serialize callback invocations across movies as well. The VFS must accept
// worker-thread calls and must not reenter the Bink file callbacks.
static FILE_IO: Mutex<()> = Mutex::new(());
static FALLBACK_WORKER: Mutex<Option<Worker>> = Mutex::new(None);
static SOUND_SYSTEM: Mutex<Option<OpenSound>> = Mutex::new(None);
static MIXER: Mutex<Mixer> = Mutex::new(Mixer { sounds: Vec::new(), thread: None, stops: 0 });
static MIXING: Condvar = Condvar::new();
static PLAYERS: LazyLock<Mutex<HashMap<usize, Arc<Player>>>> = LazyLock::new(Mutex::default);
static WORKERS: Mutex<[Option<Worker>; MAX_WORKERS]> = Mutex::new([const { None }; MAX_WORKERS]);
static TURN: AtomicUsize = AtomicUsize::new(0);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn player(movie: *mut c_void) -> Option<Arc<Player>> {
    lock(&PLAYERS).get(&(movie as usize)).cloned()
}

unsafe fn listed(workers: *const u32, count: i32) -> impl Iterator<Item = usize> {
    let count = if workers.is_null() { 0 } else { count.clamp(0, MAX_WORKERS as i32) as usize };
    (0..count)
        .map(move |at| unsafe { workers.add(at).read_unaligned() } as usize)
        .filter(|&worker| worker < MAX_WORKERS)
}

fn stop(taken: impl IntoIterator<Item = Worker>) {
    for Worker { queue, thread, .. } in taken {
        queue.stop();
        if thread.join().is_err() {
            tracing::error!("native Bink: an async thread panicked");
        }
    }
}

unsafe extern "system" fn BinkSetMemory(allocate: *const c_void, release: *const c_void) {
    tracing::debug!(?allocate, ?release, "native Bink: movies use the runtime's own allocator");
}

unsafe extern "system" fn BinkSetOSFileCallbacks(
    open: Option<OpenFile>,
    read: Option<ReadFile>,
    seek: Option<SeekFile>,
    close: Option<CloseFile>,
) {
    *lock(&FILES) = match (open, read, seek, close) {
        (Some(open), Some(read), Some(seek), Some(close)) => {
            Some(FileCallbacks { open, read, seek, close })
        }
        _ => None,
    };
}

fn sound_wanted(switch: Option<&OsStr>) -> bool {
    switch.is_none_or(|switch| switch != "0")
}

unsafe extern "system" fn BinkSetSoundSystem(system: Option<SoundSystem>, context: usize) -> i32 {
    static WANTED: LazyLock<bool> =
        LazyLock::new(|| sound_wanted(std::env::var_os("LARP_BINK_SOUND").as_deref()));
    let open = system.filter(|_| *WANTED).and_then(|system| unsafe { system(context) });
    tracing::info!(sound = open.is_some(), wanted = *WANTED, "native Bink sound system");
    *lock(&SOUND_SYSTEM) = open;
    1
}

unsafe extern "system" fn BinkSetVolume(movie: *mut c_void, track: u32, volume: i32) {
    if let Some(player) = player(movie)
        && let Some(sound) = &player.sound
        && track == 0
    {
        sound.volume.store(volume.clamp(0, MAX_VOLUME), Relaxed);
    }
}

unsafe extern "system" fn BinkOpenWithOptions(
    source: *const c_void,
    options: *const c_void,
    flags: u32,
) -> *mut c_void {
    let mut input = if flags & FROM_MEMORY != 0 {
        if source.is_null() {
            return std::ptr::null_mut();
        }
        Source::Memory { base: source as usize, len: HEAD_BYTES as u64 }
    } else {
        let Some(calls) = *lock(&FILES) else {
            tracing::warn!("native Bink: a movie was opened before the file callbacks were set");
            return std::ptr::null_mut();
        };
        let mut slot = Box::new([0; 4]);
        let opened = {
            let _io = lock(&FILE_IO);
            unsafe { (calls.open)(slot.as_mut_ptr(), source) }
        };
        if opened == 0 {
            return std::ptr::null_mut();
        }
        Source::File { calls, slot, at: 0 }
    };
    let Some(container) = Container::read(&mut input) else {
        tracing::warn!(flags = format_args!("{flags:#x}"), "native Bink: not a movie this player opens");
        input.close();
        return std::ptr::null_mut();
    };
    let (wanted, ids) = if options.is_null() {
        (1, std::ptr::null())
    } else {
        let option = |at: usize| unsafe { options.cast::<u8>().add(at) };
        unsafe {
            (
                option(0x1c).cast::<u32>().read_unaligned(),
                option(0x20).cast::<*const u32>().read_unaligned(),
            )
        }
    };
    let (sound_tracks, heard) = unsafe { container.wanted_tracks(wanted, ids) };
    let degraded = !container.decodes();
    tracing::info!(
        fourcc = container.name(),
        width = container.width,
        height = container.height,
        frames = container.frames(),
        rate = container.rate,
        rate_div = container.rate_div,
        open_flags = format_args!("{flags:#x}"),
        video_flags = format_args!("{:#x}", container.video_flags),
        sound_tracks = container.tracks,
        sound_rate = heard.map_or(0, |track| container.sounds[track].sample_rate),
        sound_flags = format_args!("{:#x}", heard.map_or(0, |track| container.sounds[track].flags)),
        decoded = !degraded,
        "native Bink movie"
    );
    let header: Box<Header> = Box::new(unsafe { std::mem::zeroed() });
    header.width.store(container.width, Relaxed);
    header.height.store(container.height, Relaxed);
    header.frames.store(container.frames(), Relaxed);
    header.frame_num.store(1, Relaxed);
    header.last_frame_num.store(NOT_DECODED, Relaxed);
    header.frame_rate.store(container.rate, Relaxed);
    header.frame_rate_div.store(container.rate_div, Relaxed);
    header.open_flags.store(flags, Relaxed);
    header.num_tracks.store(sound_tracks, Relaxed);
    let period = Duration::from_secs(u64::from(container.rate_div)) / container.rate;
    let clock = Clock { period, played: Duration::ZERO, since: None, advances: 0, skips: 0 };
    let capacity = container.spans.iter().map(|span| span.len as usize).max().unwrap_or(0);
    let container = Arc::new(container);
    let movie = (&raw const *header) as usize;
    let voice = heard
        .filter(|_| !degraded)
        .and_then(|track| unsafe { Voice::open(&container, track, movie as *mut c_void) });
    let sound = voice.as_ref().map(|voice| Arc::clone(&voice.sound));
    let video = Video {
        source: input,
        container: Arc::clone(&container),
        decoder: None,
        decoded: 0,
        degraded,
        targets: None,
        packet: Arc::new(Vec::with_capacity(if degraded { 0 } else { capacity })),
        voice,
    };
    let player = Player {
        header,
        video: Mutex::new(video),
        container,
        clock: Mutex::new(clock),
        activity: Mutex::new(Activity::Idle),
        idle: Condvar::new(),
        show_micros: AtomicU32::new(0),
        sound,
    };
    if let Some(sound) = &player.sound {
        Mixer::add(sound);
    }
    lock(&PLAYERS).insert(movie, Arc::new(player));
    movie as *mut c_void
}

unsafe extern "system" fn BinkClose(movie: *mut c_void) {
    let Some(player) = lock(&PLAYERS).remove(&(movie as usize)) else { return };
    if let Some(sound) = &player.sound {
        Mixer::remove(sound);
    }
    player.close();
}

unsafe extern "system" fn BinkGetFrameBuffersInfo(movie: *mut c_void, table: *mut c_void) {
    let Some(player) = player(movie) else { return };
    if table.is_null() {
        return;
    }
    let sizes = player.container.plane_sizes();
    let alpha = u32::from(player.container.video_flags & HAS_ALPHA != 0);
    let head = [FRAME_SETS, sizes[0].0, sizes[0].1, sizes[1].0, sizes[1].1, 0].map(|field| field as u32);
    let planes = [1, 1, 1, alpha, 0].map(|allocate| RawPlane { base: 0, allocate, pitch: 0 });
    unsafe {
        table.cast::<[u32; 6]>().write_unaligned(head);
        let sets = table.cast::<u8>().add(TABLE_HEAD_BYTES).cast::<[RawPlane; PLANES_PER_SET]>();
        for set in 0..FRAME_SETS {
            sets.add(set).write_unaligned(planes);
        }
    }
}

unsafe extern "system" fn BinkRegisterFrameBuffers(movie: *mut c_void, table: *mut c_void) {
    let Some(player) = player(movie) else { return };
    player.wait_idle(None);
    let mut video = lock(&player.video);
    let next = video.targets.as_ref().map_or(0, |targets| targets.next);
    video.targets =
        if table.is_null() { None } else { unsafe { Targets::read(table, &video.container, next) } };
    match &video.targets {
        Some(targets) if video.degraded || video.decoded == 0 => targets.blank(),
        Some(_) => {}
        None => tracing::warn!("native Bink: the registered frame buffers are not ones this player fills"),
    }
}

unsafe extern "system" fn BinkDoFrame(movie: *mut c_void) -> i32 {
    if let Some(player) = player(movie)
        && player.begin(true)
    {
        let seeks = player.seeks();
        player.show_and_wake(player.frame(), 1, seeks);
    }
    0
}

unsafe extern "system" fn BinkDoFrameAsyncMulti(
    movie: *mut c_void,
    workers: *const u32,
    count: i32,
) -> i32 {
    let Some(player) = player(movie) else { return 0 };
    if !player.begin(false) {
        return 0;
    }
    let mut running = [const { None }; MAX_WORKERS];
    let mut threads = 0;
    let mut active = 0;
    {
        let pool = lock(&WORKERS);
        for at in unsafe { listed(workers, count) } {
            threads += 1;
            if let Some(worker) = &pool[at] {
                running[active] = Some(Arc::clone(&worker.queue));
                active += 1;
            }
        }
    }
    let mut job = Job {
        seeks: player.seeks(),
        frame: player.frame(),
        threads: threads.clamp(1, MAX_WORKERS),
        player: Arc::clone(&player),
    };
    if active != 0 {
        let start = TURN.fetch_add(1, Relaxed) % active;
        for offset in 0..active {
            let queue = running[(start + offset) % active].as_ref().expect("active worker");
            match queue.submit(job) {
                Ok(()) => return 1,
                Err(returned) => job = returned,
            }
        }
    }
    let mut fallback = lock(&FALLBACK_WORKER);
    if fallback.is_none() {
        *fallback = spawn_worker("bink-async-fallback".into());
    }
    if let Some(worker) = fallback.as_ref()
        && worker.queue.submit(job).is_ok()
    {
        return 1;
    }
    player.finish();
    0
}

unsafe extern "system" fn BinkDoFrameAsyncWait(movie: *mut c_void, microseconds: i32) -> i32 {
    let Some(player) = player(movie) else { return 1 };
    let limit = u64::try_from(microseconds).ok().map(Duration::from_micros);
    i32::from(player.wait_idle(limit))
}

unsafe extern "system" fn BinkNextFrame(movie: *mut c_void) {
    let Some(player) = player(movie) else { return };
    let frame = player.frame();
    player.header.frame_num.store(if frame >= player.frames() { 1 } else { frame + 1 }, Relaxed);
    let mut clock = lock(&player.clock);
    clock.advances = clock.advances.saturating_add(1);
}

unsafe extern "system" fn BinkGoto(movie: *mut c_void, frame: u32, _flags: i32) {
    let Some(player) = player(movie) else { return };
    let frame = frame.clamp(1, player.frames());
    player.header.frame_num.store(frame, Relaxed);
    if let Some(sound) = &player.sound {
        sound.seek(frame, player.frames());
    }
    let mut clock = lock(&player.clock);
    (clock.advances, clock.skips) = (0, 0);
    clock.rewind(Duration::ZERO);
}

unsafe extern "system" fn BinkGetKeyFrame(movie: *mut c_void, frame: u32, flags: i32) -> u32 {
    let Some(player) = player(movie) else { return 0 };
    let frame = frame.clamp(1, player.frames());
    let (before, after) = (player.container.key_before(frame), player.container.key_after(frame));
    match (flags & 3, after) {
        (0, _) => before,
        (1, after) => after.unwrap_or(0),
        (_, Some(after)) if after - frame < frame - before => after,
        _ => before,
    }
}

unsafe extern "system" fn BinkPause(movie: *mut c_void, pause: i32) -> i32 {
    let Some(player) = player(movie) else { return 0 };
    if let Some(sound) = &player.sound {
        sound.pause(pause != 0);
    }
    let mut clock = lock(&player.clock);
    if pause != 0 {
        if let Some(since) = clock.since.take() {
            clock.played += since.elapsed();
        }
    } else if clock.since.is_none() {
        clock.since = Some(Instant::now());
    }
    player.header.paused.store(u32::from(pause != 0), Relaxed);
    i32::from(pause != 0)
}

unsafe extern "system" fn BinkSetWillLoop(movie: *mut c_void, looping: i32) {
    let Some(player) = player(movie) else { return };
    if looping != 0 {
        player.header.open_flags.fetch_or(WILL_LOOP, Relaxed);
    } else {
        player.header.open_flags.fetch_and(!WILL_LOOP, Relaxed);
    }
}

unsafe extern "system" fn BinkWait(movie: *mut c_void) -> i32 {
    let Some(player) = player(movie) else { return 0 };
    if player.paused() {
        return 1;
    }
    let mut clock = lock(&player.clock);
    clock.since.get_or_insert_with(Instant::now);
    let due = clock.due();
    let Some(late) = clock.elapsed().checked_sub(due) else { return 1 };
    if late > clock.period * LATE_PERIODS {
        clock.rewind(due);
    }
    0
}

unsafe extern "system" fn BinkShouldSkip(movie: *mut c_void) -> i32 {
    let Some(player) = player(movie).filter(|player| !player.paused()) else { return 0 };
    let mut clock = lock(&player.clock);
    let due = clock.due();
    let late = clock.elapsed().checked_sub(due).is_some_and(|late| late >= clock.period);
    let cheap = Duration::from_micros(u64::from(player.show_micros.load(Relaxed))) < clock.period / 2;
    if late && cheap && clock.skips < MAX_SKIPS {
        clock.skips += 1;
        return 1;
    }
    if late {
        clock.rewind(due);
    }
    clock.skips = 0;
    0
}

unsafe extern "system" fn BinkStartAsyncThread(worker: i32, _params: *const c_void) -> i32 {
    let Some(at) = usize::try_from(worker).ok().filter(|&at| at < MAX_WORKERS) else { return 0 };
    let mut pool = lock(&WORKERS);
    if let Some(running) = &pool[at] {
        return i32::from(!lock(&running.queue.jobs).stopping);
    }
    pool[at] = spawn_worker(format!("bink-async-{at}"));
    i32::from(pool[at].is_some())
}

fn spawn_worker(name: String) -> Option<Worker> {
    let queue = Arc::new(WorkerQueue::new());
    let work = Arc::clone(&queue);
    let (started, thread_id) = mpsc::sync_channel(1);
    let thread = std::thread::Builder::new().name(name).spawn(move || {
        if started.send(unsafe { GetCurrentThreadId() }).is_ok() {
            while let Some(Job { player, seeks, frame, threads }) = work.next() {
                player.show_and_wake(frame, threads, seeks);
            }
        }
    }).ok()?;
    Some(Worker { queue, thread_id: thread_id.recv().ok()?, thread })
}

unsafe extern "system" fn BinkGetPlatformInfo(selector: i32, out: *mut c_void) -> i32 {
    let at = selector.wrapping_sub(ASYNC_THREAD_INFO);
    let Some(at) = usize::try_from(at).ok().filter(|&at| at < MAX_WORKERS && !out.is_null()) else {
        return 0;
    };
    let Some(thread_id) = lock(&WORKERS)[at].as_ref().map(|worker| worker.thread_id) else {
        return 0;
    };
    unsafe { out.cast::<u64>().write_unaligned(u64::from(thread_id)) };
    1
}

unsafe extern "system" fn BinkRequestStopAsyncThreadsMulti(workers: *const u32, count: i32) {
    let listed = unsafe { listed(workers, count) };
    let pool = lock(&WORKERS);
    for at in listed {
        if let Some(worker) = &pool[at] {
            worker.queue.stop();
        }
    }
}

unsafe extern "system" fn BinkWaitStopAsyncThreadsMulti(workers: *const u32, count: i32) {
    let listed = unsafe { listed(workers, count) };
    let taken = {
        let mut pool = lock(&WORKERS);
        listed.filter_map(|at| pool[at].take()).collect::<Vec<_>>()
    };
    stop(taken);
}

unsafe extern "system" fn BinkFreeGlobals() {
    let taken = lock(&WORKERS).each_mut().map(Option::take);
    let fallback = lock(&FALLBACK_WORKER).take();
    stop(taken.into_iter().flatten().chain(fallback));
    Mixer::stop();
    bink2::shutdown();
    *lock(&FILES) = None;
    *lock(&SOUND_SYSTEM) = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetThreadId, OpenThread};

    pub(super) static SHOWN_ON: AtomicU32 = AtomicU32::new(0);
    static SERIAL: Mutex<()> = Mutex::new(());
    const UNTOUCHED: u8 = 0xEE;
    const SIDE: usize = 32;
    const PITCH: usize = SIDE + 16;
    const OPEN_FLAGS: u32 = 0x4440;
    const GREY: [u8; 3] = [128; 3];
    const NEUTRAL: [u8; 3] = [NEUTRAL_Y, NEUTRAL_CHROMA, NEUTRAL_CHROMA];
    const TINTED: [u8; 3] = [128, 162, 130];
    const TINTED_KB2N: [u8; 40] = [
        0x00, 0x20, 0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x07, 0xfc, 0x1d, 0x0e, 0x1e, 0x9f, 0x0e, 0x3f,
        0xaf, 0x05, 0xe4, 0x1b, 0x56, 0x8a, 0x15, 0x5f, 0xca, 0x9f, 0xf4, 0x95, 0x87, 0x72, 0x2e, 0x5b,
        0xb3, 0x59, 0x46, 0xeb, 0x39, 0x8e, 0x9c, 0x21,
    ];

    fn grey(fourcc: &[u8; 4]) -> Vec<u8> {
        let floats = fourcc[3] <= b'f';
        let data: &[u8] = if floats { &[0x05, 0x40, 0x01, 0x50, 0x00, 0x00] } else { &[0x53] };
        packet(fourcc, data)
    }

    fn skip(fourcc: &[u8; 4]) -> Vec<u8> {
        packet(fourcc, &[u8::from(fourcc[3] <= b'f')])
    }

    fn packet(fourcc: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut packet = 0u32.to_le_bytes().to_vec();
        if fourcc[3] != b'g' {
            packet.extend(16u32.to_le_bytes());
        }
        packet.extend(data);
        packet.resize(16, 0);
        packet
    }

    fn movie(fourcc: &[u8; 4], rate: (u32, u32), tracks: u32, frames: &[(bool, Vec<u8>)]) -> Vec<u8> {
        let silent = vec![Vec::new(); tracks as usize];
        let frames: Vec<Talk> = frames.iter().map(|(key, picture)| (*key, silent.clone(), picture.clone())).collect();
        talkie(fourcc, rate, &vec![(0, 0, 0); tracks as usize], &frames)
    }

    type Talk = (bool, Vec<Vec<u8>>, Vec<u8>);

    fn talkie(fourcc: &[u8; 4], rate: (u32, u32), tracks: &[(u16, u16, u32)], frames: &[Talk]) -> Vec<u8> {
        let revised = (b'i'..=b'n').contains(&fourcc[3]);
        let tables_at = HEAD_BYTES + if revised { 4 } else { 0 };
        let body_at = tables_at + tracks.len() * 12 + (frames.len() + 1) * 4;
        let (mut index, mut body) = (Vec::new(), Vec::new());
        for (key, sounds, picture) in frames {
            index.extend(((body_at + body.len()) as u32 | u32::from(*key)).to_le_bytes());
            for sound in sounds {
                body.extend((sound.len() as u32).to_le_bytes());
                body.extend(sound);
            }
            body.extend(picture);
            body.resize(body.len().next_multiple_of(2), 0);
        }
        let total = (body_at + body.len()) as u32;
        index.extend(total.to_le_bytes());
        let mut bytes = fourcc.to_vec();
        let (side, count) = (SIDE as u32, frames.len() as u32);
        for field in [total - 8, count, 64, count, side, side, rate.0, rate.1, 0, tracks.len() as u32] {
            bytes.extend(field.to_le_bytes());
        }
        bytes.resize(tables_at, 0);
        for column in 0..3 {
            for &(rate, flags, id) in tracks {
                bytes.extend([0, u32::from(rate) | u32::from(flags) << 16, id][column].to_le_bytes());
            }
        }
        bytes.extend(index);
        bytes.extend(body);
        bytes
    }

    const SOFT: u32 = 4545;
    const LOUD: u32 = 9090;
    const BLOCK: usize = 1920;
    const MONO: u16 = 0x5000;
    const STEREO: u16 = 0x7000;

    fn level(dc: u32) -> i16 {
        (f64::from(dc) * 2.0 / 2048f64.sqrt()).round() as i16
    }

    #[derive(Default)]
    struct Bits {
        bytes: Vec<u8>,
        count: usize,
    }

    impl Bits {
        fn put(&mut self, value: u32, bits: u32) {
            for bit in 0..bits {
                if self.count.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                *self.bytes.last_mut().unwrap() |= (((value >> bit) & 1) as u8) << (self.count % 8);
                self.count += 1;
            }
        }
    }

    fn sound_packet(blocks: &[&[u32]]) -> Vec<u8> {
        let mut bits = Bits::default();
        bits.put(0, 32);
        for channels in blocks {
            bits.put(0, 2);
            for &dc in *channels {
                for (value, width) in [(23, 5), (dc, 23), (0, 1), (0, 29)] {
                    bits.put(value, width);
                }
                for _band in 0..25 {
                    bits.put(0, 7);
                }
                for _run in 0..4 {
                    bits.put(1, 1);
                    bits.put(15, 4);
                    bits.put(0, 4);
                }
            }
            bits.put(0, (32 - bits.count as u32 % 32) % 32);
        }
        bits.bytes
    }

    const SOUND_CONTEXT: usize = 0x5ca1_ab1e;
    const FEED_BYTES: usize = 1024;

    struct TitleSound {
        opened: Vec<(u32, i32, usize)>,
        heard: Vec<i16>,
        pauses: Vec<i32>,
        closed: u32,
        strays: u32,
        room: usize,
        refuses: bool,
    }

    impl TitleSound {
        const QUIET: Self = Self {
            opened: Vec::new(),
            heard: Vec::new(),
            pauses: Vec::new(),
            closed: 0,
            strays: 0,
            room: usize::MAX,
            refuses: false,
        };
    }

    static TITLE_SOUND: Mutex<TitleSound> = Mutex::new(TitleSound::QUIET);

    unsafe extern "win64" fn title_sound_system(context: usize) -> Option<OpenSound> {
        (context == SOUND_CONTEXT).then_some(title_sound_open as OpenSound)
    }

    unsafe extern "win64" fn title_sound_open(
        block: *mut c_void,
        rate: u32,
        channels: i32,
        _flags: u32,
        movie: *mut c_void,
    ) -> i32 {
        let mut title = lock(&TITLE_SOUND);
        if title.refuses {
            return 0;
        }
        let staged = Box::into_raw(Box::new([0u8; FEED_BYTES])) as usize;
        let calls = [
            (0x170, title_sound_ready as *const () as usize),
            (0x178, title_sound_lock as *const () as usize),
            (0x180, title_sound_unlock as *const () as usize),
            (0x188, title_sound_stray as *const () as usize),
            (0x190, title_sound_stray as *const () as usize),
            (0x198, title_sound_pause as *const () as usize),
            (0x1a0, title_sound_stray as *const () as usize),
            (0x1a8, title_sound_close as *const () as usize),
            (0x1b0, title_sound_stray as *const () as usize),
            (0xa4, staged),
        ];
        unsafe {
            std::ptr::write_bytes(block.cast::<u8>(), 0, 0x1c0);
            movie.cast::<u8>().add(0x638).cast::<u32>().write(1);
            for (at, call) in calls {
                block.cast::<u8>().add(at).cast::<usize>().write_unaligned(call);
            }
        }
        title.opened.push((rate, channels, movie as usize));
        1
    }

    unsafe fn staged(block: *mut c_void) -> *mut u8 {
        unsafe { block.cast::<u8>().add(0xa4).cast::<*mut u8>().read_unaligned() }
    }

    unsafe extern "win64" fn title_sound_ready(_block: *mut c_void) -> i32 {
        i32::from(lock(&TITLE_SOUND).room >= FEED_BYTES)
    }

    unsafe extern "win64" fn title_sound_lock(block: *mut c_void, out: *mut *mut u8, room: *mut u32) -> i32 {
        unsafe {
            out.write(staged(block));
            room.write(FEED_BYTES as u32);
        }
        1
    }

    unsafe extern "win64" fn title_sound_unlock(block: *mut c_void, filled: u32) -> i32 {
        let mut title = lock(&TITLE_SOUND);
        let fed = unsafe { std::slice::from_raw_parts(staged(block), filled as usize) };
        title.heard.extend(fed.chunks_exact(2).map(|sample| i16::from_le_bytes([sample[0], sample[1]])));
        title.room = title.room.saturating_sub(fed.len());
        1
    }

    unsafe extern "win64" fn title_sound_pause(_block: *mut c_void, paused: i32) -> i32 {
        lock(&TITLE_SOUND).pauses.push(paused);
        paused
    }

    unsafe extern "win64" fn title_sound_close(block: *mut c_void) {
        drop(unsafe { Box::from_raw(staged(block).cast::<[u8; FEED_BYTES]>()) });
        lock(&TITLE_SOUND).closed += 1;
    }

    unsafe extern "win64" fn title_sound_stray(_block: *mut c_void, _value: i32) {
        lock(&TITLE_SOUND).strays += 1;
    }

    fn serial_with_sound() -> MutexGuard<'static, ()> {
        let serial = serial_with_disk();
        Mixer::stop();
        let mut title = lock(&TITLE_SOUND);
        *title = TitleSound::QUIET;
        title.heard.reserve(1 << 20);
        drop(title);
        assert_eq!(unsafe { BinkSetSoundSystem(Some(title_sound_system), SOUND_CONTEXT) }, 1);
        serial
    }

    fn sound_of(movie: *mut c_void) -> Arc<Sound> {
        player(movie).unwrap().sound.clone().unwrap()
    }

    fn queued(sound: &Sound) -> usize {
        lock(&sound.line).queue.len
    }

    fn mix_all(sound: &Sound) {
        while {
            let before = queued(sound);
            sound.mix();
            queued(sound) != before
        } {}
    }

    fn heard() -> Vec<i16> {
        let mut title = lock(&TITLE_SOUND);
        let heard = title.heard.clone();
        title.heard.clear();
        heard
    }

    fn heard_from_the_mixer(samples: usize) -> Vec<i16> {
        let deadline = Instant::now() + Duration::from_secs(5);
        while lock(&TITLE_SOUND).heard.len() < samples && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        heard()
    }

    fn show(movie: *mut c_void) {
        unsafe { BinkDoFrame(movie) };
    }

    fn show_next(movie: *mut c_void) {
        unsafe { BinkNextFrame(movie) };
        show(movie);
    }

    thread_local! {
        static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    }

    struct Counting;

    impl Counting {
        fn count() {
            let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        }
    }

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            Self::count();
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            Self::count();
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, old: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            Self::count();
            unsafe { System.realloc(old, layout, size) }
        }

        unsafe fn dealloc(&self, old: *mut u8, layout: Layout) {
            unsafe { System.dealloc(old, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    fn allocations(work: impl FnOnce()) -> u64 {
        let before = ALLOCATIONS.with(Cell::get);
        work();
        ALLOCATIONS.with(Cell::get) - before
    }

    #[derive(Default)]
    struct Disk {
        bytes: Vec<u8>,
        at: usize,
        opened: u32,
        closed: u32,
        read_on: Vec<(u32, usize)>,
        block_read: Option<(SyncSender<()>, mpsc::Receiver<()>)>,
    }

    unsafe extern "win64" fn disk_open(slot: *mut usize, source: *const c_void) -> u8 {
        let disk = unsafe { &mut *source.cast_mut().cast::<Disk>() };
        if disk.bytes.is_empty() {
            return 0;
        }
        (disk.opened, disk.at) = (disk.opened + 1, 0);
        unsafe { slot.write(source as usize) };
        1
    }

    unsafe extern "win64" fn disk_read(slot: *mut usize, out: *mut c_void, bytes: u64) -> u64 {
        let disk = unsafe { &mut *(slot.read() as *mut Disk) };
        if let Some((entered, release)) = disk.block_read.take() {
            let _ = entered.send(());
            if release.recv_timeout(Duration::from_secs(5)).is_err() {
                return 0;
            }
        }
        let len = (bytes as usize).min(disk.bytes.len() - disk.at).min(40);
        disk.read_on.push((unsafe { GetCurrentThreadId() }, disk.at));
        unsafe { std::ptr::copy_nonoverlapping(disk.bytes[disk.at..].as_ptr(), out.cast(), len) };
        disk.at += len;
        len as u64
    }

    unsafe extern "win64" fn disk_seek(slot: *mut usize, at: u64) {
        let disk = unsafe { &mut *(slot.read() as *mut Disk) };
        disk.at = (at as usize).min(disk.bytes.len());
    }

    unsafe extern "win64" fn disk_close(slot: *mut usize) {
        unsafe { (*(slot.read() as *mut Disk)).closed += 1 };
    }

    fn serial_with_disk() -> MutexGuard<'static, ()> {
        let serial = lock(&SERIAL);
        unsafe {
            BinkSetOSFileCallbacks(Some(disk_open), Some(disk_read), Some(disk_seek), Some(disk_close))
        };
        serial
    }

    fn open(disk: &mut Disk) -> *mut c_void {
        unsafe { BinkOpenWithOptions((&raw mut *disk).cast(), null(), OPEN_FLAGS) }
    }

    fn field(movie: *mut c_void, at: usize) -> u32 {
        unsafe { movie.cast::<u8>().add(at).cast::<u32>().read() }
    }

    #[repr(C)]
    struct Table {
        head: [u32; 6],
        sets: [[RawPlane; PLANES_PER_SET]; MAX_FRAME_SETS],
        guard: u64,
    }
    const _: () = assert!(std::mem::offset_of!(Table, guard) == 264);

    struct Screen {
        table: Box<Table>,
        planes: Vec<Vec<u8>>,
    }

    impl Screen {
        fn register(movie: *mut c_void) -> Self {
            let lost = RawPlane { base: 0xDEAD, allocate: 0xDEAD, pitch: 0xDEAD };
            let mut table = Box::new(Table {
                head: [0xDEAD; 6],
                sets: [[lost; PLANES_PER_SET]; MAX_FRAME_SETS],
                guard: 0x0123_4567_89AB_CDEF,
            });
            unsafe { BinkGetFrameBuffersInfo(movie, (&raw mut *table).cast()) };
            let half = (SIDE / 2) as u32;
            assert_eq!(table.head, [2, SIDE as u32, SIDE as u32, half, half, 0]);
            let mut planes = Vec::new();
            for set in &mut table.sets[..2] {
                let stated = set.map(|plane| (plane.base, plane.allocate, plane.pitch));
                assert_eq!(stated, [(0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 0, 0), (0, 0, 0)]);
                for plane in &mut set[..3] {
                    let mut bytes = vec![UNTOUCHED; PITCH * SIDE];
                    (plane.base, plane.pitch) = (bytes.as_mut_ptr() as usize, PITCH as u32);
                    planes.push(bytes);
                }
            }
            assert_eq!(table.sets[2][0].base, 0xDEAD);
            unsafe { BinkRegisterFrameBuffers(movie, (&raw mut *table).cast()) };
            Self { table, planes }
        }

        fn shows(&self, set: usize, [y, cr, cb]: [u8; 3]) -> bool {
            let filled = |plane: &[u8], side: usize, value: u8| {
                plane.chunks(PITCH).enumerate().all(|(row, bytes)| {
                    let painted = if row < side { side } else { 0 };
                    bytes[..painted].iter().all(|&byte| byte == value)
                        && bytes[painted..].iter().all(|&byte| byte == UNTOUCHED)
                })
            };
            let planes = &self.planes[set * 3..][..3];
            self.table.guard == 0x0123_4567_89AB_CDEF
                && self.table.sets[2][0].base == 0xDEAD
                && self.table.head[5] == set as u32
                && filled(&planes[0], SIDE, y)
                && filled(&planes[1], SIDE / 2, cr)
                && filled(&planes[2], SIDE / 2, cb)
        }
    }

    #[test]
    fn a_movie_opens_through_the_file_callbacks_and_decodes_into_the_registered_planes() {
        let _serial = serial_with_disk();
        let fourcc = b"KB2n";
        let mut frames: Vec<_> = [true, false, false, true, false, false].map(|key| (key, if key { grey(fourcc) } else { skip(fourcc) })).into();
        frames.push((true, TINTED_KB2N.to_vec()));
        let mut disk = Disk { bytes: movie(fourcc, (30, 1), 1, &frames), ..Disk::default() };
        let options = [0u32, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        let handle = unsafe { BinkOpenWithOptions((&raw mut disk).cast(), options.as_ptr().cast(), OPEN_FLAGS) };
        assert!(!handle.is_null());
        assert_eq!((disk.opened, disk.closed), (1, 0));
        let head: [u32; 9] = std::array::from_fn(|at| field(handle, at * 4));
        assert_eq!(head, [32, 32, 7, 1, NOT_DECODED, 30, 1, 0, OPEN_FLAGS]);
        assert_eq!((field(handle, 0x38), field(handle, 0x11c)), (1, 0));

        let screen = Screen::register(handle);
        assert!(screen.planes.iter().all(|plane| plane[0] != UNTOUCHED), "new planes are blanked");
        unsafe {
            assert_eq!(BinkDoFrame(handle), 0);
            assert!(screen.shows(0, GREY));
            assert_eq!((field(handle, 0xc), field(handle, 0x10)), (1, 1));
            BinkNextFrame(handle);
            assert_eq!(BinkDoFrame(handle), 0);
            assert!(screen.shows(1, GREY));
            assert_eq!((field(handle, 0xc), field(handle, 0x10)), (2, 2));

            let keys = |frame, flags| BinkGetKeyFrame(handle, frame, flags);
            assert_eq!([keys(3, 0), keys(3, 1), keys(3, 2), keys(2, 2), keys(6, 1), keys(6, 0)], [1, 4, 4, 1, 7, 4]);
            for (frame, set) in [(5, 0), (3, 1), (3, 0)] {
                BinkGoto(handle, frame, 0);
                BinkDoFrame(handle);
                assert!(screen.shows(set, GREY), "frame {frame} is decoded from its key frame");
                assert_eq!((field(handle, 0xc), field(handle, 0x10)), (frame, frame));
            }
            BinkGoto(handle, 6, 0);
            BinkNextFrame(handle);
            BinkDoFrame(handle);
            assert!(screen.shows(1, TINTED), "Y, Cr and Cb each land in their own plane");
            assert_eq!((field(handle, 0xc), field(handle, 0x10)), (7, 7));
            BinkNextFrame(handle);
            assert_eq!(field(handle, 0xc), 1);

            BinkSetWillLoop(handle, 1);
            assert_eq!(field(handle, 0x20), OPEN_FLAGS | WILL_LOOP);
            BinkSetWillLoop(handle, 0);
            assert_eq!(field(handle, 0x20), OPEN_FLAGS);
            BinkSetVolume(handle, 0, 0x8000);
            assert_eq!(BinkSetSoundSystem(None, 0), 1);
            BinkSetMemory(null(), null());

            BinkClose(handle);
            assert_eq!(disk.closed, 1);
            BinkClose(handle);
            assert_eq!((disk.closed, BinkDoFrame(handle), BinkWait(handle)), (1, 0, 0));
        }
    }

    #[test]
    fn frames_decode_on_a_real_async_thread_whose_id_windows_opens() {
        let _serial = serial_with_disk();
        let fourcc = b"KB2g";
        let frames = [(true, grey(fourcc)), (false, skip(fourcc)), (false, skip(fourcc))];
        let mut disk = Disk { bytes: movie(fourcc, (30, 1), 0, &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let screen = Screen::register(handle);
        let caller = unsafe { GetCurrentThreadId() };
        let header_reads = disk.read_on.len();
        assert!(disk.read_on.iter().all(|&(thread, _)| thread == caller));
        unsafe {
            let mut thread_id = u64::MAX;
            assert_eq!(BinkGetPlatformInfo(0x400, (&raw mut thread_id).cast()), 0);
            assert_eq!(thread_id, u64::MAX);
            assert_eq!(BinkDoFrameAsyncMulti(handle, [0u32].as_ptr(), 1), 1);
            assert_eq!(BinkDoFrameAsyncWait(handle, -1), 1);
            let fallback = SHOWN_ON.load(Relaxed);
            assert_ne!(fallback, caller, "submission without a listed worker still runs off-thread");
            assert!(disk.read_on[header_reads..].iter().all(|&(thread, _)| thread == fallback));
            assert!(screen.shows(0, GREY));

            assert_eq!((BinkStartAsyncThread(0, null()), BinkStartAsyncThread(1, null())), (1, 1));
            assert_eq!((BinkStartAsyncThread(0, null()), BinkStartAsyncThread(8, null())), (1, 0));
            let mut ids = [u64::MAX; 3];
            for (at, id) in ids.iter_mut().enumerate() {
                let found = BinkGetPlatformInfo(0x400 + at as i32, (&raw mut *id).cast());
                assert_eq!(found, i32::from(at < 2));
            }
            assert!(ids[0] != ids[1] && ids[2] == u64::MAX);
            for id in &ids[..2] {
                assert!(*id != u64::from(caller) && *id <= u64::from(u32::MAX));
                let thread = OpenThread(0x1f_ffff, 0, *id as u32);
                assert!(!thread.is_null(), "OpenThread refused the id");
                assert_eq!(u64::from(GetThreadId(thread)), *id);
                CloseHandle(thread);
            }

            for (frame, worker, set) in [(2u32, 0u32, 1usize), (3, 1, 0)] {
                BinkNextFrame(handle);
                let before = disk.read_on.len();
                assert_eq!(BinkDoFrameAsyncMulti(handle, [worker].as_ptr(), 1), 1);
                assert_eq!(BinkDoFrameAsyncWait(handle, -1), 1);
                assert_eq!(u64::from(SHOWN_ON.load(Relaxed)), ids[worker as usize]);
                assert!(disk.read_on[before..].iter().all(|&(thread, _)| u64::from(thread) == ids[worker as usize]));
                assert!(screen.shows(set, GREY));
                assert_eq!((field(handle, 0xc), field(handle, 0x10)), (frame, frame));
            }
            BinkNextFrame(handle);
            assert_eq!(BinkDoFrameAsyncMulti(handle, [9u32, 7].as_ptr(), 2), 1);
            assert_eq!((BinkDoFrameAsyncWait(handle, -1), field(handle, 0x10)), (1, 1));

            BinkRequestStopAsyncThreadsMulti([0u32].as_ptr(), 1);
            assert_eq!(BinkStartAsyncThread(0, null()), 0);
            BinkWaitStopAsyncThreadsMulti([0u32].as_ptr(), 1);
            let mut gone = u64::MAX;
            assert_eq!(BinkGetPlatformInfo(0x400, (&raw mut gone).cast()), 0);
            assert_eq!(BinkGetPlatformInfo(0x401, (&raw mut gone).cast()), 1);
            BinkClose(handle);
            BinkFreeGlobals();
            assert_eq!(BinkGetPlatformInfo(0x401, (&raw mut gone).cast()), 0);
            assert!(open(&mut disk).is_null(), "the file callbacks are forgotten");
        }
        assert_eq!((disk.opened, disk.closed), (1, 1));
    }

    #[test]
    fn every_supported_revision_decodes_into_the_title_planes() {
        let _serial = serial_with_disk();
        for revision in [b'a', b'd', b'f', b'g', b'h', b'i', b'j', b'k', b'l', b'm', b'n'] {
            let fourcc = &[b'K', b'B', b'2', revision];
            let frames = [(true, grey(fourcc)), (false, skip(fourcc))];
            let mut disk = Disk { bytes: movie(fourcc, (30, 1), 0, &frames), ..Disk::default() };
            let handle = open(&mut disk);
            assert!(!handle.is_null(), "{fourcc:?}");
            let screen = Screen::register(handle);
            unsafe {
                BinkDoFrame(handle);
                assert!(screen.shows(0, GREY), "{fourcc:?} keyframe");
                BinkNextFrame(handle);
                BinkDoFrame(handle);
                assert!(screen.shows(1, GREY), "{fourcc:?} inter frame");
                BinkClose(handle);
            }
        }
    }

    #[test]
    fn async_goto_reads_and_decodes_the_gop_on_the_worker() {
        let _serial = serial_with_disk();
        let fourcc = b"KB2n";
        let frames = [(true, grey(fourcc)), (false, skip(fourcc)), (false, skip(fourcc))];
        let mut disk = Disk { bytes: movie(fourcc, (30, 1), 0, &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let screen = Screen::register(handle);
        let first = disk.read_on.len();
        let (entered, reading) = mpsc::sync_channel(1);
        let (release, resume) = mpsc::sync_channel(1);
        disk.block_read = Some((entered, resume));
        unsafe {
            assert_eq!(BinkStartAsyncThread(0, null()), 1);
            assert_eq!(BinkStartAsyncThread(1, null()), 1);
            BinkGoto(handle, 3, 0);
            assert_eq!(disk.read_on.len(), first, "seek schedules no reads");
            let ids = [0u32, 1];
            assert_eq!(BinkDoFrameAsyncMulti(handle, ids.as_ptr(), ids.len() as i32), 1);
            reading.recv_timeout(Duration::from_secs(5)).expect("worker entered file callback");
            assert_eq!(BinkDoFrameAsyncWait(handle, 0), 0);
            assert_eq!(BinkDoFrameAsyncMulti(handle, ids.as_ptr(), ids.len() as i32), 0);
            release.send(()).unwrap();
            assert_eq!(BinkDoFrameAsyncWait(handle, -1), 1);
            assert_eq!(field(handle, 0x10), 3);
            assert!(screen.shows(0, GREY), "target inter frame needs both preceding frames");
            let ids = {
                let video = player(handle).unwrap();
                let video = lock(&video.video);
                assert_eq!(video.decoded, 3);
                assert_eq!(video.decoder.as_ref().unwrap().thread_count(), 2);
                video.container.spans.iter().map(|span| span.start as usize).collect::<Vec<_>>()
            };
            let frames = &disk.read_on[first..];
            assert_eq!(frames.iter().map(|&(_, offset)| offset).collect::<Vec<_>>(), ids);
            assert!(frames.iter().all(|&(thread, _)| thread != GetCurrentThreadId() && thread == SHOWN_ON.load(Relaxed)));
            BinkClose(handle);
            BinkFreeGlobals();
        }
    }

    #[test]
    fn a_movie_the_decoder_cannot_read_plays_as_a_neutral_picture() {
        let _serial = serial_with_disk();
        for fourcc in [b"KB2n", b"BIKi", b"KB2b"] {
            let frames: Vec<_> = (0..4).map(|_| (true, fourcc.repeat(8))).collect();
            let mut disk = Disk { bytes: movie(fourcc, (30, 1), 0, &frames), ..Disk::default() };
            let handle = open(&mut disk);
            assert!(!handle.is_null());
            let screen = Screen::register(handle);
            unsafe {
                for frame in 1..=4 {
                    assert_eq!(BinkDoFrameAsyncMulti(handle, null(), 0), 1);
                    assert_eq!(BinkDoFrameAsyncWait(handle, -1), 1);
                    let set = (frame as usize - 1) % 2;
                    assert!(screen.shows(set, NEUTRAL), "{fourcc:?} frame {frame}");
                    assert_eq!((field(handle, 0x10), field(handle, 0x1c)), (frame, 0));
                    BinkNextFrame(handle);
                }
                assert_eq!(field(handle, 0xc), 1);
                BinkClose(handle);
            }
            assert_eq!(disk.closed, 1);
        }

        let fourcc = b"KB2n";
        let mut torn = [0x2000u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat();
        torn.resize(32, 0);
        let frames = [(true, grey(fourcc)), (false, skip(fourcc)), (false, torn)];
        let mut disk = Disk { bytes: movie(fourcc, (30, 1), 0, &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let screen = Screen::register(handle);
        for (shown, picture) in [GREY, GREY, NEUTRAL, NEUTRAL].into_iter().enumerate() {
            unsafe {
                BinkDoFrame(handle);
                BinkNextFrame(handle);
            }
            assert!(screen.shows(shown % 2, picture), "showing {shown} is {picture:?}");
        }
        unsafe { BinkClose(handle) };
    }

    #[test]
    fn the_clock_waits_a_frame_pauses_and_bounds_its_skips() {
        let _serial = serial_with_disk();
        let frames: Vec<_> = (0..8).map(|_| (true, b"none".repeat(8))).collect();
        let mut disk = Disk { bytes: movie(b"KB2n", (5, 2), 0, &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let period = Duration::from_millis(400);
        unsafe {
            assert_eq!((BinkPause(handle, 1), field(handle, 0x11c)), (1, 1));
            assert_eq!((BinkWait(handle), BinkShouldSkip(handle)), (1, 0));
            assert_eq!((BinkPause(handle, 0), field(handle, 0x11c)), (0, 0));
            BinkDoFrame(handle);
            assert_eq!((BinkWait(handle), BinkShouldSkip(handle)), (1, 0));
            std::thread::sleep(period + period / 4);
            assert_eq!((BinkWait(handle), BinkShouldSkip(handle)), (0, 0));
            BinkNextFrame(handle);
            assert_eq!(BinkWait(handle), 1);

            assert_eq!(BinkPause(handle, 1), 1);
            std::thread::sleep(period * 2);
            assert_eq!(BinkWait(handle), 1, "a paused movie never comes due");
            assert_eq!(BinkPause(handle, 0), 0);
            assert_eq!(BinkWait(handle), 1, "the pause is not played time");

            std::thread::sleep(period * 2);
            assert_eq!(BinkWait(handle), 0);
            let mut skipped = 0;
            while BinkShouldSkip(handle) != 0 {
                BinkNextFrame(handle);
                BinkDoFrame(handle);
                skipped += 1;
                assert!(skipped <= MAX_SKIPS);
            }
            assert_eq!(skipped, 1);

            BinkGoto(handle, 7, 0);
            assert_eq!((field(handle, 0xc), BinkWait(handle)), (7, 1));
            std::thread::sleep(period * (LATE_PERIODS + 2));
            assert_eq!((BinkWait(handle), BinkShouldSkip(handle)), (0, 0));
            BinkNextFrame(handle);
            assert_eq!((field(handle, 0xc), BinkWait(handle)), (8, 1), "a long stall is dropped, not replayed");
            BinkClose(handle);
        }
    }

    #[test]
    fn a_movie_in_memory_opens_and_what_is_not_a_movie_is_refused() {
        let _serial = serial_with_disk();
        let frames = [(true, grey(b"KB2j")), (false, grey(b"KB2j"))];
        let bytes = movie(b"KB2j", (24, 1), 2, &frames);
        unsafe {
            let handle = BinkOpenWithOptions(bytes.as_ptr().cast(), null(), FROM_MEMORY | OPEN_FLAGS);
            assert!(!handle.is_null());
            assert_eq!([field(handle, 8), field(handle, 0x14), field(handle, 0x38)], [2, 24, 1]);
            let screen = Screen::register(handle);
            BinkDoFrame(handle);
            BinkNextFrame(handle);
            BinkDoFrame(handle);
            assert!(screen.shows(1, GREY));
            BinkClose(handle);

            assert!(BinkOpenWithOptions(null(), null(), FROM_MEMORY).is_null());
            let mut not_a_movie = bytes.clone();
            not_a_movie[..4].copy_from_slice(b"RIFF");
            assert!(BinkOpenWithOptions(not_a_movie.as_ptr().cast(), null(), FROM_MEMORY).is_null());
            for cut in [20, HEAD_BYTES + 4 + 24 + 4] {
                let mut disk = Disk { bytes: bytes[..cut].to_vec(), ..Disk::default() };
                assert!(open(&mut disk).is_null());
                assert_eq!((disk.opened, disk.closed), (1, 1));
            }
            let mut missing = Disk::default();
            assert!(open(&mut missing).is_null());
            assert_eq!((missing.opened, missing.closed), (0, 0));

            BinkGetFrameBuffersInfo(null_mut(), null_mut());
            BinkRegisterFrameBuffers(null_mut(), null_mut());
            BinkNextFrame(null_mut());
            BinkGoto(null_mut(), 1, 0);
            assert_eq!((BinkPause(null_mut(), 1), BinkGetKeyFrame(null_mut(), 1, 2)), (0, 0));
            assert_eq!((BinkDoFrameAsyncMulti(null_mut(), null(), 0), BinkDoFrameAsyncWait(null_mut(), -1)), (0, 1));
        }
    }

    #[test]
    fn mono_and_stereo_sound_decodes_on_the_worker_and_plays_through_the_titles_sound_system() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        for (flags, levels) in [(STEREO, &[SOFT, LOUD][..]), (MONO, &[SOFT][..])] {
            let frames: Vec<Talk> = (0..3).map(|_| (true, vec![sound_packet(&[levels])], grey(fourcc))).collect();
            let bytes = talkie(fourcc, (30, 1), &[(48000, flags, 0)], &frames);
            let mut disk = Disk { bytes, ..Disk::default() };
            let handle = open(&mut disk);
            let screen = Screen::register(handle);
            assert_eq!((field(handle, 0x38), field(handle, 0x638)), (1, 1));
            let opened = std::mem::take(&mut lock(&TITLE_SOUND).opened);
            assert_eq!(opened, [(48000, levels.len() as i32, handle as usize)]);
            let caller = unsafe { GetCurrentThreadId() };
            unsafe {
                assert_eq!(BinkStartAsyncThread(0, null()), 1);
                for frame in 0..3 {
                    assert_eq!(BinkDoFrameAsyncMulti(handle, [0u32].as_ptr(), 1), 1);
                    assert_eq!(BinkDoFrameAsyncWait(handle, -1), 1);
                    assert_ne!(SHOWN_ON.load(Relaxed), caller);
                    assert!(screen.shows(frame % 2, GREY));
                    BinkNextFrame(handle);
                }
            }
            let played: Vec<i16> = levels.iter().map(|&dc| level(dc)).cycle().take(3 * BLOCK * levels.len()).collect();
            assert!(played.iter().all(|&sample| sample != 0));
            assert_eq!(heard_from_the_mixer(played.len()), played, "{} channels", levels.len());
            unsafe { BinkClose(handle) };
        }
        assert_eq!((level(SOFT), level(LOUD)), (201, 402));
        let title = lock(&TITLE_SOUND);
        assert_eq!((title.closed, title.strays), (2, 0));
        drop(title);
        unsafe { BinkFreeGlobals() };
        assert!(lock(&MIXER).thread.is_none());
        assert!(lock(&SOUND_SYSTEM).is_none());
    }

    #[test]
    fn the_titles_volume_scales_the_samples_around_32768() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let bright = 700_000;
        let frames: Vec<Talk> = (0..8).map(|_| (true, vec![sound_packet(&[&[bright]])], grey(fourcc))).collect();
        let mut disk = Disk { bytes: talkie(fourcc, (30, 1), &[(48000, MONO, 0)], &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let sound = sound_of(handle);
        assert_eq!(level(bright), 30936);
        let volumes = [(0, 0x8000, 30936), (0, 0x4000, 15468), (0, 0x1_0000, i16::MAX), (0, i32::MAX, i16::MAX), (0, -5, 0), (1, 0x8000, 0), (0, 0x8000, 30936)];
        show(handle);
        mix_all(&sound);
        assert_eq!(heard(), [30936; BLOCK], "a movie starts at full volume");
        for (track, volume, sample) in volumes {
            unsafe { BinkSetVolume(handle, track, volume) };
            show_next(handle);
            mix_all(&sound);
            assert_eq!(heard(), [sample; BLOCK], "track {track} volume {volume:#x}");
        }
        unsafe { BinkClose(handle) };
        assert_eq!(lock(&TITLE_SOUND).strays, 0);
    }

    #[test]
    fn a_paused_movie_feeds_no_sound_and_resumes_where_it_stopped() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let frames: Vec<Talk> = (0..2).map(|_| (true, vec![sound_packet(&[&[SOFT]])], grey(fourcc))).collect();
        let mut disk = Disk { bytes: talkie(fourcc, (30, 1), &[(48000, MONO, 0)], &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let sound = sound_of(handle);
        unsafe {
            assert_eq!(BinkPause(handle, 1), 1);
            show(handle);
            mix_all(&sound);
            assert_eq!((queued(&sound), heard().len()), (BLOCK, 0));
            assert_eq!(lock(&TITLE_SOUND).pauses, [1]);
            assert_eq!(BinkPause(handle, 0), 0);
            mix_all(&sound);
            assert_eq!((queued(&sound), heard()), (0, vec![201; BLOCK]));
            assert_eq!(lock(&TITLE_SOUND).pauses, [1, 0]);
            BinkClose(handle);
        }
    }

    #[test]
    fn a_seek_flushes_the_queued_sound_and_restarts_the_decoder() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let frames: Vec<Talk> = [SOFT, LOUD, LOUD, SOFT, SOFT, LOUD].iter().enumerate().map(|(at, &dc)| {
            let key = at % 3 == 0;
            (key, vec![sound_packet(&[&[dc]])], if key { grey(fourcc) } else { skip(fourcc) })
        }).collect();
        let mut disk = Disk { bytes: talkie(fourcc, (30, 1), &[(48000, MONO, 0)], &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let screen = Screen::register(handle);
        let sound = sound_of(handle);
        let fade = |from: i16, to: i16| -> Vec<i16> {
            (0..BLOCK as i32).map(|at| {
                let weight = at.min(128);
                ((i32::from(from) * (128 - weight) + i32::from(to) * weight).div_euclid(128)) as i16
            }).collect()
        };
        lock(&TITLE_SOUND).room = 0;
        show(handle);
        show_next(handle);
        mix_all(&sound);
        assert_eq!((queued(&sound), heard().len()), (2 * BLOCK, 0), "the title has no room yet");
        lock(&TITLE_SOUND).room = usize::MAX;
        mix_all(&sound);
        assert_eq!(heard(), [vec![201; BLOCK], fade(201, 402)].concat(), "successive frames overlap");

        lock(&TITLE_SOUND).room = 0;
        show_next(handle);
        assert_eq!(queued(&sound), BLOCK);
        unsafe { BinkGoto(handle, 3, 0) };
        assert_eq!(queued(&sound), BLOCK, "a seek to the frame on show keeps its sound");
        unsafe { BinkGoto(handle, 5, 0) };
        assert_eq!(queued(&sound), 0, "a seek drops the queued sound at once");
        show(handle);
        assert!(screen.shows(1, GREY));
        assert_eq!(queued(&sound), BLOCK, "the key frame behind the seek is not heard");
        show(handle);
        assert_eq!(queued(&sound), BLOCK, "a frame shown twice is heard once");
        lock(&TITLE_SOUND).room = usize::MAX;
        mix_all(&sound);
        assert_eq!(heard(), [201; BLOCK], "the decoder starts afresh after a seek");

        lock(&TITLE_SOUND).room = 0;
        show_next(handle);
        show_next(handle);
        assert_eq!(field(handle, 0xc), 1);
        assert_eq!(queued(&sound), 2 * BLOCK, "a movie that starts over keeps its last sound");
        lock(&TITLE_SOUND).room = usize::MAX;
        mix_all(&sound);
        assert_eq!(heard(), [fade(201, 402), vec![201; BLOCK]].concat());
        unsafe { BinkClose(handle) };
    }

    #[test]
    fn a_seek_feeds_the_title_nothing_older_and_leaves_its_sound_output_open() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let frames: Vec<Talk> = [LOUD, LOUD, LOUD, LOUD, SOFT].iter().map(|&dc| (true, vec![sound_packet(&[&[dc]])], grey(fourcc))).collect();
        let mut disk = Disk { bytes: talkie(fourcc, (30, 1), &[(48000, MONO, 0)], &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let sound = sound_of(handle);
        lock(&TITLE_SOUND).room = 2 * FEED_BYTES;
        show(handle);
        show_next(handle);
        mix_all(&sound);
        assert_eq!(queued(&sound), 2 * BLOCK - FEED_BYTES, "the title took two chunks and has room for no more");
        unsafe { BinkGoto(handle, 5, 0) };
        assert_eq!(queued(&sound), 0);
        assert_eq!(heard(), [402; FEED_BYTES], "what the title already took stays with the title");
        lock(&TITLE_SOUND).room = usize::MAX;
        mix_all(&sound);
        assert_eq!(heard().len(), 0, "nothing from before the seek follows it");
        show(handle);
        mix_all(&sound);
        assert_eq!(heard(), [201; BLOCK], "the new position is heard from a fresh decoder");
        let title = lock(&TITLE_SOUND);
        assert_eq!((title.opened.len(), title.closed, title.pauses.len(), title.strays), (1, 0, 0, 0));
        drop(title);
        unsafe { BinkClose(handle) };
        assert_eq!(lock(&TITLE_SOUND).closed, 1);
    }

    #[test]
    fn a_frame_still_decoding_when_the_title_seeks_is_not_heard_after_the_seek() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let frames: Vec<Talk> = [SOFT, SOFT, LOUD, LOUD, LOUD, SOFT].iter().map(|&dc| (true, vec![sound_packet(&[&[dc]])], grey(fourcc))).collect();
        let mut disk = Disk { bytes: talkie(fourcc, (30, 1), &[(48000, MONO, 0)], &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let sound = sound_of(handle);
        let state = || (queued(&sound), sound.next.load(Relaxed));
        lock(&TITLE_SOUND).room = 0;
        show(handle);
        show_next(handle);
        assert_eq!(state(), (2 * BLOCK, 3));
        let (entered, reading) = mpsc::sync_channel(1);
        let (release, resume) = mpsc::sync_channel(1);
        disk.block_read = Some((entered, resume));
        unsafe {
            assert_eq!(BinkStartAsyncThread(0, null()), 1);
            BinkNextFrame(handle);
            assert_eq!(BinkDoFrameAsyncMulti(handle, [0u32].as_ptr(), 1), 1);
            reading.recv_timeout(Duration::from_secs(5)).expect("the worker is reading frame 3");
            BinkGoto(handle, 6, 0);
            assert_eq!(state(), (0, 3), "the seek drops the queued sound");
            release.send(()).unwrap();
            assert_eq!(BinkDoFrameAsyncWait(handle, -1), 1);
            assert_eq!((state(), field(handle, 0x10)), ((0, 3), 3), "frame 3 is shown and its sound is left out");
            assert_eq!(BinkDoFrameAsyncMulti(handle, [0u32].as_ptr(), 1), 1);
            assert_eq!(BinkDoFrameAsyncWait(handle, -1), 1);
            assert_eq!((state(), field(handle, 0x10)), ((BLOCK, 7), 6));
        }
        lock(&TITLE_SOUND).room = usize::MAX;
        mix_all(&sound);
        assert_eq!(heard(), [201; BLOCK], "only the frame after the seek is heard, from a fresh decoder");
        unsafe {
            BinkClose(handle);
            BinkFreeGlobals();
        }
    }

    #[test]
    fn closing_a_movie_closes_the_titles_sound_once_and_feeds_nothing_more() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let frames: Vec<Talk> = (0..2).map(|_| (true, vec![sound_packet(&[&[SOFT]])], grey(fourcc))).collect();
        let bytes = talkie(fourcc, (30, 1), &[(48000, MONO, 0)], &frames);

        let mut never_shown = Disk { bytes: bytes.clone(), ..Disk::default() };
        let handle = open(&mut never_shown);
        let sound = sound_of(handle);
        assert!(lock(&MIXER).sounds.iter().any(|mixed| Arc::ptr_eq(mixed, &sound)));
        mix_all(&sound);
        assert_eq!((queued(&sound), heard().len()), (0, 0), "a movie with no frame shown makes no sound");
        unsafe { BinkClose(handle) };
        assert_eq!(lock(&TITLE_SOUND).closed, 1);

        let mut disk = Disk { bytes, ..Disk::default() };
        let handle = open(&mut disk);
        let sound = sound_of(handle);
        show(handle);
        mix_all(&sound);
        assert_eq!(heard(), [201; BLOCK]);
        lock(&TITLE_SOUND).room = 0;
        show_next(handle);
        assert_eq!(queued(&sound), BLOCK);
        unsafe { BinkClose(handle) };
        lock(&TITLE_SOUND).room = usize::MAX;
        mix_all(&sound);
        assert_eq!((queued(&sound), heard().len()), (0, 0));
        assert!(lock(&sound.line).speaker.is_none());
        assert!(!lock(&MIXER).sounds.iter().any(|mixed| Arc::ptr_eq(mixed, &sound)));
        unsafe {
            BinkClose(handle);
            BinkSetVolume(handle, 0, 0);
            assert_eq!(BinkPause(handle, 1), 0);
        }
        let title = lock(&TITLE_SOUND);
        assert_eq!((title.closed, title.strays, title.pauses.len(), disk.closed), (2, 0, 0, 1));
    }

    #[test]
    fn a_broken_or_unsupported_sound_track_stays_silent_while_the_picture_plays() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let torn = vec![0, 0, 0, 0, 0xFF];
        let plays = |tracks: &[(u16, u16, u32)], second: Vec<u8>| {
            let frames: Vec<Talk> = [sound_packet(&[&[SOFT]]), second, sound_packet(&[&[SOFT]])]
                .map(|packet| (true, vec![packet; tracks.len()], grey(fourcc)))
                .into();
            let mut disk = Disk { bytes: talkie(fourcc, (30, 1), tracks, &frames), ..Disk::default() };
            let handle = open(&mut disk);
            let screen = Screen::register(handle);
            let sound = player(handle).unwrap().sound.clone();
            for frame in 0..3 {
                show(handle);
                assert!(screen.shows(frame % 2, GREY), "the picture plays on");
                sound.iter().for_each(|sound| mix_all(sound));
                unsafe { BinkNextFrame(handle) };
            }
            unsafe { BinkClose(handle) };
            let opened = std::mem::take(&mut lock(&TITLE_SOUND).opened).len();
            (opened, heard())
        };
        let whole = sound_packet(&[&[SOFT]]);
        assert_eq!(plays(&[(48000, MONO, 0)], whole.clone()), (1, vec![201; 3 * BLOCK]));
        assert_eq!(plays(&[(48000, MONO, 0)], torn), (1, vec![201; BLOCK]), "a torn packet ends the sound");
        assert_eq!(plays(&[(48000, 0x6000, 0)], whole.clone()), (0, vec![]), "the RDFT codec");
        assert_eq!(plays(&[(0, MONO, 0)], whole.clone()), (0, vec![]), "no sample rate");
        lock(&TITLE_SOUND).refuses = true;
        assert_eq!(plays(&[(48000, MONO, 0)], whole.clone()), (0, vec![]), "the title opens no output");
        lock(&TITLE_SOUND).refuses = false;
        unsafe { BinkSetSoundSystem(Some(title_sound_system), 0) };
        assert_eq!(plays(&[(48000, MONO, 0)], whole.clone()), (0, vec![]), "the title has no sound system");
        unsafe { BinkSetSoundSystem(None, 0) };
        assert_eq!(plays(&[(48000, MONO, 0)], whole.clone()), (0, vec![]), "no sound system is set");
        unsafe { BinkSetSoundSystem(Some(title_sound_system), SOUND_CONTEXT) };
        assert_eq!(plays(&[(48000, MONO, 0)], whole), (1, vec![201; 3 * BLOCK]));
        unsafe { BinkSetSoundSystem(None, 0) };
        assert!(sound_wanted(None) && sound_wanted(Some(OsStr::new("1"))) && !sound_wanted(Some(OsStr::new("0"))));
    }

    #[test]
    fn the_track_the_title_asks_for_by_id_is_the_one_heard() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let frames: Vec<Talk> = vec![(true, vec![sound_packet(&[&[SOFT]]), sound_packet(&[&[LOUD]])], grey(fourcc))];
        let bytes = talkie(fourcc, (30, 1), &[(48000, MONO, 7), (48000, MONO, 9)], &frames);
        let plays = |wanted: u64, id: Option<u32>| {
            let mut disk = Disk { bytes: bytes.clone(), ..Disk::default() };
            let ids = id.as_ref().map_or(null(), |id| &raw const *id);
            let options = [0, 0, 0, wanted << 32, ids as u64, 0, 0, 0];
            let handle = unsafe { BinkOpenWithOptions((&raw mut disk).cast(), options.as_ptr().cast(), OPEN_FLAGS) };
            show(handle);
            let sound = player(handle).unwrap().sound.clone();
            sound.iter().for_each(|sound| mix_all(sound));
            let tracks = field(handle, 0x38);
            unsafe { BinkClose(handle) };
            (tracks, heard())
        };
        assert_eq!(plays(1, Some(9)), (1, vec![402; BLOCK]));
        assert_eq!(plays(1, Some(7)), (1, vec![201; BLOCK]));
        assert_eq!(plays(1, None), (1, vec![201; BLOCK]));
        assert_eq!(plays(1, Some(5)), (0, vec![]));
        assert_eq!(plays(0, Some(9)), (0, vec![]));
        assert_eq!(plays(0, None), (0, vec![]));
        assert_eq!(lock(&TITLE_SOUND).opened.len(), 3);
    }

    #[test]
    fn sound_the_title_does_not_take_is_bounded_to_the_newest_two_seconds() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let dc = |frame: u32| 4000 + 500 * frame;
        let frames: Vec<Talk> = (0..60).map(|frame| (true, vec![sound_packet(&[&[dc(frame)]])], grey(fourcc))).collect();
        let mut disk = Disk { bytes: talkie(fourcc, (30, 1), &[(48000, MONO, 0)], &frames), ..Disk::default() };
        let handle = open(&mut disk);
        let sound = sound_of(handle);
        lock(&TITLE_SOUND).room = 0;
        show(handle);
        for _ in 1..60 {
            show_next(handle);
        }
        mix_all(&sound);
        assert_eq!((queued(&sound), lock(&sound.line).queue.samples.len(), heard().len()), (96000, 96000, 0));
        lock(&TITLE_SOUND).room = usize::MAX;
        mix_all(&sound);
        let played = heard();
        assert_eq!(played.len(), 96000);
        assert_eq!((played[BLOCK - 1], played[96000 - 1]), (level(dc(10)), level(dc(59))));
        unsafe { BinkClose(handle) };
    }

    #[test]
    fn steady_sound_decoding_and_feeding_allocate_nothing() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let frames: Vec<Talk> = (0..40).map(|_| (true, vec![sound_packet(&[&[SOFT, LOUD]])], grey(fourcc))).collect();
        let mut disk = Disk { bytes: talkie(fourcc, (30, 1), &[(48000, STEREO, 0)], &frames), ..Disk::default() };
        disk.read_on.reserve(1 << 16);
        let handle = open(&mut disk);
        let _screen = Screen::register(handle);
        let sound = sound_of(handle);
        show(handle);
        for _ in 1..8 {
            show_next(handle);
            mix_all(&sound);
        }
        let before = lock(&TITLE_SOUND).heard.len();
        let steady = allocations(|| {
            for _ in 8..38 {
                show_next(handle);
                mix_all(&sound);
            }
        });
        let fed = lock(&TITLE_SOUND).heard.len() - before;
        assert_eq!((steady, fed), (0, 30 * 2 * BLOCK));
        assert_eq!(allocations(|| drop(Vec::<u8>::with_capacity(64))), 1, "the counter sees an allocation");
        unsafe { BinkClose(handle) };
    }

    #[test]
    fn a_sound_packet_past_the_decode_buffer_is_dropped_without_growing_it() {
        let _serial = serial_with_sound();
        let fourcc = b"KB2n";
        let soft: &[u32] = &[SOFT];
        let fits = (QUEUED_SECONDS * 48000 + 2 * BLOCK) / BLOCK;
        let sounds = [1, 1, 1, 1, 1, 1, 1, 1, fits, fits + 1, 1].map(|blocks| sound_packet(&vec![soft; blocks]));
        let frames: Vec<Talk> = sounds.into_iter().map(|sound| (true, vec![sound], grey(fourcc))).collect();
        let mut disk = Disk { bytes: talkie(fourcc, (30, 1), &[(48000, MONO, 0)], &frames), ..Disk::default() };
        disk.read_on.reserve(1 << 16);
        let handle = open(&mut disk);
        let screen = Screen::register(handle);
        let sound = sound_of(handle);
        let buffer = || {
            let movie = player(handle).unwrap();
            let video = lock(&movie.video);
            let pcm = &video.voice.as_ref().unwrap().pcm;
            (pcm.as_ptr() as usize, pcm.capacity())
        };
        let opened = buffer();
        show(handle);
        for _ in 1..8 {
            show_next(handle);
        }
        mix_all(&sound);
        assert_eq!(heard(), [201; 8 * BLOCK]);
        let whole = allocations(|| show_next(handle));
        mix_all(&sound);
        assert!(screen.shows(0, GREY));
        assert_eq!((whole, heard().len(), buffer()), (0, QUEUED_SECONDS * 48000, opened), "the largest packet that fits plays");
        let past = allocations(|| show_next(handle));
        mix_all(&sound);
        assert!(screen.shows(1, GREY), "the picture plays on");
        assert_eq!((past, heard().len(), buffer()), (0, 0, opened), "a larger packet is dropped whole");
        show_next(handle);
        mix_all(&sound);
        assert!(screen.shows(0, GREY));
        assert_eq!((heard().len(), field(handle, 0x10), buffer()), (0, 11, opened), "the sound stays silent and the movie plays on");
        unsafe { BinkClose(handle) };
    }

    #[test]
    fn the_hal_table_carries_the_23_retail_imports_in_iat_order() {
        let _serial = lock(&SERIAL);
        let table = hal_table();
        assert!(IMPORTS.is_sorted() && table.iter().all(|&entry| entry != 0));
        assert_eq!((IMPORTS[7], IMPORTS[10], IMPORTS[22]), ("BinkGetPlatformInfo", "BinkOpenWithOptions", "BinkWaitStopAsyncThreadsMulti"));
        assert_eq!(IAT_START + 22 * 8, 0x0679_4270);
        type PlatformInfo = unsafe extern "system" fn(i32, *mut c_void) -> i32;
        let platform_info: PlatformInfo = unsafe { std::mem::transmute(table[7]) };
        let mut out = 7u64;
        assert_eq!(unsafe { platform_info(0x3ff, (&raw mut out).cast()) }, 0);
        assert_eq!(out, 7);
        type SoundSystem = unsafe extern "system" fn(*const c_void, usize) -> i32;
        let sound_system: SoundSystem = unsafe { std::mem::transmute(table[16]) };
        assert_eq!(unsafe { sound_system(null(), 0) }, 1);
    }
}
