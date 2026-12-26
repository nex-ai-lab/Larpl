//! Reserve sequence numbers before leaving the lane lock. All completions
//! rejoin Lane::flush, including retries that return to the worker pool.
use super::*;
use larp_gpu::{mips, pc_dstorage as pc, ttpf_packs};
use std::sync::mpsc::{Sender, channel};

static DISPATCH: OnceLock<Sender<Vec<Job>>> = OnceLock::new();

pub(super) fn start(scheduler: &'static Scheduler) {
    if !pc::available() {
        return;
    }
    let (tx, rx) = channel();
    if std::thread::Builder::new()
        .name("dstorage submit".into())
        .spawn(move || {
            for jobs in rx {
                dispatch(scheduler, jobs);
            }
        })
        .is_ok()
    {
        let _ = DISPATCH.set(tx);
    } else {
        tracing::warn!("pc_dstorage: no submit thread, using workers");
    }
}

pub(super) fn reserve(lane: &mut Lane, id: u64, from: usize) {
    if lane.reads.len() == from {
        return;
    }
    let Some(tx) = DISPATCH.get() else { return };
    let jobs = reserve_jobs(lane, id, from);
    if let Err(e) = tx.send(jobs) {
        for job in e.0 {
            requeue(lane, job);
        }
    }
}

pub(super) fn reserve_jobs(lane: &mut Lane, id: u64, from: usize) -> Vec<Job> {
    let remaining = Arc::new(AtomicUsize::new(lane.reads.len() - from));
    lane.reads
        .drain(from..)
        .map(|(seq, mut request, queued, into)| {
            request.remaining = Some(remaining.clone());
            lane.pending_title -= usize::from(matches!(into, Some(Destination::Title)));
            lane.running.insert(seq, request.address_destination());
            Job {
                lane: id,
                buffer: false,
                class: lane.class,
                seq,
                request,
                queued,
                into,
                staging: 0,
            }
        })
        .collect()
}

fn requeue(lane: &mut Lane, job: Job) {
    lane.running.remove(&job.seq);
    lane.pending_title += usize::from(matches!(job.into, Some(Destination::Title)));
    let pos = lane.reads.partition_point(|r| r.0 < job.seq);
    lane.reads
        .insert(pos, (job.seq, job.request, job.queued, job.into));
}

pub(super) fn retry(scheduler: &Scheduler, jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    let mut lanes = scheduler.lock();
    let lane = lanes.lanes.get_mut(&jobs[0].lane).unwrap();
    if !lane.closed {
        pc::record_fallbacks(jobs.len());
        for job in jobs {
            requeue(lane, job);
        }
        scheduler.work.notify_all();
        return;
    }
    drop(lanes);
    for mut job in jobs {
        if let Some(into) = job.into.take() {
            mips::landed(into, false);
        }
        job.request.release_file();
        scheduler.lock().finish(&job, Err(INVALID_DATA));
    }
    scheduler.finished.notify_all();
}

fn retire(scheduler: &Scheduler, mut jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    for job in &mut jobs {
        stats::finished(&job.request, Served::Bridged);
        job.request.release_file();
    }
    let mut lanes = scheduler.lock();
    for job in &jobs {
        lanes.finish(job, Ok(()));
    }
    scheduler.finished.notify_all();
}

fn memory(job: &Job) -> Option<pc::Read> {
    let r = &job.request;
    let file = r.file_source()?;
    if r.destination.is_null()
        || r.options & !(ZLIB | BCPACK) != 0
        || ((r.options & BCPACK) >> 1) > 7
        || r.source_size == 0
        || r.destination_size == 0
        || (r.options == 0 && r.source_size > r.destination_size)
        || !matches!(job.into, Some(Destination::Title | Destination::Buffer(_)))
    {
        return None;
    }
    let state = &unsafe { &*file }.state;
    if let Some(id) = state.id.as_ref() {
        let key = pc_key(id, r);
        if let Some(path) = state.record_path.as_deref() {
            record_pc(&key, path);
        }
        if (r.options != 0 || r.source_size == r.destination_size)
            && let Some(hit) = pc::lookup(&key, r.destination_size)
        {
            return Some(hit);
        }
    }
    let archive = state.archive()?;
    match r.options {
        0 => archive.read_request(r.offset, r.source_size, r.source_size, false),
        ZLIB => archive.read_request(r.offset, r.source_size, r.destination_size, true),
        _ => None,
    }
}

static BOUNCES: Mutex<Vec<Scratch>> = Mutex::new(Vec::new());
pub(super) struct Output(Option<Scratch>, usize);
impl Output {
    pub(super) fn new(len: usize, into: Option<&Destination>) -> Option<Self> {
        match into? {
            Destination::Buffer(_) => Some(Self(None, len)),
            Destination::Title => {
                let mut pool = BOUNCES.lock().unwrap();
                let hit = pool
                    .iter()
                    .position(|s| s.buf.capacity() >= len && s.buf.capacity() <= len * 2)
                    .map(|i| pool.swap_remove(i));
                drop(pool);
                let mut scratch = match hit {
                    Some(s) => s,
                    None => Scratch::try_take(len).ok()?,
                };
                if scratch.buf.len() < len {
                    scratch.buf.resize(len, 0);
                }
                scratch.len = len;
                Some(Self(Some(scratch), len))
            }
            Destination::Refused => None,
        }
    }
    pub(super) fn ptr(&mut self, r: &Request) -> *mut u8 {
        self.0
            .as_mut()
            .map_or(r.destination.cast(), |s| s.as_mut_ptr())
    }
    pub(super) fn finish(&self, r: &Request, into: Option<&Destination>, ok: bool) -> bool {
        if !ok {
            return false;
        }
        if let Some(scratch) = &self.0 {
            return write_bytes(r, into, scratch).is_ok();
        }
        let len = self.1;
        len == r.destination_size as usize || into_destination(r, into, len, |_| Ok(len)).is_ok()
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        if let Some(s) = self.0.take()
            && s.buf.capacity() <= 256 << 10
        {
            let mut pool = BOUNCES.lock().unwrap();
            if pool.len() < 128 {
                pool.push(s);
            }
        }
    }
}

#[derive(Default)]
struct Memory {
    batch: pc::MemoryBatch,
    jobs: Vec<(Job, Output)>,
}
impl Memory {
    fn submit(self, scheduler: &'static Scheduler) {
        self.batch.submit(move |ok| {
            let mut hits = Vec::new();
            let mut failed = Vec::new();
            for (mut job, out) in self.jobs {
                if out.finish(&job.request, job.into.as_ref(), ok) {
                    if let Some(into) = job.into.take() {
                        mips::landed(into, true);
                    }
                    hits.push(job);
                } else {
                    failed.push(job);
                }
            }
            retire(scheduler, hits);
            retry(scheduler, failed);
        });
    }
}

fn txp_claim(job: &Job, hold: &mips::Hold) -> Option<Arc<ttpf_packs::Claim>> {
    let r = &job.request;
    let state = r.file_source().map(|file| &unsafe { &*file }.state);
    let source = state.and_then(|s| Some((s.txp.as_ref()?, s.archive()?)));
    ttpf_packs::route(source, hold, r.offset, r.destination_size)
}

fn dispatch(scheduler: &'static Scheduler, jobs: Vec<Job>) {
    let mut mem = Memory::default();
    let mut misses = Vec::new();
    for job in jobs {
        if let Some(Destination::Buffer(hold)) = &job.into
            && let Some(claim) = txp_claim(&job, hold)
        {
            stats::started(job.queued);
            claim.attach(Box::new(move |ok| {
                let mut job = job;
                if ok {
                    drop(job.into.take());
                    retire(scheduler, vec![job]);
                } else {
                    retry(scheduler, vec![job]);
                }
            }));
            continue;
        }
        if let Some(read) = memory(&job)
            && let Some(mut out) = Output::new(read.size() as usize, job.into.as_ref())
        {
            let ptr = out.ptr(&job.request);
            // The callback retains both the original mip hold and any bounce.
            unsafe {
                if !mem.batch.push(&read, ptr) {
                    std::mem::take(&mut mem).submit(scheduler);
                    assert!(mem.batch.push(&read, ptr));
                }
            }
            stats::started(job.queued);
            mem.jobs.push((job, out));
        } else {
            misses.push(job);
        }
    }
    retry(scheduler, misses);
    mem.submit(scheduler);
}
