use super::*;
use std::sync::{Arc, Condvar};
use windows_sys::Win32::System::Threading::{
    CloseThreadpoolWait, CreateThreadpoolWait, PTP_CALLBACK_INSTANCE, PTP_WAIT, SetThreadpoolWait,
};

const CAPACITY: usize = 4096;
const SLOTS: usize = 256;

pub(super) struct IoGate {
    admission: RwLock<()>,
    active: Mutex<usize>,
    drained: Condvar,
}

pub(super) struct Permit<'a>(&'a IoGate);
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut n = self.0.active.lock().unwrap();
        *n -= 1;
        if *n == 0 {
            self.0.drained.notify_all();
        }
    }
}
impl IoGate {
    pub(super) const fn new() -> Self {
        Self {
            admission: RwLock::new(()),
            active: Mutex::new(0),
            drained: Condvar::new(),
        }
    }
    pub(super) fn quiesce(&self) -> RwLockWriteGuard<'_, ()> {
        let guard = self.admission.write().unwrap();
        drop(
            self.drained
                .wait_while(self.active.lock().unwrap(), |n| *n != 0)
                .unwrap(),
        );
        guard
    }
    pub(super) fn enter_io(&self) -> Permit<'_> {
        let _open = self.admission.read().unwrap();
        *self.active.lock().unwrap() += 1;
        Permit(self)
    }
}
pub(super) static IO_GATE: IoGate = IoGate::new();

type Done = Box<dyn FnOnce(bool) + Send>;
struct Pending {
    stream: Arc<Stream>,
    _files: Vec<Arc<Com<StorageFile>>>,
    permit: Permit<'static>,
    cost: usize,
    bytes: u32,
    ticket: u64,
    done: Done,
}

struct Slot {
    index: u32,
    event: Ptr,
    wait: PTP_WAIT,
    pending: Mutex<Option<Pending>>,
}
// The pool owns these handles. One submitter arms a slot, one callback retires it.
unsafe impl Sync for Slot {}
unsafe impl Send for Slot {}

impl Slot {
    fn new(index: u32) -> Option<Arc<Self>> {
        unsafe {
            let event = CreateEventW(null(), 0, 0, null());
            if event.is_null() {
                return None;
            }
            let slot = Arc::new_cyclic(|weak: &std::sync::Weak<Self>| Self {
                index,
                event,
                pending: Mutex::new(None),
                wait: CreateThreadpoolWait(
                    Some(completed),
                    weak.as_ptr().cast_mut().cast(),
                    null(),
                ),
            });
            (slot.wait != 0).then_some(slot)
        }
    }
}
impl Drop for Slot {
    fn drop(&mut self) {
        unsafe {
            if self.wait != 0 {
                CloseThreadpoolWait(self.wait);
            }
            CloseHandle(self.event);
        }
    }
}

// A background mip drain can publish Storage without submitting a graphics list.
fn publication_ordered(completed: u64, ticket: u64, wait: impl FnMut(usize) -> bool) -> bool {
    use crate::queues::{COMPUTE, GRAPHICS};
    completed != u64::MAX && (completed >= ticket || [GRAPHICS, COMPUTE].into_iter().all(wait))
}

unsafe extern "system" fn completed(_: PTP_CALLBACK_INSTANCE, ctx: Ptr, _: PTP_WAIT, _: u32) {
    // Pending owns the stream (and thus the stable slot) until the last slot access.
    let slot = unsafe { &*ctx.cast::<Slot>() };
    let index = slot.index;
    let mut pending = slot.pending.lock().unwrap();
    let p = pending.as_ref().unwrap();
    let s = &p.stream;
    let status = &s.status;
    let fence = s
        .fence
        .as_ref()
        .map_or(p.ticket, |f| unsafe { f.GetCompletedValue() });
    if unsafe { (status.vt().complete)(status.ptr(), index) } == 0 {
        // Retry only an early marker without blocking a threadpool thread.
        let due = windows_sys::Win32::Foundation::FILETIME {
            dwLowDateTime: (-10000i32) as u32,
            dwHighDateTime: u32::MAX,
        };
        unsafe { SetThreadpoolWait(slot.wait, slot.event, &due) };
        return;
    }
    let hr = unsafe { (status.vt().result)(status.ptr(), index) };
    let Pending {
        stream,
        _files,
        permit,
        cost,
        bytes,
        ticket,
        done,
    } = pending.take().unwrap();
    drop(pending);
    let ok = hr == 0
        && publication_ordered(fence, ticket, |queue| {
            crate::host::host_if_initialized().is_some_and(|host| {
                host.with_queue(queue, |q| unsafe {
                    q.Wait(stream.fence.as_ref().unwrap(), ticket).is_ok()
                })
            })
        });
    if !ok {
        stream.failed(hr, fence);
    }
    {
        let mut state = stream.state.lock().unwrap();
        state.available += cost;
        state.bytes += bytes;
        state.free.push(index);
        stream.room.notify_all();
    }
    drop(permit);
    drop(_files);
    done(ok);
}

struct QueueState {
    ticket: u64,
    available: usize,
    bytes: u32,
    free: Vec<u32>,
}
pub(super) struct Stream {
    queue: Com<Queue2>,
    fence: Option<ID3D12Fence>,
    status: Com<Status>,
    slots: Vec<Arc<Slot>>,
    state: Mutex<QueueState>,
    room: Condvar,
    error_lock: Mutex<()>,
}

impl Stream {
    #[cfg(test)]
    pub(super) fn open(path: &Path, device: Option<&ID3D12Device>) -> Option<PackQueue> {
        let file = open_file(factory()?, path).ok()?;
        Some((Self::new(device)?, file))
    }

    pub(super) fn new(device: Option<&ID3D12Device>) -> Option<Arc<Self>> {
        let f = factory()?;
        Self::create(f, device).or_else(|| {
            ERRORS.fetch_add(1, Relaxed);
            tracing::warn!(gpu = device.is_some(), "pc_dstorage: queue unavailable");
            None
        })
    }

    fn create(f: &Com<Factory>, device: Option<&ID3D12Device>) -> Option<Arc<Self>> {
        let _quiesce = IO_GATE.quiesce();
        let desc = QueueDesc {
            source: 0,
            capacity: CAPACITY as u16,
            priority: 0,
            name: if device.is_some() {
                c"larp_gpu"
            } else {
                c"larp_mem"
            }
            .as_ptr()
            .cast(),
            device: device.map_or(null_mut(), Interface::as_raw),
        };
        unsafe {
            let declared = device.and_then(|_| {
                let f1 = Com::<Factory1>::get(|pp| (f.vt().base.query)(f.ptr(), &FACTORY1, pp))?;
                let desc1 = QueueDesc1 {
                    queue: QueueDesc { ..desc },
                    format: GDEFLATE,
                    shuffled: 0,
                };
                Com::<Queue2>::get(|pp| (f1.vt().create_queue1)(f1.ptr(), &desc1, &QUEUE2, pp))
            });
            if device.is_some() {
                QUEUE1.store(declared.is_some(), Relaxed);
                tracing::info!(declared = declared.is_some(), "pc_dstorage: gpu queue for GDeflate");
            }
            let queue = match declared {
                Some(queue) => queue,
                None => Com::<Queue2>::get(|pp| (f.vt().create_queue)(f.ptr(), &desc, &QUEUE2, pp))?,
            };
            let fence = if let Some(device) = device {
                let support = (queue.vt().support)(queue.ptr(), GDEFLATE);
                tracing::info!("pc_dstorage: gpu_gdeflate_support={support:#04x}");
                if support & 3 == 0 || support & 4 != 0 {
                    return None;
                }
                Some(device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?)
            } else {
                None
            };
            let status =
                Com::get(|pp| (f.vt().status)(f.ptr(), SLOTS as u32, null(), &STATUS, pp))?;
            let slots = (0..SLOTS as u32)
                .map(Slot::new)
                .collect::<Option<Vec<_>>>()?;
            Some(Arc::new(Self {
                queue,
                fence,
                status,
                slots,
                state: Mutex::new(QueueState {
                    ticket: 0,
                    available: CAPACITY - 1,
                    bytes: 2 * staging_bytes(),
                    free: (0..SLOTS as u32).collect(),
                }),
                room: Condvar::new(),
                error_lock: Mutex::new(()),
            }))
        }
    }

    #[cfg(test)]
    pub(super) fn idle(&self) -> bool {
        let s = self.state.lock().unwrap();
        s.available == CAPACITY - 1
            && s.free.len() == SLOTS
            && s.bytes == 2 * staging_bytes()
            && self
                .slots
                .iter()
                .all(|slot| slot.pending.lock().unwrap().is_none())
    }

    fn failed(&self, hr: i32, fence: u64) {
        ERRORS.fetch_add(1, Relaxed);
        let n = SUBMIT_FAILS.fetch_add(1, Relaxed);
        let _lock = self.error_lock.lock().unwrap();
        let vt = &self.queue.vt().base.base;
        let q = self.queue.ptr();
        let mut record: ErrorRecord = unsafe { std::mem::zeroed() };
        unsafe {
            let event = (vt.error)(q);
            if !event.is_null() {
                let signaled = WaitForSingleObject(event, 0) == WAIT_OBJECT_0;
                CloseHandle(event);
                if signaled {
                    (vt.retrieve)(q, &mut record);
                }
            }
        }
        if n < 8 {
            let (offset, size) = if record.failures > 0 && record.command == 0 {
                let src = unsafe { record.request.source.file };
                (src.offset, src.size)
            } else {
                (0, 0)
            };
            tracing::warn!(
                status = format_args!("{hr:#010x}"),
                fence,
                failures = record.failures,
                hresult = format_args!("{:#010x}", record.result),
                command = record.command,
                offset,
                size,
                "pc_dstorage: submit failed"
            );
        }
    }

    // Destinations must be held exclusively by done through callback entry.
    pub(super) unsafe fn submit(self: &Arc<Self>, requests: Vec<Transfer>, done: Done) {
        let gpu = self.fence.is_some();
        let n = requests.len() as u64;
        let cost = requests.len() + 2 + usize::from(gpu);
        assert!(!requests.is_empty() && cost < CAPACITY);
        let bytes: u32 = requests
            .iter()
            .map(|r| r.entry.stored.max(r.entry.decoded))
            .sum();
        assert!(bytes <= staging_bytes());
        let permit = IO_GATE.enter_io();
        let mut state = self
            .room
            .wait_while(self.state.lock().unwrap(), |s| {
                s.free.is_empty() || s.available < cost || s.bytes < bytes
            })
            .unwrap();
        let index = state.free.pop().unwrap();
        state.available -= cost;
        state.bytes -= bytes;
        state.ticket += 1;
        let ticket = state.ticket;
        let slot = &self.slots[index as usize];
        *slot.pending.lock().unwrap() = Some(Pending {
            stream: self.clone(),
            _files: requests.iter().map(|r| r.file.clone()).collect(),
            permit,
            ticket,
            cost,
            bytes,
            done,
        });
        let q = self.queue.ptr();
        let vt = &self.queue.vt().base;
        unsafe {
            SetThreadpoolWait(slot.wait, slot.event, null());
            for Transfer {
                entry: e,
                file,
                kind,
                destination,
            } in requests
            {
                let req = Request {
                    options: Options::file(e.codec, kind),
                    source: Source {
                        file: SourceFile {
                            file: file.ptr(),
                            offset: e.offset,
                            size: e.stored,
                        },
                    },
                    destination,
                    size: e.decoded,
                    tag: 0,
                    name: null(),
                };
                (vt.base.enqueue)(q, &req);
            }
            if let Some(fence) = &self.fence {
                (vt.base.signal)(q, fence.as_raw(), ticket);
            }
            (vt.base.status)(q, self.status.ptr(), index);
            (vt.event)(q, slot.event);
            (vt.base.submit)(q);
        }
        if gpu {
            GPU_REQUESTS.fetch_add(n, Relaxed);
            GPU_BATCHES.fetch_add(1, Relaxed);
        } else {
            MEM_REQUESTS.fetch_add(n, Relaxed);
            MEM_BATCHES.fetch_add(1, Relaxed);
        }
    }
}

pub(super) struct Transfer {
    pub entry: Entry,
    pub file: Arc<Com<StorageFile>>,
    pub kind: u64,
    pub destination: Destination,
}

#[derive(Default)]
pub struct Budget {
    count: usize,
    bytes: u32,
}
impl Budget {
    pub(super) fn add(&mut self, e: Entry, gpu: bool) -> bool {
        let extra = e.stored.max(e.decoded);
        if self.count >= CAPACITY - 3 - usize::from(gpu) || extra > staging_bytes() - self.bytes {
            return false;
        }
        self.bytes += extra;
        self.count += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immediate_storage_publication_orders_both_queues_or_fails_closed() {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut waits = Vec::new();
        assert!(publication_ordered(6, 7, |queue| {
            waits.push(queue);
            true
        }));
        assert_eq!(waits, [GRAPHICS, COMPUTE]);
        for failed in [GRAPHICS, COMPUTE] {
            assert!(!publication_ordered(6, 7, |queue| queue != failed));
        }
        for (completed, ok) in [(7, true), (8, true), (u64::MAX, false)] {
            assert_eq!(
                publication_ordered(completed, 7, |_| panic!("unexpected queue wait")),
                ok
            );
        }
    }

    #[test]
    fn chunks_reserve_markers_and_both_staging_limits() {
        let mut e = Entry {
            offset: 64,
            stored: 1,
            decoded: 1,
            codec: 0,
        };
        for gpu in [false, true] {
            let mut b = Budget::default();
            let mut chunks = Vec::new();
            for _ in 0..4095 {
                if !b.add(e, gpu) {
                    chunks.push(b.count);
                    b = Budget::default();
                    assert!(b.add(e, gpu));
                }
            }
            chunks.push(b.count);
            assert_eq!(chunks, if gpu { [4092, 3] } else { [4093, 2] });
        }
        e.decoded = staging_bytes();
        let mut b = Budget::default();
        assert!(b.add(e, false));
        std::mem::swap(&mut e.stored, &mut e.decoded);
        assert!(!b.add(e, false));
        assert!(Budget::default().add(e, false));
    }
}
