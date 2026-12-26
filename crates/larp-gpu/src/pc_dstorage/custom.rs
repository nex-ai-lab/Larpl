use super::*;
use std::mem::MaybeUninit;
use std::sync::mpsc::{Sender, channel};
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, INFINITE, SetThreadInformation, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
    THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
};

const INVALID_DATA: i32 = 0x8007_000d_u32 as i32;
const OUT_OF_MEMORY: i32 = 0x8007_000e_u32 as i32;
const NOT_IMPLEMENTED: i32 = 0x8000_4001_u32 as i32;
const SCRATCH_LIMIT: usize = 8 << 20;

#[cfg(test)]
pub(super) static UPLOAD_COPIES: AtomicU64 = AtomicU64::new(0);

// Reserve the majority of cores for foreground jobs. Bound per-worker
// decoder scratch even on large hosts. All workers pull from the same queue.
fn worker_count(physical: Option<usize>, available: usize) -> usize {
    let eligible = available.max(1);
    let cores = physical.filter(|&n| n != 0).unwrap_or_else(|| eligible.div_ceil(2));
    cores.min(eligible).div_ceil(4).clamp(1, 8)
}

fn eco_policy() -> THREAD_POWER_THROTTLING_STATE {
    THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
    }
}

#[test]
fn background_pool_scales_without_counting_smt_twice() {
    assert_eq!(worker_count(None, 0), 1);
    assert_eq!(worker_count(None, 16), 2);
    assert_eq!(worker_count(Some(8), 16), 2);
    assert_eq!(worker_count(Some(16), 32), 4);
    assert_eq!(worker_count(Some(64), 4), 1);
    assert_eq!(worker_count(Some(128), 256), 8);
    let eco = eco_policy();
    assert_eq!(eco.ControlMask, THREAD_POWER_THROTTLING_EXECUTION_SPEED);
    assert_eq!(eco.StateMask, eco.ControlMask);
}

pub(super) fn start(factory: &Com<Factory>) -> Option<()> {
    let queue = Arc::new(unsafe {
        Com::<CustomQueue1>::get(|pp| (factory.vt().base.query)(factory.ptr(), &CUSTOM_QUEUE1, pp))?
    });
    let (tx, rx) = channel::<CustomRequest>();
    let rx = Arc::new(Mutex::new(rx));
    let mut workers = 0;
    let physical = larp_core::thread_policy::plan().map(|p| p.physical_cores)
        .or_else(|| larp_core::thread_policy::hybrid_topology().map(|t| t.p_phys_cores));
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    for i in 0..worker_count(physical, available) {
        let queue = queue.clone();
        let rx = rx.clone();
        if std::thread::Builder::new()
            .name(format!("pc dstore zlib {i}"))
            .spawn(move || {
                let _ = larp_core::thread_policy::apply_ring_e_thread("DirectStorage custom zlib");
                // Unsupported systems retain the existing priority and CPU-set policy.
                let eco = eco_policy();
                // SAFETY: own thread pseudo-handle and a live, correctly sized policy.
                unsafe {
                    let thread = GetCurrentThread();
                    let _ = SetThreadPriority(thread, THREAD_PRIORITY_BELOW_NORMAL);
                    let _ = SetThreadInformation(
                        thread, ThreadPowerThrottling, (&raw const eco).cast(), std::mem::size_of_val(&eco) as u32,
                    );
                }
                let mut decoder = Decoder::new();
                loop {
                    let next = rx.lock().unwrap().recv();
                    let Ok(request) = next else { break };
                    let mut result = decoder.run(request);
                    let hr = unsafe { (queue.vt().results)(queue.ptr(), 1, &mut result) };
                    if hr < 0 {
                        tracing::error!(
                            hr,
                            id = result.id,
                            "pc_dstorage: SetRequestResults failed"
                        );
                    }
                }
            })
            .is_ok()
        {
            workers += 1;
        }
    }
    if workers == 0 {
        return None;
    }
    drop(rx);
    let event = unsafe { (queue.vt().event)(queue.ptr()) };
    if event.is_null() {
        return None;
    }
    let event = event as usize;
    std::thread::Builder::new()
        .name("pc dstore custom".into())
        .spawn(move || dispatch(&queue, tx, event))
        .ok()?;
    Some(())
}

fn dispatch(queue: &Com<CustomQueue1>, tx: Sender<CustomRequest>, event: usize) {
    let mut requests = [MaybeUninit::<CustomRequest>::uninit(); 64];
    loop {
        if unsafe { WaitForSingleObject(event as Ptr, INFINITE) } != WAIT_OBJECT_0 {
            tracing::error!("pc_dstorage: custom decompression event wait failed");
            return;
        }
        loop {
            let mut count = 0;
            let hr = unsafe {
                (queue.vt().requests1)(
                    queue.ptr(),
                    SELECT_CUSTOM,
                    requests.len() as u32,
                    requests.as_mut_ptr().cast(),
                    &mut count,
                )
            };
            if hr < 0 {
                tracing::error!(hr, "pc_dstorage: GetRequests1 failed");
                std::thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }
            if count == 0 {
                break;
            }
            for request in &requests[..count as usize] {
                // The SDK initialized exactly count entries and owns their buffers until completion.
                if tx.send(unsafe { request.assume_init() }).is_err() {
                    return;
                }
            }
        }
    }
}

struct Decoder {
    state: zlib_rs::Inflate,
    scratch: Vec<MaybeUninit<u8>>,
}

impl Decoder {
    fn new() -> Self {
        Self {
            state: zlib_rs::Inflate::new(true, 15),
            scratch: Vec::new(),
        }
    }

    fn run(&mut self, request: CustomRequest) -> CustomResult {
        let result = self.decode(request).err().unwrap_or(0);
        CustomResult {
            id: request.id,
            result,
        }
    }

    fn decode(&mut self, r: CustomRequest) -> Result<(), i32> {
        if r.codec != CUSTOM_0 {
            return Err(NOT_IMPLEMENTED);
        }
        if r.src.is_null()
            || r.dst.is_null()
            || r.src_size == 0
            || r.dst_size == 0
            || r.src_size > isize::MAX as u64
            || r.dst_size > isize::MAX as u64
        {
            return Err(INVALID_DATA);
        }
        // SDK owns disjoint source and destination buffers through SetRequestResults.
        let source = unsafe { std::slice::from_raw_parts(r.src, r.src_size as usize) };
        let len = r.dst_size as usize;
        if r.flags & DEST_IN_UPLOAD_HEAP == 0 {
            let dest = unsafe { std::slice::from_raw_parts_mut(r.dst.cast(), len) };
            return inflate_exact(&mut self.state, source, dest);
        }
        let mut large = Vec::new();
        let scratch = if len <= SCRATCH_LIMIT {
            &mut self.scratch
        } else {
            &mut large
        };
        scratch.clear();
        scratch.try_reserve(len).map_err(|_| OUT_OF_MEMORY)?;
        // SAFETY: `MaybeUninit<u8>` requires no initialization and capacity >= len.
        unsafe { scratch.set_len(len) };
        inflate_exact(&mut self.state, source, scratch)?;
        unsafe { std::ptr::copy_nonoverlapping(scratch.as_ptr().cast::<u8>(), r.dst, len) };
        #[cfg(test)]
        UPLOAD_COPIES.fetch_add(1, Relaxed);
        Ok(())
    }
}

fn inflate_exact(
    state: &mut zlib_rs::Inflate,
    source: &[u8],
    dest: &mut [MaybeUninit<u8>],
) -> Result<(), i32> {
    use zlib_rs::{InflateFlush, Status};
    state.reset(true);
    let mut extra = [MaybeUninit::uninit(); 1];
    loop {
        let (input, output) = (state.total_in() as usize, state.total_out() as usize);
        let remaining = if output == dest.len() {
            &mut extra[..]
        } else {
            &mut dest[output..]
        };
        let status = state.decompress_uninit(&source[input..], remaining, InflateFlush::NoFlush);
        let written = state.total_out() as usize;
        match status {
            Ok(Status::StreamEnd) if written == dest.len() => return Ok(()),
            Ok(Status::Ok)
                if written <= dest.len()
                    && (state.total_in() as usize != input || written != output) => {}
            _ => return Err(INVALID_DATA),
        }
    }
}

#[test]
fn upload_heap_decode_leaves_destination_untouched_on_error() {
    let data = [
        120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 108, 239, 95, 202, 30, 14, 40, 0, 0, 0, 160,
        115, 3, 255, 173, 16, 61,
    ];
    let mut decoder = Decoder::new();
    let mut dst = [0xa5; 4096];
    let request = CustomRequest {
        id: 7,
        codec: CUSTOM_0,
        reserved: [0; 3],
        flags: DEST_IN_UPLOAD_HEAP,
        src_size: (data.len() - 4) as u64,
        src: data.as_ptr(),
        dst_size: dst.len() as u64,
        dst: dst.as_mut_ptr(),
    };
    let failure = decoder.run(request);
    assert_eq!((failure.id, failure.result), (7, INVALID_DATA));
    assert_eq!(dst, [0xa5; 4096]);
    assert_eq!(
        decoder
            .run(CustomRequest {
                src_size: data.len() as u64,
                ..request
            })
            .result,
        0
    );
    assert_eq!(dst, [0x41; 4096]);
}
