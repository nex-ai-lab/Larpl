//! Native priority scan for the retail scheduler at `0x4d9d9f0`.

use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};

const SCAN_RVA: usize = 0x04d9_d9f0;
const CODE_LEN: usize = 0xb1;
const CODE_HASH: &str = "5fd5946abf7dbcfac8fa8852f32a30c7d95d1f8e935c24c7063a1118203da160";
const ENTRY_LEN: usize = 16;
const RING_SIZE: usize = 2048;
const QUEUE_SIZE: usize = 8 + RING_SIZE * (size_of::<u32>() + size_of::<u64>());
const VALUE_OFFSET: usize = 8 + RING_SIZE * size_of::<u32>();

/// The signed top priority and the queue array come from the verified guest
/// scheduler. Each queue owns two cursors, one sequence and one value per
/// slot. The producer publishes the value before the sequence; the winner
/// of the read-cursor CAS returns the value before releasing the slot.
unsafe extern "win64" fn scan(scheduler: *mut u8) -> u64 {
    // SAFETY: the guest passes an aligned scheduler with queues through top.
    // The array stays live for the duration of the call. All concurrently
    // accessed queue words are naturally aligned and use matching x64 widths.
    unsafe {
        let top = AtomicI32::from_ptr(scheduler.add(0x18).cast()).load(Ordering::Relaxed);
        if top < 0 {
            return 0;
        }
        let queues = AtomicPtr::<u8>::from_ptr(scheduler.add(8).cast());
        for priority in (0..=top as usize).rev() {
            let offset = priority * QUEUE_SIZE;
            let queue = queues.load(Ordering::Relaxed).add(offset);
            let write = AtomicU32::from_ptr(queue.cast());
            let read = AtomicU32::from_ptr(queue.add(4).cast());
            if write.load(Ordering::Acquire) == read.load(Ordering::Relaxed) {
                continue;
            }

            // The retail entry reloads the array pointer before dequeueing.
            let queue = queues.load(Ordering::Relaxed).add(offset);
            let read = AtomicU32::from_ptr(queue.add(4).cast());
            let mut cursor = read.load(Ordering::Relaxed);
            loop {
                let index = cursor as usize & (RING_SIZE - 1);
                let slot = AtomicU32::from_ptr(queue.add(8 + index * size_of::<u32>()).cast());
                let sequence = slot.load(Ordering::Acquire);
                let next = cursor.wrapping_add(1);
                if sequence == next {
                    match read.compare_exchange(cursor, next, Ordering::SeqCst, Ordering::Relaxed) {
                        Ok(_) => {
                            let value = AtomicU64::from_ptr(
                                queue.add(VALUE_OFFSET + index * size_of::<u64>()).cast(),
                            )
                            .load(Ordering::Relaxed);
                            slot.store(cursor.wrapping_add(RING_SIZE as u32), Ordering::Release);
                            if value != 0 {
                                return value;
                            }
                            break;
                        }
                        Err(actual) => {
                            #[cfg(test)]
                            CAS_RETRIES.fetch_add(1, Ordering::Relaxed);
                            cursor = actual;
                        }
                    }
                } else if (sequence.wrapping_sub(next) as i32) < 0 {
                    break;
                } else {
                    #[cfg(test)]
                    AHEAD_RETRIES.fetch_add(1, Ordering::Relaxed);
                    cursor = read.load(Ordering::Relaxed);
                }
            }
        }
    }
    0
}

#[cfg(test)]
static CAS_RETRIES: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static AHEAD_RETRIES: AtomicU64 = AtomicU64::new(0);

fn code_matches(code: &[u8]) -> bool {
    code.len() == CODE_LEN && blake3::hash(code).to_hex().as_str() == CODE_HASH
}

pub(super) fn install(base: usize, info: &larp_pe::ImageInfo) {
    if larp_recomp::bridge::recomp_owns(SCAN_RVA) {
        tracing::info!("priority scan skipped: owned by surgical recomp [sync]");
        return;
    }
    let end = SCAN_RVA + CODE_LEN;
    let mapped_code = end <= info.size_of_image as usize
        && info.sections.iter().any(|s| {
            let start = s.rva as usize;
            s.characteristics & 0x2000_0000 != 0
                && start <= SCAN_RVA
                && end - start <= (s.virtual_size.min(s.file_size) as usize)
        });
    if !mapped_code {
        tracing::warn!("priority scan skipped: missing executable image range");
        return;
    }
    // SAFETY: the caller verified the retail file hash and owns the mapped
    // image before any title threads start. The range is in executable code.
    let target = base + SCAN_RVA;
    let code = unsafe { std::slice::from_raw_parts(target as *const u8, CODE_LEN) };
    if !code_matches(code) {
        tracing::warn!("priority scan skipped: scan or helper bytes differ");
        return;
    }
    let original: [u8; ENTRY_LEN] = code[..ENTRY_LEN].try_into().unwrap();
    // SAFETY: the verified image is not running yet.
    match unsafe { replace(target, &original) } {
        Ok(()) => tracing::info!("native priority scan installed (LARP_FAST_SCAN_4D9D9F0=1)"),
        Err(err) => tracing::warn!("priority scan skipped: {err}"),
    }
}

/// Redirects a verified retail entry before it starts executing.
unsafe fn replace(
    target: usize,
    original: &[u8; ENTRY_LEN],
) -> Result<(), larp_loader::DetourError> {
    // jmp [rip+0], the native Win64 entry address, and two padding bytes.
    // The displaced range consists of complete instructions and is never run.
    let mut jump = [0x90; ENTRY_LEN];
    jump[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    jump[6..14].copy_from_slice(&(scan as *const () as u64).to_le_bytes());
    unsafe { larp_loader::patch(target, original, &jump) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{ffi::c_void, ptr::null};
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    type Scan = unsafe extern "win64" fn(*mut u8) -> u64;

    struct RetailCode(*mut c_void);

    impl RetailCode {
        fn new(code: &[u8]) -> Self {
            // SAFETY: private page; the scan and both of its relative call
            // targets are copied together and I-cache is synced before use.
            unsafe {
                let page =
                    VirtualAlloc(null(), code.len(), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                assert!(!page.is_null());
                let page = Self(page);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page.0.cast(), code.len());
                let mut old = 0;
                assert_ne!(
                    VirtualProtect(page.0, code.len(), PAGE_EXECUTE_READ, &mut old),
                    0
                );
                assert_ne!(
                    FlushInstructionCache(GetCurrentProcess(), page.0, code.len()),
                    0
                );
                page
            }
        }

        fn scan(&self) -> Scan {
            // SAFETY: this page starts with verified Win64 code for this ABI.
            unsafe { std::mem::transmute(self.0) }
        }
    }

    impl Drop for RetailCode {
        fn drop(&mut self) {
            // SAFETY: the private allocation has no outstanding callers.
            unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
        }
    }

    #[repr(C)]
    struct Scheduler {
        unused: u64,
        queues: *mut u64,
        unused2: u64,
        top: i32,
    }

    #[test]
    #[ignore = "requires LARP_PRIORITY_SCAN_TEST_IMAGE pointing at the retail image"]
    fn priority_scan_matches_retail() {
        let path = std::env::var_os("LARP_PRIORITY_SCAN_TEST_IMAGE").expect("retail image path");
        let image = std::fs::read(path).expect("read retail image");
        assert_eq!(
            blake3::hash(&image).to_hex().as_str(),
            super::super::TITLE_IMAGE_BLAKE3
        );
        let info = larp_pe::ImageInfo::parse(&image).unwrap();
        let section = info
            .sections
            .iter()
            .find(|s| {
                s.rva as usize <= SCAN_RVA && SCAN_RVA + CODE_LEN <= (s.rva + s.file_size) as usize
            })
            .unwrap();
        let at = section.file_offset as usize + SCAN_RVA - section.rva as usize;
        let code = &image[at..at + CODE_LEN];
        assert!(code_matches(code));
        let mut bad = code.to_vec();
        bad[0x60] ^= 1;
        assert!(!code_matches(&bad));
        let retail = RetailCode::new(code);
        let patched = RetailCode::new(code);
        // SAFETY: the copied entry has been verified and is not executing.
        unsafe { replace(patched.0 as usize, code[..ENTRY_LEN].try_into().unwrap()).unwrap() };

        const QUEUES: usize = 16;
        let mut want = vec![0u64; QUEUES * QUEUE_SIZE / 8];
        let mut got = want.clone();
        let mut seed = 0x4d9d_9f00_3261_fd0u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const CASES: usize = 12_000;
        let mut consumed = 0;
        let mut empty = 0;
        for case in 0..CASES {
            want.fill(0);
            let top = (random() % (QUEUES as u64 + 4)) as i32 - 4;
            for (priority, queue) in want.chunks_exact_mut(QUEUE_SIZE / 8).enumerate() {
                let cursor = match (case + priority) % 7 {
                    0 => u32::MAX,
                    1 => i32::MAX as u32,
                    2 => i32::MIN as u32,
                    3 => RING_SIZE as u32 - 1,
                    _ => random() as u32,
                };
                let mode = random() % 5;
                let written = cursor.wrapping_add(match mode {
                    0 => 0,
                    2 => 2,
                    _ => 1,
                });
                queue[0] = u64::from(written) | (u64::from(cursor) << 32);
                let sequence = if mode == 1 {
                    cursor.wrapping_sub(11)
                } else {
                    cursor.wrapping_add(1)
                };
                publish_fixture(
                    queue,
                    cursor,
                    sequence,
                    if mode == 2 { 0 } else { random() },
                );
                if mode == 2 {
                    // A second ready entry must stay queued when the first
                    // is zero and the scan descends to the lower priority.
                    publish_fixture(queue, cursor.wrapping_add(1), written, random() | 1);
                }
            }
            got.copy_from_slice(&want);
            let mut want_arg = Scheduler {
                unused: 0,
                queues: want.as_mut_ptr(),
                unused2: 0,
                top,
            };
            let mut got_arg = Scheduler {
                queues: got.as_mut_ptr(),
                ..want_arg
            };
            // SAFETY: both arguments point to independent, aligned scheduler
            // fixtures with valid cursor and slot storage at every priority.
            let (expected, actual) = unsafe {
                (
                    retail.scan()((&raw mut want_arg).cast()),
                    patched.scan()((&raw mut got_arg).cast()),
                )
            };
            assert_eq!(actual, expected, "return value at case {case}");
            assert!(want == got, "queue mutation at case {case}");
            consumed += usize::from(actual != 0);
            empty += usize::from(actual == 0);
        }
        assert!(consumed > 1000 && empty > 1000);
        let retail_state = concurrent_ring(retail.scan());
        let native_state = concurrent_ring(patched.scan());
        assert!(
            retail_state == native_state,
            "final ring state differs under contention"
        );
        let cas_retries = CAS_RETRIES.load(Ordering::Relaxed);
        let ahead_retries = AHEAD_RETRIES.load(Ordering::Relaxed);
        assert!(
            cas_retries > 0 && ahead_retries > 0,
            "queue retry paths were not exercised"
        );
        println!(
            "concurrent retail/native cases: 65536 queue entries per arm, CAS retries={cas_retries}, ahead retries={ahead_retries}, mismatches=0"
        );
        println!(
            "priority_scan retail parity cases={CASES} consumed={consumed} empty={empty} mismatches=0"
        );
    }

    fn publish_fixture(queue: &mut [u64], cursor: u32, sequence: u32, value: u64) {
        let i = cursor as usize & (RING_SIZE - 1);
        queue[1 + i / 2] |= u64::from(sequence) << ((i % 2) * 32);
        queue[VALUE_OFFSET / 8 + i] = value;
    }

    fn concurrent_ring(scan: Scan) -> Vec<u64> {
        use std::sync::Barrier;
        use std::time::{Duration, Instant};

        const ITEMS: u64 = 65_536;
        const FIRST: u32 = u32::MAX - 617;
        let mut buffer = vec![0u64; QUEUE_SIZE / 8];
        buffer[0] = u64::from(FIRST) | (u64::from(FIRST) << 32);
        for n in 0..RING_SIZE {
            let cursor = FIRST.wrapping_add(n as u32);
            publish_fixture(&mut buffer, cursor, cursor, 0);
        }
        let base = buffer.as_mut_ptr() as usize;
        let left = AtomicU64::new(ITEMS);
        let consumed = (0..ITEMS).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
        let deadline = Instant::now() + Duration::from_secs(20);
        let start = Barrier::new(5);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let (start, consumed, left) = (&start, &consumed, &left);
                scope.spawn(move || {
                    let mut scheduler = Scheduler {
                        unused: 0,
                        queues: base as *mut u64,
                        unused2: 0,
                        top: 0,
                    };
                    start.wait();
                    while left.load(Ordering::Acquire) > 0 {
                        assert!(Instant::now() < deadline, "ring did not drain");
                        // SAFETY: the producer and consumers use the guest's
                        // atomic slot protocol and the allocation stays live.
                        let value = unsafe { scan((&raw mut scheduler).cast()) };
                        if value != 0 {
                            consumed[(value - 1) as usize].fetch_add(1, Ordering::Relaxed);
                            left.fetch_sub(1, Ordering::Release);
                        }
                    }
                });
            }
            start.wait();
            let queue = base as *mut u8;
            // SAFETY: the producer owns the write counter and each slot's
            // value until it publishes the sequence. Consumers release the
            // slot before the producer uses it again.
            unsafe {
                let write = AtomicU32::from_ptr(queue.cast());
                for n in 0..ITEMS {
                    let cursor = FIRST.wrapping_add(n as u32);
                    let index = cursor as usize & (RING_SIZE - 1);
                    let seq = AtomicU32::from_ptr(queue.add(8 + index * size_of::<u32>()).cast());
                    while seq.load(Ordering::Acquire) != cursor {
                        assert!(Instant::now() < deadline, "ring did not free a slot");
                        std::hint::spin_loop();
                    }
                    write.store(cursor.wrapping_add(1), Ordering::Relaxed);
                    if n % 32 == 0 {
                        std::thread::yield_now();
                    }
                    AtomicU64::from_ptr(queue.add(VALUE_OFFSET + index * size_of::<u64>()).cast())
                        .store(n + 1, Ordering::Relaxed);
                    seq.store(cursor.wrapping_add(1), Ordering::Release);
                }
            }
        });
        assert!(consumed.iter().all(|n| n.load(Ordering::Relaxed) == 1));
        buffer
    }
}
