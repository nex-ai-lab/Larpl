use std::sync::MutexGuard;
use std::sync::atomic::Ordering;

use super::{
    BufferTable, OWNED_EPOCH, OWNED_IN_FLIGHT, OWNED_WAIT_CV, OWNED_WAIT_MTX, OWNED_WAITERS,
    OWNED_WAITING, Plan, Sends, Shadow,
};

impl Shadow {
    pub(super) fn rebar(&self) -> bool {
        self.direct_slab
            .as_ref()
            .is_some_and(|(_, lease)| lease.rebar)
    }
}

pub(super) struct Producer(usize);

impl Producer {
    pub(super) fn begin(_sends: &MutexGuard<'_, Sends>) -> Self {
        let epoch = OWNED_EPOCH.load(Ordering::Relaxed);
        OWNED_IN_FLIGHT[epoch].fetch_add(1, Ordering::AcqRel);
        OWNED_WAITING.store(true, Ordering::Release);
        Self(epoch)
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        let prev = OWNED_IN_FLIGHT[self.0].fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && OWNED_WAITERS.load(Ordering::SeqCst) > 0 {
            let _guard = OWNED_WAIT_MTX.lock().unwrap_or_else(|e| e.into_inner());
            OWNED_WAIT_CV.notify_all();
        }
    }
}

pub(super) fn planned(table: &BufferTable, key: (u64, usize), end: u64, plan: &Plan) -> bool {
    matches!(plan, Plan::Uploaded(object) if crate::directslab::first_fill_on() && exclusive_srv(table, key, end, object))
}

pub(super) fn still_exclusive(
    table: &BufferTable,
    key: (u64, usize),
    end: u64,
    copy: &Shadow,
) -> bool {
    copy.uploaded
        .as_ref()
        .is_some_and(|object| exclusive_srv(table, key, end, object))
}

fn exclusive_srv(
    table: &BufferTable,
    key: (u64, usize),
    end: u64,
    object: &crate::bufobj::Object,
) -> bool {
    let (start, len) = (object.start, object.len);
    object.rebar_candidate()
        && key.0 == start as u64
        && end == key.0 + len as u64
        && !crate::regions::touches_owned(start, len)
        && !crate::pieces::holds(key.0, len as u64)
        && !crate::pieces::holds(end - 1, 1)
        && !crate::copyback::readbacks::overlaps(start, len)
        && !crate::gut_uma::overlaps_range(key.0, end)
        && !table
            .map()
            .range((key.0.saturating_sub(table.max_registered_len), 0)..(end, 0))
            .rev()
            .any(|(k, e)| *k != key && e.end > key.0)
}

pub(super) fn direct_first(copy: &Shadow, fill: crate::directslab::FirstFill, _ticket: Producer) {
    let src = copy.start as *const u8;
    #[cfg(feature = "diagnostics")]
    {
        let object = copy
            .uploaded
            .as_ref()
            .expect("direct first fill of a buffer object's copy");
        let mut beside = vec![0; copy.len as usize];
        let ok = crate::host::read_title(src, &mut beside);
        if !ok {
            beside.fill(0);
        }
        fill.write(|dst| {
            dst.copy_from_slice(&beside);
            ok
        });
        crate::bufobj::sent(object, crate::bufobj::Sent::First, &beside);
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        fill.write(|dst| crate::host::read_title(src, dst));
        crate::bufobj::count_sent(crate::bufobj::Sent::First, copy.len);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::{
        OWNED_SENDS, OwnedSend, Registered, buffers, buffers_mut, find, insert, lost,
        object_written, owned_sends, owned_sends_waiting, register_object, unregister,
    };
    use super::*;
    use crate::bufobj::{Closed, Heap, Object};
    use crate::directslab::{FirstFillStats, first_fill_stats};

    const NATIVE: &[(&str, Option<&str>)] = &[
        ("LARP_REBAR_UPLOADED", Some("1")),
        ("LARP_FED_DIRECT", Some("0")),
        ("LARP_BUFOBJ_DIRTY_UPLOAD", Some("0")),
    ];
    const KILLED: &[(&str, Option<&str>)] = &[
        ("LARP_REBAR_UPLOADED", Some("0")),
        ("LARP_FED_DIRECT", Some("0")),
        ("LARP_BUFOBJ_DIRTY_UPLOAD", Some("0")),
    ];
    const NO_GPU_UPLOAD_HEAP: &[(&str, Option<&str>)] = &[
        ("LARP_REBAR_UPLOADED", Some("1")),
        ("LARP_FED_DIRECT", Some("0")),
        ("LARP_BUFOBJ_DIRTY_UPLOAD", Some("0")),
        ("VKD3D_CONFIG", Some("no_gpu_upload_heap")),
    ];

    fn payload() -> Vec<u8> {
        (0..2049).map(|i| (i % 251) as u8).collect()
    }

    fn small_srv(start: usize, len: usize) -> Arc<Object> {
        Object::new(start, len, 8, 1, Heap::WcHeap, false, false, false, false)
    }

    fn card_bytes(host: &crate::host::Host, copy: &Shadow) -> Vec<u8> {
        let len = copy.copy_capacity();
        let out = host
            .read_back_buffer(crate::hostmem::Pool::ReadBack, len)
            .expect("readback buffer");
        let list = host.new_list().expect("copy list");
        list.mark_work();
        unsafe {
            list.list
                .CopyBufferRegion(&out, 0, &copy.buffer, copy.buffer_offset(copy.start), len)
        };
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        unsafe {
            out.Map(0, None, Some(&mut mapped)).expect("map readback");
            let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), len as usize).to_vec();
            out.Unmap(0, None);
            bytes
        }
    }

    fn finish_submission(host: &crate::host::Host) {
        let list = host.new_list().expect("advance retirement fence");
        list.close();
        host.execute(&[&list]);
    }

    fn staged_bytes(send: &OwnedSend) -> Vec<u8> {
        let mut mapped = std::ptr::null_mut();
        unsafe {
            send.upload
                .Map(0, None, Some(&mut mapped))
                .expect("map upload memory");
            let bytes = std::slice::from_raw_parts(
                mapped.cast::<u8>().add(send.offset as usize),
                send.len as usize,
            )
            .to_vec();
            send.upload.Unmap(0, None);
            bytes
        }
    }

    fn first_use_stages_the_whole_object(data: &[u8]) {
        let at = data.as_ptr() as u64;
        let object = small_srv(at as usize, data.len());
        register_object(object.clone());
        let copy = find(at, data.len() as u64).expect("copy made at first use");
        assert!(!copy.rebar());
        assert!(copy.direct_slab.is_none());
        let staged = owned_sends(1);
        assert_eq!(staged.len(), 1);
        assert!(Arc::ptr_eq(&staged[0].copy, &copy));
        assert_eq!(staged[0].dst_at, copy.buffer_offset(at));
        assert_eq!(staged_bytes(&staged[0]), data);
        assert_eq!(first_fill_stats(), FirstFillStats::default());
        assert_eq!(crate::directslab::stats(), [0; 4]);
        unregister(0, at);
    }

    #[test]
    fn small_srv_candidates_require_read_only_wc_provenance() {
        let object = Object::new(0x10000, 4096, 8, 1, Heap::WcHeap, true, false, false, false);
        assert!(object.rebar_candidate());
        let made = |len, bind, flags, heap, borrowed, ring| {
            Object::new(
                0x10000, len, bind, flags, heap, false, borrowed, ring, false,
            )
        };
        assert!(made(48 << 10, 8, 1, Heap::WcHeap, false, false).rebar_candidate());
        assert!(made(1, 9, 1, Heap::WcHeap, false, false).rebar_candidate());
        for len in [0, (48 << 10) + 1] {
            assert!(
                !made(len, 8, 1, Heap::WcHeap, false, false).rebar_candidate(),
                "len {len}"
            );
        }
        for bind in [1, 2, 4, 0xa, 0x80, 0x88, 0x104, 0x108, 0x109] {
            assert!(
                !made(1, bind, 1, Heap::WcHeap, false, false).rebar_candidate(),
                "bind {bind:#x}"
            );
        }
        for flags in [0, 2, 3, 0x11, (19 << 7) | 1, (44 << 7) | 1] {
            assert!(
                !made(1, 8, flags, Heap::WcHeap, false, false).rebar_candidate(),
                "flags {flags:#x}"
            );
        }
        for (heap, borrowed, ring) in [
            (Heap::Coherent, false, false),
            (Heap::WcHeap, true, false),
            (Heap::WcHeap, false, true),
        ] {
            assert!(!made(4096, 8, 1, heap, borrowed, ring).rebar_candidate());
        }
        crate::bufobj::lock_opened(&object);
        assert!(!object.rebar_candidate());
        crate::bufobj::lock_closing(&object);
        assert!(object.rebar_candidate());
        object.leave(crate::bufobj::Leave::CopyDest);
        assert!(!object.rebar_candidate());
    }

    #[test]
    fn initialized_kind_zero_keeps_all_uploaded_srv_exclusions() {
        let made = |len, bind, flags, heap, borrowed, ring, initial_data| {
            Object::new(
                0x10000,
                len,
                bind,
                flags,
                heap,
                false,
                borrowed,
                ring,
                initial_data,
            )
        };
        let wc = Heap::WcHeap;
        for flags in [0, 0x500, 0x1480, 0x1680] {
            for bind in [8, 9] {
                for len in [1, 48 << 10] {
                    assert!(made(len, bind, flags, wc, false, false, true).rebar_candidate());
                    assert!(!made(len, bind, flags, wc, false, false, false).rebar_candidate());
                    assert!(made(len, bind, flags | 1, wc, false, false, false).rebar_candidate());
                }
            }
        }
        for flags in [2, 3, 0x10, 19 << 7, 44 << 7] {
            assert!(
                !made(1, 8, flags, wc, false, false, true).rebar_candidate(),
                "flags {flags:#x}"
            );
        }
        for bind in [1, 2, 4, 0xa, 0x80, 0x88, 0x104, 0x108, 0x109] {
            assert!(
                !made(1, bind, 0, wc, false, false, true).rebar_candidate(),
                "bind {bind:#x}"
            );
        }
        for len in [0, (48 << 10) + 1] {
            assert!(
                !made(len, 8, 0, wc, false, false, true).rebar_candidate(),
                "len {len}"
            );
        }
        for (heap, borrowed, ring) in [
            (Heap::Coherent, false, false),
            (wc, true, false),
            (wc, false, true),
        ] {
            assert!(!made(1, 8, 0, heap, borrowed, ring, true).rebar_candidate());
        }
        let object = made(4096, 8, 0x1680, wc, false, false, true);
        crate::bufobj::lock_opened(&object);
        assert!(!object.rebar_candidate());
        crate::bufobj::lock_closing(&object);
        assert!(object.rebar_candidate());
        object.leave(crate::bufobj::Leave::ReadLock);
        assert!(!object.rebar_candidate());
    }

    #[test]
    fn empty_drain_waits_for_the_direct_writer_and_preserves_the_next_epoch() {
        crate::cardmem::isolated_gpu_test(
            concat!(
                module_path!(),
                "::empty_drain_waits_for_the_direct_writer_and_preserves_the_next_epoch"
            ),
            None,
            || {
                let first = Producer::begin(&OWNED_SENDS.lock().unwrap());
                assert!(owned_sends_waiting());
                let drain = std::thread::spawn(|| owned_sends(1).len());
                let start = std::time::Instant::now();
                while OWNED_WAITERS.load(Ordering::SeqCst) == 0 {
                    assert!(start.elapsed().as_secs() < 3);
                    std::thread::yield_now();
                }
                assert!(!drain.is_finished());
                let close = Producer::begin(&OWNED_SENDS.lock().unwrap());
                assert_ne!(first.0, close.0);
                drop(first);
                assert_eq!(drain.join().unwrap(), 0);
                assert!(owned_sends_waiting());
                drop(close);
                assert!(owned_sends(2).is_empty());
                assert!(!owned_sends_waiting());
            },
        );
    }

    #[test]
    fn exclusive_srv_finds_long_overlaps_beyond_nearer_disjoint_entries() {
        crate::cardmem::isolated_gpu_test(
            concat!(
                module_path!(),
                "::exclusive_srv_finds_long_overlaps_beyond_nearer_disjoint_entries"
            ),
            None,
            || {
                let at = 0x10_0000u64;
                let long = 128 << 10;
                let object = Object::new(
                    at as usize,
                    4096,
                    8,
                    1,
                    Heap::WcHeap,
                    true,
                    false,
                    false,
                    false,
                );
                insert(1, at, 4096, Registered::Uploaded(object.clone()));
                let ok = || exclusive_srv(&buffers(), (at, 1), at + 4096, &object);
                insert(2, at - 2 * long, 32, Registered::Mirrored);
                insert(3, at - long, long, Registered::Mirrored);
                insert(4, at - 128, 64, Registered::Mirrored);
                assert!(ok(), "touching the left edge is disjoint");
                insert(3, at - long, long + 1, Registered::Mirrored);
                assert_eq!(buffers().max_registered_len, long + 1);
                assert!(!ok(), "replacement reaches one byte past the left edge");
                unregister(4, at - 128);
                assert!(!ok());
                unregister(3, at - long);
                assert!(ok());
            },
        );
    }

    #[test]
    fn exclusive_srv_rejects_partial_readback_owned_and_registered_overlaps() {
        crate::cardmem::isolated_gpu_test(
            concat!(
                module_path!(),
                "::exclusive_srv_rejects_partial_readback_owned_and_registered_overlaps"
            ),
            None,
            || {
                let bytes = vec![0u8; 4096];
                let start = bytes.as_ptr() as usize;
                let at = start as u64;
                let object = Object::new(
                    start,
                    4096,
                    8,
                    0x1680,
                    Heap::WcHeap,
                    true,
                    false,
                    false,
                    true,
                );
                let ok = || exclusive_srv(&buffers(), (at, 1), at + 4096, &object);
                insert(1, at, 4096, Registered::Uploaded(object.clone()));
                assert!(ok());
                crate::copyback::readbacks::created(start + 2048, 128, false);
                assert!(!ok());
                crate::copyback::readbacks::released(start + 2048);
                assert!(crate::regions::take(start + 64, 4));
                assert!(!ok());
                crate::regions::untake(start + 64);
                assert!(ok());
                insert(2, at + 4095, 32, Registered::Mirrored);
                assert!(!ok());
                unregister(2, at + 4095);
                assert!(ok());
                unregister(1, at);
            },
        );
    }

    #[test]
    #[ignore = "requires a D3D12 adapter with GPU_UPLOAD support"]
    fn lookup_fills_a_small_srv_directly_with_the_switch_on_and_stages_its_later_close() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::lookup_fills_a_small_srv_directly_with_the_switch_on_and_stages_its_later_close"
            ),
            Some("32768"),
            NATIVE,
            || {
                let host = crate::host::host().expect("D3D12 host");
                assert!(host.native_gpu_upload());
                let data = payload();
                let at = data.as_ptr() as u64;
                let object = small_srv(at as usize, data.len());
                register_object(object.clone());
                let copy = find(at, data.len() as u64).expect("copy made at first use");
                assert!(copy.rebar());
                assert!(owned_sends_waiting());
                assert!(owned_sends(1).is_empty());
                let slice = copy.copy_capacity();
                assert_eq!(
                    first_fill_stats(),
                    FirstFillStats {
                        live_slices: 1,
                        live_slice_bytes: slice,
                        fills: 1,
                        fill_bytes: data.len() as u64,
                        ..FirstFillStats::default()
                    }
                );
                let on_card = card_bytes(host, &copy);
                assert_eq!(&on_card[..data.len()], &data);
                assert!(on_card[data.len()..].iter().all(|&b| b == 0));
                assert!(Arc::ptr_eq(&find(at, data.len() as u64).unwrap(), &copy));
                assert_eq!(first_fill_stats().fills, 1);

                assert!(matches!(object_written(&object), Closed::Sent));
                let staged = owned_sends(2);
                assert_eq!(staged.len(), 1);
                assert!(Arc::ptr_eq(&staged[0].copy, &copy));
                assert_eq!(staged[0].dst_at, copy.buffer_offset(at));
                assert_eq!(staged_bytes(&staged[0]), data);
                drop(staged);

                unregister(0, at);
                drop(copy);
                let released = std::time::Instant::now();
                while crate::directslab::stats() != [0; 4] {
                    assert!(
                        released.elapsed().as_secs() < 10,
                        "the released slice keeps its slab"
                    );
                    finish_submission(host);
                    crate::directslab::reclaim();
                }
                assert_eq!(
                    first_fill_stats(),
                    FirstFillStats {
                        fills: 1,
                        fill_bytes: data.len() as u64,
                        ..FirstFillStats::default()
                    }
                );
            },
        );
    }

    #[test]
    #[ignore = "requires a D3D12 adapter with GPU_UPLOAD support"]
    fn lookup_fills_an_initialized_kind_zero_srv_directly_and_stages_an_uninitialized_one() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::lookup_fills_an_initialized_kind_zero_srv_directly_and_stages_an_uninitialized_one"
            ),
            Some("32768"),
            NATIVE,
            || {
                let host = crate::host::host().expect("D3D12 host");
                let kind_zero = |data: &[u8], initial_data| {
                    let start = data.as_ptr() as usize;
                    Object::new(
                        start,
                        data.len(),
                        8,
                        0x1680,
                        Heap::WcHeap,
                        false,
                        false,
                        false,
                        initial_data,
                    )
                };
                let plain = payload();
                let at = plain.as_ptr() as u64;
                register_object(kind_zero(&plain, false));
                let staged = find(at, plain.len() as u64).expect("copy made at first use");
                assert!(!staged.rebar());
                assert_eq!(owned_sends(1).len(), 1);
                assert_eq!(first_fill_stats(), FirstFillStats::default());
                unregister(0, at);

                let data = payload();
                let at = data.as_ptr() as u64;
                register_object(kind_zero(&data, true));
                let copy = find(at, data.len() as u64).expect("copy made at first use");
                assert!(copy.rebar());
                assert!(owned_sends(2).is_empty());
                assert_eq!(first_fill_stats().fills, 1);
                assert_eq!(&card_bytes(host, &copy)[..data.len()], &data);
                unregister(0, at);
            },
        );
    }

    #[test]
    #[ignore = "requires a D3D12 adapter with GPU_UPLOAD support"]
    fn kill_switch_keeps_the_staged_first_upload_on_a_gpu_upload_adapter() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::kill_switch_keeps_the_staged_first_upload_on_a_gpu_upload_adapter"
            ),
            Some("32768"),
            KILLED,
            || {
                assert!(crate::host::host().expect("D3D12 host").native_gpu_upload());
                assert!(!crate::perf_flags::rebar_uploaded());
                first_use_stages_the_whole_object(&payload());
            },
        );
    }

    #[test]
    #[ignore = "requires vkd3d-proton, whose VKD3D_CONFIG hides the GPU_UPLOAD heap"]
    fn adapter_without_gpu_upload_heap_keeps_the_staged_first_upload() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::adapter_without_gpu_upload_heap_keeps_the_staged_first_upload"
            ),
            Some("32768"),
            NO_GPU_UPLOAD_HEAP,
            || {
                assert!(!crate::host::host().expect("D3D12 host").native_gpu_upload());
                assert!(crate::perf_flags::rebar_uploaded());
                first_use_stages_the_whole_object(&payload());
            },
        );
    }

    #[test]
    #[ignore = "requires a D3D12 adapter with GPU_UPLOAD support"]
    fn first_close_drain_and_unregister_keep_the_winning_slice_alive() {
        crate::cardmem::isolated_gpu_test_env(
            concat!(
                module_path!(),
                "::first_close_drain_and_unregister_keep_the_winning_slice_alive"
            ),
            Some("32768"),
            NATIVE,
            || {
                let host = crate::host::host().expect("D3D12 host");
                let data = payload();
                let at = data.as_ptr() as u64;
                let object = small_srv(at as usize, data.len());
                register_object(object.clone());
                let (loser, unused) = Shadow::uploaded_copy(object.clone(), true).unwrap();
                let (winner, first) = Shadow::uploaded_copy(object.clone(), true).unwrap();
                let copy = Arc::new(winner);
                let offset = copy.buffer_offset(at);
                assert_ne!(offset, 0);
                drop(unused);
                lost(Arc::new(loser));
                assert!(!owned_sends_waiting());

                let mut table = buffers_mut();
                let order = copy.bufobj_upload_lock.lock().unwrap();
                let ticket = Producer::begin(&OWNED_SENDS.lock().unwrap());
                table.set_shadow((at, 0), copy.clone());
                drop(table);
                let refs = Arc::strong_count(&copy);
                let close = std::thread::spawn(move || object_written(&object));
                let drain = std::thread::spawn(|| owned_sends(1).len());
                let start = std::time::Instant::now();
                while Arc::strong_count(&copy) == refs || OWNED_WAITERS.load(Ordering::SeqCst) == 0
                {
                    assert!(start.elapsed().as_secs() < 3);
                    std::thread::yield_now();
                }
                unregister(0, at);
                assert!(!close.is_finished() && !drain.is_finished());
                direct_first(&copy, first.unwrap(), ticket);
                drop(order);
                assert_eq!(drain.join().unwrap(), 0);
                assert!(matches!(close.join().unwrap(), Closed::Sent));
                let staged = owned_sends(2);
                assert_eq!(staged.len(), 1);
                assert_eq!(staged[0].dst_at, offset);

                let on_card = card_bytes(host, &copy);
                assert_eq!(&on_card[..data.len()], &data);
                assert!(on_card[data.len()..].iter().all(|&b| b == 0));
            },
        );
    }
}
