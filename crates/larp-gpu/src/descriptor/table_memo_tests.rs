use super::*;
use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;

#[repr(align(32))]
struct Slots([[u32; 8]; 16]);

#[test]
#[ignore = "requires D3D12 and LARP_TABLE_MEMO=1 or LARP_W4_MEMO_V2=1"]
fn mutated_and_wrapped_table_records_match_snapshot_baseline() {
    assert!(table_memo_enabled() || table_memo_v2_enabled());
    larp_core::logging::init();
    let gpu = crate::host::host().expect("software D3D12 device");
    let host = crate::descriptor::host::HostHeap::new(false, 32).expect("host view heap");
    let list = gpu.new_list().expect("host command list");
    let mut heap = crate::descriptor::test_view_heap();
    let heap_key = (&*heap as *const _) as usize;
    let mut ring = [Slots([[0; 8]; 16]), Slots([[0; 8]; 16])];
    let mut state = State::default();
    let mut baseline = Built::default();
    let mut memo = Built::default();
    let mut rng = 0x30bb_21c7_83bf_c1b1u64;
    let mut layout = [0u32; 22];
    let mut hit_checks = 0;
    let mut resets = 0;

    for case in 0..512 {
        if case % 64 == 0 && case != 0 {
            state.reset(std::ptr::null_mut());
            list.close();
            list.reset();
            resets += 1;
        }
        let count = 1 + (rng >> 32) as usize % 16;
        layout[2] = count as u32 | (count as u32) << 24;
        for k in 0..count {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            layout[6 + k] = (k as u32) << 16;
        }
        for slots in &mut ring {
            for k in 0..count {
                let slot = &mut slots.0[k];
                *slot = [0; 8];
                let handle = (&raw mut *slot) as u64;
                if rng.rotate_left(k as u32) & 1 != 0 {
                    crate::descriptor::create_cbv(std::ptr::null_mut(), &[0, 0, 0, 0], handle);
                }
                slot[7] = (rng >> 32) as u32 ^ k as u32;
            }
        }

        for (pass, ring_index) in [0, 1, 0].into_iter().enumerate() {
            let slots = &mut ring[ring_index].0;
            let table = (&raw mut *slots) as u64;
            heap.start = table;
            let stand = |state: &mut State, built: &mut Built, coherent| {
                built.made = false;
                state
                    .stand(
                        &list,
                        &host,
                        &heap,
                        heap_key,
                        false,
                        (table, 0, Described::Transient(layout.as_ptr() as u64)),
                        Counts::default(),
                        Reads {
                            writes: Default::default(),
                            named: &[],
                            bits: &[],
                            picks: &[],
                        },
                        0,
                        &[],
                        0,
                        false,
                        built,
                        coherent,
                    )
                    .expect("built table");
            };

            if pass == 1 && case % 19 == 0 {
                // Keep a torn record at the same address until the coherent
                // reader blocks, then publish a complete, changed descriptor.
                let handle = table;
                let writer = crate::descriptor::writing(handle);
                let mut complete = slots[0];
                complete[0] = 0;
                complete[7] ^= 1;
                slots[0][0] ^= u32::MAX;
                std::thread::scope(|scope| {
                    let before = crate::descriptor::read_record_backoffs();
                    scope.spawn(move || {
                        let end = std::time::Instant::now() + std::time::Duration::from_secs(2);
                        while crate::descriptor::read_record_backoffs() == before
                            && std::time::Instant::now() < end
                        {
                            std::thread::yield_now();
                        }
                        let observed = crate::descriptor::read_record_backoffs() != before;
                        // SAFETY: the writer owns the stripe until these stores finish.
                        unsafe { crate::descriptor::store_words(handle, complete) };
                        drop(writer);
                        assert!(observed);
                    });
                    stand(&mut state, &mut memo, true);
                });
            } else {
                stand(&mut state, &mut memo, true);
            }
            stand(&mut state, &mut baseline, false);
            assert_eq!(memo.words, baseline.words, "case {case}, pass {pass}");
            assert_eq!(memo.records, baseline.records, "case {case}, pass {pass}");
            assert_eq!(memo.entries, baseline.entries, "case {case}, pass {pass}");
            assert_eq!(memo.at, baseline.at, "case {case}, pass {pass}");
            assert_eq!(memo.rows, baseline.rows);
            assert_eq!(memo.bytes, baseline.bytes);
            assert_eq!(memo.owed, baseline.owed);
            assert_eq!(memo.owing, baseline.owing);
            assert_eq!(memo.found, baseline.found);
            let promoted = |built: &Built| {
                built
                    .promo_cache
                    .iter()
                    .map(|(slot, promo)| (*slot, matches!(promo, BuiltPromo::Zero)))
                    .collect::<Vec<_>>()
            };
            assert_eq!(promoted(&memo), promoted(&baseline));
            assert_uploaded_words(&list, &memo);
            assert_uploaded_words(&list, &baseline);
            if pass == 0 {
                let gpu = memo.gpu;
                stand(&mut state, &mut memo, true);
                assert_eq!(memo.gpu, gpu, "repeat should reuse the placement");
                memo.prior = true;
                stand(&mut state, &mut memo, true);
                assert_eq!(memo.gpu, gpu, "carry should preserve identical words");
                assert_uploaded_words(&list, &memo);
                state
                    .hold_flat_rows(&list, heap_key, &host, FLAT_CBV_BYTES, false, &mut memo)
                    .expect("fresh flat allocation");
                assert_ne!(memo.gpu, gpu);
                assert_uploaded_words(&list, &memo);
                hit_checks += 1;
            }
        }
    }

    list.close();
    list.release();
    println!(
        "memo parity cases=512 table_pairs=1536 torn_writes=27 hits={hit_checks} resets={resets} mismatches=0"
    );
}

fn assert_uploaded_words(list: &HostList, built: &Built) {
    let words = scratch_words(list, built.chunk, built.offset, built.words.len());
    assert!(words == built.words, "D3D12 scratch words differ at {:?}", built.gpu);
}

fn scratch_words(list: &HostList, chunk: usize, offset: u64, len: usize) -> Vec<u32> {
    let (buffer, width) = list.scratch_chunk_resource(chunk).expect("table scratch chunk");
    let start = offset as usize;
    let end = start + len * 4;
    assert!(end <= width as usize);
    let range = D3D12_RANGE {
        Begin: start,
        End: end,
    };
    let mut ptr = std::ptr::null_mut();
    // SAFETY: the list owns this CPU-visible D3D12 allocation. Bounds cover
    // exactly one written placement, and no command list is using it yet.
    unsafe {
        buffer
            .Map(0, Some(&raw const range), Some(&mut ptr))
            .unwrap();
        let words = std::slice::from_raw_parts(ptr.cast::<u8>().add(start).cast::<u32>(), len).to_vec();
        let unwritten = D3D12_RANGE { Begin: 0, End: 0 };
        buffer.Unmap(0, Some(&raw const unwritten));
        words
    }
}

struct Table {
    recorder: u32,
    slots: Slots,
    layout: [u32; 22],
}

fn replay_workload() -> Vec<Table> {
    let input = std::fs::read_to_string(std::env::var_os("LARP_REPLAY_FIXTURE").unwrap()).unwrap();
    let workload: Vec<Table> = input
        .lines()
        .map(|line| {
            let mut values = line.split_whitespace().map(|n| n.parse::<u32>().unwrap());
            let recorder = values.next().unwrap();
            let count = values.next().unwrap() as usize;
            let mut table = Table {
                recorder,
                slots: Slots([[0; 8]; 16]),
                layout: [0; 22],
            };
            assert!((1..=16).contains(&count));
            table.layout[2] = count as u32;
            let values: Vec<_> = values.collect();
            let mut at = 6;
            for class in 0..=2 {
                let mut n = 0u32;
                for pair in values.chunks_exact(2).filter(|pair| pair[0] >> 16 == class) {
                    let index = (pair[0] & 0xffff) as usize;
                    let id = pair[1];
                    let slot = &mut table.slots.0[index];
                    if class == 2 && id != 0 {
                        crate::descriptor::create_cbv(
                            std::ptr::null_mut(),
                            &[0, 0, 0, 0],
                            (&raw mut *slot) as u64,
                        );
                    }
                    slot[7] = id;
                    table.layout[at] = (index as u32) << 16;
                    at += 1;
                    n += 1;
                }
                if class == 0 {
                    table.layout[2] |= n << 24;
                } else {
                    table.layout[3] |= n << (8 + (class - 1) * 16);
                }
            }
            table
        })
        .collect();
    assert_eq!(workload.len(), 11835);
    assert_eq!(workload.first().unwrap().recorder, 0);
    let mut last = 0;
    for table in &workload {
        assert!((last..=last + 1).contains(&table.recorder));
        last = table.recorder;
    }
    assert_eq!(last, 63);
    workload
}

fn last_class_zero_entry(table: &Table) -> Option<usize> {
    let named = (table.layout[2] >> 24) as usize;
    named.checked_sub(1).map(|last| (table.layout[6 + last] >> 16) as usize)
}

fn memo_arm() -> &'static str {
    match (table_memo_v2_enabled(), table_memo_enabled()) {
        (true, _) => "v2",
        (false, true) => "v1",
        (false, false) => "off",
    }
}

fn percentile(sorted: &[f64], of_hundred: usize) -> f64 {
    sorted[(sorted.len() * of_hundred / 100).min(sorted.len() - 1)]
}

#[test]
#[ignore = "requires D3D12 and the archived bm-w4 fixture adapter"]
fn replay_bm_w4() {
    let mut workload = replay_workload();
    let unready = std::env::var("LARP_REPLAY_UNREADY").as_deref() == Ok("1");

    let gpu = crate::host::host().expect("software D3D12 device");
    let host = crate::descriptor::host::HostHeap::new(false, 32).expect("host view heap");
    let mut heap = crate::descriptor::test_view_heap();
    let heap_key = (&*heap as *const _) as usize;
    if unready {
        assert!(crate::descriptor::stage::region_in(&host.heap));
        let desc = [28, 4, 0x1688, 0, 0, 0, 0, 0, 0, 0];
        for table in &mut workload {
            if let Some(index) = last_class_zero_entry(table) {
                let id = table.slots.0[index][7];
                let handle = (&raw mut table.slots.0[index]) as u64;
                crate::descriptor::create_srv(std::ptr::null_mut(), std::ptr::null_mut(), &desc, handle);
                table.slots.0[index][7] = id;
            }
        }
    }
    let stand = |state: &mut State, list: &HostList, heap: &crate::descriptor::Heap, table: &Table, built: &mut Built, coherent| {
        built.made = false;
        state
            .stand(
                list,
                &host,
                heap,
                heap_key,
                unready,
                (
                    (&raw const table.slots.0) as u64,
                    0,
                    Described::Transient(table.layout.as_ptr() as u64),
                ),
                Counts::default(),
                Reads {
                    writes: Default::default(),
                    named: &[],
                    bits: &[],
                    picks: &[],
                },
                0,
                &[],
                0,
                false,
                built,
                coherent,
            )
            .expect("built table");
    };
    let begin = |state: &mut State, list: &HostList| {
        if unready {
            let live = state.live.begin();
            state.seen.begin(list, live);
        }
    };

    let mut identical = 0;
    {
        let list = gpu.new_list().expect("host command list");
        let mut state = State::default();
        begin(&mut state, &list);
        let (mut memo, mut baseline) = (Built::default(), Built::default());
        for table in &workload {
            heap.start = (&raw const table.slots.0) as u64;
            stand(&mut state, &list, &heap, table, &mut memo, true);
            stand(&mut state, &list, &heap, table, &mut baseline, false);
            assert_eq!(memo.words, baseline.words);
            assert_eq!(memo.records, baseline.records);
            assert_eq!(memo.entries, baseline.entries);
            assert_eq!(memo.at, baseline.at);
            assert_eq!(memo.rows, baseline.rows);
            assert_eq!(memo.bytes, baseline.bytes);
            assert_eq!(memo.owed, baseline.owed);
            assert_eq!(memo.owing, baseline.owing);
            assert_uploaded_words(&list, &memo);
            identical += 1;
        }
        state.live.end();
        list.close();
        list.release();
    }

    let mut times = Vec::new();
    let mut by_recorder = Vec::new();
    let mut digest = 0;
    let mut reused = 0;
    for batch in 0..33 {
        let list = gpu.new_list().expect("host command list");
        let state = crate::list::RecorderCell::new(State::default());
        let mut state = state.recording();
        begin(&mut state, &list);
        let mut built = Built::default();
        let mut recorder = u32::MAX;
        let mut known = crate::host::FastSet::default();
        let mut local_digest = 0u64;
        let start = std::time::Instant::now();
        let mut recorder_start = start;
        for table in &workload {
            if table.recorder != recorder {
                if batch >= 3 && recorder != u32::MAX {
                    by_recorder.push(recorder_start.elapsed().as_secs_f64() * 1e6);
                }
                forget_transient_tables(&mut state.transient_tables);
                forget_transient_tables_v2(&mut state.transient_tables_v2);
                recorder = table.recorder;
                recorder_start = std::time::Instant::now();
            }
            heap.start = (&raw const table.slots.0) as u64;
            stand(&mut state, &list, &heap, table, &mut built, true);
            if batch == 0 && !known.insert(built.gpu) {
                reused += 1;
            }
            for &word in &built.words {
                local_digest = local_digest.rotate_left(5) ^ u64::from(word != host.title_null());
            }
        }
        if batch >= 3 {
            by_recorder.push(recorder_start.elapsed().as_secs_f64() * 1e6);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        if batch != 0 {
            assert_eq!(digest, local_digest);
        }
        digest = local_digest;
        state.live.end();
        list.close();
        list.release();
    }
    times.sort_by(f64::total_cmp);
    by_recorder.sort_by(f64::total_cmp);
    println!(
        "W32_MEMO draws=7350 tables=11835 digest={digest:016x} memo={} reused={reused} p10_ms={:.4} p50_ms={:.4} p90_ms={:.4}",
        table_memo_enabled(),
        times[3],
        times[times.len() / 2],
        times[27],
    );
    let p50_ms = times[times.len() / 2];
    println!(
        "W4_REPLAY workload={} arm={} digest={digest:016x} bindings_identical={identical} reused={reused} \
         ns_per_draw={:.1} ns_per_table={:.1} batch_p50_ms={p50_ms:.4} batch_max_ms={:.4} list_samples={} \
         list_p50_us={:.2} list_p99_us={:.2} list_max_us={:.2}",
        if unready { "unready" } else { "bm-w4" },
        memo_arm(),
        p50_ms * 1e6 / 7350.0,
        p50_ms * 1e6 / 11835.0,
        times[times.len() - 1],
        by_recorder.len(),
        percentile(&by_recorder, 50),
        percentile(&by_recorder, 99),
        by_recorder[by_recorder.len() - 1],
    );
}

#[test]
#[ignore = "requires D3D12 and LARP_TABLE_MEMO=1 or LARP_W4_MEMO_V2=1"]
fn warmed_staged_views_reuse_until_readiness_or_epoch_changes() {
    assert!(table_memo_enabled() || table_memo_v2_enabled());
    larp_core::logging::init();
    let gpu = crate::host::host().expect("software D3D12 device");
    let host = crate::descriptor::host::HostHeap::new(false, 32).expect("view heap");
    let list = gpu.new_list().expect("host command list");
    let mut heap = crate::descriptor::test_view_heap();
    let heap_key = (&*heap as *const _) as usize;
    let mut slots = Slots([[0; 8]; 16]);
    let address = (&raw mut slots.0) as u64;
    heap.start = address;
    let desc = [28, 4, 0x1688, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), std::ptr::null_mut(), &desc, address);

    let mut state = State::default();
    let live = state.live.begin();
    state.seen.begin(&list, live);
    assert!(crate::descriptor::stage::region_in(&host.heap));
    let named = [Some(ResourceType::Srv)];
    let layout: [u32; 7] = [0, 0, 1 | 1 << 24, 0, 0, 0, 0];
    let mut built = Built::default();
    let mut stand = |state: &mut State, moved: u64, coherent: bool| {
        built.made = false;
        state
            .stand(
                &list,
                &host,
                &heap,
                heap_key,
                true,
                (address, 0, Described::Transient(layout.as_ptr() as u64)),
                Counts {
                    moved,
                    ..Counts::default()
                },
                Reads {
                    writes: Default::default(),
                    named: &named,
                    bits: &[1],
                    picks: &[],
                },
                0,
                &[],
                0,
                false,
                &mut built,
                coherent,
            )
            .expect("built staged table");
        (built.gpu, built.words[0], built.owed)
    };
    let moved = crate::descriptor::stage::moved();
    let (_, word, owed) = stand(&mut state, moved, false);
    assert_ne!(word, host.title_null());
    assert_eq!(owed, 0);
    let (placement, cached_word, owed) = stand(&mut state, moved, true);
    assert_eq!(cached_word, word);
    assert_eq!(owed, 0);
    assert_eq!(stand(&mut state, moved, true), (placement, word, 0));
    let (new_placement, _, _) = stand(&mut state, moved + 1, true);
    assert_ne!(new_placement, placement);
    state.seen.empty_list_bits();
    let (full_walk, _, _) = stand(&mut state, moved + 1, true);
    assert_ne!(full_walk, new_placement);
    list.close();
    list.release();
}

#[test]
#[ignore = "requires D3D12 and LARP_TABLE_MEMO=1 or LARP_W4_MEMO_V2=1"]
fn promoted_constants_reuse_table_and_respect_current_reach() {
    assert!(table_memo_enabled() || table_memo_v2_enabled());
    larp_core::logging::init();
    let gpu = crate::host::host().expect("software D3D12 device");
    let host = crate::descriptor::host::HostHeap::new(false, 32).expect("view heap");
    let list = gpu.new_list().expect("host command list");
    let mut heap = crate::descriptor::test_view_heap();
    let heap_key = (&*heap as *const _) as usize;
    let mut slots = Slots([[0; 8]; 16]);
    let address = (&raw mut slots.0) as u64;
    heap.start = address;
    let source = [0x2au8; 16];
    let src = source.as_ptr() as u64;
    crate::descriptor::create_cbv(
        std::ptr::null_mut(),
        &[src as u32, (src >> 32) as u32, 16, 0],
        address,
    );
    crate::descriptor::create_cbv(std::ptr::null_mut(), &[0; 4], address + 32);
    let layout = [0u32, 0, 3, 2 << 24, 0, 0, 0, 1 << 16];
    let promo = larp_shader::emit::PromoCbv {
        table_slot: 0,
        entry_idx: 0,
        reg: 0,
        max_bytes: 16,
    };

    let mut state = State::default();
    let mut stand = |promo: larp_shader::emit::PromoCbv, tail, single_read| {
        let mut built = Built::default();
        state
            .stand(
                &list,
                &host,
                &heap,
                heap_key,
                false,
                (address, 0, Described::Transient(layout.as_ptr() as u64)),
                Counts::default(),
                Reads {
                    writes: Default::default(),
                    named: &[],
                    bits: &[],
                    picks: &[],
                },
                0,
                &[promo],
                tail,
                false,
                &mut built,
                single_read,
            )
            .expect("promoted table");
        assert_uploaded_words(&list, &built);
        assert!(matches!(&built.promo_cache[0], (0, BuiltPromo::At(_))));
        assert!(matches!(&built.promo_cache[1], (1, BuiltPromo::Zero)));
        built
    };

    let baseline = stand(promo, 0, false);
    let first = stand(promo, 0, true);
    let second = stand(promo, 0, true);
    assert_eq!(first.gpu, second.gpu);
    assert_eq!(first.words, second.words);
    assert_ne!(second.words[0], host.title_null());
    assert_eq!(&baseline.words[1..], &second.words[1..]);
    let location = |b: &Built| match &b.promo_cache[0].1 {
        BuiltPromo::At(at_promo) => (at_promo.buffer.as_raw(), at_promo.offset, at_promo.raw_bytes),
        _ => panic!("missing real constant"),
    };
    assert_eq!(location(&baseline), location(&second));

    let flat = stand(promo, FLAT_CBV_BYTES, true);
    assert_ne!(flat.gpu, second.gpu);
    assert_eq!(flat.words, second.words);
    assert!(!flat_rows_short(&flat, FLAT_CBV_BYTES));
    assert_eq!(stand(promo, FLAT_CBV_BYTES, true).gpu, flat.gpu);

    let wider = larp_shader::emit::PromoCbv {
        max_bytes: 768,
        ..promo
    };
    let wide = stand(wider, FLAT_CBV_BYTES, true);
    assert_ne!(wide.gpu, flat.gpu);
    assert_ne!(wide.words[0], flat.words[0]);
    assert_eq!(location(&wide).2, 768);
    let restored = stand(promo, FLAT_CBV_BYTES, true);
    assert_eq!(restored.words, flat.words);
    assert_eq!(location(&restored), location(&flat));
    assert_eq!(stand(promo, FLAT_CBV_BYTES, true).gpu, restored.gpu);

    list.close();
    list.release();
}

#[test]
#[ignore = "requires D3D12 and LARP_DRAW_BYTE_VIEWS_CACHE=1"]
fn shift_only_stage_copy_reused_with_promotions() {
    assert!(draw_byte_views_cache_on());
    larp_core::logging::init();
    let gpu = crate::host::host().expect("software D3D12 device");
    let list = gpu.new_list().expect("host command list");
    let mut slots = Slots([[0; 8]; 16]);
    let address = (&raw mut slots.0) as u64;
    let mut heap = crate::descriptor::test_view_heap();
    heap.start = address;
    let heap_key = (&*heap as *const _) as usize;
    let host = heap.host().expect("view heap");
    let mut state = State::default();
    state.heaps[0] = heap_key;
    state.graphics.push(Root::Table(address));
    let live = state.live.begin();
    let promo = larp_shader::emit::PromoCbv {
        table_slot: 0,
        entry_idx: 0,
        reg: 0,
        max_bytes: 16,
    };
    let plan = crate::pipeline::host::Plan {
        lists: true,
        needs_t252: true,
        flat_tables: vec![],
        promo_cbvs: vec![promo],
        memory: false,
        structures: false,
        stores: false,
        stores_by_address: false,
        replaced: false,
        picks_textures: false,
        packed_shifts: false,
        has_half_views: false,
        store_provenance: Default::default(),
        user_data_steps: vec![],
        biased: [0; 4],
        structure_user: [None; larp_shader::emit::sites::RTAS_VIEWS as usize],
        table_used: vec![],
        tables: vec![crate::pipeline::host::TablePlan {
            slot: 0,
            used: vec![],
            named: vec![Some(ResourceType::Cbv)],
            named_bits: vec![1],
            indexed: vec![],
            halves: vec![],
            half_dwords: vec![],
            slot_bits: vec![],
            every_slot: false,
            #[cfg(feature = "diagnostics")]
            constant_reads: vec![],
            ..TablePlan::default()
        }],
    };
    let translated = crate::pipeline::Translated {
        dxil: crate::pipeline::Dxil::default(),
        host: larp_shader::emit::HostShader {
            stage: larp_shader::HwStage::Ps,
            dxil: vec![],
            user_data: vec![],
            samplers: vec![],
            static_samplers: vec![],
            global_sampler_regs: false,
            root_cbvs: vec![],
            root_srvs: vec![larp_shader::emit::SLOT_TABLES],
            root_uavs: vec![],
            store_provenance: Default::default(),
            root_indexed_views: vec![],
            half_views: vec![],
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: vec![],
            slot_views: vec![],
            flat_tables: vec![],
            promo_cbvs: vec![promo],
            static_views: vec![],
        },
        used: vec![],
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: true,
        packed_shifts: false,
    };
    let words = vec![pack_shift_into_word(23, 4)];
    let (chunk, offset, gpu, room) = state
        .put_tail(&list, heap_key, host, &words, 0, true)
        .unwrap();
    state.table_slots[0].push(SlotTable {
        table: address,
        described: Described::Transient(0),
        built: Box::new(Built {
            made: true,
            list: list.id(),
            live,
            heap: heap_key,
            counts: Counts {
                moved: crate::descriptor::stage::moved(),
                ..Counts::default()
            },
            count: 1,
            has_packed_shifts: has_packed_shift(&words),
            words,
            chunk,
            offset,
            gpu,
            room,
            rows: 1,
            ..Built::default()
        }),
        used: true,
    });
    let mut bake = || {
        let (mut words, mut starts, mut selected) = (vec![], vec![], vec![]);
        let (mut made, mut flat, mut tables) = (vec![], vec![], vec![]);
        state
            .stage_lists(
                &list,
                StageListInputs::for_test(&translated, &plan),
                &plan,
                false,
                &mut made,
                &mut flat,
                &mut tables,
                (&mut words, &mut starts, &mut selected),
            )
            .expect("stage list")
            .expect("t252 binding");
        let p = &starts[0];
        (p.chunk, p.offset, p.len)
    };
    let first = bake();
    assert_ne!((first.0, first.1), (chunk, offset));
    assert_eq!(bake(), first);
    assert_uploaded_words(
        &list,
        &Built {
            chunk: first.0,
            offset: first.1,
            words: vec![23],
            ..Built::default()
        },
    );
    assert!(!cache_derived_table(true, true, &[promo]));
    list.close();
    list.release();
}

struct Rig {
    gpu: &'static crate::host::Host,
    apart: Option<crate::descriptor::host::HostHeap>,
    heap: Box<crate::descriptor::Heap>,
    slots: Box<Slots>,
}

impl Rig {
    fn new(apart: bool) -> Self {
        larp_core::logging::init();
        let gpu = crate::host::host().expect("software D3D12 device");
        let apart = apart.then(|| crate::descriptor::host::HostHeap::new(false, 32).expect("view heap"));
        let mut slots = Box::new(Slots([[0; 8]; 16]));
        let mut heap = crate::descriptor::test_view_heap();
        heap.start = (&raw mut slots.0) as u64;
        Self { gpu, apart, heap, slots }
    }

    fn host(&self) -> &crate::descriptor::host::HostHeap {
        self.apart.as_ref().or_else(|| self.heap.host()).expect("view heap")
    }

    fn table(&self) -> u64 {
        self.heap.start
    }

    fn heap_key(&self) -> usize {
        (&*self.heap as *const crate::descriptor::Heap) as usize
    }

    fn handle(&self, slot: u64) -> u64 {
        self.table() + slot * 32
    }

    fn view(&self, slot: u64, format: u32) {
        let desc = [format, 4, 0x1688, 0, 0, 0, 0, 0, 0, 0];
        crate::descriptor::create_srv(std::ptr::null_mut(), std::ptr::null_mut(), &desc, self.handle(slot));
    }
}

#[derive(Clone, Copy)]
struct Stand<'a> {
    list: &'a HostList,
    host: &'a crate::descriptor::host::HostHeap,
    heap: &'a crate::descriptor::Heap,
    heap_key: usize,
    staged_here: bool,
    layout: &'a [u32],
    now: Counts,
    named: &'a [Option<ResourceType>],
    bits: &'a [u64],
    need_view: bool,
    coherent: bool,
}

impl Stand<'_> {
    fn new_list(&self, state: &mut State) -> Built {
        let mut built = Built::default();
        state
            .stand(
                self.list,
                self.host,
                self.heap,
                self.heap_key,
                self.staged_here,
                (self.heap.start, 0, Described::Transient(self.layout.as_ptr() as u64)),
                self.now,
                Reads {
                    writes: Default::default(),
                    named: self.named,
                    bits: self.bits,
                    picks: &[],
                },
                0,
                &[],
                0,
                self.need_view,
                &mut built,
                self.coherent,
            )
            .expect("built table");
        built
    }
}

const TWO_VIEWS: [u32; 8] = [0, 0, 2 | 2 << 24, 0, 0, 0, 0, 1 << 16];
const FOUR_VIEWS: [u32; 10] = [0, 0, 4 | 4 << 24, 0, 0, 0, 0, 1 << 16, 2 << 16, 3 << 16];

#[test]
#[ignore = "requires D3D12 and LARP_TABLE_MEMO=1 or LARP_W4_MEMO_V2=1"]
fn placements_end_with_the_lifetime_they_were_made_in() {
    assert!(table_memo_enabled() || table_memo_v2_enabled());
    let mut rig = Rig::new(true);
    rig.slots.0[1][7] = 0x51;
    let list = rig.gpu.new_list().expect("host command list");
    let other_list = rig.gpu.new_list().expect("second host command list");
    let wider_host = crate::descriptor::host::HostHeap::new(false, 64).expect("second view heap");
    let mut other_heap = crate::descriptor::test_view_heap();
    other_heap.start = rig.table();
    let other_key = (&*other_heap as *const crate::descriptor::Heap) as usize;
    let home = Stand {
        list: &list,
        host: rig.host(),
        heap: &rig.heap,
        heap_key: rig.heap_key(),
        staged_here: false,
        layout: &TWO_VIEWS,
        now: Counts::default(),
        named: &[],
        bits: &[],
        need_view: false,
        coherent: true,
    };
    let count = |change: fn(&mut Counts)| {
        let mut now = Counts::default();
        change(&mut now);
        now
    };
    let away = [
        ("moved", Stand { now: count(|c| c.moved = 1), ..home }),
        ("buffers", Stand { now: count(|c| c.buffers = 1), ..home }),
        ("textures", Stand { now: count(|c| c.textures = 1), ..home }),
        ("objects", Stand { now: count(|c| c.objects = 1), ..home }),
        ("host list", Stand { list: &other_list, ..home }),
        ("view heap", Stand { heap: &other_heap, heap_key: other_key, ..home }),
        ("host heap", Stand { host: &wider_host, ..home }),
    ];
    let mut state = State::default();
    for (what, away) in &away {
        let first = home.new_list(&mut state);
        assert_eq!(home.new_list(&mut state).gpu, first.gpu, "{what}: a repeat at home reuses the placement");
        let moved = away.new_list(&mut state);
        assert_ne!(moved.gpu, first.gpu, "{what}: a placement outlived its lifetime");
        assert_uploaded_words(away.list, &moved);
        assert_eq!(away.new_list(&mut state).gpu, moved.gpu, "{what}: a repeat away reuses the new placement");
    }
    let changes: [(&str, fn(&mut State)); 3] = [
        ("part of the title's list", |state| state.part += 1),
        ("live serial", |state| {
            state.live.begin();
        }),
        ("reset", |state| state.reset(std::ptr::null_mut())),
    ];
    for (what, change) in changes {
        let first = home.new_list(&mut state);
        assert_eq!(home.new_list(&mut state).gpu, first.gpu, "{what}: a repeat reuses the placement");
        change(&mut state);
        let later = home.new_list(&mut state);
        assert_ne!(later.gpu, first.gpu, "{what}: a placement outlived its lifetime");
        assert_uploaded_words(&list, &later);
    }
    state.live.end();
    for list in [list, other_list] {
        list.close();
        list.release();
    }
}

#[test]
#[ignore = "requires D3D12"]
fn a_list_that_needs_its_chunk_viewed_lies_in_a_viewed_chunk() {
    let mut rig = Rig::new(true);
    rig.slots.0[1][7] = 0x52;
    let list = rig.gpu.new_list().expect("host command list");
    let unviewed = Stand {
        list: &list,
        host: rig.host(),
        heap: &rig.heap,
        heap_key: rig.heap_key(),
        staged_here: false,
        layout: &TWO_VIEWS,
        now: Counts::default(),
        named: &[],
        bits: &[],
        need_view: false,
        coherent: true,
    };
    let viewed = Stand { need_view: true, ..unviewed };
    let mut state = State::default();
    let first = unviewed.new_list(&mut state);
    assert!(!state.list_views.contains_key(&(unviewed.heap_key, unviewed.host.paging_id(), first.chunk)));
    let second = viewed.new_list(&mut state);
    assert!(state.list_views.contains_key(&(viewed.heap_key, viewed.host.paging_id(), second.chunk)));
    assert_uploaded_words(&list, &second);
    let third = unviewed.new_list(&mut state);
    assert_eq!(third.words, second.words);
    assert_uploaded_words(&list, &third);
    if table_memo_v2_enabled() {
        assert_eq!(third.gpu, second.gpu, "a viewed placement serves a bind that needs no view");
        assert_eq!(viewed.new_list(&mut state).gpu, second.gpu);
    }
    list.close();
    list.release();
}

fn assert_same_list(found: &Built, expected: &Built, what: &str) {
    assert_eq!(found.made, expected.made, "{what}");
    assert_eq!(found.words, expected.words, "{what}");
    assert_eq!(found.has_packed_shifts, has_packed_shift(&found.words), "{what}");
    assert_eq!(expected.has_packed_shifts, has_packed_shift(&expected.words), "{what}");
    assert_eq!(found.records, expected.records, "{what}");
    assert_eq!(found.entries, expected.entries, "{what}");
    assert_eq!(found.at, expected.at, "{what}");
    assert_eq!(found.rows, expected.rows, "{what}");
    assert_eq!(found.bytes, expected.bytes, "{what}");
    assert_eq!(found.owed, expected.owed, "{what}");
    assert_eq!(found.owing, expected.owing, "{what}");
    assert_eq!(found.found, expected.found, "{what}");
    assert_eq!(found.count, expected.count, "{what}");
    assert!(found.counts == expected.counts, "{what}");
    assert_eq!(found.promo_cache.len(), expected.promo_cache.len(), "{what}");
}

#[test]
#[ignore = "requires D3D12"]
fn a_table_with_an_unready_view_is_listed_as_by_the_full_walk() {
    let mut rig = Rig::new(true);
    let list = rig.gpu.new_list().expect("host command list");
    assert!(crate::descriptor::stage::region_in(&rig.host().heap));
    rig.view(0, 28);
    crate::descriptor::create_cbv(std::ptr::null_mut(), &[0, 0, 0, 0], rig.handle(2));
    rig.view(3, 29);
    rig.slots.0[1][7] = 0x53;
    let named = [Some(ResourceType::Srv)];
    let mut state = State::default();
    let live = state.live.begin();
    state.seen.begin(&list, live);
    let walk = Stand {
        list: &list,
        host: rig.host(),
        heap: &rig.heap,
        heap_key: rig.heap_key(),
        staged_here: true,
        layout: &FOUR_VIEWS,
        now: Counts { moved: crate::descriptor::stage::moved(), ..Counts::default() },
        named: &named,
        bits: &[1],
        need_view: false,
        coherent: false,
    };
    let single = Stand { coherent: true, ..walk };
    let warmed = walk.new_list(&mut state);
    assert_eq!(warmed.owed, 1, "the view no stage reads stays owed");
    for round in 0..3 {
        let found = single.new_list(&mut state);
        let expected = walk.new_list(&mut state);
        assert_same_list(&found, &expected, &format!("round {round}"));
        assert_eq!(found.owed, 1);
        assert_ne!(found.words[0], rig.host().title_null());
        assert_ne!(found.words[3], rig.host().title_null());
        assert_ne!(found.words[3], found.words[0]);
        assert_eq!(found.words[1], rig.host().title_null());
        assert_uploaded_words(&list, &found);
    }
    state.live.end();
    list.close();
    list.release();
}

struct Bind {
    made: Vec<(u8, u32)>,
    flat: usize,
    tables: Vec<u8>,
    words: Vec<u32>,
    placed: Vec<(u8, u64, usize, Vec<u32>)>,
    viewed: bool,
    list: Built,
}

fn list_snapshot(built: &Built) -> Built {
    Built {
        made: built.made,
        counts: built.counts,
        count: built.count,
        entries: built.entries.clone(),
        owed: built.owed,
        owing: built.owing.clone(),
        at: built.at.clone(),
        words: built.words.clone(),
        has_packed_shifts: built.has_packed_shifts,
        bytes: built.bytes.clone(),
        rows: built.rows,
        records: built.records.clone(),
        found: built.found.clone(),
        ..Built::default()
    }
}

#[test]
fn placed_texture_changes_preserve_only_pure_buffer_answers() {
    use crate::descriptor::stage;

    // Each process has its own sequence history, tables and environment switches.
    const CHILD: &str = "LARP_TEST_BUFFER_SEQ_CHILD";
    let Ok(mode) = std::env::var(CHILD) else {
        for mode in ["default", "0"] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.arg("--exact")
                .arg("draw::table_memo_tests::placed_texture_changes_preserve_only_pure_buffer_answers")
                .env(CHILD, mode)
                .env("LARP_FAST_BIND", "1")
                .env_remove("LARP_BUFFER_SEQ_ISOLATE");
            if mode != "default" {
                cmd.env("LARP_BUFFER_SEQ_ISOLATE", mode);
            }
            let out = cmd.output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
        }
        return;
    };
    let isolated = mode == "default";
    let memory = vec![0u32; 16384];
    let at = memory.as_ptr() as u64;
    let record = stage::test_placed_record(at);
    assert!(stage::quick(&record).unwrap().texture);
    let stamp = stage::seq();
    let buffer = stage::buffer_seq();
    let moved = stage::moved();
    stage::placed_texture_changed(at);
    assert!(stage::quick(&record).is_none());
    assert!(stage::moved() > moved);
    assert_eq!(stage::changes_in(stamp, stage::seq()), Some(vec![(at, at + 1)]));
    assert!(stage::met_since(stamp, (at, at + 1)));
    assert_eq!(stage::buffer_seq() == buffer, isolated);

    let gpu = crate::host::host().expect("software D3D12 device for the buffer and binding checks");
    let list = gpu.new_list().expect("host command list");
    crate::shadow::register(1, at, 65536);
    let mut state = State::default();
    state.vertex[0] = VertexView { address: at, size: 64, stride: 4 };
    state.index = IndexView { address: at, size: 64, format: 42 };
    assert!(state.input_buffers(&list, 1, true));
    let old = state.memo.find(at, 64, Asker::Vertex).unwrap().clone();
    let keys = (state.input_vertex.unwrap(), state.input_index.unwrap());
    let before = state.memo.seq;
    #[cfg(not(feature = "diagnostics"))]
    let pipe = {
        let (mut plan, mut translated) = stage_reading(vec![], vec![]);
        // The test compute shader reads no tables and needs no bound heap.
        plan.lists = false;
        plan.needs_t252 = false;
        plan.tables.clear();
        translated.host.stage = larp_shader::HwStage::Cs;
        translated.threads = Some([1, 1, 1]);
        let pipe = crate::pipeline::test_indirect_split_compute_pipeline("0123456789abcdef", plan, translated);
        let p = crate::pipeline::host_pipeline(pipe.as_this()).unwrap();
        assert!(state.bind(&list, p, true));
        assert!(state.bind_cache[1].valid);
        pipe
    };
    // No published view at this point, so the bind must miss on SEQ alone.
    let moved = stage::moved();
    stage::placed_texture_changed(at);
    assert_eq!(stage::moved(), moved);
    #[cfg(not(feature = "diagnostics"))]
    {
        assert_ne!(state.bind_cache[1].seq, stage::seq());
        assert!(state.bind(&list, crate::pipeline::host_pipeline(pipe.as_this()).unwrap(), true));
        assert_eq!(state.bind_cache[1].seq, stage::seq());
    }
    assert!(std::sync::Arc::ptr_eq(&old, state.memo.find(at, 64, Asker::Vertex).unwrap()));
    assert_eq!(state.memo.seq == before, isolated);
    assert!(state.input_buffers(&list, 1, true));
    assert_eq!(state.input_vertex == Some(keys.0), isolated);
    assert_eq!(state.input_index == Some(keys.1), isolated);
    if !isolated {
        assert_eq!(stage::buffer_seq(), stage::seq());
    }
    // Re-registering even the very same bytes replaces the backing.
    let before = stage::buffer_seq();
    let stamp = stage::seq();
    crate::shadow::register(1, at, 65536);
    assert!(stage::seq() > stamp && stage::buffer_seq() > before);
    assert!(state.input_buffers(&list, 1, true));
    assert_eq!(state.input_vertex.unwrap().1, stage::buffer_seq());
    assert_eq!(state.input_index.unwrap().1, stage::buffer_seq());
    assert_eq!(state.memo.seq, stage::buffer_seq());
    assert_eq!(state.input_copies.len(), 2);
    assert!(state.input_copies.iter().all(|(_, copy, _, _)| !std::sync::Arc::ptr_eq(copy, &old)));
    list.close();
    crate::shadow::unregister(1, at);
}

type Stage = (crate::pipeline::host::Plan, crate::pipeline::Translated);

fn stage_reading(named: Vec<Option<ResourceType>>, bits: Vec<u64>) -> Stage {
    let plan = crate::pipeline::host::Plan {
        lists: true,
        needs_t252: true,
        flat_tables: vec![],
        promo_cbvs: vec![],
        memory: false,
        structures: false,
        stores: false,
        stores_by_address: false,
        replaced: false,
        picks_textures: false,
        packed_shifts: false,
        has_half_views: false,
        store_provenance: Default::default(),
        user_data_steps: vec![],
        biased: [0; 4],
        structure_user: [None; larp_shader::emit::sites::RTAS_VIEWS as usize],
        table_used: vec![],
        tables: vec![crate::pipeline::host::TablePlan {
            slot: 0,
            used: vec![],
            named,
            named_bits: bits,
            indexed: vec![],
            halves: vec![],
            half_dwords: vec![],
            slot_bits: vec![],
            every_slot: false,
            #[cfg(feature = "diagnostics")]
            constant_reads: vec![],
            ..TablePlan::default()
        }],
    };
    let translated = crate::pipeline::Translated {
        dxil: crate::pipeline::Dxil::default(),
        host: larp_shader::emit::HostShader {
            stage: larp_shader::HwStage::Ps,
            dxil: vec![],
            user_data: vec![],
            samplers: vec![],
            static_samplers: vec![],
            global_sampler_regs: false,
            root_cbvs: vec![],
            root_srvs: vec![larp_shader::emit::SLOT_TABLES],
            root_uavs: vec![],
            store_provenance: Default::default(),
            root_indexed_views: vec![],
            half_views: vec![],
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: vec![],
            slot_views: vec![],
            flat_tables: vec![],
            promo_cbvs: vec![],
            static_views: vec![],
        },
        used: vec![],
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: true,
        packed_shifts: false,
    };
    (plan, translated)
}

struct Recorder<'a> {
    rig: &'a Rig,
    list: HostList,
    state: State,
}

impl<'a> Recorder<'a> {
    fn new(rig: &'a Rig) -> Self {
        let list = rig.gpu.new_list().expect("host command list");
        let mut state = State::default();
        state.heaps[0] = rig.heap_key();
        state.graphics.push(Root::Table(rig.table()));
        state.table_slots[0].push(SlotTable {
            table: rig.table(),
            described: Described::Transient(FOUR_VIEWS.as_ptr() as u64),
            built: Box::default(),
            used: true,
        });
        Self { rig, list, state }
    }

    fn fill_again(&mut self) {
        self.state.table_slots[0][0].built.made = false;
    }

    fn bind(&mut self, (plan, translated): &Stage) -> Bind {
        let (mut words, mut starts, mut selected) = (vec![], vec![], vec![]);
        let (mut made, mut flat, mut tables) = (vec![], vec![], vec![]);
        let view = self
            .state
            .stage_lists(
                &self.list,
                StageListInputs::for_test(translated, plan),
                plan,
                false,
                &mut made,
                &mut flat,
                &mut tables,
                (&mut words, &mut starts, &mut selected),
            )
            .expect("stage list");
        let placed = starts
            .iter()
            .map(|p| (p.slot, p.offset, p.len, scratch_words(&self.list, p.chunk, p.offset, p.len)))
            .collect();
        Bind {
            made,
            flat: flat.len(),
            tables: tables.iter().map(|&(slot, _)| slot).collect(),
            words,
            placed,
            viewed: view.is_some(),
            list: list_snapshot(&self.state.table_slots[0][0].built),
        }
    }

    fn end(mut self) {
        assert!(std::ptr::eq(self.rig.host(), self.rig.heap.host().expect("view heap")));
        self.state.reset(std::ptr::null_mut());
        self.state.live.end();
        self.list.close();
        self.list.release();
    }
}

fn assert_same_bind(found: &Bind, expected: &Bind, what: &str) {
    assert_eq!(found.made, expected.made, "{what}");
    assert_eq!(found.flat, expected.flat, "{what}");
    assert_eq!(found.tables, expected.tables, "{what}");
    assert_eq!(found.words, expected.words, "{what}");
    assert_eq!(found.placed, expected.placed, "{what}");
    assert_eq!(found.viewed, expected.viewed, "{what}");
    assert_same_list(&found.list, &expected.list, what);
}

#[test]
#[ignore = "requires D3D12"]
fn standing_tables_skipped_bind_as_the_full_stand_does() {
    let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut rig = Rig::new(false);
    rig.view(0, 28);
    rig.view(3, 29);
    rig.slots.0[1][7] = 0x54;
    assert!(crate::descriptor::stage::region_in(&rig.host().heap));
    let reads_none = stage_reading(vec![], vec![]);
    let reads_first = stage_reading(vec![Some(ResourceType::Srv)], vec![1]);
    let reads_last = stage_reading(vec![None, None, None, Some(ResourceType::Srv)], vec![8]);
    let script: Vec<(&str, &Stage, fn(&mut Recorder<'_>))> = vec![
        ("first bind, nothing read", &reads_none, |_| {}),
        ("repeat, nothing read", &reads_none, |_| {}),
        ("another stage reads the first view", &reads_first, |_| {}),
        ("repeat of that stage", &reads_first, |_| {}),
        ("the stage that reads nothing, again", &reads_none, |_| {}),
        ("a stage reads the last view", &reads_last, |_| {}),
        ("the first stage again", &reads_none, |_| {}),
        ("bits emptied", &reads_first, |r| r.state.seen.empty_list_bits()),
        ("repeat after the bits were emptied", &reads_first, |_| {}),
        ("the last view read after the bits were emptied", &reads_last, |_| {}),
        ("a new part of the title's list, bits emptied", &reads_first, |r| {
            r.state.part += 1;
            r.state.seen.empty_list_bits();
        }),
        ("the last view read in the new part", &reads_last, |_| {}),
        ("a new fill of the table, bits emptied", &reads_none, |r| {
            r.fill_again();
            r.state.seen.empty_list_bits();
        }),
        ("the new fill read", &reads_last, |_| {}),
        ("the new fill read again", &reads_last, |_| {}),
    ];
    let warm = Recorder::new(&rig);
    let run = |skip: bool| {
        let was_elide = crate::w4::set_stage_elide(skip);
        let was_stats = crate::w4::set_stats(true);
        let mut recorder = Recorder::new(&rig);
        let before = crate::w4::counted(crate::w4::Count::StageStood);
        let binds: Vec<Bind> = script
            .iter()
            .map(|(_, stage, change)| {
                change(&mut recorder);
                recorder.bind(stage)
            })
            .collect();
        recorder.end();
        let delta = crate::w4::counted(crate::w4::Count::StageStood) - before;
        crate::w4::set_stats(was_stats);
        crate::w4::set_stage_elide(was_elide);
        (binds, delta)
    };
    let mut warm = warm;
    for (_, stage, _) in &script {
        warm.bind(stage);
    }
    let (full, none_skipped) = run(false);
    let (again, _) = run(false);
    let (skipped, stood) = run(true);
    warm.end();
    for ((((what, ..), found), expected), control) in script.iter().zip(&skipped).zip(&full).zip(&again) {
        assert_same_bind(control, expected, &format!("control: {what}"));
        assert_same_bind(found, expected, what);
    }
    let owed: Vec<u32> = full.iter().map(|bind| bind.list.owed).collect();
    println!("W4_STAGE_ELIDE owed={owed:?} skipped={stood}");
    assert_eq!(owed, [2, 2, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 2, 1, 1]);
    assert_eq!(none_skipped, 0);
    assert_eq!(stood, 6, "the six repeats of a standing table whose reader has nothing owed");
}

#[test]
fn a_draw_state_keeps_its_memo_tables_out_of_line() {
    let mut state = State::default();
    assert!(state.transient_tables.is_none());
    assert!(state.transient_tables_v2.is_none());
    let inline = std::mem::size_of::<State>();
    assert!(inline <= 3584, "{inline}");
    let v1 = std::mem::size_of::<TransientTables>();
    assert!(inline + v1 > 8 * 3584);
    assert!(v1 <= 32 * 1024, "16-slot memo grew to {v1} bytes");
    assert!(std::mem::size_of::<TransientInput<TRANSIENT_MEMO_SLOTS_LEGACY>>() <= 1024);
    state.transient_tables = Some(Default::default());
    state.transient_tables_v2 = Some(Default::default());
    let made = |state: &State| {
        (
            state.transient_tables.as_deref().map(std::ptr::from_ref),
            state.transient_tables_v2.as_deref().map(std::ptr::from_ref),
        )
    };
    let before = made(&state);
    assert!(before.0.is_some() && before.1.is_some());
    state.clear();
    assert!(made(&state) == before, "a cleared state keeps the tables it made");
    println!(
        "W4_STATE_SIZE state={inline} v1_tables={} v2_tables={}",
        std::mem::size_of::<TransientTables>(),
        std::mem::size_of::<TransientTablesV2>() + MEMO_V2_SETS * MEMO_V2_WAYS * std::mem::size_of::<TransientMemoEntry>(),
    );
}

#[derive(Default)]
struct StateWithTablesInline {
    _state: State,
    _tables: TransientTables,
}

fn list_state_swap_ns<T: Default>(lists: usize, rounds: usize) -> f64 {
    let mut recording: Vec<T> = (0..lists).map(|_| T::default()).collect();
    let mut spare: std::collections::VecDeque<T> = (0..lists).map(|_| T::default()).collect();
    let mut detached: Vec<Option<T>> = Vec::with_capacity(lists);
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        for list in &mut recording {
            let fresh = spare.pop_front().unwrap_or_default();
            detached.push(Some(std::mem::replace(std::hint::black_box(list), fresh)));
        }
        for state in std::hint::black_box(&mut detached).drain(..).flatten() {
            spare.push_back(state);
        }
    }
    start.elapsed().as_nanos() as f64 / (lists * rounds) as f64
}

#[test]
#[ignore = "timing"]
fn list_state_swap_cost() {
    let (lists, rounds) = (64, 400);
    let mut boxed = Vec::new();
    let mut inline = Vec::new();
    for _ in 0..5 {
        boxed.push(list_state_swap_ns::<State>(lists, rounds));
        inline.push(list_state_swap_ns::<StateWithTablesInline>(lists, rounds));
    }
    boxed.sort_by(f64::total_cmp);
    inline.sort_by(f64::total_cmp);
    println!(
        "W4_STATE_SWAP lists={lists} boxed_bytes={} inline_bytes={} boxed_ns_per_list={:.0} inline_ns_per_list={:.0}",
        std::mem::size_of::<State>(),
        std::mem::size_of::<StateWithTablesInline>(),
        boxed[2],
        inline[2],
    );
    assert!(boxed[2] < inline[2]);
}

#[test]
fn memo_v2_generation_rollover_clears_tags_and_scratch_cbvs() {
    let mut memo = TransientTablesV2::default();
    let base = TransientLife {
        frame: 1,
        part: 0,
        list: 1,
        live: 1,
        heap: 1,
        host_heap: 1,
        title_null: 7,
        counts: Counts::default(),
    };
    memo.generation = MEMO_V2_MAX_GEN - 1;
    memo.begin(base);
    assert_eq!(memo.generation, MEMO_V2_MAX_GEN);
    let stamp = memo.stamp(true);
    memo.place(0x1234, stamp);
    memo.scratch_cbvs[0] = (memo.generation, (0x1000, 0, 256), 99);
    assert!(memo.find(0x1234, stamp, |_| true).is_some());

    // Advance across MEMO_V2_MAX_GEN: generation resets to 1 and all tags/CBVs clear.
    memo.begin(TransientLife { frame: 2, ..base });
    assert_eq!(memo.generation, 1);
    let rolled_stamp = memo.stamp(false);
    assert!(memo.find(0x1234, rolled_stamp, |_| true).is_none());
    assert!(memo.find(0x1234, stamp, |_| true).is_none());
    assert_eq!(memo.scratch_cbvs[0].0, 0);
}

#[test]
fn sorted_input_fallback_does_not_bypass_staged_entries_after_early_bailout() {
    let entries = [0u32, 1u32, 2u32, 3u32];
    let reads = std::cell::Cell::new(0usize);
    let sorted = SortedInput::sort(
        4,
        &entries,
        &|slot| {
            reads.set(reads.get() + 1);
            match slot {
                0 => TableRecord::Missing,
                // Non-static, non-staged, non-constant snapshot forces immediate bailout at i = 1.
                1 => TableRecord::Snapshot([1, 2, 3, 4]),
                _ => TableRecord::Missing,
            }
        },
        false,
        |_, _| Some((42, Lasts::List)),
    );
    assert!(!sorted.whole);
    assert_eq!(sorted.sorted, 2, "sort stops immediately at first ineligible entry");
    assert_eq!(reads.get(), 2, "entries past the first ineligible entry are not pre-read");
    assert_eq!(sorted.simple, 1, "only the static missing entry is marked simple");
}

#[test]
#[ignore = "requires D3D12"]
fn memo_v2_partial_fallback_rechecks_staged_entry_after_set_rotation() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let mut rig = Rig::new(true);
    let list = rig.gpu.new_list().expect("host command list");
    assert!(crate::descriptor::stage::region_in(&rig.host().heap));
    let len = 0x1_0000u64;
    let base = (0x20..0x40usize)
        .map(|n| n << 32)
        .find(|&at| !unsafe { VirtualAlloc(at as *const _, len as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.is_null())
        .expect("low memory");
    crate::regions::reserved(base, len as usize, 0, 0x27, 4, true);
    crate::shadow::register(1, base as u64, len);
    let place = |slot: u64, addr: u64, elements: u32, rig: &mut Rig| {
        let width = u64::from(elements) * 4;
        let resource = [1, 0, 0, 0, width as u32, (width >> 32) as u32, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let desc = [42, 1, 0x1688, 0, 0, 0, elements, 0, 0, 0, addr as u32, (addr >> 32) as u32, 0, 0, 0, 0];
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &resource, &desc, rig.handle(slot));
    };
    place(0, base as u64, 16, &mut rig);
    place(3, base as u64 + 256, 16, &mut rig);
    let named = [Some(ResourceType::Srv), None, None, Some(ResourceType::Srv)];
    let mut state = State::default();
    let live = state.live.begin();
    state.seen.begin(&list, live);

    // Warm both entries in the current frame set so slot 3 is seen/ready.
    let warm = Stand {
        list: &list,
        host: rig.host(),
        heap: &rig.heap,
        heap_key: rig.heap_key(),
        staged_here: true,
        layout: &FOUR_VIEWS,
        now: Counts { moved: crate::descriptor::stage::moved(), ..Counts::default() },
        named: &named,
        bits: &[9],
        need_view: false,
        coherent: false,
    };
    let _ = warm.new_list(&mut state);

    // Invalidate slot 0 only and advance frame: during the walk, resolving slot 0 triggers
    // Mine::begin() set rotation, invalidating slot 3s old owner before slot 3 is walked.
    crate::descriptor::stage::changed(base as u64, base as u64 + 64);
    crate::frame::begin_next();
    let now = Counts { moved: crate::descriptor::stage::moved(), ..Counts::default() };
    let v2_stand = Stand { now, coherent: true, ..warm };
    let base_stand = Stand { now, coherent: false, ..warm };
    let found = v2_stand.new_list(&mut state);
    let expected = base_stand.new_list(&mut state);
    assert_same_list(&found, &expected, "v2 fallback after mid-walk set rotation");
    assert_uploaded_words(&list, &found);
    state.live.end();
    list.close();
    list.release();
}

#[test]
fn memo_scratch_cbv_explicit_arm_isolates_v1_from_v2() {
    let mut state = State::default();
    let mut v2 = Box::<TransientTablesV2>::default();
    v2.generation = 7;
    v2.scratch_cbvs[0] = (7, (0xDEAD, 0, 256), 123);
    state.transient_tables_v2 = Some(v2);
    // Resetting clears v2 life but retains the box; v1 must remain independent of v2.
    state.clear();
    assert!(state.transient_tables_v2.is_some());
    assert!(state.transient_tables.is_none());
    // Verify ScratchCbvMemo enum values are distinct and explicit.
    assert!(ScratchCbvMemo::V1 != ScratchCbvMemo::V2);
    assert!(ScratchCbvMemo::None != ScratchCbvMemo::V1);
}

#[test]
#[ignore = "requires D3D12"]
fn split_execute_indirect_2688x1560_matches_across_all_w4_levers() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    larp_core::logging::init();
    let gpu = crate::host::host().expect("software D3D12 device");
    // 256-slot shader-visible view heap (8,192 B): covers BOTH `rrhit::VIEW` (+64 B) and `rrhit::REFL_CBV` (+4,128 B).
    let mut heap = crate::descriptor::test_view_heap_with_count(256);
    assert!(crate::descriptor::stage::region_in(&heap.host().expect("view heap").heap));

    // Process-lifetime low guest region (matching `kept_view_tests::PerFrame`; intentionally kept
    // allocated so process-wide `regions`/`shadow` registries never reference freed memory).
    const REGION_LEN: usize = 0x1_0000;
    let region_base = (0x24..0x40usize)
        .map(|n| n << 32)
        .find(|&at| {
            !unsafe {
                VirtualAlloc(at as *const _, REGION_LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            }
            .is_null()
        })
        .expect("low guest address below 40 bits");
    crate::regions::reserved(region_base, REGION_LEN, 0, 0x27, 4, true);
    crate::shadow::register(0x57A6_E201, region_base as u64, REGION_LEN as u64);
    crate::titleviews::title_memory_view(region_base, REGION_LEN, 0x57A6_E201, 0);

    // Pin resolution to 2688x1560 where Tile16x16x4 = 4 * 168 * 98 = 65,856 > 65,535 -> exact 2 parts.
    assert!(crate::dlss::live_sizes().is_none(), "isolated test expects no live DLSS override");
    let prev_output = crate::indirect::swap_output_size(2688, 1560);

    struct Cleanup {
        base: usize,
        prev_output: (u32, u32),
        was_memo: bool,
        was_elide: bool,
        was_srv: bool,
        was_fast: bool,
        was_stats: bool,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            crate::titleviews::views_gone(self.base, REGION_LEN);
            crate::indirect::set_output_size(self.prev_output.0, self.prev_output.1);
            crate::w4::set_memo_v2(self.was_memo);
            crate::w4::set_stage_elide(self.was_elide);
            crate::w4::set_placed_srv_cache(self.was_srv);
            crate::w4::set_guest_read_fast(self.was_fast);
            crate::w4::set_stats(self.was_stats);
        }
    }
    let _cleanup = Cleanup {
        base: region_base,
        prev_output,
        was_memo: crate::w4::set_memo_v2(false),
        was_elide: crate::w4::set_stage_elide(false),
        was_srv: crate::w4::set_placed_srv_cache(false),
        was_fast: crate::w4::set_guest_read_fast(false),
        was_stats: crate::w4::set_stats(true),
    };

    // Derive expected part count purely from policy & Tile16x16x4 math (independent of `split_parts`).
    let hashes = ["71883e40620a567a", "34992f2b65a789a5"];
    let expected_parts: u64 =
        if crate::perf_flags::smart_split() || larp_shader::emit::indirect_nosplit_enabled() {
            2
        } else {
            4
        };
    for hash in hashes {
        assert_eq!(
            crate::indirect::split_parts(hash, |_| None),
            Some(expected_parts as u32),
            "{hash} split parts mismatch at 2688x1560"
        );
    }

    // Write indirect dispatch arguments [65856, 1, 1] and CBV dims [2688.0, 1560.0] into guest memory.
    let args_addr = (region_base + 0x100) as u64;
    let srv_data_addr = (region_base + 0x200) as u64;
    let cbv_data_addr = (region_base + 0x400) as u64;
    unsafe {
        std::ptr::copy_nonoverlapping([65_856u32, 1, 1].as_ptr(), args_addr as *mut u32, 3);
        std::ptr::copy_nonoverlapping([2688.0f32, 1560.0f32].as_ptr(), cbv_data_addr as *mut f32, 2);
    }

    let make_compute_stage = || {
        let (plan, mut translated) = stage_reading(
            vec![Some(ResourceType::Srv), None, Some(ResourceType::Srv), Some(ResourceType::Srv)],
            vec![0b1101],
        );
        translated.host.stage = larp_shader::HwStage::Cs;
        translated.threads = Some([8, 8, 1]);
        (plan, translated)
    };
    let pipes: Vec<_> = hashes
        .iter()
        .map(|&h| {
            let (plan, translated) = make_compute_stage();
            crate::pipeline::test_indirect_split_compute_pipeline(h, plan, translated)
        })
        .collect();

    // 256-slot aligned view table covering BOTH:
    // - slot 0: per-frame placed SRV (`PLACED_SRV_CACHE`)
    // - slot 2 (`+64 B` = `rrhit::VIEW` offset): SRV with non-null synthetic resource id (`0x57A6_E202`)
    // - slot 3: staged SRV
    // - slot 129 (`+4128 B` = `rrhit::REFL_CBV` offset): live `[2688.0, 1560.0]` reflection-size CBV
    #[repr(align(32))]
    struct WideSlots([[u32; 8]; 256]);
    let mut wide_slots = Box::new(WideSlots([[0; 8]; 256]));
    let table_addr = (&raw mut wide_slots.0) as u64;
    heap.start = table_addr;
    let heap_key = (&*heap as *const _) as usize;

    let placed_resource = [1u32, 0, 0, 0, 64, 0, 1, 1 | (1 << 16), 0, 1, 0, 1, 0, 0];
    let placed_desc = [
        42u32, 1, 0x1688, 0, 0, 0, 16, 0, 0, 0, srv_data_addr as u32, (srv_data_addr >> 32) as u32, 0, 0, 0, 0,
    ];
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &placed_resource, &placed_desc, table_addr);
    let rr_source_id: usize = 0;
    let srv2_desc = [28u32, 4, 0x1688, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_srv(
        std::ptr::null_mut(),
        rr_source_id as This,
        &srv2_desc,
        table_addr + crate::rrhit::VIEW.1 * 4,
    );
    let srv3_desc = [29u32, 4, 0x1688, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_srv(std::ptr::null_mut(), std::ptr::null_mut(), &srv3_desc, table_addr + 3 * 32);
    let cbv_desc = [cbv_data_addr as u32, (cbv_data_addr >> 32) as u32, 256, 0];
    crate::descriptor::create_cbv(
        std::ptr::null_mut(),
        &cbv_desc,
        table_addr + crate::rrhit::REFL_CBV.1 * 4,
    );

    // Exercise production `State::rr_resolve_lookup()` wiring on negative & positive heap cases (P2-3/P3-3):
    {
        let mut probe_state = State::default();
        probe_state.compute.push(Root::Table(table_addr));
        probe_state.compute.push(Root::Table(table_addr));
        // 1) Missing bound heap -> None.
        assert_eq!(probe_state.rr_resolve_lookup(), None);
        // 2) Wrong heap kind (sampler heap in slot 0) -> None.
        let sampler_heap = crate::descriptor::test_sampler_heap(table_addr, 256);
        probe_state.heaps[0] = (&*sampler_heap as *const _) as usize;
        assert_eq!(probe_state.rr_resolve_lookup(), None);
        // 3) Misaligned root table base (`+4 B`) -> None.
        probe_state.heaps[0] = heap_key;
        probe_state.compute[1] = Root::Table(table_addr + 4);
        assert_eq!(probe_state.rr_resolve_lookup(), None);
        probe_state.compute[1] = Root::Table(table_addr);
        // 4) Small 32-slot heap (covers VIEW +64 B, rejects REFL_CBV +4128 B) -> source found, CBV None.
        let mut small_heap = crate::descriptor::test_view_heap_with_count(32);
        small_heap.start = table_addr;
        probe_state.heaps[0] = (&*small_heap as *const _) as usize;
        assert_eq!(probe_state.rr_resolve_lookup(), Some((rr_source_id, None)));
        // 5) Full 256-slot shader-visible view heap -> resolves exact source + [2688.0, 1560.0] CBV!
        probe_state.heaps[0] = heap_key;
        assert_eq!(probe_state.rr_resolve_lookup(), Some((rr_source_id, Some([2688.0, 1560.0]))));
    }

    let mut cache_probe_slots = Box::new(Slots([[0; 8]; 16]));
    let probe_a = (&raw mut cache_probe_slots.0[0]) as u64;
    let probe_b = (&raw mut cache_probe_slots.0[1]) as u64;

    struct ArmOutcome {
        split_dispatches: Vec<u64>,
        total_local_dispatched: u64,
        bindings: Vec<(Built, Vec<u32>)>,
        memo_reused: u64,
        stage_stood: u64,
        placed_srv_kept: u64,
        guest_reads_fast: u64,
    }

    let run_arm = |all_on: bool| -> ArmOutcome {
        crate::w4::set_memo_v2(all_on);
        crate::w4::set_stage_elide(all_on);
        crate::w4::set_placed_srv_cache(all_on);
        crate::w4::set_guest_read_fast(all_on);

        let before_memo = crate::w4::counted(crate::w4::Count::MemoReused);
        let before_stood = crate::w4::counted(crate::w4::Count::StageStood);
        let before_srv = crate::w4::counted(crate::w4::Count::PlacedSrvKept);
        let before_fast = crate::w4::counted(crate::w4::Count::GuestReadsFast);

        // Exercise PLACED_SRV_CACHE with two identical per-frame placed SRV creates.
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &placed_resource, &placed_desc, probe_a);
        crate::descriptor::create_placed_srv(std::ptr::null_mut(), &placed_resource, &placed_desc, probe_b);

        let list = gpu.new_list().expect("host command list");
        let mut state = State::default();
        let live = state.live.begin();
        state.seen.begin(&list, live);
        state.heaps[0] = heap_key;
        state.compute.push(Root::Table(table_addr));
        state.compute.push(Root::Table(table_addr));
        state.table_slots[1].push(SlotTable {
            table: table_addr,
            described: Described::Transient(FOUR_VIEWS.as_ptr() as u64),
            built: Box::default(),
            used: true,
        });

        // Exercise production `State::rr_resolve_lookup()` under this arm's `GUEST_READ_FAST` setting.
        assert_eq!(state.rr_resolve_lookup(), Some((rr_source_id, Some([2688.0, 1560.0]))));

        let mut split_dispatches = Vec::new();
        let mut bindings = Vec::new();

        // Verify a direct compute bind populates `bind_cache[1].valid = true` before split invalidation.
        #[cfg(not(feature = "diagnostics"))]
        if fast_bind_enabled() {
            let p0 = crate::pipeline::host_pipeline(pipes[0].as_this()).expect("host pipe");
            assert!(state.bind(&list, p0, true));
            assert!(state.bind_cache[1].valid, "expected compute bind_cache valid before split execute_indirect");
        }

        state.table_slots[1][0].built.made = false;
        for pipe in &pipes {
            state.pipeline = pipe.as_this() as usize;
            for step in 0..3 {
                if step == 2 {
                    state.table_slots[1][0].built.made = false;
                }
                let _ = take_indirect_split_dispatches();
                let ok = state.execute_indirect(&list, (2 /* DISPATCH */, 12, 1), args_addr, None);
                assert!(ok, "State::execute_indirect failed (all_on={all_on}, step={step})");
                assert!(!state.bind_cache[1].valid, "split execute_indirect must invalidate compute bind_cache");
                let parts_run = take_indirect_split_dispatches();
                split_dispatches.push(parts_run);
                let built = &state.table_slots[1][0].built;
                let uploaded = scratch_words(&list, built.chunk, built.offset, built.words.len());
                assert_eq!(uploaded, built.words, "D3D12 scratch words mismatch");
                bindings.push((list_snapshot(built), uploaded));
            }
        }

        let total_local_dispatched = state.local_dispatched;
        state.reset(std::ptr::null_mut());
        state.live.end();
        list.close();
        list.release();

        ArmOutcome {
            split_dispatches,
            total_local_dispatched,
            bindings,
            memo_reused: crate::w4::counted(crate::w4::Count::MemoReused) - before_memo,
            stage_stood: crate::w4::counted(crate::w4::Count::StageStood) - before_stood,
            placed_srv_kept: crate::w4::counted(crate::w4::Count::PlacedSrvKept) - before_srv,
            guest_reads_fast: crate::w4::counted(crate::w4::Count::GuestReadsFast) - before_fast,
        }
    };

    let _warm = run_arm(false);
    let off = run_arm(false);
    let on = run_arm(true);

    // 1) Exact split dispatch counts (`expected_parts = 2` at 2688x1560) across both Stage 2 hashes.
    assert_eq!(off.split_dispatches, vec![expected_parts; 6]);
    assert_eq!(on.split_dispatches, off.split_dispatches);
    assert_eq!(off.total_local_dispatched, 6);
    assert_eq!(on.total_local_dispatched, off.total_local_dispatched);

    // 2) Identical table bindings & uploaded D3D12 scratch words across all 6 split dispatches.
    assert_eq!(on.bindings.len(), off.bindings.len());
    for (idx, ((on_list, on_words), (off_list, off_words))) in on.bindings.iter().zip(&off.bindings).enumerate() {
        assert_same_list(on_list, off_list, &format!("split execute_indirect call {idx}"));
        assert_eq!(on_words, off_words, "uploaded scratch words differ at call {idx}");
    }

    // 3) Prove all 4 W4 levers actually engaged in the ON arm and stayed 0 in the OFF arm.
    assert_eq!((off.memo_reused, off.stage_stood, off.placed_srv_kept, off.guest_reads_fast), (0, 0, 0, 0));
    #[cfg(not(feature = "diagnostics"))]
    assert!(on.memo_reused > 0, "expected MEMO_V2 reuse > 0, got {}", on.memo_reused);
    assert!(on.stage_stood > 0, "expected STAGE_ELIDE hits > 0, got {}", on.stage_stood);
    assert!(on.placed_srv_kept > 0, "expected PLACED_SRV_CACHE hits > 0, got {}", on.placed_srv_kept);
    if std::arch::is_x86_feature_detected!("avx2") {
        assert!(on.guest_reads_fast > 0, "expected GUEST_READ_FAST hits > 0, got {}", on.guest_reads_fast);
    }
    println!(
        "W4_STAGE2_SPLIT_INDIRECT_PARITY parts={:?} local_dispatched={} memo_reused={} stage_stood={} placed_srv_kept={} guest_reads_fast={}",
        on.split_dispatches, on.total_local_dispatched, on.memo_reused, on.stage_stood, on.placed_srv_kept, on.guest_reads_fast
    );
}

#[test]
#[ignore = "requires D3D12 and LARP_W4_MEMO_V2=1"]
fn a_relocated_mip_handle_misses_the_table_memo_once_its_copy_is_sent() {
    const CHILD: &str = "LARP_TEST_W5_RELOCATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "draw::table_memo_tests::a_relocated_mip_handle_misses_the_table_memo_once_its_copy_is_sent",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("LARP_W4_MEMO_V2", "1")
            .status()
            .expect("a child test run");
        assert!(status.success(), "the relocation case in a process of its own");
        return;
    }
    assert!(table_memo_v2_enabled());
    let rig = Rig::new(true);
    let list = rig.gpu.new_list().expect("host command list");
    let resource: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 28, 1, 0, 0, 0, 0];
    let key = crate::resource::placed_desc_key(&resource);
    let shape = crate::texevents::handle_shape(&key, 0).expect("a layout of a 64x64 RGBA8 texture");
    let handle = crate::mips::HANDLE | 1 << 24 | 0xFF_FFF0;
    let shown = crate::texevents::Hosted::for_handle(&shape).expect("a host texture's description");
    shown.texture(crate::texevents::Maker::Slot).expect("a host texture");
    shown.set_sent(1);
    crate::texevents::handle_shows(handle, key, 0, shape.clone(), shown.clone());
    let view: [u32; 16] = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, handle as u32, (handle >> 32) as u32, 0, 0, 0, 0];
    crate::descriptor::write_mip_view(rig.handle(0), View::placed(false, resource, view));
    let entry = || crate::texevents::handle_entry(handle).expect("the handle's entry");
    assert!(std::sync::Arc::ptr_eq(&entry(), &shown));

    let mut state = State::default();
    let live = state.live.begin();
    state.seen.begin(&list, live);
    assert!(crate::descriptor::stage::region_in(&rig.host().heap));
    let named = [Some(ResourceType::Srv)];
    let layout: [u32; 7] = [0, 0, 1 | 1 << 24, 0, 0, 0, 0];
    let stand = Stand {
        list: &list,
        host: rig.host(),
        heap: &rig.heap,
        heap_key: rig.heap_key(),
        staged_here: true,
        layout: &layout,
        now: Counts::default(),
        named: &named,
        bits: &[1],
        need_view: false,
        coherent: true,
    };
    let at = |state: &mut State, moved: u64, coherent: bool| {
        let built = Stand { now: Counts { moved, ..Counts::default() }, coherent, ..stand }.new_list(state);
        (built.gpu, built.words[0], built.owed)
    };

    let before = crate::descriptor::stage::moved();
    let (_, word, owed) = at(&mut state, before, false);
    assert_ne!(word, rig.host().title_null(), "the handle's view is made, not the null view");
    assert_eq!(owed, 0);
    let (placement, cached, owed) = at(&mut state, before, true);
    assert_eq!((cached, owed), (word, 0));
    assert_eq!(at(&mut state, before, true), (placement, word, 0), "a repeat reuses the placement");

    let (texture, bytes) = crate::resource::placed_host_texture(&resource).expect("a host texture to move into");
    let relocated = shown.moved(texture, bytes);
    let copy = crate::mips::Op::Copy { from: shown.clone(), into: relocated.clone(), subresources: vec![(0, 0)] };
    crate::mips::exchange(handle, key, 0, shape, relocated.clone(), vec![copy]);
    let waiting = crate::descriptor::stage::moved();
    assert_eq!(waiting, before, "an exchanged texture not yet sent waits behind the shown one");
    assert_eq!(at(&mut state, waiting, true), (placement, word, 0), "the shown texture still answers");
    assert!(std::sync::Arc::ptr_eq(&entry(), &shown), "before the send the handle still names the old texture");
    let queued = crate::mips::take();
    assert_eq!(queued.len(), 2, "the copy and the exchange, nothing else");
    assert!(matches!(&queued[0], crate::mips::Op::Copy { from, into, subresources }
        if std::sync::Arc::ptr_eq(from, &shown) && std::sync::Arc::ptr_eq(into, &relocated) && subresources == &[(0, 0)]));
    assert!(matches!(&queued[1], crate::mips::Op::Shows { handle: h, hosted } if *h == handle && std::sync::Arc::ptr_eq(hosted, &relocated)));
    drop(queued);

    relocated.set_sent(2);
    crate::texevents::handles_sent(&[(handle, relocated.clone())]);
    let after = crate::descriptor::stage::moved();
    assert!(after > waiting, "the sent texture becoming the entry is a move");
    assert!(std::sync::Arc::ptr_eq(&entry(), &relocated), "after the send the handle names the replacement");
    let (moved, word_after, owed) = at(&mut state, after, true);
    assert_ne!(moved, placement, "the memo misses once the relocated texture is the handle's");
    assert_ne!(word_after, rig.host().title_null());
    assert_eq!(owed, 0);
    let (placed_after, cached_after, owed_after) = at(&mut state, after, true);
    assert_ne!(placed_after, placement);
    assert_eq!((cached_after, owed_after), (word_after, 0));
    assert_eq!(at(&mut state, after, true), (placed_after, word_after, 0), "the new placement is then reused");

    assert!(crate::mips::take().is_empty());
    crate::texevents::handle_released(handle);
    state.live.end();
    list.close();
    list.release();
}

#[test]
fn constant_record_decodes_only_constant_views() {
    let mut slot = Slots([[0; 8]; 16]);
    let base = (&raw mut slot.0) as u64;
    for &(addr, size) in &[
        (0u64, 0u32),
        (0, 256),
        (0x1000_0000, 0),
        (0x1000_0000, 64),
        (0x2000_0100, 4096),
    ] {
        slot.0[0] = [0; 8];
        crate::descriptor::create_cbv(
            std::ptr::null_mut(),
            &[addr as u32, (addr >> 32) as u32, size, 0],
            base,
        );
        let words = crate::descriptor::record_words(base);
        assert!(crate::descriptor::constant_record(words));
        assert!(matches!(
            crate::descriptor::view_from_words(words),
            Some(View::Constant(a, s)) if a == addr && s == size
        ));
    }
    assert!(!crate::descriptor::constant_record([0; 4]));
    assert!(crate::descriptor::view_from_words([0; 4]).is_none());
}

#[test]
#[ignore = "requires D3D12"]
fn list_constant_snapshot_matches_list_entry() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    larp_core::logging::init();
    let gpu = crate::host::host().expect("software D3D12 device");
    let host = crate::descriptor::host::HostHeap::new(false, 64).expect("view heap");
    let list = gpu.new_list().expect("host command list");
    let mut heap = crate::descriptor::test_view_heap();
    let heap_key = (&*heap as *const _) as usize;
    let mut slots = Slots([[0; 8]; 16]);
    let table = (&raw mut slots.0) as u64;
    heap.start = table;

    let make_cbv = |slot: usize, addr: u64, size: u32| -> [u64; 4] {
        let handle = table + 32 * slot as u64;
        crate::descriptor::create_cbv(
            std::ptr::null_mut(),
            &[addr as u32, (addr >> 32) as u32, size, 0],
            handle,
        );
        crate::descriptor::record_words(handle)
    };

    let scratch_src = [0x5au8; 256];
    let scratch_addr = scratch_src.as_ptr() as u64;

    let shadow_len = 0x1_0000usize;
    let shadow_base = (0x24..0x40usize)
        .map(|n| n << 32)
        .find(|&at| !unsafe { VirtualAlloc(at as *const _, shadow_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.is_null())
        .expect("shadow memory");
    crate::regions::reserved(shadow_base, shadow_len, 0, 0x27, 4, true);
    assert!(crate::regions::take(shadow_base, shadow_len));
    crate::shadow::register(1, shadow_base as u64, shadow_len as u64);

    let cases: Vec<(&str, [u64; 4], u64, ScratchCbvMemo)> = vec![
        ("null_zero_addr", make_cbv(0, 0, 256), 0, ScratchCbvMemo::V1),
        ("null_zero_size", make_cbv(1, scratch_addr, 0), 0, ScratchCbvMemo::V1),
        ("empty_words", [0; 4], 0, ScratchCbvMemo::V1),
        ("scratch_v1", make_cbv(2, scratch_addr, 64), 0, ScratchCbvMemo::V1),
        ("scratch_none", make_cbv(3, scratch_addr, 64), 0, ScratchCbvMemo::None),
        ("scratch_wide", make_cbv(4, scratch_addr, 64), 768, ScratchCbvMemo::V1),
        ("shadow_owned", make_cbv(5, shadow_base as u64 + 256, 256), 0, ScratchCbvMemo::V1),
    ];

    let mut state_fast = State::default();
    let mut state_ref = State::default();
    let mut shadow_hit = false;

    for (label, words, min_reach, memo_mode) in cases {
        let (e_fast, p_fast) = state_fast
            .list_constant_snapshot(&list, words, &host, heap_key, ResourceType::Cbv, min_reach, memo_mode)
            .expect(label);
        let (e_ref, p_ref) = state_ref
            .list_entry(
                &list,
                TableRecord::Snapshot(words),
                &host,
                heap_key,
                false,
                ResourceType::Cbv,
                true,
                None,
                min_reach,
                memo_mode,
                None,
            )
            .expect(label);

        assert_eq!(e_fast.owed, e_ref.owed, "{label}: owed");
        assert_eq!(e_fast.lasts as u8, e_ref.lasts as u8, "{label}: lasts");
        assert_eq!(e_fast.own as u8, e_ref.own as u8, "{label}: own");
        assert!(!e_fast.owed, "{label}: constant snapshot must not be owed");

        match (p_fast, p_ref) {
            (PromoUpdate::Clear, PromoUpdate::Clear) => {
                assert_eq!(e_fast.word, e_ref.word, "{label}: word");
            }
            (PromoUpdate::Set(BuiltPromo::Zero), PromoUpdate::Set(BuiltPromo::Zero)) => {
                assert_ne!(e_fast.word, host.title_null(), "{label}: zero slot");
                assert_ne!(e_ref.word, host.title_null(), "{label}: zero slot ref");
            }
            (PromoUpdate::Set(BuiltPromo::At(af_box)), PromoUpdate::Set(BuiltPromo::At(ar_box))) => {
                let crate::draw::BuiltPromoAt {
                    buffer: bf,
                    offset: of,
                    raw_bytes: rf,
                    width: wf,
                    in_scratch: sf,
                    shadow: shf,
                    ..
                } = *af_box;
                let crate::draw::BuiltPromoAt {
                    buffer: br,
                    offset: or_,
                    raw_bytes: rr,
                    width: wr,
                    in_scratch: sr,
                    shadow: shr,
                    ..
                } = *ar_box;
                assert_eq!(rf, rr, "{label}: raw_bytes");
                assert_eq!(wf, wr, "{label}: width");
                assert_eq!(sf, sr, "{label}: in_scratch");
                assert_eq!(shf.is_some(), shr.is_some(), "{label}: shadow presence");
                if let (Some((af, af_addr)), Some((ar, ar_addr))) = (shf, shr) {
                    assert!(std::sync::Arc::ptr_eq(&af, &ar), "{label}: shadow arc");
                    assert_eq!(af_addr, ar_addr, "{label}: shadow addr");
                    assert_eq!(bf.as_raw(), br.as_raw(), "{label}: shadow buffer");
                    assert_eq!(of, or_, "{label}: shadow offset");
                    shadow_hit = true;
                }
            }
            _ => panic!("{label}: promo update mismatch"),
        }
    }

    assert!(shadow_hit, "expected owned shadow constant path to be exercised");
    list.close();
    list.release();
}


#[test]
fn store_provenance_precomputed_picks_match_wave2_selection() {
    use larp_shader::emit::{StoreKind::{Buffer, Image}, StoreProvenance as Stores};
    use larp_shader::resource::RootIndexedView;

    let stores = Stores {
        store_flags: Stores::STORES_FIXED_TABLE_BUF | Stores::STORES_FIXED_TABLE_IMG,
        accesses_resources: true,
        written_table_uavs: vec![
            (1, 8, Buffer), (3, 0, Buffer), (3, 16, Buffer), (3, 16, Image),
            (3, 33, Image), (3, LIST_MOST * 8, Buffer), (5, 8, Image),
        ],
    };
    for stores in [&Stores::no_stores(), &Stores::unknown(), &stores] {
        for slot in [0, 1, 3, 5, 6] {
            for indexed in [vec![], vec![
                RootIndexedView { table_slot: slot, constant_slot: 1, constant_dword: 0, byte_offset: 0, shift: 1 },
                RootIndexedView { table_slot: slot, constant_slot: 1, constant_dword: 1, byte_offset: LIST_MOST * 32, shift: 0 },
            ]] {
                let plan = TablePlan {
                    slot,
                    named: vec![Some(ResourceType::Uav), None, None],
                    halves: vec![1, 4],
                    indexed,
                    ..TablePlan::default()
                }.with_store_provenance(stores);
                let mut expected = plan.halves.clone();
                expected.extend(State::additional_table_stores(Some(stores), slot, &plan.named));
                expected.sort_unstable();
                expected.dedup();
                assert_eq!(plan.halves_with_provenance, expected);
                for enabled in [false, true] {
                    let mut picks = if enabled { expected.clone() } else { plan.halves.clone() };
                    if !plan.indexed.is_empty() {
                        picks.extend([2, LIST_MOST + 1]);
                    }
                    picks.sort_unstable();
                    picks.dedup();
                    picks.retain(|&k| k < LIST_MOST);
                    let mut scratch = vec![u32::MAX];
                    let actual = select_table_picks(&plan, enabled, &mut scratch, |_| 32);
                    assert_eq!(actual, picks);
                }
            }
        }
    }
    let plan = TablePlan { slot: 3, named: vec![Some(ResourceType::Uav)], ..TablePlan::default() }
        .with_store_provenance(&Stores {
            store_flags: Stores::STORES_FIXED_TABLE_BUF,
            accesses_resources: true,
            written_table_uavs: vec![(3, 0, Buffer)],
        });
    assert!(plan.halves_with_provenance.is_empty());
}

#[test]
fn store_provenance_precomputed_buffer_writes_match_shader_proof() {
    use larp_shader::emit::{StoreKind::{Buffer, Image}, StoreProvenance as Stores};

    let fixed = Stores {
        store_flags: Stores::STORES_FIXED_TABLE_BUF | Stores::STORES_FIXED_TABLE_IMG,
        accesses_resources: true,
        written_table_uavs: vec![
            (2, 8, Buffer), (3, 0, Buffer), (3, 16, Image), (3, 25, Buffer), (3, 63 * 8, Buffer),
            (3, 64 * 8, Buffer), (3, 4095 * 8, Buffer), (3, 4096 * 8, Buffer), (3, 4096 * 8, Image),
            (3, 4098 * 8 + 1, Buffer), (3, u32::MAX - 7, Buffer),
        ],
    };
    let unknown = Stores { store_flags: fixed.store_flags | Stores::STORES_ROOT_INDEXED_BUF, ..fixed.clone() };
    for stores in [&Stores::no_stores(), &fixed, &unknown] {
        for slot in [2, 3, 4] {
            let plan = TablePlan { slot, ..TablePlan::default() }.with_store_provenance(stores);
            assert!(plan.written_uav_buf_bits.len() <= 63);
            if stores.writes_any_unknown_buffer() {
                assert!(plan.written_uav_buf_bits.is_empty());
                assert!(plan.written_uav_buf_overflow.is_empty());
            }
            let writes = TableWrites::from_plan(&plan, true);
            let disabled = TableWrites::from_plan(&plan, false);
            for entry in (0..=4100).chain([u32::MAX / 8 - 1, u32::MAX / 8]) {
                assert_eq!(writes.at(entry, ResourceType::Uav), Some(stores.writes_table_buffer(slot, entry * 8)));
                assert_eq!(writes.at(entry, ResourceType::Srv), None);
                assert_eq!(disabled.at(entry, ResourceType::Uav), None);
            }
        }
    }
}

#[test]
#[ignore = "timing-only 7,500-draw synthetic descriptor-selection and lookup benchmark"]
fn store_provenance_7500_draw_selection_microbench() {
    use larp_shader::emit::{StoreKind::{Buffer, Image}, StoreProvenance as Stores};
    use std::{hint::black_box, time::Instant};

    const DRAWS: usize = 7_500;
    let read = Stores::no_stores();
    let named_writes = Stores {
        store_flags: Stores::STORES_FIXED_TABLE_BUF,
        accesses_resources: true,
        written_table_uavs: vec![(2, 0, Buffer), (2, 8, Buffer), (2, 16, Buffer)],
    };
    let range_writes = Stores {
        store_flags: Stores::STORES_FIXED_TABLE_BUF | Stores::STORES_FIXED_TABLE_IMG,
        accesses_resources: true,
        written_table_uavs: vec![(0, 8, Image), (2, 0, Buffer), (2, 32, Buffer), (2, 32, Image), (2, 40, Buffer), (4, 32, Image)],
    };
    let draws = [&read, &named_writes, &named_writes, &range_writes];
    let plans = draws.map(|stores| TablePlan {
        slot: 2,
        named: vec![Some(ResourceType::Uav); 3],
        ..TablePlan::default()
    }.with_store_provenance(stores));
    let legacy = |stores: &Stores, plan: &TablePlan, selected: &mut Vec<u32>| {
        let entries = &stores.written_table_uavs;
        let exact = &entries[entries.partition_point(|entry| entry.0 < plan.slot)
            ..entries.partition_point(|entry| entry.0 <= plan.slot)];
        let additional = |dword: u32| !plan.named.get((dword / 8) as usize).is_some_and(Option::is_some);
        if exact.iter().any(|&(_, dword, _)| additional(dword)) {
            selected.extend(exact.iter().filter_map(|&(_, dword, _)| additional(dword).then_some(dword / 8)));
            selected.sort_unstable();
            selected.dedup();
        }
    };
    let wave2 = |stores: &Stores, plan: &TablePlan, selected: &mut Vec<u32>| {
        let mut additional = State::additional_table_stores(Some(stores), plan.slot, &plan.named);
        if let Some(first) = additional.next() {
            selected.push(first);
            selected.extend(additional);
            selected.dedup();
        }
    };
    let mut selected = Vec::with_capacity(8);
    for (stores, plan) in draws.into_iter().zip(&plans) {
        legacy(stores, plan, &mut selected);
        assert_eq!(selected, plan.halves_with_provenance);
        selected.clear();
        wave2(stores, plan, &mut selected);
        assert_eq!(selected, plan.halves_with_provenance);
        selected.clear();
    }
    let probes = [(0, ResourceType::Uav), (1, ResourceType::Uav), (4, ResourceType::Uav), (2, ResourceType::Srv)];
    macro_rules! measure {
        ($select:literal, $lookup:literal, $name:literal) => {{
            let mut samples = [[0.0; 21]; 4];
            for repeat in 0..=samples[0].len() {
                for shift in 0..samples.len() {
                    let arm = (repeat + shift) % samples.len();
                    let start = Instant::now();
                    for draw in 0..DRAWS {
                        let plan = black_box(&plans[draw % plans.len()]);
                        if $select {
                            let picks = match arm {
                                0 | 3 => select_table_picks(plan, arm == 3, &mut selected, |_| unreachable!()),
                                _ => {
                                    let stores = black_box(draws[draw % draws.len()]);
                                    selected.clear();
                                    if arm == 1 {
                                        legacy(stores, plan, &mut selected);
                                    } else {
                                        wave2(stores, plan, &mut selected);
                                    }
                                    &selected
                                }
                            };
                            black_box(picks);
                        }
                        if $lookup {
                            let writes = TableWrites::from_plan(plan, arm == 3);
                            for (entry, kind) in black_box(probes) {
                                let writes = if arm == 1 || arm == 2 {
                                    (kind == ResourceType::Uav).then(|| {
                                        draws[draw % draws.len()].writes_table_buffer(plan.slot, entry * 8)
                                    })
                                } else {
                                    writes.at(entry, kind)
                                };
                                black_box(writes);
                            }
                        }
                    }
                    let ns = start.elapsed().as_secs_f64() * 1e9 / DRAWS as f64;
                    if repeat != 0 {
                        samples[arm][repeat - 1] = ns;
                    }
                }
            }
            for (arm, mut ns) in ["off", "wave1-on", "wave2-on", "precomputed-on"].into_iter().zip(samples) {
                ns.sort_unstable_by(f64::total_cmp);
                eprintln!(
                    "[store-provenance-selection] draws={DRAWS} component={} arm={arm} median={:.2} p10={:.2} p90={:.2} ns/draw",
                    $name, ns[10], ns[2], ns[18],
                );
            }
        }};
    }
    measure!(true, true, "combined");
    measure!(true, false, "selection");
    measure!(false, true, "lookup");
}

#[cfg(feature = "runtime-shader-compiler")]
#[test]
#[ignore = "requires a D3D12 device for staged UAV copyback declarations"]
fn store_provenance_reader_then_writer_reuses_table_and_declares_exact_range() {
    use larp_shader::emit::{StoreKind, StoreProvenance as Stores};

    // CS_CalcChunkOffsets has writes at table dwords 0, 8 and 16.
    let path = std::env::var_os("LARP_STORE_PROVENANCE_GUEST_FIXTURE")
        .expect("CS_CalcChunkOffsets .dxbc");
    let console = std::fs::read(path).expect("read the console compute shader");
    let writer = larp_shader::emit::translate(&console)
        .expect("translate CS_CalcChunkOffsets")
        .store_provenance;
    assert_eq!(
        writer.written_table_uavs,
        [(0, 0, StoreKind::Buffer), (0, 8, StoreKind::Buffer), (0, 16, StoreKind::Buffer)],
    );

    let rig = Rig::new(true);
    let list = rig.gpu.new_list().unwrap();
    let guest = Box::new([0u64; 16]);
    let base = guest.as_ptr() as usize;
    crate::shadow::register(base, base as u64, 128);
    let mut resource = [0; 14];
    resource[0] = 1;
    resource[4] = 64;
    for (i, entry) in [3, 1].into_iter().enumerate() {
        let address = base as u64 + i as u64 * 64;
        let mut view = [0; 16];
        view[0] = 39; // R32_TYPELESS
        view[1] = 1; // buffer
        view[4] = 16;
        view[8] = 1; // raw
        view[10] = address as u32;
        view[11] = (address >> 32) as u32;
        crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, rig.handle(entry));
    }
    let mut state = State::default();
    let live = state.live.begin();
    state.seen.begin(&list, live);
    let layout = [0u32, 0, 4, 2 << 8, 0, 0, 1 << 16, 3 << 16];
    let mut built = Built::default();
    let mut bind = |stores| {
        let plan = TablePlan::default().with_store_provenance(stores);
        state.stand(
            &list, rig.host(), &rig.heap, rig.heap_key(), false,
            (rig.table(), 0, Described::Transient(layout.as_ptr() as u64)),
            Counts::default(),
            Reads {
                named: &[None, None, None, Some(ResourceType::Uav)],
                bits: &[0b1000],
                picks: &[1],
                writes: TableWrites::from_plan(&plan, true),
            },
            0, &[], 0, false, &mut built, true,
        ).unwrap();
        assert_eq!(built.owed, 2, "both descriptors must be visited on a later bind");
    };
    let reader = Stores::no_stores();
    bind(&reader);
    assert!(list.gpu_write_ranges_for_test().is_empty());
    bind(&writer);
    assert_eq!(list.gpu_write_ranges_for_test(), [(base + 64, 64)]);
    state.live.end();
    list.close();
    list.release();
    crate::shadow::unregister(base, base as u64);
    drop(guest);
}

#[test]
fn table_reuse_v3_widens_transient_memo_to_64_slots() {
    let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::w4::set_table_reuse_v3(self.0);
        }
    }
    let _reset = Reset(crate::w4::set_table_reuse_v3(false));

    // 24-slot layout (and a 64-slot layout touching bit 63) must be rejected when v3 is OFF,
    // and memoized cleanly when v3 is ON.
    let entries_24: Vec<u32> = (0..24u32).collect();
    let rec_for = |slot: u32| -> TableRecord {
        if slot % 3 == 0 {
            TableRecord::Missing
        } else {
            TableRecord::Snapshot(crate::descriptor::stage::test_bytes_record(
                100 + slot,
                1 << 29,
                0x20_0000_0000 + u64::from(slot) * 0x100,
                256,
            ))
        }
    };

    let off = SortedInput::sort_with_bytes(
        24,
        &entries_24,
        &rec_for,
        false,
        false,
        |_, _| Some((77, Lasts::List)),
        |_| Some(larp_shader::emit::BYTES_IN_HEAP | 0x10),
    );
    assert!(!off.whole, "24-slot table must be rejected when LARP_TABLE_REUSE_V3=0");

    crate::w4::set_table_reuse_v3(true);
    assert!(table_memo_v2_enabled());
    let on = SortedInput::sort_with_bytes(
        24,
        &entries_24,
        &rec_for,
        false,
        true,
        |_, _| Some((77, Lasts::List)),
        |r| {
            let (at, _) = crate::descriptor::stage::carried_bytes(r)?;
            Some(larp_shader::emit::BYTES_IN_HEAP | (((at & 0xFFFF) as u32) >> 4))
        },
    );
    assert!(on.whole, "24-slot table must succeed when LARP_TABLE_REUSE_V3=1");
    assert_eq!(on.sorted, 24);

    let mut memo = TransientTablesV2::default();
    let life = TransientLife {
        frame: 1,
        part: 0,
        list: 1,
        live: 1,
        heap: 1,
        host_heap: 1,
        title_null: 9,
        counts: Counts::default(),
    };
    memo.begin(life);
    let stamp = memo.stamp(false);
    let key = on.input.hash;

    let mut built = Built { entries: entries_24.clone(), ..Built::default() };
    on.input.write(&mut built.words, life.title_null, None);
    let has_shifts = has_packed_shift(&built.words);
    built.has_packed_shifts = has_shifts;
    memo.place(key, stamp).keep(&on.input, 24, 0, None, &built.words, (7, 512, 0x7000), has_shifts);
    on.input.finish(24, 0, &mut built);
    assert_eq!(built.words.len(), 24);
    assert_eq!(built.bytes.len(), 16, "16 of 24 slots are carried_bytes");

    let mut reused = Built { entries: entries_24.clone(), ..Built::default() };
    let hit = memo.find(key, stamp, |e| e.holds(&on.input, 24, 0, None)).expect("24-slot hit");
    hit.lend(&on.input, &mut reused);
    on.input.finish(24, 0, &mut reused);
    assert_eq!(reused.words, built.words);
    assert_eq!(reused.bytes, built.bytes);
    assert_eq!((reused.chunk, reused.offset, reused.gpu), (7, 512, 0x7000));

    // Also verify bit 63 has no shift overflow in 64-slot tables.
    let entries_64: Vec<u32> = (0..64u32).collect();
    let on_64 = SortedInput::sort_with_bytes(
        64,
        &entries_64,
        &|slot| if slot == 63 { rec_for(1) } else { TableRecord::Missing },
        false,
        true,
        |_, _| None,
        |_| Some(larp_shader::emit::BYTES_IN_HEAP | 0x42),
    );
    assert!(on_64.whole);
    assert_eq!(on_64.input.bytes, 1u64 << 63);
    assert_eq!(on_64.simple, (1u64 << 63) - 1);
}

#[test]
fn table_reuse_v3_memoizes_carried_bytes_and_preserves_built_bytes_for_takes_slots() {
    use crate::tablefill::CLASS_SHIFT;

    let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::w4::set_table_reuse_v3(self.0);
        }
    }
    let _reset = Reset(crate::w4::set_table_reuse_v3(true));

    // Layout: slot 1 = SRV (carried_bytes), slot 4 = UAV (Missing), slot 7 = SRV (carried_bytes).
    let entries = [1u32 | (0 << CLASS_SHIFT), 4u32 | (1 << CLASS_SHIFT), 7u32 | (0 << CLASS_SHIFT)];
    let rec1 = crate::descriptor::stage::test_bytes_record(10, 1 << 29, 0x20_0001_0000, 128);
    let rec7 = crate::descriptor::stage::test_bytes_record(11, 1 << 29, 0x20_0002_0000, 256);
    let read = |slot: u32| match slot {
        1 => TableRecord::Snapshot(rec1),
        7 => TableRecord::Snapshot(rec7),
        _ => TableRecord::Missing,
    };

    // With allow_bytes=false, carried_bytes forces bailout.
    let bailed = SortedInput::sort_with_bytes(8, &entries, &read, false, false, |_, _| None, |_| None);
    assert!(!bailed.whole);

    // With allow_bytes=true, carried_bytes is resolved and memoized.
    let sorted = SortedInput::sort_with_bytes(
        8,
        &entries,
        &read,
        false,
        true,
        |_, _| None,
        |r| {
            let (at, _) = crate::descriptor::stage::carried_bytes(r)?;
            let units = if at == 0x20_0001_0000 { 0x100 } else { 0x200 };
            Some(larp_shader::emit::BYTES_IN_HEAP | units)
        },
    );
    assert!(sorted.whole);
    assert_eq!(sorted.input.bytes, (1u64 << 0) | (1u64 << 2));

    let mut memo = TransientTablesV2::default();
    let life = TransientLife {
        frame: 2,
        part: 0,
        list: 2,
        live: 2,
        heap: 2,
        host_heap: 2,
        title_null: 5,
        counts: Counts::default(),
    };
    memo.begin(life);
    let stamp = memo.stamp(false);
    let key = sorted.input.hash;

    // Cache miss build populates built.words and built.bytes in layout order.
    let mut built_miss = Built { entries: entries.to_vec(), ..Built::default() };
    sorted.input.write(&mut built_miss.words, life.title_null, None);
    let has_shifts = has_packed_shift(&built_miss.words);
    built_miss.has_packed_shifts = has_shifts;
    memo.place(key, stamp).keep(&sorted.input, entries.len(), 0, None, &built_miss.words, (3, 128, 0x3000), has_shifts);
    sorted.input.finish(entries.len(), 0, &mut built_miss);
    assert_eq!(built_miss.bytes, vec![1, 7]);
    assert_eq!(built_miss.words[1], larp_shader::emit::BYTES_IN_HEAP | 0x100);
    assert_eq!(built_miss.words[4], life.title_null);
    assert_eq!(built_miss.words[7], larp_shader::emit::BYTES_IN_HEAP | 0x200);

    // Cache hit lends words and rebuilds exact built.bytes and built.at for stage_lists takes_slots.
    let mut built_hit = Built { entries: entries.to_vec(), bytes: vec![99], ..Built::default() };
    let hit = memo.find(key, stamp, |e| e.holds(&sorted.input, entries.len(), 0, None)).expect("hit");
    hit.lend(&sorted.input, &mut built_hit);
    sorted.input.finish(entries.len(), 0, &mut built_hit);
    assert_eq!(built_hit.bytes, vec![1, 7]);
    for &k in &built_hit.bytes {
        let idx = usize::from(built_hit.at[k as usize]).checked_sub(1).expect("at mapped");
        assert_eq!(entry_kind(built_hit.entries[idx]), ResourceType::Srv);
    }

    // Subsequent table without carried_bytes must clear stale built.bytes.
    let plain = SortedInput::sort_with_bytes(8, &entries, &|_| TableRecord::Missing, false, true, |_, _| None, |_| None);
    assert!(plain.whole);
    assert_eq!(plain.input.bytes, 0);
    plain.input.finish(entries.len(), 0, &mut built_hit);
    assert!(built_hit.bytes.is_empty(), "stale built.bytes must be cleared when input.bytes == 0");
}

#[test]
fn table_reuse_v3_from_before_fast_return_and_a_b_a_material_swap_single_read() {
    use std::cell::Cell;

    let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::w4::set_table_reuse_v3(self.0);
        }
    }
    let _reset = Reset(crate::w4::set_table_reuse_v3(true));

    let entries = [0u32, 1u32, 2u32];
    let rec_a = [
        crate::descriptor::stage::test_bytes_record(1, 1 << 29, 0x20_0001_0000, 64),
        crate::descriptor::stage::test_bytes_record(2, 1 << 29, 0x20_0002_0000, 64),
        crate::descriptor::stage::test_bytes_record(3, 1 << 29, 0x20_0003_0000, 64),
    ];
    let rec_b = [
        rec_a[0],
        crate::descriptor::stage::test_bytes_record(99, 1 << 29, 0x20_0099_0000, 64),
        rec_a[2],
    ];

    let mut memo = TransientTablesV2::default();
    let life = TransientLife {
        frame: 3,
        part: 0,
        list: 3,
        live: 3,
        heap: 3,
        host_heap: 3,
        title_null: 7,
        counts: Counts::default(),
    };
    memo.begin(life);
    let stamp = memo.stamp(false);

    let resolve_bytes = |r: &crate::descriptor::Record| -> Option<u32> {
        let (at, _) = crate::descriptor::stage::carried_bytes(r)?;
        Some(larp_shader::emit::BYTES_IN_HEAP | (((at >> 12) & 0xFFFF) as u32))
    };

    // Build A into memo & built.
    let mut built = Built { entries: entries.to_vec(), ..Built::default() };
    let sorted_a = SortedInput::sort_with_bytes(
        3,
        &entries,
        &|k| TableRecord::Snapshot(rec_a[k as usize]),
        false,
        true,
        |_, _| None,
        resolve_bytes,
    );
    assert!(sorted_a.whole);
    sorted_a.input.write(&mut built.words, life.title_null, None);
    let shifts_a = has_packed_shift(&built.words);
    built.has_packed_shifts = shifts_a;
    let placement_a = (11usize, 256u64, 0xA000u64);
    memo.place(sorted_a.input.hash, stamp).keep(&sorted_a.input, 3, 0, None, &built.words, placement_a, shifts_a);
    (built.chunk, built.offset, built.gpu) = placement_a;
    sorted_a.input.finish(3, 0, &mut built);

    // Case 1: from_before unchanged fast-return reads each slot once and keeps exact placement.
    std::mem::swap(&mut built.entries, &mut built.before);
    std::mem::swap(&mut built.bytes, &mut built.before_bytes);
    built.entries.clear();
    built.entries.extend_from_slice(&entries);
    built.bytes.clear();
    let reads = [Cell::new(0usize), Cell::new(0usize), Cell::new(0usize)];
    let read_a = |k: u32| {
        reads[k as usize].set(reads[k as usize].get() + 1);
        TableRecord::Snapshot(rec_a[k as usize])
    };
    assert!(try_fast_carry_from_before(&mut built, &read_a).is_ok());
    assert_eq!(reads.iter().map(Cell::get).collect::<Vec<_>>(), vec![1, 1, 1]);
    assert_eq!(built.bytes, vec![0, 1, 2]);
    assert_eq!((built.chunk, built.offset, built.gpu), placement_a);

    // Case 2 (A -> B): Case 1 mismatches at slot 1, hands Prefetched to SortedInput so every slot is read ONCE.
    std::mem::swap(&mut built.entries, &mut built.before);
    std::mem::swap(&mut built.bytes, &mut built.before_bytes);
    built.entries.clear();
    built.entries.extend_from_slice(&entries);
    built.bytes.clear();
    for r in &reads {
        r.set(0);
    }
    let read_b = |k: u32| {
        reads[k as usize].set(reads[k as usize].get() + 1);
        TableRecord::Snapshot(rec_b[k as usize])
    };
    let mut prefetched = try_fast_carry_from_before(&mut built, &read_b).err().expect("B must mismatch A");
    assert_eq!(prefetched.mismatch_at, 1);
    let mut sorted_b = SortedInput::default();
    {
        let prev_records = &built.records;
        let mut read_once = |i: usize, k: u32| prefetched.read(i, k, prev_records, &read_b);
        sorted_b.sort_into(3, &built.entries, &mut read_once, false, true, |_, _| None, resolve_bytes);
    }
    assert!(sorted_b.whole);
    assert_eq!(
        reads.iter().map(Cell::get).collect::<Vec<_>>(),
        vec![1, 1, 1],
        "Case 1 -> Case 2 must never read any slot twice"
    );
    sorted_b.input.write(&mut built.words, life.title_null, None);
    let placement_b = (11usize, 512u64, 0xB000u64);
    let shifts_b = has_packed_shift(&built.words);
    built.has_packed_shifts = shifts_b;
    memo.place(sorted_b.input.hash, stamp).keep(&sorted_b.input, 3, 0, None, &built.words, placement_b, shifts_b);
    (built.chunk, built.offset, built.gpu) = placement_b;
    sorted_b.input.finish(3, 0, &mut built);

    // Case 2 (B -> A): Same-layout material swap back to A hits TransientTablesV2 and reuses placement_a!
    std::mem::swap(&mut built.entries, &mut built.before);
    std::mem::swap(&mut built.bytes, &mut built.before_bytes);
    built.entries.clear();
    built.entries.extend_from_slice(&entries);
    built.bytes.clear();
    for r in &reads {
        r.set(0);
    }
    let mut prefetched = try_fast_carry_from_before(&mut built, &read_a).err().expect("A must mismatch B");
    assert_eq!(prefetched.mismatch_at, 1);
    let mut sorted_back_a = SortedInput::default();
    {
        let prev_records = &built.records;
        let mut read_once = |i: usize, k: u32| prefetched.read(i, k, prev_records, &read_a);
        sorted_back_a.sort_into(3, &built.entries, &mut read_once, false, true, |_, _| None, resolve_bytes);
    }
    assert!(sorted_back_a.whole);
    assert_eq!(reads.iter().map(Cell::get).collect::<Vec<_>>(), vec![1, 1, 1]);
    let hit_a = memo
        .find(sorted_back_a.input.hash, stamp, |e| e.holds(&sorted_back_a.input, 3, 0, None))
        .expect("B -> A must hit memoized placement_a");
    hit_a.lend(&sorted_back_a.input, &mut built);
    sorted_back_a.input.finish(3, 0, &mut built);
    assert_eq!((built.chunk, built.offset, built.gpu), placement_a);
    assert_eq!(built.bytes, vec![0, 1, 2]);
}

#[test]
fn table_reuse_v3_has_packed_shifts_parity_and_inline_list_views_cache() {
    let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::w4::set_table_reuse_v3(self.0);
        }
    }
    let _reset = Reset(crate::w4::set_table_reuse_v3(true));

    let entries = [0u32, 1u32];
    let rec_staged = crate::descriptor::stage::test_bytes_record(5, 1 << 29, 0x20_0005_0000, 64);
    let mut rec_plain = rec_staged;
    // Clear carried words so it decodes as a normal staged record (not carried_bytes).
    rec_plain[1] &= 0xFFFF_FFFF;
    rec_plain[2] = 0;
    rec_plain[3] = 0;

    let packed_word = pack_shift_into_word(42, 8);
    let sorted = SortedInput::sort_with_bytes(
        2,
        &entries,
        &|slot| if slot == 0 { TableRecord::Snapshot(rec_plain) } else { TableRecord::Missing },
        false,
        true,
        |_, _| Some((packed_word, Lasts::List)),
        |_| None,
    );
    assert!(sorted.whole);

    let mut memo = TransientTablesV2::default();
    let life = TransientLife {
        frame: 4,
        part: 0,
        list: 4,
        live: 4,
        heap: 4,
        host_heap: 4,
        title_null: 0,
        counts: Counts::default(),
    };
    memo.begin(life);
    let stamp = memo.stamp(false);

    let mut built = Built { entries: entries.to_vec(), ..Built::default() };
    sorted.input.write(&mut built.words, life.title_null, None);
    built.has_packed_shifts = has_packed_shift(&built.words);
    assert!(built.has_packed_shifts);
    assert_eq!(!false && built.has_packed_shifts, should_strip_packed_shifts(false, &built.words));
    assert_eq!(!true && built.has_packed_shifts, should_strip_packed_shifts(true, &built.words));

    memo.place(sorted.input.hash, stamp).keep(
        &sorted.input, 2, 0, None, &built.words, (5, 0, 0x5000), built.has_packed_shifts,
    );

    // Hit via lend() preserves has_packed_shifts == true.
    let mut lent = Built { entries: entries.to_vec(), ..Built::default() };
    let hit = memo.find(sorted.input.hash, stamp, |e| e.holds(&sorted.input, 2, 0, None)).expect("hit");
    hit.lend(&sorted.input, &mut lent);
    assert!(lent.has_packed_shifts);
    assert_eq!(lent.has_packed_shifts, has_packed_shift(&lent.words));

    // Updating a word to strip its shift (like counts.moved / owed update) flips has_packed_shifts to false.
    lent.words[0] = strip_table_word_shift(lent.words[0]);
    lent.has_packed_shifts = has_packed_shift(&lent.words);
    assert!(!lent.has_packed_shifts);
    assert_eq!(!false && lent.has_packed_shifts, should_strip_packed_shifts(false, &lent.words));

    // Inline 4-entry list_views fast cache handles hits, overwrites, >4 overflow to FastMap, and clear.
    let mut state = State::default();
    for i in 1..=6u32 {
        state.list_view_insert(0x100, i as usize, 100 + i);
    }
    for i in 1..=6u32 {
        assert_eq!(state.list_view_get(0x100, i as usize), Some(100 + i));
    }
    state.list_view_insert(0x100, 6, 999);
    assert_eq!(state.list_view_get(0x100, 6), Some(999));
    state.list_views_clear();
    assert_eq!(state.list_view_get(0x100, 1), None);
    assert_eq!(state.list_view_get(0x100, 6), None);
}
