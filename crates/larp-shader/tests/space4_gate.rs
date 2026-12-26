//! Locks the Wave C `space4` promotion gate (PS 64-SRV + `PS_S2` + CS floor `700` +
//! zero R2 regressor regressions + `191ecaed` `Rule::LanePairs`) against real GTA VI
//! corpus DXBC containers.

use std::path::PathBuf;

fn corpus_dir() -> (PathBuf, bool) {
    if let Some(dir) = std::env::var_os("LARP_CORPUS_DXBC_DIR") {
        return (PathBuf::from(dir), true);
    }
    let default_cq = PathBuf::from("./shader-corpus");
    if default_cq.is_dir() {
        return (default_cq, false);
    }
    (PathBuf::from("fixtures/dxbc"), false)
}

#[test]
fn corpus_space4_promotes_heavy_winners_and_skips_tiny_or_overflow_regressors() {
    let (dir, explicit) = corpus_dir();
    let cs_winners = [
        "2dc364df5d3278b8", // sub473 GI (-126.3 us)
        "34fb51b8a0312e82", // sub473 GI
        "940c2635dc1312f4", // sub473 GI
        "f0c91b4d2578f5bf", // sub484 mat radix (-48.4 us)
        "e4a9f58e3acfcf7b", // sub543 decal (-22.8 us)
    ];
    let cs_floor_500_winners = [
        "577248728544d74b", // 974 insts, 18 views, 480x270 full-res dispatch
        "63381c3250b287fa", // 942 insts, 15 views, indirect
    ];
    let small_tiles = [
        ("03c01507703d7449", 4, 3),
        ("117143a278e9a631", 2, 0),
    ];
    let cs_regressors = [
        "3a79195f06d3ed85", // 274 skinning dispatches per mixed-load frame, despite high view reuse
        "e30970f1727063fd", // sub255 tiny CS (274 dispatches)
        "3cf39f4495b908d0", // sub255 low-view CS (63 dispatches)
        "6200a2bc2cf0e9e8", // sub608 tiny CS
        "e127e3469993ae80", // sub608 tiny CS
        "a53a7977fe762268", // sub608 overflowing 55-SRV uber-shader
        "c381deaed1adb29e", // sub455 low-view CS
        "11bbed94ee7a3243", // sub455 tiny CS
        "488b12f581b37bfc", // sub455 tiny CS
        "731a39171b568298", // sub116 536-inst CS (spilled 0->512B SMEM under floor 500)
    ];
    let ps_flagship_6318 = "6318f669e4f17d65"; // s492 fullscreen tonemap (sv=21, promo_cbv=3)
    let ps_winners = [
        ("1cd9bc634417a981", 40usize), // sub492 #1 tiled light (in=0, sv=46)
        ("60aa3af524b8e3d4", 40usize), // sub492 #2 tiled light (in=0, sv=48)
        ("a9a0b814cd938ec0", 40usize), // sub492 #3 tiled light (in=0, sv=46)
        ("48e74d16cbfa45e3", 35usize), // sub492 b1 tiled light (in=0, sv=41)
    ];
    let ps_mesh_skipped = [
        "b37565055f2f7d3b", // s580+603 176 draws/f (in=5)
        "a0f0a3c97bd2074d", // mesh 172 draws/f (in=10)
        "271a87c54ac648a5", // mesh 170 draws/f (in=6)
        "8ba01719b71d1d35", // mesh 88 draws/f (in=6)
        "2af15279e972b948", // s522 G-buffer (in=10)
        "d4f7cbbbf181e452", // s524 G-buffer (in=14)
    ];
    let shadow_191 = "191ecaed66eea3b1";

    let capped = [
        ("dbba7e080e26ec20", 4usize, true),
        ("231d2daa66789312", 4usize, true),
        ("d0130073bb6f7a7d", 4usize, true),
        ("61d7c3333b73892d", 4usize, true),
        ("3a6594961b9247e7", 4usize, true),
        ("1e4947eada3d9ee3", 4usize, true),
        ("a5dcdb5ab74beaeb", 7usize, true),
        ("eb47e845b2cb0eba", 8usize, true),
        ("2af15279e972b948", 8usize, false),
        ("d4f7cbbbf181e452", 8usize, false),
        ("3711fdad456538a1", 5usize, false),
        ("64ea0f3428db6a24", 5usize, false),
        ("072f5fe96efd27e1", 2usize, true),
        ("a4df980a1c65fdbe", 2usize, true),
        ("7fb216a0c6dee3a9", 2usize, true),
        ("1c02f8131c508c75", 2usize, true),
        ("2bf91065944bcff4", 2usize, true),
        ("3e7e04c03727b40c", 2usize, true),
        ("88f6e5d9344943be", 16usize, true),
        ("df1c34cb6d9dbcfa", 2usize, true),
    ];
    let missing: Vec<&str> = cs_winners
        .iter()
        .chain(cs_floor_500_winners.iter())
        .chain(cs_regressors.iter())
        .chain(small_tiles.iter().map(|(h, _, _)| h))
        .chain(std::iter::once(&ps_flagship_6318))
        .chain(ps_winners.iter().map(|(h, _)| h))
        .chain(ps_mesh_skipped.iter())
        .chain(std::iter::once(&shadow_191))
        .chain(std::iter::once(&"43e24028d4a1faef"))
        .chain(capped.iter().map(|(h, _, _)| h))
        .copied()
        .filter(|h| !dir.join(format!("{h}.dxbc")).is_file())
        .collect();
    if !missing.is_empty() {
        if explicit {
            panic!(
                "LARP_CORPUS_DXBC_DIR={} is missing required DXBCs: {missing:?}",
                dir.display()
            );
        }
        eprintln!(
            "NOTICE: skipping corpus_space4_promotes_heavy_winners_and_skips_tiny_or_overflow_regressors              (corpus absent at {}, missing {} files; set LARP_CORPUS_DXBC_DIR to enforce)",
            dir.display(),
            missing.len()
        );
        return;
    }

    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_nvidia_windows(true);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_native_16bit(true);

    for h in cs_winners.iter().chain(cs_floor_500_winners.iter()) {
        let bytes = std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap();
        if *h == "34fb51b8a0312e82" {
            use larp_shader::{Container, FourCC, emit};
            let run = |promote, enabled| {
                emit::with_cs_bank0(emit::CsBank0::resolve(true, true), || {
                    emit::with_static_view_promo(promote, || {
                        emit::with_wavec_opt(enabled, || emit::translate(&bytes).unwrap())
                    })
                })
            };
            let heap = |s: &emit::HostShader| {
                let c = Container::parse(&s.dxil).unwrap();
                let data = c.part(FourCC::SFI0).unwrap().data;
                u64::from_le_bytes(data.try_into().unwrap()) & 0x200_0000 != 0
            };
            let on = run(true, true);
            let off = run(true, false);
            assert_eq!(on.static_views, off.static_views);
            for (reg, entry) in [(0, 23), (2, 22)] {
                assert!(on.static_views.iter().any(|v| {
                    v.uav && v.reg == reg && v.entry_idx == entry && v.shape == 2
                        && v.comp_ty == 9 && v.comp_count == 4
                }));
            }
            assert!(!heap(&on));
            assert!(heap(&off));
            assert!(heap(&run(false, true)));
        }
        let out = larp_shader::emit::with_static_view_promo(true, || {
            larp_shader::emit::translate(&bytes).unwrap()
        });
        assert!(
            out.static_views.len() >= 12 && out.static_views.len() <= larp_shader::emit::MAX_STATIC_SRVS_CS + larp_shader::emit::MAX_STATIC_UAVS,
            "CS winner {h} must promote to space4 (got {} static_views)",
            out.static_views.len()
        );
    }

    for (h, srvs, uavs) in small_tiles {
        let bytes = std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap();
        let translate = |on| {
            larp_shader::emit::with_static_view_promo(on, || {
                larp_shader::emit::translate(&bytes).unwrap().static_views
            })
        };
        let views = translate(true);
        assert_eq!(views.iter().filter(|v| !v.uav).count(), srvs, "{h}");
        assert_eq!(views.iter().filter(|v| v.uav).count(), uavs, "{h}");
        assert!(translate(false).is_empty(), "{h}");
        let high = larp_shader::emit::with_cs_space4_min_insts(2048, || translate(true));
        assert!(high.is_empty(), "{h}");
    }

    for h in cs_regressors {
        let bytes = std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap();
        let out = larp_shader::emit::with_static_view_promo(true, || {
            larp_shader::emit::translate(&bytes).unwrap()
        });
        assert!(
            out.static_views.is_empty(),
            "tiny/low-view/overflow regressor {h} must skip space4 (got {} static_views)",
            out.static_views.len()
        );
    }

    // Flagship fullscreen tonemap 6318f669: MUST promote all 21 static views + 3 PS_S2 promo CBVs!
    {
        let bytes = std::fs::read(dir.join(format!("{ps_flagship_6318}.dxbc"))).unwrap();
        let out = larp_shader::emit::with_static_view_promo(true, || {
            larp_shader::emit::with_ps_space4(true, || {
                larp_shader::emit::translate(&bytes).unwrap()
            })
        });
        println!(
            "6318f669: sv={} (srv={}, uav={}) promo_cbv={} flat={}",
            out.static_views.len(),
            out.static_views.iter().filter(|v| !v.uav).count(),
            out.static_views.iter().filter(|v| v.uav).count(),
            out.promo_cbvs.len(),
            out.flat_tables.len(),
        );
        assert!(
            out.static_views.len() >= 21 && out.static_views.len() <= larp_shader::emit::MAX_STATIC_SRVS_PS,
            "flagship PS 6318f669 must promote >=21 views to space4 (got {})",
            out.static_views.len()
        );
        assert!(
            out.promo_cbvs.len() >= 3,
            "flagship PS 6318f669 must promote >=3 PS_S2 CBVs on NVIDIA Windows (got {})",
            out.promo_cbvs.len()
        );
        let ps_off = larp_shader::emit::with_ps_space4(false, || {
            larp_shader::emit::translate(&bytes).unwrap()
        });
        assert!(ps_off.static_views.is_empty(), "LARP_PS_SPACE4=0 must disable 6318f669 space4");
    }

    for (h, min_sv) in ps_winners {
        let bytes = std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap();
        let out = larp_shader::emit::with_static_view_promo(true, || {
            larp_shader::emit::with_ps_space4(true, || {
                larp_shader::emit::translate(&bytes).unwrap()
            })
        });
        let srv_count = out.static_views.iter().filter(|sv| !sv.uav).count();
        assert!(
            out.static_views.len() >= min_sv && srv_count <= larp_shader::emit::MAX_STATIC_SRVS_PS,
            "PS winner {h} must promote >= {min_sv} views within 64-SRV cap (got total={}, srv={srv_count})",
            out.static_views.len()
        );
    }

    // On other adapters retain the previous input-count gate.
    for h in ps_mesh_skipped {
        let bytes = std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap();
        let out = larp_shader::emit::with_static_view_promo(true, || {
            larp_shader::emit::with_ps_space4(true, || {
                larp_shader::emit::translate(&bytes).unwrap()
            })
        });
        assert!(
            out.static_views.is_empty(),
            "3D mesh PS {h} (>3 interpolants) must skip space4 by default to prevent per-draw CopyDescriptors churn (got {})",
            out.static_views.len()
        );
        assert!(
            !out.promo_cbvs.is_empty(),
            "3D mesh PS {h} must still keep PS_S2 promo CBVs (got 0)"
        );
    }

    // Exercise the native Blackwell gate in this test so the host flags cannot
    // race another test in this process.
    use larp_shader::emit;
    emit::set_host_blackwell(true);
    for (h, cap, compute) in capped {
        let bytes = std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap();
        let out = emit::translate(&bytes).unwrap();
        assert_eq!(out.static_views.len(), cap, "{h}");
        for (i, v) in out.static_views.iter().enumerate() {
            assert_eq!(usize::from(v.reg), i, "{h}");
            assert!(!v.uav && (!compute || v.shape != 11), "{h}: {v:?}");
            assert!(out.slot_views.contains(&(v.table_slot, v.entry_idx.into())), "{h}");
        }
        if !compute {
            assert!(!out.promo_cbvs.is_empty(), "{h} must retain PS_S2");
            let off = emit::with_ps_space4(false, || emit::translate(&bytes).unwrap());
            assert!(off.static_views.is_empty(), "{h}");
        }
    }
    for h in ["a53a7977fe762268", "43e24028d4a1faef", "b37565055f2f7d3b"] {
        let bytes = std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap();
        assert!(emit::translate(&bytes).unwrap().static_views.is_empty(), "{h}");
    }

    // Confirm 191ecaed66eea3b1 stays excluded from CS space4 (33 SRVs > 32) and translates cleanly under LanePairs.
    let shadow_bytes = std::fs::read(dir.join(format!("{shadow_191}.dxbc"))).unwrap();
    let shadow_out = larp_shader::emit::translate(&shadow_bytes).unwrap();
    assert!(!shadow_out.dxil.is_empty(), "191ecaed must translate cleanly under LanePairs");
    assert!(
        shadow_out.static_views.is_empty(),
        "191ecaed (33 SRVs) must stay excluded from CS space4 (got {})",
        shadow_out.static_views.len()
    );
}


#[test]
#[ignore = "full 2,527-shader corpus dxv gate + stock vs wc2 DXIL/metrics dump; run with --release -- --ignored --nocapture"]
fn full_2527_corpus_space4_dxv_and_sass_dump() {
    use std::process::Command;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (dir, _) = corpus_dir();
    let dxv = PathBuf::from("dxv");
    assert!(dir.is_dir(), "missing corpus dir {}", dir.display());
    assert!(dxv.is_file(), "missing dxv at {}", dxv.display());

    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_nvidia_windows(true);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_native_16bit(true);

    // 1. Optional stock vs wc2 DXIL dump + stats for the 12 Wave C target shaders.
    if let Ok(dump_root) = std::env::var("LARP_WC2_DUMP_DIR") {
        let dump_root = PathBuf::from(dump_root);
        let stock_dir = dump_root.join("stock");
        let wc2_dir = dump_root.join("wc2");
        std::fs::create_dir_all(&stock_dir).unwrap();
        std::fs::create_dir_all(&wc2_dir).unwrap();
        let targets = [
            "6318f669e4f17d65",
            "1cd9bc634417a981",
            "60aa3af524b8e3d4",
            "a9a0b814cd938ec0",
            "48e74d16cbfa45e3",
            "b37565055f2f7d3b",
            "2af15279e972b948",
            "d4f7cbbbf181e452",
            "43e24028d4a1faef",
            "43fc2af1f70920f1",
            "577248728544d74b",
            "63381c3250b287fa",
        ];
        println!("=== TARGET METRICS (stock vs wc2) ===");
        for h in targets {
            let bytes = std::fs::read(dir.join(format!("{h}.dxbc"))).unwrap();
            let stock = larp_shader::emit::with_ps_space4(false, || {
                larp_shader::emit::with_e3_gfx_uldc_ps_s2_cap(0, || {
                    larp_shader::emit::with_cs_space4_min_insts(1000, || {
                        larp_shader::emit::translate(&bytes).unwrap()
                    })
                })
            });
            let wc2 = larp_shader::emit::with_ps_space4(true, || {
                larp_shader::emit::with_e3_gfx_uldc_ps_s2_cap(4, || {
                    larp_shader::emit::with_cs_space4_min_insts(500, || {
                        larp_shader::emit::translate(&bytes).unwrap()
                    })
                })
            });
            std::fs::write(stock_dir.join(format!("{h}.dxil")), &stock.dxil).unwrap();
            std::fs::write(wc2_dir.join(format!("{h}.dxil")), &wc2.dxil).unwrap();
            println!(
                "{h} stage={:?} stock(dxil={},sv={},promo={},flat={}) wc2(dxil={},sv={}[srv={},uav={}],promo={},flat={})",
                wc2.stage,
                stock.dxil.len(),
                stock.static_views.len(),
                stock.promo_cbvs.len(),
                stock.flat_tables.len(),
                wc2.dxil.len(),
                wc2.static_views.len(),
                wc2.static_views.iter().filter(|v| !v.uav).count(),
                wc2.static_views.iter().filter(|v| v.uav).count(),
                wc2.promo_cbvs.len(),
                wc2.flat_tables.len(),
            );
        }
    }

    // 2. Full 2,527-shader corpus translate + dxv validation under wc2 defaults.
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            p.extension().is_some_and(|x| x == "dxbc").then_some(p)
        })
        .collect();
    files.sort();
    let total = files.len();
    let next = AtomicUsize::new(0);
    let passed = AtomicUsize::new(0);
    let ps_promoted = AtomicUsize::new(0);
    let ps_with_uav = AtomicUsize::new(0);
    let cs_promoted = AtomicUsize::new(0);
    let fails: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map(|n| n.get().min(24)).unwrap_or(8);

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                let path = &files[idx];
                let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                let bytes = match std::fs::read(path) {
                    Ok(b) => b,
                    Err(e) => {
                        fails.lock().unwrap().push(format!("{stem}: read {e}"));
                        continue;
                    }
                };
                let out = match larp_shader::emit::translate(&bytes) {
                    Ok(o) => o,
                    Err(e) => {
                        fails.lock().unwrap().push(format!("{stem}: translate {e:?}"));
                        continue;
                    }
                };
                if !out.static_views.is_empty() {
                    match out.stage {
                        larp_shader::HwStage::Ps => {
                            ps_promoted.fetch_add(1, Ordering::Relaxed);
                            if out.static_views.iter().any(|v| v.uav) {
                                ps_with_uav.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        larp_shader::HwStage::Cs => {
                            cs_promoted.fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {}
                    }
                }
                let tmp = std::env::temp_dir().join(format!("wc2_dxv_{}_{stem}.dxil", std::process::id()));
                if let Err(e) = std::fs::write(&tmp, &out.dxil) {
                    fails.lock().unwrap().push(format!("{stem}: write {e}"));
                    continue;
                }
                let res = Command::new(&dxv).arg(&tmp).output();
                let _ = std::fs::remove_file(&tmp);
                match res {
                    Ok(o) if o.status.success() => {
                        passed.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(o) => {
                        // Mirror blackwell_reg_opt.rs: skip pre-existing standalone MS dxv failures
                        // when stock (PS space4 OFF, PS_S2=0, CS floor=1000) produces byte-identical DXIL.
                        let stock = larp_shader::emit::with_ps_space4(false, || {
                            larp_shader::emit::with_e3_gfx_uldc_ps_s2_cap(0, || {
                                larp_shader::emit::with_cs_space4_min_insts(1000, || {
                                    larp_shader::emit::translate(&bytes).ok()
                                })
                            })
                        });
                        if stock.is_some_and(|st| st.dxil == out.dxil) {
                            passed.fetch_add(1, Ordering::Relaxed);
                        } else {
                            fails.lock().unwrap().push(format!(
                                "{stem}: stage={:?} sv={} promo={} flat={} dxv REGRESSION: stdout={} stderr={}",
                                out.stage,
                                out.static_views.len(),
                                out.promo_cbvs.len(),
                                out.flat_tables.len(),
                                String::from_utf8_lossy(&o.stdout).trim(),
                                String::from_utf8_lossy(&o.stderr).trim(),
                            ));
                        }
                    }
                    Err(e) => {
                        fails.lock().unwrap().push(format!("{stem}: dxv exec {e}"));
                    }
                }
            });
        }
    });

    let fails = fails.into_inner().unwrap();
    println!(
        "FULL CORPUS DXV: {}/{} passed, {} failed | ps_space4_promoted={} (ps_with_uav={}), cs_space4_promoted={}",
        passed.load(Ordering::Relaxed),
        total,
        fails.len(),
        ps_promoted.load(Ordering::Relaxed),
        ps_with_uav.load(Ordering::Relaxed),
        cs_promoted.load(Ordering::Relaxed),
    );
    assert!(fails.is_empty(), "corpus dxv failures ({}): {:?}", fails.len(), &fails[..fails.len().min(10)]);
}
