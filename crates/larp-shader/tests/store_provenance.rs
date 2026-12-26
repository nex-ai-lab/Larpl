use larp_shader::emit::{StoreProvenance, translate};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[path = "page_boundaries/page_boundary_input.rs"]
mod page_boundary_input;

#[test]
fn raw_memory_store_and_fault_ring_have_separate_provenance() {
    let v_mov = |dst: u32, src: u32| 0x7E00_0200 | dst << 17 | src;
    let address = [v_mov(0, 0), v_mov(1, 1)];
    let end = 0xBF81_0000;
    let null = 125 << 16;
    let lower = |words: &[u32]| {
        let mut code = address.to_vec();
        code.extend_from_slice(words);
        code.push(end);
        translate(&page_boundary_input::boundary_container(
            &code,
            6,
            4 << 1,
            [1, 1, 1],
        ))
        .unwrap()
        .store_provenance
    };
    let read = lower(&[0xDC00_8000 | 0x0D << 18, 4 << 24 | null]);
    assert_eq!(read.store_flags, StoreProvenance::STORES_FAULT_RING);
    assert!(read.accesses_resources);
    assert!(!read.writes_root_uav());
    let write = lower(&[
        v_mov(4, 129),
        v_mov(5, 129),
        0xDC00_8000 | 0x1D << 18,
        null | 4 << 8,
    ]);
    assert_eq!(
        write.store_flags,
        StoreProvenance::STORES_FAULT_RING | StoreProvenance::STORES_RAW_MEMORY_ADDR,
    );
}

fn paths(dir: &Path, extension: &str) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == extension))
        .collect();
    files.sort_unstable();
    files
}

#[test]
fn store_provenance_corpus() {
    if let Some(pack) = std::env::var_os("LARP_STORE_PROVENANCE_REPLACEMENTS") {
        let mut distribution = BTreeMap::new();
        let mut dirs = vec![PathBuf::from(pack)];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                let ty = entry.file_type().unwrap();
                let path = entry.path();
                if ty.is_dir() && entry.file_name() != "cache" {
                    dirs.push(path);
                } else if ty.is_file() && path.extension().is_some_and(|ext| ext == "dxil") {
                    let stores = StoreProvenance::scan_dxil(&std::fs::read(path).unwrap());
                    *distribution.entry(stores.store_flags).or_insert(0) += 1;
                }
            }
        }
        assert!(!distribution.is_empty());
        println!("replacement DXIL flags: {distribution:x?}");
    }
    let Some(catalog) = std::env::var_os("LARP_STORE_PROVENANCE_CORPUS") else {
        return;
    };
    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_nvidia_windows(true);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(1_000_000 - (2 + (1 << 17) + (1 << 18)));
    let files = paths(Path::new(&catalog), "dxbc");
    let next = AtomicUsize::new(0);
    let (mut distribution, mut errors) = (BTreeMap::new(), 0);
    let mut compute_examples = BTreeMap::<u16, String>::new();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..12)
            .map(|_| {
                std::thread::Builder::new()
                    .stack_size(256 << 20)
                    .spawn_scoped(scope, || {
                        let (mut counts, mut failed) = (BTreeMap::<u16, usize>::new(), 0);
                        let mut examples = BTreeMap::new();
                        while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let name = path.file_stem().unwrap().to_str().unwrap();
                            match translate(&std::fs::read(path).unwrap()) {
                                Ok(shader) => {
                                    let stores = shader.store_provenance;
                                    if matches!(name, "792af18f4ca4c474" | "369cbe906ea72764") {
                                        assert!(
                                            stores.store_flags
                                                & StoreProvenance::STORES_FIXED_TABLE_BUF
                                                != 0,
                                            "{name}: {stores:x?}"
                                        );
                                        println!("{name}: {stores:x?}");
                                    }
                                    if shader.stage == larp_shader::HwStage::Cs {
                                        examples
                                            .entry(stores.store_flags)
                                            .or_insert_with(|| name.to_owned());
                                    }
                                    *counts.entry(stores.store_flags).or_default() += 1;
                                }
                                Err(error) => {
                                    if matches!(name, "792af18f4ca4c474" | "369cbe906ea72764") {
                                        panic!("{name}: {error}");
                                    }
                                    failed += 1;
                                }
                            }
                        }
                        (counts, failed, examples)
                    })
                    .unwrap()
            })
            .collect();
        for worker in workers {
            let (counts, failed, examples) = worker.join().unwrap();
            for (flags, name) in examples {
                compute_examples
                    .entry(flags)
                    .and_modify(|first| {
                        if name < *first {
                            first.clone_from(&name);
                        }
                    })
                    .or_insert(name);
            }
            errors += failed;
            for (flags, count) in counts {
                *distribution.entry(flags).or_insert(0) += count;
            }
        }
    });
    assert!(!distribution.is_empty());
    assert_eq!(distribution.values().sum::<usize>() + errors, files.len());
    println!("first compute hash per flag set: {compute_examples:x?}");
    println!(
        "translated catalog flags ({} inputs, {errors} translation errors): {distribution:x?}",
        files.len()
    );
}
