use std::path::{Path, PathBuf};

const HOME: &str = "det.rs";

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn names_std_hash_collection(after: &str) -> bool {
    let named = |s: &str| {
        let s = s.trim_start();
        ["HashMap", "HashSet"]
            .iter()
            .any(|n| s.strip_prefix(n).is_some_and(|rest| !rest.starts_with(is_ident)))
    };
    match after.strip_prefix('{') {
        Some(list) => list[..list.find('}').unwrap_or(list.len())].split(',').any(named),
        None => named(after),
    }
}

fn violations(source: &str) -> Vec<usize> {
    let mut lines = Vec::new();
    for (at, _) in source.match_indices("std::collections::") {
        if names_std_hash_collection(&source[at + "std::collections::".len()..]) {
            lines.push(source[..at].lines().count().max(1));
        }
    }
    for (at, _) in source.match_indices("RandomState") {
        let before = source[..at].chars().next_back();
        let after = source[at + "RandomState".len()..].chars().next();
        if !before.is_some_and(is_ident) && !after.is_some_and(is_ident) {
            lines.push(source[..at].lines().count().max(1));
        }
    }
    lines.sort_unstable();
    lines.dedup();
    lines
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn translator_never_hashes_with_a_per_process_random_seed() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let found: Vec<String> = files
        .iter()
        .filter(|p| p.strip_prefix(&src).unwrap() != Path::new(HOME))
        .flat_map(|p| {
            let rel = p.strip_prefix(&src).unwrap().display().to_string();
            violations(&std::fs::read_to_string(p).unwrap()).into_iter().map(move |l| format!("src/{rel}:{l}"))
        })
        .collect();
    assert!(
        found.is_empty(),
        "std HashMap/HashSet/RandomState iterate in a per-process random order; use larp_shader::det instead:\n{}",
        found.join("\n")
    );
}

#[test]
fn scanner_flags_every_spelling_of_a_random_state_collection() {
    for bad in [
        "use std::collections::HashMap;",
        "use std::collections::{BTreeMap, HashSet};",
        "use std::collections::{\n    HashMap,\n    BTreeSet,\n};",
        "let m: std::collections::HashMap<u32, u32> = Default::default();",
        "let s = std::collections::HashSet::<u32>::new();",
        "let r = std::hash::RandomState::new();",
        "use std::collections::hash_map::RandomState;",
    ] {
        assert_eq!(violations(bad).len(), 1, "missed: {bad}");
    }
}

#[test]
fn scanner_accepts_deterministic_collections() {
    for good in [
        "use std::collections::{BTreeMap, BTreeSet, VecDeque};",
        "use std::collections::hash_map::Entry;",
        "use crate::det::{HashMap, HashSet};",
        "let m: crate::det::HashMap<u32, u32> = Default::default();",
        "type Map<K, V> = crate::det::HashMapWith<K, V, BuildHasherDefault<Fx>>;",
        "use std::collections::HashMapLike;",
        "struct NotRandomStateful;",
    ] {
        assert!(violations(good).is_empty(), "false positive: {good}");
    }
}
