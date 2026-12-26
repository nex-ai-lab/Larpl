use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[allow(dead_code)]
#[path = "../build_normalize.rs"]
mod normalize;

fn source_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            source_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()).is_some_and(|e| matches!(e, "rs" | "ll")) {
            out.push(path);
        }
    }
}

fn all_sources() -> BTreeMap<String, String> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    source_files(&src, &mut files);
    files
        .iter()
        .map(|path| {
            let name = path.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/");
            (name, std::fs::read_to_string(path).unwrap())
        })
        .collect()
}

fn translator_files() -> impl Iterator<Item = &'static str> {
    larp_shader::sources().iter().chain(larp_shader::scoped_sources()).copied()
}

fn translator_digest(files: &BTreeMap<String, String>) -> [u8; 32] {
    let listed = larp_shader::sources().iter().map(|&n| (n, files[n].as_str()));
    *blake3::hash(&normalize::digest_input(normalize::TRANSLATOR_DOMAIN, listed)).as_bytes()
}

fn test_only_modules(name: &str, text: &str) -> Vec<String> {
    let dir = match name.strip_suffix(".rs") {
        Some("lib") => String::new(),
        Some(stem) if stem.ends_with("/mod") => stem.trim_end_matches("mod").to_owned(),
        Some(stem) => format!("{stem}/"),
        None => return Vec::new(),
    };
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    lines
        .windows(2)
        .filter(|w| w[0] == "#[cfg(test)]")
        .filter_map(|w| w[1].strip_prefix("mod ")?.strip_suffix(';'))
        .map(|module| format!("{dir}{module}.rs"))
        .collect()
}

fn literal_after(tokens: &[String], pattern: &[&str]) -> Vec<String> {
    tokens
        .windows(pattern.len() + 1)
        .filter(|w| w.iter().zip(pattern).all(|(t, p)| t == p))
        .filter_map(|w| Some(w[pattern.len()].strip_prefix('"')?.strip_suffix('"')?.to_owned()))
        .collect()
}

fn include_targets(tokens: &[String]) -> impl Iterator<Item = String> {
    literal_after(tokens, &["include", "!", "("])
        .into_iter()
        .chain(literal_after(tokens, &["include_str", "!", "("]))
}

fn resolve(from: &str, target: &str) -> String {
    let mut parts: Vec<&str> = from.split('/').collect();
    parts.pop();
    for piece in target.split('/') {
        match piece {
            ".." => {
                parts.pop();
            }
            "." => {}
            p => parts.push(p),
        }
    }
    parts.join("/")
}

#[test]
fn every_source_file_sits_in_exactly_one_list() {
    let files = all_sources();
    let lists = [
        ("sources", larp_shader::sources()),
        ("scoped_sources", larp_shader::scoped_sources()),
        ("data_sources", larp_shader::data_sources()),
        ("aux_sources", larp_shader::aux_sources()),
    ];
    for (list, names) in lists {
        let unique: BTreeSet<&str> = names.iter().copied().collect();
        assert_eq!(unique.len(), names.len(), "{list} holds an entry twice");
        for name in names {
            assert!(files.contains_key(*name), "{list} names {name}, which is not under src/");
        }
    }
    for name in files.keys() {
        let homes: Vec<&str> = lists.iter().filter(|(_, n)| n.contains(&name.as_str())).map(|(l, _)| *l).collect();
        assert_eq!(homes.len(), 1, "{name} must sit in exactly one list, found {homes:?}");
    }
}

#[test]
fn test_only_modules_are_aux_sources() {
    let files = all_sources();
    let tests: BTreeSet<String> = files.iter().flat_map(|(name, text)| test_only_modules(name, text)).collect();
    assert!(tests.contains("emit/buffer_tests.rs") && tests.contains("ir/tests.rs"), "{tests:?}");
    for name in &tests {
        assert!(larp_shader::aux_sources().contains(&name.as_str()), "{name} is test-only but not aux");
    }
}

#[test]
fn include_targets_are_data_and_path_modules_are_translator_code() {
    let files = all_sources();
    let data = larp_shader::data_sources();
    let rust_inputs = || translator_files().chain(data.iter().copied().filter(|name| name.ends_with(".rs")));
    for name in rust_inputs() {
        let tokens = normalize::code_tokens(&files[name]);
        for target in include_targets(&tokens) {
            let target = resolve(name, &target);
            assert!(data.contains(&target.as_str()), "{name} includes {target}, which is not a data source");
        }
        for target in literal_after(&tokens, &["#", "[", "path", "="]) {
            let target = resolve(name, &target);
            assert!(
                translator_files().any(|n| n == target),
                "{name} takes module {target}, which is not a translator source"
            );
        }
    }
    for name in data {
        let included = rust_inputs().any(|from| {
            let tokens = normalize::code_tokens(&files[from]);
            include_targets(&tokens).any(|target| resolve(from, &target) == *name)
        });
        assert!(included, "{name} is a data source no translator code includes");
    }
}

#[test]
fn no_translator_code_calls_host_or_validator() {
    let files = all_sources();
    for name in translator_files() {
        let tokens = normalize::code_tokens(&files[name]);
        for w in tokens.windows(2) {
            assert!(
                !(matches!(w[0].as_str(), "host" | "validator") && w[1] == "::"),
                "{name}: non-test code reaches emit::{}",
                w[0]
            );
        }
    }
}

#[test]
fn no_location_macros_in_translator_code() {
    let files = all_sources();
    for name in translator_files() {
        let tokens = normalize::code_tokens(&files[name]);
        assert!(!tokens.iter().any(|t| t == "track_caller"), "{name}: #[track_caller]");
        for w in tokens.windows(2) {
            assert!(
                !(matches!(w[0].as_str(), "line" | "file" | "column") && w[1] == "!"),
                "{name}: {}!() in non-test code",
                w[0]
            );
        }
    }
}

#[test]
fn translator_digests_match_the_normalized_sources_on_disk() {
    let files = all_sources();
    assert_eq!(translator_digest(&files), larp_shader::TRANSLATOR_DIGEST);
    let scoped: Vec<&str> = larp_shader::SCOPED_DIGESTS.iter().map(|(n, _)| *n).collect();
    assert_eq!(scoped, larp_shader::scoped_sources());
    for (name, digest) in larp_shader::SCOPED_DIGESTS {
        let input = normalize::digest_input(normalize::SCOPED_DOMAIN, [(*name, files[*name].as_str())]);
        assert_eq!(blake3::hash(&input).as_bytes(), digest, "{name}");
    }
}

#[test]
fn comment_doc_and_test_edits_keep_the_digest_and_one_token_flips_it() {
    let files = all_sources();
    let base = translator_digest(&files);
    for name in translator_files() {
        let text = &files[name];
        let edited = format!(
            "// lead\n/// doc\n//! inner\n{text}\n/* block /* nested */ */\n#[cfg(test)]\nmod extra_tests {{\n    #[test]\n    fn extra() {{ assert_eq!(1, 1); }}\n}}\n#[test]\nfn more() {{}}\n"
        );
        assert_eq!(normalize::normalized(&edited), normalize::normalized(text), "{name}");
    }
    let mut edited = files.clone();
    edited.get_mut("lib.rs").unwrap().push_str("\n/// a new doc line\n// a new comment\n");
    assert_eq!(translator_digest(&edited), base);
    edited.get_mut("lib.rs").unwrap().push_str("\nconst _: u8 = 1;\n");
    let flipped = translator_digest(&edited);
    assert_ne!(flipped, base);
    edited.get_mut("lib.rs").unwrap().push_str("\nconst _: u8 = 2;\n");
    assert_ne!(translator_digest(&edited), flipped);
}

#[test]
fn normalization_keeps_what_compiles_and_drops_only_comments_and_tests() {
    let same = |a: &str, b: &str| normalize::normalized(a) == normalize::normalized(b);
    assert!(same("fn a()->u32{1}", "fn a() -> u32 {\n    1\n}"));
    assert!(!same("fn a() -> u32 { 1 }", "fn a() -> u32 { 2 }"));
    assert!(!same("let c = a & &b;", "let c = a && b;"));
    assert!(!same("let s = \"// kept\";", "let s = \"\";"));
    assert!(!same("let s = r#\"/* kept */\"#;", "let s = r#\"\"#;"));
    assert!(!same("fn f<'a>(x: &'a u8) -> char { 'a' }", "fn f<'a>(x: &'a u8) -> char { 'b' }"));
    assert!(!same("const X: u8 = b'a';", "const X: u8 = b'b';"));
    assert!(!same("#[cfg(not(test))] fn a() {}", ""));
    assert!(!same("#[cfg(any(test, feature = \"x\"))] fn a() {}", ""));
    assert!(same("#[cfg(test)] fn a() { 1 }", "#[cfg(test)] fn a() { 2 }"));
    assert!(same("#[cfg(test)]\nmod tests;\nfn k() {}", "fn k() {}"));
    assert!(same("#[cfg(test)]\n#[path = \"x.rs\"]\nmod x;\nfn k() {}", "fn k() {}"));
    assert!(same("struct S { a: u8, #[cfg(test)] b: u8, c: u8 }", "struct S { a: u8, c: u8 }"));
    assert!(same("fn k() { /* a /* b */ c */ }", "fn k() {}"));
    assert!(same("#[test]\nfn t() { panic!() }\nfn k() {}", "fn k() {}"));
}

#[test]
fn a_trailing_dot_float_is_one_token_apart_from_an_integer_and_a_dot() {
    let same = |a: &str, b: &str| normalize::normalized(a) == normalize::normalized(b);
    assert!(!same("m!(1.)", "m!(1 .)"));
    assert!(!same("let x = [1.];", "let x = [1 .];"));
    assert_eq!(normalize::tokens("f(1.)"), ["f", "(", "1.", ")"]);
    assert_eq!(normalize::tokens("1_000. + x"), ["1_000.", "+", "x"]);
    assert_eq!(normalize::tokens("0..n"), ["0", "..", "n"]);
    assert_eq!(normalize::tokens("1.max(2)"), ["1", ".", "max", "(", "2", ")"]);
    assert_eq!(normalize::tokens("t.0._x"), ["t", ".", "0", ".", "_x"]);
    assert_eq!(normalize::tokens("2.5. "), ["2.5", "."]);
    assert_eq!(normalize::tokens("1u8. "), ["1u8", "."]);
    assert_eq!(normalize::tokens("0x1. "), ["0x1", "."]);
}

#[test]
fn test_attributes_inside_a_macro_call_stay_in_the_digest() {
    let same = |a: &str, b: &str| normalize::normalized(a) == normalize::normalized(b);
    assert!(!same("m!(#[cfg(test)] const X: u8 = 1;);", "m!(#[cfg(test)] const X: u8 = 2;);"));
    assert!(!same("m![#[test] fn t() {}]", "m![]"));
    assert!(!same("a::m! { #[cfg(test)] fn t() { 1 } }", "a::m! { #[cfg(test)] fn t() { 2 } }"));
    assert!(same("#[cfg(test)] const X: u8 = 1;", "#[cfg(test)] const X: u8 = 2;"));
    assert!(same("fn k() { m!(1) }\n#[cfg(test)]\nmod t { fn a() {} }", "fn k() { m!(1) }"));
}

#[test]
fn a_macro_rules_body_is_kept_whole_in_the_digest() {
    let same = |a: &str, b: &str| normalize::normalized(a) == normalize::normalized(b);
    assert!(!same(
        "macro_rules! m { (#[cfg(test)] const X = 1;) => {}; }",
        "macro_rules! m { (#[cfg(test)] const X = 2;) => {}; }"
    ));
    assert!(!same("macro_rules! m { () => { #[test] fn t() {} }; }", "macro_rules! m { () => {}; }"));
    assert!(!same("macro_rules! m [ (#[cfg(test)] 1) => {} ];", "macro_rules! m [ (#[cfg(test)] 2) => {} ];"));
    assert!(same("#[cfg(test)]
macro_rules! m { () => { 1 }; }
fn k() {}", "fn k() {}"));
}

#[test]
fn a_literal_suffix_is_one_token_with_its_literal() {
    let same = |a: &str, b: &str| normalize::normalized(a) == normalize::normalized(b);
    assert!(!same("m!(\"x\"tag)", "m!(\"x\" tag)"));
    assert!(!same("m!(r#\"x\"#tag)", "m!(r#\"x\"# tag)"));
    assert!(!same("m!('x'tag)", "m!('x' tag)"));
    assert!(!same("m!(b\"x\"tag)", "m!(b\"x\" tag)"));
    assert!(!same("m!(\"x\"\u{2118})", "m!(\"x\" \u{2118})"));
    assert!(!same("m!(\"x\"\u{212E})", "m!(\"x\" \u{212E})"));
    assert!(!same("m!(\"x\"a\u{2118})", "m!(\"x\"a \u{2118})"));
    assert!(!same("m!(a\u{2118})", "m!(a \u{2118})"));
    assert_eq!(normalize::tokens("m!(\"x\"\u{2118})"), ["m", "!", "(", "\"x\"\u{2118}", ")"]);
    assert_eq!(normalize::tokens("\"x\"\u{309B}"), ["\"x\"", "\u{309B}"]);
    assert_eq!(normalize::tokens("m!(\"x\"tag)"), ["m", "!", "(", "\"x\"tag", ")"]);
    assert_eq!(normalize::tokens("f::<'a>(x)"), ["f", "::", "<", "'a", ">", "(", "x", ")"]);
    assert_eq!(normalize::tokens("'a' as u8"), ["'a'", "as", "u8"]);
}

#[test]
fn a_rules_data_edit_leaves_the_translator_digest() {
    let files = all_sources();
    let data = "emit/by_hash/sound_legacy_muls.rs";
    assert!(larp_shader::data_sources().contains(&data));
    let mut edited = files.clone();
    let text = edited.get_mut(data).unwrap();
    *text = text.replacen("&[", "&[\n    0x0123456789abcdef,", 1);
    assert_ne!(edited[data], files[data]);
    assert_eq!(translator_digest(&edited), larp_shader::TRANSLATOR_DIGEST);
}

#[test]
fn finds_test_only_modules_beside_and_below_their_parent() {
    let decl = "#[cfg(test)]\nmod tests;\n#[cfg(test)]\n    mod more;\nmod kept;\n";
    assert_eq!(test_only_modules("ir.rs", decl), ["ir/tests.rs", "ir/more.rs"]);
    assert_eq!(test_only_modules("emit/mod.rs", decl), ["emit/tests.rs", "emit/more.rs"]);
    assert_eq!(test_only_modules("lib.rs", decl), ["tests.rs", "more.rs"]);
    assert!(test_only_modules("ir.rs", "#[cfg(test)]\nmod tests {\n}\n").is_empty());
}

#[test]
fn a_tune_table_entries_edit_leaves_the_translator_digest() {
    let files = all_sources();
    let data = "emit/by_hash/tune_table_entries.rs";
    assert!(larp_shader::data_sources().contains(&data));
    let mut edited = files.clone();
    let text = edited.get_mut(data).unwrap();
    *text = text.replacen("&[", "&[\n    (0x0123_4567_89ab_cdef, TUNE_NO_PRESSURE_HOIST),", 1);
    assert_ne!(edited[data], files[data]);
    assert_eq!(translator_digest(&edited), larp_shader::TRANSLATOR_DIGEST);
}

#[test]
fn tracing_log_edits_leave_shader_cache_digest_unchanged() {
    let same = |a: &str, b: &str| {
        normalize::normalized_without_tracing(a) == normalize::normalized_without_tracing(b)
    };
    assert!(same(
        "fn open(x: u32) { tracing::info!(x, \"old log message\"); let y = x + 1; }",
        "fn open(x: u32) { tracing::warn!(val = %x, \"rewritten message {x}\"); let y = x + 1; }"
    ));
    assert!(same(
        "fn open(x: u32) { let y = x + 1; }",
        "fn open(x: u32) { tracing::debug!(x, \"added log\"); let y = x + 1; }"
    ));
    assert!(same(
        "match r { Ok(v) => v, Err(e) => { tracing::warn!(error = %e, \"msg a\"); return; } }",
        "match r { Ok(v) => v, Err(e) => { tracing::error!(\"msg b\"); return; } }"
    ));
    assert!(!same(
        "fn open(x: u32) { tracing::info!(\"msg\"); let y = x + 1; }",
        "fn open(x: u32) { tracing::info!(\"msg\"); let y = x + 2; }"
    ));
}
