const PUNCT3: [&str; 4] = ["...", "..=", "<<=", ">>="];
const PUNCT2: [&str; 20] = [
    "::", "->", "=>", "==", "!=", "<=", ">=", "&&", "||", "+=", "-=", "*=", "/=", "%=", "^=", "&=",
    "|=", "<<", ">>", "..",
];

pub const TRANSLATOR_DOMAIN: &[u8] = b"larp-translator-v1";
pub const SCOPED_DOMAIN: &[u8] = b"larp-scoped-source-v1";
pub const SELF_DOMAIN: &[u8] = b"larp-shader-cache-source-v1";

pub fn tokens(text: &str) -> Vec<String> {
    let s: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        if c.is_whitespace() || c == '\u{feff}' {
            i += 1;
        } else if c == '/' && s.get(i + 1) == Some(&'/') {
            while i < s.len() && s[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && s.get(i + 1) == Some(&'*') {
            i = block_comment_end(&s, i);
        } else {
            let end = string_end(&s, i)
                .or_else(|| char_end(&s, i))
                .map(|end| suffix_end(&s, end))
                .unwrap_or_else(|| plain_end(&s, i));
            out.push(s[i..end].iter().collect());
            i = end;
        }
    }
    out
}

fn block_comment_end(s: &[char], mut i: usize) -> usize {
    let mut depth = 0usize;
    while i < s.len() {
        if s[i] == '/' && s.get(i + 1) == Some(&'*') {
            depth += 1;
            i += 2;
        } else if s[i] == '*' && s.get(i + 1) == Some(&'/') {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return i;
            }
        } else {
            i += 1;
        }
    }
    i
}

fn string_end(s: &[char], i: usize) -> Option<usize> {
    for prefix in ["br", "cr", "r", "b", "c", ""] {
        let p: Vec<char> = prefix.chars().collect();
        if s.get(i..i + p.len()) != Some(&p[..]) {
            continue;
        }
        let mut j = i + p.len();
        if prefix.ends_with('r') {
            let hashes = s[j..].iter().take_while(|&&c| c == '#').count();
            j += hashes;
            if s.get(j) != Some(&'"') {
                continue;
            }
            let mut k = j + 1;
            while k < s.len() {
                if s[k] == '"'
                    && s[k + 1..]
                        .iter()
                        .take(hashes)
                        .filter(|&&c| c == '#')
                        .count()
                        == hashes
                {
                    return Some((k + 1 + hashes).min(s.len()));
                }
                k += 1;
            }
            return Some(s.len());
        }
        if s.get(j) != Some(&'"') {
            continue;
        }
        let mut k = j + 1;
        while k < s.len() {
            match s[k] {
                '\\' => k += 2,
                '"' => return Some(k + 1),
                _ => k += 1,
            }
        }
        return Some(s.len());
    }
    None
}

fn char_end(s: &[char], i: usize) -> Option<usize> {
    let q = if s[i] == 'b' && s.get(i + 1) == Some(&'\'') {
        i + 1
    } else {
        i
    };
    if s[q] != '\'' {
        return None;
    }
    if s.get(q + 1) == Some(&'\\') {
        let mut k = q + 3;
        while k < s.len() && s[k] != '\'' {
            k += 1;
        }
        return Some((k + 1).min(s.len()));
    }
    if s.get(q + 2) == Some(&'\'') {
        return Some(q + 3);
    }
    if q != i {
        return None;
    }
    let mut k = q + 1;
    while k < s.len() && ident_continue(s[k]) {
        k += 1;
    }
    Some(k)
}

fn ident_start(c: char) -> bool {
    c == '_' || unicode_ident::is_xid_start(c)
}

fn ident_continue(c: char) -> bool {
    unicode_ident::is_xid_continue(c)
}

fn suffix_end(s: &[char], end: usize) -> usize {
    let closed = matches!(s.get(end.wrapping_sub(1)), Some('"' | '\'' | '#'));
    if !closed || !s.get(end).is_some_and(|&c| ident_start(c)) {
        return end;
    }
    let mut k = end;
    while k < s.len() && ident_continue(s[k]) {
        k += 1;
    }
    k
}

fn plain_end(s: &[char], i: usize) -> usize {
    let word = ident_continue;
    let c = s[i];
    if c == 'r' && s.get(i + 1) == Some(&'#') && s.get(i + 2).is_some_and(|&c| ident_start(c)) {
        let mut k = i + 2;
        while k < s.len() && word(s[k]) {
            k += 1;
        }
        return k;
    }
    if c.is_ascii_digit() {
        let hex = s.get(i + 1).is_some_and(|&c| c == 'x' || c == 'X');
        let mut k = i;
        loop {
            while k < s.len() && word(s[k]) {
                k += 1;
            }
            let exponent = !hex
                && matches!(s[k - 1], 'e' | 'E')
                && s.get(k).is_some_and(|&c| c == '+' || c == '-');
            let fraction = s.get(k) == Some(&'.') && s.get(k + 1).is_some_and(char::is_ascii_digit);
            let trailing_dot = !hex
                && s.get(k) == Some(&'.')
                && !s.get(k + 1).is_some_and(|&c| c == '.' || word(c))
                && s[i..k].iter().all(|&c| c.is_ascii_digit() || c == '_');
            if exponent || fraction {
                k += 1;
            } else if trailing_dot {
                return k + 1;
            } else {
                return k;
            }
        }
    }
    if ident_start(c) {
        let mut k = i;
        while k < s.len() && word(s[k]) {
            k += 1;
        }
        return k;
    }
    for p in PUNCT3.iter().chain(PUNCT2.iter()) {
        let p: Vec<char> = p.chars().collect();
        if s.get(i..i + p.len()) == Some(&p[..]) {
            return i + p.len();
        }
    }
    i + 1
}

fn attribute_end(t: &[String], i: usize) -> Option<usize> {
    if t.get(i).map(String::as_str) != Some("#") || t.get(i + 1).map(String::as_str) != Some("[") {
        return None;
    }
    let mut depth = 0usize;
    for (k, tok) in t.iter().enumerate().skip(i + 1) {
        match tok.as_str() {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(k + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_test_attribute(t: &[String], i: usize) -> Option<usize> {
    let end = attribute_end(t, i)?;
    let inner: Vec<&str> = t[i + 2..end - 1].iter().map(String::as_str).collect();
    matches!(inner[..], ["cfg", "(", "test", ")"] | ["test"]).then_some(end)
}

fn item_end(t: &[String], mut i: usize) -> usize {
    while let Some(end) = attribute_end(t, i) {
        i = end;
    }
    let mut depth = 0usize;
    let mut braced = false;
    while i < t.len() {
        match t[i].as_str() {
            "(" | "[" | "{" => {
                if depth == 0 {
                    braced = t[i] == "{";
                }
                depth += 1;
            }
            ")" | "]" | "}" => {
                if depth == 0 {
                    return i;
                }
                depth -= 1;
                if depth == 0 && braced {
                    return i + 1;
                }
            }
            ";" | "," if depth == 0 => return i + 1,
            _ => {}
        }
        i += 1;
    }
    i
}

fn macro_call_end(t: &[String], i: usize) -> Option<usize> {
    let ident = |tok: Option<&String>| tok.is_some_and(|tok| tok.starts_with(ident_start));
    let open = if t[i] == "macro_rules" && ident(t.get(i + 2)) { i + 3 } else { i + 2 };
    let opened = matches!(t.get(open).map(String::as_str), Some("(" | "[" | "{"));
    if !ident(t.get(i)) || t.get(i + 1).map(String::as_str) != Some("!") || !opened {
        return None;
    }
    let mut depth = 0usize;
    for (k, tok) in t.iter().enumerate().skip(open) {
        match tok.as_str() {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(k + 1);
                }
            }
            _ => {}
        }
    }
    None
}

pub fn without_tests(t: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(t.len());
    let mut i = 0;
    while i < t.len() {
        if let Some(end) = macro_call_end(&t, i) {
            out.extend_from_slice(&t[i..end]);
            i = end;
            continue;
        }
        match is_test_attribute(&t, i) {
            Some(end) => i = item_end(&t, end),
            None => {
                out.push(t[i].clone());
                i += 1;
            }
        }
    }
    out
}

pub fn code_tokens(text: &str) -> Vec<String> {
    without_tests(tokens(text))
}

fn push(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend((bytes.len() as u64).to_le_bytes());
    out.extend(bytes);
}

fn tracing_call_end(t: &[String], i: usize) -> Option<usize> {
    if t.get(i).map(String::as_str) != Some("tracing")
        || t.get(i + 1).map(String::as_str) != Some("::")
        || !matches!(
            t.get(i + 2).map(String::as_str),
            Some("trace" | "debug" | "info" | "warn" | "error")
        )
        || t.get(i + 3).map(String::as_str) != Some("!")
        || !matches!(t.get(i + 4).map(String::as_str), Some("(" | "[" | "{"))
    {
        return None;
    }
    let mut depth = 0usize;
    for (k, tok) in t.iter().enumerate().skip(i + 4) {
        match tok.as_str() {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    let end = k + 1;
                    return Some(if t.get(end).map(String::as_str) == Some(";") {
                        end + 1
                    } else {
                        end
                    });
                }
            }
            _ => {}
        }
    }
    None
}

pub fn without_tracing(t: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(t.len());
    let mut i = 0;
    while i < t.len() {
        if let Some(end) = tracing_call_end(&t, i) {
            i = end;
        } else {
            out.push(t[i].clone());
            i += 1;
        }
    }
    out
}

fn encode_tokens(tokens: Vec<String>) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in tokens {
        push(&mut out, tok.as_bytes());
    }
    out
}

pub fn normalized(text: &str) -> Vec<u8> {
    encode_tokens(code_tokens(text))
}

pub fn normalized_without_tracing(text: &str) -> Vec<u8> {
    encode_tokens(without_tracing(code_tokens(text)))
}

const HOOK_SCOPES: [(&str, &str); 4] = [
    ("reflection ray noise", "emit/by_hash/rr_raw.rs"),
    ("window shader", "emit/window_rooms.rs"),
    ("probe light", "emit/by_hash/gi_probes.rs"),
    ("probe activation", "emit/by_hash/gi_probe_activation.rs"),
];

fn split_hooks(text: &str) -> (String, [String; HOOK_SCOPES.len()]) {
    let (mut shared, mut hooks) = (String::new(), std::array::from_fn(|_| String::new()));
    let mut inside = None;
    for line in text.lines() {
        let scope = |edge: &str| {
            let name = line.trim().strip_prefix(edge)?.strip_suffix(" scope")?;
            HOOK_SCOPES.iter().position(|(scope, _)| *scope == name)
        };
        if let Some(begun) = scope("// BEGIN ") {
            assert!(inside.is_none(), "nested hook scope");
            inside = Some(begun);
        } else if let Some(ended) = scope("// END ") {
            assert_eq!(inside, Some(ended), "unmatched hook scope");
            inside = None;
        } else {
            let out = inside.map_or(&mut shared, |k: usize| &mut hooks[k]);
            out.push_str(line);
            out.push('\n');
        }
    }
    assert!(inside.is_none(), "unterminated hook scope");
    (shared, hooks)
}

pub fn scoped_input<'a>(
    name: &str, text: &str, core: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Vec<u8> {
    let shared = split_hooks(text).0;
    let mut out = digest_input(SCOPED_DOMAIN, [(name, shared.as_str())]);
    if let Some(k) = HOOK_SCOPES.iter().position(|(_, module)| *module == name) {
        for (path, source) in core {
            let hooks = &split_hooks(source).1[k];
            if !hooks.is_empty() {
                push(&mut out, path.as_bytes());
                push(&mut out, &normalized(hooks));
            }
        }
    }
    out
}

fn stock_tokens(path: &str, text: &str) -> Vec<String> {
    let tokens = code_tokens(text);
    if !matches!(path, "emit/mod.rs" | "emit/by_hash.rs") {
        return tokens;
    }
    let mut stock = Vec::with_capacity(tokens.len());
    let mut at = 0;
    while at < tokens.len() {
        let suffix = &tokens[at..];
        let starts = |words: &[&str]| suffix.iter().map(String::as_str).take(words.len()).eq(words.iter().copied());
        if path == "emit/mod.rs" && starts(&["include", "!", "(", "\"distant_shadow.rs\"", ")", ";"]) {
            at += 6;
        } else if path == "emit/by_hash.rs" && starts(&["rr_distant_variant", "!", "{"]) {
            at = item_end(&tokens, at + 2);
        } else {
            stock.push(tokens[at].clone());
            at += 1;
        }
    }
    stock
}

pub fn digest_input<'a>(
    domain: &[u8],
    files: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Vec<u8> {
    let mut out = Vec::new();
    push(&mut out, domain);
    for (path, text) in files {
        push(&mut out, path.as_bytes());
        if domain == TRANSLATOR_DOMAIN {
            push(&mut out, &encode_tokens(stock_tokens(path, &split_hooks(text).0)));
        } else {
            push(&mut out, &normalized(text));
        }
    }
    out
}

pub fn digest_input_without_tracing<'a>(
    domain: &[u8],
    files: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Vec<u8> {
    let mut out = Vec::new();
    push(&mut out, domain);
    for (path, text) in files {
        push(&mut out, path.as_bytes());
        push(&mut out, &normalized_without_tracing(text));
    }
    out
}
