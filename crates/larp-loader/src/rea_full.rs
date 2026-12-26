use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};

pub(crate) const SCHEMA: &str = "rea_full_v1";

pub(crate) struct Module {
    pub name: String,
    pub path: String,
    pub base: usize,
    pub size: usize,
}

pub(crate) struct ScoreStamp<'a> {
    pub source: &'a str,
    pub partition: &'a str,
    pub start_qpc: i64,
    pub end_qpc: i64,
}

pub(crate) struct Header<'a> {
    pub ticks: u64,
    pub window: &'a str,
    pub score: Option<ScoreStamp<'a>>,
    pub window_qpc: (i64, i64),
    pub window_samples: u64,
    pub qpc_frequency: i64,
    pub active_samples: u64,
    pub wait_samples: u64,
    pub sampled_active: u64,
    pub sampled_wait: u64,
    pub active_cycles: u64,
    pub game: (usize, usize),
    pub host: (usize, usize),
    pub modules: &'a [Module],
}

pub(crate) struct WaitChain<'a> {
    pub tid: u32,
    pub stub: &'a str,
    pub stack: &'a [String],
    pub samples: u64,
    pub phase_sum: u64,
}

pub(crate) struct Origin<'a> {
    pub pc: usize,
    pub symbol: Option<&'a str>,
}

pub(crate) struct FullDump {
    out: String,
    active_cycles: u64,
    wait_total: u64,
    wait_edges: BTreeMap<(String, String), u64>,
}

pub(crate) fn path_for(summary: &Path) -> PathBuf {
    let mut path = summary.as_os_str().to_owned();
    path.push(".full.jsonl");
    PathBuf::from(path)
}

pub(crate) fn write_atomically(path: &Path, text: &str) -> io::Result<()> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let staging = path.with_file_name(format!(".{name}.tmp"));
    std::fs::write(&staging, text)?;
    std::fs::rename(&staging, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&staging);
    })
}

pub(crate) fn split_locus(locus: &str) -> (&str, Option<u64>) {
    if let Some((module, offset)) = locus.rsplit_once('+')
        && let Some(hex) = offset.strip_prefix("0x")
        && let Ok(rva) = u64::from_str_radix(hex, 16)
    {
        return (module, Some(rva));
    }
    match locus.split_once('!') {
        Some((module, _)) => (module, None),
        None => ("unknown", None),
    }
}

impl FullDump {
    pub fn new(header: &Header) -> Self {
        let active_cycles = header.active_cycles.max(1);
        let mut out = String::with_capacity(1 << 20);
        let cores = if header.ticks == 0 {
            0.0
        } else {
            header.active_samples as f64 / header.ticks as f64
        };
        let score = header.score.as_ref().map_or_else(String::new, |score| {
            format!(
                "\"score_mark_source\":\"{}\",\"score_partition\":\"{}\",\"score_start_qpc\":{},\"score_end_qpc\":{},",
                score.source, score.partition, score.start_qpc, score.end_qpc
            )
        });
        let _ = write!(
            out,
            "{{\"type\":\"capture\",\"schema\":\"{SCHEMA}\",\"window\":\"{}\",{score}\"window_start_qpc\":{},\"window_end_qpc\":{},\"window_samples\":{},\"qpc_frequency\":{},\"total_ticks\":{},\"total_active_samples\":{},\"total_wait_samples\":{},\"sampled_active_samples\":{},\"sampled_wait_samples\":{},\"total_active_cycles\":{active_cycles},\"active_thread_equivalents\":{cores:.6},\"active_cores\":{cores:.6},\"game\":{},\"host\":{},\"modules\":[",
            header.window,
            header.window_qpc.0,
            header.window_qpc.1,
            header.window_samples,
            header.qpc_frequency,
            header.ticks,
            header.active_samples,
            header.wait_samples,
            header.sampled_active,
            header.sampled_wait,
            span(header.game),
            span(header.host),
        );
        for (i, module) in header.modules.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_str(&mut out, &module.name);
            out.push_str(",\"path\":");
            push_str(&mut out, &module.path);
            let _ = write!(
                out,
                ",\"base\":\"{:#x}\",\"size\":{}}}",
                module.base, module.size
            );
        }
        out.push_str("]}\n");
        Self {
            out,
            active_cycles,
            wait_total: header.sampled_wait.max(1),
            wait_edges: BTreeMap::new(),
        }
    }

    pub fn metric(
        &mut self,
        kind: &str,
        locus: &str,
        samples: u64,
        cycles: u64,
        threads: &[(u32, u64)],
    ) {
        self.metric_row(kind, locus, None, samples, cycles, threads);
    }

    pub fn pc_metric(
        &mut self,
        kind: &str,
        locus: &str,
        origin: &Origin,
        samples: u64,
        cycles: u64,
        threads: &[(u32, u64)],
    ) {
        self.metric_row(kind, locus, Some(origin), samples, cycles, threads);
    }

    fn metric_row(
        &mut self,
        kind: &str,
        locus: &str,
        origin: Option<&Origin>,
        samples: u64,
        cycles: u64,
        threads: &[(u32, u64)],
    ) {
        let out = &mut self.out;
        let _ = write!(
            out,
            "{{\"type\":\"metric\",\"metric_kind\":\"{kind}\",\"func_key\":"
        );
        push_str(out, locus);
        push_location(out, "", locus);
        if let Some(origin) = origin {
            let _ = write!(out, ",\"pc\":\"{:#x}\",\"symbol\":", origin.pc);
            match origin.symbol {
                Some(symbol) => push_str(out, symbol),
                None => out.push_str("null"),
            }
        }
        let _ = write!(
            out,
            ",\"samples\":{samples},\"cycles\":{cycles},\"cyc_pct\":{:.6},\"top_threads_json\":{{",
            pct(cycles, self.active_cycles)
        );
        for (i, (tid, count)) in threads.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"T{tid}\":{count}");
        }
        out.push_str("}}\n");
    }

    pub fn wait(&mut self, chain: &WaitChain) {
        let locus = chain
            .stack
            .iter()
            .find(|frame| frame.to_ascii_uppercase().starts_with("GAME+"))
            .map_or(chain.stub, String::as_str);
        let mean_ms = chain.phase_sum as f64 / chain.samples.max(1) as f64;
        let out = &mut self.out;
        out.push_str("{\"type\":\"metric\",\"metric_kind\":\"wait\",\"func_key\":");
        push_str(out, locus);
        push_location(out, "", locus);
        let _ = write!(
            out,
            ",\"samples\":{},\"cyc_pct\":{:.6},\"mean_ms\":{mean_ms:.6},\"top_threads_json\":[{{\"thread\":\"T{}\",\"stub\":",
            chain.samples,
            pct(chain.samples, self.wait_total),
            chain.tid,
        );
        push_str(out, chain.stub);
        out.push_str(",\"stack\":[");
        for (i, frame) in chain.stack.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_str(out, frame);
        }
        let _ = writeln!(
            out,
            "],\"samples\":{},\"mean_ms\":{mean_ms:.6}}}]}}",
            chain.samples
        );

        let mut callee = chain.stub;
        for caller in chain.stack {
            *self
                .wait_edges
                .entry((caller.clone(), callee.to_owned()))
                .or_insert(0) += chain.samples;
            callee = caller;
        }
    }

    pub fn cpu_edge(&mut self, caller: &str, callee: &str, samples: u64, cycles: u64) {
        let pct = format!("{:.6}", pct(cycles, self.active_cycles));
        self.edge("cpu", caller, callee, samples, &pct);
    }

    pub fn finish(mut self) -> String {
        for ((caller, callee), samples) in std::mem::take(&mut self.wait_edges) {
            self.edge("wait", &caller, &callee, samples, "null");
        }
        self.out
    }

    fn edge(&mut self, source: &str, caller: &str, callee: &str, samples: u64, cyc_pct: &str) {
        let out = &mut self.out;
        let _ = write!(
            out,
            "{{\"type\":\"edge\",\"source\":\"{source}\",\"caller_key\":"
        );
        push_str(out, caller);
        out.push_str(",\"callee_key\":");
        push_str(out, callee);
        push_location(out, "caller_", caller);
        push_location(out, "callee_", callee);
        let _ = writeln!(out, ",\"samples\":{samples},\"cyc_pct\":{cyc_pct}}}");
    }
}

fn pct(part: u64, whole: u64) -> f64 {
    part as f64 * 100.0 / whole.max(1) as f64
}

fn span((base, size): (usize, usize)) -> String {
    format!("{{\"base\":\"{base:#x}\",\"size\":{size}}}")
}

fn push_location(out: &mut String, prefix: &str, locus: &str) {
    let (module, rva) = split_locus(locus);
    let _ = write!(out, ",\"{prefix}module\":");
    push_str(out, module);
    match rva {
        Some(rva) => {
            let _ = write!(out, ",\"{prefix}rva\":{rva}");
        }
        None => {
            let _ = write!(out, ",\"{prefix}rva\":null");
        }
    }
}

fn push_str(out: &mut String, text: &str) {
    out.push('"');
    if !text.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
        out.push_str(text);
        out.push('"');
        return;
    }
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    pub(crate) enum Json {
        Null,
        Bool(bool),
        Number(f64),
        Text(String),
        List(Vec<Json>),
        Object(Vec<(String, Json)>),
    }

    impl Json {
        pub(crate) fn get(&self, key: &str) -> Option<&Json> {
            match self {
                Json::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }

        pub(crate) fn text(&self, key: &str) -> &str {
            match self.get(key) {
                Some(Json::Text(text)) => text,
                other => panic!("{key} is not text: {other:?}"),
            }
        }

        pub(crate) fn number(&self, key: &str) -> f64 {
            match self.get(key) {
                Some(Json::Number(n)) => *n,
                other => panic!("{key} is not a number: {other:?}"),
            }
        }
    }

    pub(crate) fn parse_json(line: &str) -> Json {
        let mut parser = Parser {
            bytes: line.as_bytes(),
            at: 0,
        };
        let value = parser.value();
        parser.space();
        assert_eq!(parser.at, parser.bytes.len(), "trailing bytes in {line}");
        value
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl Parser<'_> {
        fn space(&mut self) {
            while self
                .bytes
                .get(self.at)
                .is_some_and(|b| b" \t\r\n".contains(b))
            {
                self.at += 1;
            }
        }

        fn eat(&mut self, byte: u8) {
            assert_eq!(
                self.bytes.get(self.at),
                Some(&byte),
                "expected {} at {}",
                byte as char,
                self.at
            );
            self.at += 1;
        }

        fn literal(&mut self, word: &str, value: Json) -> Json {
            assert!(
                self.bytes[self.at..].starts_with(word.as_bytes()),
                "bad literal at {}",
                self.at
            );
            self.at += word.len();
            value
        }

        fn value(&mut self) -> Json {
            self.space();
            match self.bytes.get(self.at).copied() {
                Some(b'{') => self.object(),
                Some(b'[') => self.list(),
                Some(b'"') => Json::Text(self.string()),
                Some(b'n') => self.literal("null", Json::Null),
                Some(b't') => self.literal("true", Json::Bool(true)),
                Some(b'f') => self.literal("false", Json::Bool(false)),
                Some(b'-' | b'0'..=b'9') => self.number(),
                other => panic!("unexpected {other:?} at {}", self.at),
            }
        }

        fn object(&mut self) -> Json {
            self.eat(b'{');
            let mut fields = Vec::new();
            self.space();
            if self.bytes.get(self.at) == Some(&b'}') {
                self.at += 1;
                return Json::Object(fields);
            }
            loop {
                self.space();
                let key = self.string();
                assert!(fields.iter().all(|(k, _)| *k != key), "duplicate key {key}");
                self.space();
                self.eat(b':');
                fields.push((key, self.value()));
                self.space();
                if self.bytes.get(self.at) == Some(&b',') {
                    self.at += 1;
                } else {
                    self.eat(b'}');
                    return Json::Object(fields);
                }
            }
        }

        fn list(&mut self) -> Json {
            self.eat(b'[');
            let mut items = Vec::new();
            self.space();
            if self.bytes.get(self.at) == Some(&b']') {
                self.at += 1;
                return Json::List(items);
            }
            loop {
                items.push(self.value());
                self.space();
                if self.bytes.get(self.at) == Some(&b',') {
                    self.at += 1;
                } else {
                    self.eat(b']');
                    return Json::List(items);
                }
            }
        }

        fn string(&mut self) -> String {
            self.eat(b'"');
            let mut text = String::new();
            loop {
                let byte = self.bytes[self.at];
                self.at += 1;
                match byte {
                    b'"' => return text,
                    b'\\' => {
                        let escape = self.bytes[self.at];
                        self.at += 1;
                        match escape {
                            b'"' => text.push('"'),
                            b'\\' => text.push('\\'),
                            b'/' => text.push('/'),
                            b'n' => text.push('\n'),
                            b'r' => text.push('\r'),
                            b't' => text.push('\t'),
                            b'b' => text.push('\u{8}'),
                            b'f' => text.push('\u{c}'),
                            b'u' => {
                                let hex =
                                    std::str::from_utf8(&self.bytes[self.at..self.at + 4]).unwrap();
                                self.at += 4;
                                text.push(
                                    char::from_u32(u32::from_str_radix(hex, 16).unwrap()).unwrap(),
                                );
                            }
                            other => panic!("bad escape {}", other as char),
                        }
                    }
                    0..0x20 => panic!("raw control byte {byte:#x} in string"),
                    _ => {
                        let start = self.at - 1;
                        let len = match byte {
                            0x00..0x80 => 1,
                            0xc0..0xe0 => 2,
                            0xe0..0xf0 => 3,
                            _ => 4,
                        };
                        text.push_str(
                            std::str::from_utf8(&self.bytes[start..start + len]).unwrap(),
                        );
                        self.at = start + len;
                    }
                }
            }
        }

        fn number(&mut self) -> Json {
            let start = self.at;
            if self.bytes[self.at] == b'-' {
                self.at += 1;
            }
            let int_start = self.at;
            while self.bytes.get(self.at).is_some_and(u8::is_ascii_digit) {
                self.at += 1;
            }
            let int = &self.bytes[int_start..self.at];
            assert!(
                !int.is_empty() && (int == b"0" || int[0] != b'0'),
                "bad integer at {start}"
            );
            if self.bytes.get(self.at) == Some(&b'.') {
                self.at += 1;
                let frac = self.at;
                while self.bytes.get(self.at).is_some_and(u8::is_ascii_digit) {
                    self.at += 1;
                }
                assert!(self.at > frac, "bad fraction at {start}");
            }
            let text = std::str::from_utf8(&self.bytes[start..self.at]).unwrap();
            Json::Number(text.parse().unwrap())
        }
    }

    fn header(modules: &[Module]) -> Header<'_> {
        Header {
            ticks: 400,
            window: "whole_boot",
            score: None,
            window_qpc: (70, 7_000),
            window_samples: 1_200,
            qpc_frequency: 10_000_000,
            active_samples: 900,
            wait_samples: 300,
            sampled_active: 1_000,
            sampled_wait: 400,
            active_cycles: 2_000,
            game: (0x1400_0000, 0x800_0000),
            host: (0x7ff6_0000_0000, 0x40_0000),
            modules,
        }
    }

    fn lines(text: &str) -> Vec<Json> {
        assert!(text.ends_with('\n'));
        text.lines().map(parse_json).collect()
    }

    #[test]
    fn the_header_carries_totals_and_every_module() {
        let modules = [Module {
            name: "nvwgf2umx.dll".into(),
            path: r#"C:\Windows\System32\Driver"Store\nvwgf2umx.dll"#.into(),
            base: 0x7ffd_1000_0000,
            size: 0x1234,
        }];
        let rows = lines(&FullDump::new(&header(&modules)).finish());
        assert_eq!(rows.len(), 1);
        let head = &rows[0];
        assert_eq!(head.text("type"), "capture");
        assert_eq!(head.text("schema"), SCHEMA);
        assert_eq!(head.number("total_ticks"), 400.0);
        assert_eq!(head.number("total_active_samples"), 900.0);
        assert_eq!(head.number("total_wait_samples"), 300.0);
        assert_eq!(head.number("sampled_active_samples"), 1_000.0);
        assert_eq!(head.number("sampled_wait_samples"), 400.0);
        assert_eq!(head.number("active_thread_equivalents"), 2.25);
        assert_eq!(head.number("active_cores"), 2.25);
        assert_eq!(head.get("game").unwrap().text("base"), "0x14000000");
        let Some(Json::List(listed)) = head.get("modules") else {
            panic!("no modules")
        };
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].text("path"), modules[0].path);
        assert_eq!(listed[0].text("base"), "0x7ffd10000000");
        assert_eq!(listed[0].number("size"), f64::from(0x1234));
    }

    #[test]
    fn every_row_is_kept_past_the_text_caps() {
        let mut dump = FullDump::new(&header(&[]));
        for i in 0..500u64 {
            dump.metric(
                "self",
                &format!("GAME+{:#x}", 0x1000 + i),
                1,
                i + 1,
                &[(7, 1)],
            );
            dump.metric(
                "incl",
                &format!("native_vi_runtime.dll+{:#x}", 0x2000 + i),
                1,
                i + 1,
                &[(7, 1)],
            );
            dump.cpu_edge(
                &format!("GAME+{:#x}", 0x9000 + i),
                "nvwgf2umx.dll+0x40",
                1,
                1,
            );
        }
        let rows = lines(&dump.finish());
        let kinds = |kind: &str| rows.iter().filter(|r| r.text("type") == kind).count();
        assert_eq!(kinds("metric"), 1000);
        let incl: Vec<&Json> = rows
            .iter()
            .filter(|r| r.get("metric_kind").is_some() && r.text("metric_kind") == "incl")
            .collect();
        assert_eq!(incl.len(), 500);
        assert!(
            incl.iter()
                .all(|r| r.text("module") == "native_vi_runtime.dll")
        );
        assert_eq!(incl[499].number("rva"), f64::from(0x2000 + 499));
        assert_eq!(kinds("edge"), 500);
        let edge = rows.last().unwrap();
        assert_eq!(edge.text("caller_module"), "GAME");
        assert_eq!(edge.number("caller_rva"), f64::from(0x9000 + 499));
        assert_eq!(edge.text("callee_module"), "nvwgf2umx.dll");
        assert_eq!(edge.number("callee_rva"), f64::from(0x40));
        assert_eq!(edge.number("cyc_pct"), 0.05);
    }

    #[test]
    fn metric_rows_match_the_perf_db_contract() {
        let mut dump = FullDump::new(&header(&[]));
        dump.metric("game_incl", "GAME+0x1a2b", 9, 500, &[(11, 6), (4, 3)]);
        dump.metric("self", "ntdll!NtWaitForSingleObject", 1, 0, &[]);
        let rows = lines(&dump.finish());
        let row = &rows[1];
        assert_eq!(row.text("metric_kind"), "game_incl");
        assert_eq!(row.text("func_key"), "GAME+0x1a2b");
        assert_eq!(row.text("module"), "GAME");
        assert_eq!(row.number("rva"), f64::from(0x1a2b));
        assert_eq!(row.number("samples"), 9.0);
        assert_eq!(row.number("cyc_pct"), 25.0);
        assert_eq!(
            row.get("top_threads_json"),
            Some(&Json::Object(vec![
                ("T11".into(), Json::Number(6.0)),
                ("T4".into(), Json::Number(3.0))
            ]))
        );
        assert_eq!(rows[2].text("module"), "ntdll");
        assert_eq!(rows[2].get("rva"), Some(&Json::Null));
    }

    #[test]
    fn pc_rows_carry_their_raw_pc_and_symbol() {
        let mut dump = FullDump::new(&header(&[]));
        let stub = Origin {
            pc: 0x7ffd_2000_0105,
            symbol: Some("ntdll!NtWaitForSingleObject"),
        };
        dump.pc_metric("incl", "ntdll.dll+0x105", &stub, 2, 40, &[(7, 2)]);
        let plain = Origin {
            pc: 0x1400_1000,
            symbol: None,
        };
        dump.pc_metric("self", "GAME+0x1000", &plain, 1, 20, &[]);
        let rows = lines(&dump.finish());
        assert_eq!(rows[1].text("func_key"), "ntdll.dll+0x105");
        assert_eq!(rows[1].text("module"), "ntdll.dll");
        assert_eq!(rows[1].number("rva"), f64::from(0x105));
        assert_eq!(rows[1].text("pc"), "0x7ffd20000105");
        assert_eq!(rows[1].text("symbol"), "ntdll!NtWaitForSingleObject");
        assert_eq!(rows[1].number("samples"), 2.0);
        assert_eq!(rows[2].text("pc"), "0x14001000");
        assert_eq!(rows[2].get("symbol"), Some(&Json::Null));
    }

    #[test]
    fn wait_chains_keep_their_stack_and_feed_call_edges() {
        let mut dump = FullDump::new(&header(&[]));
        let stack = [
            "LARP+0x10".to_owned(),
            "GAME+0x200".to_owned(),
            "GAME+0x300".to_owned(),
        ];
        for samples in [3, 5] {
            dump.wait(&WaitChain {
                tid: 42,
                stub: "ntdll!NtWaitForSingleObject",
                stack: &stack,
                samples,
                phase_sum: samples * 4,
            });
        }
        let rows = lines(&dump.finish());
        let waits: Vec<&Json> = rows
            .iter()
            .filter(|r| r.get("metric_kind").is_some())
            .collect();
        assert_eq!(waits.len(), 2);
        assert_eq!(waits[0].text("func_key"), "GAME+0x200");
        assert_eq!(waits[0].number("mean_ms"), 4.0);
        assert_eq!(waits[1].number("cyc_pct"), 1.25);
        let Some(Json::List(detail)) = waits[0].get("top_threads_json") else {
            panic!("no detail")
        };
        assert_eq!(detail[0].text("thread"), "T42");
        assert_eq!(detail[0].text("stub"), "ntdll!NtWaitForSingleObject");
        let edges: Vec<(&str, &str, f64)> = rows
            .iter()
            .filter(|r| r.get("caller_key").is_some())
            .map(|r| {
                (
                    r.text("caller_key"),
                    r.text("callee_key"),
                    r.number("samples"),
                )
            })
            .collect();
        assert_eq!(
            edges,
            [
                ("GAME+0x200", "LARP+0x10", 8.0),
                ("GAME+0x300", "GAME+0x200", 8.0),
                ("LARP+0x10", "ntdll!NtWaitForSingleObject", 8.0),
            ]
        );
        assert!(
            rows.iter()
                .filter(|r| r.get("caller_key").is_some())
                .all(|r| r.get("cyc_pct") == Some(&Json::Null))
        );
    }

    #[test]
    fn strings_are_escaped() {
        let mut dump = FullDump::new(&header(&[]));
        dump.metric("self", "odd\"name\\with\ttab\u{1}+0x5", 1, 1, &[]);
        let rows = lines(&dump.finish());
        assert_eq!(rows[1].text("func_key"), "odd\"name\\with\ttab\u{1}+0x5");
        assert_eq!(rows[1].text("module"), "odd\"name\\with\ttab\u{1}");
    }

    #[test]
    fn loci_split_into_module_and_rva() {
        assert_eq!(split_locus("GAME+0x1f"), ("GAME", Some(0x1f)));
        assert_eq!(
            split_locus("vcruntime140.dll+0x10a0"),
            ("vcruntime140.dll", Some(0x10a0))
        );
        assert_eq!(
            split_locus("ntdll!RtlEnterCriticalSection"),
            ("ntdll", None)
        );
        assert_eq!(split_locus("0x7ff600001234"), ("unknown", None));
    }

    #[test]
    fn the_dump_lands_next_to_the_summary_atomically() {
        let dir = std::env::temp_dir().join(format!("rea-full-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let summary = dir.join("rea_profile.txt");
        let path = path_for(&summary);
        assert_eq!(path.file_name().unwrap(), "rea_profile.txt.full.jsonl");
        write_atomically(&path, "old\n").unwrap();
        write_atomically(&path, "new\n").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new\n");
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["rea_profile.txt.full.jsonl"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
