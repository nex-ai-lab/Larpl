use crate::*;
use std::ops::Range;
#[derive(Clone, Copy, Debug)]
enum Encoding {
    Utf8,
    Bom,
    Little,
    Big,
}
#[derive(Clone, Debug)]
pub struct Ini {
    encoding: Encoding,
    text: String,
}
#[derive(Debug)]
struct Entry {
    section: String,
    key: String,
    line: usize,
    value: Range<usize>,
}
fn uncomment(s: &str) -> &str {
    for (i, c) in s.char_indices() {
        if matches!(c, ';' | '#') && s[..i].ends_with(char::is_whitespace) {
            return &s[..i];
        }
    }
    s
}
impl Ini {
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn all_values(&self) -> Map<String> {
        self.entries()
            .into_iter()
            .map(|e| (e.key, self.text[e.value].to_string()))
            .collect()
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (encoding, text) = match bytes {
            [0xff, 0xfe, ..] | [0xfe, 0xff, ..] => {
                ensure!(bytes.len().is_multiple_of(2));
                let le = bytes[0] == 255;
                let words: Vec<_> = bytes[2..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|x| {
                        if le {
                            u16::from_le_bytes([x[0], x[1]])
                        } else {
                            u16::from_be_bytes([x[0], x[1]])
                        }
                    })
                    .collect();
                (
                    if le { Encoding::Little } else { Encoding::Big },
                    String::from_utf16(&words)?,
                )
            }
            [0xef, 0xbb, 0xbf, tail @ ..] => (Encoding::Bom, std::str::from_utf8(tail)?.into()),
            _ => (Encoding::Utf8, std::str::from_utf8(bytes)?.into()),
        };
        ensure!(!text.contains('\0'));
        Ok(Self { encoding, text })
    }
    pub fn encode(&self) -> Vec<u8> {
        match self.encoding {
            Encoding::Utf8 => self.text.as_bytes().to_vec(),
            Encoding::Bom => [b"\xef\xbb\xbf".as_slice(), self.text.as_bytes()].concat(),
            Encoding::Little | Encoding::Big => std::iter::once(0xfeff)
                .chain(self.text.encode_utf16())
                .flat_map(|w| {
                    if matches!(self.encoding, Encoding::Little) {
                        w.to_le_bytes()
                    } else {
                        w.to_be_bytes()
                    }
                })
                .collect(),
        }
    }
    fn entries(&self) -> Vec<Entry> {
        let mut pos = 0;
        let mut section = String::new();
        let mut out = vec![];
        for line in self.text.split_inclusive(['\n', '\r']) {
            let start = pos;
            pos += line.len();
            let trimmed = line.trim_start();
            if trimmed.starts_with([';', '#']) {
                continue;
            }
            if let Some(s) = trimmed.strip_prefix('[').and_then(|s| s.split_once(']')) {
                section = s.0.trim().to_ascii_lowercase();
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let value = v.trim_start_matches([' ', '\t']);
                let from = pos - value.len();
                let value = uncomment(v).trim();
                out.push(Entry {
                    section: section.clone(),
                    key: k.trim().to_ascii_lowercase(),
                    line: start,
                    value: from..from + value.len(),
                })
            }
        }
        out
    }
    pub fn values(&self, section: &str) -> Map<String> {
        self.entries()
            .into_iter()
            .filter(|e| e.section.eq_ignore_ascii_case(section))
            .map(|e| (e.key, self.text[e.value].to_string()))
            .collect()
    }
    /// Comment out every occurrence, so deleting the winning value never revives an older one.
    pub fn archive(&mut self, section: &str, key: &str) {
        for e in self.entries().into_iter().rev() {
            if e.section.eq_ignore_ascii_case(section) && e.key.eq_ignore_ascii_case(key) {
                self.text.insert_str(e.line, "; archived: ")
            }
        }
    }
    /// The game reads the last occurrence across sections. Remove all occurrences
    /// on reset so a shadowed value cannot become active again.
    pub fn set_game(&mut self, key: &str, value: &str) -> Result<()> {
        let entries = self.entries();
        let mut matching = entries.iter().filter(|e| e.key.eq_ignore_ascii_case(key));
        if value != "default" {
            let section = matching
                .next_back()
                .map_or("picture", |e| e.section.as_str());
            return self.set(section, key, value);
        }
        for entry in matching.rev() {
            let line = &self.text[entry.line..];
            let end = line.find(['\r', '\n']).unwrap_or(line.len());
            let comment = line[entry.value.end - entry.line..end].trim_start();
            let keep = if comment.starts_with([';', '#']) {
                comment.to_owned()
            } else {
                String::new()
            };
            let mut len = end;
            if keep.is_empty() {
                len += if line[end..].starts_with("\r\n") {
                    2
                } else {
                    usize::from(end < line.len())
                };
            }
            self.text.replace_range(entry.line..entry.line + len, &keep);
        }
        Ok(())
    }
    pub fn migrate(&mut self) {
        for e in self.entries().into_iter().rev() {
            if dormant(&e.key.to_ascii_uppercase(), true) {
                self.text.insert_str(e.line, "; archived: ")
            }
        }
    }
    pub fn set(&mut self, section: &str, key: &str, value: &str) -> Result<()> {
        ensure!(
            !section.contains(['[', ']', '\n', '\r', '\0'])
                && !key.is_empty()
                && !key.contains(['=', '\r', '\n', ';', '#', '[', '\0'])
                && !value.contains(['\r', '\n', '\0'])
                && uncomment(value) == value
                && !value.starts_with([';', '#'])
                && value == value.trim()
                && !dormant(&key.to_ascii_uppercase(), false)
        );
        if let Some(e) =
            self.entries().into_iter().rev().find(|e| {
                e.key.eq_ignore_ascii_case(key) && e.section.eq_ignore_ascii_case(section)
            })
        {
            self.text.replace_range(e.value, value)
        } else {
            let nl = if self.text.contains("\r\n") {
                "\r\n"
            } else if self.text.contains('\r') {
                "\r"
            } else {
                "\n"
            };
            let mut start = 0;
            let mut at = None;
            let mut active = section.is_empty();
            for line in self.text.split_inclusive(['\n', '\r']) {
                if let Some((name, _)) = line
                    .trim_start()
                    .strip_prefix('[')
                    .and_then(|s| s.split_once(']'))
                {
                    if active {
                        at = Some(start)
                    }
                    active = name.trim().eq_ignore_ascii_case(section)
                }
                start += line.len()
            }
            if active {
                at = Some(start)
            }
            let pos = at.unwrap_or(start);
            let prefix = if pos != 0 && !self.text[..pos].ends_with(['\n', '\r']) {
                nl
            } else {
                ""
            };
            let header = if at.is_none() {
                format!("[{section}]{nl}")
            } else {
                String::new()
            };
            self.text
                .insert_str(pos, &format!("{prefix}{header}{key} = {value}{nl}"))
        }
        ensure!(
            self.values(section)
                .get(&key.to_ascii_lowercase())
                .is_some_and(|v| v == value)
        );
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_encodings() {
        for encoding in [
            Encoding::Little,
            Encoding::Big,
            Encoding::Utf8,
            Encoding::Bom,
        ] {
            let original = Ini {
                encoding,
                text: "; 海\r\n[Display]\r\nUnknown!\r\nA = old\r\na  =  1  ; comment\r\nb=x"
                    .into(),
            };
            let mut i = Ini::decode(&original.encode()).unwrap();
            assert_eq!(i.encode(), original.encode());
            i.set("display", "a", "2").unwrap();
            assert_eq!(i.text, original.text.replace("1  ;", "2  ;"));
            i.archive("display", "a");
            assert!(!i.values("display").contains_key("a"));
        }
    }
    #[test]
    fn migration_idempotent() {
        let mut i=Ini::decode(b"; comment\nframe_cap=auto\nFrame_Pacing=1\nLARP_DESIRED_FPS=30\nmax_refresh=144\npreserve=1").unwrap();
        i.migrate();
        assert_eq!(i.values("").len(), 1);
        let prev = i.encode();
        i.migrate();
        assert_eq!(i.encode(), prev)
    }
    #[test]
    fn empty_and_invalid() {
        assert!(Ini::decode(&[255, 254, 0]).is_err());
        let mut i = Ini::decode(b"").unwrap();
        i.set("picture", "frame_rate", "60").unwrap();
        i.set("", "vsync", "off").unwrap();
        assert_eq!(i.values("")["vsync"], "off");
        assert!(i.set("", "frame_pacing", "on").is_err())
    }
}

#[test]
fn comment_boundaries() {
    let mut i = Ini::decode(b"x=D:\\#mods\\tune.json ; note\ry=a;b\r[z]\rkey=a # x\r").unwrap();
    assert_eq!(i.values("")["x"], r"D:\#mods\tune.json");
    assert_eq!(i.values("")["y"], "a;b");
    i.set("z", "key", "a;b").unwrap();
    i.set("z", "path", r"D:\#mods\tune.json").unwrap();
    assert!(
        i.text()
            .ends_with("key=a;b # x\rpath = D:\\#mods\\tune.json\r")
    );
}
