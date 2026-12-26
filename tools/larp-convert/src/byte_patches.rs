//! Installation-side verification, independent of scarlett-gut or the original title.
use super::{Pe, dword};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeSet, fs, path::Path};

#[derive(Deserialize)]
#[serde(untagged)]
enum Rva {
    Number(u32),
    Text(String),
}

impl Rva {
    fn value(&self) -> Result<u32> {
        match self {
            Self::Number(n) => Ok(*n),
            Self::Text(s) => {
                let s = s.trim();
                Ok(
                    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                        u32::from_str_radix(h, 16)?
                    } else {
                        s.parse()?
                    },
                )
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    name: String,
    rva: Rva,
    expected_hex: String,
    replacement_hex: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BytePatches {
    schema_version: u32,
    patches: Vec<Entry>,
}

impl BytePatches {
    pub fn read(path: &Path) -> Result<Self> {
        let manifest: Self =
            serde_json::from_slice(&fs::read(path)?).context("parsing byte patch manifest")?;
        ensure!(
            manifest.schema_version == 1 && !manifest.patches.is_empty(),
            "expected nonempty byte-patch schema v1"
        );
        let mut names = BTreeSet::new();
        let mut spans = Vec::new();
        for p in &manifest.patches {
            ensure!(
                !p.name.trim().is_empty() && names.insert(&p.name),
                "empty or duplicate byte patch name"
            );
            let rva = p.rva.value()?;
            let old = hex::decode(&p.expected_hex)?;
            let new = hex::decode(&p.replacement_hex)?;
            ensure!(
                !old.is_empty() && old.len() == new.len() && old != new,
                "invalid byte patch {}",
                p.name
            );
            spans.push((
                rva,
                rva.checked_add(u32::try_from(new.len())?)
                    .context("byte patch RVA overflow")?,
            ));
        }
        spans.sort_unstable();
        ensure!(
            spans.windows(2).all(|w| w[0].1 <= w[1].0),
            "overlapping byte patches"
        );
        Ok(manifest)
    }
    pub fn count(&self) -> usize {
        self.patches.len()
    }

    pub fn verify(&self, path: &Path, direct: bool) -> Result<()> {
        let bytes = fs::read(path)?;
        let pe = Pe::parse(&bytes, false)?;
        let text = pe.text.as_ref().context("missing .text section")?;
        for p in &self.patches {
            let rva = p.rva.value()?;
            let replacement = hex::decode(&p.replacement_hex)?;
            let end = rva
                .checked_add(u32::try_from(replacement.len())?)
                .context("byte patch RVA overflow")?;
            ensure!(
                text.contains(&rva) && end <= text.end && pe.mapped(rva)?.starts_with(&replacement),
                "byte patch {} at {rva:#x} missing or incorrect",
                p.name
            );
        }
        let opt = dword(&bytes, 0x3c)? as usize + 24;
        ensure!(
            dword(&bytes, opt + 64)? == checksum(&bytes, opt + 64),
            "PE checksum mismatch"
        );
        if direct {
            let nvpd = pe.nvpd.as_ref().context("missing read-only .nvpd")?;
            let size = dword(&bytes, opt + 140)?;
            ensure!(
                dword(&bytes, opt + 136)? == nvpd.start
                    && size > 0
                    && size.is_multiple_of(12)
                    && size < nvpd.end - nvpd.start,
                "invalid .nvpd exception directory"
            );
        }
        Ok(())
    }
}

fn checksum(bytes: &[u8], off: usize) -> u32 {
    let mut sum: u64 = bytes
        .chunks(2)
        .enumerate()
        .filter(|(i, _)| !(off..off + 4).contains(&(i * 2)))
        .map(|(_, word)| {
            u64::from(u16::from_le_bytes([
                word[0],
                word.get(1).copied().unwrap_or(0),
            ]))
        })
        .sum();
    while sum > 0xffff {
        sum = (sum >> 16) + (sum & 0xffff);
    }
    (sum as u32).wrapping_add(bytes.len() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::pe_fixture;

    #[test]
    fn installed_bytes_require_backed_text_and_a_valid_checksum() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let file = temp.path().join("manifest.json");
        let exe = temp.path().join("sample.exe");
        let entry =
            r#"{"name":"sample","rva":"0x1000","expected_hex":"74","replacement_hex":"76"}"#;
        let single = format!(r#"{{"schema_version":1,"patches":[{entry}]}}"#);
        fs::write(&file, &single)?;
        let manifest = BytePatches::read(&file)?;
        assert_eq!(manifest.count(), 1);
        let mut bytes = pe_fixture(&[], false);
        bytes[0x188..0x18d].copy_from_slice(b".text");
        bytes[0x200] = 0x76;
        let sum = checksum(&bytes, 0xd8);
        bytes[0xd8..0xdc].copy_from_slice(&sum.to_le_bytes());
        fs::write(&exe, &bytes)?;
        manifest.verify(&exe, false)?;
        assert!(manifest.verify(&exe, true).is_err());
        for (off, want) in [
            (0xd8, "checksum"),
            (0x200, "sample"),
            (0x188, "missing .text"),
        ] {
            bytes[off] ^= 1;
            fs::write(&exe, &bytes)?;
            assert!(
                manifest
                    .verify(&exe, false)
                    .unwrap_err()
                    .to_string()
                    .contains(want)
            );
            bytes[off] ^= 1;
        }
        fs::write(
            &file,
            single.replace(
                entry,
                &format!("{entry},{}", entry.replace("sample", "alias")),
            ),
        )?;
        assert!(BytePatches::read(&file).is_err());
        Ok(())
    }
}
