//! Fixed-size writes only. No code generation, relocation or runtime addresses.
use std::{collections::BTreeSet, fs, path::Path};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::{
    patcher::{DetourEntry, PatchSummary, deserialize_rva},
    pe::{Pe64, sha256_hex},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PatchEntry {
    name: String,
    #[serde(deserialize_with = "deserialize_rva")]
    rva: u32,
    expected_hex: String,
    replacement_hex: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    patches: Vec<PatchEntry>,
}

#[derive(Clone, Default)]
pub struct BytePatches {
    pub sha256: Option<String>,
    pub entries: Vec<Write>,
}

#[derive(Clone)]
pub struct Write {
    pub name: String,
    pub rva: u32,
    expected: Vec<u8>,
    replacement: Vec<u8>,
}

impl Write {
    pub fn len(&self) -> u32 {
        // Checked once while decoding the manifest.
        self.replacement.len() as u32
    }

    fn span(&self) -> (u32, u32) {
        (self.rva, self.rva + self.len())
    }

    fn offset(&self, pe: &Pe64) -> Result<usize> {
        let text = pe.section(".text").context("missing .text")?;
        let start = text.virtual_address;
        let size = text.virtual_size.min(text.size_of_raw_data);
        let (rva, end) = self.span();
        ensure!(
            rva >= start && end - start <= size,
            "{} at {rva:#x} outside file-backed .text",
            self.name
        );
        let off = pe.rva_to_offset(rva).context("unmapped byte patch")?;
        ensure!(
            off == text.pointer_to_raw_data as usize + (rva - start) as usize,
            "ambiguous .text mapping"
        );
        Ok(off)
    }

    fn check(&self, pe: &Pe64, data: &[u8], want: &[u8], side: &str) -> Result<()> {
        let off = self.offset(pe)?;
        ensure!(
            data.get(off..off + want.len()) == Some(want),
            "byte patch {} at {:#x}: {side} mismatch",
            self.name,
            self.rva
        );
        Ok(())
    }
}

pub fn sga157() -> Result<Vec<DetourEntry>> {
    Ok(serde_json::from_slice(include_bytes!(
        "../manifests/sga_157_detours.json"
    ))?)
}

impl BytePatches {
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let Some(path) = path else {
            return Ok(Self::default());
        };
        Self::parse(&fs::read(path).with_context(|| format!("reading {}", path.display()))?)
            .with_context(|| format!("parsing {}", path.display()))
    }

    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let manifest: Manifest = serde_json::from_slice(bytes)?;
        ensure!(
            manifest.schema_version == 1 && !manifest.patches.is_empty(),
            "expected nonempty byte-patch schema v1"
        );
        let mut names = BTreeSet::new();
        let mut entries = Vec::new();
        for p in manifest.patches {
            let name = p.name;
            ensure!(
                !name.trim().is_empty() && names.insert(name.clone()),
                "empty or duplicate byte patch name {name:?}"
            );
            let expected =
                hex::decode(p.expected_hex).with_context(|| format!("{name}: expected_hex"))?;
            let replacement = hex::decode(p.replacement_hex)
                .with_context(|| format!("{name}: replacement_hex"))?;
            ensure!(
                !expected.is_empty()
                    && expected.len() == replacement.len()
                    && expected != replacement,
                "{name}: require different, equal-length nonempty bytes"
            );
            let rva = p.rva;
            rva.checked_add(u32::try_from(expected.len())?)
                .context("byte patch RVA overflow")?;
            entries.push(Write {
                name,
                rva,
                expected,
                replacement,
            });
        }
        entries.sort_by_key(|p| p.rva);
        for pair in entries.windows(2) {
            ensure!(
                pair[0].span().1 <= pair[1].rva,
                "overlapping byte patches {} and {}",
                pair[0].name,
                pair[1].name
            );
        }
        let result = Self {
            sha256: Some(sha256_hex(bytes)),
            entries,
        };
        // Reserve the complete attested prologues, even without --detours.
        result.check_detours(&sga157()?)?;
        Ok(result)
    }

    fn check_detours(&self, detours: &[DetourEntry]) -> Result<()> {
        for d in detours {
            let end = d
                .rva
                .checked_add(u32::try_from(hex::decode(&d.expected_prologue_hex)?.len())?)
                .context("detour RVA overflow")?;
            for p in &self.entries {
                ensure!(
                    p.span().1 <= d.rva || p.rva >= end,
                    "byte patch {} overlaps detour at {:#x}",
                    p.name,
                    d.rva
                );
            }
        }
        Ok(())
    }

    pub fn validate(&self, pe: &Pe64, input: &[u8], detours: &[DetourEntry]) -> Result<()> {
        if !self.entries.is_empty() {
            self.check_detours(detours)?;
        }
        for p in &self.entries {
            p.check(pe, input, &p.expected, "expected_hex")?;
        }
        Ok(())
    }

    pub fn apply(&self, pe: &Pe64, output: &mut [u8]) -> Result<()> {
        for p in &self.entries {
            let off = p.offset(pe)?;
            output[off..off + p.replacement.len()].copy_from_slice(&p.replacement);
        }
        Ok(())
    }

    pub fn verify(&self, pe: &Pe64, output: &[u8], plan: Option<&PatchSummary>) -> Result<()> {
        if let Some(plan) = plan {
            ensure!(
                plan.byte_patches_baked == self.entries.len()
                    && plan.byte_patches_sha256 == self.sha256,
                "plan byte patch count/hash differs from --byte-patches"
            );
            let recorded = plan
                .patched_ranges
                .iter()
                .filter(|r| r.kind == "byte_patch")
                .map(|r| (r.rva, r.len, &r.detail));
            ensure!(
                recorded.eq(self.entries.iter().map(|p| (p.rva, p.len(), &p.name))),
                "plan byte patch ranges differ from --byte-patches"
            );
            for r in plan
                .patched_ranges
                .iter()
                .filter(|r| r.kind != "byte_patch")
            {
                let end = r.rva.checked_add(r.len).context("plan range overflow")?;
                ensure!(
                    self.entries
                        .iter()
                        .all(|p| p.span().1 <= r.rva || p.rva >= end),
                    "plan overlaps byte patch"
                );
            }
        }
        for p in &self.entries {
            p.check(pe, output, &p.replacement, "replacement_hex")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(entries: serde_json::Value) -> Result<BytePatches> {
        BytePatches::parse(&serde_json::to_vec(
            &json!({"schema_version":1,"patches":entries}),
        )?)
    }

    #[test]
    fn reject_malformed_or_conflicting_entries() {
        let a = json!({"name":"a","rva":"0x1100","expected_hex":"aabb","replacement_hex":"1122"});
        let b = json!({"name":"b","rva":0x1102,"expected_hex":"cc","replacement_hex":"33"});
        assert!(parse(json!([b, a])).is_ok());
        assert!(parse(json!([])).is_err());
        for (key, val) in [
            ("name", json!(" ")),
            ("name", json!("a")),
            ("typo", json!("ff")),
            ("rva", json!(0x1101)),
            ("rva", json!(u32::MAX)),
            ("rva", json!("0x7287")),
            ("expected_hex", json!("zz")),
            ("replacement_hex", json!("1")),
            ("replacement_hex", json!("cc")),
            ("replacement_hex", json!("1122")),
            ("replacement_hex", json!("")),
        ] {
            let mut bad = b.clone();
            bad[key] = val;
            assert!(parse(json!([a, bad])).is_err(), "{bad}");
        }
        let detour = DetourEntry {
            rva: 0x10fc,
            expected_prologue_hex: "9090909090".into(),
            hal_export_name: "test".into(),
        };
        assert!(parse(json!([a])).unwrap().check_detours(&[detour]).is_err());
    }

    // The engine checks for branches and unwind boundaries inside replaced CAS
    // loops. Retain that regression gate for the pinned offline subset too.
    #[test]
    fn retail_cas_spans_have_no_external_interior_targets() -> Result<()> {
        use crate::pe::read_u32;
        use iced_x86::{Decoder, DecoderOptions, FlowControl};

        let exe = Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
        if !exe.exists() {
            return Ok(());
        }
        let data = fs::read(exe)?;
        let pe = Pe64::parse(&data)?;
        let patches = BytePatches::parse(include_bytes!("../manifests/static_byte_patches.json"))?;
        let cas: Vec<_> = patches
            .entries
            .iter()
            .filter(|p| p.name.starts_with("cas_xadd_"))
            .collect();
        assert_eq!(cas.len(), 8);
        let check = |target: u32, source: Option<u32>| {
            for p in &cas {
                if target > p.rva && target < p.span().1 {
                    assert_eq!(
                        (source, target),
                        (Some(p.span().1 - 2), p.rva + 2),
                        "interior target in {}",
                        p.name
                    );
                }
            }
        };
        for rf in pe.parse_pdata(&data)? {
            check(rf.begin_rva, None);
            check(rf.end_rva, None);
            if rf.unwind_rva != 0 {
                let u = pe.rva_to_offset(rf.unwind_rva).context("unmapped unwind")?;
                if data[u] >> 3 & 4 != 0 {
                    let chain = u + 4 + 2 * ((usize::from(data[u + 2]) + 1) & !1);
                    check(read_u32(&data, chain)?, None);
                    check(read_u32(&data, chain + 4)?, None);
                }
            }
            let off = pe
                .rva_to_offset(rf.begin_rva)
                .context("unmapped function")?;
            let len = (rf.end_rva - rf.begin_rva) as usize;
            let mut dec = Decoder::with_ip(
                64,
                &data[off..off + len],
                rf.begin_rva.into(),
                DecoderOptions::NONE,
            );
            while dec.can_decode() {
                let insn = dec.decode();
                if insn.is_invalid() {
                    break;
                }
                if matches!(
                    insn.flow_control(),
                    FlowControl::UnconditionalBranch
                        | FlowControl::ConditionalBranch
                        | FlowControl::Call
                ) {
                    check(insn.near_branch_target() as u32, Some(insn.ip() as u32));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn direct_bake_requires_the_exact_plan_manifest_and_replacements() -> Result<()> {
        use crate::patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe};
        use crate::verify::verify_pe;
        let exe = Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
        if !exe.exists() {
            return Ok(());
        }
        let input = fs::read(exe)?;
        let opts = PatchOptions {
            extra_detours: Vec::new(),
            byte_patches: BytePatches::parse(include_bytes!(
                "../manifests/static_byte_patches.json"
            ))?,
            detours: sga157()?,
            entry_shim: true,
            bake_subrender_arrays: false,
            rehost_http: false,
            rehost_bink: false,
            allow_unpinned: false,
            tls_mode: TlsMode::BakeThunks,
            clwb_mode: ClwbMode::Nop,
        };
        let (mut out, mut plan, _) = patch_pe(&input, &opts)?;
        let patches = &opts.byte_patches;
        assert_eq!(plan.byte_patches_baked, 16);
        assert_eq!(plan.detours_baked, 157);
        for mode in [Some(&plan), None] {
            let report = verify_pe(&input, &out, mode, patches, false, false)?;
            assert!(report.passed, "{:?}", report.errors);
            assert_eq!(report.byte_patches_verified, 16);
        }
        let pe = Pe64::parse(&out)?;
        assert!(
            BytePatches::default()
                .verify(&pe, &out, Some(&plan))
                .is_err()
        );
        plan.byte_patches_sha256 = Some("0".repeat(64));
        assert!(patches.verify(&pe, &out, Some(&plan)).is_err());
        out[patches.entries[0].offset(&pe)?] ^= 1;
        pe.recompute_checksum(&mut out);
        assert!(verify_pe(&input, &out, None, patches, false, false).is_err());
        Ok(())
    }

    #[test]
    fn validate_retail_spans_and_reject_drift() -> Result<()> {
        let patches = BytePatches::parse(include_bytes!("../manifests/static_byte_patches.json"))?;
        assert_eq!(patches.entries.len(), 16);
        assert_eq!(patches.entries.iter().map(Write::len).sum::<u32>(), 214);
        let exe = Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
        if !exe.exists() {
            return Ok(());
        }
        let mut data = fs::read(exe)?;
        let pe = Pe64::parse(&data)?;
        patches.validate(&pe, &data, &sga157()?)?;
        let text = pe.section(".text").unwrap();
        for rva in [
            text.virtual_address - 1,
            text.virtual_address + text.virtual_size - 1,
        ] {
            let bad = parse(
                json!([{"name":"edge","rva":rva,"expected_hex":"aabb","replacement_hex":"1122"}]),
            )?;
            assert!(bad.entries[0].offset(&pe).is_err());
        }
        let off = patches.entries.last().unwrap().offset(&pe)?;
        data[off] ^= 1;
        assert!(patches.validate(&pe, &data, &[]).is_err());
        data[off] ^= 1;
        patches.apply(&pe, &mut data)?;
        patches.verify(&pe, &data, None)?;
        data[off] ^= 1;
        assert!(patches.verify(&pe, &data, None).is_err());
        Ok(())
    }
}
