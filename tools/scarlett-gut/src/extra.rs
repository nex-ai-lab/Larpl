//! Retail function boundaries and whole displaced instructions are part of the contract.
use crate::{
    byte_patches::{BytePatches, sga157},
    patcher::{DetourEntry, PatchOptions, PatchedRange, deserialize_rva},
    pe::{Pe64, RuntimeFunction},
    scan::ScanResult,
};
use anyhow::{Context, Result, ensure};
use iced_x86::{Decoder, DecoderOptions, Instruction, OpKind, Register};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, path::PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Extra {
    #[serde(deserialize_with = "deserialize_rva")]
    pub rva: u32,
    pub expected_prologue_hex: String,
    pub hal_export_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    input_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent_rva: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ret: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    args: Option<Vec<[String; 2]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retail_sites: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    call_patches: Option<Vec<serde_json::Value>>,
    abi: String,
    r#return: String,
    arguments: Vec<Argument>,
    #[serde(deserialize_with = "deserialize_rva")]
    end_rva_exclusive: u32,
    jump_bytes: u32,
    #[serde(deserialize_with = "deserialize_rva")]
    pub displaced_instruction_end_rva: u32,
    #[serde(default)]
    pub needs_continuation: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Argument {
    register: String,
    r#type: String,
    name: String,
}

impl Extra {
    pub fn relay(&self) -> bool {
        matches!(
            self.kind.as_deref(),
            Some("call relay inside replaced body" | "tail")
        ) && self.parent_rva.is_some()
    }
    pub fn custom(&self) -> bool {
        self.kind.is_some() && !self.relay()
    }

    pub fn entry(&self) -> DetourEntry {
        DetourEntry {
            rva: self.rva,
            expected_prologue_hex: self.expected_prologue_hex.clone(),
            hal_export_name: self.hal_export_name.clone(),
        }
    }
    pub fn displaced_len(&self) -> u32 {
        self.displaced_instruction_end_rva - self.rva
    }
}
pub fn load(paths: &[PathBuf]) -> Result<Vec<Extra>> {
    let mut all = vec![];
    for path in paths {
        let entries: Vec<Extra> = serde_json::from_slice(&std::fs::read(path)?)
            .with_context(|| format!("extra manifest {}", path.display()))?;
        ensure!(!entries.is_empty(), "empty extra manifest");
        all.extend(entries);
    }
    Ok(all)
}

// Copy the original encoding and patch only disp32. This also preserves exact
// instruction offsets for partial-prologue unwind and trailing immediates.
pub fn relocate(bytes: &[u8], src: u32, dst: u32) -> Result<Vec<u8>> {
    let mut code = bytes.to_vec();
    let mut decoder = Decoder::with_ip(64, bytes, src.into(), DecoderOptions::NONE);
    while decoder.can_decode() {
        let pos = decoder.position();
        let ins = decoder.decode();
        ensure!(
            !ins.is_invalid() && ins.flow_control() == iced_x86::FlowControl::Next,
            "unsupported displaced control flow at {:#x}",
            ins.ip()
        );
        if ins.is_ip_rel_memory_operand() {
            let offsets = decoder.get_constant_offsets(&ins);
            let target = ins.ip_rel_memory_address();
            ensure!(
                ins.memory_base() == Register::RIP
                    && offsets.displacement_size() == 4
                    && !(u64::from(src)..u64::from(src) + bytes.len() as u64).contains(&target),
                "unsupported RIP operand"
            );
            let disp =
                i32::try_from(i64::try_from(target)? - i64::from(dst) - decoder.position() as i64)?;
            let start = pos + offsets.displacement_offset();
            code[start..start + 4].copy_from_slice(&disp.to_le_bytes());
        }
    }
    Ok(code)
}

pub fn window(bytes: &[u8], rva: u32) -> Result<usize> {
    let mut d = Decoder::with_ip(64, bytes, rva.into(), DecoderOptions::NONE);
    while d.position() < 5 {
        let ins = d.decode();
        ensure!(
            !ins.is_invalid() && ins.flow_control() == iced_x86::FlowControl::Next,
            "invalid or branching jump window at {rva:#x}"
        );
    }
    Ok(d.position())
}
fn span(entry: &DetourEntry) -> Result<(u32, u32)> {
    let len = u32::try_from(hex::decode(&entry.expected_prologue_hex)?.len())?;
    Ok((
        entry.rva,
        entry.rva.checked_add(len).context("prologue overflow")?,
    ))
}
fn interior(ins: Instruction, windows: &[(u32, u32)]) -> bool {
    matches!(
        ins.op0_kind(),
        OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
    ) && windows.iter().any(|&(s, e)| {
        u64::from(s) < ins.near_branch_target() && ins.near_branch_target() < u64::from(e)
    })
}

// These leaf entries have no .pdata records. Boundaries are the retail
// function seeds and the first decoded INT3 of the trailing alignment.
// Never accept arbitrary gap addresses, including under --allow-unpinned.
const RETAIL_LEAVES: &[(u32, u32)] = &[
    (0x4f6c90, 0x4f6cc7),
    (0x1b50880, 0x1b508c9),
    (0x22470e0, 0x22476a7),
    (0x2370f00, 0x2370f42),
    (0x248ff90, 0x248ffce),
    (0x26784b0, 0x26785dc),
    (0x3eb8510, 0x3eb8522),
    (0x43c3890, 0x43c389e),
    (0x4e4b670, 0x4e4b68e),
    (0x4e8abe0, 0x4e8ac4c),
    (0x4f50520, 0x4f50555),
    (0x4fb0580, 0x4fb05d8),
    (0x50cef10, 0x50cef36),
    (0x50f75c0, 0x50f7619),
];

pub fn validate(
    pe: &Pe64,
    data: &[u8],
    pdata: &[RuntimeFunction],
    scan: &ScanResult,
    opts: &PatchOptions,
    windows: &mut Vec<(u32, u32)>,
) -> Result<()> {
    if opts.extra_detours.is_empty() && windows.is_empty() {
        return Ok(());
    }
    let mut reserved = vec![];
    let mut names = BTreeSet::new();
    for d in sga157()?.iter().chain(&opts.detours) {
        reserved.push(span(d)?);
        names.insert(d.hal_export_name.clone());
    }
    let fixed = BytePatches::parse(include_bytes!("../manifests/static_byte_patches.json"))?;
    for p in fixed.entries.iter().chain(&opts.byte_patches.entries) {
        reserved.push((p.rva, p.rva + p.len()));
    }
    for site in &scan.tls_sites {
        reserved.push((site.rva, site.rva + 9));
        for &rva in site.index0_consumers.iter().chain(&site.indexed_consumers) {
            let off = pe.rva_to_offset(rva).context("TLS consumer")?;
            let len = Decoder::new(64, &data[off..], DecoderOptions::NONE)
                .decode()
                .len() as u32;
            // The 4-byte pieces load and its adjacent TLS dereference move
            // together. The adapter preserves the shifted RAX and replays
            // exactly mov r14,[rax]. No dual-use consumers may move.
            if rva == 0x39db2fa && crate::cut10c::enabled(&opts.extra_detours) {
                ensure!(
                    site.rva == 0x39db2ed
                        && site.kind == crate::scan::TlsSiteKind::Index0
                        && data[off..off + 3] == [0x4c, 0x8b, 0x30],
                    "pieces TLS consumer"
                );
                continue;
            }
            reserved.push((rva, rva + len));
        }
    }
    for &(s, e) in windows.iter() {
        ensure!(
            !reserved.iter().any(|&(a, b)| s < b && a < e),
            "counter window conflict at {s:#x}"
        );
        reserved.push((s, e));
    }
    for site in &scan.console_insns {
        ensure!(
            !windows.iter().any(|&(s, e)| s < site.rva && site.rva < e),
            "counter steals another console instruction"
        );
        reserved.push((site.rva, site.rva + u32::from(site.len)));
    }
    if let Some(set) = crate::cut10c::select(opts, data)? {
        set.validate(pe, data, &mut reserved, windows)?;
    }
    if opts.extra_detours.iter().any(Extra::relay) {
        for p in opts
            .byte_patches
            .entries
            .iter()
            .filter(|p| !fixed.entries.iter().any(|f| f.rva == p.rva))
        {
            windows.push((p.rva, p.rva + p.len()));
        }
    }
    let hash = std::cell::OnceCell::new();
    for d in &opts.extra_detours {
        if let Some(pin) = &d.input_sha256 {
            ensure!(
                hash.get_or_init(|| crate::pe::sha256_hex(data)) == pin,
                "extra manifest input SHA-256 mismatch at {:#x}",
                d.rva
            );
        }
        let (s, e) = span(&d.entry())?;
        let name = &d.hal_export_name;
        ensure!(
            name.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && !name.starts_with("nvi_hal_")
                && !name.starts_with("nvi_sga_")
                && !name.starts_with("nvi_bvh_")
                && name != "nvi_clwb_publish"
                && name != crate::stubs::CLWB_HOOK_EXPORT
                && names.insert(name.clone()),
            "reserved or duplicate export {name}"
        );
        if d.custom() {
            continue;
        }
        ensure!(
            d.abi == "win64" && d.jump_bytes == 5 && !d.r#return.is_empty(),
            "invalid Win64 detour at {s:#x}"
        );
        ensure!(
            !reserved.iter().any(|&(a, b)| s < b && a < e),
            "extra prologue overlaps reserved range at {s:#x}"
        );
        let bytes = hex::decode(&d.expected_prologue_hex)?;
        let off = pe.rva_to_offset(s).context("unmapped extra detour")?;
        ensure!(
            data.get(off..off + bytes.len()) == Some(&bytes),
            "extra prologue mismatch at {s:#x}"
        );
        if d.relay() {
            let parent =
                u32::from_str_radix(d.parent_rva.as_ref().unwrap().trim_start_matches("0x"), 16)?;
            ensure!(
                pdata.iter().any(|rf| rf.begin_rva == parent
                    && rf.end_rva == d.end_rva_exclusive
                    && parent < s
                    && e <= rf.end_rva),
                "invalid M6.2 parent at {s:#x}"
            );
            if d.kind.as_deref() == Some("tail") {
                ensure!(bytes[0] == 0xe9, "M6.2 tail opcode");
            } else {
                ensure!(
                    opts.extra_detours
                        .iter()
                        .any(|p| p.rva == parent && !p.needs_continuation && !p.relay()),
                    "unreplaced M6.2 parent"
                );
            }
            ensure!(
                bytes.len() >= 5
                    && Decoder::with_ip(64, &bytes, s.into(), 0).decode().len() == bytes.len()
                    && d.displaced_instruction_end_rva == e,
                "invalid relay boundary"
            );
            reserved.push((s, e));
            windows.push((s, e));
            continue;
        }
        let leaf = RETAIL_LEAVES.contains(&(s, d.end_rva_exclusive))
            && hash.get_or_init(|| crate::pe::sha256_hex(data)) == crate::pe::SCARLETT_SHA256;
        // stream_band replaces the whole function. Its five overwritten
        // bytes end in a JE which is never copied to a continuation.
        let end = if leaf && s == 0x4f50520 && !d.needs_continuation {
            ensure!(
                bytes.starts_with(&[0x45, 0x85, 0xc0, 0x74, 0x2c]),
                "stream_band bytes"
            );
            s + 5
        } else {
            s + u32::try_from(window(&bytes, s)?)?
        };
        ensure!(
            end == d.displaced_instruction_end_rva
                && e <= d.end_rva_exclusive
                && end < d.end_rva_exclusive,
            "invalid displaced boundary at {s:#x}"
        );
        ensure!(
            leaf || pdata
                .iter()
                .any(|rf| rf.begin_rva == s && rf.end_rva == d.end_rva_exclusive),
            "extra detour {s:#x} does not match .pdata"
        );
        reserved.push((s, e));
        windows.push((s, end));
    }
    let inside = |r| windows.iter().any(|&(s, e)| s < r && r < e);
    ensure!(
        !pdata
            .iter()
            .any(|rf| inside(rf.begin_rva) || inside(rf.end_rva))
            && !inside(pe.entry_point_rva)
            && !pe
                .parse_tls(data)?
                .is_some_and(|tls| tls.callbacks_rva.into_iter().any(inside)),
        "entry inside jump window"
    );
    pe.visit_dir64(data, |r| {
        ensure!(
            !windows
                .iter()
                .any(|&(s, e)| r < e && s < r.saturating_add(8)),
            "DIR64 in jump window"
        );
        Ok(())
    })?;
    let mut hits = BTreeSet::new();
    crate::scan::scan_with(pe, data, pdata, |ins| {
        if interior(ins, windows) {
            hits.insert((ins.ip(), ins.near_branch_target()));
        }
    })?;
    ensure!(
        hits.is_empty(),
        "direct branch into displaced interior: {hits:x?}"
    );
    Ok(())
}

pub fn check_writes(extras: &[Extra], ranges: &[PatchedRange]) -> Result<()> {
    for d in extras.iter().filter(|d| !d.custom()) {
        let (s, e) = span(&d.entry())?;
        ensure!(
            !ranges
                .iter()
                .any(|r| !(r.kind == "detour" && r.rva == s) && r.rva < e && s < r.rva + r.len),
            "extra prologue conflict at {s:#x}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn branch_into_second_instruction_is_rejected() {
        for op in [0xe8, 0xe9] {
            let ins = Decoder::with_ip(64, &[op, 0, 0, 0, 0], 0x1000, 0).decode();
            assert!(interior(ins, &[(0x1004, 0x100a)]));
            assert!(!interior(ins, &[(0x1005, 0x100a)]));
        }
    }
}

#[cfg(test)]
mod retail_tests {
    use super::*;
    use crate::patcher::{ClwbMode, TlsMode, patch_pe};

    #[test]
    fn m6_prologue_replays_and_rejects_stale_or_overlapping_windows() -> Result<()> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
        if !path.exists() {
            return Ok(());
        }
        let input = std::fs::read(path)?;
        let d: Extra = serde_json::from_str(
            r#"{
            "rva":"0xff9680", "expected_prologue_hex":"56574883ec78c5f857c0488b3537c7f007",
            "hal_export_name":"m6_ring_rmw_ff9680","abi":"win64","return":"void","arguments":[],
            "end_rva_exclusive":"0xff9850","jump_bytes":5,"displaced_instruction_end_rva":"0xff9686",
            "needs_continuation":true
        }"#,
        )?;
        let mut opts = PatchOptions {
            extra_detours: vec![d.clone()],
            detours: vec![],
            tls_mode: TlsMode::KeepIndex0,
            clwb_mode: ClwbMode::Nop,
            byte_patches: Default::default(),
            allow_unpinned: false,
            entry_shim: false,
            bake_subrender_arrays: false,
            rehost_http: false,
            rehost_bink: false,
        };
        let (output, plan, scan) = patch_pe(&input, &opts)?;
        let pe = Pe64::parse(&output)?;
        let stub = plan.extra_continuations[&d.rva];
        assert_eq!(pe.parse_pdata(&output)?.last().unwrap().begin_rva, stub);
        let report = crate::verify::verify_pe(&input, &output, Some(&plan), &opts.byte_patches, false, false)?;
        assert!(report.passed, "{:?}", report.errors);
        let orig = Pe64::parse(&input)?;
        let pdata = orig.parse_pdata(&input)?;
        let check = |opts: &PatchOptions| validate(&orig, &input, &pdata, &scan, opts, &mut vec![]);
        opts.extra_detours[0].displaced_instruction_end_rva -= 1;
        assert!(
            check(&opts)
                .unwrap_err()
                .to_string()
                .contains("displaced boundary")
        );
        opts.extra_detours[0] = d.clone();
        opts.extra_detours[0].input_sha256 = Some("bad".into());
        assert!(check(&opts).unwrap_err().to_string().contains("SHA-256"));
        for name in ["nvi_bvh_ctor", "nvi_clwb_publish"] {
            opts.extra_detours[0] = d.clone();
            opts.extra_detours[0].hal_export_name = name.into();
            assert!(check(&opts).unwrap_err().to_string().contains("reserved"));
        }
        opts.extra_detours[0] = d.clone();
        let mut duplicate = d.clone();
        duplicate.hal_export_name = "another_hook".into();
        opts.extra_detours.push(duplicate);
        assert!(check(&opts).unwrap_err().to_string().contains("overlaps"));
        opts.extra_detours.pop();
        for rva in [
            sga157()?[0].rva,
            BytePatches::parse(include_bytes!("../manifests/static_byte_patches.json"))?.entries[0]
                .rva,
            scan.tls_sites[0].rva,
        ] {
            opts.extra_detours[0].rva = rva;
            assert!(check(&opts).unwrap_err().to_string().contains("overlaps"));
        }
        Ok(())
    }
}
