//! Closed, hash-pinned set of PC-relative adapters. Only the checked-in
//! templates can supply code. External manifests select a complete group.
use crate::{
    extra::Extra,
    patcher::{PatchOptions, PatchedRange},
    pe::{Pe64, SCARLETT_SHA256, sha256_hex},
    sga_continuation::Fragment,
};
use anyhow::{Context, Result, ensure};
use iced_x86::{Decoder, Mnemonic, Register};
use serde::Deserialize;
use std::collections::BTreeMap;

const CALLS: &[u8] = include_bytes!("../manifests/cut10c_calls.json");
const READBACK: &[u8] = include_bytes!("../manifests/m6_2_readbacks_detours.json");
const FIXED: &[u8] = include_bytes!("../manifests/cut10c_fixed.json");
const TEMPLATES: &[u8] = include_bytes!("../manifests/cut10c_templates.json");

#[derive(Deserialize)]
pub struct Set {
    cells: Vec<(String, (u64, u64))>,
    pub writes: Vec<Write>,
}
#[derive(Deserialize)]
pub struct Write {
    site: u32,
    pub at: u32,
    expected_hex: String,
    patch: Code,
    body: Option<Code>,
}
#[derive(Deserialize)]
struct Code {
    code: String,
    fix: Vec<(usize, String, i64)>,
}
impl Write {
    pub fn end(&self) -> u32 {
        self.at + (self.expected_hex.len() / 2) as u32
    }
}

pub fn enabled(extras: &[Extra]) -> bool {
    extras.iter().any(Extra::custom)
}

pub fn select(opts: &PatchOptions, data: &[u8]) -> Result<Option<Set>> {
    let all = &opts.extra_detours;
    let calls = enabled(all);
    let m6 = all.iter().any(|x| x.relay());
    ensure!(
        m6 == (opts.byte_patches.sha256.as_ref() == Some(&sha256_hex(FIXED))),
        "M6.2 needs both readback rows and cut10c_fixed.json"
    );
    if !calls && !m6 {
        return Ok(None);
    }
    ensure!(
        sha256_hex(data) == SCARLETT_SHA256,
        "Cut 10c requires pinned retail"
    );
    if m6 {
        let group: Vec<Extra> = serde_json::from_slice(READBACK)?;
        ensure!(
            all.windows(group.len()).any(|w| w == group)
                && all.iter().filter(|d| d.relay()).count() == 6,
            "require all fourteen original readback rows, including five relays and tail"
        );
    }
    if !calls {
        return Ok(None);
    }
    let group: Vec<Extra> = serde_json::from_slice(CALLS)?;
    ensure!(
        all.iter().filter(|x| x.custom()).eq(group.iter()),
        "incomplete or modified Cut 10c manifest"
    );
    ensure!(
        opts.entry_shim && opts.bake_subrender_arrays,
        "Cut 10c requires direct boot and expanded subrender"
    );
    Ok(Some(serde_json::from_slice(TEMPLATES)?))
}

// Stable descriptor order, eight-byte aligned values, cache-line aligned table.
impl Set {
    fn layout(&self) -> (Vec<u8>, BTreeMap<String, u32>) {
        let count = self.cells.len() as u32;
        let table = (64 + count * 32).next_multiple_of(64);
        let size = table + 65535 * 8;
        let mut payload = vec![0; size as usize];
        payload[..8].copy_from_slice(b"NVIBC001");
        for (i, v) in [1, size, 64, 32, count, table, 65535, 8]
            .into_iter()
            .enumerate()
        {
            payload[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut symbols = BTreeMap::new();
        for (i, (name, (value, max))) in self.cells.iter().enumerate() {
            let at = 64 + i * 32;
            assert!(name.len() < 16 && value <= max);
            payload[at..at + name.len()].copy_from_slice(name.as_bytes());
            payload[at + 16..at + 24].copy_from_slice(&value.to_le_bytes());
            payload[at + 24..at + 32].copy_from_slice(&max.to_le_bytes());
            assert!(symbols.insert(name.clone(), (at + 16) as u32).is_none());
        }
        symbols.insert("alias_table".into(), table);
        (payload, symbols)
    }
    pub fn section(&self, pe: &mut Pe64, out: &mut Vec<u8>) -> Result<BTreeMap<String, u32>> {
        let (payload, mut symbols) = self.layout();
        let sec = pe.append_section(out, ".nvbc", &payload, 0xc0000040)?;
        symbols.values_mut().for_each(|v| *v += sec.virtual_address);
        Ok(symbols)
    }
    pub fn validate(
        &self,
        pe: &Pe64,
        data: &[u8],
        reserved: &mut Vec<(u32, u32)>,
        windows: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        for w in &self.writes {
            let at = pe.rva_to_offset(w.at).context("Cut 10c RVA")?;
            let want = hex::decode(&w.expected_hex)?;
            ensure!(
                data.get(at..at + want.len()) == Some(&want)
                    && w.patch.code.len() == w.expected_hex.len(),
                "stale window {:#x}",
                w.at
            );
            ensure!(
                !reserved.iter().any(|&(a, b)| w.at < b && a < w.end()),
                "reserved Cut 10c window {:#x}",
                w.at
            );
            reserved.push((w.at, w.end()));
            windows.push((w.at, w.end()));
        }
        Ok(())
    }
}

pub fn verify_section(pe: &Pe64, data: &[u8], extras: &[Extra]) -> Result<()> {
    let sec = pe.section(".nvbc");
    ensure!(
        enabled(extras) == sec.is_some(),
        "missing or unexpected .nvbc"
    );
    if let Some(s) = sec {
        let (payload, _) = serde_json::from_slice::<Set>(TEMPLATES)?.layout();
        let at = s.pointer_to_raw_data as usize;
        ensure!(
            s.characteristics == 0xc0000040
                && s.virtual_size as usize == payload.len()
                && data.get(at..at + payload.len()) == Some(&payload),
            "invalid boot cell section"
        );
    }
    Ok(())
}

#[derive(Default)]
pub struct Link {
    pub symbols: BTreeMap<String, u32>,
    reset: Vec<(u32, i64)>,
    pub fragments: Vec<Fragment>,
}
impl Link {
    fn relocate(&mut self, code: &Code, rva: u32) -> Result<Vec<u8>> {
        let mut bytes = hex::decode(&code.code)?;
        for (off, name, add) in &code.fix {
            let at = rva + u32::try_from(*off)?;
            let t = if name == "reset_array" {
                self.reset.push((at, *add));
                continue;
            } else if let Some(addr) = name.strip_prefix('v') {
                u32::from_str_radix(addr, 16)?
            } else {
                *self
                    .symbols
                    .get(name)
                    .with_context(|| format!("missing {name}"))?
            };
            bytes[*off..*off + 4]
                .copy_from_slice(&i32::try_from(i64::from(t) + add - i64::from(at))?.to_le_bytes());
        }
        Ok(bytes)
    }
    pub fn emit(
        &mut self,
        w: &Write,
        base: u32,
        nvi: &mut Vec<u8>,
        slots: &BTreeMap<u32, u32>,
    ) -> Result<(PatchedRange, Vec<u8>)> {
        self.symbols.remove("hal");
        self.symbols.remove("stub");
        if let Some(iat) = slots.get(&w.site) {
            self.symbols.insert("hal".into(), *iat);
        }
        let mut target = None;
        if let Some(code) = &w.body {
            nvi.resize(nvi.len().next_multiple_of(16), 0xcc);
            let start = base + u32::try_from(nvi.len())?;
            self.symbols.insert("stub".into(), start);
            let body = self.relocate(code, start)?;
            self.fragments.extend(unwind(&body, start)?);
            nvi.extend(body);
            target = Some(start);
        }
        let bytes = self.relocate(&w.patch, w.at)?;
        Ok((
            PatchedRange {
                kind: "cut10c".into(),
                rva: w.at,
                len: w.end() - w.at,
                detail: format!("site {:#x}", w.site),
                target_rva: target,
            },
            bytes,
        ))
    }
    pub fn reset(
        &self,
        pe: &Pe64,
        out: &mut [u8],
        summary: &crate::subrender::Summary,
    ) -> Result<()> {
        if self.reset.is_empty() {
            return Ok(());
        }
        let target = summary.reset_array()?;
        ensure!(self.reset.len() == 7, "incomplete reset");
        for &(r, add) in &self.reset {
            let off = pe.rva_to_offset(r).context("reset fixup")?;
            let disp = i32::try_from(i64::from(target) + add - i64::from(r))?;
            out[off..off + 4].copy_from_slice(&disp.to_le_bytes());
        }
        Ok(())
    }
}

// A separate RUNTIME_FUNCTION for each constant-RSP interval avoids relying
// on epilogue recognition for POPFQ/indirect tails. Each interval describes
// the stack *before* its first instruction, with saves wholly volatile.
fn unwind(bytes: &[u8], start: u32) -> Result<Vec<Fragment>> {
    let mut pieces = vec![];
    let mut at = start;
    let mut depth = 0i32;
    let end = start + u32::try_from(bytes.len())?;
    for ins in Decoder::with_ip(64, bytes, start.into(), 0) {
        ensure!(!ins.is_invalid(), "bad adapter code");
        let change = match ins.mnemonic() {
            Mnemonic::Pushfq | Mnemonic::Push => 8,
            Mnemonic::Popfq | Mnemonic::Pop => -8,
            Mnemonic::Add if ins.op0_register() == Register::RSP => -(ins.immediate(1) as i32),
            Mnemonic::Sub if ins.op0_register() == Register::RSP => ins.immediate(1) as i32,
            _ => 0,
        };
        let next = ins.next_ip() as u32;
        if change != 0 || next == end {
            let len = u8::try_from(next - at)?;
            ensure!(
                (0..=524280).contains(&depth) && depth % 8 == 0,
                "bad adapter stack"
            );
            let slots = (depth / 8) as u16;
            let unwind = match slots {
                0 => vec![1, len, 0, 0],
                1..=16 => vec![1, len, 1, 0, 0, ((slots as u8 - 1) << 4) | 2, 0, 0],
                _ => vec![1, len, 2, 0, 0, 1, slots as u8, (slots >> 8) as u8],
            };
            pieces.push(Fragment {
                start: at,
                end: next,
                unwind,
            });
            at = next;
            depth += change;
        }
    }
    ensure!(depth == 0, "unbalanced adapter");
    Ok(pieces)
}

pub fn reconstruct(pe: &Pe64, data: &[u8], ranges: &[PatchedRange]) -> Result<Vec<Fragment>> {
    let set: Set = serde_json::from_slice(TEMPLATES)?;
    let mut pieces = vec![];
    for w in set.writes {
        if let Some(code) = w.body {
            let start = ranges
                .iter()
                .find(|x| x.rva == w.at && x.kind == "cut10c")
                .and_then(|x| x.target_rva)
                .context("missing adapter")?;
            let off = pe.rva_to_offset(start).context("adapter rva")?;
            pieces.extend(unwind(
                data.get(off..off + code.code.len() / 2)
                    .context("short adapter")?,
                start,
            )?);
        }
    }
    Ok(pieces)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_and_complete_site_inventory() -> Result<()> {
        let set: Set = serde_json::from_slice(TEMPLATES)?;
        let (payload, symbols) = set.layout();
        assert_eq!(payload.len(), 525496);
        assert_eq!(&payload[..8], b"NVIBC001");
        assert_eq!(symbols["alias_table"], 1216);
        assert_eq!(symbols.len(), 36);
        let mut sites = std::collections::BTreeSet::from([0x55ff285]);
        let mut hal = std::collections::BTreeSet::new();
        let mut bodies = 0;
        for w in set.writes {
            sites.insert(w.site);
            assert_eq!(w.patch.code.len(), w.expected_hex.len());
            if let Some(code) = w.body {
                bodies += 1;
                if code.fix.iter().any(|(_, s, _)| s == "hal") {
                    assert!(hal.insert(w.site));
                }
                unwind(&hex::decode(code.code)?, 0x1000)?;
            }
        }
        let rows: Vec<Extra> = serde_json::from_slice(CALLS)?;
        assert_eq!(bodies, 152);
        assert_eq!(hal.len(), 93);
        assert_eq!(hal, rows.iter().map(|x| x.rva).collect());
        let inventory = include_str!("../manifests/cut10_runtime_remaining.csv")
            .lines()
            .skip(1)
            .map(|line| u32::from_str_radix(&line.split(',').next().unwrap()[2..], 16).unwrap())
            .collect();
        assert_eq!(sites, inventory);
        Ok(())
    }

    #[test]
    fn reject_partial_calls_stale_relay_and_missing_pairs() -> Result<()> {
        use crate::{byte_patches::BytePatches, patcher::{ClwbMode, TlsMode}};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
        if !path.exists() {
            return Ok(());
        }
        let input = std::fs::read(path)?;
        let mut opts = PatchOptions {
            tls_mode: TlsMode::BakeThunks,
            entry_shim: true,
            allow_unpinned: true,
            bake_subrender_arrays: true,
            rehost_http: false,
            rehost_bink: false,
            detours: vec![],
            clwb_mode: ClwbMode::Nop,
            byte_patches: Default::default(),
            extra_detours: serde_json::from_slice(READBACK)?,
        };
        assert!(select(&opts, &input).is_err());
        opts.byte_patches = BytePatches::parse(FIXED)?;
        assert!(select(&opts, &input)?.is_none());
        opts.extra_detours[1].expected_prologue_hex = "e800000000".into();
        assert!(select(&opts, &input).is_err());
        opts.extra_detours = serde_json::from_slice(CALLS)?;
        assert!(select(&opts, &input).is_err());
        opts.byte_patches = BytePatches::default();
        assert!(select(&opts, &input)?.is_some());
        opts.extra_detours.pop();
        assert!(select(&opts, &input).is_err());
        Ok(())
    }

    // During a retail proof read the *emitted* image and its actual exception
    // directory. Never execute title code. The test can run from a Wine cwd.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn walk_cut10c_image() -> Result<()> {
        use iced_x86::FlowControl;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            CONTEXT, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0, RtlVirtualUnwind,
        };
        let path = std::path::Path::new("out/converted.exe");
        if !path.exists() {
            return Ok(());
        }
        let file = std::fs::read(path)?;
        let p = Pe64::parse(&file)?;
        if p.section(".nvbc").is_none() {
            return Ok(());
        }
        let plan: crate::patcher::PatchSummary =
            serde_json::from_slice(&std::fs::read("out/stack.json")?)?;
        ensure!(
            sha256_hex(&file) == plan.output_sha256,
            "wrong test fixture"
        );
        let mut starts: std::collections::BTreeSet<_> = plan
            .patched_ranges
            .iter()
            .filter(|r| r.kind == "cut10c")
            .filter_map(|r| r.target_rva)
            .collect();
        assert_eq!(starts.len(), 152);
        assert_eq!(plan.extra_continuations.len(), 228);
        starts.extend(plan.extra_continuations.values().copied());
        let mut image = vec![0u8; p.size_of_image as usize];
        for name in [".nvi", ".nvpd"] {
            let s = p.section(name).unwrap();
            let at = s.virtual_address as usize;
            let off = s.pointer_to_raw_data as usize;
            let len = s.virtual_size as usize;
            image[at..at + len].copy_from_slice(&file[off..off + len]);
        }
        let base = image.as_ptr() as u64;
        let records = p.parse_pdata(&file)?;
        let mut depth = 0i32;
        let mut count = 0;
        let mut saves = vec![];
        for rf in &records[299257..] {
            let entry = IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: rf.begin_rva,
                EndAddress: rf.end_rva,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                    UnwindData: rf.unwind_rva,
                },
            };
            if starts.remove(&rf.begin_rva)
                || rf.begin_rva == p.entry_point_rva
                || rf.begin_rva
                    == u32::from_le_bytes(
                        image[plan.nvi_rva as usize + 8..plan.nvi_rva as usize + 12].try_into()?,
                    )
            {
                depth = 0;
                saves.clear();
            }
            let code = &image[rf.begin_rva as usize..rf.end_rva as usize];
            for ins in Decoder::with_ip(64, code, rf.begin_rva.into(), 0) {
                assert!(!ins.is_invalid());
                // Entry-shim trap path branches before the success epilogue.
                if ins.ip()
                    == u64::from(p.entry_point_rva)
                        + u64::from(crate::entry_shim::trap_offset(
                            plan.entry_shim_tls_index0_guarded,
                        ))
                {
                    depth = 40
                }
                let mut stack = [0u64; 256];
                stack[200] = 0x123456;
                for &(offset, reg) in &saves {
                    stack[200 - offset] = reg as u64;
                }
                let top = stack.as_ptr().wrapping_add(200);
                let mut ctx = CONTEXT {
                    Rip: base + ins.ip(),
                    Rsp: top.wrapping_sub(depth as usize / 8) as u64,
                    ..Default::default()
                };
                let mut frame = 0;
                let mut handler = std::ptr::null_mut();
                unsafe {
                    RtlVirtualUnwind(
                        0,
                        base,
                        ctx.Rip,
                        &entry,
                        &mut ctx,
                        &mut handler,
                        &mut frame,
                        std::ptr::null_mut(),
                    );
                }
                assert_eq!(
                    (ctx.Rip, ctx.Rsp),
                    (0x123456, top.wrapping_add(1) as u64),
                    "RVA {:#x} depth {depth}",
                    ins.ip()
                );
                for &(_, r) in &saves {
                    let actual = match r {
                        Register::RBX => ctx.Rbx,
                        Register::RSI => ctx.Rsi,
                        Register::RDI => ctx.Rdi,
                        Register::RBP => ctx.Rbp,
                        Register::R12 => ctx.R12,
                        Register::R13 => ctx.R13,
                        Register::R14 => ctx.R14,
                        Register::R15 => ctx.R15,
                        _ => unreachable!(),
                    };
                    assert_eq!(actual, r as u64);
                }
                if ins.flow_control() == FlowControl::Next {
                    if ins.op0_register() == Register::RSP
                        && matches!(ins.mnemonic(), Mnemonic::Sub | Mnemonic::Add)
                    {
                        let size = ins.immediate(1) as i32;
                        depth += if ins.mnemonic() == Mnemonic::Add {
                            -size
                        } else {
                            size
                        };
                    } else {
                        depth -= ins.stack_pointer_increment();
                    }
                    if ins.mnemonic() == Mnemonic::Push
                        && matches!(
                            ins.op0_register(),
                            Register::RBX
                                | Register::RBP
                                | Register::RDI
                                | Register::RSI
                                | Register::R12
                                | Register::R13
                                | Register::R14
                                | Register::R15
                        )
                    {
                        saves.push((depth as usize / 8, ins.op0_register()));
                    }
                }
                count += 1;
            }
        }
        assert!(starts.is_empty());
        eprintln!(
            "RtlVirtualUnwind: {} records, {count} instruction boundaries, 152 adapters, 228 extra continuations, SGA and shim",
            records.len() - 299257
        );
        Ok(())
    }
}
