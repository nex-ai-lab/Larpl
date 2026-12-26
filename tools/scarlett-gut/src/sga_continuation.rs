use anyhow::{Context, Result, ensure};

use crate::pe::{
    DD_EXCEPTION, DD_IMPORT, IMAGE_SCN_CNT_CODE, IMAGE_SCN_CNT_INITIALIZED_DATA,
    IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ, Pe64, RuntimeFunction,
};
use crate::thunks::encode_rel32_branch;
use crate::{entry_shim, extra};
use iced_x86::{Code, Decoder, DecoderOptions, Register};
use std::collections::BTreeMap;

pub const FLUSH_RVA: u32 = 0x32520;
pub const FLUSH_EXPORT: &str = "nvi_sga_flush_gfx_state_32520";
const PUSHES: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const STUB_LEN: u32 = 11;
const RESUME_RVA: u32 = FLUSH_RVA + PUSHES.len() as u32;
const MAGIC: &[u8; 8] = b"NVISGA01";
pub const HEADER_LEN: usize = 16;
pub const NVPD_CHARACTERISTICS: u32 = IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ;
const RECORD_LEN: u32 = 12;

// The entire fragment is a prologue. Include the final jump in its bounds so
// an unwind at that instruction reverses the three pushes as well.
const UNWIND: [u8; 12] = [1, 11, 3, 0, 6, 0xd0, 4, 0xe0, 2, 0xf0, 0, 0];

fn at_rva<'a>(pe: &Pe64, bytes: &'a [u8], rva: u32, len: usize) -> Result<&'a [u8]> {
    let off = pe
        .rva_to_offset(rva)
        .with_context(|| format!("unmapped RVA {rva:#x}"))?;
    bytes
        .get(off..off.checked_add(len).context("RVA range overflow")?)
        .with_context(|| format!("truncated range at RVA {rva:#x}"))
}

pub struct Fragment {
    pub start: u32,
    pub end: u32,
    pub unwind: Vec<u8>,
}

impl Fragment {
    pub fn shim_records(start: u32, split_tail: bool, tls_guard: bool) -> Vec<Self> {
        let mut first = Self::shim(start, tls_guard);
        if !split_tail {
            return vec![first];
        }
        let tail = entry_shim::tail_offset(tls_guard);
        let trap = entry_shim::trap_offset(tls_guard);
        let len = entry_shim::code_len(tls_guard);
        // At +tail the successful path already restored RSP. Wine does not
        // consistently recognize a bare E9 as the end of this epilogue.
        // The failed-init / TLS-guard trap at +trap is reached with the frame still live.
        first.end = start + tail;
        first.unwind[1] = tail as u8;
        vec![
            first,
            Self {
                start: start + tail,
                end: start + trap,
                unwind: vec![1, 5, 0, 0],
            },
            Self {
                start: start + trap,
                end: start + len,
                unwind: vec![1, 3, 1, 0, 0, 0x42, 0, 0],
            },
        ]
    }

    fn shim(start: u32, tls_guard: bool) -> Self {
        Self {
            start,
            end: start + entry_shim::code_len(tls_guard),
            unwind: entry_shim::UNWIND.to_vec(),
        }
    }
}

fn continuation(src: u32, bytes: &[u8], start: u32) -> Result<(Vec<u8>, Fragment)> {
    let mut code = extra::relocate(bytes, src, start)?;
    let mut ops = Vec::new();
    let mut d = Decoder::with_ip(64, bytes, src.into(), DecoderOptions::NONE);
    while d.can_decode() {
        let i = d.decode();
        let pos = u8::try_from(d.position())?;
        match i.code() {
            Code::Push_r64
                if matches!(
                    i.op0_register(),
                    Register::RBX
                        | Register::RBP
                        | Register::RDI
                        | Register::RSI
                        | Register::R12
                        | Register::R13
                        | Register::R14
                        | Register::R15
                ) =>
            {
                ops.push(vec![pos, (i.op0_register().number() as u8) << 4]);
            }
            Code::Sub_rm64_imm8 | Code::Sub_rm64_imm32 if i.op0_register() == Register::RSP => {
                let n = i.immediate(1);
                ensure!(
                    n > 0 && n.is_multiple_of(8) && n / 8 <= u64::from(u16::MAX),
                    "unsupported stack allocation"
                );
                if n <= 128 {
                    ops.push(vec![pos, (((n / 8 - 1) as u8) << 4) | 2]);
                } else {
                    let [lo, hi] = ((n / 8) as u16).to_le_bytes();
                    ops.push(vec![pos, 1, lo, hi]);
                }
            }
            Code::Nopd | Code::Nop_rm32 => {}
            // Win64 volatile register operations in the retail entry set.
            // None save nonvolatiles or change the stack/frame pointer.
            Code::Cmp_rm8_imm8 if i.memory_base() == Register::RIP => {}
            Code::Mov_r8_imm8 if i.op0_register() == Register::DL => {}
            Code::And_rm32_imm32 if i.op0_register() == Register::ECX => {}
            Code::Shr_rm32_imm8 if i.op0_register() == Register::EAX => {}
            Code::Movzx_r32_rm8 | Code::Sub_r64_rm64
                if i.op0_register().full_register() == Register::RAX => {}

            // Only volatile destinations can change without a corresponding save.
            Code::Lea_r64_m
            | Code::Mov_r64_rm64
            | Code::Mov_r32_rm32
            | Code::Mov_rm32_r32
            | Code::Mov_rm64_r64
                if matches!(
                    i.op0_register().full_register(),
                    Register::RAX
                        | Register::RCX
                        | Register::RDX
                        | Register::R8
                        | Register::R9
                        | Register::R10
                        | Register::R11
                ) => {}
            _ => anyhow::bail!(
                "unsupported continuation instruction {:?} at {:#x}",
                i.code(),
                i.ip()
            ),
        }
    }
    let len = u32::try_from(code.len())?;
    code.extend_from_slice(&encode_rel32_branch(0xe9, start + len, src + len)?);
    // Treat the tail jump as part of the prologue (no epilogue simulation).
    let mut unwind = vec![1, u8::try_from(code.len())?, 0, 0];
    for op in ops.into_iter().rev() {
        unwind.extend(op);
    }
    unwind[2] = u8::try_from((unwind.len() - 4) / 2)?;
    unwind.resize(unwind.len().next_multiple_of(4), 0);
    Ok((
        code,
        Fragment {
            start,
            end: start + len + 5,
            unwind,
        },
    ))
}

pub fn append_stub(
    nvi: &mut Vec<u8>,
    base: u32,
    pe: &Pe64,
    original: &[u8],
    src: u32,
    len: u32,
) -> Result<Fragment> {
    let bytes = at_rva(pe, original, src, len as usize)?;
    if src == FLUSH_RVA {
        ensure!(
            bytes == PUSHES,
            "graphics-state continuation prologue has changed"
        );
    }
    nvi.resize(nvi.len().next_multiple_of(16), 0xcc);
    let start = base + u32::try_from(nvi.len())?;
    let (code, fragment) = continuation(src, bytes, start)?;
    nvi.extend(code);
    if src == FLUSH_RVA {
        nvi[..8].copy_from_slice(MAGIC);
        nvi[8..12].copy_from_slice(&start.to_le_bytes());
    }
    Ok(fragment)
}

fn strictly_ascending(table: &[RuntimeFunction]) -> bool {
    table.iter().all(|entry| entry.begin_rva < entry.end_rva)
        && table
            .windows(2)
            .all(|pair| pair[0].begin_rva < pair[1].begin_rva)
}

pub fn exception_data(
    pe: &Pe64,
    original: &[u8],
    fragments: &[Fragment],
    section_rva: u32,
) -> Result<(Vec<u8>, u32)> {
    let dd = pe.data_dirs[DD_EXCEPTION];
    ensure!(
        dd.rva != 0 && dd.size != 0 && dd.size.is_multiple_of(RECORD_LEN),
        "missing original exception table"
    );
    let previous = pe.parse_pdata(original)?;
    ensure!(strictly_ascending(&previous), "unsorted original table");
    let mut end = previous.last().context("empty original table")?.end_rva;
    let table_len = dd
        .size
        .checked_add(u32::try_from(fragments.len() * 12)?)
        .context("table overflow")?;
    let mut result = at_rva(pe, original, dd.rva, dd.size as usize)?.to_vec();
    // Reverse unwind storage preserves the v1 SGA-then-shim payload exactly.
    let mut cursor = section_rva
        .checked_add(table_len)
        .context("unwind overflow")?;
    let mut offsets = Vec::new();
    for f in fragments.iter().rev() {
        offsets.push(cursor);
        cursor = cursor
            .checked_add(u32::try_from(f.unwind.len())?)
            .context("unwind overflow")?;
    }
    for (f, offset) in fragments.iter().zip(offsets.into_iter().rev()) {
        ensure!(
            end <= f.start && f.start < f.end,
            "overlapping runtime functions"
        );
        end = f.end;
        for word in [f.start, f.end, offset] {
            result.extend(word.to_le_bytes());
        }
    }
    for f in fragments.iter().rev() {
        result.extend(&f.unwind);
    }
    Ok((result, table_len))
}

#[cfg(test)]
pub fn verify(
    original: &Pe64,
    old: &[u8],
    patched: &Pe64,
    new: &[u8],
    before: &[RuntimeFunction],
    after: &[RuntimeFunction],
) -> Result<Option<u32>> {
    verify_with_shim(
        original,
        old,
        patched,
        new,
        before,
        after,
        None,
        &[],
        &BTreeMap::new(),
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_with_shim(
    original: &Pe64,
    old: &[u8],
    patched: &Pe64,
    new: &[u8],
    before: &[RuntimeFunction],
    after: &[RuntimeFunction],
    shim: Option<entry_shim::VerifiedShim>,
    extras: &[extra::Extra],
    continuations: &BTreeMap<u32, u32>,
    ranges: &[crate::patcher::PatchedRange],
) -> Result<Option<u32>> {
    let Some(section) = patched.section(".nvi") else {
        return Ok(None);
    };
    let nvi_rva = section.virtual_address;
    let within_nvi = |rva: u32, len: u32| {
        rva.checked_sub(nvi_rva)
            .and_then(|offset| offset.checked_add(len))
            .is_some_and(|end| end <= section.virtual_size && end <= section.size_of_raw_data)
    };
    if !within_nvi(nvi_rva, HEADER_LEN as u32) {
        return Ok(None);
    }
    let header = at_rva(patched, new, nvi_rva, HEADER_LEN)?;
    let sga = &header[..8] == MAGIC;
    let mut fragments = if crate::cut10c::enabled(extras) {
        crate::cut10c::reconstruct(patched, new, ranges)?
    } else {
        Vec::new()
    };
    if let Some(shim) = shim {
        fragments.extend(Fragment::shim_records(
            shim.rva,
            crate::cut10c::enabled(extras),
            shim.tls_index0_guarded,
        ));
    }
    ensure!(
        continuations.len() == extras.iter().filter(|x| x.needs_continuation).count(),
        "continuation count mismatch"
    );
    for x in extras.iter().filter(|x| x.needs_continuation) {
        let start = *continuations
            .get(&x.rva)
            .context("missing extra continuation")?;
        ensure!(
            start.is_multiple_of(16) && within_nvi(start, x.displaced_len() + 5),
            "continuation bounds"
        );
        let bytes = at_rva(original, old, x.rva, x.displaced_len() as usize)?;
        let (code, fragment) = continuation(x.rva, bytes, start)?;
        ensure!(
            at_rva(patched, new, start, code.len())? == code,
            "extra continuation mismatch"
        );
        fragments.push(fragment);
    }
    if !sga && fragments.is_empty() {
        return Ok(None);
    }
    let mut result = None;
    if sga {
        ensure!(header[12..16] == [0; 4], "invalid SGA continuation header");
        let rva = u32::from_le_bytes(header[8..12].try_into()?);
        ensure!(
            within_nvi(rva, STUB_LEN) && rva >= nvi_rva + HEADER_LEN as u32,
            "SGA continuation is outside .nvi"
        );
        let code = at_rva(patched, new, rva, STUB_LEN as usize)?;
        ensure!(
            code[..6] == PUSHES && at_rva(original, old, FLUSH_RVA, 6)? == PUSHES,
            "SGA continuation does not replay the original pushes"
        );
        let rel = i32::from_le_bytes(code[7..11].try_into()?);
        ensure!(
            code[6] == 0xe9
                && i64::from(rva) + i64::from(STUB_LEN) + i64::from(rel) == i64::from(RESUME_RVA),
            "SGA continuation does not jump to the original body"
        );
        ensure!(
            at_rva(patched, new, RESUME_RVA, 13)? == at_rva(original, old, RESUME_RVA, 13)?,
            "SGA continuation resume prologue differs from retail"
        );
        ensure!(
            section.characteristics
                == IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ
                && rva.checked_add(STUB_LEN) == nvi_rva.checked_add(section.virtual_size),
            "SGA .nvi must be RX code ending with the continuation"
        );
        fragments.push(Fragment {
            start: rva,
            end: rva + STUB_LEN,
            unwind: UNWIND.to_vec(),
        });
        result = Some(rva);
    }
    let nvid = patched
        .section(".nvid")
        .context("missing SGA import section .nvid")?;
    let imports = patched.data_dirs[DD_IMPORT];
    ensure!(
        imports
            .rva
            .checked_sub(nvid.virtual_address)
            .and_then(|offset| offset.checked_add(imports.size))
            .is_some_and(|end| end <= nvid.virtual_size.min(nvid.size_of_raw_data)),
        "SGA import directory is outside non-executable .nvid"
    );

    let nvpd = patched
        .section(".nvpd")
        .context("missing extended exception section .nvpd")?;
    ensure!(
        nvpd.characteristics == NVPD_CHARACTERISTICS,
        ".nvpd must be read-only initialized data (0x40000040)"
    );
    ensure!(
        nvpd.virtual_address
            .is_multiple_of(patched.section_alignment)
            && nvpd
                .pointer_to_raw_data
                .is_multiple_of(patched.file_alignment)
            && nvpd.size_of_raw_data.is_multiple_of(patched.file_alignment),
        ".nvpd section alignment is invalid"
    );
    let prior_dir = original.data_dirs[DD_EXCEPTION];
    let new_dir = patched.data_dirs[DD_EXCEPTION];
    let added_records = fragments.len();
    let (expected, table_size) = exception_data(original, old, &fragments, nvpd.virtual_address)?;
    ensure!(
        new_dir.size == table_size
            && new_dir.rva == nvpd.virtual_address
            && nvpd.virtual_size as usize == expected.len()
            && nvpd.virtual_size <= nvpd.size_of_raw_data
            && at_rva(patched, new, new_dir.rva, expected.len())? == expected,
        "invalid continuation exception record or unwind operations"
    );
    for code in patched
        .sections
        .iter()
        .filter(|s| s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0)
    {
        let overlap = |a: u32, a_len: u32, b: u32, b_len: u32| {
            u64::from(a) < u64::from(b) + u64::from(b_len)
                && u64::from(b) < u64::from(a) + u64::from(a_len)
        };
        ensure!(
            !overlap(
                code.virtual_address,
                code.virtual_size,
                nvpd.virtual_address,
                nvpd.virtual_size
            ) && !overlap(
                code.pointer_to_raw_data,
                code.size_of_raw_data,
                nvpd.pointer_to_raw_data,
                nvpd.size_of_raw_data
            ),
            "exception data overlaps executable section {}",
            code.name
        );
    }
    ensure!(
        strictly_ascending(after),
        "extended exception table is not strictly ascending"
    );
    ensure!(
        after.len() == before.len() + added_records && after.starts_with(before),
        "original exception records were changed"
    );
    let original_table = at_rva(original, old, prior_dir.rva, prior_dir.size as usize)?;
    ensure!(
        !original_table.is_empty()
            && original_table == at_rva(patched, new, new_dir.rva, prior_dir.size as usize)?,
        "original exception table bytes were changed"
    );
    let nvi_bytes = at_rva(patched, new, nvi_rva, section.virtual_size as usize)?;
    ensure!(
        !nvi_bytes
            .windows(original_table.len())
            .any(|window| window == original_table),
        "SGA .nvi contains a copy of the original exception table"
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unwind_walk_recovers_caller_at_every_instruction_boundary() -> Result<()> {
        // push rsi; push rdi; sub rsp,78h. Model the stack at each control PC
        // and consume only unwind operations already executed at that PC.
        let (_, f) = continuation(0x1000, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x78], 0x2000)?;
        assert_eq!(f.unwind[..4], [1, 11, 3, 0]);
        for (pc, mut sp) in [(0, 17), (1, 16), (2, 15), (6, 0), (10, 0)] {
            let mut stack = [0; 18];
            stack[17] = 0x123456;
            stack[16] = 0x5555;
            stack[15] = 0x7777;
            let mut restored = vec![];
            for op in f.unwind[4..10].as_chunks::<2>().0 {
                if op[0] > pc {
                    continue;
                }
                let info = op[1] >> 4;
                match op[1] & 15 {
                    0 => {
                        restored.push((info, stack[sp]));
                        sp += 1;
                    }
                    2 => sp += usize::from(info) + 1,
                    _ => panic!("unexpected unwind operation"),
                }
            }
            assert_eq!(stack[sp], 0x123456);
            if pc >= 2 {
                assert_eq!(restored, [(7, 0x7777), (6, 0x5555)]);
            }
        }
        let (_, large) = continuation(0x1000, &[0x48, 0x81, 0xec, 0x00, 0x02, 0, 0], 0x2000)?;
        assert_eq!(large.unwind, [1, 12, 2, 0, 7, 1, 64, 0]);
        Ok(())
    }

    #[test]
    fn relocate_rip_preserves_target_and_rejects_unmodeled_saves() -> Result<()> {
        let (code, frag) = continuation(0x1000, &[0x48, 0x8b, 0x05, 0x40, 0, 0, 0], 0x3000)?;
        let mut dec = Decoder::with_ip(64, &code, 0x3000, 0);
        assert_eq!(dec.decode().ip_rel_memory_address(), 0x1047);
        assert_eq!(dec.decode().near_branch_target(), 0x1007);
        assert_eq!(frag.unwind, [1, 12, 0, 0]);
        assert!(continuation(0x1000, &[0xe8, 0, 0, 0, 0], 0x3000).is_err());
        assert!(continuation(0x1000, &[0x48, 0x89, 0x5c, 0x24, 8], 0x3000).is_err());
        Ok(())
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn win64_virtual_unwind_replays_partial_and_complete_m6_prologue() -> Result<()> {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            CONTEXT, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0, RtlVirtualUnwind,
        };
        let (code, f) = continuation(0x1000, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x78], 16)?;
        let mut image = [0u8; 128];
        image[16..16 + code.len()].copy_from_slice(&code);
        image[64..64 + f.unwind.len()].copy_from_slice(&f.unwind);
        let base = image.as_ptr() as u64;
        let entry = IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: f.start,
            EndAddress: f.end,
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindData: 64 },
        };
        let mut stack = [0u64; 19];
        stack[15..18].copy_from_slice(&[0x7777, 0x5555, 0x123456]);
        for (pc, sp) in [(0, 17), (1, 16), (2, 15), (6, 0)] {
            let mut context = CONTEXT {
                Rip: base + 16 + pc,
                Rsp: stack.as_ptr().wrapping_add(sp) as u64,
                ..Default::default()
            };
            let mut frame = 0;
            let mut handler = std::ptr::null_mut();
            // Both the code and unwind bytes are mapped in image, and the
            // synthetic stack includes every saved register and return slot.
            unsafe {
                RtlVirtualUnwind(
                    0,
                    base,
                    context.Rip,
                    &entry,
                    &mut context,
                    &mut handler,
                    &mut frame,
                    std::ptr::null_mut(),
                );
            }
            assert_eq!(context.Rip, 0x123456);
            assert_eq!(context.Rsp, stack.as_ptr().wrapping_add(18) as u64);
            if pc >= 1 {
                assert_eq!(context.Rsi, 0x5555);
            }
            if pc >= 2 {
                assert_eq!(context.Rdi, 0x7777);
            }
        }
        Ok(())
    }
    #[test]
    fn retail_manifest_windows_and_unwind_guards() -> Result<()> {
        let entries: Vec<extra::Extra> = serde_json::from_str(include_str!(
            "../manifests/cut10_runtime_entry_detours.json"
        ))?;
        assert_eq!(entries.len(), 272);
        assert!(entries.windows(2).all(|w| w[0].rva < w[1].rva));
        let mut count = 0;
        for item in entries {
            let bytes = hex::decode(&item.expected_prologue_hex)?;
            assert_eq!(bytes.len(), item.displaced_len() as usize);
            if item.needs_continuation {
                let (code, record) = continuation(item.rva, &bytes, 0xb080000)?;
                assert_eq!(record.unwind[1] as usize, code.len());
                count += 1;
            }
        }
        assert_eq!(count, 227);
        for bad in [
            &[0x48, 0x2b, 0x1a][..],         // sub rbx,[rdx]
            &[0x81, 0xe4, 0xff, 0x0f, 0, 0], // and esp,4095
            &[0xc1, 0xeb, 5],                // shr ebx,5
            &[0xb3, 1],                      // mov bl,1
            &[0x0f, 0xb6, 0x1a],             // movzx ebx,byte [rdx]
        ] {
            assert!(continuation(0x1000, bad, 0x2000).is_err());
        }
        Ok(())
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn win64_virtual_unwind_all_runtime_continuations() -> Result<()> {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            CONTEXT, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0, RtlVirtualUnwind,
        };
        let entries: Vec<extra::Extra> = serde_json::from_str(include_str!(
            "../manifests/cut10_runtime_entry_detours.json"
        ))?;
        for item in entries.iter().filter(|x| x.needs_continuation) {
            let bytes = hex::decode(&item.expected_prologue_hex)?;
            let (code, f) = continuation(item.rva, &bytes, 16)?;
            let mut image = [0u8; 128];
            image[16..16 + code.len()].copy_from_slice(&code);
            image[64..64 + f.unwind.len()].copy_from_slice(&f.unwind);
            let base = image.as_ptr() as u64;
            let entry = IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: f.start,
                EndAddress: f.end,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindData: 64 },
            };
            let mut decoder = Decoder::new(64, &bytes, 0);
            let mut depth = 0;
            let mut saves = Vec::new();
            loop {
                // Model executed instructions independently of the unwind codes.
                let mut stack = vec![0u64; depth + 1];
                stack[depth] = 0x123456;
                for &(offset, reg) in &saves {
                    stack[depth - offset] = reg as u64;
                }
                let mut context = CONTEXT {
                    Rip: base + 16 + decoder.position() as u64,
                    Rsp: stack.as_ptr() as u64,
                    ..Default::default()
                };
                let mut frame = 0;
                let mut handler = std::ptr::null_mut();
                // The image contains this function and its unwind record.
                // The stack models the saved registers up to the control PC.
                unsafe {
                    RtlVirtualUnwind(
                        0,
                        base,
                        context.Rip,
                        &entry,
                        &mut context,
                        &mut handler,
                        &mut frame,
                        std::ptr::null_mut(),
                    );
                }
                assert_eq!(context.Rip, 0x123456, "at {:#x}", item.rva);
                assert_eq!(context.Rsp, stack.as_ptr().wrapping_add(stack.len()) as u64);
                for &(_, reg) in &saves {
                    let restored = match reg {
                        Register::RBX => context.Rbx,
                        Register::RDI => context.Rdi,
                        Register::RSI => context.Rsi,
                        Register::RBP => context.Rbp,
                        Register::R12 => context.R12,
                        Register::R13 => context.R13,
                        Register::R14 => context.R14,
                        Register::R15 => context.R15,
                        _ => unreachable!(),
                    };
                    assert_eq!(restored, reg as u64);
                }
                if !decoder.can_decode() {
                    break;
                }
                let ins = decoder.decode();
                if ins.mnemonic() == iced_x86::Mnemonic::Push {
                    depth += 1;
                    saves.push((depth, ins.op0_register()));
                } else if ins.op0_register() == Register::RSP {
                    depth += ins.immediate(1) as usize / 8;
                }
            }
        }
        Ok(())
    }
}
