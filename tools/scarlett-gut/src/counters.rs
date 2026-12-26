//! RDPRU and RDPID have no instruction-sized Win64 replacements. Jump to a
//! private aligned call frame, then replay the whole stolen suffix and resume.
use crate::{
    extra,
    pe::Pe64,
    scan::{ConsoleInsnKind, ConsoleInsnSite, ScanResult},
    thunks::encode_rel32_branch,
};
use anyhow::{Context, Result, ensure};
use iced_x86::{Code, Decoder, DecoderOptions, Instruction, MemoryOperand, Register, code_asm::*};

pub const API: [&str; 2] = ["QueryPerformanceCounter", "GetCurrentProcessorNumber"];
pub const DLL: &str = "KERNEL32.dll";
pub fn sites(scan: &ScanResult) -> impl Iterator<Item = &ConsoleInsnSite> {
    scan.console_insns
        .iter()
        .filter(|s| matches!(s.kind, ConsoleInsnKind::Rdpru | ConsoleInsnKind::Rdpid))
}
pub fn bytes<'a>(pe: &Pe64, data: &'a [u8], rva: u32) -> Result<&'a [u8]> {
    let sec = pe.section_containing_rva(rva).context("counter section")?;
    let start = pe.rva_to_offset(rva).context("counter RVA")?;
    let end =
        sec.pointer_to_raw_data as usize + sec.virtual_size.min(sec.size_of_raw_data) as usize;
    let raw = data.get(start..end).context("counter window")?;
    Ok(&raw[..extra::window(raw, rva)?])
}

pub fn emit(raw: &[u8], site: u32, start: u32, iat: u32) -> Result<Vec<u8>> {
    let ins = Decoder::with_ip(64, raw, site.into(), DecoderOptions::NONE).decode();
    ensure!(
        matches!(ins.code(), Code::Rdpru | Code::Rdpid_r64),
        "invalid counter site"
    );
    let pru = ins.code() == Code::Rdpru;
    let mut a = CodeAssembler::new(64)?;
    // Reserve result slots above all saved registers so even RSP is a legal
    // RDPID destination (the final POP changes the stack after restoration).
    if pru {
        a.push(0)?;
    }
    a.push(0)?;
    a.pushfq()?;
    let saved = [rax, rcx, rdx, rbx, rdi, r8, r9, r10, r11, rbp];
    for reg in saved {
        a.push(reg)?;
    }
    a.mov(rbp, rsp)?;
    let result = ((saved.len() + 1) * 8) as i32;
    let mut done = a.create_label();
    if pru {
        a.cmp(ecx, 1)?;
        a.ja(done)?;
    }
    // Win64 home area + QPC output below an aligned XSAVE area. Mask only
    // x87, SSE, AVX and AVX-512 components (standard format, 2688 bytes).
    a.cld()?;
    a.and(rsp, -64)?;
    a.sub(rsp, 64 + 2688)?;
    a.mov(eax, 1)?;
    a.cpuid()?;
    a.test(ecx, 1 << 27)?;
    let mut legacy = a.create_label();
    let mut invoke = a.create_label();
    a.jz(legacy)?;
    a.lea(rdi, ptr(rsp + 64 + 512))?;
    a.xor(eax, eax)?;
    a.mov(ecx, 8)?;
    a.rep().stosq()?;
    a.xgetbv()?;
    a.and(eax, 0xe7)?;
    a.xor(edx, edx)?;
    a.mov(ebx, eax)?;
    a.xsave64(ptr(rsp + 64))?;
    a.jmp(invoke)?;
    a.set_label(&mut legacy)?;
    a.xor(ebx, ebx)?;
    a.fxsave64(ptr(rsp + 64))?;
    a.set_label(&mut invoke)?;
    if pru {
        a.lea(rcx, ptr(rsp + 32))?;
        a.mov(qword_ptr(rcx), 0)?;
    }
    let slot = if pru {
        iat
    } else {
        iat.checked_add(8).context("IAT overflow")?
    };
    a.add_instruction(Instruction::with1(
        Code::Call_rm64,
        MemoryOperand::with_base_displ_size(Register::RIP, i64::from(slot), 4),
    )?)?;
    if pru {
        a.mov(edx, dword_ptr(rsp + 36))?;
        a.mov(qword_ptr(rbp + result + 8), rdx)?;
        a.mov(eax, dword_ptr(rsp + 32))?;
    } else {
        a.mov(eax, eax)?;
    }
    a.mov(qword_ptr(rbp + result), rax)?;
    let mut restore = a.create_label();
    a.test(ebx, ebx)?;
    a.jz(restore)?;
    a.mov(eax, ebx)?;
    a.xor(edx, edx)?;
    a.xrstor64(ptr(rsp + 64))?;
    a.jmp(done)?;
    a.set_label(&mut restore)?;
    a.fxrstor64(ptr(rsp + 64))?;
    a.set_label(&mut done)?;
    a.mov(rsp, rbp)?;
    for reg in saved.into_iter().rev() {
        a.pop(reg)?;
    }
    a.popfq()?;
    if pru {
        a.pop(rax)?;
        a.pop(rdx)?;
    } else {
        a.add_instruction(Instruction::with1(Code::Pop_r64, ins.op0_register())?)?;
    }
    let mut code = a.assemble(start.into())?;
    code.extend(extra::relocate(
        &raw[ins.len()..],
        ins.next_ip() as u32,
        start + code.len() as u32,
    )?);
    code.extend(encode_rel32_branch(
        0xe9,
        start + code.len() as u32,
        site + raw.len() as u32,
    )?);
    Ok(code)
}

pub fn verify(
    pe: &Pe64,
    data: &[u8],
    old: &Pe64,
    input: &[u8],
    scan: &ScanResult,
) -> Result<Vec<crate::patcher::PatchedRange>> {
    let mut ranges = vec![];
    if scan.rdpru_count + scan.rdpid_count == 0 {
        return Ok(ranges);
    }
    let imports = pe.parse_imports(data)?;
    let slots = imports
        .iter()
        .find(|d| {
            d.dll_name.eq_ignore_ascii_case(DLL)
                && d.symbols
                    .iter()
                    .map(|s| s.name.as_deref())
                    .eq(API.map(Some))
                && pe
                    .section_containing_rva(d.first_thunk)
                    .is_some_and(|s| s.name == ".nvid")
        })
        .context("missing Win64 counter imports")?;
    let section = pe.section(".nvi").context("missing .nvi")?;
    for s in sites(scan) {
        let raw = bytes(old, input, s.rva)?;
        let off = pe.rva_to_offset(s.rva).context("counter entry")?;
        let stub = (s.rva + 5)
            .checked_add_signed(crate::pe::read_u32(data, off + 1)? as i32)
            .context("counter branch")?;
        let code = emit(raw, s.rva, stub, slots.first_thunk)?;
        let pos = pe.rva_to_offset(stub).context("counter stub")?;
        ensure!(
            stub >= section.virtual_address
                && u64::from(stub) + code.len() as u64
                    <= u64::from(section.virtual_address) + u64::from(section.virtual_size)
                && data.get(pos..pos + code.len()) == Some(&code)
                && data[off] == 0xe9
                && data[off + 5..off + raw.len()].iter().all(|&b| b == 0x90),
            "wrong counter rewrite at {:#x}",
            s.rva
        );
        ranges.push(crate::patcher::PatchedRange {
            rva: s.rva,
            len: raw.len() as u32,
            kind: "counter".into(),
            detail: s.bytes_hex.clone(),
            target_rva: Some(stub),
        });
    }
    Ok(ranges)
}
