use anyhow::{Result, bail};
use iced_x86::{BlockEncoder, BlockEncoderOptions, Code, Decoder, DecoderOptions, Instruction, InstructionBlock, OpKind, Register};

/// Canonical multi-byte NOPs (Intel SDM Vol. 2B).
pub fn emit_nops(buf: &mut Vec<u8>, mut count: usize) {
    while count > 0 {
        let slice: &[u8] = match count {
            1 => &[0x90],
            2 => &[0x66, 0x90],
            3 => &[0x0F, 0x1F, 0x00],
            4 => &[0x0F, 0x1F, 0x40, 0x00],
            5 => &[0x0F, 0x1F, 0x44, 0x00, 0x00],
            6 => &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
            7 => &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
            8 => &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
            9 => &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
            _ => &[0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        };
        buf.extend_from_slice(slice);
        count -= slice.len();
    }
}

pub fn encode_rel32_branch(opcode: u8, from_rva: u32, to_rva: u32) -> Result<[u8; 5]> {
    let rel = (to_rva as i64) - (from_rva as i64 + 5);
    let rel32 = i32::try_from(rel)
        .map_err(|_| anyhow::anyhow!("rel32 overflow from {from_rva:#x} to {to_rva:#x}"))?;
    let mut out = [0u8; 5];
    out[0] = opcode;
    out[1..5].copy_from_slice(&rel32.to_le_bytes());
    Ok(out)
}

/// Reference semantics of `insertq` (matching `larp-loader::console_insn::insertq`).
#[cfg(all(test, unix, target_arch = "x86_64"))]
pub fn ref_insertq(dst: u64, src: u64, len: u8, index: u8) -> u64 {
    let mask = match len & 63 {
        0 => u64::MAX,
        n => (1u64 << n) - 1,
    };
    let at = index & 63;
    (dst & !(mask << at)) | ((src & mask) << at)
}

/// Emit an SSE2/SSE4.1-compatible thunk for `insertq xmm<dst>, xmm<src>, len, index`,
/// matching `larp-loader::console_insn::insertq_thunk::layout` bit-for-bit.
/// Must be placed at a 16-byte-aligned address so the `keep` mask is 16-byte aligned for `pand`.
pub fn emit_insertq_thunk(dst: u8, src: u8, len: u8, index: u8) -> Result<Vec<u8>> {
    let eff_len: u32 = match len & 63 {
        0 => 64,
        n => u32::from(n),
    };
    let eff_idx: u32 = u32::from(index & 63);
    if dst > 15 || src > 15 || eff_len + eff_idx > 64 {
        bail!("unsupported insertq parameters dst={dst} src={src} len={len} idx={index}");
    }
    let scratch = (0..16u8)
        .find(|&r| r != dst && r != src)
        .ok_or_else(|| anyhow::anyhow!("no scratch xmm"))?;

    let sse = |code: &mut Vec<u8>, prefix: u8, op: u8, reg: u8, rm: u8, mode: u8| {
        code.push(prefix);
        let rex = 0x40 | ((reg >> 3) << 2) | (rm >> 3);
        if rex != 0x40 {
            code.push(rex);
        }
        code.extend_from_slice(&[0x0F, op, mode | ((reg & 7) << 3) | (rm & 7)]);
    };

    let mut code = Vec::with_capacity(96);
    // lea rsp, [rsp - 16] (flags untouched)
    code.extend_from_slice(&[0x48, 0x8D, 0x64, 0x24, 0xF0]);
    // movdqu [rsp], xmm<scratch>
    sse(&mut code, 0xF3, 0x7F, scratch, 4, 0x00);
    code.push(0x24);
    // movdqa xmm<scratch>, xmm<src>
    sse(&mut code, 0x66, 0x6F, scratch, src, 0xC0);
    // psllq xmm<scratch>, 64 - eff_len
    sse(&mut code, 0x66, 0x73, 6, scratch, 0xC0);
    code.push((64 - eff_len) as u8);
    // psrlq xmm<scratch>, 64 - eff_len - eff_idx
    sse(&mut code, 0x66, 0x73, 2, scratch, 0xC0);
    code.push((64 - eff_len - eff_idx) as u8);
    // movq xmm<scratch>, xmm<scratch> (clears high qword)
    sse(&mut code, 0xF3, 0x7E, scratch, scratch, 0xC0);
    // pand xmm<dst>, [rip + keep]
    sse(&mut code, 0x66, 0xDB, dst, 5, 0x00);
    let keep_disp_off = code.len();
    code.extend_from_slice(&[0; 4]);
    // por xmm<dst>, xmm<scratch>
    sse(&mut code, 0x66, 0xEB, dst, scratch, 0xC0);
    // movdqu xmm<scratch>, [rsp]
    sse(&mut code, 0xF3, 0x6F, scratch, 4, 0x00);
    code.push(0x24);
    // lea rsp, [rsp + 16]
    code.extend_from_slice(&[0x48, 0x8D, 0x64, 0x24, 0x10]);
    // ret
    code.push(0xC3);

    // Align `keep` constant to 16 bytes
    while code.len() % 16 != 0 {
        code.push(0xCC);
    }
    let keep_off = code.len();
    let field = if eff_len == 64 {
        u64::MAX
    } else {
        ((1u64 << eff_len) - 1) << eff_idx
    };
    code.extend_from_slice(&(!field).to_le_bytes());
    code.extend_from_slice(&0u64.to_le_bytes());

    let disp = (keep_off as i32) - ((keep_disp_off + 4) as i32);
    code[keep_disp_off..keep_disp_off + 4].copy_from_slice(&disp.to_le_bytes());
    Ok(code)
}

#[derive(Debug, Clone)]
pub enum ClzeroLoopMatch {
    /// Form A (12 bytes starting at `clzero`):
    /// `clzero; add rax, 0x40; cmp rax, <limit>; jb -12`
    FormA {
        patch_rva: u32,
        patch_len: usize,
        cmp_bytes: Vec<u8>,
        limit_reg: u8,
    },
    /// Form B (15 bytes starting 7 bytes before `clzero`):
    /// `mov rax, <ptr>; add <ptr>, 0x40; clzero; cmp <ptr>, <limit>; jb -15`
    FormB {
        patch_rva: u32,
        patch_len: usize,
        mov_bytes: Vec<u8>,
        add_bytes: Vec<u8>,
        cmp_bytes: Vec<u8>,
        ptr_reg: u8,
        limit_reg: u8,
    },
}

/// Inspect `.text` around a `clzero` site and match either Form A or Form B loop.
pub fn match_clzero_loop(text_bytes: &[u8], text_rva: u32, clzero_rva: u32) -> Result<ClzeroLoopMatch> {
    let off = (clzero_rva - text_rva) as usize;
    // Try Form A first: clzero (3) + add rax, 0x40 (4) + cmp rax, reg (3) + jb -12 (2) = 12 bytes
    if off + 12 <= text_bytes.len() {
        let slice = &text_bytes[off..off + 12];
        let mut dec = Decoder::with_ip(64, slice, clzero_rva as u64, DecoderOptions::NONE);
        let i0 = dec.decode();
        let i1 = dec.decode();
        let i2 = dec.decode();
        let i3 = dec.decode();
        let form_a = i0.code() == Code::Clzeroq
            && i0.len() == 3
            && i1.code() == Code::Add_rm64_imm8
            && i1.op0_register() == Register::RAX
            && i1.try_immediate(1).ok() == Some(0x40)
            && matches!(i2.code(), Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64)
            && i2.op0_register() == Register::RAX
            && i2.op1_register().is_gpr64()
            && i2.op1_register() != Register::RAX
            && i3.code() == Code::Jb_rel8_64
            && i3.near_branch_target() == clzero_rva as u64;
        if form_a {
            let cmp_start = i0.len() + i1.len();
            let cmp_end = cmp_start + i2.len();
            let total = cmp_end + i3.len();
            return Ok(ClzeroLoopMatch::FormA {
                patch_rva: clzero_rva,
                patch_len: total,
                cmp_bytes: slice[cmp_start..cmp_end].to_vec(),
                limit_reg: i2.op1_register().number() as u8,
            });
        }
    }

    // Try Form B: starts 7 bytes before clzero:
    // mov rax, <ptr> (3) + add <ptr>, 0x40 (4) + clzero (3) + cmp <ptr>, <limit> (3) + jb -15 (2) = 15 bytes
    if off >= 7 && off + 8 <= text_bytes.len() {
        let start_rva = clzero_rva - 7;
        let slice = &text_bytes[off - 7..off + 8];
        let mut dec = Decoder::with_ip(64, slice, start_rva as u64, DecoderOptions::NONE);
        let i0 = dec.decode();
        let i1 = dec.decode();
        let i2 = dec.decode();
        let i3 = dec.decode();
        let i4 = dec.decode();
        let form_b = matches!(i0.code(), Code::Mov_rm64_r64 | Code::Mov_r64_rm64)
            && i0.op0_register() == Register::RAX
            && i0.op1_register().is_gpr64()
            && i0.op1_register() != Register::RAX
            && i1.code() == Code::Add_rm64_imm8
            && i1.op0_register() == i0.op1_register()
            && i1.try_immediate(1).ok() == Some(0x40)
            && i2.code() == Code::Clzeroq
            && i2.ip() == clzero_rva as u64
            && matches!(i3.code(), Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64)
            && i3.op0_register() == i0.op1_register()
            && i3.op1_register().is_gpr64()
            && i4.code() == Code::Jb_rel8_64
            && i4.near_branch_target() == start_rva as u64;
        if form_b {
            let mov_end = i0.len();
            let add_end = mov_end + i1.len();
            let clz_end = add_end + i2.len();
            let cmp_end = clz_end + i3.len();
            let total = cmp_end + i4.len();
            return Ok(ClzeroLoopMatch::FormB {
                patch_rva: start_rva,
                patch_len: total,
                mov_bytes: slice[0..mov_end].to_vec(),
                add_bytes: slice[mov_end..add_end].to_vec(),
                cmp_bytes: slice[clz_end..cmp_end].to_vec(),
                ptr_reg: i0.op1_register().number() as u8,
                limit_reg: i3.op1_register().number() as u8,
            });
        }
    }

    bail!("unrecognized clzero loop shape at RVA {clzero_rva:#x}")
}

/// Emit an AVX2 64-byte cache-line zeroing loop trampoline in `.nvi` that preserves
/// EVERY GPR (except the loop's own updated registers), YMM0 (all 256 bits), and leaves
/// exact `cmp` RFLAGS upon jumping back to `return_rva`.
pub fn emit_clzero_trampoline(
    m: &ClzeroLoopMatch,
    tramp_rva: u32,
) -> Result<Vec<u8>> {
    let (used_a, used_b, return_rva) = match m {
        ClzeroLoopMatch::FormA {
            patch_rva,
            patch_len,
            limit_reg,
            ..
        } => (0u8, *limit_reg, *patch_rva + *patch_len as u32),
        ClzeroLoopMatch::FormB {
            patch_rva,
            patch_len,
            ptr_reg,
            limit_reg,
            ..
        } => (*ptr_reg, *limit_reg, *patch_rva + *patch_len as u32),
    };
    // Pick low GPR (rcx=1, rdx=2, rbx=3) unused by the loop so no REX.B or SIB is needed.
    let tmp = [1u8, 2u8, 3u8]
        .into_iter()
        .find(|&r| r != 0 && r != used_a && r != used_b)
        .ok_or_else(|| anyhow::anyhow!("no free low scratch GPR for clzero trampoline"))?;

    let mut code = Vec::with_capacity(96);
    // lea rsp, [rsp - 32]
    code.extend_from_slice(&[0x48, 0x8D, 0x64, 0x24, 0xE0]);
    // vmovdqu ymmword ptr [rsp], ymm0
    code.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x04, 0x24]);
    // vpxor ymm0, ymm0, ymm0
    code.extend_from_slice(&[0xC5, 0xFD, 0xEF, 0xC0]);
    // push <tmp>
    code.push(0x50 + tmp);

    let loop_off = code.len();
    match m {
        ClzeroLoopMatch::FormA { cmp_bytes, .. } => {
            // mov <tmp>, rax
            code.extend_from_slice(&[0x48, 0x89, 0xC0 | tmp]);
            // and <tmp>, -64
            code.extend_from_slice(&[0x48, 0x83, 0xE0 | tmp, 0xC0]);
            // vmovdqa ymmword ptr [<tmp>], ymm0
            code.extend_from_slice(&[0xC5, 0xFD, 0x7F, tmp]);
            // vmovdqa ymmword ptr [<tmp> + 32], ymm0
            code.extend_from_slice(&[0xC5, 0xFD, 0x7F, 0x40 | tmp, 0x20]);
            // add rax, 0x40
            code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40]);
            // cmp rax, <limit>
            code.extend_from_slice(cmp_bytes);
        }
        ClzeroLoopMatch::FormB {
            mov_bytes,
            add_bytes,
            cmp_bytes,
            ..
        } => {
            // mov rax, <ptr>
            code.extend_from_slice(mov_bytes);
            // add <ptr>, 0x40
            code.extend_from_slice(add_bytes);
            // mov <tmp>, rax
            code.extend_from_slice(&[0x48, 0x89, 0xC0 | tmp]);
            // and <tmp>, -64
            code.extend_from_slice(&[0x48, 0x83, 0xE0 | tmp, 0xC0]);
            // vmovdqa ymmword ptr [<tmp>], ymm0
            code.extend_from_slice(&[0xC5, 0xFD, 0x7F, tmp]);
            // vmovdqa ymmword ptr [<tmp> + 32], ymm0
            code.extend_from_slice(&[0xC5, 0xFD, 0x7F, 0x40 | tmp, 0x20]);
            // cmp <ptr>, <limit>
            code.extend_from_slice(cmp_bytes);
        }
    }
    // jb loop_off
    let back = i8::try_from((loop_off as i64) - (code.len() as i64 + 2))
        .map_err(|_| anyhow::anyhow!("clzero loop back-branch out of rel8"))?;
    code.extend_from_slice(&[0x72, back as u8]);

    // pop <tmp> (flags untouched)
    code.push(0x58 + tmp);
    // vmovdqu ymm0, ymmword ptr [rsp] (flags untouched)
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x04, 0x24]);
    // lea rsp, [rsp + 32] (flags untouched)
    code.extend_from_slice(&[0x48, 0x8D, 0x64, 0x24, 0x20]);
    // jmp return_rva
    let jmp_rva = tramp_rva + code.len() as u32;
    let jmp = encode_rel32_branch(0xE9, jmp_rva, return_rva)?;
    code.extend_from_slice(&jmp);
    Ok(code)
}

#[derive(Debug, Clone)]
pub struct ClwbLoopMatch {
    pub patch_rva: u32,
    pub patch_len: usize,
    pub base_reg: u8,
    pub limit_reg: u8,
    pub add_bytes: Vec<u8>,
    pub cmp_bytes: Vec<u8>,
}

pub fn match_clwb_loop(text_bytes: &[u8], text_rva: u32, clwb_rva: u32) -> Result<ClwbLoopMatch> {
    let off = (clwb_rva - text_rva) as usize;
    let slice = text_bytes
        .get(off..off + 16)
        .ok_or_else(|| anyhow::anyhow!("clwb slice OOB at {clwb_rva:#x}"))?;
    let mut dec = Decoder::with_ip(64, slice, clwb_rva as u64, DecoderOptions::NONE);
    let i0 = dec.decode();
    let i1 = dec.decode();
    let i2 = dec.decode();
    let i3 = dec.decode();
    let ok = i0.code() == Code::Clwb_m8
        && i0.op0_kind() == OpKind::Memory
        && i0.memory_base().is_gpr64()
        && i1.code() == Code::Add_rm64_imm8
        && i1.op0_register() == i0.memory_base()
        && i1.try_immediate(1).ok() == Some(0x40)
        && matches!(i2.code(), Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64)
        && i2.op0_register() == i0.memory_base()
        && i2.op1_register().is_gpr64()
        && i3.code() == Code::Jbe_rel8_64
        && i3.near_branch_target() == clwb_rva as u64;
    if !ok {
        bail!("unrecognized clwb loop shape at RVA {clwb_rva:#x}");
    }
    let add_start = i0.len();
    let add_end = add_start + i1.len();
    let cmp_end = add_end + i2.len();
    let total = cmp_end + i3.len();
    Ok(ClwbLoopMatch {
        patch_rva: clwb_rva,
        patch_len: total,
        base_reg: i0.memory_base().number() as u8,
        limit_reg: i2.op1_register().number() as u8,
        add_bytes: slice[add_start..add_end].to_vec(),
        cmp_bytes: slice[add_end..cmp_end].to_vec(),
    })
}

/// Emit `clwb` publish-hook trampoline calling `[rip + hook_iat_rva]` with Win64 ABI
/// `(rcx = base, rdx = limit)` once per range, preserving all caller volatile GPRs and XMM0..XMM5,
/// then completing the pointer advance & `cmp` flags and returning to `loop_end`.
pub fn emit_clwb_hook_trampoline(
    m: &ClwbLoopMatch,
    tramp_rva: u32,
    hook_iat_rva: u32,
) -> Result<Vec<u8>> {
    if matches!(m.base_reg, 4 | 5) || matches!(m.limit_reg, 4 | 5 | 10) {
        bail!(
            "unsupported clwb hook register pair base=r{} limit=r{}",
            m.base_reg,
            m.limit_reg
        );
    }
    // Emit `mov r64, r64` (dst <- src)
    let mov_rr = |code: &mut Vec<u8>, dst: u8, src: u8| {
        let rex = 0x48 | ((src >> 3) << 2) | (dst >> 3);
        code.extend_from_slice(&[rex, 0x89, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
    };
    let mut code = Vec::with_capacity(224);
    // Save volatile GPRs: rax, rcx, rdx, r8, r9, r10, r11, plus rbp for dynamic 16B stack alignment
    code.extend_from_slice(&[
        0x50, // push rax
        0x51, // push rcx
        0x52, // push rdx
        0x41, 0x50, // push r8
        0x41, 0x51, // push r9
        0x41, 0x52, // push r10
        0x41, 0x53, // push r11
        0x55, // push rbp
        0x48, 0x89, 0xE5, // mov rbp, rsp
        0x48, 0x83, 0xE4, 0xF0, // and rsp, -16 (16-byte aligned)
        0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00, // sub rsp, 0x80 (0x20 shadow + 0x60 XMM0..XMM5)
    ]);
    // Preserve Win64 volatile XMM0..XMM5 in [rsp+0x20..rsp+0x80] (above 0x20 shadow space)
    for xmm in 0..6u8 {
        let disp = 0x20u8 + xmm * 0x10;
        code.extend_from_slice(&[0xF3, 0x0F, 0x7F, 0x44 | (xmm << 3), 0x24, disp]);
    }
    // Set up Win64 args: rcx = base_reg, rdx = limit_reg (use r10/r11 as staging to avoid clobber!)
    mov_rr(&mut code, 10, m.base_reg);
    mov_rr(&mut code, 11, m.limit_reg);
    mov_rr(&mut code, 1, 10); // rcx = base
    mov_rr(&mut code, 2, 11); // rdx = limit
    // call qword ptr [rip + hook_iat_rva]
    let call_rva = tramp_rva + code.len() as u32;
    let disp = (hook_iat_rva as i64) - (call_rva as i64 + 6);
    let disp32 = i32::try_from(disp)
        .map_err(|_| anyhow::anyhow!("clwb hook IAT rel32 overflow"))?;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&disp32.to_le_bytes());

    // Restore volatile XMM0..XMM5
    for xmm in 0..6u8 {
        let disp = 0x20u8 + xmm * 0x10;
        code.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x44 | (xmm << 3), 0x24, disp]);
    }

    // Restore stack & volatile GPRs
    code.extend_from_slice(&[
        0x48, 0x89, 0xEC, // mov rsp, rbp
        0x5D, // pop rbp
        0x41, 0x5B, // pop r11
        0x41, 0x5A, // pop r10
        0x41, 0x59, // pop r9
        0x41, 0x58, // pop r8
        0x5A, // pop rdx
        0x59, // pop rcx
        0x58, // pop rax
    ]);
    // Re-run pointer advance loop (no clwb!) so final base_reg & RFLAGS match 100%
    let adv_off = code.len();
    code.extend_from_slice(&m.add_bytes);
    code.extend_from_slice(&m.cmp_bytes);
    let back = i8::try_from((adv_off as i64) - (code.len() as i64 + 2))
        .map_err(|_| anyhow::anyhow!("clwb advance back-branch overflow"))?;
    code.extend_from_slice(&[0x76, back as u8]); // jbe adv_off

    let return_rva = m.patch_rva + m.patch_len as u32;
    let jmp_rva = tramp_rva + code.len() as u32;
    let jmp = encode_rel32_branch(0xE9, jmp_rva, return_rva)?;
    code.extend_from_slice(&jmp);
    Ok(code)
}

/// Size of each per-register static TLS thunk slot in `.nvi`.
pub const TLS_THUNK_SLOT: usize = 32;

/// Emit 16 register-specific static TLS thunks (16 * 32 = 512 bytes) at `table_rva`,
/// reading `_tls_index` at `tls_index_rva` dynamically at runtime while preserving
/// ALL flags and ALL registers other than `reg`.
pub fn emit_tls_thunk_table(table_rva: u32, tls_index_rva: u32) -> Result<Vec<u8>> {
    let mut table = vec![0xCCu8; 16 * TLS_THUNK_SLOT];
    for reg in 0..16u8 {
        if reg == 4 {
            // rsp is never a TLS array destination; leave 0xCC trap.
            continue;
        }
        let slot_off = (reg as usize) * TLS_THUNK_SLOT;
        let slot_rva = table_rva + slot_off as u32;
        let scratch: u8 = if reg == 1 { 0 } else { 1 }; // rax if reg==rcx else rcx
        let mut c = Vec::with_capacity(TLS_THUNK_SLOT);

        // push <scratch> (flags untouched)
        c.push(0x50 + scratch);
        // mov <scratch32>, dword ptr [rip + disp32] (loads _tls_index, zero-extended to 64-bit)
        let mov_rip_rva = slot_rva + c.len() as u32;
        let disp = (tls_index_rva as i64) - (mov_rip_rva as i64 + 6);
        let disp32 = i32::try_from(disp)
            .map_err(|_| anyhow::anyhow!("TLS _tls_index rel32 overflow"))?;
        c.extend_from_slice(&[0x8B, (scratch << 3) | 5]);
        c.extend_from_slice(&disp32.to_le_bytes());

        // mov <reg>, gs:[0x58]
        let r_bit = reg >> 3;
        let low = reg & 7;
        c.extend_from_slice(&[
            0x65,
            0x48 | (r_bit << 2),
            0x8B,
            (low << 3) | 4,
            0x25,
            0x58,
            0x00,
            0x00,
            0x00,
        ]);

        // lea <reg>, [<reg> + <scratch>*8 + 0] (always mod=01 disp8=0 so rbp/r13 work identically!)
        let rex = 0x48 | (r_bit << 2) | r_bit; // R = r_bit, X = 0 (scratch < 8), B = r_bit
        let modrm = 0x40 | (low << 3) | 4; // mod=01, reg=low, rm=100 (SIB)
        let sib = 0xC0 | (scratch << 3) | low; // scale=8 (11), index=scratch, base=low
        c.extend_from_slice(&[rex, 0x8D, modrm, sib, 0x00]);

        // pop <scratch>
        c.push(0x58 + scratch);
        // ret
        c.push(0xC3);

        if c.len() > TLS_THUNK_SLOT {
            bail!("TLS thunk for reg {reg} exceeded {TLS_THUNK_SLOT} bytes");
        }
        table[slot_off..slot_off + c.len()].copy_from_slice(&c);
    }
    Ok(table)
}

/// Emit `jmp qword ptr [rip + iat_rva]` indirect detour stub (6 bytes).
pub fn emit_indirect_jmp_stub(stub_rva: u32, iat_rva: u32) -> Result<[u8; 6]> {
    let disp = (iat_rva as i64) - (stub_rva as i64 + 6);
    let disp32 = i32::try_from(disp)
        .map_err(|_| anyhow::anyhow!("detour IAT rel32 overflow"))?;
    let mut out = [0u8; 6];
    out[0] = 0xFF;
    out[1] = 0x25;
    out[2..6].copy_from_slice(&disp32.to_le_bytes());
    Ok(out)
}

/// Pick a Win64 low scratch GPR (`rcx`, `rax`, or `rdx`) disjoint from both `site_reg` and `dst_reg`.
pub fn pick_tls_scratch(site_reg: u8, dst_reg: u8) -> u8 {
    for cand in [1u8, 0u8, 2u8] {
        if cand != site_reg && cand != dst_reg {
            return cand;
        }
    }
    unreachable!("three low scratch candidates always avoid two registers")
}

/// Emit `push scratch; mov scratch32, [rip + tls_index_rva]; mov dst_reg, [site_reg + scratch*8 + 0]; pop scratch`.
/// Preserves RFLAGS and all registers other than `dst_reg`.
fn emit_indexed_tls_mov(
    code: &mut Vec<u8>,
    base_rva: u32,
    tls_index_rva: u32,
    site_reg: u8,
    dst_reg: u8,
) -> Result<()> {
    if site_reg >= 16 || site_reg == 4 || dst_reg >= 16 || dst_reg == 4 {
        bail!("unsupported TLS consumer registers site_reg={site_reg} dst_reg={dst_reg}");
    }
    let scratch = pick_tls_scratch(site_reg, dst_reg);
    // push scratch
    code.push(0x50 + scratch);
    // mov scratch32, dword ptr [rip + disp32]
    let mov_rip_rva = base_rva + code.len() as u32;
    let disp = (tls_index_rva as i64) - (mov_rip_rva as i64 + 6);
    let disp32 = i32::try_from(disp)
        .map_err(|_| anyhow::anyhow!("TLS consumer _tls_index rel32 overflow"))?;
    code.extend_from_slice(&[0x8B, (scratch << 3) | 5]);
    code.extend_from_slice(&disp32.to_le_bytes());

    // mov dst_reg, qword ptr [site_reg + scratch*8 + 0]
    let r_bit = dst_reg >> 3;
    let d_low = dst_reg & 7;
    let b_bit = site_reg >> 3;
    let s_low = site_reg & 7;
    let rex = 0x48 | (r_bit << 2) | b_bit;
    let modrm = 0x40 | (d_low << 3) | 4;
    let sib = 0xC0 | (scratch << 3) | s_low;
    code.extend_from_slice(&[rex, 0x8B, modrm, sib, 0x00]);

    // pop scratch
    code.push(0x58 + scratch);
    Ok(())
}

/// Strategy A reusable dual-use thunk: loads raw `site_reg = gs:[0x58]` (unshifted for any later
/// indexed `[site_reg + idx*8]` consumer) AND loads `dst_reg = gs:[0x58][_tls_index]` (single-indexed)
/// in one `call` replacing adjacent `mov site_reg, gs:[0x58]; mov dst_reg, [site_reg]`.
/// Preserves RFLAGS and all registers other than `site_reg` and `dst_reg`.
pub fn emit_tls_load_both_thunk(
    thunk_rva: u32,
    tls_index_rva: u32,
    site_reg: u8,
    dst_reg: u8,
) -> Result<Vec<u8>> {
    if site_reg >= 16 || site_reg == 4 || dst_reg >= 16 || dst_reg == 4 {
        bail!("unsupported TLS load-both registers site_reg={site_reg} dst_reg={dst_reg}");
    }
    let scratch = pick_tls_scratch(site_reg, dst_reg);
    let mut c = Vec::with_capacity(TLS_THUNK_SLOT);

    // push scratch
    c.push(0x50 + scratch);
    // mov scratch32, dword ptr [rip + disp32]
    let mov_rip_rva = thunk_rva + c.len() as u32;
    let disp = (tls_index_rva as i64) - (mov_rip_rva as i64 + 6);
    let disp32 = i32::try_from(disp)
        .map_err(|_| anyhow::anyhow!("TLS load-both _tls_index rel32 overflow"))?;
    c.extend_from_slice(&[0x8B, (scratch << 3) | 5]);
    c.extend_from_slice(&disp32.to_le_bytes());

    // mov site_reg, gs:[0x58]
    let sr = site_reg >> 3;
    let sl = site_reg & 7;
    c.extend_from_slice(&[
        0x65,
        0x48 | (sr << 2),
        0x8B,
        (sl << 3) | 4,
        0x25,
        0x58,
        0x00,
        0x00,
        0x00,
    ]);

    // mov dst_reg, qword ptr [site_reg + scratch*8 + 0]
    let r_bit = dst_reg >> 3;
    let d_low = dst_reg & 7;
    let rex = 0x48 | (r_bit << 2) | sr;
    let modrm = 0x40 | (d_low << 3) | 4;
    let sib = 0xC0 | (scratch << 3) | sl;
    c.extend_from_slice(&[rex, 0x8B, modrm, sib, 0x00]);

    // pop scratch; ret
    c.push(0x58 + scratch);
    c.push(0xC3);

    // Decode self-check
    let mut dec = Decoder::with_ip(64, &c, thunk_rva as u64, DecoderOptions::NONE);
    while dec.can_decode() {
        let ins = dec.decode();
        if ins.code() == Code::INVALID {
            bail!("generated invalid instruction in TLS load-both thunk ({site_reg}, {dst_reg})");
        }
    }
    Ok(c)
}

/// Strategy B consumer trampoline for a non-adjacent dual-use `[site_reg]` load.
/// Replaces a contiguous >=5-byte basic-block window `[win_start..return_rva)` in `.text` with
/// `jmp tramp_rva` + NOPs. Executes the bundle instructions in original order, substituting the
/// `mov dst_reg, [site_reg]` consumer at `consumer_rva` with an indexed `_tls_index` load while
/// keeping `rsp` and RFLAGS untouched for all relocated neighbor instructions, then jumps back to
/// `return_rva`.
#[allow(clippy::too_many_arguments)]
pub fn emit_tls_consumer_trampoline(
    tramp_rva: u32,
    tls_index_rva: u32,
    site_reg: u8,
    dst_reg: u8,
    consumer_rva: u32,
    bundle_insns: &[Instruction],
    orig_text: &[u8],
    text_rva: u32,
    return_rva: u32,
) -> Result<Vec<u8>> {
    let mut code = Vec::with_capacity(48);
    let mut replaced = false;

    for ins in bundle_insns {
        let ins_rva = ins.ip() as u32;
        if ins_rva == consumer_rva {
            emit_indexed_tls_mov(&mut code, tramp_rva, tls_index_rva, site_reg, dst_reg)?;
            replaced = true;
        } else if !ins.is_ip_rel_memory_operand() {
            let off = (ins_rva - text_rva) as usize;
            let bytes = orig_text
                .get(off..off + ins.len())
                .ok_or_else(|| anyhow::anyhow!("neighbor insn {ins_rva:#x} OOB"))?;
            code.extend_from_slice(bytes);
        } else {
            let cur_rva = tramp_rva + code.len() as u32;
            let orig_target = ins.ip_rel_memory_address();
            let one = [*ins];
            let block = InstructionBlock::new(&one, cur_rva as u64);
            let encoded = BlockEncoder::encode(64, block, BlockEncoderOptions::NONE).map_err(
                |e| anyhow::anyhow!("BlockEncoder failed relocating {ins_rva:#x}: {e}"),
            )?;
            // Verify relocated instruction decodes to the exact same opcode and IP-rel target.
            let mut vdec =
                Decoder::with_ip(64, &encoded.code_buffer, cur_rva as u64, DecoderOptions::NONE);
            let vins = vdec.decode();
            if vins.code() != ins.code()
                || !vins.is_ip_rel_memory_operand()
                || vins.ip_rel_memory_address() != orig_target
                || vdec.can_decode()
            {
                bail!(
                    "IP-rel relocation check failed for {ins_rva:#x}: orig_target={orig_target:#x} new_target={:#x}",
                    vins.ip_rel_memory_address()
                );
            }
            code.extend_from_slice(&encoded.code_buffer);
        }
    }

    if !replaced {
        bail!("consumer RVA {consumer_rva:#x} not found in bundle");
    }

    let jmp_rva = tramp_rva + code.len() as u32;
    let jmp = encode_rel32_branch(0xE9, jmp_rva, return_rva)?;
    code.extend_from_slice(&jmp);

    let mut dec = Decoder::with_ip(64, &code, tramp_rva as u64, DecoderOptions::NONE);
    while dec.can_decode() {
        let ins = dec.decode();
        if ins.code() == Code::INVALID {
            bail!("generated invalid instruction in TLS consumer trampoline for {consumer_rva:#x}");
        }
    }
    Ok(code)
}
