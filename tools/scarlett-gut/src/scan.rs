use anyhow::{Context, Result};
use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, InstructionInfoFactory, Mnemonic, OpAccess, OpKind,
    Register,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

use crate::pe::{Pe64, RuntimeFunction};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ConsoleInsnKind {
    Clzero,
    Clwb,
    Insertq,
    Extrq,
    Monitorx,
    Mwaitx,
    Rdpru,
    Rdpid,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InsertqDetails {
    pub dst: u8,
    pub src: u8,
    pub len: u8,
    pub index: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConsoleInsnSite {
    pub kind: ConsoleInsnKind,
    pub rva: u32,
    pub len: u8,
    pub bytes_hex: String,
    pub in_pdata: bool,
    pub range_start_rva: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub insertq: Option<InsertqDetails>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TlsSiteKind {
    /// Pure index-0 implicit consumer (`[reg]` / `[reg+0]` only; never indexed, escaped, or truncated).
    /// Safe to patch to the TLS thunk returning `gs:[0x58] + _tls_index*8`.
    Index0,
    /// Consumed solely via indexed load `[reg + idx*8]` (already index-correct for any `_tls_index`).
    /// Must NOT be patched (patching would double-index).
    AlreadyIndexed,
    /// Shared CSE load consumed by BOTH `[reg]` and `[reg + idx*8]`, or escaped/truncated while live.
    /// Base `gs:[0x58]` load must NOT be shifted; any `[reg]` consumer(s) must be rewritten instead.
    DualUseOrEscaped,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TlsSite {
    pub rva: u32,
    pub reg: u8,
    pub in_pdata: bool,
    pub range_start_rva: u32,
    pub range_end_rva: u32,
    pub kind: TlsSiteKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub index0_consumers: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub indexed_consumers: Vec<u32>,
    #[serde(default)]
    pub saw_escape_or_truncation: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsSiteAnalysis {
    pub kind: TlsSiteKind,
    pub index0_consumers: Vec<u32>,
    pub indexed_consumers: Vec<u32>,
    pub saw_escape_or_truncation: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanResult {
    pub console_insns: Vec<ConsoleInsnSite>,
    pub tls_sites: Vec<TlsSite>,
    pub total_decoded_insns: u64,
    pub clzero_count: usize,
    pub clwb_count: usize,
    pub insertq_count: usize,
    pub extrq_count: usize,
    pub monitorx_count: usize,
    pub mwaitx_count: usize,
    pub rdpru_count: usize,
    pub rdpid_count: usize,
    pub tls_count: usize,
    pub tls_in_pdata: usize,
    pub tls_in_gaps: usize,
    pub tls_index0_count: usize,
    pub tls_already_indexed_count: usize,
    pub tls_dual_use_count: usize,
}

fn xmm_num(reg: Register) -> Option<u8> {
    if reg.is_xmm() && reg.number() < 16 {
        Some(reg.number() as u8)
    } else {
        None
    }
}

pub fn gpr64_num(reg: Register) -> Option<u8> {
    if reg.is_gpr64() {
        Some(reg.number() as u8)
    } else {
        None
    }
}

pub fn gpr_family(reg: Register) -> Option<u8> {
    if reg == Register::None {
        return None;
    }
    let full = reg.full_register();
    if full.is_gpr64() {
        Some(full.number() as u8)
    } else {
        None
    }
}

/// Win64 ABI volatile GPRs: RAX(0), RCX(1), RDX(2), R8(8), R9(9), R10(10), R11(11).
/// Callee-saved (non-volatile) GPRs: RBX(3), RSP(4), RBP(5), RSI(6), RDI(7), R12..R15(12..15).
pub fn is_win64_volatile_gpr(reg: u8) -> bool {
    matches!(reg, 0 | 1 | 2 | 8 | 9 | 10 | 11)
}

/// Classify a 9-byte `mov r<reg>, gs:[0x58]` TLS array load at `site_rva` by tracing
/// all reachable consumers of `r<reg>` across its full CFG live range inside `[fn_start, fn_end)`.
///
/// Soundness properties:
/// - On `Call`/`IndirectCall`: kills ONLY Win64 volatile registers (`rax, rcx, rdx, r8..r11`);
///   keeps tracing callee-saved registers (`rbx, rsi, rdi, rbp, r12..r15`) past calls!
/// - Explores BOTH sides of every conditional branch while `reg` is live (using a visited set
///   so loops terminate cleanly with no artificial hop cap).
/// - Any truncation while `reg` is still live (indirect branch, invalid insn, out-of-range target,
///   fallthrough past `fn_end`, safety insn cap) fails safe to `DualUseOrEscaped`, NEVER `Index0`.
/// - Non-RMW writes to `reg` or any sub-register (e.g. `mov al, [rdx+0x1110]`, `xor eax, eax`,
///   `movzx eax, ...`, `sbb ecx, ecx`) overwrite/kill `reg` rather than causing a false escape.
pub fn classify_tls_site_in_range(
    text_bytes: &[u8],
    text_rva: u32,
    fn_start: u32,
    fn_end: u32,
    site_rva: u32,
    reg: u8,
) -> TlsSiteAnalysis {
    const MAX_VISITED_INSNS: usize = 16_384;

    let text_end = text_rva.saturating_add(text_bytes.len() as u32);
    let range_start = fn_start.max(text_rva);
    let range_end = fn_end.min(text_end);

    let mut index0_consumers = BTreeSet::<u32>::new();
    let mut indexed_consumers = BTreeSet::<u32>::new();
    let mut saw_escape_or_truncation = false;
    let mut saw_volatile_arg_call_or_tail = false;
    let mut saw_rax_ret = false;

    let mut visited = BTreeSet::<u32>::new();
    let mut worklist = VecDeque::<u32>::new();
    worklist.push_back(site_rva.saturating_add(9));

    let mut info_factory = InstructionInfoFactory::new();

    while let Some(start_rva) = worklist.pop_front() {
        if !visited.insert(start_rva) {
            continue;
        }
        if visited.len() > MAX_VISITED_INSNS {
            saw_escape_or_truncation = true;
            break;
        }
        if start_rva < range_start || start_rva >= range_end {
            saw_escape_or_truncation = true;
            continue;
        }

        let off = (start_rva - text_rva) as usize;
        let end_off = (range_end - text_rva) as usize;
        let mut dec = Decoder::with_ip(
            64,
            &text_bytes[off..end_off],
            start_rva as u64,
            DecoderOptions::NONE,
        );

        let mut first = true;
        let mut killed_or_terminated = false;

        while dec.can_decode() {
            let ip = dec.ip() as u32;
            if !first {
                if !visited.insert(ip) {
                    killed_or_terminated = true;
                    break;
                }
                if visited.len() > MAX_VISITED_INSNS {
                    saw_escape_or_truncation = true;
                    killed_or_terminated = true;
                    break;
                }
            }
            first = false;

            let ins = dec.decode();
            if ins.code() == Code::INVALID || ins.len() == 0 {
                saw_escape_or_truncation = true;
                killed_or_terminated = true;
                break;
            }

            // 1. Check memory operand usage of `reg`.
            let mut mem_uses_reg = false;
            for op_i in 0..ins.op_count() {
                if ins.op_kind(op_i) == OpKind::Memory {
                    let base_is_reg = gpr_family(ins.memory_base()) == Some(reg);
                    let index_is_reg = gpr_family(ins.memory_index()) == Some(reg);
                    if base_is_reg || index_is_reg {
                        mem_uses_reg = true;
                        let has_index = ins.memory_index() != Register::None;
                        let disp = ins.memory_displacement64();
                        if has_index && disp == 0 && ins.mnemonic() != Mnemonic::Lea {
                            indexed_consumers.insert(ip);
                        } else if base_is_reg
                            && !has_index
                            && disp == 0
                            && ins.mnemonic() != Mnemonic::Lea
                        {
                            index0_consumers.insert(ip);
                        } else {
                            saw_escape_or_truncation = true;
                        }
                    }
                    break;
                }
            }

            // 2. Check self-idioms (`xor r, r`, `sub r, r`, `sbb r, r`): value-independent overwrite/kill.
            if matches!(
                ins.mnemonic(),
                Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Sbb
            ) && ins.op_count() == 2
                && ins.op0_kind() == OpKind::Register
                && ins.op1_kind() == OpKind::Register
                && ins.op0_register() == ins.op1_register()
                && gpr_family(ins.op0_register()) == Some(reg)
            {
                killed_or_terminated = true;
                break;
            }

            // 3. Check explicit and implicit non-memory register accesses.
            let info = info_factory.info(&ins);
            let mut explicit_touches_reg = false;
            let mut killed = false;
            for op_i in 0..ins.op_count() {
                if ins.op_kind(op_i) != OpKind::Register {
                    continue;
                }
                let op_reg = ins.op_register(op_i);
                if gpr_family(op_reg) != Some(reg) {
                    continue;
                }
                explicit_touches_reg = true;
                let acc = info.op_access(op_i);
                match acc {
                    OpAccess::Write => {
                        // Any non-RMW write (full 64/32-bit OR sub-register like `mov al, [...]`)
                        // overwrites/invalidates the TLS pointer without escaping it.
                        killed = true;
                    }
                    OpAccess::Read
                    | OpAccess::CondRead
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite => {
                        saw_escape_or_truncation = true;
                        if acc == OpAccess::ReadWrite && (op_reg.is_gpr32() || op_reg.is_gpr64()) {
                            killed = true;
                        }
                    }
                    OpAccess::CondWrite | OpAccess::None | OpAccess::NoMemAccess => {}
                }
            }

            // Implicit register reads/writes (e.g., `cdqe`, `cqo`, `mul`, `div`, `cpuid`, `rdtsc`, `cmpxchg`).
            if !mem_uses_reg && !explicit_touches_reg {
                for ur in info.used_registers() {
                    if gpr_family(ur.register()) != Some(reg) {
                        continue;
                    }
                    match ur.access() {
                        OpAccess::Write => {
                            killed = true;
                        }
                        OpAccess::Read
                        | OpAccess::CondRead
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite => {
                            saw_escape_or_truncation = true;
                            if ur.access() == OpAccess::ReadWrite {
                                killed = true;
                            }
                        }
                        OpAccess::CondWrite | OpAccess::None | OpAccess::NoMemAccess => {}
                    }
                }
            }

            if killed {
                killed_or_terminated = true;
                break;
            }

            // 4. Control flow transitions.
            match ins.flow_control() {
                FlowControl::UnconditionalBranch => {
                    let tgt = ins.near_branch_target() as u32;
                    if tgt >= range_start && tgt < range_end {
                        worklist.push_back(tgt);
                    } else if !is_win64_volatile_gpr(reg) {
                        // Callee-saved register live into a tail jump outside the function!
                        saw_escape_or_truncation = true;
                    } else if matches!(reg, 1 | 2 | 8 | 9) {
                        saw_volatile_arg_call_or_tail = true;
                    }
                    killed_or_terminated = true;
                    break;
                }
                FlowControl::ConditionalBranch => {
                    let tgt = ins.near_branch_target() as u32;
                    if tgt >= range_start && tgt < range_end {
                        worklist.push_back(tgt);
                    } else {
                        saw_escape_or_truncation = true;
                    }
                    // Continue tracing fallthrough while `reg` is live!
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    if is_win64_volatile_gpr(reg) {
                        if matches!(reg, 1 | 2 | 8 | 9) {
                            saw_volatile_arg_call_or_tail = true;
                        }
                        killed_or_terminated = true;
                        break;
                    }
                    // Callee-saved register survives Win64 calls: keep tracing!
                }
                FlowControl::Return => {
                    if reg == 0 {
                        saw_rax_ret = true;
                    }
                    killed_or_terminated = true;
                    break;
                }
                FlowControl::IndirectBranch => {
                    // Jump table / indirect jump while `reg` is live: fail safe!
                    saw_escape_or_truncation = true;
                    killed_or_terminated = true;
                    break;
                }
                FlowControl::Interrupt | FlowControl::Exception => {
                    killed_or_terminated = true;
                    break;
                }
                FlowControl::Next | FlowControl::XbeginXabortXend => {}
            }
        }

        // Fell off the end of `[range_start, range_end)` while `reg` is still live -> truncated!
        if !killed_or_terminated {
            saw_escape_or_truncation = true;
        }
    }

    if index0_consumers.is_empty()
        && indexed_consumers.is_empty()
        && (saw_volatile_arg_call_or_tail || saw_rax_ret)
    {
        saw_escape_or_truncation = true;
    }

    let kind = if !index0_consumers.is_empty()
        && indexed_consumers.is_empty()
        && !saw_escape_or_truncation
    {
        TlsSiteKind::Index0
    } else if !indexed_consumers.is_empty()
        && index0_consumers.is_empty()
        && !saw_escape_or_truncation
    {
        TlsSiteKind::AlreadyIndexed
    } else {
        TlsSiteKind::DualUseOrEscaped
    };

    TlsSiteAnalysis {
        kind,
        index0_consumers: index0_consumers.into_iter().collect(),
        indexed_consumers: indexed_consumers.into_iter().collect(),
        saw_escape_or_truncation,
    }
}

/// Convenience wrapper for unit tests / standalone buffer classification.
#[allow(dead_code)]
pub fn classify_tls_site(text_bytes: &[u8], text_rva: u32, site_rva: u32, reg: u8) -> TlsSiteKind {
    classify_tls_site_in_range(
        text_bytes,
        text_rva,
        text_rva,
        text_rva.saturating_add(text_bytes.len() as u32),
        site_rva,
        reg,
    )
    .kind
}

pub fn scan_text(pe: &Pe64, data: &[u8], pdata: &[RuntimeFunction]) -> Result<ScanResult> {
    scan_with(pe, data, pdata, |_| {})
}

pub fn scan_with(
    pe: &Pe64,
    data: &[u8],
    pdata: &[RuntimeFunction],
    mut visit: impl FnMut(iced_x86::Instruction),
) -> Result<ScanResult> {
    pe.section(".text").context("missing .text section")?;
    let mut console_insns = Vec::new();
    let mut tls_sites = Vec::with_capacity(56_000);
    let mut total_decoded_insns: u64 = 0;

    for text in pe
        .sections
        .iter()
        .filter(|s| s.characteristics & crate::pe::IMAGE_SCN_MEM_EXECUTE != 0)
    {
        let text_rva = text.virtual_address;
        let text_len = text.virtual_size.min(text.size_of_raw_data) as usize;
        let raw_off = text.pointer_to_raw_data as usize;
        let text_bytes = data
            .get(raw_off..raw_off + text_len)
            .context("executable section raw slice OOB")?;
        let text_end = text_rva
            .checked_add(text_len as u32)
            .context("section overflow")?;

        // Build ordered intervals covering all of .text (.pdata ranges + inter-pdata gaps).
        let mut intervals: Vec<(u32, u32, bool)> = Vec::with_capacity(pdata.len() * 2 + 1);
        let mut cur = text_rva;
        for rf in pdata {
            if rf.end_rva <= text_rva || rf.begin_rva >= text_end {
                continue;
            }
            if rf.begin_rva > cur {
                intervals.push((cur, rf.begin_rva.min(text_end), false));
            }
            let s = rf.begin_rva.max(text_rva);
            let e = rf.end_rva.min(text_end);
            if e > s {
                intervals.push((s, e, true));
            }
            if e > cur {
                cur = e;
            }
        }
        if cur < text_end {
            intervals.push((cur, text_end, false));
        }

        for (start_rva, end_rva, in_pdata) in intervals {
            let s_off = (start_rva - text_rva) as usize;
            let e_off = (end_rva - text_rva) as usize;
            let slice = &text_bytes[s_off..e_off];

            crate::patcher::visit_text_range(slice, start_rva, in_pdata, |ins, _| {
                visit(ins);
                let code = ins.code();
                let ilen = ins.len();
                total_decoded_insns += 1;
                let rva = ins.ip() as u32;
                let kind_and_iq = match code {
                    Code::Clzeroq | Code::Clzerod => Some((ConsoleInsnKind::Clzero, None)),
                    Code::Clwb_m8 => Some((ConsoleInsnKind::Clwb, None)),
                    Code::Insertq_xmm_xmm_imm8_imm8 => {
                        let iq = match (xmm_num(ins.op0_register()), xmm_num(ins.op1_register())) {
                            (Some(dst), Some(src)) => Some(InsertqDetails {
                                dst,
                                src,
                                len: ins.immediate8(),
                                index: ins.immediate8_2nd(),
                            }),
                            _ => None,
                        };
                        Some((ConsoleInsnKind::Insertq, iq))
                    }
                    Code::Insertq_xmm_xmm => Some((ConsoleInsnKind::Insertq, None)),
                    Code::Extrq_xmm_imm8_imm8 | Code::Extrq_xmm_xmm => {
                        Some((ConsoleInsnKind::Extrq, None))
                    }
                    Code::Monitorxq | Code::Monitorxd => Some((ConsoleInsnKind::Monitorx, None)),
                    Code::Mwaitx => Some((ConsoleInsnKind::Mwaitx, None)),
                    Code::Rdpru => Some((ConsoleInsnKind::Rdpru, None)),
                    Code::Rdpid_r64 => Some((ConsoleInsnKind::Rdpid, None)),
                    _ => None,
                };

                if let Some((kind, insertq)) = kind_and_iq {
                    let off = (rva - text_rva) as usize;
                    let b_slice = &text_bytes[off..off + ilen];
                    console_insns.push(ConsoleInsnSite {
                        kind,
                        rva,
                        len: ilen as u8,
                        bytes_hex: hex::encode(b_slice),
                        in_pdata,
                        range_start_rva: start_rva,
                        insertq,
                    });
                } else if text.name == ".text"
                    && ilen == 9
                    && code == Code::Mov_r64_rm64
                    && ins.segment_prefix() == Register::GS
                    && ins.op0_kind() == OpKind::Register
                    && ins.op1_kind() == OpKind::Memory
                    && ins.memory_base() == Register::None
                    && ins.memory_index() == Register::None
                    && ins.memory_displacement64() == 0x58
                    && let Some(reg) = gpr64_num(ins.op0_register())
                {
                    let analysis = classify_tls_site_in_range(
                        text_bytes, text_rva, start_rva, end_rva, rva, reg,
                    );
                    tls_sites.push(TlsSite {
                        rva,
                        reg,
                        in_pdata,
                        range_start_rva: start_rva,
                        range_end_rva: end_rva,
                        kind: analysis.kind,
                        index0_consumers: analysis.index0_consumers,
                        indexed_consumers: analysis.indexed_consumers,
                        saw_escape_or_truncation: analysis.saw_escape_or_truncation,
                    });
                }
            });
        }
    }
    let clzero_count = console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Clzero)
        .count();
    let clwb_count = console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Clwb)
        .count();
    let insertq_count = console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Insertq)
        .count();
    let extrq_count = console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Extrq)
        .count();
    let monitorx_count = console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Monitorx)
        .count();
    let mwaitx_count = console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Mwaitx)
        .count();
    let rdpru_count = console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Rdpru)
        .count();
    let rdpid_count = console_insns
        .iter()
        .filter(|s| s.kind == ConsoleInsnKind::Rdpid)
        .count();
    let tls_in_pdata = tls_sites.iter().filter(|t| t.in_pdata).count();
    let tls_in_gaps = tls_sites.len() - tls_in_pdata;
    let tls_index0_count = tls_sites
        .iter()
        .filter(|t| t.kind == TlsSiteKind::Index0)
        .count();
    let tls_already_indexed_count = tls_sites
        .iter()
        .filter(|t| t.kind == TlsSiteKind::AlreadyIndexed)
        .count();
    let tls_dual_use_count = tls_sites
        .iter()
        .filter(|t| t.kind == TlsSiteKind::DualUseOrEscaped)
        .count();

    Ok(ScanResult {
        console_insns,
        tls_count: tls_sites.len(),
        tls_sites,
        total_decoded_insns,
        clzero_count,
        clwb_count,
        insertq_count,
        extrq_count,
        monitorx_count,
        mwaitx_count,
        rdpru_count,
        rdpid_count,
        tls_in_pdata,
        tls_in_gaps,
        tls_index0_count,
        tls_already_indexed_count,
        tls_dual_use_count,
    })
}
