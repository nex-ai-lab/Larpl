use anyhow::{Context, Result, bail};
use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::patcher::{PatchSummary, PatchedRange, TlsMode};
use crate::pe::{
    DD_BASERELOC, DD_EXCEPTION, DD_IAT, DD_IMPORT, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ,
    IMAGE_SCN_MEM_WRITE, Pe64, RuntimeFunction, align_up, compute_pe_checksum, sha256_hex,
};
use crate::scan::scan_text;
use crate::stubs::{GAMEINPUT_ORD1_NAME, HAL_DLL_NAME};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub passed: bool,
    pub orig_sha256: String,
    pub patched_sha256: String,
    pub checksum_valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subrender: Option<crate::subrender::Summary>,
    pub byte_patches_verified: usize,
    pub byte_patches_sha256: Option<String>,
    pub remaining_console_insns: usize,
    pub remaining_by_op: crate::ConsoleInsnCounts,
    pub original_by_op: crate::ConsoleInsnCounts,
    pub extra_detours_verified: usize,
    pub extra_continuations_verified: usize,
    pub remaining_xbox_dll_imports: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pure_windows_import_table: Option<bool>,
    pub original_iat_rvas_total: usize,
    pub original_iat_rvas_preserved: usize,
    pub extra_hal_iat_slots: usize,
    pub all_iat_targets_writable_or_dd_iat: bool,
    pub nvid_present: bool,
    pub pdata_entries_orig: usize,
    pub pdata_entries_patched: usize,
    pub pdata_bit_identical: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sga_continuation_rva: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub original_entry_rva: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_shim_rva: Option<u32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub entry_shim_tls_index0_guarded: bool,
    pub reloc_dir64_orig: usize,
    pub reloc_dir64_patched: usize,
    pub reloc_bit_identical: bool,
    pub header_bytes_changed: usize,
    pub text_bytes_changed: usize,
    pub unintended_byte_diffs: usize,
    pub tls_index0_patched: usize,
    pub tls_already_indexed_preserved: usize,
    pub tls_dual_use_preserved: usize,
    pub patched_tls_sites_remaining: usize,
    pub tls_liveness_checked: bool,
    pub tls_double_index_violations: usize,
    pub tls_unpatched_slot0_violations: usize,
    pub tls_sites_shifted_verified: usize,
    pub tls_sites_merged_verified: usize,
    pub tls_sites_preserved_verified: usize,
    pub tls_consumer_trampolines_verified: usize,
    pub errors: Vec<String>,
}

// ============================================================================
// Independent .pdata CFG + Across-Call Callee-Saved Liveness TLS Verifier
// (Deliberately does NOT call `scan::classify_tls_site`!)
// ============================================================================

fn indep_gpr_family(reg: Register) -> Option<u8> {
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

fn indep_gpr64_num(reg: Register) -> Option<u8> {
    if reg.is_gpr64() {
        Some(reg.number() as u8)
    } else {
        None
    }
}

fn indep_is_win64_volatile(reg: u8) -> bool {
    matches!(reg, 0 | 1 | 2 | 8 | 9 | 10 | 11)
}

fn indep_is_nop_slice(bytes: &[u8], start_rva: u32) -> bool {
    if bytes.is_empty() {
        return true;
    }
    let mut dec = Decoder::with_ip(64, bytes, start_rva as u64, DecoderOptions::NONE);
    while dec.can_decode() {
        let ins = dec.decode();
        if ins.mnemonic() != Mnemonic::Nop {
            return false;
        }
    }
    true
}

#[derive(Debug)]
enum NviCallTarget {
    ShiftBase { reg: u8 },
    LoadBoth { site_reg: u8, dst_reg: u8 },
    Invalid(String),
}

fn inspect_nvi_call_target(
    nvi_bytes: &[u8],
    nvi_rva: u32,
    target_rva: u32,
    expected_tls_index_rva: u32,
) -> NviCallTarget {
    let nvi_end = nvi_rva.saturating_add(nvi_bytes.len() as u32);
    if target_rva < nvi_rva || target_rva >= nvi_end {
        return NviCallTarget::Invalid(format!("target {target_rva:#x} outside .nvi"));
    }
    let off = (target_rva - nvi_rva) as usize;
    let mut dec = Decoder::with_ip(64, &nvi_bytes[off..], target_rva as u64, DecoderOptions::NONE);
    let mut seq = Vec::new();
    for _ in 0..8 {
        if !dec.can_decode() {
            break;
        }
        let ins = dec.decode();
        if ins.code() == Code::INVALID {
            return NviCallTarget::Invalid("invalid instruction in .nvi thunk".to_owned());
        }
        let is_ret = ins.flow_control() == FlowControl::Return;
        seq.push(ins);
        if is_ret {
            break;
        }
    }
    // Expected 6 instructions:
    // 0: push scratch
    // 1: mov scratch32, [rip + tls_index_rva]
    // 2: mov site_reg, gs:[0x58]
    // 3: lea site_reg, [site_reg + scratch*8]   OR   mov dst_reg, [site_reg + scratch*8]
    // 4: pop scratch
    // 5: ret
    if seq.len() != 6 {
        return NviCallTarget::Invalid(format!("expected 6 insns in TLS thunk, got {}", seq.len()));
    }
    if seq[0].mnemonic() != Mnemonic::Push
        || seq[4].mnemonic() != Mnemonic::Pop
        || seq[5].flow_control() != FlowControl::Return
    {
        return NviCallTarget::Invalid("thunk missing push/pop/ret envelope".to_owned());
    }
    let Some(scratch) = indep_gpr64_num(seq[0].op0_register()) else {
        return NviCallTarget::Invalid("push non-gpr64".to_owned());
    };
    if indep_gpr64_num(seq[4].op0_register()) != Some(scratch) {
        return NviCallTarget::Invalid("push/pop scratch mismatch".to_owned());
    }
    if seq[1].mnemonic() != Mnemonic::Mov
        || indep_gpr_family(seq[1].op0_register()) != Some(scratch)
        || !seq[1].is_ip_rel_memory_operand()
        || seq[1].ip_rel_memory_address() != expected_tls_index_rva as u64
    {
        return NviCallTarget::Invalid(format!(
            "thunk _tls_index load mismatch (got {:#x}, expected {expected_tls_index_rva:#x})",
            seq[1].ip_rel_memory_address()
        ));
    }
    if seq[2].code() != Code::Mov_r64_rm64
        || seq[2].segment_prefix() != Register::GS
        || seq[2].memory_base() != Register::None
        || seq[2].memory_index() != Register::None
        || seq[2].memory_displacement64() != 0x58
    {
        return NviCallTarget::Invalid("thunk missing mov reg, gs:[0x58]".to_owned());
    }
    let Some(site_reg) = indep_gpr64_num(seq[2].op0_register()) else {
        return NviCallTarget::Invalid("gs:[0x58] dst not gpr64".to_owned());
    };
    if scratch == site_reg {
        return NviCallTarget::Invalid("scratch collides with site_reg".to_owned());
    }

    let op3 = &seq[3];
    if op3.memory_index_scale() != 8
        || op3.memory_displacement64() != 0
        || indep_gpr_family(op3.memory_base()) != Some(site_reg)
        || indep_gpr_family(op3.memory_index()) != Some(scratch)
    {
        return NviCallTarget::Invalid("thunk indexing operand mismatch".to_owned());
    }
    let Some(dst_reg) = indep_gpr64_num(op3.op0_register()) else {
        return NviCallTarget::Invalid("thunk op3 dst not gpr64".to_owned());
    };
    if op3.mnemonic() == Mnemonic::Lea && dst_reg == site_reg {
        NviCallTarget::ShiftBase { reg: site_reg }
    } else if op3.code() == Code::Mov_r64_rm64 && scratch != dst_reg {
        NviCallTarget::LoadBoth { site_reg, dst_reg }
    } else {
        NviCallTarget::Invalid("unexpected thunk op3".to_owned())
    }
}

#[derive(Debug)]
struct VerifiedConsumerTramp {
    site_reg: u8,
    dst_reg: u8,
    before_insns: Vec<Instruction>,
    after_insns: Vec<Instruction>,
    return_rva: u32,
}

fn inspect_nvi_consumer_trampoline(
    nvi_bytes: &[u8],
    nvi_rva: u32,
    target_rva: u32,
    expected_tls_index_rva: u32,
) -> std::result::Result<VerifiedConsumerTramp, String> {
    let nvi_end = nvi_rva.saturating_add(nvi_bytes.len() as u32);
    if target_rva < nvi_rva || target_rva >= nvi_end {
        return Err(format!("trampoline {target_rva:#x} outside .nvi"));
    }
    let off = (target_rva - nvi_rva) as usize;
    let mut dec = Decoder::with_ip(64, &nvi_bytes[off..], target_rva as u64, DecoderOptions::NONE);
    let mut seq = Vec::new();
    let mut return_rva = None;
    for _ in 0..24 {
        if !dec.can_decode() {
            break;
        }
        let ins = dec.decode();
        if ins.code() == Code::INVALID {
            return Err("invalid instruction in .nvi trampoline".to_owned());
        }
        if ins.flow_control() == FlowControl::UnconditionalBranch {
            return_rva = Some(ins.near_branch_target() as u32);
            break;
        }
        seq.push(ins);
    }
    let Some(ret_rva) = return_rva else {
        return Err("trampoline missing trailing jmp return_rva".to_owned());
    };

    // Find the 4-instruction sequence: push scratch; mov scratch32, [rip+_tls_index]; mov dst, [site_reg+scratch*8]; pop scratch
    let mut found: Option<(usize, u8, u8)> = None;
    for i in 0..seq.len().saturating_sub(3) {
        if seq[i].mnemonic() != Mnemonic::Push || seq[i + 3].mnemonic() != Mnemonic::Pop {
            continue;
        }
        let Some(scratch) = indep_gpr64_num(seq[i].op0_register()) else {
            continue;
        };
        if indep_gpr64_num(seq[i + 3].op0_register()) != Some(scratch) {
            continue;
        }
        if seq[i + 1].mnemonic() != Mnemonic::Mov
            || indep_gpr_family(seq[i + 1].op0_register()) != Some(scratch)
            || !seq[i + 1].is_ip_rel_memory_operand()
            || seq[i + 1].ip_rel_memory_address() != expected_tls_index_rva as u64
        {
            continue;
        }
        let m = &seq[i + 2];
        if m.code() != Code::Mov_r64_rm64
            || m.memory_index_scale() != 8
            || m.memory_displacement64() != 0
            || indep_gpr_family(m.memory_index()) != Some(scratch)
        {
            continue;
        }
        let Some(site_reg) = indep_gpr64_num(m.memory_base()) else {
            continue;
        };
        let Some(dst_reg) = indep_gpr64_num(m.op0_register()) else {
            continue;
        };
        if scratch == site_reg || scratch == dst_reg {
            continue;
        }
        found = Some((i, site_reg, dst_reg));
        break;
    }

    let Some((idx, site_reg, dst_reg)) = found else {
        return Err(format!(
            "trampoline at {target_rva:#x} missing verified indexed TLS consumer sequence"
        ));
    };

    Ok(VerifiedConsumerTramp {
        site_reg,
        dst_reg,
        before_insns: seq[..idx].to_vec(),
        after_insns: seq[idx + 4..].to_vec(),
        return_rva: ret_rva,
    })
}

enum StepOutcome {
    Continue,
    Killed,
    Violation(String),
}

fn eval_insn_on_reg(
    ins: &Instruction,
    reg: u8,
    shifted: bool,
    info_factory: &mut InstructionInfoFactory,
    spilled_rsp_disps: &mut Vec<u64>,
) -> StepOutcome {
    let ip = ins.ip() as u32;

    // 1. Memory operand check
    let mut mem_uses_reg = false;
    for op_i in 0..ins.op_count() {
        if ins.op_kind(op_i) == OpKind::Memory {
            let b = indep_gpr_family(ins.memory_base()) == Some(reg);
            let x = indep_gpr_family(ins.memory_index()) == Some(reg);
            if b || x {
                mem_uses_reg = true;
                let has_idx = ins.memory_index() != Register::None;
                let disp = ins.memory_displacement64();
                if shifted {
                    if has_idx && disp == 0 {
                        return StepOutcome::Violation(format!(
                            "double-index: shifted reg r{reg} reaches indexed load at {ip:#x}"
                        ));
                    }
                    if !(b && !has_idx && disp == 0 && ins.mnemonic() != Mnemonic::Lea) {
                        return StepOutcome::Violation(format!(
                            "unsafe shifted memory use of r{reg} at {ip:#x}"
                        ));
                    }
                } else {
                    // Unshifted base (`gs:[0x58]`): ANY unpatched `[reg]` load is an under-index violation!
                    if b && !has_idx && disp == 0 && ins.mnemonic() != Mnemonic::Lea {
                        return StepOutcome::Violation(format!(
                            "under-index: unshifted reg r{reg} reaches unpatched slot-0 load [r{reg}] at {ip:#x}"
                        ));
                    }
                }
            }
            break;
        }
    }

    // Track stack spills `mov [rsp + disp], reg` on unshifted sites so we can verify reloads too.
    if !shifted
        && ins.code() == Code::Mov_rm64_r64
        && ins.op0_kind() == OpKind::Memory
        && ins.memory_base() == Register::RSP
        && ins.memory_index() == Register::None
        && ins.op1_kind() == OpKind::Register
        && indep_gpr64_num(ins.op1_register()) == Some(reg)
    {
        spilled_rsp_disps.push(ins.memory_displacement64());
    }

    // 2. Self-idioms (`xor/sub/sbb r, r`) -> full kill, no escape
    if matches!(ins.mnemonic(), Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Sbb)
        && ins.op_count() == 2
        && ins.op0_kind() == OpKind::Register
        && ins.op1_kind() == OpKind::Register
        && ins.op0_register() == ins.op1_register()
        && indep_gpr_family(ins.op0_register()) == Some(reg)
    {
        return StepOutcome::Killed;
    }

    // 3. Explicit & implicit register accesses
    let info = info_factory.info(ins);
    let mut explicit_touches = false;
    let mut killed = false;
    let mut escaped = false;
    for op_i in 0..ins.op_count() {
        if ins.op_kind(op_i) != OpKind::Register {
            continue;
        }
        let op_reg = ins.op_register(op_i);
        if indep_gpr_family(op_reg) != Some(reg) {
            continue;
        }
        explicit_touches = true;
        match info.op_access(op_i) {
            OpAccess::Write => {
                killed = true;
            }
            OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                escaped = true;
                if info.op_access(op_i) == OpAccess::ReadWrite
                    && (op_reg.is_gpr32() || op_reg.is_gpr64())
                {
                    killed = true;
                }
            }
            OpAccess::CondWrite | OpAccess::None | OpAccess::NoMemAccess => {}
        }
    }

    if !mem_uses_reg && !explicit_touches {
        for ur in info.used_registers() {
            if indep_gpr_family(ur.register()) != Some(reg) {
                continue;
            }
            match ur.access() {
                OpAccess::Write => killed = true,
                OpAccess::Read
                | OpAccess::CondRead
                | OpAccess::ReadWrite
                | OpAccess::ReadCondWrite => {
                    escaped = true;
                    if ur.access() == OpAccess::ReadWrite {
                        killed = true;
                    }
                }
                OpAccess::CondWrite | OpAccess::None | OpAccess::NoMemAccess => {}
            }
        }
    }

    if shifted && escaped {
        return StepOutcome::Violation(format!(
            "unsafe escape of shifted TLS base r{reg} at {ip:#x}"
        ));
    }

    if killed {
        StepOutcome::Killed
    } else {
        StepOutcome::Continue
    }
}

struct IndependentTlsVerifyResult {
    liveness_checked: bool,
    double_index_violations: usize,
    unpatched_slot0_violations: usize,
    sites_shifted_verified: usize,
    sites_merged_verified: usize,
    sites_preserved_verified: usize,
    consumer_trampolines_verified: usize,
    verified_patched_ranges: Vec<PatchedRange>,
}

#[allow(clippy::too_many_arguments)]
fn verify_tls_liveness_independent(
    orig_pe: &Pe64,
    orig_data: &[u8],
    patched_pe: &Pe64,
    patched_data: &[u8],
    pdata: &[RuntimeFunction],
    nvi_rva: u32,
    nvi_bytes: &[u8],
    force_active: bool,
    errors: &mut Vec<String>,
) -> Result<IndependentTlsVerifyResult> {
    let text_sec = orig_pe.section(".text").context("missing .text section")?;
    let text_rva = text_sec.virtual_address;
    let text_len = text_sec.virtual_size as usize;
    let text_raw = text_sec.pointer_to_raw_data as usize;
    let text_end = text_rva + text_len as u32;
    let orig_text = &orig_data[text_raw..text_raw + text_len];
    let patched_text = &patched_data[text_raw..text_raw + text_len];
    let nvi_end = nvi_rva.saturating_add(nvi_bytes.len() as u32);

    // Build .pdata + gap intervals independently.
    let mut intervals: Vec<(u32, u32, bool)> = Vec::with_capacity(pdata.len() * 2 + 1);
    let mut cur = text_rva;
    for rf in pdata {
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

    // Independently locate every `mov r<reg>, gs:[0x58]` in `orig_text`.
    let mut orig_sites: Vec<(u32, u8, u32, u32, bool)> = Vec::with_capacity(56_000);
    for &(start_rva, end_rva, in_pdata) in &intervals {
        let slice = &orig_text[(start_rva - text_rva) as usize..(end_rva - text_rva) as usize];
        if !in_pdata && slice.iter().all(|&b| b == 0xCC) {
            continue;
        }
        let mut pos = 0usize;
        while pos < slice.len() {
            if !in_pdata && slice[pos] == 0xCC {
                pos += 1;
                continue;
            }
            let mut dec = Decoder::with_ip(
                64,
                &slice[pos..],
                (start_rva as usize + pos) as u64,
                DecoderOptions::NONE,
            );
            let mut progressed = false;
            while dec.can_decode() {
                let ins_off = pos + dec.position();
                if !in_pdata && ins_off < slice.len() && slice[ins_off] == 0xCC {
                    pos = ins_off + 1;
                    progressed = true;
                    break;
                }
                let ins = dec.decode();
                if ins.code() == Code::INVALID || ins.len() == 0 {
                    pos = ins_off + 1;
                    progressed = true;
                    break;
                }
                if ins.len() == 9
                    && ins.code() == Code::Mov_r64_rm64
                    && ins.segment_prefix() == Register::GS
                    && ins.op0_kind() == OpKind::Register
                    && ins.op1_kind() == OpKind::Memory
                    && ins.memory_base() == Register::None
                    && ins.memory_index() == Register::None
                    && ins.memory_displacement64() == 0x58
                    && let Some(reg) = indep_gpr64_num(ins.op0_register())
                {
                    orig_sites.push((ins.ip() as u32, reg, start_rva, end_rva, in_pdata));
                }
            }
            if !progressed {
                pos += dec.position().max(1);
            }
        }
    }

    let any_site_modified = orig_sites.iter().any(|&(rva, _, _, _, _)| {
        let off = (rva - text_rva) as usize;
        orig_text[off..off + 9] != patched_text[off..off + 9]
    });

    if !force_active && !any_site_modified {
        return Ok(IndependentTlsVerifyResult {
            liveness_checked: false,
            double_index_violations: 0,
            unpatched_slot0_violations: 0,
            sites_shifted_verified: 0,
            sites_merged_verified: 0,
            sites_preserved_verified: orig_sites.len(),
            consumer_trampolines_verified: 0,
            verified_patched_ranges: Vec::new(),
        });
    }

    let tls_dir = patched_pe
        .parse_tls(patched_data)?
        .context("TLS bake-thunks verification requires a PE TLS directory")?;
    let expected_tls_index_rva = tls_dir.index_rva;

    let mut double_index_violations = 0usize;
    let mut unpatched_slot0_violations = 0usize;
    let mut sites_shifted_verified = 0usize;
    let mut sites_merged_verified = 0usize;
    let mut sites_preserved_verified = 0usize;
    let mut verified_tramp_windows = BTreeMap::<u32, (u32, u32)>::new(); // win_start -> (win_len, tramp_rva)
    let mut verified_patched_ranges: Vec<PatchedRange> = Vec::new();

    let mut info_factory = InstructionInfoFactory::new();

    // Trace one register from `start_rva` across `patched_text` inside `[fn_start, fn_end)`.
    #[allow(clippy::too_many_arguments)]
    let trace_cfg = |patched_text: &[u8],
                     text_rva: u32,
                     fn_start: u32,
                     fn_end: u32,
                     site_rva: u32,
                     start_rva: u32,
                     reg: u8,
                     shifted: bool,
                     nvi_rva: u32,
                     nvi_end: u32,
                     nvi_bytes: &[u8],
                     expected_tls_index_rva: u32,
                     info_factory: &mut InstructionInfoFactory,
                     verified_tramp_windows: &mut BTreeMap<u32, (u32, u32)>,
                     double_index_violations: &mut usize,
                     unpatched_slot0_violations: &mut usize,
                     errors: &mut Vec<String>| {
        const MAX_STEPS: usize = 16_384;
        let mut visited = BTreeSet::<u32>::new();
        let mut worklist = VecDeque::<u32>::new();
        worklist.push_back(start_rva);
        let mut spilled_rsp_disps = Vec::<u64>::new();
        let mut record_violation = |msg: String, is_double: bool| {
            if is_double {
                *double_index_violations += 1;
            } else {
                *unpatched_slot0_violations += 1;
            }
            if errors.len() < 40 {
                errors.push(format!("TLS liveness (site {site_rva:#x}): {msg}"));
            }
        };

        while let Some(block_rva) = worklist.pop_front() {
            if !visited.insert(block_rva) {
                continue;
            }
            if visited.len() > MAX_STEPS {
                if shifted {
                    record_violation("CFG step budget exceeded while shifted reg live".to_owned(), true);
                }
                break;
            }
            if block_rva < fn_start || block_rva >= fn_end {
                if shifted {
                    record_violation(format!("branch target {block_rva:#x} out of range while shifted reg live"), true);
                }
                continue;
            }

            let off = (block_rva - text_rva) as usize;
            let end_off = (fn_end - text_rva) as usize;
            let mut dec = Decoder::with_ip(
                64,
                &patched_text[off..end_off],
                block_rva as u64,
                DecoderOptions::NONE,
            );
            let mut first = true;
            let mut terminated = false;

            while dec.can_decode() {
                let ip = dec.ip() as u32;
                if !first && !visited.insert(ip) {
                    terminated = true;
                    break;
                }
                first = false;

                let ins = dec.decode();
                if ins.code() == Code::INVALID || ins.len() == 0 {
                    if shifted {
                        record_violation(format!("invalid insn at {ip:#x} while shifted reg live"), true);
                    }
                    terminated = true;
                    break;
                }

                // Special case: `jmp rel32` into `.nvi` (Strategy B consumer trampoline!)
                if ins.flow_control() == FlowControl::UnconditionalBranch {
                    let tgt = ins.near_branch_target() as u32;
                    if tgt >= nvi_rva && tgt < nvi_end {
                        match inspect_nvi_consumer_trampoline(
                            nvi_bytes,
                            nvi_rva,
                            tgt,
                            expected_tls_index_rva,
                        ) {
                            Ok(tramp) => {
                                // Verify the `.text` window `[ip+5 .. tramp.return_rva)` is all NOPs!
                                if tramp.return_rva > ip + 5 && tramp.return_rva <= fn_end {
                                    let pad_s = (ip + 5 - text_rva) as usize;
                                    let pad_e = (tramp.return_rva - text_rva) as usize;
                                    if !indep_is_nop_slice(&patched_text[pad_s..pad_e], ip + 5) {
                                        record_violation(
                                            format!("non-NOP bytes in trampoline pad [{:#x}..{:#x})", ip + 5, tramp.return_rva),
                                            shifted,
                                        );
                                    }
                                    verified_tramp_windows
                                        .entry(ip)
                                        .or_insert((tramp.return_rva - ip, tgt));
                                } else if tramp.return_rva == ip + 5 {
                                    verified_tramp_windows.entry(ip).or_insert((5, tgt));
                                } else {
                                    record_violation(
                                        format!("trampoline {tgt:#x} return_rva {:#x} out of fn bounds", tramp.return_rva),
                                        shifted,
                                    );
                                    terminated = true;
                                    break;
                                }

                                // Simulate before_insns -> indexed TLS mov -> after_insns on `reg`!
                                let mut alive = true;
                                for bi in &tramp.before_insns {
                                    match eval_insn_on_reg(bi, reg, shifted, info_factory, &mut spilled_rsp_disps) {
                                        StepOutcome::Continue => {}
                                        StepOutcome::Killed => {
                                            alive = false;
                                            break;
                                        }
                                        StepOutcome::Violation(m) => {
                                            record_violation(m, shifted);
                                            alive = false;
                                            break;
                                        }
                                    }
                                }
                                if alive {
                                    if tramp.site_reg == reg {
                                        if shifted {
                                            record_violation(
                                                format!("double-index: shifted reg r{reg} enters consumer trampoline {tgt:#x} at {ip:#x}"),
                                                true,
                                            );
                                            alive = false;
                                        } else if tramp.dst_reg == reg {
                                            alive = false;
                                        }
                                    } else if tramp.dst_reg == reg {
                                        alive = false;
                                    }
                                }
                                if alive {
                                    for ai in &tramp.after_insns {
                                        match eval_insn_on_reg(ai, reg, shifted, info_factory, &mut spilled_rsp_disps) {
                                            StepOutcome::Continue => {}
                                            StepOutcome::Killed => {
                                                alive = false;
                                                break;
                                            }
                                            StepOutcome::Violation(m) => {
                                                record_violation(m, shifted);
                                                alive = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if alive && tramp.return_rva >= fn_start && tramp.return_rva < fn_end {
                                    worklist.push_back(tramp.return_rva);
                                }
                            }
                            Err(e) => {
                                // Could be a clzero/clwb/detour trampoline unrelated to TLS if reg wasn't used;
                                // only fail if shifted reg is still live entering an unknown .nvi jmp.
                                if shifted {
                                    record_violation(format!("shifted reg r{reg} enters non-TLS .nvi jmp {tgt:#x} at {ip:#x}: {e}"), true);
                                }
                            }
                        }
                        terminated = true;
                        break;
                    }
                }

                // Evaluate instruction on `reg`
                match eval_insn_on_reg(&ins, reg, shifted, info_factory, &mut spilled_rsp_disps) {
                    StepOutcome::Continue => {}
                    StepOutcome::Killed => {
                        terminated = true;
                        break;
                    }
                    StepOutcome::Violation(m) => {
                        record_violation(m, shifted);
                        terminated = true;
                        break;
                    }
                }

                // Flow control
                match ins.flow_control() {
                    FlowControl::UnconditionalBranch => {
                        let tgt = ins.near_branch_target() as u32;
                        if tgt >= fn_start && tgt < fn_end {
                            worklist.push_back(tgt);
                        } else if shifted && !indep_is_win64_volatile(reg) {
                            record_violation(
                                format!("shifted callee-saved r{reg} live into external tail jmp at {ip:#x}"),
                                true,
                            );
                        }
                        terminated = true;
                        break;
                    }
                    FlowControl::ConditionalBranch => {
                        let tgt = ins.near_branch_target() as u32;
                        if tgt >= fn_start && tgt < fn_end {
                            worklist.push_back(tgt);
                        } else if shifted {
                            record_violation(
                                format!("shifted r{reg} live into external jcc at {ip:#x}"),
                                true,
                            );
                        }
                    }
                    FlowControl::Call | FlowControl::IndirectCall => {
                        // Crucial Win64 rule: ONLY volatile regs are killed by call; callee-saved regs SURVIVE!
                        if indep_is_win64_volatile(reg) {
                            terminated = true;
                            break;
                        }
                    }
                    FlowControl::Return | FlowControl::Interrupt | FlowControl::Exception => {
                        terminated = true;
                        break;
                    }
                    FlowControl::IndirectBranch => {
                        if shifted {
                            record_violation(
                                format!("shifted r{reg} live into indirect branch at {ip:#x}"),
                                true,
                            );
                        }
                        terminated = true;
                        break;
                    }
                    FlowControl::Next | FlowControl::XbeginXabortXend => {}
                }
            }

            if !terminated && shifted {
                record_violation(
                    format!("shifted r{reg} fell off fn_end {fn_end:#x} while still live"),
                    true,
                );
            }
        }

        // Belt-and-suspenders check for unshifted stack spills (`mov [rsp+disp], site_reg` like 0x9f6f28):
        // verify any subsequent reload `mov rX, [rsp+disp]` inside this function does NOT feed an unpatched `[rX]`!
        if !shifted && !spilled_rsp_disps.is_empty() {
            let fn_slice = &patched_text[(fn_start - text_rva) as usize..(fn_end - text_rva) as usize];
            let mut dec = Decoder::with_ip(64, fn_slice, fn_start as u64, DecoderOptions::NONE);
            while dec.can_decode() {
                let ins = dec.decode();
                let ip = ins.ip() as u32;
                if ip <= site_rva {
                    continue;
                }
                if ins.code() == Code::Mov_r64_rm64
                    && ins.op0_kind() == OpKind::Register
                    && ins.op1_kind() == OpKind::Memory
                    && ins.memory_base() == Register::RSP
                    && ins.memory_index() == Register::None
                    && spilled_rsp_disps.contains(&ins.memory_displacement64())
                    && let Some(reload_reg) = indep_gpr64_num(ins.op0_register())
                {
                    // Check linear/branch consumers of `reload_reg` from `ip + ins.len()`!
                    let mut r_vis = BTreeSet::<u32>::new();
                    let mut r_wl = VecDeque::<u32>::new();
                    r_wl.push_back(ip + ins.len() as u32);
                    let mut dummy_spills = Vec::new();
                    while let Some(sr) = r_wl.pop_front() {
                        if !r_vis.insert(sr) || sr < fn_start || sr >= fn_end {
                            continue;
                        }
                        let mut rdec = Decoder::with_ip(
                            64,
                            &patched_text[(sr - text_rva) as usize..(fn_end - text_rva) as usize],
                            sr as u64,
                            DecoderOptions::NONE,
                        );
                        let mut first = true;
                        while rdec.can_decode() {
                            let rip = rdec.ip() as u32;
                            if !first && !r_vis.insert(rip) {
                                break;
                            }
                            first = false;
                            let rins = rdec.decode();
                            if rins.code() == Code::INVALID || rins.len() == 0 {
                                break;
                            }
                            match eval_insn_on_reg(&rins, reload_reg, false, info_factory, &mut dummy_spills) {
                                StepOutcome::Continue => {}
                                StepOutcome::Killed => break,
                                StepOutcome::Violation(m) => {
                                    record_violation(format!("via stack-spill reload at {ip:#x}: {m}"), false);
                                    break;
                                }
                            }
                            match rins.flow_control() {
                                FlowControl::UnconditionalBranch => {
                                    let t = rins.near_branch_target() as u32;
                                    if t >= fn_start && t < fn_end {
                                        r_wl.push_back(t);
                                    }
                                    break;
                                }
                                FlowControl::ConditionalBranch => {
                                    let t = rins.near_branch_target() as u32;
                                    if t >= fn_start && t < fn_end {
                                        r_wl.push_back(t);
                                    }
                                }
                                FlowControl::Call | FlowControl::IndirectCall => {
                                    if indep_is_win64_volatile(reload_reg) {
                                        break;
                                    }
                                }
                                FlowControl::Return
                                | FlowControl::IndirectBranch
                                | FlowControl::Interrupt
                                | FlowControl::Exception => break,
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    };

    for &(site_rva, site_reg, fn_start, fn_end, _in_pdata) in &orig_sites {
        let off = (site_rva - text_rva) as usize;
        let unchanged = orig_text[off..off + 9] == patched_text[off..off + 9];

        if unchanged {
            sites_preserved_verified += 1;
            trace_cfg(
                patched_text,
                text_rva,
                fn_start,
                fn_end,
                site_rva,
                site_rva + 9,
                site_reg,
                false,
                nvi_rva,
                nvi_end,
                nvi_bytes,
                expected_tls_index_rva,
                &mut info_factory,
                &mut verified_tramp_windows,
                &mut double_index_violations,
                &mut unpatched_slot0_violations,
                errors,
            );
            continue;
        }

        // Modified `gs:[0x58]` site: decode call target in `.nvi` and verify!
        let mut pdec = Decoder::with_ip(
            64,
            &patched_text[off..off + 9],
            site_rva as u64,
            DecoderOptions::NONE,
        );
        let call_ins = pdec.decode();
        if call_ins.flow_control() != FlowControl::Call || call_ins.len() != 5 {
            errors.push(format!(
                "TLS site {site_rva:#x} modified to non-5B-call instruction"
            ));
            continue;
        }
        let target_rva = call_ins.near_branch_target() as u32;
        match inspect_nvi_call_target(nvi_bytes, nvi_rva, target_rva, expected_tls_index_rva) {
            NviCallTarget::ShiftBase { reg } => {
                if reg != site_reg {
                    errors.push(format!(
                        "TLS shifted thunk at {site_rva:#x} targets r{reg}, expected r{site_reg}"
                    ));
                    continue;
                }
                if !indep_is_nop_slice(&patched_text[off + 5..off + 9], site_rva + 5) {
                    errors.push(format!(
                        "TLS shifted site {site_rva:#x} has non-NOP tail bytes"
                    ));
                    continue;
                }
                sites_shifted_verified += 1;
                verified_patched_ranges.push(PatchedRange {
                    rva: site_rva,
                    len: 9,
                    kind: "tls_thunk".to_owned(),
                    detail: String::new(),
                    target_rva: Some(target_rva),
                });
                trace_cfg(
                    patched_text,
                    text_rva,
                    fn_start,
                    fn_end,
                    site_rva,
                    site_rva + 9,
                    site_reg,
                    true,
                    nvi_rva,
                    nvi_end,
                    nvi_bytes,
                    expected_tls_index_rva,
                    &mut info_factory,
                    &mut verified_tramp_windows,
                    &mut double_index_violations,
                    &mut unpatched_slot0_violations,
                    errors,
                );
            }
            NviCallTarget::LoadBoth {
                site_reg: sr,
                dst_reg,
            } => {
                if sr != site_reg {
                    errors.push(format!(
                        "TLS load-both thunk at {site_rva:#x} uses r{sr}, expected r{site_reg}"
                    ));
                    continue;
                }
                // Verify original instruction immediately following site_rva+9 is `mov dst_reg, [site_reg]`.
                let mut odec = Decoder::with_ip(
                    64,
                    &orig_text[off + 9..(fn_end - text_rva) as usize],
                    (site_rva + 9) as u64,
                    DecoderOptions::NONE,
                );
                let orig_cons = odec.decode();
                let cons_len = orig_cons.len();
                if orig_cons.code() != Code::Mov_r64_rm64
                    || indep_gpr64_num(orig_cons.op0_register()) != Some(dst_reg)
                    || indep_gpr_family(orig_cons.memory_base()) != Some(site_reg)
                    || orig_cons.memory_index() != Register::None
                    || orig_cons.memory_displacement64() != 0
                {
                    errors.push(format!(
                        "TLS load-both merge at {site_rva:#x} does not match orig consumer at {:#x}",
                        site_rva + 9
                    ));
                    continue;
                }
                let total_len = 9 + cons_len;
                if !indep_is_nop_slice(&patched_text[off + 5..off + total_len], site_rva + 5) {
                    errors.push(format!(
                        "TLS load-both merge at {site_rva:#x} has non-NOP tail bytes"
                    ));
                    continue;
                }
                sites_merged_verified += 1;
                verified_patched_ranges.push(PatchedRange {
                    rva: site_rva,
                    len: total_len as u32,
                    kind: "tls_dual_merge".to_owned(),
                    detail: String::new(),
                    target_rva: Some(target_rva),
                });
                // After LoadBoth, `site_reg` holds raw gs:[0x58] unless overwritten by `dst_reg == site_reg`.
                if dst_reg != site_reg {
                    trace_cfg(
                        patched_text,
                        text_rva,
                        fn_start,
                        fn_end,
                        site_rva,
                        site_rva + total_len as u32,
                        site_reg,
                        false,
                        nvi_rva,
                        nvi_end,
                        nvi_bytes,
                        expected_tls_index_rva,
                        &mut info_factory,
                        &mut verified_tramp_windows,
                        &mut double_index_violations,
                        &mut unpatched_slot0_violations,
                        errors,
                    );
                }
            }
            NviCallTarget::Invalid(reason) => {
                errors.push(format!(
                    "TLS site {site_rva:#x} calls invalid .nvi target {target_rva:#x}: {reason}"
                ));
            }
        }
    }

    let consumer_trampolines_verified = verified_tramp_windows.len();
    for (win_start, (win_len, tramp_rva)) in verified_tramp_windows {
        verified_patched_ranges.push(PatchedRange {
            rva: win_start,
            len: win_len,
            kind: "tls_consumer_tramp".to_owned(),
            detail: String::new(),
            target_rva: Some(tramp_rva),
        });
    }

    Ok(IndependentTlsVerifyResult {
        liveness_checked: true,
        double_index_violations,
        unpatched_slot0_violations,
        sites_shifted_verified,
        sites_merged_verified,
        sites_preserved_verified,
        consumer_trampolines_verified,
        verified_patched_ranges,
    })
}

fn nvi_has_gs_tls_load(code: &[u8]) -> bool {
    code.windows(9).any(|c| {
        let rex = c[1];
        let reg = ((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        c[0] == 0x65
            && (rex == 0x48 || rex == 0x4c)
            && c[2] == 0x8b
            && (c[3] & 0xc7) == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
    })
}

pub fn verify_pe(
    orig_data: &[u8],
    patched_data: &[u8],
    plan: Option<&PatchSummary>,
    patches: &crate::byte_patches::BytePatches,
    rehost_http: bool,
    rehost_bink: bool,
) -> Result<VerifyReport> {
    let mut errors = Vec::new();

    let orig_pe = Pe64::parse(orig_data).context("parse orig PE")?;
    let patched_pe = Pe64::parse(patched_data).context("parse patched PE")?;

    patches.validate(&orig_pe, orig_data, &[])?;
    patches.verify(&patched_pe, patched_data, plan)?;

    // 1. Checksum & section structure
    let computed_cksum = compute_pe_checksum(patched_data, patched_pe.checksum_offset());
    let checksum_valid = patched_pe.checksum == computed_cksum;
    if !checksum_valid {
        errors.push(format!(
            "PE checksum mismatch: header={:#x} computed={:#x}",
            patched_pe.checksum, computed_cksum
        ));
    }

    let nvi = match patched_pe.section(".nvi") {
        Some(s) => s.clone(),
        None => {
            bail!("patched PE missing .nvi section");
        }
    };
    let nvid = patched_pe.section(".nvid").cloned();
    let nvid_present = nvid.is_some();
    let nvpd_present = patched_pe.section(".nvpd").is_some();
    let nvsr = patched_pe.section(".nvsr");
    let expected_added_sections = 1 + u16::from(nvid_present) + u16::from(nvpd_present)
        + u16::from(nvsr.is_some()) + u16::from(patched_pe.section(".nvbc").is_some());
    if let Some(p) = plan {
        anyhow::ensure!(p.subrender.is_some() == nvsr.is_some()
            && p.patched_ranges.iter().any(|r| r.kind == "subrender") == nvsr.is_some(),
            "subrender section presence differs from plan");
    }

    if patched_pe.num_sections != orig_pe.num_sections + expected_added_sections {
        errors.push(format!(
            "section count expected {} got {}",
            orig_pe.num_sections + expected_added_sections,
            patched_pe.num_sections
        ));
    }

    if nvi.virtual_address % patched_pe.section_alignment != 0 {
        errors.push(format!(
            ".nvi VA {:#x} not aligned to {:#x}",
            nvi.virtual_address, patched_pe.section_alignment
        ));
    }
    if nvi.pointer_to_raw_data % patched_pe.file_alignment != 0
        || nvi.size_of_raw_data % patched_pe.file_alignment != 0
    {
        errors.push(".nvi raw offset/size not aligned to FileAlignment".to_owned());
    }
    if (nvi.characteristics & IMAGE_SCN_MEM_READ) == 0
        || (nvi.characteristics & IMAGE_SCN_MEM_EXECUTE) == 0
        || (nvi.characteristics & IMAGE_SCN_MEM_WRITE) != 0
    {
        errors.push(format!(
            ".nvi characteristics must be RX and non-writable, got {:#x}",
            nvi.characteristics
        ));
    }

    if let Some(ref s) = nvid {
        if s.virtual_address % patched_pe.section_alignment != 0 {
            errors.push(format!(
                ".nvid VA {:#x} not aligned to {:#x}",
                s.virtual_address, patched_pe.section_alignment
            ));
        }
        if s.pointer_to_raw_data % patched_pe.file_alignment != 0
            || s.size_of_raw_data % patched_pe.file_alignment != 0
        {
            errors.push(".nvid raw offset/size not aligned to FileAlignment".to_owned());
        }
        if (s.characteristics & IMAGE_SCN_MEM_READ) == 0
            || (s.characteristics & IMAGE_SCN_MEM_WRITE) == 0
            || (s.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0
        {
            errors.push(format!(
                ".nvid characteristics must be RW and non-executable (0xC0000040), got {:#x}",
                s.characteristics
            ));
        }
    }

    let expected_soi = patched_pe
        .sections
        .iter()
        .map(|s| {
            align_up(
                s.virtual_address + s.virtual_size.max(s.size_of_raw_data),
                patched_pe.section_alignment,
            )
        })
        .max()
        .unwrap_or(0);
    if patched_pe.size_of_image != expected_soi {
        errors.push(format!(
            "SizeOfImage mismatch: got {:#x}, expected {:#x}",
            patched_pe.size_of_image, expected_soi
        ));
    }

    // 2. .pdata verification
    let orig_pdata = orig_pe.parse_pdata(orig_data)?;
    let patched_pdata = patched_pe.parse_pdata(patched_data)?;
    let pdata_dd_orig = orig_pe.data_dirs[DD_EXCEPTION];
    let pdata_dd_patched = patched_pe.data_dirs[DD_EXCEPTION];
    let pdata_bit_identical = pdata_dd_orig == pdata_dd_patched && orig_pdata == patched_pdata && {
        let o1 = orig_pe.rva_to_offset(pdata_dd_orig.rva).unwrap();
        let o2 = patched_pe.rva_to_offset(pdata_dd_patched.rva).unwrap();
        let sz = pdata_dd_orig.size as usize;
        orig_data[o1..o1 + sz] == patched_data[o2..o2 + sz]
    };
    // 4b (pre-shim). Independent .pdata CFG + across-call callee-saved liveness TLS gate.
    // Run before entry-shim verification so direct-boot keep-index0 images must carry the
    // startup `_tls_index == 0` guard and zero baked `.nvi` TLS thunks.
    let nvi_raw_start = nvi.pointer_to_raw_data as usize;
    let nvi_len = nvi.virtual_size as usize;
    let nvi_bytes = patched_data
        .get(nvi_raw_start..nvi_raw_start + nvi_len)
        .context(".nvi raw slice OOB")?;
    let force_tls_active = plan.is_some_and(|p| p.tls_mode == TlsMode::BakeThunks);
    let indep_tls = verify_tls_liveness_independent(
        &orig_pe,
        orig_data,
        &patched_pe,
        patched_data,
        &orig_pdata,
        nvi.virtual_address,
        nvi_bytes,
        force_tls_active,
        &mut errors,
    )?;
    if !indep_tls.liveness_checked {
        if nvi_has_gs_tls_load(nvi_bytes) {
            errors.push("keep-index0 image contains unexpected gs:[0x58] TLS thunk bytes in .nvi".to_owned());
        }
        if let Some(p) = plan
            && p.tls_mode != TlsMode::KeepIndex0
        {
            errors.push("plan TLS mode is not keep-index0 despite zero modified TLS sites".to_owned());
        }
    }

    let require_tls_guard = !indep_tls.liveness_checked;
    let shim = match crate::entry_shim::verify(&orig_pe, &patched_pe, patched_data, require_tls_guard) {
        Ok(shim) => shim,
        Err(err) => {
            errors.push(format!("entry shim verification failed: {err:#}"));
            None
        }
    };
    if let Some(plan) = plan
        && (plan.entry_shim_rva != shim.map(|s| s.rva)
            || plan.original_entry_rva != shim.map(|_| orig_pe.entry_point_rva)
            || plan.entry_shim_tls_index0_guarded != shim.is_some_and(|s| s.tls_index0_guarded))
    {
        errors.push("entry shim differs from plan".to_owned());
    }
    let empty = BTreeMap::new();
    let extras = plan.map_or(&[][..], |p| p.extra_detours.as_slice());
    crate::cut10c::verify_section(&patched_pe, patched_data, extras)?;
    let continuations = plan.map_or(&empty, |p| &p.extra_continuations);
    // Rebuild from input and pinned manifests. Never admit a plan-supplied
    // patch range or continuation address as proof of its own correctness.
    if let Some(p) = plan
        && !extras.is_empty()
    {
        let opts = crate::patcher::PatchOptions {
            detours: p.base_detours.clone(),
            extra_detours: extras.to_vec(),
            tls_mode: p.tls_mode,
            clwb_mode: p.clwb_mode,
            entry_shim: shim.is_some(),
            byte_patches: patches.clone(),
            bake_subrender_arrays: nvsr.is_some(),
            rehost_http,
            rehost_bink,
            allow_unpinned: true,
        };
        let (expected, rebuilt, _) = crate::patcher::patch_pe(orig_data, &opts)?;
        anyhow::ensure!(
            expected == patched_data
                && rebuilt.extra_continuations == *continuations
                && rebuilt.patched_ranges == p.patched_ranges
                && rebuilt.detours_baked == p.detours_baked,
            "extra detour image, records or ranges differ from reconstruction"
        );
    }
    let sga_continuation_rva = match crate::sga_continuation::verify_with_shim(
        &orig_pe,
        orig_data,
        &patched_pe,
        patched_data,
        &orig_pdata,
        &patched_pdata,
        shim,
        extras,
        continuations,
        plan.map_or(&[], |p| p.patched_ranges.as_slice()),
    ) {
        Ok(rva) => rva,
        Err(error) => {
            errors.push(format!("SGA continuation verification failed: {error:#}"));
            None
        }
    };
    if let Some(plan) = plan
        && plan.sga_continuation_rva != sga_continuation_rva
    {
        errors.push("SGA continuation marker differs from plan".to_owned());
    }
    if nvpd_present && sga_continuation_rva.is_none() && continuations.is_empty() {
        errors.push("unexpected .nvpd without a verified SGA continuation".to_owned());
    }
    if shim.is_some() && sga_continuation_rva.is_none() {
        errors.push("entry shim requires verified read-only .nvpd and SGA continuation".to_owned());
    }
    if !pdata_bit_identical && sga_continuation_rva.is_none() && continuations.is_empty() {
        errors.push(".pdata is NOT bit-identical".to_owned());
    }

    // 3. .reloc verification
    let (_b1, reloc_dir64_orig) = orig_pe.count_relocs(orig_data)?;
    let (_b2, reloc_dir64_patched) = patched_pe.count_relocs(patched_data)?;
    let reloc_dd_orig = orig_pe.data_dirs[DD_BASERELOC];
    let reloc_dd_patched = patched_pe.data_dirs[DD_BASERELOC];
    let reloc_bit_identical =
        reloc_dd_orig == reloc_dd_patched && reloc_dir64_orig == reloc_dir64_patched && {
            let o1 = orig_pe.rva_to_offset(reloc_dd_orig.rva).unwrap();
            let o2 = patched_pe.rva_to_offset(reloc_dd_patched.rva).unwrap();
            let sz = reloc_dd_orig.size as usize;
            orig_data[o1..o1 + sz] == patched_data[o2..o2 + sz]
        };
    if !reloc_bit_identical {
        errors.push(".reloc is NOT bit-identical".to_owned());
    }

    // 4a. Console-only instructions scan on orig + patched
    let orig_scan = scan_text(&orig_pe, orig_data, &orig_pdata)?;
    let patched_scan = scan_text(&patched_pe, patched_data, &patched_pdata)?;
    let remaining_console_insns = patched_scan.console_insns.len();
    let remaining_by_op = crate::ConsoleInsnCounts::from(&patched_scan);
    let original_by_op = crate::ConsoleInsnCounts::from(&orig_scan);
    let counter_ranges =
        crate::counters::verify(&patched_pe, patched_data, &orig_pe, orig_data, &orig_scan)?;
    if let Some(p) = plan
        && (p.remaining_console_insns != remaining_by_op
            || p.rdpru_patched != orig_scan.rdpru_count
            || p.rdpid_patched != orig_scan.rdpid_count)
    {
        errors.push("console counts differ from plan".into());
    }
    if remaining_console_insns != 0 {
        for site in &patched_scan.console_insns {
            errors.push(format!(
                "remaining console instruction {:?} at RVA {:#x} ({})",
                site.kind, site.rva, site.bytes_hex
            ));
        }
    }

    // 4b results computed prior to entry-shim verification.

    let tls_index0_patched = indep_tls.sites_shifted_verified;
    let tls_already_indexed_preserved = if indep_tls.liveness_checked {
        indep_tls.sites_preserved_verified + indep_tls.sites_merged_verified
    } else {
        orig_scan.tls_already_indexed_count + orig_scan.tls_dual_use_count
    };
    let tls_dual_use_preserved = if indep_tls.liveness_checked {
        indep_tls.sites_merged_verified + indep_tls.consumer_trampolines_verified
    } else {
        orig_scan.tls_dual_use_count
    };

    // 5. Import Directory, 100% original IAT RVA preservation, and P1-3 IAT writability gate
    let mut orig_imports = orig_pe.parse_imports(orig_data)?;
    let patched_imports = patched_pe.parse_imports(patched_data)?;
    anyhow::ensure!(
        !rehost_bink || rehost_http,
        "--rehost-bink requires --rehost-http"
    );
    for (enabled, rehost) in [
        (rehost_http, &crate::http_rehost::HTTP),
        (rehost_bink, &crate::bink_rehost::BINK),
    ] {
        if enabled {
            let index = rehost.verify(
                (&orig_pe, orig_data, &orig_imports),
                (&patched_pe, patched_data, &patched_imports),
                &crate::pe::sha256_hex(orig_data),
            )?;
            orig_imports[index].is_xbox = true;
        }
    }
    let remaining_xbox_dll_imports = patched_imports.iter().filter(|d| d.is_xbox).count();
    if remaining_xbox_dll_imports != 0 {
        errors.push(format!(
            "{remaining_xbox_dll_imports} Xbox DLL descriptors still present in patched PE"
        ));
    }
    let non_windows = crate::named_rehost::non_windows_dlls(&patched_imports);
    if rehost_bink && !non_windows.is_empty() {
        errors.push(format!(
            "non-Windows DLL descriptors still present in patched PE: {}",
            non_windows.join(", ")
        ));
    }
    let pure_windows_import_table = rehost_bink.then_some(non_windows.is_empty());

    let mut orig_iat_map = BTreeMap::<u32, (String, String, bool)>::new();
    for d in &orig_imports {
        for s in &d.symbols {
            let label = if s.by_ordinal {
                format!("ord_{}", s.ordinal.unwrap_or(0))
            } else {
                s.name.clone().unwrap_or_default()
            };
            orig_iat_map.insert(s.iat_rva, (d.dll_name.clone(), label, d.is_xbox));
        }
    }
    let mut patched_iat_map = BTreeMap::<u32, (String, String)>::new();
    for d in &patched_imports {
        for s in &d.symbols {
            let label = if s.by_ordinal {
                format!("ord_{}", s.ordinal.unwrap_or(0))
            } else {
                s.name.clone().unwrap_or_default()
            };
            patched_iat_map.insert(s.iat_rva, (d.dll_name.clone(), label));
        }
    }

    let original_iat_rvas_total = orig_iat_map.len();
    let mut original_iat_rvas_preserved = 0usize;
    for (&iat_rva, (orig_dll, orig_sym, was_xbox)) in &orig_iat_map {
        match patched_iat_map.get(&iat_rva) {
            None => {
                errors.push(format!(
                    "original IAT RVA {iat_rva:#x} ({orig_dll}!{orig_sym}) missing in patched PE"
                ));
            }
            Some((new_dll, new_sym)) => {
                let dll_ok = if *was_xbox {
                    new_dll == HAL_DLL_NAME
                } else {
                    new_dll == orig_dll
                };
                let sym_ok = if *was_xbox
                    && orig_dll.eq_ignore_ascii_case("GameInput.dll")
                    && orig_sym == "ord_1"
                {
                    new_sym == GAMEINPUT_ORD1_NAME
                } else {
                    new_sym == orig_sym
                };
                if dll_ok && sym_ok {
                    original_iat_rvas_preserved += 1;
                } else {
                    errors.push(format!(
                        "IAT RVA {iat_rva:#x} mismatch: orig=({orig_dll}!{orig_sym}) patched=({new_dll}!{new_sym})"
                    ));
                }
            }
        }
    }
    let extra_hal_iat_slots = patched_iat_map
        .keys()
        .filter(|k| !orig_iat_map.contains_key(k))
        .count();

    if extra_hal_iat_slots > 0 && !nvid_present {
        errors.push(format!(
            "patched PE has {extra_hal_iat_slots} extra HAL IAT slots but is missing .nvid section"
        ));
    }
    if extra_hal_iat_slots == 0 && nvid_present {
        errors.push("patched PE has unexpected .nvid section with 0 extra HAL IAT slots".to_owned());
    }

    // P1-3 Gate: EVERY import descriptor FirstThunk array must either lie inside DD_IAT
    // OR inside a writable non-executable section (MEM_WRITE != 0 && MEM_EXECUTE == 0).
    let dd_iat = patched_pe
        .data_dirs
        .get(DD_IAT)
        .copied()
        .unwrap_or(crate::pe::DataDir { rva: 0, size: 0 });
    let dd_iat_end = dd_iat.rva.saturating_add(dd_iat.size);
    let mut all_iat_targets_writable_or_dd_iat = true;
    for desc in &patched_imports {
        let ft_start = desc.first_thunk;
        let ft_len = ((desc.symbols.len() + 1) * 8) as u32;
        let ft_end = ft_start.saturating_add(ft_len);
        let in_dd_iat = dd_iat.size > 0 && ft_start >= dd_iat.rva && ft_end <= dd_iat_end;
        if in_dd_iat {
            continue;
        }
        match patched_pe.section_containing_rva(ft_start) {
            Some(sec) => {
                let sec_end = sec
                    .virtual_address
                    .saturating_add(sec.virtual_size.max(sec.size_of_raw_data));
                let writable = (sec.characteristics & IMAGE_SCN_MEM_WRITE) != 0;
                let executable = (sec.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
                if ft_end > sec_end || !writable || executable {
                    all_iat_targets_writable_or_dd_iat = false;
                    errors.push(format!(
                        "import descriptor {} FirstThunk [{ft_start:#x}..{ft_end:#x}) outside DD_IAT in invalid section {} (chars={:#x}, need MEM_WRITE && !MEM_EXECUTE)",
                        desc.dll_name, sec.name, sec.characteristics
                    ));
                }
            }
            None => {
                all_iat_targets_writable_or_dd_iat = false;
                errors.push(format!(
                    "import descriptor {} FirstThunk {ft_start:#x} not mapped to any section",
                    desc.dll_name
                ));
            }
        }
    }

    // 6. Exact byte-by-byte diff across entire original image (0 unintended byte diffs!)
    let mut allowed_file_offsets = BTreeSet::<usize>::new();

    for off in orig_pe.coff_offset + 2..orig_pe.coff_offset + 4 {
        allowed_file_offsets.insert(off);
    }
    for off in orig_pe.opt_offset + 56..orig_pe.opt_offset + 60 {
        allowed_file_offsets.insert(off);
    }
    if shim.is_some() {
        allowed_file_offsets.extend(orig_pe.opt_offset + 16..orig_pe.opt_offset + 20);
    }
    for off in orig_pe.opt_offset + 64..orig_pe.opt_offset + 68 {
        allowed_file_offsets.insert(off);
    }
    let dd_imp_off = orig_pe.opt_offset + 112 + DD_IMPORT * 8;
    for off in dd_imp_off..dd_imp_off + 8 {
        allowed_file_offsets.insert(off);
    }
    if sga_continuation_rva.is_some() || !continuations.is_empty() {
        let exception_dir_off = orig_pe.opt_offset + 112 + DD_EXCEPTION * 8;
        allowed_file_offsets.extend(exception_dir_off..exception_dir_off + 8);
    }
    let new_sec_hdr_off = orig_pe.sec_table_offset + (orig_pe.num_sections as usize) * 40;
    let new_sec_hdr_bytes = (expected_added_sections as usize) * 40;
    for off in new_sec_hdr_off..new_sec_hdr_off + new_sec_hdr_bytes {
        allowed_file_offsets.insert(off);
    }

    // Rebuild every allowance for a subrender image even when a plan is provided.
    let mut expected_ranges: Vec<PatchedRange> = if let Some(p) = plan && nvsr.is_none() {
        p.patched_ranges.clone()
    } else {
        let text_sec = orig_pe.section(".text").unwrap();
        let orig_text = &orig_data[text_sec.pointer_to_raw_data as usize
            ..text_sec.pointer_to_raw_data as usize + text_sec.virtual_size as usize];
        let mut ranges = Vec::new();
        for p in &patches.entries {
            ranges.push(PatchedRange {
                rva: p.rva, len: p.len(), kind: "byte_patch".into(),
                detail: p.name.clone(), target_rva: None,
            });
        }
        // Without a plan, admit only named SGA jumps that resolve through the
        // expected .nvi stub to that exact HAL import.
        if extra_hal_iat_slots > 0 {
            for d in crate::byte_patches::sga157()?
                .into_iter()
                .chain(extras.iter().filter(|d| !d.custom()).map(crate::extra::Extra::entry))
            {
                let Some((&iat, _)) = patched_iat_map
                    .iter()
                    .find(|(_, (dll, name))| dll == HAL_DLL_NAME && name == &d.hal_export_name)
                else {
                    if shim.is_some() {
                        bail!("missing direct import {}", d.hal_export_name);
                    }
                    continue;
                };
                let off = orig_pe.rva_to_offset(d.rva).context("unmapped detour")?;
                let prologue = hex::decode(&d.expected_prologue_hex)?;
                anyhow::ensure!(orig_data.get(off..off+prologue.len()) == Some(&prologue)
                    && patched_data.get(off) == Some(&0xe9), "invalid detour at {:#x}", d.rva);
                let disp = crate::pe::read_u32(patched_data, off+1)? as i32;
                let stub = (d.rva + 5).checked_add_signed(disp).context("detour overflow")?;
                let pos = stub.checked_sub(nvi.virtual_address).context("detour outside .nvi")? as usize;
                let want = crate::thunks::emit_indirect_jmp_stub(stub, iat)?;
                anyhow::ensure!(pos+6 <= nvi.virtual_size as usize
                    && nvi_bytes.get(pos..pos+6) == Some(&want), "wrong SGA stub at {stub:#x}");
                ranges.push(PatchedRange {
                    rva: d.rva, len: 5, kind: "detour".into(),
                    detail: d.hal_export_name, target_rva: Some(stub),
                });
            }
        }
        if crate::cut10c::enabled(extras) {
            // The entire PE and the plan's ranges already matched a fresh
            // patch from the pinned recipes above, before any allowance.
            ranges.extend(plan.context("Cut 10c requires plan")?.patched_ranges.iter()
                .filter(|r| r.kind == "cut10c").cloned());
        }
        ranges.extend(counter_ranges);
        for site in &orig_scan.console_insns {
            match site.kind {
                crate::scan::ConsoleInsnKind::Rdpru | crate::scan::ConsoleInsnKind::Rdpid => {}
                crate::scan::ConsoleInsnKind::Clzero => {
                    let m = crate::thunks::match_clzero_loop(
                        orig_text,
                        text_sec.virtual_address,
                        site.rva,
                    )?;
                    let (rva, len) = match m {
                        crate::thunks::ClzeroLoopMatch::FormA {
                            patch_rva,
                            patch_len,
                            ..
                        } => (patch_rva, patch_len),
                        crate::thunks::ClzeroLoopMatch::FormB {
                            patch_rva,
                            patch_len,
                            ..
                        } => (patch_rva, patch_len),
                    };
                    ranges.push(PatchedRange {
                        rva,
                        len: len as u32,
                        kind: "clzero".to_owned(),
                        detail: String::new(),
                        target_rva: None,
                    });
                }
                crate::scan::ConsoleInsnKind::Clwb => {
                    let off = orig_pe.rva_to_offset(site.rva).unwrap();
                    if patched_data[off] == 0xE9 {
                        let m = crate::thunks::match_clwb_loop(
                            orig_text,
                            text_sec.virtual_address,
                            site.rva,
                        )?;
                        ranges.push(PatchedRange {
                            rva: m.patch_rva,
                            len: m.patch_len as u32,
                            kind: "clwb_hook".to_owned(),
                            detail: String::new(),
                            target_rva: None,
                        });
                    } else {
                        ranges.push(PatchedRange {
                            rva: site.rva,
                            len: site.len as u32,
                            kind: "clwb".to_owned(),
                            detail: String::new(),
                            target_rva: None,
                        });
                    }
                }
                _ => {
                    ranges.push(PatchedRange {
                        rva: site.rva,
                        len: site.len as u32,
                        kind: format!("{:?}", site.kind),
                        detail: String::new(),
                        target_rva: None,
                    });
                }
            }
        }
        // Independently verified TLS ranges (shifted, Strategy-A merged, and Strategy-B trampolines).
        if indep_tls.liveness_checked {
            ranges.extend(indep_tls.verified_patched_ranges);
        }
        ranges
    };

    let subrender = if let Some(sec) = nvsr {
        let bake = crate::subrender::prepare(&orig_pe, orig_data, &orig_pdata, sec.virtual_address)?;
        bake.check_conflicts(&expected_ranges, &[])?;
        bake.verify(&patched_pe, orig_data, patched_data)?;
        if let Some(p) = plan {
            anyhow::ensure!(p.subrender.as_ref() == Some(&bake.summary)
                && p.patched_ranges.iter().filter(|r| r.kind == "subrender").cloned().eq(bake.ranges()),
                "subrender map or ranges differ from plan");
            for r in p.patched_ranges.iter().filter(|r| r.kind != "subrender") {
                bake.reserve(r.rva, r.len)?;
            }
        }
        expected_ranges.extend(bake.ranges());
        Some(bake.summary)
    } else {
        None
    };

    for r in &expected_ranges {
        let base_off = orig_pe
            .rva_to_offset(r.rva)
            .with_context(|| format!("patched range RVA {:#x} unmapped", r.rva))?;
        for off in base_off..base_off + r.len as usize {
            allowed_file_offsets.insert(off);
        }
    }

    let mut header_bytes_changed = 0usize;
    let mut text_bytes_changed = 0usize;
    let mut unintended_byte_diffs = 0usize;
    let hdr_limit = orig_pe.size_of_headers as usize;

    for i in 0..orig_data.len() {
        if orig_data[i] != patched_data[i] {
            if !allowed_file_offsets.contains(&i) {
                unintended_byte_diffs += 1;
                if unintended_byte_diffs <= 10 {
                    errors.push(format!(
                        "unintended byte diff at file offset {i:#x}: orig={:#04x} patched={:#04x}",
                        orig_data[i], patched_data[i]
                    ));
                }
            } else if i < hdr_limit {
                header_bytes_changed += 1;
            } else {
                text_bytes_changed += 1;
            }
        }
    }

    let orig_sha256 = sha256_hex(orig_data);
    let patched_sha256 = sha256_hex(patched_data);
    if let Some(p) = plan
        && (!patches.entries.is_empty() || subrender.is_some() || !extras.is_empty())
        && (orig_sha256 != p.input_sha256 || patched_sha256 != p.output_sha256
            || p.output_checksum != patched_pe.checksum)
    {
        errors.push("patch plan differs from input or output PE".into());
    }
    let passed = errors.is_empty();
    Ok(VerifyReport {
        passed,
        orig_sha256,
        patched_sha256,
        checksum_valid,
        subrender,
        byte_patches_verified: patches.entries.len(),
        byte_patches_sha256: patches.sha256.clone(),
        remaining_console_insns,
        remaining_by_op,
        original_by_op,
        extra_detours_verified: extras.len(),
        extra_continuations_verified: continuations.len(),
        remaining_xbox_dll_imports,
        pure_windows_import_table,
        original_iat_rvas_total,
        original_iat_rvas_preserved,
        extra_hal_iat_slots,
        all_iat_targets_writable_or_dd_iat,
        nvid_present,
        pdata_entries_orig: orig_pdata.len(),
        pdata_entries_patched: patched_pdata.len(),
        pdata_bit_identical,
        sga_continuation_rva,
        original_entry_rva: shim.map(|_| orig_pe.entry_point_rva),
        entry_shim_rva: shim.map(|s| s.rva),
        entry_shim_tls_index0_guarded: shim.is_some_and(|s| s.tls_index0_guarded),
        reloc_dir64_orig,
        reloc_dir64_patched,
        reloc_bit_identical,
        header_bytes_changed,
        text_bytes_changed,
        unintended_byte_diffs,
        tls_index0_patched,
        tls_already_indexed_preserved,
        tls_dual_use_preserved,
        patched_tls_sites_remaining: patched_scan.tls_count,
        tls_liveness_checked: indep_tls.liveness_checked,
        tls_double_index_violations: indep_tls.double_index_violations,
        tls_unpatched_slot0_violations: indep_tls.unpatched_slot0_violations,
        tls_sites_shifted_verified: indep_tls.sites_shifted_verified,
        tls_sites_merged_verified: indep_tls.sites_merged_verified,
        tls_sites_preserved_verified: indep_tls.sites_preserved_verified,
        tls_consumer_trampolines_verified: indep_tls.consumer_trampolines_verified,
        errors,
    })
}
