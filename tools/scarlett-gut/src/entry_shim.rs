//! The opt-in entry shim runs after the Windows loader has initialized TLS.

use anyhow::{Context, Result, ensure};

use crate::pe::{IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_WRITE, Pe64};
use crate::thunks::encode_rel32_branch;

pub const EXPORT: &str = "nvi_hal_init_direct";
pub const ORIGINAL_RVA: u32 = 0x56a1ec8;
pub const HEADER_LEN: usize = 16;
pub const CODE_LEN: u32 = 28;
pub const CODE_LEN_TLS_GUARD: u32 = 37;
pub const UNWIND: [u8; 8] = [1, 4, 1, 0, 4, 0x42, 0, 0];
const MAGIC: &[u8; 8] = b"NVIENT01";
const HEADER_OFFSET: u32 = crate::sga_continuation::HEADER_LEN as u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedShim {
    pub rva: u32,
    pub tls_index0_guarded: bool,
}

pub const fn code_len(tls_index0_guarded: bool) -> u32 {
    if tls_index0_guarded {
        CODE_LEN_TLS_GUARD
    } else {
        CODE_LEN
    }
}

pub const fn tail_offset(tls_index0_guarded: bool) -> u32 {
    if tls_index0_guarded { 29 } else { 20 }
}

pub const fn trap_offset(tls_index0_guarded: bool) -> u32 {
    tail_offset(tls_index0_guarded) + 5
}

pub fn validate_tls_index_rva(pe: &Pe64, data: &[u8]) -> Result<u32> {
    let tls = pe
        .parse_tls(data)?
        .context("keep-index0 entry shim requires a PE TLS directory")?;
    let sec = pe
        .section_containing_rva(tls.index_rva)
        .context("TLS AddressOfIndex is outside mapped PE sections")?;
    ensure!(
        (sec.characteristics & IMAGE_SCN_MEM_WRITE) != 0
            && (sec.characteristics & IMAGE_SCN_MEM_EXECUTE) == 0,
        "TLS AddressOfIndex section {} must be writable and non-executable",
        sec.name
    );
    let end = tls
        .index_rva
        .checked_sub(sec.virtual_address)
        .and_then(|off| off.checked_add(4))
        .context("TLS AddressOfIndex offset overflow")?;
    ensure!(
        end <= sec.virtual_size.max(sec.size_of_raw_data),
        "TLS AddressOfIndex exceeds section {} bounds",
        sec.name
    );
    Ok(tls.index_rva)
}

fn code(rva: u32, iat: u32, tls_index_rva: Option<u32>) -> Result<Vec<u8>> {
    let mut bytes = vec![0x48, 0x83, 0xec, 0x28]; // sub rsp, 28h
    if let Some(idx_rva) = tls_index_rva {
        // Hard fail-fast guard: keep-index0 requires Windows loader to assign _tls_index == 0.
        // cmp dword ptr [rip + disp32], 0  (7 bytes, next RIP = rva + 11)
        bytes.extend_from_slice(&[0x83, 0x3d]);
        bytes.extend_from_slice(&i32::try_from(i64::from(idx_rva) - i64::from(rva + 11))?.to_le_bytes());
        bytes.push(0x00);
        // jnz fail (2 bytes, next RIP = rva + 13, fail = rva + 34 -> rel8 = +21 = 0x15)
        bytes.extend_from_slice(&[0x75, 0x15]);
    }
    bytes.extend_from_slice(&[0x31, 0xc9]); // xor ecx, ecx
    bytes.extend_from_slice(&[0xff, 0x15]); // call qword ptr [rip+disp32]
    let call_next = rva + bytes.len() as u32 + 4;
    bytes.extend_from_slice(&i32::try_from(i64::from(iat) - i64::from(call_next))?.to_le_bytes());
    bytes.extend_from_slice(&[0x85, 0xc0, 0x75, 9]); // test eax, eax; jnz fail
    bytes.extend_from_slice(&[0x48, 0x83, 0xc4, 0x28]); // add rsp, 28h
    let jmp_at = rva + bytes.len() as u32;
    bytes.extend_from_slice(&encode_rel32_branch(0xe9, jmp_at, ORIGINAL_RVA)?);
    // HAL exits on startup failure. Trap defensively if _tls_index != 0 or a mismatched HAL returns an error.
    bytes.extend_from_slice(&[0xcc, 0x0f, 0x0b]);
    debug_assert_eq!(bytes.len() as u32, code_len(tls_index_rva.is_some()));
    Ok(bytes)
}

pub fn append(nvi: &mut Vec<u8>, base: u32, iat: u32, tls_index_rva: Option<u32>) -> Result<u32> {
    nvi.resize(nvi.len().next_multiple_of(16), 0xcc);
    let rva = base + nvi.len() as u32;
    let start = HEADER_OFFSET as usize;
    let header = &mut nvi[start..start + HEADER_LEN];
    header[..8].copy_from_slice(MAGIC);
    header[8..12].copy_from_slice(&ORIGINAL_RVA.to_le_bytes());
    header[12..16].copy_from_slice(&rva.to_le_bytes());
    nvi.extend_from_slice(&code(rva, iat, tls_index_rva)?);
    Ok(rva)
}

pub fn verify(
    orig: &Pe64,
    pe: &Pe64,
    data: &[u8],
    require_tls_guard: bool,
) -> Result<Option<VerifiedShim>> {
    let imports = pe.parse_imports(data)?;
    let mut slots = imports.iter()
        .filter(|dll| dll.dll_name.eq_ignore_ascii_case(crate::stubs::HAL_DLL_NAME))
        .flat_map(|dll| &dll.symbols)
        .filter(|sym| sym.name.as_deref() == Some(EXPORT));
    let shim = pe.entry_point_rva;
    if shim == orig.entry_point_rva {
        ensure!(slots.next().is_none(), "direct HAL import without entry shim");
        return Ok(None);
    }
    let iat = slots.next().context("entry shim is missing its HAL import")?.iat_rva;
    ensure!(slots.next().is_none(), "duplicate direct HAL import");
    ensure!(orig.entry_point_rva == ORIGINAL_RVA, "unexpected original entry point");
    let text = pe.section(".text").context("missing original entry section")?;
    ensure!(text.characteristics & IMAGE_SCN_MEM_EXECUTE != 0
        && ORIGINAL_RVA.checked_sub(text.virtual_address).is_some_and(|off| off < text.virtual_size),
        "original entry must be executable");
    let nvid = pe.section(".nvid").context("missing direct HAL IAT section")?;
    ensure!(iat.is_multiple_of(8) && iat.checked_sub(nvid.virtual_address)
        .and_then(|off| off.checked_add(8)).is_some_and(|end| end <= nvid.virtual_size),
        "direct HAL slot is outside .nvid");
    let nvi = pe.section(".nvi").context("missing entry shim section")?;
    let offset = shim.checked_sub(nvi.virtual_address).context("entry shim is outside .nvi")?;
    let expected_len = code_len(require_tls_guard);
    ensure!(shim.is_multiple_of(16) && offset >= HEADER_OFFSET + HEADER_LEN as u32
        && offset.checked_add(expected_len).is_some_and(|end| end <= nvi.virtual_size.min(nvi.size_of_raw_data)),
        "invalid entry shim bounds or alignment");
    let header_at = nvi.pointer_to_raw_data as usize + HEADER_OFFSET as usize;
    let header = data.get(header_at..header_at + HEADER_LEN).context("truncated direct header")?;
    ensure!(&header[..8] == MAGIC
        && header[8..12] == ORIGINAL_RVA.to_le_bytes()
        && header[12..16] == shim.to_le_bytes(), "entry shim header differs from PE entry points");
    let tls_index_rva = if require_tls_guard {
        Some(validate_tls_index_rva(pe, data)?)
    } else {
        None
    };
    let code_at = nvi.pointer_to_raw_data as usize + offset as usize;
    ensure!(
        data.get(code_at..code_at + expected_len as usize) == Some(code(shim, iat, tls_index_rva)?.as_slice()),
        "entry shim bytes or branch targets differ"
    );
    Ok(Some(VerifiedShim {
        rva: shim,
        tls_index0_guarded: require_tls_guard,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Code, Decoder, DecoderOptions, Mnemonic, Register};

    #[derive(Debug, PartialEq, Eq)]
    enum ShimOutcome {
        JumpedToOriginal { rsp_delta: i64, hal_called: bool },
        Trapped { trap_rva: u32, rsp_delta: i64, hal_called: bool },
    }

    fn simulate_shim(
        bytes: &[u8],
        start_rva: u32,
        iat_rva: u32,
        tls_index_rva: u32,
        tls_index_value: u32,
        hal_return: u32,
    ) -> ShimOutcome {
        let mut rip = u64::from(start_rva);
        let mut rsp_delta = 0i64;
        let mut zf = false;
        let mut ecx = 0xffff_ffffu32;
        let mut eax = 0xffff_ffffu32;
        let mut hal_called = false;

        for _ in 0..32 {
            let off = usize::try_from(rip - u64::from(start_rva)).expect("rip in shim");
            let mut dec = Decoder::with_ip(64, &bytes[off..], rip, DecoderOptions::NONE);
            let ins = dec.decode();
            assert!(!ins.is_invalid(), "invalid insn at {rip:#x}");
            match ins.code() {
                Code::Sub_rm64_imm8 if ins.op0_register() == Register::RSP => {
                    rsp_delta -= ins.immediate8to64();
                    rip = ins.next_ip();
                }
                Code::Add_rm64_imm8 if ins.op0_register() == Register::RSP => {
                    rsp_delta += ins.immediate8to64();
                    rip = ins.next_ip();
                }
                Code::Cmp_rm32_imm8 => {
                    assert_eq!(ins.memory_base(), Register::RIP);
                    assert_eq!(ins.ip_rel_memory_address(), u64::from(tls_index_rva));
                    assert_eq!(ins.immediate8to32(), 0);
                    zf = tls_index_value == 0;
                    rip = ins.next_ip();
                }
                Code::Jne_rel8_64 => {
                    rip = if !zf { ins.near_branch_target() } else { ins.next_ip() };
                }
                Code::Xor_rm32_r32
                    if ins.op0_register() == Register::ECX && ins.op1_register() == Register::ECX =>
                {
                    ecx = 0;
                    rip = ins.next_ip();
                }
                Code::Call_rm64 => {
                    assert_eq!(ins.memory_base(), Register::RIP);
                    assert_eq!(ins.ip_rel_memory_address(), u64::from(iat_rva));
                    assert_eq!(ecx, 0, "nvi_hal_init_direct must be called with NULL");
                    assert_eq!(rsp_delta, -0x28, "Win64 shadow space must be allocated");
                    hal_called = true;
                    eax = hal_return;
                    rip = ins.next_ip();
                }
                Code::Test_rm32_r32
                    if ins.op0_register() == Register::EAX && ins.op1_register() == Register::EAX =>
                {
                    zf = eax == 0;
                    rip = ins.next_ip();
                }
                Code::Jmp_rel32_64 => {
                    assert_eq!(ins.near_branch_target(), u64::from(ORIGINAL_RVA));
                    return ShimOutcome::JumpedToOriginal { rsp_delta, hal_called };
                }
                Code::Int3 => {
                    // Confirm int3 is immediately followed by ud2.
                    let ud = dec.decode();
                    assert_eq!(ud.mnemonic(), Mnemonic::Ud2);
                    return ShimOutcome::Trapped {
                        trap_rva: rip as u32,
                        rsp_delta,
                        hal_called,
                    };
                }
                other => panic!("unexpected instruction {other:?} at {rip:#x}"),
            }
        }
        panic!("shim simulation did not terminate");
    }

    #[test]
    fn tls_index0_guard_passes_on_zero_and_traps_fast_on_nonzero() {
        let shim_rva = 0x0b0f_8000u32;
        let iat_rva = 0x0b0f_0008u32;
        let tls_index_rva = 0x06e0_8b2cu32;
        let bytes = code(shim_rva, iat_rva, Some(tls_index_rva)).unwrap();
        assert_eq!(bytes.len() as u32, CODE_LEN_TLS_GUARD);

        // _tls_index == 0 and HAL returns S_OK (0) -> proceeds to original entry with RSP restored.
        assert_eq!(
            simulate_shim(&bytes, shim_rva, iat_rva, tls_index_rva, 0, 0),
            ShimOutcome::JumpedToOriginal {
                rsp_delta: 0,
                hal_called: true,
            }
        );

        // _tls_index != 0 -> traps immediately before HAL init or title entry.
        for bad_idx in [1u32, 2, 7, 0x7d3e0, u32::MAX] {
            assert_eq!(
                simulate_shim(&bytes, shim_rva, iat_rva, tls_index_rva, bad_idx, 0),
                ShimOutcome::Trapped {
                    trap_rva: shim_rva + trap_offset(true),
                    rsp_delta: -0x28,
                    hal_called: false,
                },
                "non-zero _tls_index {bad_idx} must trap before HAL init"
            );
        }

        // _tls_index == 0 but HAL init fails -> still traps defensively with frame live.
        assert_eq!(
            simulate_shim(&bytes, shim_rva, iat_rva, tls_index_rva, 0, 0x8000_4005),
            ShimOutcome::Trapped {
                trap_rva: shim_rva + trap_offset(true),
                rsp_delta: -0x28,
                hal_called: true,
            }
        );
    }

    #[test]
    fn unguarded_bake_thunks_shim_matches_legacy_28b_encoding() {
        let shim_rva = 0x0b0f_8000u32;
        let iat_rva = 0x0b0f_0008u32;
        let bytes = code(shim_rva, iat_rva, None).unwrap();
        assert_eq!(bytes.len() as u32, CODE_LEN);
        assert_eq!(
            simulate_shim(&bytes, shim_rva, iat_rva, 0, 99, 0),
            ShimOutcome::JumpedToOriginal {
                rsp_delta: 0,
                hal_called: true,
            }
        );
    }
}
