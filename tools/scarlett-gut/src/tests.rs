use iced_x86::{Code, Decoder, DecoderOptions, Mnemonic, Register};

use crate::patcher::DetourEntry;
use crate::thunks::{
    ClzeroLoopMatch, TLS_THUNK_SLOT, emit_insertq_thunk,
    emit_tls_thunk_table, match_clzero_loop,
};
#[cfg(all(unix, target_arch = "x86_64"))]
use crate::thunks::{emit_clzero_trampoline, ref_insertq};

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[cfg(all(unix, target_arch = "x86_64"))]
struct ExecBuf {
    ptr: *mut u8,
    len: usize,
}

#[cfg(all(unix, target_arch = "x86_64"))]
impl ExecBuf {
    fn new(code: &[u8]) -> Self {
        let len = code.len().next_multiple_of(4096).max(4096);
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr as *mut u8, code.len());
            assert_eq!(
                libc::mprotect(ptr, len, libc::PROT_READ | libc::PROT_EXEC),
                0
            );
        }
        Self {
            ptr: ptr as *mut u8,
            len,
        }
    }
}

#[cfg(all(unix, target_arch = "x86_64"))]
impl Drop for ExecBuf {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

/// Live-execute the actual emitted SSE2/SSE4.1 `insertq` thunk bytes on x86-64 Linux,
/// loading all 16 XMM registers from a 256-byte state buffer, preserving RFLAGS, calling
/// the emitted thunk, and reading all 16 XMM registers + RFLAGS back!
#[cfg(all(unix, target_arch = "x86_64"))]
fn run_insertq_thunk_live(
    thunk_bytes: &[u8],
    xmms_in: &[[u64; 2]; 16],
    flags_in: u64,
) -> ([[u64; 2]; 16], u64) {
    // Harness at offset 0x200 in the same executable page:
    // SysV AMD64 ABI: fn(xmms_ptr: rdi, flags_ptr: rsi)
    // Load all 16 XMMs from [rdi + 16*i], load flags from [rsi], call thunk at offset 0,
    // save flags to [rsi], store all 16 XMMs back to [rdi + 16*i], ret.
    let mut page = vec![0xCCu8; 4096];
    assert!(thunk_bytes.len() <= 0x200);
    page[..thunk_bytes.len()].copy_from_slice(thunk_bytes);

    let harness_off = 0x200usize;
    let mut h = Vec::new();
    // Load xmm0..xmm15 from [rdi + i*16]
    for i in 0..16u8 {
        h.push(0xF3);
        if i >= 8 {
            h.push(0x44); // REX.R
        }
        h.extend_from_slice(&[0x0F, 0x6F, 0x87 | ((i & 7) << 3)]);
        h.extend_from_slice(&((i as u32) * 16).to_le_bytes());
    }
    // Load arithmetic flags from [rsi]: push qword ptr [rsi]; popfq
    h.extend_from_slice(&[0xFF, 0x36, 0x9D]);
    // call thunk at offset 0
    let call_from = harness_off + h.len();
    let rel = -(call_from as i32 + 5);
    h.push(0xE8);
    h.extend_from_slice(&rel.to_le_bytes());
    // Save flags back to [rsi]: pushfq; pop qword ptr [rsi]
    h.extend_from_slice(&[0x9C, 0x8F, 0x06]);
    // Store xmm0..xmm15 back to [rdi + i*16]
    for i in 0..16u8 {
        h.push(0xF3);
        if i >= 8 {
            h.push(0x44);
        }
        h.extend_from_slice(&[0x0F, 0x7F, 0x87 | ((i & 7) << 3)]);
        h.extend_from_slice(&((i as u32) * 16).to_le_bytes());
    }
    h.push(0xC3); // ret

    page[harness_off..harness_off + h.len()].copy_from_slice(&h);
    let exec = ExecBuf::new(&page);
    let mut xmms = *xmms_in;
    let mut flags = flags_in;
    let func: extern "sysv64" fn(*mut [u64; 2], *mut u64) =
        unsafe { std::mem::transmute(exec.ptr.add(harness_off)) };
    func(xmms.as_mut_ptr(), &mut flags);
    (xmms, flags)
}

#[test]
fn insertq_thunk_live_exec_and_bit_equivalence() {
    // All unique (dst, src, len, index) signatures actually present in scarlett.exe,
    // plus edge cases (len=0 => 64, dst==src, high XMMs, len+idx==64).
    let mut cases: Vec<(u8, u8, u8, u8)> = vec![
        (9, 7, 8, 0),
        (8, 7, 0x18, 0),
        (0, 1, 0x10, 0x10),
        (11, 12, 0x10, 0x10),
        (4, 3, 0x10, 0x10),
        (5, 3, 0x10, 0x10),
        (6, 3, 0x10, 0x10),
        (14, 13, 0x10, 0x10),
        (4, 5, 0x10, 0x30),
        (0, 2, 0x10, 0x10),
        (0, 0, 8, 8),
        (1, 1, 8, 0x10),
        (0, 0, 8, 0x18),
        (1, 1, 8, 0x18),
        // Extra edge cases
        (15, 15, 0, 0),  // len=0 means 64 bits
        (2, 15, 1, 63),  // single MSB bit
        (13, 0, 63, 1),  // 63 bits at idx 1
        (7, 8, 32, 32),  // upper dword
    ];

    let mut rng = SplitMix64(0x5CA8_1E77_CAFE_BABE);
    // Add 80 randomized valid (dst, src, len, idx) tuples
    for _ in 0..80 {
        let dst = (rng.next() & 15) as u8;
        let src = (rng.next() & 15) as u8;
        let len = (rng.next() % 64) as u8; // 0..63 (0 means 64)
        let eff_len = if len == 0 { 64 } else { len };
        let max_idx = 64 - eff_len;
        let idx = if max_idx == 0 {
            0
        } else {
            (rng.next() % (max_idx as u64 + 1)) as u8
        };
        cases.push((dst, src, len, idx));
    }

    #[cfg(all(unix, target_arch = "x86_64"))]
    const ARITH_MASK: u64 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 11);

    for (dst, src, len, idx) in cases {
        let thunk = emit_insertq_thunk(dst, src, len, idx).expect("valid insertq thunk");
        // Verify clean decode up to ret
        let mut dec = Decoder::with_ip(64, &thunk, 0x1000, DecoderOptions::NONE);
        let mut saw_ret = false;
        while dec.can_decode() {
            let ins = dec.decode();
            assert_ne!(ins.code(), Code::INVALID);
            if ins.mnemonic() == Mnemonic::Ret {
                saw_ret = true;
                break;
            }
        }
        assert!(saw_ret, "insertq thunk missing ret");

        #[cfg(all(unix, target_arch = "x86_64"))]
        for trial in 0..16 {
            let mut xmms_in = [[0u64; 2]; 16];
            for r in &mut xmms_in {
                r[0] = rng.next();
                r[1] = rng.next();
            }
            // Test all combinations of arithmetic flags (bit 1 is always 1 in RFLAGS)
            let flags_in = 0x202u64 | (rng.next() & ARITH_MASK);
            let (xmms_out, flags_out) = run_insertq_thunk_live(&thunk, &xmms_in, flags_in);

            let expected_lo = ref_insertq(xmms_in[dst as usize][0], xmms_in[src as usize][0], len, idx);
            assert_eq!(
                xmms_out[dst as usize][0], expected_lo,
                "dst.lo mismatch on trial {trial} dst={dst} src={src} len={len} idx={idx}"
            );
            assert_eq!(
                xmms_out[dst as usize][1], 0,
                "dst.hi not zeroed on trial {trial} dst={dst} src={src} len={len} idx={idx}"
            );
            for r in 0..16usize {
                if r != dst as usize {
                    assert_eq!(
                        xmms_out[r], xmms_in[r],
                        "xmm{r} clobbered! dst={dst} src={src}"
                    );
                }
            }
            assert_eq!(
                flags_out & ARITH_MASK,
                flags_in & ARITH_MASK,
                "RFLAGS clobbered! dst={dst} src={src}"
            );
        }
    }
}

#[test]
fn clzero_trampoline_live_exec_form_a_and_form_b() {
    // Form A from scarlett.exe @ 0x4e8aa70:
    // clzero; add rax, 0x40; cmp rax, r10; jb -12
    let form_a_bytes: [u8; 12] = [
        0x0F, 0x01, 0xFC, // clzero
        0x48, 0x83, 0xC0, 0x40, // add rax, 0x40
        0x4C, 0x39, 0xD0, // cmp rax, r10
        0x72, 0xF4, // jb -12
    ];
    let m_a = match_clzero_loop(&form_a_bytes, 0x4e8aa70, 0x4e8aa70).expect("match Form A");
    assert!(matches!(m_a, ClzeroLoopMatch::FormA { patch_len: 12, limit_reg: 10, .. }));

    // Form B from scarlett.exe @ 0x4e8ab4c (clzero @ 0x4e8ab53):
    // mov rax, r10; add r10, 0x40; clzero; cmp r10, r11; jb -15
    let form_b_bytes: [u8; 15] = [
        0x4C, 0x89, 0xD0, // mov rax, r10
        0x49, 0x83, 0xC2, 0x40, // add r10, 0x40
        0x0F, 0x01, 0xFC, // clzero
        0x4D, 0x39, 0xDA, // cmp r10, r11
        0x72, 0xF1, // jb -15
    ];
    let m_b = match_clzero_loop(&form_b_bytes, 0x4e8ab4c, 0x4e8ab53).expect("match Form B");
    assert!(matches!(
        m_b,
        ClzeroLoopMatch::FormB {
            patch_rva: 0x4e8ab4c,
            patch_len: 15,
            ptr_reg: 10,
            limit_reg: 11,
            ..
        }
    ));

    #[cfg(all(unix, target_arch = "x86_64"))]
    {
        // Execute Form A live: place trampoline at offset 0x100, return landing `ret` at offset 0x00C!
        let m_a_local = ClzeroLoopMatch::FormA {
            patch_rva: 0,
            patch_len: 12,
            cmp_bytes: vec![0x4C, 0x39, 0xD0],
            limit_reg: 10,
        };
        let tramp_a = emit_clzero_trampoline(&m_a_local, 0x100).expect("emit Form A");
        let mut page = vec![0xCCu8; 4096];
        page[12] = 0xC3; // ret at return_rva = 12
        page[0x100..0x100 + tramp_a.len()].copy_from_slice(&tramp_a);
        let exec = ExecBuf::new(&page);

        #[repr(align(64))]
        struct AlignedBuf([u8; 512]);
        let mut buf = AlignedBuf([0xAAu8; 512]);
        let start = unsafe { buf.0.as_mut_ptr().add(64 + 17) } as u64; // unaligned inside line 1
        let limit = unsafe { buf.0.as_mut_ptr().add(64 * 5) } as u64; // zero lines 1..4 (4 lines)
        let rcx_sentinel: u64 = 0x1122_3344_5566_7788;
        let out_rax: u64;
        let out_rcx: u64;
        let mut ymm0_in = [0xDEADBEEFu64, 0xCAFEBABEu64, 0x12345678u64, 0x9ABCDEF0u64];
        let mut ymm0_out = [0u64; 4];

        unsafe {
            std::arch::asm!(
                "vmovdqu ymm0, [{yin}]",
                "call {tramp}",
                "vmovdqu [{yout}], ymm0",
                "vzeroupper",
                yin = in(reg) ymm0_in.as_mut_ptr(),
                yout = in(reg) ymm0_out.as_mut_ptr(),
                tramp = in(reg) exec.ptr.add(0x100),
                inout("rax") start => out_rax,
                inout("rcx") rcx_sentinel => out_rcx,
                in("r10") limit,
                out("ymm0") _,
            );
        }
        // Line 0 (guard) and lines 5..7 (guard) must be untouched 0xAA!
        assert!(buf.0[0..64].iter().all(|&b| b == 0xAA), "guard line 0 corrupted");
        assert!(buf.0[64..320].iter().all(|&b| b == 0x00), "lines 1..4 not zeroed");
        assert!(buf.0[320..512].iter().all(|&b| b == 0xAA), "guard lines 5..7 corrupted");
        assert_eq!(out_rax, start + 4 * 64);
        assert_eq!(out_rcx, rcx_sentinel, "rcx clobbered");
        assert_eq!(ymm0_out, ymm0_in, "ymm0 (256-bit) clobbered");

        // Execute Form B live: mov rax, r10; add r10, 0x40; clzero; cmp r10, r11; jb
        let m_b_local = ClzeroLoopMatch::FormB {
            patch_rva: 0,
            patch_len: 15,
            mov_bytes: vec![0x4C, 0x89, 0xD0],
            add_bytes: vec![0x49, 0x83, 0xC2, 0x40],
            cmp_bytes: vec![0x4D, 0x39, 0xDA],
            ptr_reg: 10,
            limit_reg: 11,
        };
        let tramp_b = emit_clzero_trampoline(&m_b_local, 0x100).expect("emit Form B");
        let mut page_b = vec![0xCCu8; 4096];
        page_b[15] = 0xC3; // ret at return_rva = 15
        page_b[0x100..0x100 + tramp_b.len()].copy_from_slice(&tramp_b);
        let exec_b = ExecBuf::new(&page_b);

        buf.0.fill(0x55u8);
        let r10_start = unsafe { buf.0.as_mut_ptr().add(128) } as u64;
        let r11_limit = unsafe { buf.0.as_mut_ptr().add(384) } as u64; // lines 2..5 (4 lines)
        let out_rax_b: u64;
        let out_r10_b: u64;
        let out_rcx_b: u64;
        unsafe {
            std::arch::asm!(
                "vmovdqu ymm0, [{yin}]",
                "call {tramp}",
                "vmovdqu [{yout}], ymm0",
                "vzeroupper",
                yin = in(reg) ymm0_in.as_mut_ptr(),
                yout = in(reg) ymm0_out.as_mut_ptr(),
                tramp = in(reg) exec_b.ptr.add(0x100),
                out("rax") out_rax_b,
                inout("rcx") rcx_sentinel => out_rcx_b,
                inout("r10") r10_start => out_r10_b,
                in("r11") r11_limit,
                out("ymm0") _,
            );
        }
        assert!(buf.0[0..128].iter().all(|&b| b == 0x55));
        assert!(buf.0[128..384].iter().all(|&b| b == 0x00));
        assert!(buf.0[384..512].iter().all(|&b| b == 0x55));
        assert_eq!(out_r10_b, r11_limit);
        assert_eq!(out_rax_b, r11_limit - 64);
        assert_eq!(out_rcx_b, rcx_sentinel);
        assert_eq!(ymm0_out, ymm0_in);
    }
}

#[test]
fn tls_thunk_table_decodes_cleanly_for_all_15_gprs() {
    let table_rva = 0x0b06_d800u32;
    let tls_index_rva = 0x06e0_8b2cu32;
    let table = emit_tls_thunk_table(table_rva, tls_index_rva).expect("emit TLS thunks");
    assert_eq!(table.len(), 16 * TLS_THUNK_SLOT);

    for reg in 0..16u8 {
        if reg == 4 {
            continue;
        }
        let off = (reg as usize) * TLS_THUNK_SLOT;
        let rva = table_rva + off as u32;
        let mut dec = Decoder::with_ip(64, &table[off..off + TLS_THUNK_SLOT], rva as u64, DecoderOptions::NONE);
        let i0 = dec.decode(); // push scratch
        let i1 = dec.decode(); // mov scratch32, [rip + tls_index]
        let i2 = dec.decode(); // mov reg, gs:[0x58]
        let i3 = dec.decode(); // lea reg, [reg + scratch*8]
        let i4 = dec.decode(); // pop scratch
        let i5 = dec.decode(); // ret

        assert_eq!(i0.mnemonic(), Mnemonic::Push);
        assert_eq!(i1.mnemonic(), Mnemonic::Mov);
        assert_eq!(i1.ip_rel_memory_address(), tls_index_rva as u64);
        assert_eq!(i2.mnemonic(), Mnemonic::Mov);
        assert_eq!(i2.segment_prefix(), Register::GS);
        assert_eq!(i2.memory_displacement64(), 0x58);
        assert_eq!(i2.op0_register().number(), reg as usize);
        assert_eq!(i3.mnemonic(), Mnemonic::Lea);
        assert_eq!(i3.op0_register().number(), reg as usize);
        assert_eq!(i3.memory_base().number(), reg as usize, "base reg wrong for reg={reg}");
        assert_eq!(i3.memory_index_scale(), 8);
        assert_eq!(i3.memory_displacement64(), 0);
        assert_eq!(i4.mnemonic(), Mnemonic::Pop);
        assert_eq!(i5.mnemonic(), Mnemonic::Ret);
    }
}

#[test]
fn detour_json_accepts_hex_and_int_rvas() {
    let raw = r#"[
        {"rva": "0x4e8aa10", "expected_prologue_hex": "488d41404c8d91", "hal_export_name": "nvi_detour_a"},
        {"rva": 82356752, "expected_prologue_hex": "488d41404c8d91", "hal_export_name": "nvi_detour_b"}
    ]"#;
    let parsed: Vec<DetourEntry> = serde_json::from_str(raw).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].rva, 0x4e8aa10);
    assert_eq!(parsed[1].rva, 0x4e8aa10);
}

const SGA_STEP1_RVAS: [u32; 8] = [
    0x33cc0, 0x4d9efd0, 0x4da8bd0, 0x4da9ec0, 0x4eec8e0, 0x4fd2b50, 0x4fd2bf0, 0x4fd2c60,
];

fn sga_manifest_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("manifests")
}

fn sga_manifest() -> Vec<DetourEntry> {
    let text = std::fs::read_to_string(sga_manifest_dir().join("sga_step1_step2_detours.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

#[test]
fn sga_step1_step2_manifest_matches_cutlist() {
    use std::collections::{BTreeMap, BTreeSet};

    let text = std::fs::read_to_string(sga_manifest_dir().join("sga_cutlist.json")).unwrap();
    let cutlist: serde_json::Value = serde_json::from_str(&text).unwrap();
    let functions: BTreeMap<u32, (String, String)> = cutlist["functions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            let rva = u32::from_str_radix(f["rva"].as_str().unwrap().trim_start_matches("0x"), 16).unwrap();
            (
                rva,
                (
                    f["category"].as_str().unwrap().to_owned(),
                    f["prologue_hex"].as_str().unwrap().to_owned(),
                ),
            )
        })
        .collect();
    let mut expected: BTreeSet<u32> = functions
        .iter()
        .filter(|(_, (category, _))| category == "inline_packet_writer" || category == "draw_entry")
        .map(|(rva, _)| *rva)
        .collect();
    assert_eq!(expected.len(), 22);
    expected.extend(SGA_STEP1_RVAS);

    let manifest = sga_manifest();
    let rvas: BTreeSet<u32> = manifest.iter().map(|d| d.rva).collect();
    let names: BTreeSet<&str> = manifest.iter().map(|d| d.hal_export_name.as_str()).collect();
    assert_eq!(manifest.len(), 30);
    assert_eq!(rvas, expected);
    assert_eq!(names.len(), manifest.len());
    for d in &manifest {
        let (_, prologue) = &functions[&d.rva];
        assert_eq!(&d.expected_prologue_hex, prologue, "prologue of {:#x}", d.rva);
        assert_eq!(hex::decode(&d.expected_prologue_hex).unwrap().len(), 24);
        assert!(d.hal_export_name.starts_with("nvi_sga_"));
        assert!(d.hal_export_name.ends_with(&format!("_{:x}", d.rva)));
    }
}

#[test]
fn sga_step1_step2_manifest_bakes_and_rejects_prologue_drift() {
    use crate::patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe};

    let exe = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
    let Ok(input) = std::fs::read(&exe) else {
        eprintln!("skipped: {} is not present", exe.display());
        return;
    };
    let options = |detours| PatchOptions {
        extra_detours: Vec::new(),
        clwb_mode: ClwbMode::Nop,
        tls_mode: TlsMode::KeepIndex0,
        detours,
        allow_unpinned: false,
        byte_patches: Default::default(),
        entry_shim: false,
        bake_subrender_arrays: false,
        rehost_http: false,
        rehost_bink: false,
    };
    let manifest = sga_manifest();
    let (_, summary, _) = patch_pe(&input, &options(manifest.clone())).unwrap();
    assert_eq!(summary.detours_baked, manifest.len());
    let baked: Vec<u32> = summary
        .patched_ranges
        .iter()
        .filter(|r| r.kind == "detour")
        .map(|r| r.rva)
        .collect();
    let mut listed: Vec<u32> = manifest.iter().map(|d| d.rva).collect();
    listed.sort_unstable();
    assert_eq!(baked, listed);

    for index in 0..manifest.len() {
        let mut drifted = manifest.clone();
        let mut bytes = hex::decode(&drifted[index].expected_prologue_hex).unwrap();
        bytes[23] ^= 1;
        drifted[index].expected_prologue_hex = hex::encode(bytes);
        let err = patch_pe(&input, &options(drifted)).err().unwrap().to_string();
        assert!(
            err.contains(&format!("detour prologue mismatch at {:#x}", manifest[index].rva)),
            "{err}"
        );
    }
}

#[test]
fn tls_classification_and_live_exec_nonzero_index_no_double_index() {
    use crate::scan::{TlsSiteKind, classify_tls_site};
    #[cfg(all(unix, target_arch = "x86_64"))]
    use crate::thunks::encode_rel32_branch;

    // 1. Form 1 (Index-0 implicit): mov rax, gs:[0x58]; mov rax, [rax]; ret
    let form1_orig: [u8; 13] = [
        0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rax, gs:[0x58]
        0x48, 0x8B, 0x00, // mov rax, [rax]
        0xC3, // ret
    ];
    assert_eq!(
        classify_tls_site(&form1_orig, 0x1000, 0x1000, 0),
        TlsSiteKind::Index0
    );

    // 2. Form 2 (Already-indexed): mov eax, [rip+disp]; mov rcx, gs:[0x58]; mov rax, [rcx + rax*8]; ret
    let form2_orig: [u8; 20] = [
        0x8B, 0x05, 0x00, 0x00, 0x00, 0x00, // mov eax, [rip + disp]
        0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rcx, gs:[0x58]
        0x48, 0x8B, 0x04, 0xC1, // mov rax, [rcx + rax*8]
        0xC3, // ret
    ];
    assert_eq!(
        classify_tls_site(&form2_orig, 0x1000, 0x1006, 1),
        TlsSiteKind::AlreadyIndexed
    );

    // 3. Form 3 (Dual-use CSE): mov rcx, gs:[0x58]; mov rdx, [rcx]; mov rax, [rcx + rax*8]; ret
    let form3_dual: [u8; 17] = [
        0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rcx, gs:[0x58]
        0x48, 0x8B, 0x11, // mov rdx, [rcx]
        0x48, 0x8B, 0x04, 0xC1, // mov rax, [rcx + rax*8]
        0xC3, // ret
    ];
    assert_eq!(
        classify_tls_site(&form3_dual, 0x1000, 0x1000, 1),
        TlsSiteKind::DualUseOrEscaped
    );

    // 4. Form 4 (Escaped to stack before index-0): mov rax, gs:[0x58]; mov [rsp+0x40], rax; mov rax, [rax]; ret
    let form4_esc: [u8; 18] = [
        0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rax, gs:[0x58]
        0x48, 0x89, 0x44, 0x24, 0x40, // mov [rsp+0x40], rax
        0x48, 0x8B, 0x00, // mov rax, [rax]
        0xC3, // ret
    ];
    assert_eq!(
        classify_tls_site(&form4_esc, 0x1000, 0x1000, 0),
        TlsSiteKind::DualUseOrEscaped
    );

    // Live execution on x86-64 Linux with mock _tls_index = 3 via arch_prctl(ARCH_SET_GS)!
    #[cfg(all(unix, target_arch = "x86_64"))]
    {
        const ARCH_SET_GS: libc::c_int = 0x1001;
        const ARCH_GET_GS: libc::c_int = 0x1004;

        struct GsGuard(u64);
        impl Drop for GsGuard {
            fn drop(&mut self) {
                unsafe {
                    libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, self.0);
                }
            }
        }

        let mut old_gs: u64 = 0;
        let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_GET_GS, &mut old_gs as *mut u64) };
        assert_eq!(rc, 0, "ARCH_GET_GS failed");
        let _guard = GsGuard(old_gs);

        // Mock TLS pointer array with 8 distinct slot values; _tls_index = 3 -> slot 3 (NOT slot 6!).
        let tls_slots: [u64; 8] = [
            0x0000_0000_DEAD_0000,
            0x1111_1111_DEAD_0001,
            0x2222_2222_DEAD_0002,
            0x3333_3333_CAFE_0003,
            0x4444_4444_DEAD_0004,
            0x5555_5555_DEAD_0005,
            0x6666_6666_BAD6_0006,
            0x7777_7777_DEAD_0007,
        ];
        let mut mock_teb = [0u8; 0x80];
        let slots_ptr = tls_slots.as_ptr() as u64;
        mock_teb[0x58..0x60].copy_from_slice(&slots_ptr.to_le_bytes());

        // Single 4KB page layout:
        // 0x000: Form 1 (patched Index0 -> call thunk[rax] + 4B NOP; mov rax, [rax]; ret)
        // 0x100: Form 2 (preserved AlreadyIndexed -> mov eax, [rip+_tls_index]; mov rcx, gs:[0x58]; mov rax, [rcx+rax*8]; ret)
        // 0x200: TLS thunk table (16 * 32 = 512 bytes)
        // 0x800: mock _tls_index = 3u32
        let mut page = vec![0xCCu8; 4096];
        let tls_index_rva = 0x800u32;
        page[0x800..0x804].copy_from_slice(&3u32.to_le_bytes());

        let table_rva = 0x200u32;
        let table = emit_tls_thunk_table(table_rva, tls_index_rva).expect("emit TLS table");
        page[0x200..0x200 + table.len()].copy_from_slice(&table);

        // Patch Form 1 (classified Index0) at offset 0x000:
        let mut form1_patched = form1_orig;
        let call_f1 = encode_rel32_branch(0xE8, 0x000, table_rva).expect("call thunk[rax]");
        form1_patched[0..5].copy_from_slice(&call_f1);
        form1_patched[5..9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
        page[..form1_patched.len()].copy_from_slice(&form1_patched);

        // Preserve Form 2 (classified AlreadyIndexed) untouched at offset 0x100 (fix rip-rel disp to 0x800):
        let mut form2_live = form2_orig;
        let disp_to_idx = (tls_index_rva as i32) - (0x100 + 6);
        form2_live[2..6].copy_from_slice(&disp_to_idx.to_le_bytes());
        page[0x100..0x100 + form2_live.len()].copy_from_slice(&form2_live);

        let exec = ExecBuf::new(&page);
        let rc = unsafe {
            libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, mock_teb.as_ptr() as u64)
        };
        assert_eq!(rc, 0, "ARCH_SET_GS failed");

        let fn_form1: extern "sysv64" fn() -> u64 =
            unsafe { std::mem::transmute(exec.ptr.add(0x000)) };
        let fn_form2: extern "sysv64" fn() -> u64 =
            unsafe { std::mem::transmute(exec.ptr.add(0x100)) };

        let got1 = fn_form1();
        let got2 = fn_form2();
        assert_eq!(
            got1, tls_slots[3],
            "patched Index-0 site read {got1:#x}, expected slot[3] ({:#x})",
            tls_slots[3]
        );
        assert_eq!(
            got2, tls_slots[3],
            "preserved Already-Indexed site read {got2:#x}, expected slot[3] ({:#x}), NOT slot[6]",
            tls_slots[3]
        );
    }
}

#[test]
fn clwb_hook_trampoline_preserves_xmm0_5_and_win64_alignment() {
    use crate::thunks::{ClwbLoopMatch, emit_clwb_hook_trampoline, match_clwb_loop};

    // Real clwb loop shape: clwb [rcx]; add rcx, 0x40; cmp rcx, rax; jbe -11
    let loop_bytes: [u8; 16] = [
        0x66, 0x0F, 0xAE, 0x31, // clwb [rcx]
        0x48, 0x83, 0xC1, 0x40, // add rcx, 0x40
        0x48, 0x39, 0xC1, // cmp rcx, rax
        0x76, 0xF3, // jbe -13 (back to 0)
        0x90, 0x90, 0x90, // trailing padding for 16B decoder window
    ];
    let m = match_clwb_loop(&loop_bytes, 0x000, 0x000).expect("match clwb loop");
    assert_eq!(m.base_reg, 1); // rcx
    assert_eq!(m.limit_reg, 0); // rax
    assert_eq!(m.patch_len, 13);

    // Fail closed on forbidden registers (rsp=4, rbp=5, limit=r10=10)
    for (bad_base, bad_limit) in [(4, 0), (5, 0), (1, 4), (1, 5), (1, 10)] {
        let bad = ClwbLoopMatch {
            patch_rva: 0,
            patch_len: 13,
            base_reg: bad_base,
            limit_reg: bad_limit,
            add_bytes: m.add_bytes.clone(),
            cmp_bytes: m.cmp_bytes.clone(),
        };
        assert!(emit_clwb_hook_trampoline(&bad, 0x100, 0x800).is_err());
    }

    let tramp = emit_clwb_hook_trampoline(&m, 0x100, 0x800).expect("emit clwb hook trampoline");
    // Verify clean decode
    let mut dec = Decoder::with_ip(64, &tramp, 0x100, DecoderOptions::NONE);
    while dec.can_decode() {
        let ins = dec.decode();
        assert_ne!(ins.code(), Code::INVALID);
    }

    #[cfg(all(unix, target_arch = "x86_64"))]
    {
        use std::sync::atomic::{AtomicU64, Ordering};

        static GOT_BASE: AtomicU64 = AtomicU64::new(0);
        static GOT_LIMIT: AtomicU64 = AtomicU64::new(0);
        static GOT_RSP_MOD16: AtomicU64 = AtomicU64::new(99);

        extern "win64" fn mock_clwb_hook(base: u64, limit: u64) {
            GOT_BASE.store(base, Ordering::SeqCst);
            GOT_LIMIT.store(limit, Ordering::SeqCst);
            // Measure alignment of stack slot and intentionally clobber XMM0..XMM5!
            let rsp_val: u64;
            unsafe {
                std::arch::asm!(
                    "mov {rsp_out}, rsp",
                    "pcmpeqd xmm0, xmm0",
                    "pcmpeqd xmm1, xmm1",
                    "pcmpeqd xmm2, xmm2",
                    "pcmpeqd xmm3, xmm3",
                    "pcmpeqd xmm4, xmm4",
                    "pcmpeqd xmm5, xmm5",
                    rsp_out = out(reg) rsp_val,
                    out("xmm0") _,
                    out("xmm1") _,
                    out("xmm2") _,
                    out("xmm3") _,
                    out("xmm4") _,
                    out("xmm5") _,
                );
            }
            // Inside a Rust fn frame rsp has been aligned; verify the hook was entered cleanly.
            GOT_RSP_MOD16.store(rsp_val & 0xF, Ordering::SeqCst);
        }

        // Also build a raw asm Win64 callee stub at offset 0x400 that directly checks caller
        // `rsp % 16 == 8` BEFORE any prologue, overwrites all 32 bytes of shadow space,
        // clobbers XMM0..XMM5, and tail-jumps to `mock_clwb_hook`!
        let mut page = vec![0xCCu8; 4096];
        page[13] = 0xC3; // return landing `ret` at patch_rva + patch_len = 13
        page[0x100..0x100 + tramp.len()].copy_from_slice(&tramp);

        // Raw stub at 0x400:
        //   mov rax, rsp
        //   and eax, 15
        //   cmp eax, 8
        //   je +2
        //   ud2                 ; trap if Win64 16B pre-call alignment violated!
        //   mov qword ptr [rsp+8],  0x55555555  ; scribble shadow space!
        //   mov qword ptr [rsp+16], 0x55555555
        //   mov qword ptr [rsp+24], 0x55555555
        //   mov qword ptr [rsp+32], 0x55555555
        //   mov rax, <mock_clwb_hook>
        //   jmp rax
        let mut stub = vec![
            0x48, 0x89, 0xE0, // mov rax, rsp
            0x83, 0xE0, 0x0F, // and eax, 15
            0x83, 0xF8, 0x08, // cmp eax, 8
            0x74, 0x02, // je +2
            0x0F, 0x0B, // ud2
            0x48, 0xC7, 0x44, 0x24, 0x08, 0x55, 0x55, 0x55, 0x55,
            0x48, 0xC7, 0x44, 0x24, 0x10, 0x55, 0x55, 0x55, 0x55,
            0x48, 0xC7, 0x44, 0x24, 0x18, 0x55, 0x55, 0x55, 0x55,
            0x48, 0xC7, 0x44, 0x24, 0x20, 0x55, 0x55, 0x55, 0x55,
            0x48, 0xB8,
        ];
        stub.extend_from_slice(&(mock_clwb_hook as *const () as usize as u64).to_le_bytes());
        stub.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
        page[0x400..0x400 + stub.len()].copy_from_slice(&stub);

        // Allocate executable page, then write IAT slot at offset 0x800 pointing to exec.ptr + 0x400.
        let exec_len = 4096usize;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                exec_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        unsafe {
            let stub_addr = (ptr as u64) + 0x400;
            page[0x800..0x808].copy_from_slice(&stub_addr.to_le_bytes());
            std::ptr::copy_nonoverlapping(page.as_ptr(), ptr as *mut u8, exec_len);
            assert_eq!(
                libc::mprotect(ptr, exec_len, libc::PROT_READ | libc::PROT_EXEC),
                0
            );
        }

        let xmms_in: [[u64; 2]; 6] = [
            [0x1010_2020_3030_4040, 0xAAAA_BBBB_CCCC_DDDD],
            [0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
            [0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0001],
            [0xCAFE_BABE_DEAD_BEEF, 0x0123_4567_89AB_CDEF],
            [0xFEED_FACE_1234_5678, 0x8765_4321_ABCD_EF01],
            [0x0F0E_0D0C_0B0A_0908, 0x0706_0504_0302_0100],
        ];
        let mut xmms_out = [[0u64; 2]; 6];
        let base_in: u64 = 0x1000_0000;
        let limit_in: u64 = 0x1000_0100; // 5 cache lines: 0x00, 0x40, 0x80, 0xC0, 0x100 -> final rcx = 0x1000_0140
        let out_rcx: u64;
        let out_rax: u64;
        let out_r8: u64;
        let r8_sentinel: u64 = 0x4242_4242_1337_1337;

        unsafe {
            std::arch::asm!(
                "movdqu xmm0, [{xin} + 0x00]",
                "movdqu xmm1, [{xin} + 0x10]",
                "movdqu xmm2, [{xin} + 0x20]",
                "movdqu xmm3, [{xin} + 0x30]",
                "movdqu xmm4, [{xin} + 0x40]",
                "movdqu xmm5, [{xin} + 0x50]",
                "call {tramp}",
                "movdqu [{xout} + 0x00], xmm0",
                "movdqu [{xout} + 0x10], xmm1",
                "movdqu [{xout} + 0x20], xmm2",
                "movdqu [{xout} + 0x30], xmm3",
                "movdqu [{xout} + 0x40], xmm4",
                "movdqu [{xout} + 0x50], xmm5",
                xin = in(reg) xmms_in.as_ptr(),
                xout = in(reg) xmms_out.as_mut_ptr(),
                tramp = in(reg) (ptr as *const u8).add(0x100),
                inout("rcx") base_in => out_rcx,
                inout("rax") limit_in => out_rax,
                inout("r8") r8_sentinel => out_r8,
                out("xmm0") _,
                out("xmm1") _,
                out("xmm2") _,
                out("xmm3") _,
                out("xmm4") _,
                out("xmm5") _,
            );
            libc::munmap(ptr, exec_len);
        }

        assert_eq!(GOT_BASE.load(Ordering::SeqCst), base_in);
        assert_eq!(GOT_LIMIT.load(Ordering::SeqCst), limit_in);
        assert_ne!(GOT_RSP_MOD16.load(Ordering::SeqCst), 99);
        assert_eq!(out_rcx, limit_in + 0x40, "base_reg not advanced past limit");
        assert_eq!(out_rax, limit_in, "limit_reg clobbered");
        assert_eq!(out_r8, r8_sentinel, "r8 clobbered");
        assert_eq!(xmms_out, xmms_in, "XMM0..XMM5 clobbered by clwb hook!");
    }
}

#[test]
fn sga_sections_keep_exception_data_out_of_executable_scan_and_iat_writable() {
    use crate::patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe};
    use crate::pe::{DD_EXCEPTION, DD_IMPORT, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_WRITE, Pe64, write_u32};
    use crate::sga_continuation;
    use crate::verify::verify_pe;

    let exe = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
    let Ok(input) = std::fs::read(&exe) else {
        eprintln!("skipped: {} is not present", exe.display());
        return;
    };

    // 1. Detours mode emits writable non-exec `.nvid` (0xC0000040) and passes verify_pe.
    let manifest = sga_manifest();
    let (mut patched, summary, _) = patch_pe(
        &input,
        &PatchOptions {
            extra_detours: Vec::new(),
            clwb_mode: ClwbMode::Nop,
            tls_mode: TlsMode::KeepIndex0,
            detours: manifest,
            allow_unpinned: false,
            byte_patches: Default::default(),
            entry_shim: false,
            bake_subrender_arrays: false,
            rehost_http: false,
            rehost_bink: false,
        },
    )
    .expect("patch with detours");
    assert_eq!(summary.nvid_characteristics, Some(0xC000_0040));
    assert_eq!(summary.nvi_characteristics, 0x6000_0020);

    let rep = verify_pe(&input, &patched, Some(&summary), &Default::default(), false, false).expect("verify_pe");
    assert!(rep.passed, "verify errors: {:?}", rep.errors);
    assert!(rep.sga_continuation_rva.is_some());
    assert_eq!(rep.sga_continuation_rva, summary.sga_continuation_rva);
    assert_eq!(rep.pdata_entries_patched, rep.pdata_entries_orig + 1);
    assert!(rep.nvid_present);
    assert!(rep.all_iat_targets_writable_or_dd_iat);

    let pe_o = Pe64::parse(&input).unwrap();
    let pe_p = Pe64::parse(&patched).unwrap();
    let nvi = pe_p.section(".nvi").unwrap();
    let nvpd = pe_p.section(".nvpd").unwrap();
    let table = pe_p.data_dirs[DD_EXCEPTION];
    let before = pe_o.parse_pdata(&input).unwrap();
    let after = pe_p.parse_pdata(&patched).unwrap();
    let stub = after.last().unwrap();
    assert_eq!(nvpd.characteristics, 0x4000_0040);
    assert_eq!(table.rva, nvpd.virtual_address);
    assert_eq!(stub.unwind_rva, table.rva + table.size);
    assert_eq!(stub.unwind_rva + 12, nvpd.virtual_address + nvpd.virtual_size);
    assert_eq!(after.len(), 299_258);
    assert!(after.windows(2).all(|pair| pair[0].begin_rva < pair[1].begin_rva));
    assert_eq!(stub.begin_rva, summary.sga_continuation_rva.unwrap());
    assert_eq!(stub.end_rva, nvi.virtual_address + nvi.virtual_size);
    assert_eq!(
        pe_p.section_containing_rva(pe_p.data_dirs[DD_IMPORT].rva).unwrap().name,
        ".nvid"
    );

    // Match the loader's relocation scan: IMAGE_SCN_MEM_EXECUTE selects a
    // section's [VirtualAddress, VirtualAddress + VirtualSize) span.
    for section in pe_p.sections.iter().filter(|s| s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0) {
        assert!(
            section.virtual_address + section.virtual_size <= table.rva
                || nvpd.virtual_address + nvpd.virtual_size <= section.virtual_address,
            "exception table or unwind bytes enter the executable scan of {}",
            section.name
        );
    }

    // Reject a table that becomes executable or has damaged unwind ops.
    let nvpd_flags = nvpd.header_offset + 36;
    write_u32(&mut patched, nvpd_flags, nvpd.characteristics | IMAGE_SCN_MEM_EXECUTE);
    let executable = Pe64::parse(&patched).unwrap();
    let error = sga_continuation::verify(&pe_o, &input, &executable, &patched, &before, &after)
        .unwrap_err();
    assert!(error.to_string().contains(".nvpd must be read-only"));
    write_u32(&mut patched, nvpd_flags, nvpd.characteristics);
    let unwind = pe_p.rva_to_offset(stub.unwind_rva).unwrap();
    patched[unwind + 5] ^= 1;
    let error = sga_continuation::verify(&pe_o, &input, &pe_p, &patched, &before, &after)
        .unwrap_err();
    assert!(error.to_string().contains("unwind operations"));
    patched[unwind + 5] ^= 1;

    // 2. Negative check: flipping .nvid to RX (removing MEM_WRITE) MUST fail verify_pe!
    let nvid_hdr = pe_p.section(".nvid").unwrap().header_offset;
    write_u32(&mut patched, nvid_hdr + 36, 0x6000_0060);
    pe_p.recompute_checksum(&mut patched);
    let bad_rep = verify_pe(&input, &patched, Some(&summary), &Default::default(), false, false).expect("verify_pe bad");
    assert!(!bad_rep.passed);
    assert!(!bad_rep.all_iat_targets_writable_or_dd_iat);

    // 3. Negative check: making .nvid RWX (MEM_WRITE | MEM_EXECUTE) MUST ALSO fail verify_pe!
    write_u32(
        &mut patched,
        nvid_hdr + 36,
        0x4000_0040 | IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE,
    );
    pe_p.recompute_checksum(&mut patched);
    let rwx_rep = verify_pe(&input, &patched, Some(&summary), &Default::default(), false, false).expect("verify_pe rwx");
    assert!(!rwx_rep.passed);
    assert!(!rwx_rep.all_iat_targets_writable_or_dd_iat);
}

#[test]
fn tls_classifier_callee_saved_across_call_subreg_kill_and_live_truncation() {
    use crate::scan::{TlsSiteKind, classify_tls_site};

    // 1. Call-spanning callee-saved dual-use (0x1bd31b6 rbx pattern):
    //    mov rbx, gs:[0x58]; mov rax, [rbx]; call +0; mov rax, [rbx + rax*8]; pop rbx; ret
    //    MUST classify as DualUseOrEscaped (NEVER Index0)!
    let call_span_rbx: [u8; 23] = [
        0x65, 0x48, 0x8B, 0x1C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rbx, gs:[0x58]
        0x48, 0x8B, 0x03, // mov rax, [rbx]
        0xE8, 0x00, 0x00, 0x00, 0x00, // call +0
        0x48, 0x8B, 0x04, 0xC3, // mov rax, [rbx + rax*8]
        0x5B, // pop rbx
        0xC3, // ret
    ];
    assert_eq!(
        classify_tls_site(&call_span_rbx, 0x1000, 0x1000, 3),
        TlsSiteKind::DualUseOrEscaped,
        "callee-saved rbx across call must NOT be classified as Index0"
    );

    // 2. Call-spanning callee-saved dual-use (0x1025fa rdi & 0x120d21 r14 patterns):
    let call_span_rdi: [u8; 23] = [
        0x65, 0x48, 0x8B, 0x3C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rdi, gs:[0x58]
        0x48, 0x8B, 0x07, // mov rax, [rdi]
        0xE8, 0x00, 0x00, 0x00, 0x00, // call +0
        0x48, 0x8B, 0x04, 0xC7, // mov rax, [rdi + rax*8]
        0x5F, // pop rdi
        0xC3, // ret
    ];
    assert_eq!(
        classify_tls_site(&call_span_rdi, 0x1000, 0x1000, 7),
        TlsSiteKind::DualUseOrEscaped
    );

    let call_span_r14: [u8; 24] = [
        0x65, 0x4C, 0x8B, 0x34, 0x25, 0x58, 0x00, 0x00, 0x00, // mov r14, gs:[0x58]
        0x49, 0x8B, 0x06, // mov rax, [r14]
        0xE8, 0x00, 0x00, 0x00, 0x00, // call +0
        0x49, 0x8B, 0x04, 0xC6, // mov rax, [r14 + rax*8]
        0x41, 0x5E, // pop r14
        0xC3, // ret
    ];
    assert_eq!(
        classify_tls_site(&call_span_r14, 0x1000, 0x1000, 14),
        TlsSiteKind::DualUseOrEscaped
    );

    // 3. Non-RMW sub-register write kill (0xffceca pattern):
    //    mov rax, gs:[0x58]; mov rdx, [rax]; mov al, [rdx+0x1110]; cmp al, 1; ret
    //    MUST classify as Index0 (NOT a false escape)!
    let subreg_kill: [u8; 21] = [
        0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rax, gs:[0x58]
        0x48, 0x8B, 0x10, // mov rdx, [rax]
        0x8A, 0x82, 0x10, 0x11, 0x00, 0x00, // mov al, byte ptr [rdx + 0x1110]
        0x3C, 0x01, // cmp al, 1
        0xC3, // ret
    ];
    assert_eq!(
        classify_tls_site(&subreg_kill, 0x1000, 0x1000, 0),
        TlsSiteKind::Index0,
        "non-RMW sub-register write `mov al, [...]` must kill rax cleanly"
    );

    // 4. Truncation while live (jcc after use leading to indirect branch `jmp rcx`):
    //    MUST fail safe to DualUseOrEscaped (NEVER Index0)!
    let trunc_ind_br: [u8; 17] = [
        0x65, 0x48, 0x8B, 0x1C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rbx, gs:[0x58]
        0x48, 0x8B, 0x03, // mov rax, [rbx]
        0x74, 0x02, // je +2 (to jmp rcx)
        0x5B, // pop rbx
        0xC3, // ret
        0xFF, // truncated/invalid or indirect jump follows -> let's use full 2B `jmp rcx` below
    ];
    let _ = trunc_ind_br;
    let trunc_ind_br_full: [u8; 18] = [
        0x65, 0x48, 0x8B, 0x1C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rbx, gs:[0x58]
        0x48, 0x8B, 0x03, // mov rax, [rbx]
        0x74, 0x02, // je +2
        0x5B, // pop rbx
        0xC3, // ret
        0xFF, 0xE1, // jmp rcx (indirect branch while rbx still live!)
    ];
    assert_eq!(
        classify_tls_site(&trunc_ind_br_full, 0x1000, 0x1000, 3),
        TlsSiteKind::DualUseOrEscaped,
        "live register reaching indirect branch after jcc must fail safe to DualUseOrEscaped"
    );

    // 5. Truncation by falling off buffer end while live (no ret / no kill):
    let trunc_eof: [u8; 12] = [
        0x65, 0x48, 0x8B, 0x1C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rbx, gs:[0x58]
        0x48, 0x8B, 0x03, // mov rax, [rbx]
    ];
    assert_eq!(
        classify_tls_site(&trunc_eof, 0x1000, 0x1000, 3),
        TlsSiteKind::DualUseOrEscaped,
        "falling off buffer end while live must fail safe to DualUseOrEscaped"
    );
}

#[test]
#[cfg(all(unix, target_arch = "x86_64"))]
fn tls_dual_use_strategy_a_and_b_live_exec_nonzero_index() {
    use crate::thunks::{
        emit_nops, emit_tls_consumer_trampoline, emit_tls_load_both_thunk, encode_rel32_branch,
    };
    use iced_x86::{Decoder, DecoderOptions};

    const ARCH_SET_GS: libc::c_int = 0x1001;
    const ARCH_GET_GS: libc::c_int = 0x1004;

    struct GsGuard(u64);
    impl Drop for GsGuard {
        fn drop(&mut self) {
            unsafe {
                libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, self.0);
            }
        }
    }

    let mut old_gs: u64 = 0;
    assert_eq!(
        unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_GET_GS, &mut old_gs as *mut u64) },
        0
    );
    let _guard = GsGuard(old_gs);

    let tls_slots: [u64; 8] = [
        0x0000_0000_DEAD_0000,
        0x1111_1111_DEAD_0001,
        0x2222_2222_DEAD_0002,
        0x3333_3333_CAFE_0003,
        0x4444_4444_DEAD_0004,
        0x5555_5555_DEAD_0005,
        0x6666_6666_BAD6_0006,
        0x7777_7777_DEAD_0007,
    ];
    let mut mock_teb = [0u8; 0x80];
    mock_teb[0x58..0x60].copy_from_slice(&(tls_slots.as_ptr() as u64).to_le_bytes());

    let mut page = vec![0xCCu8; 4096];
    let tls_index_rva = 0x900u32;
    page[0x900..0x904].copy_from_slice(&3u32.to_le_bytes());

    // === Pattern A: CSE adjacent dual-use (0xc52f3 shape) at 0x000 ===
    // Original:
    //   0x000: mov rdx, gs:[0x58]        (9B)
    //   0x009: mov rcx, [rdx]            (3B) -> Strategy A merges [0x000..0x00C) into call load_both(rdx, rcx)
    //   0x00C: mov r8d, [rip+0x900]      (7B)
    //   0x013: mov rax, [rdx + r8*8]     (4B)
    //   0x017: xor rax, rcx              (3B) -> returns 0 iff BOTH reads got exact same slot 3!
    //   0x01A: or  rax, rcx              (3B) -> actually let's check both values directly: return (rcx == slot3 && rax == slot3) via add/check
    // Better: return (rcx ^ 0x1111) + rax, or write to two out pointers? Simplest: rcx in rdx? Let's return `rcx` if `rcx == rax` else `0xBAD0`!
    let thunk_a_rva = 0x400u32;
    let thunk_a = emit_tls_load_both_thunk(thunk_a_rva, tls_index_rva, 2, 1).unwrap();
    page[0x400..0x400 + thunk_a.len()].copy_from_slice(&thunk_a);

    let mut fn_a = Vec::new();
    let call_a = encode_rel32_branch(0xE8, 0x000, thunk_a_rva).unwrap();
    fn_a.extend_from_slice(&call_a);
    emit_nops(&mut fn_a, 12 - 5);
    assert_eq!(fn_a.len(), 12);
    // 0x00C: mov r8d, dword ptr [rip + disp32 -> 0x900] (44 8B 05 disp32 = 7B)
    let disp_a = (tls_index_rva as i32) - (0x00C + 7);
    fn_a.extend_from_slice(&[0x44, 0x8B, 0x05]);
    fn_a.extend_from_slice(&disp_a.to_le_bytes());
    // 0x013: mov rax, [rdx + r8*8] (4A 8B 04 C2)
    fn_a.extend_from_slice(&[0x4A, 0x8B, 0x04, 0xC2]);
    // cmp rax, rcx; je +7; mov eax, 0xBAD0; ret
    fn_a.extend_from_slice(&[0x48, 0x39, 0xC8, 0x74, 0x06, 0xB8, 0xD0, 0xBA, 0x00, 0x00, 0xC3]);
    fn_a.push(0xC3); // ret (rax == rcx == slot 3!)
    page[0x000..fn_a.len()].copy_from_slice(&fn_a);

    // === Pattern B: Callee-saved rbx across `call` dual-use (0x1bd31b6 shape) at 0x100 ===
    // Helper at 0x300: clobbers rax/rcx/rdx/r8..r11, preserves rbx, returns!
    let helper_rva = 0x300u32;
    let helper: [u8; 17] = [
        0x48, 0x31, 0xC0, // xor rax, rax
        0x48, 0x31, 0xC9, // xor rcx, rcx
        0x48, 0x31, 0xD2, // xor rdx, rdx
        0x4D, 0x31, 0xC0, // xor r8, r8
        0x4D, 0x31, 0xC9, // xor r9, r9
        0x90, // nop
        0xC3, // ret
    ];
    page[0x300..0x300 + helper.len()].copy_from_slice(&helper);

    // Build original Pattern B body at 0x100:
    //   0x100: push rbx (1B)
    //   0x101: push r12 (2B)
    //   0x103: mov rbx, gs:[0x58] (9B) -> preserved!
    //   0x10C: mov rax, [rbx] (3B)       <-- consumer_rva = 0x10C
    //   0x10F: lea r12, [rax + 0x10] (4B) <-- neighbor! window [0x10C..0x113) = 7B
    //   0x113: call 0x300 (5B)
    //   0x118: mov eax, [rip + 0x900] (6B)
    //   0x11E: mov rdx, [rbx + rax*8] (4B)
    //   0x122: sub r12, 0x10 (4B)
    //   0x126: cmp r12, rdx (3B)
    //   0x129: mov rax, rdx (3B)
    //   0x12C: je +5; mov eax, 0xBAD1
    //   pop r12; pop rbx; ret
    let mut fn_b_orig = Vec::new();
    fn_b_orig.extend_from_slice(&[0x53, 0x41, 0x54]); // push rbx; push r12
    fn_b_orig.extend_from_slice(&[0x65, 0x48, 0x8B, 0x1C, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rbx, gs:[0x58]
    assert_eq!(0x100 + fn_b_orig.len(), 0x10C);
    fn_b_orig.extend_from_slice(&[0x48, 0x8B, 0x03]); // mov rax, [rbx]
    fn_b_orig.extend_from_slice(&[0x4C, 0x8D, 0x60, 0x10]); // lea r12, [rax + 0x10]
    let call_h = encode_rel32_branch(0xE8, 0x113, helper_rva).unwrap();
    fn_b_orig.extend_from_slice(&call_h);
    let disp_b = (tls_index_rva as i32) - (0x118 + 6);
    fn_b_orig.extend_from_slice(&[0x8B, 0x05]);
    fn_b_orig.extend_from_slice(&disp_b.to_le_bytes());
    fn_b_orig.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC3]); // mov rdx, [rbx + rax*8]
    fn_b_orig.extend_from_slice(&[0x49, 0x83, 0xEC, 0x10]); // sub r12, 0x10
    fn_b_orig.extend_from_slice(&[0x49, 0x39, 0xD4]); // cmp r12, rdx
    fn_b_orig.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
    fn_b_orig.extend_from_slice(&[0x74, 0x05, 0xB8, 0xD1, 0xBA, 0x00, 0x00]); // je +5; mov eax, 0xBAD1
    fn_b_orig.extend_from_slice(&[0x41, 0x5C, 0x5B, 0xC3]); // pop r12; pop rbx; ret

    page[0x100..0x100 + fn_b_orig.len()].copy_from_slice(&fn_b_orig);

    // Decode bundle [0x10C..0x113) and emit Strategy B trampoline at 0x500!
    let mut dec = Decoder::with_ip(64, &page[0x10C..0x113], 0x10C, DecoderOptions::NONE);
    let mut bundle = Vec::new();
    while dec.can_decode() {
        bundle.push(dec.decode());
    }
    assert_eq!(bundle.len(), 2);
    let tramp_b_rva = 0x500u32;
    let tramp_b = emit_tls_consumer_trampoline(
        tramp_b_rva,
        tls_index_rva,
        3, // rbx
        0, // rax
        0x10C,
        &bundle,
        &page,
        0,
        0x113,
    )
    .unwrap();
    page[0x500..0x500 + tramp_b.len()].copy_from_slice(&tramp_b);
    let jmp_b = encode_rel32_branch(0xE9, 0x10C, tramp_b_rva).unwrap();
    let mut repl_b = Vec::new();
    repl_b.extend_from_slice(&jmp_b);
    emit_nops(&mut repl_b, 7 - 5);
    page[0x10C..0x113].copy_from_slice(&repl_b);

    let exec = ExecBuf::new(&page);
    assert_eq!(
        unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, mock_teb.as_ptr() as u64) },
        0
    );

    let call_fn_a: extern "sysv64" fn() -> u64 = unsafe { std::mem::transmute(exec.ptr.add(0x000)) };
    let call_fn_b: extern "sysv64" fn() -> u64 = unsafe { std::mem::transmute(exec.ptr.add(0x100)) };

    assert_eq!(
        call_fn_a(),
        0x3333_3333_CAFE_0003,
        "Strategy A adjacent dual-use failed on _tls_index=3"
    );
    assert_eq!(
        call_fn_b(),
        0x3333_3333_CAFE_0003,
        "Strategy B call-spanning callee-saved dual-use failed on _tls_index=3"
    );
}

#[test]
fn independent_tls_liveness_verifier_passes_clean_and_rejects_both_mutants() {
    use crate::patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe};
    use crate::pe::Pe64;
    use crate::thunks::{TLS_THUNK_SLOT, encode_rel32_branch};
    use crate::verify::verify_pe;

    let exe = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
    let Ok(input) = std::fs::read(&exe) else {
        eprintln!("skipped: {} is not present", exe.display());
        return;
    };

    let (patched, summary, _scan) = patch_pe(
        &input,
        &PatchOptions {
            extra_detours: Vec::new(),
            clwb_mode: ClwbMode::Nop,
            tls_mode: TlsMode::BakeThunks,
            detours: Vec::new(),
            allow_unpinned: false,
            byte_patches: Default::default(),
            entry_shim: false,
            bake_subrender_arrays: false,
            rehost_http: false,
            rehost_bink: false,
        },
    )
    .expect("patch bake-thunks");

    // 1. Clean bake-thunks must pass BOTH with plan and standalone with 0 double-index & 0 unpatched slot-0.
    let rep_plan = verify_pe(&input, &patched, Some(&summary), &Default::default(), false, false).expect("verify with plan");
    assert!(rep_plan.passed, "clean bake-thunks failed: {:?}", rep_plan.errors);
    assert!(rep_plan.tls_liveness_checked);
    assert_eq!(rep_plan.tls_double_index_violations, 0);
    assert_eq!(rep_plan.tls_unpatched_slot0_violations, 0);
    assert_eq!(rep_plan.unintended_byte_diffs, 0);

    let rep_standalone = verify_pe(&input, &patched, None, &Default::default(), false, false).expect("verify standalone");
    assert!(
        rep_standalone.passed,
        "standalone verify failed: {:?}",
        rep_standalone.errors
    );
    assert_eq!(rep_standalone.tls_double_index_violations, 0);
    assert_eq!(rep_standalone.tls_unpatched_slot0_violations, 0);
    assert_eq!(rep_standalone.unintended_byte_diffs, 0);

    let pe_p = Pe64::parse(&patched).unwrap();

    // Find the Index0 TLS thunk table RVA from any `tls_thunk` patched range (`table_rva = target - reg*32`).
    let sample_thunk = summary
        .patched_ranges
        .iter()
        .find(|r| r.kind == "tls_thunk" && r.detail.starts_with("mov r0,"))
        .expect("at least one rax tls_thunk");
    let table_rva = sample_thunk.target_rva.unwrap();

    // 2. Negative-control Mutant A: Call-spanning double-index (0x1bd31b6 rbx pattern).
    //    Restore consumer [0x1bd31c7..0x1bd31d1) to original AND patch 0x1bd31b6 to `call tls_thunk[rbx]`.
    let mut mutant_double = patched.clone();
    let off_1bd_site = pe_p.rva_to_offset(0x1bd31b6).unwrap();
    let off_1bd_cons = pe_p.rva_to_offset(0x1bd31c7).unwrap();
    mutant_double[off_1bd_cons..off_1bd_cons + 10]
        .copy_from_slice(&input[off_1bd_cons..off_1bd_cons + 10]);
    let rbx_thunk_rva = table_rva + 3 * (TLS_THUNK_SLOT as u32);
    let bad_call = encode_rel32_branch(0xE8, 0x1bd31b6, rbx_thunk_rva).unwrap();
    mutant_double[off_1bd_site..off_1bd_site + 5].copy_from_slice(&bad_call);
    mutant_double[off_1bd_site + 5..off_1bd_site + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
    pe_p.recompute_checksum(&mut mutant_double);

    let rep_mut_double = verify_pe(&input, &mutant_double, None, &Default::default(), false, false).expect("verify mutant double");
    println!("NEGCTRL_DOUBLE_INDEX: violations={} errors={:?}", rep_mut_double.tls_double_index_violations, rep_mut_double.errors);
    assert!(
        !rep_mut_double.passed,
        "independent verifier MUST reject call-spanning double-index mutant at 0x1bd31b6"
    );
    assert!(
        rep_mut_double.tls_double_index_violations >= 1,
        "expected double-index violation, got: {:?}",
        rep_mut_double.errors
    );
    assert!(
        rep_mut_double
            .errors
            .iter()
            .any(|e| e.contains("0x1bd31b6") && e.contains("double-index")),
        "expected error citing 0x1bd31b6 double-index, got: {:?}",
        rep_mut_double.errors
    );

    // 3. Negative-control Mutant B: Unpatched dual-use slot-0 read (0xc52f3 rdx pattern).
    //    Restore original 12 bytes `mov rdx, gs:[0x58]; mov rcx, [rdx]` at 0xc52f3.
    let mut mutant_under = patched.clone();
    let off_c52 = pe_p.rva_to_offset(0xc52f3).unwrap();
    mutant_under[off_c52..off_c52 + 12].copy_from_slice(&input[off_c52..off_c52 + 12]);
    pe_p.recompute_checksum(&mut mutant_under);

    let rep_mut_under = verify_pe(&input, &mutant_under, None, &Default::default(), false, false).expect("verify mutant under");
    println!("NEGCTRL_UNDER_INDEX: violations={} errors={:?}", rep_mut_under.tls_unpatched_slot0_violations, rep_mut_under.errors);
    assert!(
        !rep_mut_under.passed,
        "independent verifier MUST reject unpatched dual-use slot-0 mutant at 0xc52f3"
    );
    assert!(
        rep_mut_under.tls_unpatched_slot0_violations >= 1,
        "expected unpatched slot-0 violation, got: {:?}",
        rep_mut_under.errors
    );
    assert!(
        rep_mut_under
            .errors
            .iter()
            .any(|e| e.contains("0xc52f3") && e.contains("under-index")),
        "expected error citing 0xc52f3 under-index, got: {:?}",
        rep_mut_under.errors
    );
}

#[cfg(all(unix, target_arch = "x86_64"))]
#[test]
fn counter_thunks_execute_win64_queries_and_resume() {
    extern "win64" fn qpc(p: *mut u64) -> i32 {
        unsafe { p.write(0xfedc_ba98_1234_5678) };
        1
    }
    extern "win64" fn cpu() -> u32 {
        0x8123_4567
    }
    for (raw, resume, expected) in [
        (
            &[0x0f, 0x01, 0xfd, 0x90, 0x90][..],
            &[0x48, 0xc1, 0xe2, 32, 0x48, 0x09, 0xd0, 0xc3][..],
            0xfedc_ba98_1234_5678u64,
        ),
        (
            &[0xf3, 0x0f, 0xc7, 0xf9, 0x90],
            &[0x48, 0x89, 0xc8, 0xc3],
            0x8123_4567,
        ),
        (
            &[0xf3, 0x41, 0x0f, 0xc7, 0xfb],
            &[0x4c, 0x89, 0xd8, 0xc3],
            0x8123_4567,
        ),
    ] {
        let mut image = vec![0x90; 128];
        image[5..5 + resume.len()].copy_from_slice(resume);
        image[64..72].copy_from_slice(&(qpc as *const () as usize).to_le_bytes());
        image[72..80].copy_from_slice(&(cpu as *const () as usize).to_le_bytes());
        image.extend(crate::counters::emit(raw, 0, 128, 64).unwrap());
        let buf = ExecBuf::new(&image);
        let run: unsafe extern "win64" fn(u64) -> u64 =
            unsafe { std::mem::transmute(buf.ptr.add(128)) };
        for selector in [0, 1, 2, 0x1_0000_0001, u64::MAX] {
            let want = if raw[0] == 0x0f && selector as u32 > 1 {
                0
            } else {
                expected
            };
            assert_eq!(unsafe { run(selector) }, want);
        }
    }
}

#[test]
fn retail_scan_and_synthetic_counters_in_another_executable_section() -> anyhow::Result<()> {
    use crate::{
        patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe},
        pe::Pe64,
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
    if !path.exists() {
        return Ok(());
    }
    let mut input = std::fs::read(path)?;
    let mut pe = Pe64::parse(&input)?;
    let retail = crate::scan::scan_text(&pe, &input, &pe.parse_pdata(&input)?)?;
    assert_eq!(
        (
            retail.console_insns.len(),
            retail.rdpru_count,
            retail.rdpid_count,
            retail.extrq_count
        ),
        (41, 0, 0, 0)
    );
    pe.append_section(
        &mut input,
        ".synt",
        &[
            0x0f, 0x01, 0xfd, 0x90, 0x90, 0xf3, 0x0f, 0xc7, 0xff, 0x90, 0xc3,
        ],
        0x60000020,
    )?;
    pe.recompute_checksum(&mut input);
    let (mut patched, summary, _) = patch_pe(
        &input,
        &PatchOptions {
            clwb_mode: ClwbMode::Nop,
            tls_mode: TlsMode::KeepIndex0,
            detours: vec![],
            extra_detours: vec![],
            byte_patches: Default::default(),
            entry_shim: false,
            bake_subrender_arrays: false,
            rehost_http: false,
            rehost_bink: false,
            allow_unpinned: true,
        },
    )?;
    assert_eq!((summary.rdpru_patched, summary.rdpid_patched), (1, 1));
    let report = crate::verify::verify_pe(&input, &patched, Some(&summary), &Default::default(), false, false)?;
    assert!(report.passed, "{:?}", report.errors);
    let pe = Pe64::parse(&patched)?;
    let stub = summary
        .patched_ranges
        .iter()
        .find(|r| r.kind == "counter")
        .unwrap()
        .target_rva
        .unwrap();
    patched[pe.rva_to_offset(stub).unwrap()] ^= 1;
    pe.recompute_checksum(&mut patched);
    assert!(
        crate::verify::verify_pe(&input, &patched, Some(&summary), &Default::default(), false, false).is_err()
    );
    Ok(())
}

/// Run only generated adapters with synthetic Win64 targets. Neither the
/// executable nor real callbacks are required for the argument/return test.
#[cfg(all(unix, target_arch = "x86_64"))]
#[test]
fn cut10c_live_win64_adapters() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static OBSERVED: AtomicUsize = AtomicUsize::new(0);
    extern "win64" fn before(regs: *mut usize) {
        // Regs.rcx, followed by RAX, flags and the original return PC.
        unsafe { *regs.add(5) += 10 };
    }
    extern "win64" fn after(first: usize, cookie: usize) {
        OBSERVED.store(first * 100 + cookie, Ordering::Relaxed);
    }
    extern "win64" fn dynamic(regs: *const usize, rsp: usize, target: usize) {
        let correct = rsp == regs as usize + 72 && target == callee as *const () as usize;
        OBSERVED.store(usize::from(correct), Ordering::Relaxed);
    }
    extern "win64" fn callee(a: usize, b: usize, c: usize, d: usize) -> usize {
        a + b * 2 + c * 3 + d * 4
    }
    type F = unsafe extern "win64" fn(usize, usize, usize, usize) -> usize;
    let template: serde_json::Value =
        serde_json::from_str(include_str!("../manifests/cut10c_templates.json")).unwrap();
    for (site, observer) in [
        (0x592e7e, before as *const ()),
        (0x354c846, after as *const ()),
        (0x48b46b9, dynamic as *const ()),
    ] {
        let body = &template["writes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|w| w["site"] == site)
            .unwrap()["body"];
        let mut code = hex::decode(body["code"].as_str().unwrap()).unwrap();
        // Same PC-relative ELF convention as the real linker. Keep fake
        // slots within one immutable page. +512 is a leaf jump to callee.
        for f in body["fix"].as_array().unwrap() {
            let offset = f[0].as_u64().unwrap() as usize;
            let dst = if f[1] == "hal" { 544 } else { 512 };
            let rel = dst + f[2].as_i64().unwrap() as i32 - offset as i32;
            code[offset..offset + 4].copy_from_slice(&rel.to_le_bytes());
        }
        code.resize(512, 0xcc);
        code.extend([0xff, 0x25, 2, 0, 0, 0, 0xcc, 0xcc]);
        code.extend((callee as *const () as usize).to_le_bytes());
        code.resize(544, 0xcc);
        code.extend((observer as usize).to_le_bytes());
        let offset = if site == 0x48b46b9 {
            // The selected indirect site moves RBX to RCX and calls RAX.
            // Enter it with a real home area and preserve the caller's RBX.
            code.extend([0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xcb, 0x48, 0xb8]);
            code.extend((callee as *const () as usize).to_le_bytes());
            let rel = -(code.len() as i32 + 5);
            code.push(0xe8);
            code.extend(rel.to_le_bytes());
            code.extend([0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3]);
            552
        } else {
            0
        };
        let page = ExecBuf::new(&code);
        let call: F = unsafe { std::mem::transmute(page.ptr.add(offset)) };
        assert_eq!(
            unsafe { call(1, 2, 3, 4) },
            if site == 0x592e7e { 40 } else { 30 }
        );
        assert_eq!(
            OBSERVED.load(Ordering::Relaxed),
            match site {
                0x592e7e => 0,
                0x354c846 => 104,
                _ => 1,
            }
        );
    }
}

#[cfg(all(unix, target_arch = "x86_64"))]
#[test]
fn entry_shim_tls_index0_guard_live_exec() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static HAL_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ORIG_CALLS: AtomicUsize = AtomicUsize::new(0);

    extern "win64" fn fake_hal(arg: usize) -> u32 {
        assert_eq!(arg, 0, "nvi_hal_init_direct must receive NULL");
        HAL_CALLS.fetch_add(1, Ordering::SeqCst);
        0
    }
    extern "win64" fn fake_orig() -> u32 {
        ORIG_CALLS.fetch_add(1, Ordering::SeqCst);
        0x1337
    }

    // Build a single executable page containing:
    //   +0..+37:  guarded entry_shim (with trap bytes replaced by `add rsp, 28h; mov eax, 0xDEAD; ret`)
    //   +64:      jmp [fake_orig]  (target of `jmp ORIGINAL_RVA`)
    //   +96:      IAT qword holding fake_hal
    //   +128:     _tls_index dword (mutated between runs on an RW copy before mapping RX)
    let run_with_tls_index = |tls_idx: u32| -> u32 {
        HAL_CALLS.store(0, Ordering::SeqCst);
        ORIG_CALLS.store(0, Ordering::SeqCst);

        let shim_rva = crate::entry_shim::ORIGINAL_RVA - 64;
        let iat_rva = shim_rva + 96;
        let tls_rva = shim_rva + 128;
        let mut page = vec![0x90u8; 256];
        let mut nvi = vec![0u8; 32];
        let placed_rva = crate::entry_shim::append(&mut nvi, shim_rva - 32, iat_rva, Some(tls_rva))
            .expect("append guarded entry shim");
        assert_eq!(placed_rva, shim_rva);
        let shim_bytes = &nvi[32..32 + crate::entry_shim::CODE_LEN_TLS_GUARD as usize];
        // Verify exact trap opcode bytes before replacing the 3-byte trap with a safe test return stub.
        let trap_off = crate::entry_shim::trap_offset(true) as usize;
        assert_eq!(&shim_bytes[trap_off..trap_off + 3], &[0xcc, 0x0f, 0x0b]);
        page[..trap_off].copy_from_slice(&shim_bytes[..trap_off]);
        // At trap_off (+34): `add rsp, 28h; mov eax, 0xDEAD0001; ret` (10 bytes, fits before +64).
        page[trap_off..trap_off + 10]
            .copy_from_slice(&[0x48, 0x83, 0xc4, 0x28, 0xb8, 0x01, 0x00, 0xad, 0xde, 0xc3]);

        // At +64 (ORIGINAL_RVA): `mov rax, fake_orig; jmp rax`
        let orig_stub = &mut page[64..64 + 12];
        orig_stub[0..2].copy_from_slice(&[0x48, 0xb8]);
        orig_stub[2..10].copy_from_slice(&(fake_orig as *const () as usize).to_le_bytes());
        orig_stub[10..12].copy_from_slice(&[0xff, 0xe0]);

        // At +96: fake_hal IAT slot
        page[96..104].copy_from_slice(&(fake_hal as *const () as usize).to_le_bytes());
        // At +128: _tls_index dword
        page[128..132].copy_from_slice(&tls_idx.to_le_bytes());

        let exec = ExecBuf::new(&page);
        let entry: unsafe extern "win64" fn() -> u32 = unsafe { std::mem::transmute(exec.ptr) };
        unsafe { entry() }
    };

    // _tls_index == 0: calls HAL once, then jumps to ORIGINAL_RVA.
    assert_eq!(run_with_tls_index(0), 0x1337);
    assert_eq!(HAL_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(ORIG_CALLS.load(Ordering::SeqCst), 1);

    // _tls_index != 0: immediately branches to the trap before HAL or ORIGINAL_RVA.
    for bad in [1u32, 3, 0x7d3e0] {
        assert_eq!(run_with_tls_index(bad), 0xDEAD_0001);
        assert_eq!(HAL_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(ORIG_CALLS.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn direct_boot_keep_index0_preserves_all_tls_sites_and_guards_entry_shim() {
    use crate::byte_patches::BytePatches;
    use crate::patcher::{ClwbMode, PatchOptions, TlsMode, patch_pe};
    use crate::verify::verify_pe;

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../re-db/scarlett.exe");
    if !path.exists() {
        eprintln!("SKIP: retail scarlett.exe not found");
        return;
    }
    let orig = std::fs::read(&path).expect("read scarlett.exe");
    let detours = crate::byte_patches::sga157().expect("sga157");
    let mut extras = Vec::new();
    for raw in [
        include_bytes!("../manifests/cut10_runtime_entry_detours.json").as_slice(),
        include_bytes!("../manifests/m6_2_readbacks_detours.json").as_slice(),
        include_bytes!("../manifests/cut10c_calls.json").as_slice(),
    ] {
        let mut rows: Vec<crate::extra::Extra> = serde_json::from_slice(raw).expect("extra json");
        extras.append(&mut rows);
    }
    let byte_patches = BytePatches::parse(include_bytes!("../manifests/cut10c_fixed.json"))
        .expect("cut10c_fixed.json");

    let opts = PatchOptions {
        detours,
        extra_detours: extras,
        clwb_mode: ClwbMode::Nop,
        tls_mode: TlsMode::KeepIndex0,
        byte_patches: byte_patches.clone(),
        bake_subrender_arrays: true,
        entry_shim: true,
        rehost_http: true,
        rehost_bink: true,
        allow_unpinned: false,
    };

    let (patched, summary, _scan) = patch_pe(&orig, &opts).expect("patch keep-index0 direct boot");
    assert_eq!(summary.tls_mode, TlsMode::KeepIndex0);
    assert_eq!(summary.tls_sites_found, 53_246);
    assert_eq!(summary.tls_sites_patched, 0);
    assert_eq!(summary.tls_index0_patched, 0);
    assert_eq!(summary.tls_dual_use_adjacent_merged, 0);
    assert_eq!(summary.tls_dual_use_trampolines, 0);
    assert!(summary.entry_shim_rva.is_some());
    assert!(summary.entry_shim_tls_index0_guarded);

    // 1. Verify with plan
    let rep_plan = verify_pe(&orig, &patched, Some(&summary), &byte_patches, true, true)
        .expect("verify with plan");
    assert!(rep_plan.passed, "keep-index0 plan verify failed: {:?}", rep_plan.errors);
    assert!(rep_plan.checksum_valid);
    assert_eq!(rep_plan.unintended_byte_diffs, 0);
    assert_eq!(rep_plan.tls_index0_patched, 0);
    assert!(!rep_plan.tls_liveness_checked);
    assert_eq!(rep_plan.tls_sites_preserved_verified, 53_246);
    assert_eq!(rep_plan.tls_sites_shifted_verified, 0);
    assert_eq!(rep_plan.tls_sites_merged_verified, 0);
    assert_eq!(rep_plan.tls_consumer_trampolines_verified, 0);
    assert!(rep_plan.patched_tls_sites_remaining >= 53_240);
    assert!(rep_plan.entry_shim_tls_index0_guarded);
    assert_eq!(rep_plan.pure_windows_import_table, Some(true));

    // 2. Negative tamper test on Cut 10c: neutralizing `jnz` in `_tls_index == 0` guard must fail verification.
    let mut tampered = patched.clone();
    let pe = crate::pe::Pe64::parse(&tampered).expect("parse patched");
    let shim_rva = summary.entry_shim_rva.unwrap();
    let jnz_off = pe.rva_to_offset(shim_rva + 11).expect("jnz offset");
    assert_eq!(tampered[jnz_off], 0x75, "expected jnz opcode at shim+11");
    tampered[jnz_off] = 0x90;
    tampered[jnz_off + 1] = 0x90;
    let err_or_rep = verify_pe(&orig, &tampered, Some(&summary), &byte_patches, true, true);
    assert!(
        err_or_rep.is_err() || !err_or_rep.unwrap().passed,
        "tampering with _tls_index == 0 guard must fail Cut 10c verification"
    );

    // 3. Standalone (no-plan) verification on direct-boot SGA157 keep-index0 image + tamper rejection.
    let sga_opts = PatchOptions {
        detours: crate::byte_patches::sga157().expect("sga157"),
        extra_detours: vec![],
        clwb_mode: ClwbMode::Nop,
        tls_mode: TlsMode::KeepIndex0,
        byte_patches: BytePatches::default(),
        bake_subrender_arrays: false,
        entry_shim: true,
        rehost_http: false,
        rehost_bink: false,
        allow_unpinned: false,
    };
    let (sga_patched, sga_summary, _) = patch_pe(&orig, &sga_opts).expect("patch sga keep-index0");
    let rep_standalone = verify_pe(&orig, &sga_patched, None, &BytePatches::default(), false, false)
        .expect("verify standalone");
    assert!(
        rep_standalone.passed,
        "keep-index0 standalone verify failed: {:?}",
        rep_standalone.errors
    );
    assert_eq!(rep_standalone.unintended_byte_diffs, 0);
    assert_eq!(rep_standalone.tls_sites_preserved_verified, 53_246);
    assert!(rep_standalone.entry_shim_tls_index0_guarded);

    let mut sga_tampered = sga_patched.clone();
    let sga_pe = crate::pe::Pe64::parse(&sga_tampered).expect("parse sga patched");
    let sga_jnz = sga_pe
        .rva_to_offset(sga_summary.entry_shim_rva.unwrap() + 11)
        .expect("sga jnz offset");
    assert_eq!(sga_tampered[sga_jnz], 0x75);
    sga_tampered[sga_jnz] = 0x90;
    let rep_sga_tampered = verify_pe(&orig, &sga_tampered, None, &BytePatches::default(), false, false)
        .expect("verify sga tampered");
    assert!(
        !rep_sga_tampered.passed,
        "tampering with standalone _tls_index == 0 guard must fail verification"
    );
}
