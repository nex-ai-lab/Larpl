//! Reads of title memory in place, without a call into the system (x86_64
//! builds), where we know the pages are readable before touching them.
//!
//! A refresh reads title memory through the kernel
//! (`crate::host::copy_mapped`, `ReadProcessMemory` of our own process) so
//! that a page that is not there (the runtime remapping it, a streamed
//! texture's missing mips) makes the read fail instead of faulting. That is
//! a system call per range: 19,592 a frame in the refresh phase of one run,
//! 75.9 ms with their bytes, and under Wine each one also takes the lock
//! over the process's memory map.
//!
//! Here the bytes are copied by one `rep movsb`, only where the source is
//! known readable from our own notes, decided before the copy
//! (`crate::watch::read_only_why`): every 64 KiB block of the range is
//! view memory we made read-only ourselves and the runtime has not remapped
//! since, and the copy runs while the runtime cannot remap it
//! (`crate::watch::title_memory_reading_now`). Only into memory of ours
//! (`crate::host::read_to`). Anything else (write-watched heaps, whose
//! protection is the title's; blocks open for writing; memory that is no
//! title memory, such as the thread stack beside title memory that one run
//! read through its guard page) goes through the kernel, as before.
//!
//! Two kinds of memory are read in place with the guards not asked:
//! - a range that lies whole in one of the title's heaps committed at their
//!   reservation, the write-combined heap and the coherent heaps
//!   (`crate::regions::in_committed_heap`), with nothing asked at all: the
//!   title makes each with one call that reserves and commits it readable
//!   and writable, the runtime answers the call with plain committed memory
//!   and maps no view into it (`larp_hle`, `XMemVirtualAlloc`), the
//!   title has no call that changes a protection, and it frees them only as
//!   it ends. Buffer objects' and taken buffers' bytes are read from them
//!   at every close of a lock;
//! - a range that views the runtime mapped show whole
//!   (`crate::titleviews::shown`), asked while the mapping holds still, for
//!   every reader ([`read`] says why such a view is readable).
//!
//! A vectored handler stays as a backstop: an access violation or in-page
//! error at the routine's one copy instruction sends the thread to the
//! failure return, and the kernel then reads the range. The reads above
//! expect none; one reader relies on it ([`copy_known`] of memory that
//! may be gone). Guard pages and stack overflows are not taken.

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_read_in_place",
    ".def larp_read_in_place; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place",
    "larp_read_in_place:",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    ".seh_endprologue",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "shr rcx, 3",
    ".globl larp_read_in_place_at",
    "larp_read_in_place_at:",
    "rep movsq",
    "mov rcx, r8",
    "and rcx, 7",
    "rep movsb",
    ".globl larp_read_in_place_end",
    "larp_read_in_place_end:",
    "xor eax, eax",
    "pop rsi",
    "pop rdi",
    "ret",
    ".globl larp_read_in_place_fault",
    "larp_read_in_place_fault:",
    "mov eax, 1",
    "pop rsi",
    "pop rdi",
    "ret",
    ".seh_endproc",
    ".p2align 4",
    ".globl larp_read_in_place_fast",
    ".def larp_read_in_place_fast; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_fast",
    "larp_read_in_place_fast:",
    ".seh_endprologue",
    "mov rax, r8",
    ".globl larp_read_in_place_fast_at",
    "larp_read_in_place_fast_at:",
    "cmp rax, 256",
    "jb 30f",
    "mov r10, rcx",
    "neg r10",
    "and r10, 31",
    "jz 40f",
    "sub rax, r10",
    "test r10b, 1",
    "jz 22f",
    "movzx r9d, byte ptr [rdx]",
    "mov byte ptr [rcx], r9b",
    "add rdx, 1",
    "add rcx, 1",
    "22:",
    "test r10b, 2",
    "jz 23f",
    "movzx r9d, word ptr [rdx]",
    "mov word ptr [rcx], r9w",
    "add rdx, 2",
    "add rcx, 2",
    "23:",
    "test r10b, 4",
    "jz 24f",
    "mov r9d, dword ptr [rdx]",
    "mov dword ptr [rcx], r9d",
    "add rdx, 4",
    "add rcx, 4",
    "24:",
    "test r10b, 8",
    "jz 25f",
    "mov r9, qword ptr [rdx]",
    "mov qword ptr [rcx], r9",
    "add rdx, 8",
    "add rcx, 8",
    "25:",
    "test r10b, 16",
    "jz 40f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "jmp 40f",
    "30:",
    "cmp rax, 128",
    "jb 50f",
    ".p2align 4",
    "40:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "vmovdqu ymmword ptr [rcx + 64], ymm2",
    "vmovdqu ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub rax, 128",
    "cmp rax, 128",
    "jae 40b",
    "50:",
    "test al, 64",
    "jz 52f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "52:",
    "test al, 32",
    "jz 53f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "53:",
    "test al, 16",
    "jz 54f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "54:",
    "test al, 8",
    "jz 55f",
    "mov r9, qword ptr [rdx]",
    "mov qword ptr [rcx], r9",
    "add rdx, 8",
    "add rcx, 8",
    "55:",
    "test al, 4",
    "jz 56f",
    "mov r9d, dword ptr [rdx]",
    "mov dword ptr [rcx], r9d",
    "add rdx, 4",
    "add rcx, 4",
    "56:",
    "test al, 2",
    "jz 57f",
    "movzx r9d, word ptr [rdx]",
    "mov word ptr [rcx], r9w",
    "add rdx, 2",
    "add rcx, 2",
    "57:",
    "test al, 1",
    "jz 58f",
    "movzx r9d, byte ptr [rdx]",
    "mov byte ptr [rcx], r9b",
    "58:",
    ".globl larp_read_in_place_fast_end",
    "larp_read_in_place_fast_end:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_fast_fault",
    "larp_read_in_place_fast_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    // Cached stores, masked alignment prefix and tail. Only volatile registers.
    ".p2align 4",
    ".globl larp_read_in_place_avx512",
    ".def larp_read_in_place_avx512; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_avx512",
    "larp_read_in_place_avx512:",
    ".seh_endprologue",
    "mov rax, r8",
    "test rax, rax",
    "jz 90f",
    "mov r9, -1",
    ".globl larp_read_in_place_avx512_at",
    "larp_read_in_place_avx512_at:",
    "cmp rax, 64",
    "ja 20f",
    "bzhi r10, r9, rax",
    "kmovq k1, r10",
    "vmovdqu8 zmm0 {{k1}} {{z}}, zmmword ptr [rdx]",
    "vmovdqu8 zmmword ptr [rcx] {{k1}}, zmm0",
    "jmp 80f",
    "20:",
    "cmp rax, 256",
    "jb 50f",
    "mov r10, rcx",
    "neg r10",
    "and r10, 63",
    "jz 40f",
    "bzhi r11, r9, r10",
    "kmovq k1, r11",
    "vmovdqu8 zmm0 {{k1}} {{z}}, zmmword ptr [rdx]",
    "vmovdqu8 zmmword ptr [rcx] {{k1}}, zmm0",
    "add rdx, r10",
    "add rcx, r10",
    "sub rax, r10",
    "cmp rax, 256",
    "jb 50f",
    ".p2align 4",
    "40:",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "vmovdqu64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqu64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqu64 zmmword ptr [rcx + 192], zmm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub rax, 256",
    "cmp rax, 256",
    "jae 40b",
    "50:",
    "cmp rax, 64",
    "jb 60f",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "add rdx, 64",
    "add rcx, 64",
    "sub rax, 64",
    "jmp 50b",
    "60:",
    "test rax, rax",
    "jz 80f",
    "bzhi r10, r9, rax",
    "kmovq k1, r10",
    "vmovdqu8 zmm0 {{k1}} {{z}}, zmmword ptr [rdx]",
    "vmovdqu8 zmmword ptr [rcx] {{k1}}, zmm0",
    "80:",
    ".globl larp_read_in_place_avx512_end",
    "larp_read_in_place_avx512_end:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    "90:",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_avx512_fault",
    "larp_read_in_place_avx512_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    ".p2align 4",
    ".globl larp_read_16_safe",
    ".def larp_read_16_safe; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_16_safe",
    "larp_read_16_safe:",
    ".seh_endprologue",
    ".globl larp_read_16_safe_at",
    "larp_read_16_safe_at:",
    "movdqa xmm0, xmmword ptr [rdx]",
    "movdqa xmmword ptr [rcx], xmm0",
    ".globl larp_read_16_safe_end",
    "larp_read_16_safe_end:",
    "xor eax, eax",
    "ret",
    ".globl larp_read_16_safe_fault",
    "larp_read_16_safe_fault:",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    // Non-temporal AVX2 streaming copy (`vmovntdq`, 32-byte aligned dst, 128 B/iter).
    // Caller must issue `_mm_sfence()` before publishing written memory.
    ".p2align 4",
    ".globl larp_read_in_place_nt",
    ".def larp_read_in_place_nt; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_nt",
    "larp_read_in_place_nt:",
    ".seh_endprologue",
    "mov rax, r8",
    ".globl larp_read_in_place_nt_at",
    "larp_read_in_place_nt_at:",
    "cmp rax, 256",
    "jb 30f",
    "mov r10, rcx",
    "neg r10",
    "and r10, 31",
    "jz 40f",
    "sub rax, r10",
    "test r10b, 1",
    "jz 22f",
    "movzx r9d, byte ptr [rdx]",
    "mov byte ptr [rcx], r9b",
    "add rdx, 1",
    "add rcx, 1",
    "22:",
    "test r10b, 2",
    "jz 23f",
    "movzx r9d, word ptr [rdx]",
    "mov word ptr [rcx], r9w",
    "add rdx, 2",
    "add rcx, 2",
    "23:",
    "test r10b, 4",
    "jz 24f",
    "mov r9d, dword ptr [rdx]",
    "mov dword ptr [rcx], r9d",
    "add rdx, 4",
    "add rcx, 4",
    "24:",
    "test r10b, 8",
    "jz 25f",
    "mov r9, qword ptr [rdx]",
    "mov qword ptr [rcx], r9",
    "add rdx, 8",
    "add rcx, 8",
    "25:",
    "test r10b, 16",
    "jz 40f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    ".p2align 4",
    "40:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub rax, 128",
    "cmp rax, 128",
    "jae 40b",
    "jmp 50f",
    "30:",
    "cmp rax, 128",
    "jb 50f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "vmovdqu ymmword ptr [rcx + 64], ymm2",
    "vmovdqu ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub rax, 128",
    "50:",
    "test al, 64",
    "jz 52f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "add rdx, 64",
    "add rcx, 64",
    "52:",
    "test al, 32",
    "jz 53f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "53:",
    "test al, 16",
    "jz 54f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "54:",
    "test al, 8",
    "jz 55f",
    "mov r9, qword ptr [rdx]",
    "mov qword ptr [rcx], r9",
    "add rdx, 8",
    "add rcx, 8",
    "55:",
    "test al, 4",
    "jz 56f",
    "mov r9d, dword ptr [rdx]",
    "mov dword ptr [rcx], r9d",
    "add rdx, 4",
    "add rcx, 4",
    "56:",
    "test al, 2",
    "jz 57f",
    "movzx r9d, word ptr [rdx]",
    "mov word ptr [rcx], r9w",
    "add rdx, 2",
    "add rcx, 2",
    "57:",
    "test al, 1",
    "jz 58f",
    "movzx r9d, byte ptr [rdx]",
    "mov byte ptr [rcx], r9b",
    "58:",
    ".globl larp_read_in_place_nt_end",
    "larp_read_in_place_nt_end:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_nt_fault",
    "larp_read_in_place_nt_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
    // Non-temporal AVX-512 streaming copy (`vmovntdq zmm`, 64-byte aligned dst, 256 B/iter).
    // Uses only Win64 volatile zmm0..zmm3. Caller must issue `_mm_sfence()`.
    ".p2align 4",
    ".globl larp_read_in_place_nt512",
    ".def larp_read_in_place_nt512; .scl 2; .type 32; .endef",
    ".seh_proc larp_read_in_place_nt512",
    "larp_read_in_place_nt512:",
    ".seh_endprologue",
    "mov rax, r8",
    ".globl larp_read_in_place_nt512_at",
    "larp_read_in_place_nt512_at:",
    "cmp rax, 512",
    "jb 30f",
    "mov r10, rcx",
    "neg r10",
    "and r10, 63",
    "jz 40f",
    "sub rax, r10",
    "test r10b, 1",
    "jz 22f",
    "movzx r9d, byte ptr [rdx]",
    "mov byte ptr [rcx], r9b",
    "add rdx, 1",
    "add rcx, 1",
    "22:",
    "test r10b, 2",
    "jz 23f",
    "movzx r9d, word ptr [rdx]",
    "mov word ptr [rcx], r9w",
    "add rdx, 2",
    "add rcx, 2",
    "23:",
    "test r10b, 4",
    "jz 24f",
    "mov r9d, dword ptr [rdx]",
    "mov dword ptr [rcx], r9d",
    "add rdx, 4",
    "add rcx, 4",
    "24:",
    "test r10b, 8",
    "jz 25f",
    "mov r9, qword ptr [rdx]",
    "mov qword ptr [rcx], r9",
    "add rdx, 8",
    "add rcx, 8",
    "25:",
    "test r10b, 16",
    "jz 26f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "26:",
    "test r10b, 32",
    "jz 40f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    ".p2align 4",
    "40:",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovntdq zmmword ptr [rcx], zmm0",
    "vmovntdq zmmword ptr [rcx + 64], zmm1",
    "vmovntdq zmmword ptr [rcx + 128], zmm2",
    "vmovntdq zmmword ptr [rcx + 192], zmm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub rax, 256",
    "cmp rax, 256",
    "jae 40b",
    "jmp 50f",
    "30:",
    "cmp rax, 256",
    "jb 50f",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmm2, zmmword ptr [rdx + 128]",
    "vmovdqu64 zmm3, zmmword ptr [rdx + 192]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "vmovdqu64 zmmword ptr [rcx + 64], zmm1",
    "vmovdqu64 zmmword ptr [rcx + 128], zmm2",
    "vmovdqu64 zmmword ptr [rcx + 192], zmm3",
    "add rdx, 256",
    "add rcx, 256",
    "sub rax, 256",
    "50:",
    "test al, 128",
    "jz 51f",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmm1, zmmword ptr [rdx + 64]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "vmovdqu64 zmmword ptr [rcx + 64], zmm1",
    "add rdx, 128",
    "add rcx, 128",
    "51:",
    "test al, 64",
    "jz 52f",
    "vmovdqu64 zmm0, zmmword ptr [rdx]",
    "vmovdqu64 zmmword ptr [rcx], zmm0",
    "add rdx, 64",
    "add rcx, 64",
    "52:",
    "test al, 32",
    "jz 53f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "53:",
    "test al, 16",
    "jz 54f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "54:",
    "test al, 8",
    "jz 55f",
    "mov r9, qword ptr [rdx]",
    "mov qword ptr [rcx], r9",
    "add rdx, 8",
    "add rcx, 8",
    "55:",
    "test al, 4",
    "jz 56f",
    "mov r9d, dword ptr [rdx]",
    "mov dword ptr [rcx], r9d",
    "add rdx, 4",
    "add rcx, 4",
    "56:",
    "test al, 2",
    "jz 57f",
    "movzx r9d, word ptr [rdx]",
    "mov word ptr [rcx], r9w",
    "add rdx, 2",
    "add rcx, 2",
    "57:",
    "test al, 1",
    "jz 58f",
    "movzx r9d, byte ptr [rdx]",
    "mov byte ptr [rcx], r9b",
    "58:",
    ".globl larp_read_in_place_nt512_end",
    "larp_read_in_place_nt512_end:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl larp_read_in_place_nt512_fault",
    "larp_read_in_place_nt512_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    /// Copies `len` bytes from `src` to `dst`; 0 if done, 1 if a page
    /// faulted (part of `dst` may be written). Callers must pass non-overlapping
    /// `[src, src + len)` and `[dst, dst + len)` ranges.
    fn larp_read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn larp_read_in_place_fast(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn larp_read_in_place_nt(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn larp_read_in_place_nt512(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn larp_read_in_place_avx512(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn larp_read_16_safe(dst: *mut u8, src: *const u8) -> u32;
    /// The copy instruction range `[at, end)`, and where a fault in it goes on.
    static larp_read_in_place_at: u8;
    static larp_read_in_place_end: u8;
    static larp_read_in_place_fault: u8;
    static larp_read_in_place_fast_at: u8;
    static larp_read_in_place_fast_end: u8;
    static larp_read_in_place_fast_fault: u8;
    static larp_read_in_place_nt_at: u8;
    static larp_read_in_place_nt_end: u8;
    static larp_read_in_place_nt_fault: u8;
    static larp_read_in_place_nt512_at: u8;
    static larp_read_in_place_nt512_end: u8;
    static larp_read_in_place_nt512_fault: u8;
    static larp_read_in_place_avx512_at: u8;
    static larp_read_in_place_avx512_end: u8;
    static larp_read_in_place_avx512_fault: u8;
    static larp_read_16_safe_at: u8;
    static larp_read_16_safe_end: u8;
    static larp_read_16_safe_fault: u8;
}

use larp_core::thread_tally::ThreadTally;

const AVX512_HITS: usize = 0;
const AVX512_BYTES: usize = 1;
const SHORT_OR_AVX2: usize = 2;
const AVX512_FAULTS: usize = 3;

static CACHED_COPIES: ThreadTally<4> = ThreadTally::new();

pub(crate) fn log_avx512_stats() {
    let copies = CACHED_COPIES.totals();
    tracing::info!(
        "safecopy_avx512: enabled={} hits={} bytes={} short_or_avx2={} veh_faults={}",
        crate::perf_flags::safecopy_avx512(), copies[AVX512_HITS], copies[AVX512_BYTES],
        copies[SHORT_OR_AVX2], copies[AVX512_FAULTS],
    );
}

// Counts successful cached copies only. A recovered fault is a separate outcome.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn cached_copy(dst: *mut u8, src: *const u8, len: usize, fast: bool) -> u32 {
    if fast && len >= 512 && crate::perf_flags::safecopy_avx512() {
        // SAFETY: the feature gate covers the masked tail and the caller installed the VEH.
        let failed = unsafe { larp_read_in_place_avx512(dst, src, len) };
        if failed == 0 {
            CACHED_COPIES.add([(AVX512_HITS, 1), (AVX512_BYTES, len as u64)]);
        } else {
            CACHED_COPIES.add([(AVX512_FAULTS, 1)]);
        }
        return failed;
    }
    CACHED_COPIES.add([(SHORT_OR_AVX2, 1)]);
    // SAFETY: same guarded ranges, and fast implies AVX2 support.
    unsafe {
        if fast { larp_read_in_place_fast(dst, src, len) } else { larp_read_in_place(dst, src, len) }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let avx2 = *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"));
    let fast = avx2 && crate::w4::guest_read_fast();
    crate::w4::guest_read(len, fast);
    // SAFETY: caller guarantees `dst` is writable for `len` bytes and VEH handler is installed.
    unsafe { cached_copy(dst, src, len, fast) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_in_place_stream(dst: *mut u8, src: *const u8, len: usize) -> u32 {
    static HAS_AVX512F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let avx512 = *HAS_AVX512F.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"));
    let avx2 = *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"));
    let fast_gate = crate::w4::guest_read_fast();
    let use_stream = len >= 4096 && fast_gate && (avx512 || avx2);
    if !use_stream {
        return unsafe { read_in_place(dst, src, len) };
    }
    crate::w4::guest_read(len, true);
    // SAFETY: caller guarantees `dst` is writable for `len` bytes, VEH is installed,
    // and caller will issue `_mm_sfence()` before publishing `dst`.
    unsafe {
        if avx512 {
            larp_read_in_place_nt512(dst, src, len)
        } else {
            larp_read_in_place_nt(dst, src, len)
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn copy_routines() -> [(usize, usize, usize); 5] {
    use std::ptr::addr_of;
    [
        (
            addr_of!(larp_read_in_place_at) as usize,
            addr_of!(larp_read_in_place_end) as usize,
            addr_of!(larp_read_in_place_fault) as usize,
        ),
        (
            addr_of!(larp_read_in_place_fast_at) as usize,
            addr_of!(larp_read_in_place_fast_end) as usize,
            addr_of!(larp_read_in_place_fast_fault) as usize,
        ),
        (
            addr_of!(larp_read_in_place_nt_at) as usize,
            addr_of!(larp_read_in_place_nt_end) as usize,
            addr_of!(larp_read_in_place_nt_fault) as usize,
        ),
        (
            addr_of!(larp_read_in_place_nt512_at) as usize,
            addr_of!(larp_read_in_place_nt512_end) as usize,
            addr_of!(larp_read_in_place_nt512_fault) as usize,
        ),
        (
            addr_of!(larp_read_in_place_avx512_at) as usize,
            addr_of!(larp_read_in_place_avx512_end) as usize,
            addr_of!(larp_read_in_place_avx512_fault) as usize,
        ),
    ]
}

#[cfg(target_arch = "x86_64")]
fn copy_fault_return(rip: usize) -> Option<usize> {
    copy_routines().into_iter().find(|&(at, end, _)| at <= rip && rip < end).map(|(.., fault)| fault)
}

#[cfg(target_arch = "x86_64")]
static ALIGNED_READ_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(target_arch = "x86_64")]
fn install() {
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, EXCEPTION_GUARD_PAGE, EXCEPTION_IN_PAGE_ERROR, NTSTATUS,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // faulting thread's context.
        unsafe {
            let r = &*(*info).ExceptionRecord;
            let code = r.ExceptionCode;
            let context = &mut *(*info).ContextRecord;
            let rip = context.Rip as usize;
            let faulted = code == EXCEPTION_ACCESS_VIOLATION as NTSTATUS || code == EXCEPTION_IN_PAGE_ERROR as NTSTATUS;
            let r16_at = std::ptr::addr_of!(larp_read_16_safe_at) as usize;
            let r16_end = std::ptr::addr_of!(larp_read_16_safe_end) as usize;
            let fault_return = if rip >= r16_at && rip < r16_end {
                (faulted || code == EXCEPTION_GUARD_PAGE as NTSTATUS)
                    .then_some(std::ptr::addr_of!(larp_read_16_safe_fault) as usize)
            } else if faulted {
                copy_fault_return(rip)
            } else {
                None
            };
            let Some(fault_return) = fault_return else {
                return EXCEPTION_CONTINUE_SEARCH;
            };
            context.Rip = fault_return as u64;
            EXCEPTION_CONTINUE_EXECUTION
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler reads the exception and moves only a thread that
    // faulted on our copy instruction to that routine's failure return.
    ONCE.call_once(|| unsafe {
        let installed = !AddVectoredExceptionHandler(1, Some(on_fault)).is_null();
        ALIGNED_READ_READY.store(installed, std::sync::atomic::Ordering::Release);
    });
}

#[inline]
pub(crate) fn ensure_installed() {
    #[cfg(target_arch = "x86_64")]
    install();
}

#[inline]
pub(crate) fn is_in_place_rip(rip: u64) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        copy_fault_return(rip as usize).is_some()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = rip;
        false
    }
}

/// Copies `len` bytes from `src` to `dst` in userspace with VEH fault recovery.
/// Caller must have called [`ensure_installed`] outside `watch::GUARDS`, opened
/// any write guards covering `[dst, dst + len)`, and blocked concurrent view
/// remaps (`watch::title_memory_reading_now`). Returns `false` if any page
/// faulted so the caller can fall back to `host::write_mapped`.
#[inline]
#[track_caller]
pub(crate) fn write_in_place(dst: *mut u8, src: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        copy_sites::caller(std::panic::Location::caller().file(), len);
        unsafe { read_in_place(dst, src, len) == 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, src, len);
        false
    }
}

/// Since the last frame-rate line, reads of title memory that went through
/// the kernel, by why, as (reads, bytes): 0 into title memory (a title
/// buffer copy), 1 unused, 2 the runtime was changing the
/// range's mapping, 3 the guards' lock was held, 4 view memory the guards
/// know but do not hold read-only now, 5 memory the guards do not keep.
pub(crate) static NOT_IN_PLACE: [[std::sync::atomic::AtomicU64; 2]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 6];

/// Counts a read the kernel does, `why` as in [`NOT_IN_PLACE`].
pub(crate) fn not_in_place(why: usize, len: usize) {
    NOT_IN_PLACE[why][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    NOT_IN_PLACE[why][1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How a copy or fill step's first read of title memory went
/// ([`step`]); the index of a row of [`STEPS`].
pub(crate) mod how {
    /// In place: views the runtime mapped show every byte ([`super::read`]).
    pub(crate) const VIEWS: u8 = 0;
    /// In place by the guards' rule (blocks read-only by our hand).
    pub(crate) const GUARDS: u8 = 1;
    /// Done on the card (`host::copy_late`, `host::fill_late`): no
    /// read on the CPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = 2;
    /// Through the kernel: the destination is title memory (a title buffer
    /// copy on the CPU), which is only written through it.
    pub(crate) const TITLE_DST: u8 = 3;
    /// Through the kernel: views do not show every byte and the guards'
    /// rule says no.
    pub(crate) const NOT_SHOWN: u8 = 4;
    /// Through the kernel: the runtime was changing the range's mapping.
    pub(crate) const CHANGING: u8 = 5;
    /// Through the kernel: the copy in place faulted (expected never).
    pub(crate) const FAULTED: u8 = 6;
    /// In place: the source lies whole in a heap of the title's committed
    /// at its reservation, for the run ([`super::read`]).
    pub(crate) const HEAPS: u8 = 7;
    /// No read of title memory (nothing to copy, or a diagnostics copy
    /// mode).
    pub(crate) const NONE: u8 = 8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 9;
}

/// Outside a step.
const NOT_STEP: u8 = u8::MAX;

thread_local! {
    /// In a copy or fill step: [`how::NONE`] until its first read says how
    /// it went; [`NOT_STEP`] outside one.
    static STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(NOT_STEP) };
}

/// While it lives, reads of title memory on this thread are a copy or
/// fill step's ([`step`]).
pub(crate) struct Step(());

impl Step {
    /// How the step's first read went ([`how`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn how(&self) -> u8 {
        STEP.with(|s| s.get())
    }
}

impl Drop for Step {
    fn drop(&mut self) {
        STEP.with(|s| s.set(NOT_STEP));
    }
}

/// Reads of title memory on this thread are a copy or fill step's until
/// what it returns is dropped.
pub(crate) fn step() -> Step {
    STEP.with(|s| s.set(how::NONE));
    Step(())
}

/// Notes how a read went, if it is a step's first.
pub(crate) fn step_read(how: u8) {
    STEP.with(|s| {
        if s.get() == how::NONE {
            s.set(how);
        }
    });
}

/// Diagnostics: copy and fill steps since the last line, by producer
/// (`crate::host::StepFrom`) and [`how`] their first read went, as
/// (steps, bytes).
#[cfg(feature = "diagnostics")]
static STEPS: [[[std::sync::atomic::AtomicU64; 2]; how::N]; crate::host::StepFrom::N] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; how::N] }; crate::host::StepFrom::N];

/// Diagnostics: counts a step of `from` of `len` bytes that went `how`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(from: crate::host::StepFrom, how: u8, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let row = &STEPS[from as usize][usize::from(how).min(how::N - 1)];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(len as u64, Relaxed);
}

/// Diagnostics: the steps' lines, one per producer that made steps, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    for from in crate::host::StepFrom::ALL {
        let r: Vec<[f64; 2]> = STEPS[from as usize]
            .iter()
            .map(|r| [r[0].swap(0, Relaxed) as f64 / frames, r[1].swap(0, Relaxed) as f64 / 1e6 / frames])
            .collect();
        let (steps, mb) = r.iter().fold((0.0, 0.0), |(n, b), r| (n + r[0], b + r[1]));
        if steps == 0.0 {
            continue;
        }
        let kernel: f64 = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
            .iter()
            .map(|&h| r[usize::from(h)][0])
            .sum();
        let f = |h: u8| {
            let r = r[usize::from(h)];
            format!("{:.0} ({:.2} MB)", r[0], r[1])
        };
        tracing::debug!(
            "  copy and fill steps per frame, {}: {steps:.0} steps, {mb:.2} MB; in place by the runtime's views {}, \
             by the guards' rule {}, in a heap committed at its reservation {}; on the card {}; through the kernel {kernel:.0}: the destination title memory {}, \
             views not showing every byte {}, the runtime changing the mapping {}, the copy in place faulted {}; \
             no read {}",
            from.name(),
            f(how::VIEWS),
            f(how::GUARDS),
            f(how::HEAPS),
            f(how::CARD),
            f(how::TITLE_DST),
            f(how::NOT_SHOWN),
            f(how::CHANGING),
            f(how::FAULTED),
            f(how::NONE),
        );
    }
}

#[repr(align(16))]
pub(crate) struct Aligned16(pub(crate) [u8; 16]);

#[cfg(target_arch = "x86_64")]
fn is_committed_readable_non_guard(src: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS,
        PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    const READABLE: u32 = PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY;
    let (Some(end), Some(region)) = (src.checked_add(len), crate::watch::region(src)) else {
        return false;
    };
    let base = region.BaseAddress as usize;
    region.State == MEM_COMMIT
        && region.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0
        && region.Protect & READABLE != 0
        && src >= base
        && base.checked_add(region.RegionSize).is_some_and(|region_end| end <= region_end)
}

/// Reads 16 bytes from 16-byte aligned `src` into 16-byte aligned `dst` with a single aligned
/// `movdqa` load under the VEH backstop (Intel SDM §11.1.1 16-byte atomic load guarantee).
/// When `own_memory` is `false` (a placed heap not owned by our `Memory::zeroed`), requires the
/// range to satisfy the same committed / non-`PAGE_GUARD` readability contract as [`read`]
/// (`in_committed_heap` or `titleviews::shown`/`watch::read_only_why` under
/// `title_memory_reading_now`) before touching `src`, preventing `STATUS_GUARD_PAGE_VIOLATION`.
pub(crate) fn read_16_aligned_safe(src: *const u8, dst: &mut Aligned16, own_memory: bool) -> bool {
    if src.is_null() || !(src as usize).is_multiple_of(16) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        install();
        if !own_memory && !is_committed_readable_non_guard(src as usize, 16) {
            return false;
        }
        // SAFETY: both `src` and `dst` are 16-byte aligned; `own_memory` is our own committed
        // `Memory::zeroed` heap and placed heaps passed `VirtualQuery` (`MEM_COMMIT`, readable,
        // non-`PAGE_GUARD`, full 16 B in region); VEH backstop handles any concurrent unmap.
        unsafe { larp_read_16_safe(dst.0.as_mut_ptr(), src) == 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = own_memory;
        crate::host::read_into(src, &mut dst.0)
    }
}

/// Optional, coherent descriptor reads use the already-installed VEH for
/// concurrent unmapping. Only call for a proven nonguarded range.
#[cfg(target_arch = "x86_64")]
pub(crate) fn read_16_committed(src: u64) -> Option<[u32; 4]> {
    if src == 0 || !src.is_multiple_of(16) || !ALIGNED_READ_READY.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    let mut out = Aligned16([0; 16]);
    // SAFETY: both operands are aligned, and the installed VEH returns an
    // error if the source mapping disappeared.
    let read = unsafe { larp_read_16_safe(out.0.as_mut_ptr(), src as *const u8) };
    (read == 0).then(|| std::array::from_fn(|i| {
        u32::from_le_bytes(out.0.as_chunks::<4>().0[i])
    }))
}

/// Software-prefetches the leading cache lines of `[src, src + len)` into L1d
/// (`_MM_HINT_T0`) so batch copy loops overlap DDR5/L3 load latency across items.
///
/// On x86-64, `PREFETCHT0` is a fault-free architectural hint that never traps,
/// faults, or consumes `PAGE_GUARD` on unmapped or protected pages.
#[inline(always)]
pub(crate) fn prefetch_range(src: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: `_mm_prefetch` emits `prefetcht0`, a read hint that never faults on any
        // virtual address and never sets PTE Dirty bits (a TLB walk on mapped pages may set
        // PTE Accessed bits only); `wrapping_add` avoids pointer-in-bounds preconditions.
        unsafe {
            _mm_prefetch(src.cast::<i8>(), _MM_HINT_T0);
            if len <= 64 {
                _mm_prefetch(src.wrapping_add(len - 1).cast::<i8>(), _MM_HINT_T0);
            } else if len <= 128 {
                _mm_prefetch(src.wrapping_add(64).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(src.wrapping_add(len - 1).cast::<i8>(), _MM_HINT_T0);
            } else {
                _mm_prefetch(src.wrapping_add(64).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(src.wrapping_add(128).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(
                    src.wrapping_add((len - 1).min(192)).cast::<i8>(),
                    _MM_HINT_T0,
                );
                // Hardware stream prefetchers stop at 4 KiB virtual page boundaries;
                // pre-trigger the next 4 KiB page's dTLB walk + DRAM activate when straddling.
                let page_off = (src as usize) & 4095;
                if len > 4096 - page_off {
                    _mm_prefetch(src.wrapping_add(4096 - page_off).cast::<i8>(), _MM_HINT_T0);
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = src;
    }
}

/// An exact-width kernel selected once for a fed-heap writer. Selection alone
/// grants no access. The caller must hold the live endpoint capabilities:
/// `select_raw` is valid ONLY for proven permanently committed, non-WC,
/// non-guard storage (`in_committed_heap`); view-backed fed heaps MUST use
/// `select_protected` (VEH-covered assembly routines).
pub(crate) struct FedKernel {
    func: unsafe fn(*const u8, *mut u8, usize) -> bool,

    raw: bool,
}

impl FedKernel {
    pub(crate) fn select_raw() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && crate::w4::guest_read_fast() {
            return Self {
                func: copy_fed_avx2,

                raw: true,
            };
        }
        Self {
            func: copy_fed_scalar,

            raw: true,
        }
    }

    pub(crate) fn select_protected() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            install();
            if std::arch::is_x86_feature_detected!("avx2") && crate::w4::guest_read_fast() {
                return Self {
                    func: copy_fed_protected_fast,

                    raw: false,
                };
            }
            return Self {
                func: copy_fed_protected_scalar,

                raw: false,
            };
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                func: copy_fed_protected_unavail,

                raw: false,
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_raw(&self) -> bool {
        self.raw
    }

    /// # Safety
    /// The destination is live, writable and owned by this issuer, the byte
    /// ranges do not overlap, and when `self.raw` is true the entire source
    /// range is permanently committed, readable, non-guard memory.
    #[inline]
    pub(crate) unsafe fn copy(&self, src: *const u8, dst: *mut u8, len: usize) -> bool {
        // SAFETY: Selection checked CPU features / VEH installation, and caller holds capabilities.
        let ok = unsafe { (self.func)(src, dst, len) };
        copy_sites::note(copy_sites::Site::FedDirect, self.raw, len);
        ok
    }
}

unsafe fn copy_fed_scalar(src: *const u8, dst: *mut u8, len: usize) -> bool {
    // SAFETY: The caller certified both non-overlapping permanently committed live ranges.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_fed_avx2(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use std::arch::x86_64::*;
    let whole = len & !31;
    // SAFETY: Each unaligned vector stays within the full-width prefix of committed storage.
    unsafe {
        for at in (0..whole).step_by(32) {
            let bytes = _mm256_loadu_si256(src.add(at).cast());
            _mm256_storeu_si256(dst.add(at).cast(), bytes);
        }
        std::ptr::copy_nonoverlapping(src.add(whole), dst.add(whole), len - whole);
    }
    true
}

#[cfg(target_arch = "x86_64")]
unsafe fn copy_fed_protected_fast(src: *const u8, dst: *mut u8, len: usize) -> bool {
    crate::w4::guest_read(len, true);
    // SAFETY: VEH is installed by `select_protected`, and `dst` is writable for `len` bytes.
    unsafe { cached_copy(dst, src, len, true) == 0 }
}

#[cfg(target_arch = "x86_64")]
unsafe fn copy_fed_protected_scalar(src: *const u8, dst: *mut u8, len: usize) -> bool {
    crate::w4::guest_read(len, false);
    // SAFETY: VEH is installed by `select_protected`, and `dst` is writable for `len` bytes.
    unsafe { cached_copy(dst, src, len, false) == 0 }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn copy_fed_protected_unavail(_src: *const u8, _dst: *mut u8, _len: usize) -> bool {
    false
}

mod copy_sites {
    use std::sync::{Once, OnceLock};
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy)]
    pub(super) enum Site {
        FedDirect,
        Heapfeed,
        HostUpload,
        RtBvh,
        ShadowStore,
        Other,
        P3Audit,
    }

    #[derive(Clone, Copy)]
    pub(super) enum Origin {
        Caller(&'static str),
        Site(Site),
    }

    const NAMES: [&str; 7] = ["fed_direct", "heapfeed", "host_upload", "rt_bvh", "shadow_store", "other", "p3_audit"];
    static COUNTS: [[AtomicU64; 4]; NAMES.len()] =
        [const { [const { AtomicU64::new(0) }; 4] }; NAMES.len()];

    const PERIOD: u64 = 500_000;
    static CALLS: AtomicU64 = AtomicU64::new(0);

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("LARP_SAFECOPY_SITES").as_deref() == Ok("1"))
    }

    pub(super) fn engage() -> bool {
        if !enabled() {
            return false;
        }
        static BANNER: Once = Once::new();
        if !BANNER.is_completed() && tracing::enabled!(tracing::Level::INFO) {
            BANNER.call_once(|| tracing::info!("safecopy: per-site counters enabled (LARP_SAFECOPY_SITES=1)"));
        }
        true
    }

    pub(super) fn caller(file: &str, len: usize) {
        if !engage() {
            return;
        }
        let site = match file.rsplit_once(['/', '\\']).map_or(file, |(_, name)| name) {
            "heapfeed.rs" => Site::Heapfeed,
            "host.rs" | "fillclose.rs" => Site::HostUpload,
            "rt.rs" | "opt.rs" | "bvh.rs" => Site::RtBvh,
            "shadow.rs" => Site::ShadowStore,
            _ => Site::Other,
        };
        add(site, false, len);
    }

    pub(super) fn note(site: Site, fast: bool, len: usize) {
        if engage() {
            add(site, fast, len);
        }
    }

    pub(super) fn from(origin: Origin, len: usize) {
        match origin {
            Origin::Caller(file) => caller(file, len),
            Origin::Site(site) => note(site, false, len),
        }
    }

    #[cfg(test)]
    pub(super) fn protected(name: &str) -> (u64, u64) {
        let site = NAMES.iter().position(|&n| n == name).expect("known copy site");
        (COUNTS[site][0].load(Ordering::Relaxed), COUNTS[site][1].load(Ordering::Relaxed))
    }

    fn add(site: Site, fast: bool, len: usize) {
        let counts = &COUNTS[site as usize];
        let index = usize::from(fast) * 2;
        counts[index].fetch_add(1, Ordering::Relaxed);
        counts[index + 1].fetch_add(len as u64, Ordering::Relaxed);
        let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if calls.is_multiple_of(PERIOD) {
            report("periodic");
        }
    }

    pub(super) fn report(phase: &'static str) {
        if !engage() {
            return;
        }
        for (site, counts) in NAMES.iter().zip(&COUNTS) {
            let [protected, protected_bytes, checked, checked_bytes] =
                counts.each_ref().map(|n| n.load(Ordering::Relaxed));
            tracing::info!(phase, site, protected, protected_bytes, checked, checked_bytes, "safecopy_sites");
        }
    }
    #[cfg(test)]
    pub(super) mod tests {
        use super::*;
        use std::sync::{Arc, Mutex};
        use tracing::span::{Attributes, Id, Record};
        use tracing::{Event, Metadata, Subscriber};

        pub(in crate::safecopy) struct Capture(pub(in crate::safecopy) Arc<Mutex<Vec<String>>>);

        impl Subscriber for Capture {
            fn enabled(&self, _: &Metadata<'_>) -> bool { true }
            fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}

            fn event(&self, event: &Event<'_>) {
                struct Fields(String);
                impl tracing::field::Visit for Fields {
                    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                        use std::fmt::Write;
                        let _ = write!(self.0, "{}={value:?} ", field.name());
                    }
                }
                let mut fields = Fields(String::new());
                event.record(&mut fields);
                self.0.lock().unwrap().push(fields.0);
            }
        }

        #[test]
        fn fast_path_banners_are_once_only_and_shutdown_reports_all_counters() {
            use crate::perf_flags as flags;
            for value in [None, Some("0"), Some("off"), Some("false")] {
                crate::cardmem::isolated_gpu_test_env(
                    concat!(module_path!(), "::fast_path_banners_are_once_only_and_shutdown_reports_all_counters"),
                    None,
                    &[
                        (flags::SAFECOPY_AVX512, None),
                        (flags::PIPELINE_READY_FAST, value),
                        (flags::PLACED_BUFFER_FAST, None),
                    ],
                    || {
                        if std::env::var(flags::PIPELINE_READY_FAST).ok().as_deref() != value {
                            return;
                        }
                        let ready_on = value.is_none();
                        let captured = Arc::new(Mutex::new(Vec::new()));
                        tracing::subscriber::with_default(Capture(captured.clone()), || {
                            assert!(!flags::safecopy_avx512());
                            assert_eq!(flags::pipeline_ready_fast(), ready_on);
                            assert!(flags::placed_buffer_fast());
                            flags::log_fast_path_stats();
                        });
                        let events = captured.lock().unwrap();
                        let ready_banner = format!(
                            "perf: LARP_PIPELINE_READY_FAST enabled={ready_on} requested={ready_on} (default on)"
                        );
                        let ready_counters = format!(
                            "pipeline_ready_fast: enabled={ready_on} fast_hits=0 slow_checks=0 pointer_hits=0"
                        );
                        for expected in [
                            "perf: LARP_SAFECOPY_AVX512 enabled=false",
                            &ready_banner,
                            "perf: LARP_PLACED_BUFFER_FAST enabled=true requested=true (default on)",
                            "safecopy_avx512: enabled=false hits=0 bytes=0 short_or_avx2=0 veh_faults=0",
                            &ready_counters,
                            "placed_buffer_fast: enabled=true fast_hits=0 fallbacks=0",
                        ] {
                            assert_eq!(events.iter().filter(|s| s.contains(expected)).count(), 1, "{events:?}");
                        }
                    },
                );
            }
        }

        #[test]
        fn safecopy_sites_engage_and_log_periodic_and_shutdown_counts() {
            const CHILD: &str = "LARP_TEST_SAFECOPY_SITES_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let name = concat!(module_path!(), "::safecopy_sites_engage_and_log_periodic_and_shutdown_counts")
                    .split_once("::").unwrap().1;
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name, "--nocapture"])
                    .env(CHILD, "1").env("LARP_SAFECOPY_SITES", "1")
                    .output().unwrap();
                assert!(result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                    "{}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr));
                return;
            }

            let captured = Arc::new(Mutex::new(Vec::new()));
            tracing::subscriber::with_default(Capture(captured.clone()), || {
                assert!(engage());
                CALLS.store(PERIOD - 1, Ordering::Relaxed);
                caller("crates/larp-gpu/src/heapfeed.rs", 37);
                caller("crates/larp-gpu/src/heapfeed.rs", 11);
                report("shutdown");
            });
            let events = captured.lock().unwrap();
            assert!(events[0].contains("safecopy: per-site counters enabled (LARP_SAFECOPY_SITES=1)"));
            assert_eq!(events.iter().filter(|s| s.contains("per-site counters enabled")).count(), 1);
            for (phase, calls, bytes) in [("periodic", 1, 37), ("shutdown", 2, 48)] {
                assert!(events.iter().any(|s| s.contains(&format!("phase=\"{phase}\""))
                    && s.contains("site=\"heapfeed\"")
                    && s.contains(&format!("protected={calls} protected_bytes={bytes}"))), "{events:?}");
            }
        }
    }

}

#[cfg(test)]
pub(crate) fn copy_site_protected(name: &str) -> (u64, u64) {
    copy_sites::protected(name)
}

pub(crate) fn copy_sites_engaged() -> bool {
    copy_sites::engage()
}

pub(crate) fn report_copy_sites(phase: &'static str) {
    copy_sites::report(phase);
}

#[inline]
pub(crate) fn copy_known_direct(src: *const u8, dst: *mut u8, len: usize) -> bool {
    copy_sites::note(copy_sites::Site::FedDirect, false, len);
    protected_copy_known(src, dst, len)
}

/// Copies `len` bytes of title memory at `src` to `dst` with the routine's
/// one instruction and nothing asked first: for a source the caller knows
/// committed (the fed heap's memory, `crate::heapfeed`, shown whole by the
/// runtime's views when its card buffer was made, and reserved for the
/// run), or for one that may be gone, where a failed read is the answer
/// (a piece's system copy in the streaming allocator's arena, read by the
/// rectangle expansion at submission: `crate::draw`). False if a page
/// faulted (the vectored handler's backstop; part of `dst` may be
/// written): the caller then reads through the kernel or gives up. `dst`
/// is mapped writable memory of ours of `len` bytes.
#[track_caller]
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    copy_sites::caller(std::panic::Location::caller().file(), len);
    protected_copy_known(src, dst, len)
}

#[inline]
fn protected_copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    if crate::regions::meets_guarded(src as usize, len) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        install();
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; a fault reading the source goes to the failure return.
        unsafe { read_in_place(dst, src, len) == 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

/// Streaming non-temporal variant of [`copy_known`] for large ReBAR WC / bulk
/// write-back transfers (`>= 4 KiB` uses AVX-512 `vmovntdq zmm` when supported,
/// else AVX2 `vmovntdq ymm`). Callers MUST issue `_mm_sfence()` before
/// publishing the destination bytes to the GPU or other threads.
#[track_caller]
pub(crate) fn copy_known_stream(src: *const u8, dst: *mut u8, len: usize) -> bool {
    copy_sites::caller(std::panic::Location::caller().file(), len);
    if crate::regions::meets_guarded(src as usize, len) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        install();
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; a fault reading the source goes to the failure return.
        unsafe { read_in_place_stream(dst, src, len) == 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` in place; false if
/// it did not (the source is not known readable, the runtime is changing
/// the range's mapping, or reads in place are off): the caller then reads
/// through the kernel. `dst` is mapped writable memory of ours of `len`
/// bytes.
///
/// A source that views the runtime mapped show whole is read in place,
/// whoever reads it. The guards' rule
/// ([`crate::watch::read_only_why`]) knows readable only what they made
/// read-only themselves; memory nothing guards would go to the kernel. A
/// view the runtime mapped and told of (`crate::titleviews::title_memory_view`) is
/// committed (`xmem` commits a reserved section's pages before it tells;
/// under Wine the section is committed whole) and read-write, or read-only
/// by the guards' hand; it stays so until the runtime changes the mapping,
/// which it does only under [`crate::watch::title_memory_remapping`] and
/// after taking the view out of the table
/// ([`crate::watch::title_memory_remapped`]). The read holds
/// [`crate::watch::title_memory_reading_now`] across the question and the
/// copy, so a view found there stays mapped until the bytes are read.
///
/// What it assumes, as the guards do: the title changes view memory's
/// mapping and protection only through the runtime. If not, the copy
/// faults, the vectored handler sends it to the failure return, and the
/// kernel reads the range (counted as "the copy faulted").
#[track_caller]
pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_from(src, dst, len, copy_sites::Origin::Caller(std::panic::Location::caller().file()))
}

fn read_from(src: *const u8, dst: *mut u8, len: usize, origin: copy_sites::Origin) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        install();
        let Some((taken, _held)) = readable_in_place(src as usize, len) else {
            return false;
        };
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; the source's pages are committed and read-only by our
        // hand, or shown by views the runtime mapped committed, and stay
        // committed while `_held` is held.
        copy_sites::from(origin, len);
        let done = crate::vmcalls::timed(
            || unsafe { read_in_place(dst, src, len) } == 0,
            |_| crate::vmcalls::Vm::ReadInPlace,
        );
        step_read(if done { taken } else { how::FAULTED });
        done
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len, origin);
        false
    }
}

/// Fallible exact-length read of arbitrary guest/title memory into `dst`:
/// uses the in-place VEH-protected path when certified readable and non-guard,
/// and otherwise validates via `ReadProcessMemory` without faulting or
/// stripping `PAGE_GUARD` bits.
pub(crate) fn read_exact_for_p3_audit(src: usize, dst: &mut [u8]) -> bool {
    let origin = copy_sites::Origin::Site(copy_sites::Site::P3Audit);
    if dst.is_empty() {
        return true;
    }
    if src == 0 || src.checked_add(dst.len()).is_none() {
        return false;
    }
    if read_from(src as *const u8, dst.as_mut_ptr(), dst.len(), origin) {
        return true;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if !kernel_may_read(src, dst.len()) {
            return false;
        }
        let mut done = 0usize;
        // SAFETY: `dst` is valid writable memory of `dst.len()` bytes; the
        // kernel validates `src` without raising an exception.
        unsafe {
            ReadProcessMemory(GetCurrentProcess(), src as *const _, dst.as_mut_ptr().cast(), dst.len(), &mut done) != 0
                && done == dst.len()
        }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
fn unguarded(src: usize, len: usize, kind: ProbeKind) -> bool {
    let Some(end) = src.checked_add(len) else {
        return false;
    };
    let mut at = src;
    while at < end {
        let info = probe(at, kind);
        if at == src && matches!(kind, ProbeKind::Unregistered) {
            miss_log::observe(src, len, info.as_ref());
        }
        let Some(region) = info else {
            return false;
        };
        let Some(next) = readable_end(at, &region) else {
            return false;
        };
        at = next;
    }
    true
}

#[cfg(windows)]
pub(crate) fn kernel_may_read(src: usize, len: usize) -> bool {
    kernel_may_read_in(src, len, larp_core::large_pages::mimalloc_arena)
}

#[cfg(windows)]
#[inline]
fn kernel_may_read_in(
    src: usize,
    len: usize,
    arena: impl FnOnce() -> Option<larp_core::large_pages::MimallocArena>,
) -> bool {
    if crate::regions::meets_guarded(src, len) {
        return unguarded(src, len, ProbeKind::Guarded);
    }
    if crate::wcdemand::overlaps_sparse(src, len) {
        return unguarded(src, len, ProbeKind::Guarded);
    }
    if crate::regions::in_committed_heap(src, len) {
        note_kernel_read(2);
        return true;
    }
    unguarded_cached(src, len, arena)
}

#[cfg(windows)]
#[derive(Clone, Copy)]
enum ProbeKind {
    Guarded,
    Refill,
    Unregistered,
}

#[cfg(windows)]
static UMA_KERNEL_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

#[cfg(windows)]
fn note_kernel_read(kind: usize) {
    if crate::perf_flags::uma_census_armed() {
        UMA_KERNEL_READS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(windows)]
pub(crate) fn uma_kernel_reads() -> [u64; 6] {
    UMA_KERNEL_READS.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(windows)]
use windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION;

#[cfg(windows)]
fn probe(at: usize, kind: ProbeKind) -> Option<MEMORY_BASIC_INFORMATION> {
    #[cfg(test)]
    kernel_probes::PROBES.with(|n| n.set(n.get() + 1));
    if crate::perf_flags::uma_census_armed() {
        use std::sync::atomic::Ordering::Relaxed;
        UMA_KERNEL_READS[0].fetch_add(1, Relaxed);
        match kind {
            ProbeKind::Refill => { UMA_KERNEL_READS[3].fetch_add(1, Relaxed); }
            ProbeKind::Unregistered => { UMA_KERNEL_READS[4].fetch_add(1, Relaxed); }
            ProbeKind::Guarded => {}
        }
    }
    crate::watch::region(at)
}

#[cfg(windows)]
fn readable_end(at: usize, region: &MEMORY_BASIC_INFORMATION) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
    let next = (region.BaseAddress as usize).checked_add(region.RegionSize)?;
    (region.State == MEM_COMMIT && region.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0 && at < next)
        .then_some(next)
}

#[cfg(windows)]
fn unguarded_cached(src: usize, len: usize, arena: impl FnOnce() -> Option<larp_core::large_pages::MimallocArena>) -> bool {
    use windows_sys::Win32::System::Memory::MEM_IMAGE;
    let Some(end) = src.checked_add(len) else {
        return false;
    };
    let epoch = crate::regions::layout_epoch();
    if kernel_probes::READABLE.with(|cell| cell.borrow().covers(src, end, epoch)) {
        note_kernel_read(1);
        return true;
    }
    // The pinned mimalloc arena is wholly committed as MEM_LARGE_PAGES.
    // Normal allocator segments can contain gaps or guards; only trust an
    // exact live payload from those segments.
    if arena().is_some_and(|a| {
        a.contains(src) && len.max(1) <= a.len - (src - a.base)
    }) || crate::regions::in_live_read_source(src, len) {
        note_kernel_read(5);
        return true;
    }
    let image = crate::title_address::in_title_image(src, len);
    let Some((base, stop)) = image.or_else(|| crate::regions::reservation_holding(src, len)) else {
        return unguarded(src, len, ProbeKind::Unregistered);
    };
    kernel_probes::READABLE.with(|cell| {
        let mut known = cell.borrow_mut();
        let mut at = src;
        while at < end {
            if let Some(upto) = known.upto(at, epoch) {
                at = upto;
                continue;
            }
            let Some(region) = probe(at, ProbeKind::Refill) else {
                return false;
            };
            let Some(next) = readable_end(at, &region) else {
                return false;
            };
            if image.is_none() || (region.Type == MEM_IMAGE && region.AllocationBase as usize == base) {
                let from = (region.BaseAddress as usize).max(base);
                known.keep(from, next.min(stop), epoch);
            }
            at = next;
        }
        true
    })
}

#[cfg(windows)]
mod miss_log {
    use super::MEMORY_BASIC_INFORMATION;
    use std::sync::{Mutex, OnceLock};

    const LIMIT: usize = 8;

    #[derive(Default)]
    struct Misses {
        keys: [Option<usize>; LIMIT],
    }

    impl Misses {
        fn remember(&mut self, key: usize) -> bool {
            if self.keys.contains(&Some(key)) {
                return false;
            }
            let Some(slot) = self.keys.iter_mut().find(|slot| slot.is_none()) else {
                return false;
            };
            *slot = Some(key);
            true
        }
    }

    #[cold]
    pub(super) fn observe(src: usize, len: usize, info: Option<&MEMORY_BASIC_INFORMATION>) {
        static ON: OnceLock<bool> = OnceLock::new();
        static SEEN: Mutex<Misses> = Mutex::new(Misses { keys: [None; LIMIT] });
        if !*ON.get_or_init(|| {
            crate::perf_flags::uma_census() || std::env::var("LARP_SAFECOPY_MISS_LOG").as_deref() == Ok("1")
        }) {
            return;
        }
        let key = info.map_or(src & !4095, |m| {
            if m.AllocationBase.is_null() { m.BaseAddress as usize } else { m.AllocationBase as usize }
        });
        if !SEEN.lock().unwrap_or_else(|e| e.into_inner()).remember(key) {
            return;
        }
        tracing::info!(
            src = format_args!("{src:#x}"),
            len,
            base_address = info.map(|m| m.BaseAddress as usize),
            region_size = info.map(|m| m.RegionSize),
            mem_type = info.map(|m| m.Type),
            protect = info.map(|m| m.Protect),
            allocation_base = info.map(|m| m.AllocationBase as usize),
            title_offset = format_args!("{:#x}", crate::title_address::title_offset(src)),
            "safecopy: unregistered kernel-read source"
        );
    }
}

#[cfg(windows)]
mod kernel_probes {
    use std::cell::RefCell;

    const SLOTS: usize = 16;

    #[derive(Default)]
    pub(super) struct Readable {
        spans: [(usize, usize, u64); SLOTS],
        next: usize,
    }

    impl Readable {
        pub(super) fn upto(&self, at: usize, epoch: u64) -> Option<usize> {
            self.spans
                .iter()
                .find(|&&(from, to, seen)| seen == epoch && from <= at && at < to)
                .map(|&(_, to, _)| to)
        }

        pub(super) fn covers(&self, from: usize, to: usize, epoch: u64) -> bool {
            let mut at = from;
            while at < to {
                let Some(upto) = self.upto(at, epoch) else {
                    return false;
                };
                at = upto;
            }
            true
        }

        pub(super) fn keep(&mut self, from: usize, to: usize, epoch: u64) {
            if from >= to {
                return;
            }
            self.spans[self.next] = (from, to, epoch);
            self.next = (self.next + 1) % SLOTS;
        }
    }

    thread_local! {
        #[cfg(test)]
        pub(super) static PROBES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        pub(super) static READABLE: RefCell<Readable> = RefCell::new(Readable::default());
    }
}

#[cfg(all(test, windows))]
pub(crate) fn kernel_probes_here() -> u64 {
    kernel_probes::PROBES.with(std::cell::Cell::get)
}

#[cfg(target_arch = "x86_64")]
fn readable_in_place(at: usize, len: usize) -> Option<(u8, Option<crate::watch::Reading>)> {
    // Never touch a known `PAGE_GUARD` reservation in user-mode assembly.
    if crate::regions::meets_guarded(at, len) {
        return None;
    }
    if crate::wcdemand::overlaps_sparse(at, len) {
        return None;
    }
    // A heap the title committed at its reservation: no view of the
    // runtime's, so nothing there is remapped or guarded and neither is
    // asked.
    if crate::regions::in_committed_heap(at, len) {
        return Some((how::HEAPS, None));
    }
    // While the runtime cannot change what the range shows; if it is
    // changing it now, the kernel reads it (and waits for it there).
    let Some(held) = crate::watch::title_memory_reading_now(at, len) else {
        not_in_place(2, len);
        step_read(how::CHANGING);
        return None;
    };
    // A source that views the runtime mapped show whole, asked while
    // the mapping holds still: a step's or any other reader's.
    if crate::titleviews::shown(at, len) {
        return Some((how::VIEWS, Some(held)));
    }
    // Known readable, asked while the mapping holds still.
    let why = crate::watch::read_only_why(at, len);
    if why != 0 {
        not_in_place(2 + usize::from(why), len);
        step_read(how::NOT_SHOWN);
        return None;
    }
    Some((how::GUARDS, Some(held)))
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    static DISPATCH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn write_in_place_faults_cleanly_under_our_write_both_scalar_and_avx2() {
        let _guard = DISPATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        ensure_installed();
        // SAFETY: allocates a private 64 KiB `PAGE_NOACCESS` region and frees it at end of test.
        let noaccess = unsafe { VirtualAlloc(std::ptr::null(), 64 << 10, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS) } as *mut u8;
        assert!(!noaccess.is_null(), "VirtualAlloc PAGE_NOACCESS failed");
        let rw = unsafe { VirtualAlloc(std::ptr::null(), 64 << 10, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!rw.is_null(), "VirtualAlloc PAGE_READWRITE failed");

        // Trigger watch VEH installation outside our_write so both on_write and on_gap can fire.
        let _remap = crate::watch::title_memory_remapping(noaccess as usize, 64 << 10);
        drop(_remap);

        let small_src = [0xA5u8; 32];
        let large_src = [0x5Au8; 256];

        // Writing into PAGE_NOACCESS while `our_write` holds `GUARDS` MUST return false
        // (handled by `safecopy::on_fault`, skipped by `watch::on_write`/`on_gap`) and never deadlock.
        let (small_ok, large_ok) = crate::watch::our_write(noaccess as usize, 64 << 10, || {
            let a = write_in_place(noaccess, small_src.as_ptr(), small_src.len());
            let b = write_in_place(noaccess, large_src.as_ptr(), large_src.len());
            (a, b)
        });
        assert!(!small_ok, "scalar (<64B) write_in_place into PAGE_NOACCESS must fault cleanly");
        assert!(!large_ok, "AVX2 (>=64B) write_in_place into PAGE_NOACCESS must fault cleanly");

        // Writing into writable memory succeeds on both scalar and AVX2 paths.
        let (rw_small, rw_large) = crate::watch::our_write(rw as usize, 64 << 10, || {
            let a = write_in_place(rw, small_src.as_ptr(), small_src.len());
            let b = write_in_place(unsafe { rw.add(64) }, large_src.as_ptr(), large_src.len());
            (a, b)
        });
        assert!(rw_small);
        assert!(rw_large);
        unsafe {
            assert_eq!(std::slice::from_raw_parts(rw, 32), &small_src);
            assert_eq!(std::slice::from_raw_parts(rw.add(64), 256), &large_src);
            VirtualFree(noaccess.cast(), 0, MEM_RELEASE);
            VirtualFree(rw.cast(), 0, MEM_RELEASE);
        }
    }

    const PAGE: usize = 4096;

    struct Fenced {
        base: *mut u8,
        pages: usize,
    }

    impl Fenced {
        fn new(pages: usize) -> Self {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
            };
            let all = (pages + 1) * PAGE;
            let base = unsafe { VirtualAlloc(std::ptr::null(), all, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
            assert!(!base.is_null());
            let mut old = 0;
            assert!(unsafe { VirtualProtect(base.add(pages * PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old) } != 0);
            Self { base, pages }
        }

        fn ending(&self, len: usize) -> *mut u8 {
            unsafe { self.base.add(self.pages * PAGE - len) }
        }

        fn open(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.base, self.pages * PAGE) }
        }
    }

    impl Drop for Fenced {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            unsafe { VirtualFree(self.base.cast(), 0, MEM_RELEASE) };
        }
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(131) >> 3) as u8 ^ 0x5C).collect()
    }

    fn has_avx2() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[test]
    fn cached_avx512_threshold_masked_tails_and_veh_faults() {
        if !(has_avx2() && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("bmi2"))
        {
            eprintln!("skipping cached AVX-512 execution on unsupported CPU");
            return;
        }
        crate::cardmem::isolated_gpu_test_env(
            concat!(module_path!(), "::cached_avx512_threshold_masked_tails_and_veh_faults"),
            None,
            &[(crate::perf_flags::SAFECOPY_AVX512, Some("1")), ("LARP_W4_GUEST_READ_FAST", Some("1"))],
            || {
                ensure_installed();
                assert!(crate::perf_flags::safecopy_avx512());
                let mut src = Fenced::new(2);
                let mut dst = Fenced::new(2);
                let bytes = pattern(2 * PAGE);
                src.open().copy_from_slice(&bytes);
                let copy = |to, from, len| unsafe { read_in_place(to, from, len) };
                for len in [0, 1, 63, 255, 511] {
                    assert_eq!(copy(dst.ending(len), src.ending(len), len), 0);
                }
                crate::perf_flags::with_forced(crate::perf_flags::SAFECOPY_AVX512, false, || {
                    assert_eq!(copy(dst.base, src.base, 512), 0);
                });
                assert_eq!(CACHED_COPIES.totals(), [0, 0, 6, 0]);

                let mut hits = 0;
                let mut total = 0;
                let mut faults = 0;
                for len in (512..=575).chain([767, 768, 1025, 4095, 4096, 4097]) {
                    // Aligned destination exercises each tail mask. Ending at
                    // the fence exercises each alignment prefix instead.
                    for to in [dst.base, dst.ending(len)] {
                        let offset = to as usize - dst.base as usize;
                        dst.open().fill(0xee);
                        assert_eq!(copy(to, src.ending(len), len), 0, "len={len}");
                        let out = dst.open();
                        assert_eq!(&out[offset..offset + len], &bytes[2 * PAGE - len..]);
                        assert!(out[..offset].iter().chain(&out[offset + len..]).all(|&b| b == 0xee));
                        hits += 1;
                        total += len as u64;
                    }
                    // Last requested byte on either side is inaccessible.
                    assert_eq!(copy(dst.base, src.ending(len - 1), len), 1, "load len={len}");
                    assert_eq!(copy(dst.ending(len - 1), src.base, len), 1, "store len={len}");
                    faults += 2;
                }
                assert_eq!(CACHED_COPIES.totals(), [hits, total, 6, faults]);
            },
        );
    }

    #[test]
    fn the_fast_copy_writes_each_byte_asked_and_no_other() {
        if !has_avx2() {
            return;
        }
        let source = pattern(8192);
        let lens = (0..=700).chain([1023, 1024, 1025, 4095, 4096, 4097, 6000]);
        for len in lens {
            for dst_at in (0..40).step_by(if len > 700 { 7 } else { 1 }) {
                let src_at = (dst_at * 5 + len) % 37;
                let mut got = vec![0xEEu8; len + 96];
                let mut want = got.clone();
                want[dst_at..dst_at + len].copy_from_slice(&source[src_at..src_at + len]);
                let failed = unsafe { larp_read_in_place_fast(got.as_mut_ptr().add(dst_at), source.as_ptr().add(src_at), len) };
                assert_eq!(failed, 0);
                assert!(got == want, "len {len} dst {dst_at} src {src_at}");
            }
        }
    }

    #[test]
    fn the_fast_copy_touches_nothing_past_its_ranges_and_fails_cleanly_past_them() {
        if !has_avx2() {
            return;
        }
        ensure_installed();
        let mut from = Fenced::new(2);
        let mut to = Fenced::new(2);
        let bytes = pattern(2 * PAGE);
        from.open().copy_from_slice(&bytes);
        let mut ours = vec![0u8; 2 * PAGE + 64];
        for len in (1..=600).chain([1024, 4096, 4097, 8000]) {
            let src = from.ending(len);
            ours.fill(0xEE);
            assert_eq!(unsafe { larp_read_in_place_fast(ours.as_mut_ptr().add(3), src, len) }, 0, "len {len}");
            assert!(ours[3..3 + len] == bytes[2 * PAGE - len..], "len {len}");
            assert!(ours[..3].iter().chain(&ours[3 + len..]).all(|&b| b == 0xEE), "len {len}");
            to.open().fill(0xEE);
            let dst = to.ending(len);
            assert_eq!(unsafe { larp_read_in_place_fast(dst, bytes.as_ptr().add(1), len) }, 0, "len {len}");
            let written = to.open();
            assert!(written[2 * PAGE - len..] == bytes[1..1 + len], "len {len}");
            assert!(written[..2 * PAGE - len].iter().all(|&b| b == 0xEE), "len {len}");
            for over in [1, 9, 40] {
                let read_over = unsafe { larp_read_in_place_fast(ours.as_mut_ptr(), from.ending(len).add(over), len) };
                assert_eq!(read_over, 1, "a read {over} past the source, len {len}");
                let write_over = unsafe { larp_read_in_place_fast(to.ending(len).add(over), bytes.as_ptr(), len) };
                assert_eq!(write_over, 1, "a write {over} past the destination, len {len}");
            }
        }
    }

    #[test]
    fn read_in_place_copies_every_length_to_128_with_the_fast_copy_on_and_off() {
        let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = DISPATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ensure_installed();
        let source = pattern(512);
        for on in [false, true] {
            let was = crate::w4::set_guest_read_fast(on);
            for len in 0..=128 {
                for dst_at in [0, 1, 7, 16, 31] {
                    let src_at = (dst_at * 3 + len) % 29;
                    let mut got = vec![0xEEu8; len + 64];
                    let mut want = got.clone();
                    want[dst_at..dst_at + len].copy_from_slice(&source[src_at..src_at + len]);
                    let failed = unsafe { read_in_place(got.as_mut_ptr().add(dst_at), source.as_ptr().add(src_at), len) };
                    assert_eq!(failed, 0, "on {on} len {len}");
                    assert!(got == want, "on {on} len {len} dst {dst_at} src {src_at}");
                }
            }
            crate::w4::set_guest_read_fast(was);
        }
    }

    #[test]
    fn only_the_copy_instructions_are_in_place_rips_and_each_has_its_own_fault_return() {
        let routines = copy_routines();
        assert_eq!(routines.len(), 5);
        assert_eq!(routines[4].0, std::ptr::addr_of!(larp_read_in_place_avx512_at) as usize);
        for (at, end, fault) in routines {
            assert!(at < end && end <= fault);
            assert!(is_in_place_rip(at as u64) && is_in_place_rip(end as u64 - 1));
            assert!(!is_in_place_rip(at as u64 - 1) && !is_in_place_rip(end as u64) && !is_in_place_rip(fault as u64));
            assert_eq!([copy_fault_return(at), copy_fault_return(end - 1), copy_fault_return(end)], [Some(fault), Some(fault), None]);
        }
        assert_ne!(routines[0].2, routines[1].2);
        let read_16 = std::ptr::addr_of!(larp_read_16_safe_at) as u64;
        assert!(read_16 < std::ptr::addr_of!(larp_read_16_safe_end) as u64);
        assert!(!is_in_place_rip(read_16));
    }

    #[test]
    fn the_fast_copy_is_the_readers_copy_when_asked_and_faults_cleanly_under_our_write() {
        if !has_avx2() {
            return;
        }
        let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = DISPATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let was_stats = crate::w4::set_stats(true);
        ensure_installed();
        let mut from = Fenced::new(1);
        let mut to = Fenced::new(1);
        let bytes = pattern(PAGE);
        from.open().copy_from_slice(&bytes);
        let _remap = crate::watch::title_memory_remapping(to.base as usize, 2 * PAGE);
        drop(_remap);
        let (reads, fast) = (crate::w4::Count::GuestReads, crate::w4::Count::GuestReadsFast);
        for on in [false, true] {
            let was = crate::w4::set_guest_read_fast(on);
            let before = [crate::w4::counted(reads), crate::w4::counted(fast)];
            let mut ours = vec![0u8; PAGE];
            for len in [1, 24, 63, 64, 200, 256, 300, 1000] {
                assert!(copy_known(from.ending(len), ours.as_mut_ptr(), len));
                assert!(ours[..len] == bytes[PAGE - len..]);
                assert!(!copy_known(from.ending(len).wrapping_add(1), ours.as_mut_ptr(), len), "len {len}");
                let at = to.ending(len);
                let (over, inside) = crate::watch::our_write(to.base as usize, 2 * PAGE, || {
                    (write_in_place(at.wrapping_add(1), bytes.as_ptr(), len), write_in_place(at, bytes.as_ptr(), len))
                });
                assert!(inside && !over, "len {len}");
                assert!(to.open()[PAGE - len..] == bytes[..len]);
            }
            let counted = [crate::w4::counted(reads) - before[0], crate::w4::counted(fast) - before[1]];
            crate::w4::set_guest_read_fast(was);
            assert_eq!(counted, [32, if on { 32 } else { 0 }]);
        }
        crate::w4::set_stats(was_stats);
    }

    #[test]
    fn stage2_rrhit_cbv_guide_dims_under_guest_read_fast_and_guard_page_tail() {
        let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = DISPATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ensure_installed();

        struct GateRestore {
            was_stats: bool,
            was_fast: bool,
        }
        impl Drop for GateRestore {
            fn drop(&mut self) {
                crate::w4::set_guest_read_fast(self.was_fast);
                crate::w4::set_stats(self.was_stats);
            }
        }
        let _gate_restore = GateRestore {
            was_stats: crate::w4::set_stats(true),
            was_fast: crate::w4::set_guest_read_fast(false),
        };

        let mut fenced = Fenced::new(1);
        let base = fenced.base as usize;
        // Register the readable page in `titleviews` so `host::read_into` -> `safecopy::read`
        // takes the in-place fast copy path (`larp_read_in_place_fast` when `GUEST_READ_FAST=1`).
        struct ViewCleanup(usize, usize);
        impl Drop for ViewCleanup {
            fn drop(&mut self) {
                crate::titleviews::views_gone(self.0, self.1);
            }
        }
        crate::titleviews::title_memory_view(base, PAGE, 0x57A6_E200, 0);
        let _view_cleanup = ViewCleanup(base, PAGE);

        #[repr(align(32))]
        struct CbvSlots([[u32; 8]; 4]);
        let mut cbv_slots = CbvSlots([[0; 8]; 4]);
        let cb_handle = (&raw mut cbv_slots.0[0]) as u64;

        let bind_cbv = |addr: u64, size: u32| {
            let desc = [addr as u32, (addr >> 32) as u32, size, 0];
            crate::descriptor::create_cbv(std::ptr::null_mut(), &desc, cb_handle);
            let crate::descriptor::View::Constant(got_addr, got_size) =
                crate::descriptor::view_safe(cb_handle, true).expect("CBV recorded")
            else {
                panic!("expected View::Constant");
            };
            (got_addr, got_size)
        };

        let cases: [[f32; 2]; 3] = [[2688.0, 1560.0], [3840.0, 2160.0], [960.0, 540.0]];

        let (reads, fast) = (crate::w4::Count::GuestReads, crate::w4::Count::GuestReadsFast);
        for fast_on in [false, true] {
            crate::w4::set_guest_read_fast(fast_on);

            for dims in cases {
                let mut pair = [0u8; 8];
                pair[0..4].copy_from_slice(&dims[0].to_le_bytes());
                pair[4..8].copy_from_slice(&dims[1].to_le_bytes());

                // 1) Interior aligned CBV address: verify per-call fast-path delta directly.
                fenced.open()[64..72].copy_from_slice(&pair);
                let (addr, sz) = bind_cbv((base + 64) as u64, 256);
                let b0 = [crate::w4::counted(reads), crate::w4::counted(fast)];
                let got = crate::rrhit::read_cbv_refl_size(addr, sz);
                let d0 = [crate::w4::counted(reads) - b0[0], crate::w4::counted(fast) - b0[1]];
                assert_eq!(got, Some(dims), "interior CBV read failed (fast={fast_on})");
                if has_avx2() {
                    assert_eq!(d0, [1, u64::from(fast_on)], "interior CBV read-path delta mismatch (fast={fast_on})");
                }

                // 2) Exact guard-page tail boundary (`page_end - 8`): 8 readable bytes flush against PAGE_NOACCESS.
                fenced.open()[PAGE - 8..PAGE].copy_from_slice(&pair);
                let tail_addr = fenced.ending(8) as u64;
                let (addr, sz) = bind_cbv(tail_addr, 8);
                let b1 = [crate::w4::counted(reads), crate::w4::counted(fast)];
                let got = crate::rrhit::read_cbv_refl_size(addr, sz);
                let d1 = [crate::w4::counted(reads) - b1[0], crate::w4::counted(fast) - b1[1]];
                assert_eq!(got, Some(dims), "guard-page tail CBV read failed (fast={fast_on})");
                if has_avx2() {
                    assert_eq!(d1, [1, u64::from(fast_on)], "guard-page tail CBV read-path delta mismatch (fast={fast_on})");
                }
            }

            for over in [1usize, 4, 7, 8] {
                let bad_addr = fenced.ending(8).wrapping_add(over) as u64;
                let (addr, sz) = bind_cbv(bad_addr, 256);
                let got = crate::rrhit::read_cbv_refl_size(addr, sz);
                assert_eq!(
                    got,
                    None,
                    "straddling guard-page CBV read +{over} must fail cleanly (fast={fast_on})"
                );
                // Also verify direct `copy_known` across the guard boundary under `GUEST_READ_FAST`.
                let mut scratch = [0u8; 8];
                assert!(
                    !copy_known(bad_addr as *const u8, scratch.as_mut_ptr(), 8),
                    "copy_known +{over} must fault cleanly (fast={fast_on})"
                );
            }

            // 4) Null / undersized CBV guard rails.
            assert_eq!(crate::rrhit::read_cbv_refl_size(0, 256), None);
            assert_eq!(crate::rrhit::read_cbv_refl_size((base + 64) as u64, 7), None);
        }
    }

    #[test]
    fn prefetch_range_and_fast_copy_preserve_guard_pages_and_recover_on_fault() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        ensure_installed();

        // 3 pages: pages 0..2 RW, page 2 protected with PAGE_READWRITE | PAGE_GUARD.
        let alloc = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                3 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!alloc.is_null());
        struct GuardFree(*mut u8);
        impl Drop for GuardFree {
            fn drop(&mut self) {
                unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
            }
        }
        let _free = GuardFree(alloc);

        let bytes = pattern(2 * PAGE);
        unsafe { std::slice::from_raw_parts_mut(alloc, 2 * PAGE).copy_from_slice(&bytes) };
        let guard_page = unsafe { alloc.add(2 * PAGE) };
        let mut old = 0u32;
        assert!(
            unsafe {
                VirtualProtect(
                    guard_page.cast(),
                    PAGE,
                    PAGE_READWRITE | PAGE_GUARD,
                    &mut old,
                )
            } != 0
        );

        // 1) `prefetch_range` on null, freed (`MEM_FREE`), and directly on a `PAGE_GUARD` page
        //    must neither fault nor consume the one-shot `PAGE_GUARD` bit (runs even without AVX2).
        prefetch_range(std::ptr::null(), 0);
        prefetch_range(std::ptr::null(), 4096);
        let temp = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!temp.is_null());
        unsafe { VirtualFree(temp.cast(), 0, MEM_RELEASE) };
        prefetch_range(temp, 96);
        prefetch_range(temp, 4096);

        prefetch_range(guard_page, 64);
        prefetch_range(guard_page, 96);
        prefetch_range(guard_page, 512);

        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        let mbi_size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
        let got = unsafe { VirtualQuery(guard_page.cast(), &mut mbi, mbi_size) };
        assert_eq!(got, mbi_size);
        assert_ne!(
            mbi.Protect & PAGE_GUARD,
            0,
            "prefetch_range must not consume PAGE_GUARD"
        );

        if !has_avx2() {
            let ok = unsafe { VirtualProtect(guard_page.cast(), PAGE, PAGE_NOACCESS, &mut old) };
            assert_ne!(ok, 0);
            prefetch_range(guard_page, 96);
            return;
        }

        // 2) `prefetch_range` + fast copies (1..=8192 B, including 65..=128 and 129..=192)
        //    ending right at the PAGE_GUARD boundary must copy exact bytes and keep PAGE_GUARD.
        let mut dst = vec![0xCCu8; 2 * PAGE + 64];
        for len in [
            1usize, 64, 96, 128, 129, 160, 192, 256, 511, 512, 1024, 4096, 8192,
        ] {
            for dst_off in [0usize, 7, 19, 31] {
                dst.fill(0xCC);
                let src_end = unsafe { alloc.add(2 * PAGE - len) };
                prefetch_range(src_end, len);
                let dst_ptr = unsafe { dst.as_mut_ptr().add(dst_off) };
                let rc = unsafe { larp_read_in_place_fast(dst_ptr, src_end, len) };
                assert_eq!(rc, 0, "len={len} dst_off={dst_off}");
                assert_eq!(&dst[dst_off..dst_off + len], &bytes[2 * PAGE - len..]);
                let got = unsafe { VirtualQuery(guard_page.cast(), &mut mbi, mbi_size) };
                assert_eq!(got, mbi_size);
                assert_ne!(
                    mbi.Protect & PAGE_GUARD,
                    0,
                    "prefetch_range + fast copy len={len} dst={dst_off} touched PAGE_GUARD"
                );
            }
        }

        // 3) Switch tail fence to PAGE_NOACCESS and verify `prefetch_range` fault-freedom
        //    on `PAGE_NOACCESS` plus partial-fault recovery in `larp_read_in_place_fast`.
        assert!(unsafe { VirtualProtect(guard_page.cast(), PAGE, PAGE_NOACCESS, &mut old) } != 0);
        prefetch_range(guard_page, 64);
        prefetch_range(guard_page, 96);
        prefetch_range(guard_page, 512);
        for len in [512usize, 1024, 4096] {
            for over in [1usize, 64, 384] {
                let bad_src = unsafe { alloc.add(2 * PAGE - len + over) };
                let rc = unsafe { larp_read_in_place_fast(dst.as_mut_ptr(), bad_src, len) };
                assert_eq!(rc, 1, "VEH fault recovery failed (len={len}, over={over})");
            }
        }
    }

    #[test]
    fn read_16_safe_catches_guard_page_toctou_without_terminating() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        ensure_installed();
        let page = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!page.is_null());
        let mut old = 0u32;
        assert!(unsafe { VirtualProtect(page, PAGE, PAGE_READWRITE | PAGE_GUARD, &mut old) } != 0);
        // Simulate a concurrent VirtualProtect(PAGE_GUARD) landing after VirtualQuery:
        // calling `larp_read_16_safe` directly must catch EXCEPTION_GUARD_PAGE and return 1.
        let mut dst = Aligned16([0u8; 16]);
        let rc = unsafe { larp_read_16_safe(dst.0.as_mut_ptr(), page.cast()) };
        assert_eq!(rc, 1, "larp_read_16_safe must catch EXCEPTION_GUARD_PAGE cleanly");
        unsafe { VirtualFree(page, 0, MEM_RELEASE) };
    }

    const BLOCK: usize = 0x1_0000;

    struct Title {
        at: usize,
        len: usize,
        bytes: Vec<u8>,
    }

    impl Title {
        fn new(blocks: usize) -> Self {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            ensure_installed();
            let len = blocks * BLOCK;
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
            assert_ne!(at, 0);
            let bytes = pattern(len);
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, len) };
            Self { at, len, bytes }
        }

        fn show(&self, blocks: usize) {
            for block in 0..blocks {
                crate::titleviews::title_memory_view(self.at + block * BLOCK, BLOCK, self.at, (block * BLOCK) as u64);
            }
        }

        fn read(&self, from: usize, len: usize) -> Option<Vec<u8>> {
            let mut got = vec![0xEEu8; len];
            read((self.at + from) as *const u8, got.as_mut_ptr(), len).then_some(got)
        }

        fn kernel(&self, from: usize, len: usize) -> Option<Vec<u8>> {
            let mut got = vec![0xEEu8; len];
            crate::host::read_into((self.at + from) as *const u8, &mut got).then_some(got)
        }

        fn want(&self, from: usize, len: usize) -> Option<Vec<u8>> {
            Some(self.bytes[from..from + len].to_vec())
        }
    }

    impl Drop for Title {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            crate::watch::title_memory_remapped(self.at, self.len);
            unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
        }
    }

    fn kernel_reads(why: usize) -> u64 {
        NOT_IN_PLACE[why][0].load(std::sync::atomic::Ordering::Relaxed)
    }

    #[test]
    fn read_is_in_place_only_over_what_views_show_whole_while_no_remap_is_under_way() {
        let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = DISPATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let m = Title::new(3);
        assert_eq!(m.read(0, PAGE), None);
        assert_eq!(m.kernel(0, PAGE), m.want(0, PAGE));

        m.show(2);
        for (from, len) in [(0, 1), (5, 63), (4090, 300), (BLOCK - 7, PAGE + 14), (0, 2 * BLOCK)] {
            assert_eq!(m.read(from, len), m.want(from, len), "{from} {len}");
        }
        assert_eq!(m.read(2 * BLOCK - 16, 32), None);
        assert_eq!(m.read(2 * BLOCK, 16), None);
        assert_eq!(m.kernel(2 * BLOCK - 16, 32), m.want(2 * BLOCK - 16, 32));

        let changing = kernel_reads(2);
        {
            let _remapping = crate::watch::title_memory_remapping(m.at + BLOCK, BLOCK);
            assert_eq!(m.read(BLOCK + 8, 64), None);
            assert_eq!(m.read(BLOCK - 8, 64), None);
        }
        assert!(kernel_reads(2) >= changing + 2);
        assert_eq!(m.read(BLOCK - 8, 64), m.want(BLOCK - 8, 64));

        crate::watch::title_memory_remapped(m.at, BLOCK);
        assert_eq!(m.read(0, 64), None);
        assert_eq!(m.read(BLOCK - 8, 64), None);
        assert_eq!(m.read(BLOCK, 64), m.want(BLOCK, 64));
        assert_eq!(m.kernel(0, 64), m.want(0, 64));
    }

    #[test]
    fn a_page_gone_under_a_shown_view_fails_the_read_in_place_and_the_kernels_read_too() {
        let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = DISPATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        let m = Title::new(1);
        m.show(1);
        assert_eq!(m.read(0, 3 * PAGE), m.want(0, 3 * PAGE));
        assert_ne!(unsafe { VirtualFree((m.at + PAGE) as *mut _, PAGE, MEM_DECOMMIT) }, 0);
        assert_eq!(m.read(0, PAGE), m.want(0, PAGE));
        assert_eq!(m.read(2 * PAGE, PAGE), m.want(2 * PAGE, PAGE));
        for (from, len) in [(0, 3 * PAGE), (PAGE - 1, 2), (PAGE + 8, 16), (2 * PAGE - 1, 2)] {
            assert_eq!(m.read(from, len), None, "{from} {len}");
            assert_eq!(m.kernel(from, len), None, "{from} {len}");
            let mut got = vec![0u8; len];
            assert!(!copy_known((m.at + from) as *const u8, got.as_mut_ptr(), len), "{from} {len}");
        }
        assert_eq!(m.kernel(2 * PAGE, PAGE), m.want(2 * PAGE, PAGE));
    }

    #[test]
    fn read_is_in_place_over_blocks_the_guards_hold_read_only_and_not_once_one_is_written() {
        let _w4_guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = DISPATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE,
            UnmapViewOfFile,
        };
        ensure_installed();
        let len = 2 * BLOCK;
        let section =
            unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null()) };
        assert!(!section.is_null());
        let at = unsafe { MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, len) }.Value as usize;
        assert_ne!(at, 0);
        let bytes = pattern(len);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, len) };
        let read_at = |from: usize, n: usize| {
            let mut got = vec![0xEEu8; n];
            read((at + from) as *const u8, got.as_mut_ptr(), n).then_some(got)
        };
        let read_with_the_guards_free = |from: usize, n: usize| {
            (0..10_000).find_map(|_| {
                let got = read_at(from, n);
                if got.is_none() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                got
            })
        };
        assert_eq!(read_at(0, 64), None);

        let mut pages = Vec::new();
        crate::watch::writes_into(at, at + len, &mut pages).expect("a view is guarded");
        assert_eq!(read_with_the_guards_free(BLOCK - 32, 64), Some(bytes[BLOCK - 32..BLOCK + 32].to_vec()));
        assert_eq!(read_with_the_guards_free(0, len), Some(bytes.clone()));

        let not_read_only = kernel_reads(4);
        unsafe { *((at + BLOCK + 7) as *mut u8) = !bytes[BLOCK + 7] };
        assert_eq!(read_at(BLOCK - 32, 64), None);
        assert!((0..10_000).any(|_| read_at(BLOCK, 64).is_none() && kernel_reads(4) > not_read_only));
        assert_eq!(read_with_the_guards_free(0, BLOCK), Some(bytes[..BLOCK].to_vec()));
        let mut got = vec![0u8; 64];
        assert!(crate::host::read_into((at + BLOCK) as *const u8, &mut got));
        assert_eq!(got[7], !bytes[BLOCK + 7]);

        crate::watch::title_memory_remapped(at, len);
        assert_eq!(read_at(0, 64), None);
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ });
            CloseHandle(section);
        }
    }

    #[test]
    fn read_16_aligned_safe_refuses_unaligned_uncommitted_and_guarded_memory() {
        use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READWRITE, VirtualProtect};
        let mut m = Fenced::new(1);
        let bytes = pattern(PAGE);
        m.open().copy_from_slice(&bytes);
        let mut got = Aligned16([0xEE; 16]);
        assert!(!read_16_aligned_safe(std::ptr::null(), &mut got, true));
        assert!(!read_16_aligned_safe(m.base.wrapping_add(8), &mut got, true));
        assert!(!read_16_aligned_safe(m.base.wrapping_add(8), &mut got, false));
        assert_eq!(got.0, [0xEE; 16]);
        for own_memory in [true, false] {
            got.0 = [0xEE; 16];
            assert!(read_16_aligned_safe(m.ending(16), &mut got, own_memory));
            assert_eq!(got.0[..], bytes[PAGE - 16..]);
            assert!(!read_16_aligned_safe(m.ending(0), &mut got, own_memory));
        }
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(m.base.cast(), PAGE, PAGE_READWRITE | PAGE_GUARD, &mut old) }, 0);
        assert!(!read_16_aligned_safe(m.base, &mut got, false));
        let guarded = crate::watch::region(m.base as usize).expect("committed").Protect;
        assert_eq!(guarded, PAGE_READWRITE | PAGE_GUARD);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn streaming_nt_copy_matches_byte_for_byte_across_alignments_and_recovers_faults() {
        install();
        let src = pattern(128 * 1024 + 256);
        let mut dst = vec![0xAAu8; src.len() + 256];
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let has_avx512 = std::arch::is_x86_feature_detected!("avx512f");

        let lengths = [0usize, 1, 7, 15, 16, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257, 300, 511, 512, 513, 1023, 4095, 4096, 4097, 4159, 8193, 65537];
        for dst_off in [0usize, 1, 3, 7, 15, 16, 31, 32, 33, 48, 63] {
            for src_off in [0usize, 1, 15, 31, 32, 63] {
                for &len in &lengths {
                    let s_slice = &src[src_off..src_off + len];
                    if has_avx2 {
                        dst.fill(0xCC);
                        let rc = unsafe { larp_read_in_place_nt(dst.as_mut_ptr().add(dst_off), s_slice.as_ptr(), len) };
                        unsafe { std::arch::x86_64::_mm_sfence() };
                        assert_eq!(rc, 0, "nt rc dst_off={dst_off} src_off={src_off} len={len}");
                        assert_eq!(&dst[dst_off..dst_off + len], s_slice, "nt body dst_off={dst_off} src_off={src_off} len={len}");
                        assert!(dst[..dst_off].iter().all(|&b| b == 0xCC), "nt underflow");
                        assert!(dst[dst_off + len..dst_off + len + 64].iter().all(|&b| b == 0xCC), "nt overflow");
                    }
                    if has_avx512 {
                        dst.fill(0xDD);
                        let rc = unsafe { larp_read_in_place_nt512(dst.as_mut_ptr().add(dst_off), s_slice.as_ptr(), len) };
                        unsafe { std::arch::x86_64::_mm_sfence() };
                        assert_eq!(rc, 0, "nt512 rc dst_off={dst_off} src_off={src_off} len={len}");
                        assert_eq!(&dst[dst_off..dst_off + len], s_slice, "nt512 body dst_off={dst_off} src_off={src_off} len={len}");
                        assert!(dst[..dst_off].iter().all(|&b| b == 0xDD), "nt512 underflow");
                        assert!(dst[dst_off + len..dst_off + len + 64].iter().all(|&b| b == 0xDD), "nt512 overflow");
                    }
                }
            }
        }

        // Public entry point + VEH fault recovery past a fenced committed region.
        let mut big_dst = vec![0u8; 65536 + 37];
        assert!(copy_known_stream(src.as_ptr().wrapping_add(13), big_dst.as_mut_ptr(), big_dst.len()));
        unsafe { std::arch::x86_64::_mm_sfence() };
        assert_eq!(big_dst.as_slice(), &src[13..13 + big_dst.len()]);

        let mut fenced = Fenced::new(2);
        let bytes = pattern(2 * PAGE);
        fenced.open().copy_from_slice(&bytes);
        let mut fault_dst = vec![0u8; 2 * PAGE + 64];
        assert!(!copy_known_stream(fenced.base, fault_dst.as_mut_ptr(), 2 * PAGE + 64));
        assert!(copy_known_stream(fenced.base, fault_dst.as_mut_ptr(), 2 * PAGE));
        unsafe { std::arch::x86_64::_mm_sfence() };
        assert_eq!(&fault_dst[..2 * PAGE], bytes.as_slice());
    }
}

#[cfg(all(test, windows))]
mod kernel_read_tests {
    use super::{kernel_may_read, kernel_may_read_in, kernel_probes_here, read, read_exact_for_p3_audit, readable_in_place};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
    };

    const PAGE: usize = 4096;
    const GPU_COHERENT: u32 = 0x2_0000;

    fn leaked_pages(pages: usize) -> usize {
        let base = unsafe { VirtualAlloc(std::ptr::null(), pages * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        unsafe { base.cast::<u8>().write_bytes(0x5A, pages * PAGE) };
        base as usize
    }

    fn guard(at: usize, len: usize) {
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(at as *const _, len, PAGE_READWRITE | PAGE_GUARD, &mut old) }, 0);
    }

    fn guarded(at: usize) -> bool {
        crate::watch::region(at).is_some_and(|mbi| mbi.Protect & PAGE_GUARD != 0)
    }

    fn asked(read: impl Fn() -> bool) -> (bool, u64) {
        loop {
            let epoch = crate::regions::layout_epoch();
            let before = kernel_probes_here();
            let answer = read();
            let probes = kernel_probes_here() - before;
            if crate::regions::layout_epoch() == epoch {
                return (answer, probes);
            }
        }
    }

    #[test]
    fn kernel_reads_of_committed_heaps_ask_windows_nothing() {
        let base = leaked_pages(16);
        let len = 16 * PAGE;
        crate::regions::reserved(base, len, MEM_RESERVE | MEM_COMMIT, 0x183, GPU_COHERENT | PAGE_READWRITE, false);
        assert!(crate::regions::in_committed_heap(base, len));
        let before = kernel_probes_here();
        for at in (base..base + len).step_by(PAGE / 2) {
            assert!(kernel_may_read(at, PAGE / 2));
        }
        assert!(kernel_may_read(base, len));
        assert_eq!(kernel_probes_here() - before, 0, "a committed heap must never reach VirtualQuery");
    }

    #[test]
    fn deferred_pages_of_the_committed_heap_are_refused_until_they_are_committed() {
        use crate::wcdemand::lazy_taken_tests::{TestWcHeap, defer_taken, free_taken};

        let heap = TestWcHeap::new(16);
        let (base, len) = (heap.base, 16 * PAGE);
        crate::regions::reserved(base, len, 0x2000_3000, 0x283, 0x2404, false);
        assert!(crate::regions::in_committed_heap(base, len));
        let (eager, first, page, last) = (heap.page(3), heap.page(4), heap.page(5), heap.page(7));
        assert!(crate::wcdemand::allocated(heap.allocator, eager, PAGE));
        defer_taken(&heap, first, 4 * PAGE);

        let refused = |at: usize, len: usize, probes: u64| {
            let mut dst = vec![0xCC; len];
            for _ in 0..2 {
                assert!(readable_in_place(at, len).is_none(), "{at:#x}+{len:#x}");
                assert!(!read(at as *const u8, dst.as_mut_ptr(), len));
                assert_eq!(asked(|| kernel_may_read(at, len)), (false, probes), "{at:#x}+{len:#x}");
                assert!(!read_exact_for_p3_audit(at, &mut dst));
            }
            assert!(dst.iter().all(|&byte| byte == 0xCC));
        };
        for at in [first, page, last] {
            refused(at, PAGE, 1);
            refused(at + 64, 256, 1);
            assert_eq!(heap.state_of(at).0, MEM_RESERVE);
        }
        refused(eager + PAGE / 2, PAGE, 2);
        assert_eq!(heap.state_of(first).0, MEM_RESERVE);

        assert_eq!(crate::wcdemand::ensure_committed(page, PAGE), Ok(1));
        unsafe { (page as *mut u8).write_bytes(0x5A, PAGE) };
        for at in [eager, page] {
            assert!(readable_in_place(at, PAGE).is_some());
            assert_eq!(asked(|| kernel_may_read(at, PAGE)), (true, 0));
        }
        let mut dst = [0; PAGE];
        assert!(read(page as *const u8, dst.as_mut_ptr(), PAGE));
        assert!(dst.iter().all(|&byte| byte == 0x5A));
        refused(page + PAGE / 2, PAGE, 2);
        assert_eq!([first, page + PAGE, last].map(|at| heap.state_of(at).0), [MEM_RESERVE; 3]);

        free_taken(&heap, first);
        drop(heap);
        assert_eq!(unsafe { VirtualAlloc(base as *const _, len, MEM_RESERVE, PAGE_READWRITE) } as usize, base);
    }

    #[test]
    fn kernel_reads_of_guarded_reservations_ask_windows_every_time() {
        let base = leaked_pages(2);
        let guard_page = base + PAGE;
        guard(guard_page, PAGE);
        crate::regions::reserved(base, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, 0x183, PAGE_READWRITE | PAGE_GUARD, false);
        assert!(crate::regions::meets_guarded(base, PAGE));
        for _ in 0..3 {
            let (readable, probes) = asked(|| kernel_may_read(base + 64, 256));
            assert!(readable, "the unguarded first page stays readable");
            assert_eq!(probes, 1, "a guarded reservation is asked exactly, never from the cache");
            let (readable, probes) = asked(|| kernel_may_read(guard_page + 64, 256));
            assert!(!readable, "a PAGE_GUARD page must be refused");
            assert_eq!(probes, 1);
            assert!(guarded(guard_page), "asking must keep PAGE_GUARD");
        }
    }

    #[test]
    fn kernel_reads_outside_noted_reservations_are_never_cached() {
        let base = leaked_pages(1);
        assert!(crate::regions::reservation_holding(base, PAGE).is_none());
        for _ in 0..2 {
            let (readable, probes) = asked(|| kernel_may_read(base, 256));
            assert!(readable);
            assert_eq!(probes, 1, "memory no reservation notes is asked every time");
        }
        guard(base, PAGE);
        let (readable, probes) = asked(|| kernel_may_read(base, 256));
        assert!(!readable, "an unnoted page guarded after a readable answer must be refused");
        assert_eq!(probes, 1);
        assert!(guarded(base));
    }

    #[test]
    fn safecopy_live_payloads_avoid_queries_and_retire_exactly() {
        let base = leaked_pages(2);
        let payload = base + 64;
        // SAFETY: the fixture owns committed RW memory and retires it before
        // adding a guard. Use the same registration as list and XMem payloads.
        unsafe { crate::regions::note_live_read_source(payload, PAGE) };
        for at in [payload, payload + PAGE - 1, payload] {
            assert_eq!(asked(|| kernel_may_read(at, 1)), (true, 0));
        }
        assert_eq!(asked(|| kernel_may_read(payload - 1, 2)), (true, 1));
        assert_eq!(asked(|| kernel_may_read(payload + PAGE - 1, 2)), (true, 1));
        crate::regions::forget_live_read_source(payload);
        guard(base, PAGE);
        assert_eq!(asked(|| kernel_may_read(payload, 1)), (false, 1));
        assert!(guarded(base));
    }

    #[test]
    fn safecopy_pinned_arena_reads_need_no_probes() {
        let base = leaked_pages(2);
        // Wine cannot reliably grant real Windows large-page privilege. Give
        // the lookup the bounds of a committed fixture through its arena seam.
        let arena = || Some(larp_core::large_pages::MimallocArena { base, len: PAGE });
        assert_eq!(asked(|| kernel_may_read_in(base, PAGE, arena)), (true, 0));
        assert_eq!(asked(|| kernel_may_read_in(base + PAGE - 1, 2, arena)), (true, 1));
    }

    #[test]
    fn safecopy_p3_audit_caches_committed_title_image_pages() {
        let pc = safecopy_p3_audit_caches_committed_title_image_pages as *const () as usize;
        let info = crate::watch::region(pc).unwrap();
        let base = info.AllocationBase as usize;
        assert_eq!(info.Type, windows_sys::Win32::System::Memory::MEM_IMAGE);
        // Use the libtest PE's code page and restrict the title extent to an
        // intentionally short boundary inside it.
        crate::title_address::set_title(base, pc - base + 32);
        let (ok, probes) = asked(|| {
            let mut dst = [0; 16];
            read_exact_for_p3_audit(pc, &mut dst) && read_exact_for_p3_audit(pc + 16, &mut dst)
        });
        assert_eq!(asked(|| kernel_may_read(pc + 31, 2)), (true, 1));
        crate::title_address::set_title(0, 0);
        assert!(ok);
        assert_eq!(probes, 1, "P3 shares the positive title page cache");
        assert_eq!(asked(|| kernel_may_read(pc, 16)), (true, 1));
    }

    #[test]
    fn safecopy_unregistered_miss_log_is_opt_in_and_bounded() {
        use super::copy_sites::tests::Capture;
        use std::sync::{Arc, Mutex};

        const CHILD: &str = "LARP_TEST_SAFECOPY_MISS_CHILD";
        let Ok(mode) = std::env::var(CHILD) else {
            let name = concat!(module_path!(), "::safecopy_unregistered_miss_log_is_opt_in_and_bounded")
                .split_once("::").unwrap().1;
            for (mode, uma, explicit) in [("off", "0", "0"), ("census", "1", "0"), ("explicit", "0", "1")] {
                let result = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name, "--nocapture"])
                    .env(CHILD, mode).env("LARP_UMA_CENSUS", uma).env("LARP_SAFECOPY_MISS_LOG", explicit)
                    .output().unwrap();
                assert!(
                    result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
                    "{mode}: {}{}", String::from_utf8_lossy(&result.stdout), String::from_utf8_lossy(&result.stderr),
                );
            }
            return;
        };

        let events = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(Capture(events.clone()), || {
            for _ in 0..12 {
                let base = leaked_pages(1);
                assert!(kernel_may_read(base, 1));
                assert!(kernel_may_read(base + 16, 24));
            }
        });
        let events = events.lock().unwrap();
        let misses: Vec<_> = events.iter().filter(|s| s.contains("unregistered kernel-read source")).collect();
        assert_eq!(misses.len(), if mode == "off" { 0 } else { 8 });
        assert!(misses.iter().all(|s| s.contains("len=1 ") && s.contains("allocation_base=") && s.contains("title_offset=")));
    }

    #[test]
    fn kernel_read_cache_drops_answers_when_the_layout_changes() {
        let base = leaked_pages(2);
        crate::regions::reserved(base, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, 0x183, PAGE_READWRITE, false);
        assert!(!crate::regions::in_committed_heap(base, 2 * PAGE));
        assert!(!crate::regions::meets_guarded(base, 2 * PAGE));
        let (readable, probes) = asked(|| {
            kernel_may_read(base, 2 * PAGE) && (0..8).all(|i| kernel_may_read(base + i * 512, 512))
        });
        assert!(readable);
        assert_eq!(probes, 1, "one VirtualQuery answers every later read in the same layout");
        guard(base + PAGE, PAGE);
        crate::regions::protection_changed();
        let before = kernel_probes_here();
        assert!(!kernel_may_read(base + PAGE, 256), "a page guarded after the bump must be refused");
        assert!(kernel_probes_here() > before, "the bump must send the read back to Windows");
        assert!(guarded(base + PAGE), "asking must keep PAGE_GUARD");
    }
}
