// One Win64 frame shared with the original continuations. RSP, shadow area,
// XMM saves and nonvolatile pushes match the original unwind recipe.
.text
.p2align 5
.globl larp_w2b_sysdep
.if {windows}
.seh_proc larp_w2b_sysdep
.endif
larp_w2b_sysdep:
.macro w2b_call rva
    mov rax, [rip+{base}]
    lea rax, [rax+\rva]
    call rax
.endm

// DL is normalized. Each update retains its own changed-only callback.
// Reload the field after any callback, even for the adjacent flag bits.
.macro w2b_set bit
    mov eax, [rcx+0x38]
    mov r8d, eax
    and eax, ~(1 << \bit)
    movzx edx, dl
    shl edx, \bit
    or eax, edx
    cmp eax, r8d
    je 2f
    mov [rcx+0x38], eax
    w2b_call 0x50b6bd0
2:
.endm

    prefetcht0 [rdx+0xc4]
    prefetcht0 [rcx+8]
    prefetcht0 [rcx+0x128]
    prefetcht0 [rcx+0xc4]
    prefetcht0 [rdx+0x9c]
    mov rax, [rip+{base}]
    prefetcht0 [rax+0x8d7aa28]
    prefetcht0 [rax+0x98e6428]
    prefetcht0 [rax+0xabbeecc]
    prefetcht0 [rax+0x8f237c8]
    prefetcht0 [rax+0x8fc0178]

    prefetcht0 [rax+0x99aa8d0]
    push r15
.if {windows}
.seh_pushreg r15
.endif
    push r14
.if {windows}
.seh_pushreg r14
.endif
    push r13
.if {windows}
.seh_pushreg r13
.endif
    push r12
.if {windows}
.seh_pushreg r12
.endif
    push rsi
.if {windows}
.seh_pushreg rsi
.endif
    push rdi
.if {windows}
.seh_pushreg rdi
.endif
    push rbp
.if {windows}
.seh_pushreg rbp
.endif
    push rbx
.if {windows}
.seh_pushreg rbx
.endif
    sub rsp, 0x118
.if {windows}
.seh_stackalloc 0x118
.endif
    vmovaps xmmword ptr [rsp + 0x100], xmm8
.if {windows}
.seh_savexmm xmm8, 0x100
.endif
    vmovaps xmmword ptr [rsp + 0xf0], xmm7
.if {windows}
.seh_savexmm xmm7, 0xf0
.endif
    vmovaps xmmword ptr [rsp + 0xe0], xmm6
.if {windows}
.seh_savexmm xmm6, 0xe0
.endif
.if {windows}
.seh_endprologue
.endif

// Keep all byte RMWs independent, including 123h/125h/129h.
    mov rax, qword ptr [rdx + 0x20]
    mov rdi, rcx
    mov rbx, rdx
    mov r14d, r8d
    mov qword ptr [rsp + 0x48], r9
    mov qword ptr [rsp + 0x40], rax
    mov eax, dword ptr [rdx + 0x90]
    mov edx, 0xff
    lea ecx, [rax + rax]
    test al, al
    movzx ecx, cl
    cmovns edx, ecx
    cmp word ptr [rbx + 0x92], -1
    cmove edx, eax
    mov byte ptr [rdi + 0x121], dl
    mov cl, byte ptr [rbx + 0x95]
    mov al, byte ptr [rdi + 0x127]
    shr cl, 1
    and al, 0xbf
    and cl, 0x40
    or al, cl
    mov byte ptr [rdi + 0x127], al
    mov cl, byte ptr [rbx + 0x95]
    mov dl, byte ptr [rdi + 0x129]
    shl cl, 3
    and dl, 0xef
    and cl, 0x10
    or dl, cl
    mov byte ptr [rdi + 0x129], dl
    mov ecx, dword ptr [rbx + 0xb4]
    mov r8b, byte ptr [rdi + 0x125]
    mov dl, byte ptr [rdi + 0x123]
    shr ecx, 0x1f
    and r8b, 0xfe
    or r8b, cl
    mov byte ptr [rdi + 0x125], r8b
    mov r8d, edx
    mov cl, byte ptr [rbx + 0x94]
    and r8b, 0x7f
    shl cl, 4
    and cl, 0x80
    or r8b, cl
    mov byte ptr [rdi + 0x123], r8b
    mov r15b, byte ptr [rbx + 0x94]
    and r15b, 4
    test dl, 0x40
    je .Lw2b_exit8efd5
    mov r12d, dword ptr [rbx + 0xa0]
    mov ebp, r12d
    mov ecx, r12d
    shr ebp, 0x10
    mov edx, ebp
    test cx, cx
    jns .Lw2b_exit8eff4
    xor eax, eax


    movzx eax, byte ptr [rdi + 0x138]
    xor r13d, r13d
    cmp eax, 0x10
    ja .Lw2b_L8f0b7
    mov ecx, 0x12002
    bt ecx, eax
    jb .Lw2b_exit8f026
.Lw2b_L8f0b7:
    mov dword ptr [rsp + 0x30], 0
    lea rsi, [rsp + 0x50]
    mov edx, r12d
    mov rcx, rsi
    test edx, 0x10000
    jz .Lw2b_easy
    cmp edx, 0xfffc0000
    jb .Lw2b_exit8f0d2
.Lw2b_easy: mov [rcx], edx
    mov eax, dword ptr [rsi]
    shl r13b, 2
    mov dword ptr [rdi + 0xe0], eax
    mov cl, byte ptr [rdi + 0x123]
    mov al, byte ptr [rdi + 0x127]
    and cl, 0xfb
    or cl, r13b
    cmp bp, -4
    mov byte ptr [rdi + 0x123], cl
    setb cl
    mov dl, byte ptr [rdi + 0x128]
    and cl, bpl
    shl cl, 3
    and dl, 0xf7
    or dl, cl
    mov byte ptr [rdi + 0x128], dl
    and al, 0x20
    or al, r15b
    je .Lw2b_L8f147
    mov rcx, rbx
    movzx eax, byte ptr [rcx+0x30]
    cmp al, 3
    jne .Lw2b_exit8f123
    mov eax, [rcx+0xb0]
    shr eax, 19
    and al, 0x80
    or al, 0x41
    mov ecx, dword ptr [rbx + 0xb4]
    shr ecx, 0xe
    or cl, al
    mov byte ptr [rdi + 0x120], cl
    test r15b, r15b
    jne .Lw2b_exit8f13e
.Lw2b_L8f147:
    movzx r13d, byte ptr [rbx + 0x30]
    cmp r13d, 0xa
    je .Lw2b_exit8f152
    test byte ptr [rdi + 0x126], 0x10
    je .Lw2b_L8f4d9
    mov eax, 0x1c
    bt eax, r13d
    jae .Lw2b_L8f4d9
    mov esi, dword ptr [rbx + 0x9c]
    cmp r13d, 4
    je .Lw2b_exit8f1bd
    mov dword ptr [rsp + 0x38], 0
    mov ecx, esi
    mov ebp, r14d
    mov dword ptr [rsp + 0x3c], esi
    w2b_call 0x4de6230
    mov r12, rax
    test rax, rax
    jne .Lw2b_exit8f1f8
    cmp r13d, 2
    sete r14b
    xor r15d, r15d
    mov rcx, rbx
    w2b_call 0x4f515e0
    cmp byte ptr [rax + 0x30], 2
    je .Lw2b_exit8f22d
    xor esi, esi
    mov rax, rbx
    test r14b, r14b
    mov r14d, ebp
    jne .Lw2b_exit8f3fb
    mov ecx, r15d
    cmp r13d, 3
    setne al
    not cl
    test cl, al
    jne .Lw2b_exit8f2cd
    test r15b, r15b
    lea r13, [rdi + 0xc4]
    cmove r12, rbx
    mov rax, qword ptr [r12 + 0x28]
    mov ecx, dword ptr [rax + 0xc4]
// Inline 4e552d0 in the original evaluation order.
    movzx eax, cl
    vcvtsi2ss xmm0, xmm0, eax
    vmulss xmm0, xmm0, dword ptr [rip+.Lw2b_data615a130]
    mov rcx, r13
    vmovaps xmm1, xmm0
    vmulss xmm0, xmm1, dword ptr [rip+.Lw2b_data6159f68]
    mov edx, 0xff
    vcvttss2si eax, xmm0
    cmp eax, 0xff
    cmovl edx, eax
    mov eax, edx
    sar eax, 0x1f
    andn eax, eax, edx
    mov byte ptr [rcx], al
    test rsi, rsi
    jne .Lw2b_L8f2a5
    mov ecx, dword ptr [r12 + 0x9c]
    w2b_call 0x4e726b0
    mov ecx, dword ptr [rax + 0x350]
    cmp ecx, 0x1ffff
    jne .Lw2b_exit8f29d
    xor eax, eax
    mov rsi, rax
.Lw2b_L8f2a5:
    mov ebp, dword ptr [r13]
    test bpl, bpl
    jne .Lw2b_exit8f2ae
    and ebp, 0xfff800ff
    mov dword ptr [r13], ebp
    test rsi, rsi
    jne .Lw2b_exit8f416
    cmp dword ptr [rdi + 0xc8], ebp
    jne .Lw2b_exit8f499
    mov dword ptr [rdi + 0xc8], ebp
    mov ecx, dword ptr [rsp + 0x38]
    test byte ptr [rdi + 0x125], 0x10
    sete al
    or cl, al
    je .Lw2b_exit8f4c9
.Lw2b_L8f4d9:
    test byte ptr [rdi + 0x129], 4
    mov r13, qword ptr [rsp + 0x48]
    jne .Lw2b_exit8f4e7
    test byte ptr [rbx + 0x34], 8
    jne .Lw2b_exit8f5fa

// Removing the F16 round trip is exact after widening and clearing sign.
    vmovss xmm0, dword ptr [rbx + 0xc4]
    vxorps xmm1, xmm1, xmm1
    mov edx, 0xff
    vcvtph2ps xmm0, xmm0
    vucomiss xmm1, xmm0
    vbroadcastss xmm1, dword ptr [rip+.Lw2b_data5fc6f4c]
    seta al
    vandps xmm1, xmm0, xmm1
    vmulss xmm1, xmm1, dword ptr [rip+.Lw2b_data6159f68]
    vcvttss2si ecx, xmm1
    vmovss xmm1, dword ptr [rip+.Lw2b_data5fc6f48]
    and ecx, 0xff
    vucomiss xmm0, dword ptr [rip+.Lw2b_data5fc6ed8]
    setbe r8b
    cmova ecx, edx
    and r8b, al
    vucomiss xmm1, xmm0
    cmova ecx, edx
    seta al
    mov edx, 0xfffff700
    and edx, dword ptr [rdi + 0x118]
    or al, r8b
    movzx eax, al
    shl eax, 0xb
    or eax, edx
    or eax, ecx
    mov word ptr [rdi + 0x118], ax
    cmp byte ptr [rbx + 0x30], 2
    je .Lw2b_exit8f631
    mov al, byte ptr [rdi + 0x123]
    test al, 1
    jne .Lw2b_exit8f64e
    mov rcx, rdi
    test byte ptr [rcx+0x127], 0x10
    jne .Lw2b_exit8f647
    and byte ptr [rdi + 0x127], 0xf3
    test byte ptr [rdi + 0x12a], 1
    jne .Lw2b_exit8f690
    mov rcx, [rip+{base}]
    test qword ptr [rcx+0x8d7aa28], r13
    jne .Lw2b_exit8f6b2
    mov word ptr [rdi + 0x12e], 0xffff
    mov qword ptr [rdi + 0x110], 0
    and byte ptr [rdi + 0x12a], 0xfd
    mov al, byte ptr [rdi + 0x12c]
    and al, 0xfd
    mov byte ptr [rdi + 0x12c], al
    mov word ptr [rsp + 0x36], 0x7ff
    movzx r15d, word ptr [rdi + 0x130]
    mov byte ptr [rsp + 0x2f], 0
    test byte ptr [rdi + 0x123], 4
    jne .Lw2b_exit8f744
    xor ecx, ecx
    xor ebp, ebp
    shr al, 3
    mov word ptr [rdi + 0x130], bp
    mov rsi, rbx
    or al, cl
    and al, 1
    mov byte ptr [rsp + 0x2f], al
    movzx eax, byte ptr [rbx + 0x30]
    cmp eax, 3
    jne .Lw2b_exit8f7a5
    mov rax, qword ptr [rsi + 0x28]
    test rax, rax
    je .Lw2b_L8f844
    mov ecx, dword ptr [rax + 0xc4]
// Inline 4e552d0 in the original evaluation order.
    movzx eax, cl
    vcvtsi2ss xmm0, xmm0, eax
    vmulss xmm0, xmm0, dword ptr [rip+.Lw2b_data615a130]
    vucomiss xmm0, dword ptr [rip+.Lw2b_data615a608]
    jae .Lw2b_exit8f802
.Lw2b_L8f844:
    mov sil, byte ptr [rdi + 0x126]
    cmp bp, r15w
    sete al
    test sil, 0x10
    sete cl
    or cl, al
    je .Lw2b_exit8f85d
    test sil, 0x10
    je .Lw2b_L8f96a
    mov rcx, rdi
    w2b_call 0x50705c0
    test rax, rax
    je .Lw2b_L8f96a
    test byte ptr [rdi + 0x12b], 0x20
    mov rsi, rax
    vxorps xmm1, xmm1, xmm1
    jne .Lw2b_exit8f8ac
    mov rcx, rsi
    w2b_call 0x557c7b0
    mov dl, byte ptr [rdi + 0x12b]
    mov rcx, rsi
    and dl, 0x20
    shr dl, 5
    w2b_set 22
    mov dl, byte ptr [rsp + 0x2f]
    mov rcx, rsi
    w2b_set 23
    mov rcx, rsi
    xor edx, edx
    w2b_set 19
    mov dl, byte ptr [rdi + 0x12b]
    mov rcx, rsi
    shr dl, 7
    w2b_set 20
    test byte ptr [rdi + 0x12c], 4
    mov dl, 1
    jne .Lw2b_L8f962
    mov rax, qword ptr [rdi + 8]
    test rax, rax
    je .Lw2b_exit8f960
    mov rax, qword ptr [rax + 0x10]
    test rax, rax
    je .Lw2b_exit8f960
    movzx edx, word ptr [rax + 0x18]
    mov rcx, qword ptr [rax + 0x10]
    mov r8d, 0x6863ee2e

// Inline the single-table lookup. First tag match terminates the scan.
    cmp dx, 1
    jne .Lw2b_exit8f938
    mov rax, [rcx]
    mov rax, [rax]
    mov rax, [rax+0xc98]
    movzx edx, byte ptr [rax+11]
    test edx, edx
    je .Lw2b_miss
    movzx ecx, word ptr [rax+0x16]
    lea rax, [rax+rcx+8]
    mov r9, rax
.Lw2b_search:
    mov r10d, [rax]
    shr r10d, 2
    cmp r10d, 0x2863ee2e
    je .Lw2b_found
    add rax, 8
    dec edx
    jnz .Lw2b_search
.Lw2b_miss: mov eax, 0xffffff00
    jmp .Lw2b_looked
.Lw2b_found: test byte ptr [rax], 3
    jnz .Lw2b_miss
    cmp dword ptr [rax+4], -1
    setne al
.Lw2b_looked:
    mov edx, eax
.Lw2b_L8f962:
    mov rcx, rsi
    w2b_set 21
.Lw2b_L8f96a:
    mov rcx, [rip+{base}]
    mov rax, qword ptr [rcx+0x8d7aa38]
    or rax, qword ptr [rcx+0x8d7aa30]
    mov r15, qword ptr [rcx+0x98e6428]
    mov ecx, dword ptr [rbx + 0x30]
    mov edx, 0x1c
    or rax, r15
    bt edx, ecx
    jae .Lw2b_exit8fbe0
    test rax, r13
    jne .Lw2b_exit8f99c

    movzx eax, byte ptr [rdi + 0x138]
    cmp eax, 0x1b
    je .Lw2b_exit8fc25
    cmp eax, 6
    je .Lw2b_exit8fc25
    xor esi, esi
    lea rcx, [rdi + 0x18]
    w2b_call 0x4f3f640
    mov rcx, rdi
    mov rdx, rbx
    mov r8d, r14d
    mov dword ptr [rdi + 0xc0], eax
    w2b_call 0x51d9de0
    mov rcx, rbx
    mov rdx, rdi
    mov r8, r13
// The final void helper can leave RAX unchanged. Preserve all incoming GPRs.
    mov [rsp+8], r11
    mov r11, [rip+{base}]
    lea r11, [r11+0x55c70f0]
    mov [rsp+16], r11
    mov r11, [rsp+8]
    call qword ptr [rsp+16]
    test r15, r13
    jne .Lw2b_exit8fc78
    test sil, sil
    jne .Lw2b_exit8fd0e
    vmovaps xmm6, xmmword ptr [rsp + 0xe0]
    vmovaps xmm7, xmmword ptr [rsp + 0xf0]
    vmovaps xmm8, xmmword ptr [rsp + 0x100]
    and byte ptr [rdi + 0x125], 0xfd
    mov dword ptr [rdi + 0x10], r14d
    add rsp, 0x118
    pop rbx
    pop rbp
    pop rdi
    pop rsi
    pop r12
    pop r13
    pop r14
    pop r15
    ret

// Side exits resume an instruction boundary with the live frame intact.
// Use scratch shadow slots to keep R11 and flags. The ModRM displacement
// form of the jump cannot be mistaken for a Win64 epilogue.
.macro w2b_exit off
.Lw2b_exit\off:
    mov [rsp+8], r11
    mov r11, [rip+{base}]
    lea r11, [r11+0x\off]
    mov [rsp+16], r11
    mov r11, [rsp+8]
    jmp qword ptr [rsp+16]
.endm
w2b_exit 8efd5
w2b_exit 8eff4
w2b_exit 8f026
w2b_exit 8f0d2
w2b_exit 8f123
w2b_exit 8f13e
w2b_exit 8f152
w2b_exit 8f1bd
w2b_exit 8f1f8
w2b_exit 8f22d
w2b_exit 8f29d
w2b_exit 8f2ae
w2b_exit 8f2cd
w2b_exit 8f3fb
w2b_exit 8f416
w2b_exit 8f499
w2b_exit 8f4c9
w2b_exit 8f4e7
w2b_exit 8f5fa
w2b_exit 8f631
w2b_exit 8f647
w2b_exit 8f64e
w2b_exit 8f690
w2b_exit 8f6b2
w2b_exit 8f744
w2b_exit 8f7a5
w2b_exit 8f802
w2b_exit 8f85d
w2b_exit 8f8ac
w2b_exit 8f938
w2b_exit 8f960
w2b_exit 8f99c
w2b_exit 8fbe0
w2b_exit 8fc25
w2b_exit 8fc78
w2b_exit 8fd0e
.if {windows}
.seh_endproc
.endif
.purgem w2b_call
.purgem w2b_set
.purgem w2b_exit
.balign 4
.Lw2b_data5fc6ed8: .long 0x3f800000
.Lw2b_data5fc6f48: .long 0xbf800000
.Lw2b_data5fc6f4c: .long 0x7fffffff
.Lw2b_data6159f68: .long 0x437f0000
.Lw2b_data615a130: .long 0x3b808081
.Lw2b_data615a608: .long 0x3f733333
