"""Regenerate the pinned PC-relative templates. Run from the crate root with
uv run --offline --with pefile --with capstone python scripts/gen_cut10c.py
GNU binutils assemble snippets. No assembler or Python needed by the patcher.
"""
from pathlib import Path
import csv, hashlib, json, re, subprocess, tempfile
import capstone, pefile

root = Path("manifests")
pe = pefile.PE("../re-db/scarlett.exe", fast_load=True)
pin = hashlib.sha256(pe.__data__).hexdigest()
assert pin == "e95020b2fa4a721db3df59fdecf75621730ac559d8835252f6c3b658d5a08993"
cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
cs.detail = True
data = pe.get_data
scratch = tempfile.TemporaryDirectory()
tmp = Path(scratch.name)

def asm(source):
    # Only signed PC-relative fixups. Keep ELF addends including trailing immediates.
    obj = tmp / "a.o"
    raw = tmp / "a.bin"
    subprocess.run(["as", "--64", "-o", obj], input=".intel_syntax noprefix\n"+source+"\n", text=True, check=True)
    subprocess.run(["objcopy","-O","binary","-j",".text",obj,raw], check=True)
    fix = []
    for line in subprocess.check_output(["objdump","-r",obj], text=True).splitlines():
        if "R_X86" not in line:
            continue
        pos, kind, expr = line.split()
        assert kind in ("R_X86_64_PC32","R_X86_64_PLT32"), line
        sym, addend = re.fullmatch(r"(\w+)([+-]0x[0-9a-f]+)?",expr).groups()
        fix.append((int(pos,16),sym,int(addend or "0",0)))
    return dict(code=raw.read_bytes().hex(),fix=fix)

def save(name, obj):
    (root/name).write_text(json.dumps(obj,indent=2)+"\n")

fixed=json.loads((root/"static_byte_patches.json").read_text())
for d in json.loads((root/"m6_2_readbacks_detours.json").read_text()):
    fixed["patches"].extend(d.get("call_patches",[]))
assert len(fixed["patches"])==23
save("cut10c_fixed.json",fixed)

# Value, inclusive max. Packed pairs use width in the low dword.
cells = dict(hud=(0,2**64-1), output=(0,2**64-1), display=(0,1), scale=(0x3f2aaaab,0x3f800000),
             pool_s=(0x5200000,0xffffffff), pool_x=(0x4000000,0xffffffff),
             relax_pool=(0,1), hud_bounds=(0,1), alias_s=(0x1290,65535), alias_x=(0x2c60,65535),
             pieces=(0,1), letterbox=(0,1), audio=(0,1), weather=(0,1), pause=(0,1),
             compaction=(0,1), threads=(5,8), mask=(31,255), rank=(4,9), async_compute=(1,1),
             expanded=(0,1), radio=(0,1), route=(2,6), speaker=(0,1), prefetch=(0,1), guard=(1,1))
# First available worker index is 21, last is 25. Reserve all rows, even if
# capped at eight participants. Allocation/free pairs use the same value.
sizes={0x73c0:0x11510,0x9960:0xc290,0x2be0:0xc2a0,0x2b90:0xc260,0x860:0x910,0x2b7b0:0x2b8a0}
for size,cap in sizes.items():
    cells[f"size_{size:x}"]=(size,cap)
for i,(old,new) in enumerate([(0x295e8,0x2b7b0),(0x295fc,0x2b818),(0x29610,0x2b880)]):
    cells[f"particle{i}"]=(old,new)

cookies=[0x325219d,0x32b2e09,0x32b439b,0x1065e98,0x354c846,0x1065707,0x1dc3de,
         0x5d448d7,0x32b5cb1,0x1d18650,0x5c0c668,0x5c0c6a4,0x5c0c6e0,0x200ec63,
         0x55774cc,0xcdfe4d,0x654996,0x24792e5]
calls=[]
writes=[]
def emit(at,n,patch,body="",**kw):
    template=asm(patch)
    code=bytes.fromhex(template["code"])
    assert 0<len(code)<=n,(hex(at),patch,code.hex(),n)
    template["code"]=code.ljust(n,b"\x90").hex()
    writes.append(dict(site=site,at=at,expected_hex=data(at,n).hex(),patch=template,
                       body=asm(body) if body else None,**kw))

def bind(kind, n, ret="machine", cont=False):
    name=f"cut10c_{kind}_{site:x}"
    signatures = {
        "before": ("void", ["regs"]),
        "ended": ("void", ["regs"]),
        "indirect": ("void", ["regs", "caller_rsp", "target"]),
        "after": ("void", ["first", "cookie"]),
        "speaker": ("void", ["regs", "gain", "output", "zero"]),
        "track": ("usize", ["entry", "slot", "kind"]),
        "shadow": ("usize", ["row", "scaled", "index"]),
    }
    if site==0x4d9da60:
        signatures[kind]=("u64", ["queue"])
    ret,names=signatures.get(kind,(ret,[]))
    args=[dict(register="XMM1" if key=="gain" else reg, name=key,
               type="*mut Regs" if key=="regs" else "f32" if key=="gain" else "usize")
          for reg,key in zip(["RCX","RDX","R8","R9"],names)]
    calls.append(dict(rva=hex(site),kind=kind,hal_export_name=name,abi="win64",
                      input_sha256=pin,arguments=args,expected_prologue_hex=data(site,n).hex(),
                      end_rva_exclusive=hex(site+n),jump_bytes=n,
                      displaced_instruction_end_rva=hex(site+n),needs_continuation=cont,
                      **{"return":ret}))

def saved(op="", args="lea rcx,[rsp+152];lea rdx,[rsp+224]", result="", guard="", stock=""):
    # At entry RSP % 16 = 8. 32 bytes home, 96 vector, 24 pad, 56 GPR,
    # flags. The callback may edit saved volatile registers.
    regs="r11 r10 r9 r8 rdx rcx rax".split()
    stores=[f"mov [rsp+{152+i*8}],{r}" for i,r in enumerate(regs)]
    loads=[f"mov {r},[rsp+{152+i*8}]" for i,r in enumerate(regs)]
    stores += [f"movdqu [rsp+{32+i*16}],xmm{i}" for i in range(6)]
    loads += [f"movdqu xmm{i},[rsp+{32+i*16}]" for i in range(6)]
    return ";".join(["pushfq",guard,"sub rsp,208",*stores,op,args,
                     "call [rip+hal]",result,*loads,"add rsp,208",stock,"popfq"])

def rip(ins):
    return f"v{ins.address+ins.size+ins.disp:x}"

def raw(b):
    return ".byte "+",".join(map(str,b))

def cells_for(f):
    r=site
    x,y,*_=list(cs.disasm(data(r,40),r))+[None,None]
    if f=="virtual HUD" or f=="alias cap" and x.mnemonic=="lea":
        delta=x.address+x.size+x.disp
        if f=="virtual HUD":
            assert delta in (0x92d7924,0x92d7928)
            target=f"hud+{delta-0x92d7924}"
        else:
            assert delta==0x75eaee0,hex(delta)
            target="alias_table"
        emit(r,x.size,x.mnemonic+" "+re.sub(r"\[rip [^\]]+\]",f"[rip+{target}]",x.op_str))
    elif f=="pieces":
        # Preserve incoming flags (the single 5-byte load has no following CMP).
        n=x.size+(y.size if x.size<5 else 0)
        body="pushfq;cmp byte ptr [rip+pieces],0;je 1f;mov "+x.op_str.replace("0x18","0x38")+";jmp 2f;1: "+raw(x.bytes)+";2: popfq;"
        if n>x.size:
            body+=raw(y.bytes)+";"
        emit(r,n,"call stub",body+"ret")
    elif f=="particle offsets":
        at=r-(4 if r in (0xc530a,0xc5335,0x4aa60d,0x4aa666,0x4aa698) else 3)
        ins=next(cs.disasm(data(at,16),at))
        i=[0x295e8,0x295fc,0x29610].index(ins.disp)
        assert ins.disp_offset+at==r
        # Fold the variable displacement into the base without touching flags.
        reg=ins.reg_name(next(o.mem.base for o in ins.operands if o.type==capstone.x86.X86_OP_MEM))
        ops=ins.op_str.replace(reg,"r11").replace(f" + {hex(ins.disp)}","")
        emit(at,ins.size,"call stub",f"push r11;mov r11d,[rip+particle{i}];lea r11,[r11+{reg}];mov {ops};pop r11;ret")
    elif r in (0x1d488ac,0x1d488b1,0x247ad45,0x247ad4a) or x.mnemonic=="mov" and x.size==5 and f.startswith("subrender"):
        cell={0x1d488ac:"alias_s",0x1d488b1:"alias_x",0x247ad45:"pool_s",0x247ad4a:"pool_x"}.get(r,f"size_{x.operands[1].imm:x}")
        assert cell in cells
        emit(r,5,"call stub",f"mov {x.op_str.split(',')[0]},[rip+{cell}];ret")
    elif r in (0x43c38dc,0x19f4f78,0x2470ce4,0x28f1e7e):
        cell={0x43c38dc:"threads",0x19f4f78:"async_compute",0x2470ce4:"mask",0x28f1e7e:"scale"}[r]
        at=0x28f1e78 if cell=="scale" else r
        ins=next(cs.disasm(data(at,16),at))
        dest="rcx+144" if at!=r else "rip+"+rip(ins)
        src="eax" if ins.operands[0].size==4 else "al"
        emit(at,ins.size,"call stub",f"push rax;mov eax,[rip+{cell}];mov [{dest}],{src};pop rax;ret")
    elif r==0x1d70b98:
        emit(r,11,"call stub",raw(x.bytes)+";pushfq;cmp byte ptr [rip+display],0;je 1f;push rax;mov byte ptr [rsi+0x638],1;mov rax,[rip+hud];mov [rsi+0x63c],rax;mov rax,[rip+output];mov [rsi+0x654],rax;pop rax;1: popfq;vzeroupper;ret")
    elif r==0x55ff285:
        assert data(r,59)==b"\xcc"*59 # obsolete cave, left untouched
    elif r==0x247af2b:
        emit(r-6,6,"call stub","cmp byte ptr [rip+relax_pool],0;jne 1f;cmp rax,0x1fffff;ret;1: cmp rax,rax;ret")
    elif r==0x32be289:
        cmp=next(cs.disasm(data(r-8,8),r-8))
        emit(r-8,8,"call stub",f"cmp byte ptr [rip+hud_bounds],0;jne 1f;vucomiss xmm0,[rip+{rip(cmp)}];ret;1: cmp eax,eax;ret")
    elif r in (0x55cc060,0x55cc066):
        # Leaf, no live stack frame. Keep the two branches independent.
        emit(r,6,"jmp stub",f"cmp {x.op_str.split(',')[0]},[rip+rank];jbe v{y.operands[0].imm:x};jmp v{r+6:x}")
    elif r==0x4deb657:
        emit(r-6,10,"call stub","mov r11d,0;cmp rax,[rip+rank];ret")
    elif r==0x1914942:
        emit(r,x.size+y.size,"call stub",f"pushfq;cmp byte ptr [rip+letterbox],0;je 1f;vxorps xmm0,xmm2,xmm2;jmp 2f;1: vmulps xmm0,xmm2,xmm0;2: popfq;vmovlps [rip+{rip(y)}],xmm0;ret")
    elif r==0xcc552c:
        ins=next(cs.disasm(data(r+13,6),r+13))
        emit(r+13,6,"call stub",f"pushfq;cmp byte ptr [rip+compaction],0;jne 1f;mov [rip+{rip(ins)}],bl;1: popfq;ret")
    elif r in (0x2356cc2,0x3e95141):
        op=("cmp byte ptr [rip+pause],0;mov edx,r14d;je 1f;mov dl,1" if r==0x2356cc2 else
            "cmp byte ptr [rip+weather],0;mov r8b,1;je 1f;mov r8b,bl")
        emit(r,8,"nop;nop;nop;call stub",f"pushfq;{op};1: popfq;jmp v{y.operands[0].imm:x}")
    elif r==0x5267747:
        # ZF for original exit, CF for unlock. Nonzero stream falls through.
        emit(r-7,20,"call stub;je v5267cfb;jb v5267c7f",f"cmp dword ptr [rdi+0x52c],0;je 1f;mov rcx,[rip+{rip(y)}];ret;1: cmp byte ptr [rip+audio],0;je 2f;stc;2: ret")
    else:
        raise ValueError(hex(r))

for row in csv.DictReader((root/"cut10_runtime_remaining.csv").open()):
    site=int(row["site_rva"],0)
    k=row["kind"]
    if k=="cell":
        cells_for(row["family"])
        continue
    if k in ("before","after","redirect","tail","indirect"):
        call=int(row["call_rva"],0)
        x=next(cs.disasm(data(call,16),call))
        n=call+x.size-site
        assert x.op_str==row["retail_call_target"]
        if k=="indirect":
            prefix=raw(data(site,call-site))
            guard=""
            if row["family"]=="crashguard":
                skip=0xdab11f if site==0xdab0ee else 0xdab196
                guard=f"cmp byte ptr [rip+guard],0;je 1f;test rax,rax;jnz 1f;add qword ptr [rsp],{skip-site-n};ret;1:"
            body=prefix+";"+guard+saved("mov r8,"+x.op_str)+";jmp "+x.op_str
        else:
            assert x.size==5 and x.bytes[0]==(0xe9 if k=="tail" else 0xe8)
            target=f"v{x.operands[0].imm:x}"
            body="jmp [rip+hal]"
            if k=="before":
                body=saved()+";jmp "+target
            if k=="after":
                cookie=0 if site==0x48d881 else cookies.index(site)
                # The pinned constructors, memset and memcpy use register args.
                body=f"sub rsp,72;mov [rsp+32],rcx;call {target};mov [rsp+40],rax;movdqu [rsp+48],xmm0;mov rcx,[rsp+32];mov edx,{cookie};call [rip+hal];movdqu xmm0,[rsp+48];mov rax,[rsp+40];add rsp,72;ret"
        bind(k,n)
        start=call if k=="redirect" else site
        size=site+n-start
        emit(start,size,"nop;"*(size-5)+("jmp" if k=="tail" else "call")+" stub",body)
    elif site in (0x4d9da60,0x4fa8650,0x511af0):
        pad,n={0x4d9da60:(0x4d9da5b,3),0x4fa8650:(0x4fa8619,4),0x511af0:(0x511aeb,4)}[site]
        assert data(pad,5)==b"\xcc"*5
        emit(site,n,raw(bytes([0xeb,(pad-site-2)&255])))
        if site==0x511af0:
            body="vpcmpeqd xmm0,xmm0,xmm0;"+";".join(f"vmovdqu [rip+reset_array+{i}],xmm0" for i in range(0,96,16))+";vmovq [rip+reset_array+96],xmm0;ret"
        else:
            bind("short_entry",n,cont=site==0x4fa8650)
            body="jmp [rip+hal]"
        emit(pad,5,"jmp stub",body)
    elif site==0x5098990:
        bind("ended",7)
        emit(site,7,"call stub",saved()+";mov dword ptr [rcx+72],0;ret")
    elif site==0x4de69cf:
        emit(site,5,"call stub","mov edi,[rip+route];ret")
    elif site==0xb9a3bd:
        emit(site,9,"call stub","mov [r12+0x382],ax;pushfq;cmp byte ptr [rip+radio],0;je 1f;mov byte ptr [r12+0x394],6;1: popfq;ret")
    elif site==0x4de6bc0:
        bind("speaker",6)
        # Both route tests fit before the live back edge to 4de6bc6.
        emit(site-12,18,"call stub;je v4de6d93;jb v4de6fbc",
             "cmp ebp,6;jne 1f;cmp byte ptr [rip+speaker],0;je 2f;"+saved(args="lea rcx,[rsp+152];vaddss xmm1,xmm6,xmm6;mov r8,rdi;xor r9d,r9d")+";2: cmp ebp,7;ret;1: cmp ebp,7;clc;ret")
    elif site==0x3262703:
        emit(site,11,"call stub","mov [rsp+0xa8],rcx;cmp byte ptr [rip+prefetch],0;je 1f;mov ecx,r15d;sub ecx,ebp;test eax,eax;cmovne ecx,ebp;sub ecx,edx;jbe 1f;cmp ecx,4;jbe 1f;prefetcht0 [rdi+r14*8+96];1: mov rcx,[rsp+0xa8];test rcx,rcx;ret")
    elif site in (0x37a5d,0x43c41db):
        op=("cmp r10b,21;jb 1f;sub r10d,16" if site==0x37a5d else
            "cmp sil,5;jb 2f;add sil,16;2: mov [rax+0x1294],sil")
        n=8 if site==0x37a5d else 7
        emit(site,n,"call stub",raw(data(site,n))+";pushfq;cmp byte ptr [rip+expanded],0;je 1f;"+op+";1: popfq;ret")
    else:
        # Keep the stock paths for built-in indices. For the extra slots
        # call the typed engine helper, preserving registers and flags.
        assert row["family"]=="subrender index/track/shadow"
        if site in (0x1064b45,0x1065347):
            n=8
            bind("shadow",n)
            check="cmp eax,80"
            args="mov r8,rcx;mov rcx,rdx;mov rdx,rax"
            dest="r12" if site==0x1064b45 else "r15"
            result=f"mov {dest},rax;mov [rsp+200],rax"
        else:
            n=next(cs.disasm(data(site,16),site)).size
            bind("track",n)
            first=site<0x4dbe4b0
            check="cmp edi,5" if first else "cmp r12d,5"
            kind=int(site in (0x4dbd7e9,0x4dbe4ef,0x4dbe572))
            args=("mov rcx,r13;mov rdx,rdi" if first else "mov rcx,r14;mov rdx,r12")+f";mov r8d,{kind}"
            dest="r12" if first else "rbx"
            result=(f"mov {dest},[rax]" if site in (0x4dbd74d,0x4dbe4ef) else
                    f"mov [rax],{dest}" if site in (0x4dbd7e0,0x4dbe572) else
                    "mov qword ptr [rax],0")
        guard="cmp byte ptr [rip+expanded],0;je 1f;"+check+";jb 1f"
        stock="jmp 2f;1: "+raw(data(site,n))+";2:"
        emit(site,n,"call stub",saved(args=args,result=result,guard=guard,stock=stock)+";ret")

assert len(set(w["site"] for w in writes))==222
save("cut10c_calls.json",calls)
save("cut10c_templates.json",dict(cells=list(cells.items()),writes=writes))
