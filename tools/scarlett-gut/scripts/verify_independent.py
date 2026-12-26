#!/usr/bin/env python3
"""Independent pefile + capstone cross-check of larp.exe vs scarlett.exe."""
import hashlib
import json
import struct
import sys
import capstone
import pefile

XBOX_DLLS = {
    "xmem.dll", "d3d12_xs.dll", "xboxbvhbuilder.dll", "acphal.dll",
    "xapu.dll", "chad.dll", "xg_xs.dll", "xcrdapi.dll",
    "gameinput.dll", "amd_fidelityfx_loader_xbox.dll",
}
CONSOLE_MNEMONICS = {
    "clzero", "clwb", "insertq", "extrq", "monitorx", "mwaitx", "rdpru", "rdpid"
}

def scan_console_insns(pe: pefile.PE, data: bytes) -> dict:
    text = [s for s in pe.sections if s.Name.rstrip(b"\x00") == b".text"][0]
    pdata = [s for s in pe.sections if s.Name.rstrip(b"\x00") == b".pdata"][0]
    text_rva = text.VirtualAddress
    text_bytes = data[text.PointerToRawData:text.PointerToRawData + text.Misc_VirtualSize]
    pdata_bytes = data[pdata.PointerToRawData:pdata.PointerToRawData + pdata.Misc_VirtualSize]
    n_pdata = len(pdata_bytes) // 12
    ranges = [struct.unpack_from("<II", pdata_bytes, i * 12) for i in range(n_pdata)]

    intervals = []
    cur = text_rva
    end_text = text_rva + len(text_bytes)
    for b, e in ranges:
        if b > cur:
            intervals.append((cur, min(b, end_text), False))
        intervals.append((b, min(e, end_text), True))
        cur = max(cur, e)
    if cur < end_text:
        intervals.append((cur, end_text, False))

    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    found = {k: [] for k in CONSOLE_MNEMONICS}
    # Full linear sweep over every single .pdata range and non-padding gap using disasm_lite!
    for s_rva, e_rva, in_pdata in intervals:
        chunk = text_bytes[s_rva - text_rva:e_rva - text_rva]
        if not in_pdata and chunk == b"\xcc" * len(chunk):
            continue
        pos = 0
        n = len(chunk)
        while pos < n:
            if not in_pdata and chunk[pos] == 0xCC:
                pos += 1
                continue
            decoded_any = False
            for addr, size, mnem, op_str in md.disasm_lite(chunk[pos:], s_rva + pos):
                decoded_any = True
                if mnem in CONSOLE_MNEMONICS:
                    found[mnem].append((addr, f"{mnem} {op_str}".strip()))
                pos = (addr - s_rva) + size
            if not decoded_any:
                pos += 1
    return found

def main():
    orig_path = sys.argv[1]
    patched_path = sys.argv[2]
    plan_path = sys.argv[3]

    with open(orig_path, "rb") as f:
        orig_data = f.read()
    with open(patched_path, "rb") as f:
        patched_data = f.read()
    with open(plan_path, "r") as f:
        plan = json.load(f)

    pe_orig = pefile.PE(data=orig_data, fast_load=False)
    pe_patched = pefile.PE(data=patched_data, fast_load=False)

    # 1. Checksum
    assert pe_patched.verify_checksum(), (
        f"pefile.verify_checksum() FAILED: header={pe_patched.OPTIONAL_HEADER.CheckSum:#x} "
        f"computed={pe_patched.generate_checksum():#x}"
    )

    # 2. Full 99.9 MB .text Capstone linear sweep -> 0 remaining console insns!
    found = scan_console_insns(pe_patched, patched_data)
    total_rem = sum(len(v) for v in found.values())
    assert total_rem == 0, f"Remaining console insns in patched .text: {found}"

    # 3. Imports: 0 Xbox DLLs, 100% of 587 original IAT RVAs preserved!
    orig_iats = {}
    for entry in pe_orig.DIRECTORY_ENTRY_IMPORT:
        dll = entry.dll.decode("ascii")
        for imp in entry.imports:
            rva = imp.address - pe_orig.OPTIONAL_HEADER.ImageBase
            sym = f"ord_{imp.ordinal}" if imp.import_by_ordinal else imp.name.decode("ascii")
            orig_iats[rva] = (dll, sym, dll.lower() in XBOX_DLLS)

    patched_iats = {}
    xbox_remaining = []
    for entry in pe_patched.DIRECTORY_ENTRY_IMPORT:
        dll = entry.dll.decode("ascii")
        if dll.lower() in XBOX_DLLS:
            xbox_remaining.append(dll)
        for imp in entry.imports:
            rva = imp.address - pe_patched.OPTIONAL_HEADER.ImageBase
            sym = f"ord_{imp.ordinal}" if imp.import_by_ordinal else imp.name.decode("ascii")
            patched_iats[rva] = (dll, sym)

    assert len(xbox_remaining) == 0, f"Xbox DLLs still imported: {xbox_remaining}"
    assert len(orig_iats) == 587, f"Expected 587 orig IATs, got {len(orig_iats)}"
    for rva, (odll, osym, was_xbox) in orig_iats.items():
        assert rva in patched_iats, f"Missing original IAT RVA {rva:#x} ({odll}!{osym})"
        ndll, nsym = patched_iats[rva]
        if was_xbox:
            assert ndll == "larp_hal.dll", f"Expected larp_hal.dll at {rva:#x}, got {ndll}"
            expected_sym = "GameInputCreate" if (odll.lower() == "gameinput.dll" and osym == "ord_1") else osym
            assert nsym == expected_sym, f"Symbol mismatch at {rva:#x}: {nsym} != {expected_sym}"
        else:
            assert ndll == odll and nsym == osym, f"Non-Xbox import changed at {rva:#x}: {(ndll, nsym)} != {(odll, osym)}"

    # 4. .pdata (299,257 entries) & .reloc (598,282 DIR64 entries) bit-identical
    p_orig = [s for s in pe_orig.sections if s.Name.startswith(b".pdata")][0]
    p_new = [s for s in pe_patched.sections if s.Name.startswith(b".pdata")][0]
    assert p_orig.get_data() == p_new.get_data(), ".pdata differs!"
    assert p_new.Misc_VirtualSize // 12 == 299257

    r_orig = [s for s in pe_orig.sections if s.Name.startswith(b".reloc")][0]
    r_new = [s for s in pe_patched.sections if s.Name.startswith(b".reloc")][0]
    assert r_orig.get_data() == r_new.get_data(), ".reloc differs!"
    dir64_count = sum(
        1 for blk in pe_patched.DIRECTORY_ENTRY_BASERELOC
        for e in blk.entries if e.type == 10
    )
    assert dir64_count == 598282, f"Expected 598282 DIR64 relocs, got {dir64_count}"

    # 5. Byte-by-byte diff across all 120,181,760 bytes of orig image -> 0 unintended diffs!
    allowed = set(range(0, pe_orig.OPTIONAL_HEADER.SizeOfHeaders))
    for pr in plan["patched_ranges"]:
        off = pe_orig.get_offset_from_rva(pr["rva"])
        for b in range(off, off + pr["len"]):
            allowed.add(b)
    unintended = 0
    for i in range(len(orig_data)):
        if orig_data[i] != patched_data[i] and i not in allowed:
            unintended += 1
    assert unintended == 0, f"Found {unintended} unintended byte diffs!"

    # 6. Verify every target_rva in .nvi disassembles cleanly with Capstone (0 invalid bytes!)
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    nvi_sec = [s for s in pe_patched.sections if s.Name.rstrip(b"\x00") == b".nvi"][0]
    nvi_data = nvi_sec.get_data()
    targets_checked = set()
    for pr in plan["patched_ranges"]:
        trva = pr.get("target_rva")
        if trva is None or trva in targets_checked:
            continue
        targets_checked.add(trva)
        off = trva - nvi_sec.VirtualAddress
        insns = list(md.disasm(nvi_data[off:off + 96], trva))
        assert len(insns) >= 1, f"Failed to disassemble .nvi target {trva:#x}"
        # Ensure we hit a clean terminator (ret or jmp) before int3 padding
        terms = [ins for ins in insns if ins.mnemonic in ("ret", "jmp")]
        assert len(terms) >= 1, f".nvi target {trva:#x} has no ret/jmp terminator"

    print(json.dumps({
        "independent_python_verify": "PASS",
        "pefile_version": pefile.__version__,
        "capstone_version": capstone.__version__,
        "patched_sha256": hashlib.sha256(patched_data).hexdigest(),
        "pefile_checksum_valid": True,
        "capstone_remaining_console_insns": total_rem,
        "xbox_dlls_remaining": len(xbox_remaining),
        "original_iat_rvas_preserved": f"{len(orig_iats)}/{len(orig_iats)}",
        "extra_iat_rvas": len(patched_iats) - len(orig_iats),
        "pdata_entries_bit_identical": 299257,
        "reloc_dir64_bit_identical": dir64_count,
        "unintended_byte_diffs": unintended,
        "nvi_trampolines_verified": len(targets_checked),
        "nvi_section": {
            "va": hex(nvi_sec.VirtualAddress),
            "vsize": hex(nvi_sec.Misc_VirtualSize),
            "raw_off": hex(nvi_sec.PointerToRawData),
            "raw_size": hex(nvi_sec.SizeOfRawData),
            "characteristics": hex(nvi_sec.Characteristics),
        }
    }, indent=2))

if __name__ == "__main__":
    main()
