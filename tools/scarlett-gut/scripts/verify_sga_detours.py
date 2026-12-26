#!/usr/bin/env python3
import json
import struct
import sys

import capstone
import pefile

HAL_DLL = "larp_hal.dll"
COMPACTION_FN_RVA = 0xCC5160
COMPACTION_SITES = (0xCC5533, 0xCC5539)
COMPACTION_FLAGS = (0x840D8B0, 0x840D8B1)


def section(pe, name):
    return next(s for s in pe.sections if s.Name.rstrip(b"\x00") == name)


def read(pe, data, rva, n):
    off = pe.get_offset_from_rva(rva)
    return data[off:off + n]


def hal_imports(pe):
    slots = {}
    for desc in pe.DIRECTORY_ENTRY_IMPORT:
        if desc.dll.decode().lower() != HAL_DLL:
            continue
        for imp in desc.imports:
            slots[imp.address - pe.OPTIONAL_HEADER.ImageBase] = imp.name.decode() if imp.name else None
    return slots


def pdata_range(pe, data, rva):
    sec = section(pe, b".pdata")
    raw = data[sec.PointerToRawData:sec.PointerToRawData + sec.Misc_VirtualSize]
    for i in range(len(raw) // 12):
        begin, end = struct.unpack_from("<II", raw, i * 12)
        if begin == rva:
            return begin, end
    raise SystemExit(f"no .pdata entry starts at {rva:#x}")


def main():
    orig_path, base_path, base_plan_path, step2_path, manifest_path, out_path = sys.argv[1:7]
    orig = open(orig_path, "rb").read()
    base = open(base_path, "rb").read()
    step2 = open(step2_path, "rb").read()
    manifest = json.load(open(manifest_path))
    pe_orig = pefile.PE(data=orig, fast_load=True)
    pe_step2 = pefile.PE(data=step2, fast_load=True)
    pe_step2.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
    nvi = section(pe_step2, b".nvi")
    nvi_lo, nvi_hi = nvi.VirtualAddress, nvi.VirtualAddress + nvi.Misc_VirtualSize
    text = section(pe_orig, b".text")
    slots = hal_imports(pe_step2)
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)

    errors = []
    rows = []
    for entry in manifest:
        rva = int(entry["rva"], 16)
        name = entry["hal_export_name"]
        prologue = bytes.fromhex(entry["expected_prologue_hex"])
        row = {"rva": entry["rva"], "hal_export_name": name}
        if read(pe_orig, orig, rva, len(prologue)) != prologue:
            errors.append(f"{rva:#x}: prologue mismatch against the original image")
        patched = read(pe_step2, step2, rva, len(prologue))
        if patched[0] != 0xE9:
            errors.append(f"{rva:#x}: no e9 at the detour site")
            continue
        stub = rva + 5 + struct.unpack_from("<i", patched, 1)[0]
        row["stub_rva"] = f"{stub:#x}"
        if not nvi_lo <= stub < nvi_hi:
            errors.append(f"{rva:#x}: jump target {stub:#x} is outside .nvi")
            continue
        if patched[5:] != prologue[5:]:
            errors.append(f"{rva:#x}: bytes after the 5-byte jump changed")
        stub_bytes = read(pe_step2, step2, stub, 6)
        if stub_bytes[:2] != b"\xff\x25":
            errors.append(f"{rva:#x}: stub at {stub:#x} is not ff 25")
            continue
        iat = stub + 6 + struct.unpack_from("<i", stub_bytes, 2)[0]
        row["iat_rva"] = f"{iat:#x}"
        row["import"] = slots.get(iat)
        if slots.get(iat) != name:
            errors.append(f"{rva:#x}: IAT {iat:#x} imports {slots.get(iat)!r}, expected {name!r}")
        rows.append(row)

    detour_names = {e["hal_export_name"] for e in manifest}
    hal_detour_imports = sorted(n for n in slots.values() if n and n.startswith("nvi_sga_"))
    if set(hal_detour_imports) != detour_names or len(hal_detour_imports) != len(manifest):
        errors.append("nvi_sga_ imports of the HAL DLL differ from the manifest export names")

    text_lo = text.PointerToRawData
    text_hi = text_lo + text.Misc_VirtualSize
    diff_offsets = [i for i in range(text_lo, text_hi) if base[i] != step2[i]]
    allowed = set()
    for entry in manifest:
        off = pe_orig.get_offset_from_rva(int(entry["rva"], 16))
        allowed.update(range(off, off + 5))
    detour_diffs = [o for o in diff_offsets if o in allowed]
    relinked = set()
    for r in json.load(open(base_plan_path))["patched_ranges"]:
        off = pe_orig.get_offset_from_rva(r["rva"])
        relinked.update(range(off, off + r["len"]))
    stray = [o for o in diff_offsets if o not in allowed and o not in relinked]
    if stray:
        errors.append(f"{len(stray)} .text bytes differ from the Wave 2B image outside detour and console-patch sites")

    fn_lo, fn_hi = pdata_range(pe_orig, orig, COMPACTION_FN_RVA)
    overlap = [e["rva"] for e in manifest if fn_lo <= int(e["rva"], 16) < fn_hi]
    if overlap:
        errors.append(f"detours overlap the compaction function: {overlap}")
    compaction = []
    for site, flag in zip(COMPACTION_SITES, COMPACTION_FLAGS):
        raw = read(pe_orig, orig, site, 6)
        insn = next(md.disasm(raw, site))
        target = site + insn.size + struct.unpack_from("<i", raw, 2)[0]
        same = raw == read(pe_step2, step2, site, 6) == base[pe_orig.get_offset_from_rva(site):pe_orig.get_offset_from_rva(site) + 6]
        compaction.append(
            {
                "site": f"{site:#x}",
                "bytes": raw.hex(),
                "insn": f"{insn.mnemonic} {insn.op_str}",
                "store_target_rva": f"{target:#x}",
                "identical_in_orig_base_step2": same,
            }
        )
        if target != flag or not same or insn.size != 6:
            errors.append(f"compaction site {site:#x} did not decode or changed")
    fn_orig = read(pe_orig, orig, fn_lo, fn_hi - fn_lo)
    fn_step2 = read(pe_step2, step2, fn_lo, fn_hi - fn_lo)
    if fn_orig != fn_step2:
        errors.append("compaction function body changed")

    report = {
        "passed": not errors,
        "manifest_entries": len(manifest),
        "detours_walked": len(rows),
        "prologue_mismatches": sum("prologue mismatch" in e for e in errors),
        "hal_nvi_sga_imports": len(hal_detour_imports),
        "text_bytes_changed_vs_wave2b": len(diff_offsets),
        "text_bytes_changed_in_detour_sites": len(detour_diffs),
        "text_bytes_changed_in_relinked_console_sites": len(diff_offsets) - len(detour_diffs) - len(stray),
        "text_bytes_changed_elsewhere": len(stray),
        "compaction_function": {"rva": f"{fn_lo:#x}", "end": f"{fn_hi:#x}", "bit_identical": fn_orig == fn_step2, "detours_inside": overlap},
        "compaction_sites": compaction,
        "detours": rows,
        "errors": errors,
    }
    json.dump(report, open(out_path, "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "detours"}, indent=2))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
