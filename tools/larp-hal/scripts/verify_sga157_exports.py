#!/usr/bin/env python3
"""Check exact AMD64 HAL export names and all HAL thunks in a baked title."""
import argparse
import hashlib
import json
from pathlib import Path

import pefile


def get_pe(path, dll):
    pe = pefile.PE(str(path), fast_load=True)
    if (pe.FILE_HEADER.Machine != 0x8664 or pe.OPTIONAL_HEADER.Magic != 0x20B
            or bool(pe.FILE_HEADER.Characteristics & 0x2000) != dll):
        raise SystemExit(f"Expected AMD64 PE32+ {'DLL' if dll else 'EXE'}: {path}")
    return pe


def export_map(path, expected):
    pe = get_pe(path, dll=True)
    pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
    by_name = {}
    for symbol in pe.DIRECTORY_ENTRY_EXPORT.symbols:
        if not symbol.name or not symbol.address or symbol.forwarder is not None:
            raise SystemExit(f"{path}: unnamed, missing or forwarded export at ordinal {symbol.ordinal}")
        name = symbol.name.decode("ascii")
        if name in by_name:
            raise SystemExit(f"{path}: duplicate export {name}")
        by_name[name] = symbol.ordinal
    if by_name.keys() != expected:
        raise SystemExit(f"{path}: missing {sorted(expected - by_name.keys())}, "
                         f"unexpected {sorted(by_name.keys() - expected)}")
    if by_name["GameInputCreate"] != 1:
        raise SystemExit(f"{path}: GameInputCreate ordinal changed")
    return by_name


def base_exports():
    path = Path(__file__).resolve().parents[1] / "def/native_vi_hal_base.def"
    names = set()
    definition = path.read_text().split("\nEXPORTS\n", 1)[1]
    for line in definition.splitlines():
        data = line.split(";", 1)[0].split()
        if data:
            # rustc exposes the internal no_mangle entry as well as the alias in the DEF.
            names.update(data[0].split("="))
    return names


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def text_section(path):
    pe = get_pe(path, dll=True)
    return next(section for section in pe.sections if section.Name.rstrip(b"\0") == b".text")


def check_naked_sga(path, expected_sga):
    pe = get_pe(path, dll=True)
    pe.parse_data_directories(directories=[
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"],
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXCEPTION"],
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_BASERELOC"],
    ])
    exports = {symbol.name.decode("ascii"): symbol.address for symbol in pe.DIRECTORY_ENTRY_EXPORT.symbols}
    unwind_ranges = [(row.struct.BeginAddress, row.struct.EndAddress) for row in pe.DIRECTORY_ENTRY_EXCEPTION]
    dir64 = pefile.RELOCATION_TYPE["IMAGE_REL_BASED_DIR64"]
    relocated = {row.rva for block in pe.DIRECTORY_ENTRY_BASERELOC for row in block.entries if row.type == dir64}
    slots = []
    entry_rvas = set()
    initial_targets = set()
    for name in sorted(expected_sga, key=lambda name: int(name.rsplit("_", 1)[1], 16)):
        rva = exports[name]
        code = pe.get_data(rva, 6)
        if len(code) != 6 or code[:2] != b"\xff\x25":
            raise SystemExit(f"{name}: expected a 6-byte jmp [rip + disp32], got {code.hex(' ')}")
        if rva in entry_rvas or any(begin < rva + 6 and rva < end for begin, end in unwind_ranges):
            raise SystemExit(f"{name}: shared trampoline entry or unexpected unwind range")
        entry_rvas.add(rva)
        slot = rva + 6 + int.from_bytes(code[2:], "little", signed=True)
        section = pe.get_section_by_rva(slot)
        if (slot % 8 or slot not in relocated or section is None
                or section.Characteristics & 0xA0000000 != 0x80000000):
            raise SystemExit(f"{name}: expected an aligned, relocatable pointer in writable data")
        slots.append(slot)
        initial_targets.add(int.from_bytes(pe.get_data(slot, 8), "little"))
    if slots != list(range(slots[0], slots[0] + 8 * len(slots), 8)):
        raise SystemExit("SGA slot targets do not follow the registration RVA order")
    if len(initial_targets) != 1:
        raise SystemExit("SGA slots do not share one initial target")
    target = initial_targets.pop() - pe.OPTIONAL_HEADER.ImageBase
    handler_section = pe.get_section_by_rva(target)
    if handler_section is None or not handler_section.Characteristics & 0x20000000 or target in entry_rvas:
        raise SystemExit("SGA initial target is not a separate executable entry")
    return len(slots)


def check_baked_title(title, exports, expected_sga):
    pe = get_pe(title, dll=False)
    pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
    names = set()
    count = 0
    descriptors = 0
    ordinals = set(exports.values())
    for desc in pe.DIRECTORY_ENTRY_IMPORT:
        if desc.dll.lower() != b"larp_hal.dll":
            continue
        descriptors += 1
        for imp in desc.imports:
            count += 1
            if imp.import_by_ordinal:
                if imp.ordinal not in ordinals:
                    raise SystemExit(f"Missing HAL ordinal {imp.ordinal}")
            else:
                name = imp.name.decode("ascii")
                if name not in exports:
                    raise SystemExit(f"Missing HAL export {name}")
                names.add(name)
    if {name for name in names if name.startswith("nvi_sga_")} != expected_sga:
        raise SystemExit("Baked title SGA imports differ from the detour manifest")
    if count != 49 + len(expected_sga):
        raise SystemExit(f"Unexpected total HAL imports: {count}")
    return {"sha256": sha256(title), "hal_imports_resolved": count, "hal_descriptors": descriptors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "full", "manifest"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--base-before", type=Path)
    parser.add_argument("--require-naked", action="store_true", help="verify frame-free SGA trampolines")
    parser.add_argument("--title", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    sga = {row["hal_export_name"] for row in manifest}
    if len(manifest) != 157 or len(sga) != 157:
        raise SystemExit("Expected 157 unique SGA names")
    expected = base_exports()
    if len(expected) != 67 or expected & sga:
        raise SystemExit("Unexpected base DEF name inventory")
    base = export_map(args.base, expected)
    full = export_map(args.full, expected | sga | {"nvi_hal_init_direct", "nvi_hal_register_sga157_v1"})
    report = {
        "base": {"exports": len(base), "sha256": sha256(args.base)},
        "full": {"exports": len(full), "sga": len(sga), "sha256": sha256(args.full)},
        "gameinput_ordinal": 1,
    }
    if args.base_before:
        if export_map(args.base_before, expected) != base:
            raise SystemExit("Base export ordinals changed")
        before, after = text_section(args.base_before), text_section(args.base)
        if before.Misc_VirtualSize != after.Misc_VirtualSize or before.get_data() != after.get_data():
            raise SystemExit("Base .text changed")
        report["base"]["text_unchanged"] = True
        report["base"]["text_sha256"] = hashlib.sha256(after.get_data()).hexdigest()
    if args.require_naked:
        report["full"]["naked_sga_jmp_rip_6b"] = check_naked_sga(args.full, sga)
    if args.title:
        report["title"] = check_baked_title(args.title, full, sga)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
