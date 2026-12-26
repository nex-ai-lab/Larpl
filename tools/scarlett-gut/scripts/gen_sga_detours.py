#!/usr/bin/env python3
import hashlib
import json
import sys

STEP1 = [
    (0x33CC0, "bind_draw_vertex_streams"),
    (0x4D9EFD0, "fill_gfx_tables"),
    (0x4DA8BD0, "bind_shader_params"),
    (0x4DA9EC0, "clear_bound_slots"),
    (0x4EEC8E0, "fill_cmp_tables"),
    (0x4FD2B50, "copy_srv_gated"),
    (0x4FD2BF0, "copy_cbv_gated"),
    (0x4FD2C60, "copy_uav_gated"),
]

STEP2 = [
    (0x32130, "flush_gfx_root_args"),
    (0x32520, "flush_gfx_state"),
    (0x56A20, "dispatch_gfx_list"),
    (0x575F0, "reapply_cached_state"),
    (0x94360, "indirect_dispatch_cmp_item"),
    (0xBFA70, "draw"),
    (0x13E340, "dispatch_cmp_list"),
    (0x274750, "draw_indexed_single"),
    (0x248C140, "set_cached_resource"),
    (0x248C2A0, "flush_cmp_state_gfx_list"),
    (0x248C6B0, "flush_cmp_state_cmp_list"),
    (0x248CA90, "indirect_dispatch_item"),
    (0x248CBE0, "indirect_dispatch_heap"),
    (0x248CD20, "indirect_dispatch_cmp_heap"),
    (0x248CE00, "draw_indexed"),
    (0x248D000, "indirect_draw_item"),
    (0x248D1B0, "indirect_draw_heap"),
    (0x248D350, "indirect_draw_indexed_item"),
    (0x248D500, "indirect_draw_indexed_heap"),
    (0x4E33E10, "indirect_mesh_item"),
    (0x555E640, "dispatch_mesh"),
    (0x555E800, "indirect_mesh_heap"),
]

STEP2_CATEGORIES = ("inline_packet_writer", "draw_entry")
PROLOGUE_BYTES = 24


def export_name(rva, role):
    return f"nvi_sga_{role}_{rva:x}"


def build(cutlist):
    by_rva = {int(f["rva"], 16): f for f in cutlist["functions"]}
    step2_cut = {r for r, f in by_rva.items() if f["category"] in STEP2_CATEGORIES}
    step2_ours = {r for r, _ in STEP2}
    if step2_cut != step2_ours:
        raise SystemExit(
            f"step 2 set differs from the cut-list: missing {sorted(map(hex, step2_cut - step2_ours))}, "
            f"extra {sorted(map(hex, step2_ours - step2_cut))}"
        )
    entries = []
    for rva, role in STEP1 + STEP2:
        if rva not in by_rva:
            raise SystemExit(f"{rva:#x} is not in the cut-list")
        prologue = by_rva[rva]["prologue_hex"].lower()
        if len(bytes.fromhex(prologue)) != PROLOGUE_BYTES:
            raise SystemExit(f"{rva:#x} prologue is not {PROLOGUE_BYTES} bytes")
        entries.append(
            {
                "rva": f"{rva:#x}",
                "expected_prologue_hex": prologue,
                "hal_export_name": export_name(rva, role),
            }
        )
    rvas = [e["rva"] for e in entries]
    names = [e["hal_export_name"] for e in entries]
    if len(set(rvas)) != len(rvas) or len(set(names)) != len(names):
        raise SystemExit("duplicate rva or export name")
    return entries


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: gen_sga_detours.py <sga_cutlist.json> <out_manifest.json>")
    raw = open(sys.argv[1], "rb").read()
    entries = build(json.loads(raw))
    text = json.dumps(entries, indent=2) + "\n"
    with open(sys.argv[2], "w") as out:
        out.write(text)
    print(
        f"cutlist sha256={hashlib.sha256(raw).hexdigest()} entries={len(entries)} "
        f"step1={len(STEP1)} step2={len(STEP2)} manifest sha256={hashlib.sha256(text.encode()).hexdigest()}"
    )


if __name__ == "__main__":
    main()
