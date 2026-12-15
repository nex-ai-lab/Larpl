"""Checks the no-rt replacement shaders: none may ask for ray tracing (SFI0 tier 1.1 bit)
or bind a ray-tracing structure (PSV0 resource kind 16, or t248-t251 space1), or larp
refuses them on a card without ray tracing. Prints each, exits 1 on a failure."""
import glob
import os
import struct
import sys


def parts(b):
    n = struct.unpack_from("<I", b, 28)[0]
    offsets = struct.unpack_from("<%dI" % n, b, 32)
    out = {}
    for o in offsets:
        size = struct.unpack_from("<I", b, o + 4)[0]
        out[b[o:o + 4].decode()] = b[o + 8:o + 8 + size]
    return out


def info(path):
    p = parts(open(path, "rb").read())
    rt = "SFI0" in p and struct.unpack_from("<Q", p["SFI0"], 0)[0] & 0x100000 != 0
    psv = p["PSV0"]
    o = 4 + struct.unpack_from("<I", psv, 0)[0]
    count = struct.unpack_from("<I", psv, o)[0]
    o += 4
    structures = []
    if count:
        stride = struct.unpack_from("<I", psv, o)[0]
        o += 4
        for i in range(count):
            kind_type, space, lower, upper = struct.unpack_from("<4I", psv, o + i * stride)
            kind = struct.unpack_from("<I", psv, o + i * stride + 16)[0] if stride >= 24 else None
            if kind == 16 or (space == 1 and 248 <= lower <= 251):
                structures.append((kind_type, space, lower, upper, kind))
    return rt, structures


base = sys.argv[1]
failed = False
files = sorted(glob.glob(os.path.join(base, "no-rt", "**", "*.dxil"), recursive=True))
for f in files:
    rt, structures = info(f)
    ok = not rt and not structures
    failed |= not ok
    print(("ok  " if ok else "FAIL"), os.path.relpath(f, base), "rt-feature:", rt, "structures:", structures)
    # (control: the ray-traced original of the same program should show what this check looks for)
    original = os.path.join(base, os.path.basename(f))
    if os.path.isfile(original):
        print("    original:", info(original))
if not files:
    print("FAIL no no-rt shaders")
    failed = True
sys.exit(1 if failed else 0)
