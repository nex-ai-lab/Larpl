# Cut 10c boot cells and dispatch

This is an offline retail bake. No title code needs to be writable for the 223
locations in `manifests/cut10_runtime_remaining.csv`. The engine still has
to select this boot path, supply callbacks and data, suppress the old installers
(including the 43 retired SGA writes) and prove page protection through boot.
The baked SGA path still refuses experimental virtual HUD.

## Build and verify

Use the same manifest order for both commands. The call group is indivisible.
`--call-redirects` is an alias for the repeatable `--extra-detours` option.
Only the checked-in Cut 10c templates can inject adapters. A different input,
even with `--allow-unpinned`, or an incomplete group fails. The original
M6.2 manifest is accepted directly. Its 14 rows, five interior relays and
tail included, require the 16+7 fixed manifest. The five incoming E8s target
the relays. Their destinations tail-jump via IAT so the incoming return
address survives. Two relay destinations originally held non-branch opcodes.

```bash
m=../wt-native-vi-m6-3-host-wiring/crates/larp-recomp/manifests
opts=(--byte-patches manifests/cut10c_fixed.json
      --extra-detours manifests/cut10_runtime_entry_detours.json
      --extra-detours "$m/m6_1_ring_rmw_detours.json"
      --extra-detours "$m/m6_1b_escaped_rmw_detours.json"
      --extra-detours "$m/m6_2_readbacks_detours.json"
      --call-redirects manifests/cut10c_calls.json)
mkdir -p out
scarlett-gut patch ../re-db/scarlett.exe out/converted.exe --plan-out out/stack.json \
  --tls-mode bake-thunks --entry-shim --detours manifests/sga_157_detours.json \
  --bake-subrender-arrays "${opts[@]}"
scarlett-gut verify ../re-db/scarlett.exe out/converted.exe --plan out/stack.json \
  -o out/stack_verified.json "${opts[@]}"
```

Build HAL with `full-sga157` and absolute `NVI_EXTRA_PLAN` pointing at the
verified stack. The generated DLL keeps v2 row order, including the 93
Cut 10c slots after the 272 existing entries and 22 M6 rows. The runtime must
register all 387 rows once, including stock forwarding or no-op observers
for disabled features. There is no implicit fallback. Rebuild the DLL
when the stack changes.

## Binary layout

Find exactly one section named `.nvbc` at RVA `0x0b06d000`, flags
`0xc0000040` (RW initialized data, NX), VirtualSize 525496. Verify the range
fits SizeOfImage, the base is 64-byte aligned and the header and all 35
descriptors match the verified plan's build. Reject stale, duplicate, missing
or unknown rows. Integers are little endian and offsets section-relative.

| Offset | Meaning |
|---|---|
| 0 | Eight ASCII bytes `NVIBC001` |
| 8 | Eight u32s in order, 1 (version), 525496 (bytes), 64 (first row), 32 (stride), 35 (count), 1216 (alias array), 65535 (capacity), 8 (element bytes) |
| 40 | u32 publication marker, initially 0, HAL writes 1 last |
| 44–63 | Zero |
| 64 + 32i | NUL-padded 16-byte key, u64 value, u64 inclusive maximum |
| 1184–1215 | Zero alignment padding |
| 1216 | 65,535 zeroed 8-byte page slots, referenced directly by four LEAs |

Configure before any title thread or dispatch, inside runtime init or before
hosted direct init. Construct a separate 35-element u64 array in this order.
Call `nvi_hal_configure_boot_v1(base + rva, VirtualSize, values, 35)` once.
HAL checks pristine bytes, all keys, maxima, zero padding and array, and
cross-field constraints before copying any value. Abort startup on any
nonzero HRESULT. A failed value validation latches failure. A call on a
scratch copy cannot authorize the mapped image. Hosted startup must supply
DirectInitV1. Validate display and device limits in the runtime before calling.

| Index | Key | Value |
|---|---|---|
| 0–1 | hud, output | Nonzero packed width + (height << 32) for both pairs. Supply the actual UI size even in stock mode. Zero placeholders must be replaced. |
| 2–3 | display, scale | Boolean settings override. Temporal scale is f32 bits 0x3f2aaaab or 0x3f800000. |
| 4–5 | pool_s, pool_x | Nonzero u32 bytes in 2 MiB units of alignment, stock 0x5200000 and 0x4000000 |
| 6–7 | relax_pool, hud_bounds | Boolean pool check bypass and HUD bounds override |
| 8–9 | alias_s, alias_x | Choose (0x1290, 0x2c60) or (65535, 65535) together. Coordinate HLE page count. |
| 10–15 | pieces, letterbox, audio, weather, pause, compaction | Boolean choices for all 13 loads at +0x38 instead of +0x18, bar removal, unlock exit, persistence from BL, show exit, skip dynamic compaction store |
| 16–20 | threads, mask, rank, async_compute, expanded | 1–8, (1 << threads) − 1, rank 4 stock or 9 expanded, two booleans. Stock permits at most 5. Expansion requires async compute off. |
| 21–25 | radio, route, speaker, prefetch, guard | Boolean radio, route 2 or 6, boolean speaker send, bounded RT prefetch and null-child guard. Keep controller choices consistent with device state. |
| 26–31 | size_73c0, size_9960, size_2be0, size_2b90, size_860, size_2b7b0 | Stock hex values in names or expanded 0x11510, 0xc290, 0xc2a0, 0xc260, 0x910, 0x2b8a0 |
| 32–34 | particle0, particle1, particle2 | Stock 0x295e8, 0x295fc, 0x29610 or expanded 0x2b7b0, 0x2b818, 0x2b880 |

All size and particle cells follow expanded together. They reserve through
index 25. Alloc/free pairs share cells. Cut 9 reserves 52 arrays in .nvsr.
The settings copy replays its store and vzeroupper in .nvi, retiring the
59-byte cave at 55ff285. The alias array stays writable. Runtime controller
changes, if enabled, must update aligned data only. The route table outside
.text and HUD recreation policy remain engine responsibilities.

## Calling contracts

The generated manifests give exact guard bytes and original RVAs.
`scripts/gen_cut10c.py` is the assembly source. The templates contain only
signed PC-relative fixups with ELF addends. Static verification reconstructs
the whole image, ranges, exception data and cell section from retail bytes.
Run the Windows test `walk_cut10c_image` from the crate root with the two
files in out/ still present. Require its printed record and boundary counts.

* Direct calls and the haptics tail retain the retail ABI and E8/E9. Preserve
  the SysDep load and share the 5df640 slot between wait and trace.
* Before, ended and indirect observers receive the loader's Regs layout in
  RCX, nine u64s in order R11, R10, R9, R8, RDX, RCX, RAX, flags, return.
  Saved volatile registers and flags are restored from that block. XMM0–5
  are preserved separately. Indirect observers additionally receive caller
  RSP in RDX and the dynamic target in R8. The stub replays the prefix and
  tail-dispatches the original operand. Bind observers, never wrappers that
  themselves invoke the target. Crashguard skips null children to dab11f or
  dab196 using the existing loader's return-slot adjustment. Shadow-stack
  compatibility for those two skip paths has not been tested.
* After calls invoke the pinned register-argument callee with its own home
  area, then call the Win64 observer with original RCX and the zero-based
  Built cookie in EDX (track_made has its own slot and cookie 0). The title
  receives the original RAX and XMM0. No generic stack-argument forwarding.
* Track slots call track_cell(entry, slot, kind) and operate on its returned
  address. Shadow slots call shadow_view(row, scaled, index). Existing indices
  execute their original instructions. Speaker receives Regs, twice XMM6's
  low float, RDI and zero. Supply the runtime send wrapper, including the
  current pad route. Rust-ABI helpers need Win64 wrappers.
* 4d9da60 uses padding 4d9da5b for a whole-function replacement. The retry
  target at +3 stays intact. 4fa8650 uses padding 4fa8619 and a continuation
  that replays the stack allocation then resumes at the baked TLS call (+4).
  Bind the replay adapter with mask 0. At 511af0 a short jump via 511aeb
  resets all 104 bytes of the relocated worker array without touching the
  two Cut 9 operands. At 5098990 an observer runs in a nested call before
  replaying the seven-byte store in the live wait frame.
