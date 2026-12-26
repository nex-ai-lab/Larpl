# Fixed byte patches

Use only a trusted manifest. The replacement bytes are executable code. This
feature is opt-in, including for direct boot. Keep the supplied set offline
until runtime startup recognizes baked bytes, especially the poolfull trap
and the all-or-nothing CAS installer.

```sh
scarlett-gut patch "$original" "$output" --tls-mode bake-thunks --entry-shim \
  --detours manifests/sga_157_detours.json --byte-patches manifests/static_byte_patches.json \
  --plan-out "$plan"
scarlett-gut verify "$original" "$output" --plan "$plan" \
  --byte-patches manifests/static_byte_patches.json
```

Schema version 1 has a nonempty `patches` array. Each entry has a unique
`name`, a 32-bit `rva` (integer, decimal string or 0x-prefixed hex string),
and distinct `expected_hex` and `replacement_hex` strings of equal, nonzero
byte length. Use contiguous hex digits. All writes must fit inside file-backed
`.text`. The full expected prologues of SGA157 and any requested detours are
reserved. The plan binds the exact manifest file bytes, including whitespace.

The supplied set uses engine revision `51d63f3`. The CAS names include the
LEA RVA. Writes start at the actual span RVA. Poolfix and spin require runtime
hook destinations. The two constant uploads and 36 CAS sites inside detoured
SGA bodies are excluded. Rebuild without the manifest to restore runtime
control of these changes.

## Extra Win64 entry detours

Append one or more `--extra-detours FILE` arguments to patch and supply
`--plan-out PLAN`. Pass the same arguments in the same order to verify with
`--plan PLAN`. The plan records all rows and any continuation RVAs keyed by
decimal title RVA. Keep the plan with the matching HAL build. The normal
`--detours` table and the entry shim still use their v1 contracts.

Each file is a nonempty JSON array. For example, the first M6.1 row with a
continuation enabled is

```json
[{
  "rva": "0xff9680",
  "expected_prologue_hex": "56574883ec78c5f857c0488b3537c7f007",
  "hal_export_name": "m6_ring_rmw_ff9680",
  "abi": "win64", "return": "void", "arguments": [],
  "end_rva_exclusive": "0xff9850",
  "jump_bytes": 5, "displaced_instruction_end_rva": "0xff9686",
  "needs_continuation": true
}]
```

Argument entries carry `register`, `type` and `name`. The title RVA and end
must match a runtime function. The displaced end is the first instruction
boundary covering five bytes. A continuation defaults to off. With it on,
supported instructions include nonvolatile pushes, aligned constant stack
allocation, NOPs and volatile-register MOV loads or LEAs. RIP displacements
are rebased. Unsupported prologues fail before output. Bind the generated
exports to matching Win64 implementations before entering the title.
