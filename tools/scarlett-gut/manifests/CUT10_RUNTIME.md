# Runtime entries for 51d63f3

Use `cut10_runtime_entry_detours.json` before the two M6.1 manifests (ring, then escaped). Supply all three to patch and verify in the same order. HAL consumes the resulting plan via `NVI_EXTRA_PLAN`. The plan's order is the registration order. RVAs in this table are relative to the retail image. The byte guard spans exactly the displaced instructions. The entry jump writes five bytes.

## Binding contract

- 162 ordinary entries use the indicated Win64 handler signatures. Argument positions 5 and later use offsets from the incoming stack pointer including the return address and home space. 117 have continuations. The 45 replacements have none. An optional replacement must be selected when building the image or have a stock-equivalent implementation available. Never call an intercepted entry as the original.
- 11 `cut10_before_` entries describe the preserved machine state. Supply a register-saving adapter equivalent to `larp-loader/src/callhook.rs` and tail-jump through the continuation. The callback receives the address of the saved `Regs` in RCX. It may change the return address. Do not register that callback directly. The camera selector at `8317a0` already has a naked adapter that calls the no-argument selector callback.
- 99 `cut10_subrender_replay_` entries describe the actual forwarding contract in `larp-loader/src/replay.rs`. The adapter needs the matching `REPLAY` row's dirty mask, the continuation and an entry pointer in R11. Pass through four integer and four vector arguments, R10 and eight stack words, and preserve RAX/XMM0 from the last pass. These are machine-state contracts. The source does not declare individual C prototypes for the retail callees.
- Resolve shared RVAs once. Select tracked or expanded phases at `43c38a0`, traced or normal tick at `812620`, lean or full wait at `5098940`, and dump or settings rows at `23a7a20`. Preserve the existing mode selection for the upscaler. Taken-ring specialization indices 0–3 map to `5d158a0`, `22c990`, `15e1170`, `cbc970` in that order. Object-ring index 0 is `cbbfe0`.
- Direct registration and disabling runtime installers are separate engine work. The manifest does not authorize deletion of the runtime patch primitives.

## Remaining sites

`cut10_runtime_remaining.csv` uses the start of the current write window as its key. The call column can differ when a prefix is displaced. The target is the decoded retail destination or addressing operand. For `redirect` and `tail`, verify the branch and preserve E8 versus E9. For `before` and `after`, supply register or return adapters. `indirect` requires keeping dynamic dispatch and any displaced prefix. `inline` requires instruction-specific code. `cell` needs either a baked selection or a fixed instruction sequence reading boot data. `special` records the four cases rejected by entry-only baking.

- `4d9da60` has a loop branch from `4d9da86` back into byte 3. Keep the direct interior check.
- `511af0` starts with VPCMPEQD and a RIP-relative immediate store. Its first displacement at `511af6` belongs to Cut 9. Compose with the relocated reset or perform the reset on the expanded array directly.
- `4fa8650` starts with a stack adjustment and the TLS load at `4fa8654`. The replay adapter must use the baked TLS semantics.
- `5098990` is a store inside `5098940` with an existing stack frame. Handle the end marker inside the wait adapter.

`cut10_sga_retired.csv` lists the separate 43 sites in bypassed SGA bodies. They need installer removal. Counting them as active replacements would double-count work.
