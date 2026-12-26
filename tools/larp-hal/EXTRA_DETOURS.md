# Win64 extra dispatch

Build with `NVI_EXTRA_PLAN=/absolute/path/to/verified-plan.json` and
`--features full-sga157` for direct boot. The plan comes from
`scarlett-gut patch --extra-detours … --plan-out …`. Verify it against the
same manifests and executable. Rebuild when the plan changes. Unset
`NVI_EXTRA_PLAN` for the original DLL export set.

The optional v2 extension leaves the v1 platform and SGA structures intact.
During runtime initialization, resolve `nvi_hal_extra_abi_version` and require
2. Construct one `NviExtraBindingV2` per plan row in manifest order using
the title RVA, continuation RVA (zero if absent) and process-lifetime
Win64 function pointer. Call `nvi_hal_register_extra_detours` once with
the version, byte size of `NviExtraRegistrationV2`, count and array address.
Require `NVI_S_OK` before dispatch. Invalid or repeated registrations fail.
The host must use the correct function signatures. Trampolines tail-jump
without changing the Win64 arguments or return path.

For a callback to the original function, add the nonzero RVA from
`nvi_hal_extra_continuation_rva(title_rva)` to the main image base.
Never call the patched entry recursively. Direct init requires the optional
table to be registered before the runtime returns success.

Cut 10c plans also export nvi_hal_configure_boot_v1. See the matching
patcher's CUT10C_BOOT_CELLS.md for the 35 values, exact section layout,
adapter signatures and registration order. Supply the verified executable's
mapped .nvbc and complete the one-shot call before returning from runtime
init. Direct startup requires successful publication for that image.
