# Native-VI Convert

This standalone CLI assembles a user-local Native-VI installation. It uses the
game files you already have and leaves the game directory read-only. Keep the
output outside Git worktrees.

```powershell
native-vi-convert.exe convert --game-dir 'D:\Games\Title' --tools-dir 'D:\Native VI Tools' --out-dir 'D:\Native VI'
native-vi-convert.exe verify --out-dir 'D:\Native VI'
```

On Linux, run `native-vi-convert` with the native Linux companion executables and
the Windows AMD64 HAL DLL. The tools directory contains `scarlett-gut`,
`native_vi_hal.dll`, `native-vi-shader-baker`, and optionally
`native-vi-baker` and `larp.exe`. On Windows the companion executables use
`.exe`. All companions you supply run with your permissions.

- The default inputs are `scarlett.exe` and `shaders.rpf`. Use `--title-exe`
  for another path to the supported title. `scarlett-gut` enforces its pinned
  title SHA-256 when patching. `--dry-run` checks paths and hashes inputs
  without invoking the companions or writing output.
- `--gpu-profile` takes a baker preset or JSON path. `--tune-table` is used by
  the bake, verifier, and launcher. `--pipelines-bin` supplies a catalog for
  baking and verifying compiler-free helpers. Shader verification checks the
  entire input corpus, including aliases, and checks the helpers required by
  the supplied catalog. Use a shader baker with `verify --compiler-free`
  support and a runtime built against the matching shader cache scope and GPU
  profile. `--skip-shaders` requires a runtime that supports live shader
  translation.
- `--nvtex-req` takes a local request log. Relative source paths resolve from the
  request log directory. The default is uncompressed NVTEX1. Add `--nvtex2`
  for a GDeflate mip store, or `--skip-textures` to omit the texture step.
- `--nvds-req reads.tsv` converts the runtime's exact-key recording to
  `assets/nvds.pack` and `assets/nvds.index`. Either DirectStorage option
  enables `LARP_PC_DSTORAGE=1` in the generated launcher. Supply the Microsoft
  DirectStorage 1.3 x64 DLL pair beside the running executable separately.
  Without the pair the engine falls back to its normal storage path.
- `--pe-gut`, `--hal-dll`, `--shader-baker`, and `--asset-baker` override
  companion paths. The manifest records CLI versions and fingerprints the
  HAL and optional runtime by SHA-256.
- `--sga-detours` optionally passes a scarlett-gut detour manifest through to
  the patcher. The converter validates every resulting HAL import against the
  staged DLL and records the baked count. The full 157-slot package also
  requires the graphics-state continuation and the hosted HAL registration
  export. Launch it with the matching SGA157-aware larp runtime. Partial SGA
  packages are limited to PE/HAL verification.

For direct boot, add `--direct-boot` and provide `sga_157_detours.json`,
`native_vi_hal.dll` (full SGA157), and `native_vi_runtime.dll` in the
tools directory. You can override those paths with `--sga-detours`,
`--hal-dll`, and `--runtime-dll`. The converter runs `scarlett-gut patch-dll`
on the local `Bink2Scarlett.dll` to bind its XMem imports to the HAL. It
stages the resulting DLL and by default copies `libHttpClient.GDK.dll` from the game
directory. Windows can bind both before the entry shim runs.
Launch `Native-VI.exe` or use the generated launcher with
`-GameDir` if the original content has moved. Direct startup reads
`native-vi-game-dir.txt` when `LARP_GAME_DIR` is unset. Install the
Windows x64 Visual C++ runtime and supply the matching app-local
`D3D12\D3D12Core.dll` if the chosen graphics configuration requires Agility.

On Windows, run `Launch-Native-VI.cmd` or `launch-native-vi.ps1` from the
installation. The hosted launcher uses the staged `larp.exe`, or takes `-Runtime`
to point to a compatible local copy. If the game moved or was converted on
Linux, pass `-GameDir` and, when needed, `-TitleExe` for the original. Leave
the original game content in its game directory. The converter reports
`Bink2Scarlett.dll` separately as the title's movie dependency under the
runner's import policy.

Conversion stages files privately and publishes only after verification.
`verify` checks the manifest checksum, every published payload hash, the
PE64 import and HAL headers, and shader/texture pack structure. It also
walks app-local dependencies transitively, including delay imports, resolved
export forwarders, and the direct runtime, and rejects Xbox platform
dependencies. A shader
installation includes the verified alias build and record counts in its
manifest, along with SHA-256 fingerprints of `shaders.data` and `shaders.index`.
The checksum detects corruption and is stored alongside the manifest.
Runtime-generated cache files are outside the published inventory.

```sh
cargo test --release --locked
cargo xwin build --release --target x86_64-pc-windows-msvc --locked
```

## Experimental fixed byte patches

For offline checks, pass `--byte-patches <manifest.json>` to `convert`.
Only use a trusted schema-v1 manifest from the matching scarlett-gut sources.
The converter passes the staged copy to both patch and verify. The installation
records the patch count and SHA-256 and includes `static_byte_patches.json`.
Standalone `verify --out-dir <installation>` checks every replacement in
file-backed `.text` and the PE checksum. Add `--byte-patches <manifest.json>`
to require the exact original manifest hash as well.

The supplied set needs runtime guards before live use. In particular, the
poolfull installer would skip the counter hook and the CAS installer would
reject the mixed table. Omit the option to keep existing launch behavior.

## Experimental recording-thread array relocation

Pass `--bake-subrender-arrays` to `convert` to have scarlett-gut move the
recording-thread arrays into a writable `.nvsr` section. The option is off by
default, and a conversion without it does not pass the flag, accepts no `.nvsr`
section and writes the same manifest as before.

With the option, the converter requires the scarlett-gut plan and its verify
report to carry the same relocation map, checks the `NVISR01` marker of the
output against that map, and records `subrender_arrays_baked` in the manifest.
Standalone `verify` rejects an installation whose `.nvsr` section and manifest
disagree.

Only launch such an EXE with a runtime that reads the `.nvsr` marker. An older
runtime would move the arrays again at boot and fail on the rewritten code.

### Read-only title code

Use the complete v5 tools directory with the pinned Cut 10c HAL. For an offline
conversion check with the title and its two companion DLLs, run

```powershell
.\native-vi-convert.exe convert --game-dir D:\Game --tools-dir . --out-dir D:\NativeVI --readonly-text --skip-shaders --skip-textures
.\native-vi-convert.exe verify --out-dir D:\NativeVI
```

This option implies direct boot and recording-thread relocation. It selects
`cut10c_fixed.json` (16 fixed writes plus seven paired call patches), the
runtime entries, the three M6 files in order and the calls manifest for
both patch and verify. The resulting image includes 35 boot cells and 387
HAL v2 callbacks. Runtime selection of M6 is separate and defaults to stock.
The image and HAL hashes are pinned to the verified stack. Omitting
`--readonly-text` retains the standalone byte-patch and relocation options.


### Offline HTTP with the v7 tools

Pass `--readonly-text --rehost-http` to `convert` and `--rehost-http` to
`verify`. Use the matching Cut 18b patcher and HAL. The converter needs
`Bink2Scarlett.dll` from the game directory and skips `libHttpClient.GDK.dll`.
Verification checks the pinned image and HAL, resolves all 632 HAL imports
including the 38 HTTP slots, and rejects an installed HTTP DLL or a dependency
on it. Omit the flag on both commands for the original v5 package.

## Offline PC Cut 1

Use the matching scarlett-gut build and its manifests directory.

```sh
native-vi-convert convert --pc-cut1 --game-dir "$game" --tools-dir "$manifests" \
  --pe-gut "$gut" --out-dir "$out"
```

Add `--dry-run` to check the retail, fixed-write and Cut 1 manifest
digests without starting the baker or creating output. This mode implies
direct boot, keep-index0, read-only code, subrender relocation and both
HTTP and Bink rehosting. The output contains `Native-VI-cut1.exe`,
`cut1_plan.json`, `static_byte_patches.json`, `patch-plan.json` and
`verify.json`. The latter two must agree on `pc_cut1_sha256`.

This is an offline PE check. It stages no runtime, assets, launchers or
HAL. Pass `--hal-dll` during emission to additionally check all 657 HAL
imports against a proposed companion DLL. The converter also checks the
runtime registration exports, including `nvi_hal_register_sga154_v1` and
`nvi_hal_extra_slot_count`, even during a dry run. The legacy keep-index0 HAL
lacks the five RR observers and the apply export. The baker's
`manifests/CUT1.md` describes the 154 SGA slots, 392 extra slots and
continuation contract the runtime must implement.
