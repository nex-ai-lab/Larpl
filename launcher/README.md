# LMB Launcher · Xbox Series (GDK) Runtime Shell for Windows x64

The launcher keeps every setting in `lmb.toml` beside `larp-launcher.exe`. On first open it imports v0.6 `options.ini`, `settings.ini`, `env.ini` and `game-dir.txt` into `lmb.toml` once, archives the old files under `data/migrated-v06-<ts>/` and shows a dismissible banner. Saves are never touched.

Place `larp-launcher.exe` beside the extracted release's `bin` folder and double-click it. An older-style install opens setup or Home. A native install that is not ready opens Native Setup.

### Native Setup

Native Setup turns title files you legally own into a local install. It needs a source folder and an install folder. It checks free disk space and your hardware before it starts.

1. Choose the source folder. Missing files are listed by name.
2. Select Prepare to Play. Setup prepares the game files as `larp.exe` in the install folder.
3. Let setup finish the texture packs. Play needs every `.txp` pack. You can pause the bake and resume it later. Finished packs are skipped. Complete packs already in `packs` that match your source folder are used without baking again.
4. Pre-bake shaders on this PC if you want fewer first-time hitches. This step is optional. The runtime can prepare them while you play.

Settings stay locked until the game files are ready. A banner on the settings pages opens Native Setup. If a step fails, the page shows the error with Copy, Open Log and Retry Setup.

### Tabs

The launcher has nine tabs.

| Tab | Use it for |
|---|---|
| Home | Play, install health and update notices |
| Graphics | Quality presets, preset import and export, upscaling, frame generation and ray tracing |
| Display | Monitor, resolution, frame rate and HDR |
| Controls | Mouse, keyboard and gamepad |
| Overlay | In-game overlay and HUD |
| Experimental | Settings that are still being tested |
| Launch | Options used at start, shader prewarm, memory mode and update checks |
| Mods | Turn mods on or off, fix conflicts and start a clean session |
| Tools | Shader cache, saves, snapshots, achievements, shortcuts, logs and bug reports |

Settings pages show the common settings first. Select Show Advanced for the rest. Search covers every setting and marks advanced ones.

Use Tab and Shift+Tab, the arrow keys or the D-pad to move. Left and right adjust a value. Page Up, Page Down, Home and End move through long lists. Enter or A selects, Esc or B goes back and Ctrl+F searches.

Settings save when changed. Typed values commit on blur, Tab, Enter, tab switch and Play. Undo reverses the last edit while the toast is visible. If `lmb.toml` changes outside the launcher, it reloads on focus or asks Reload or Keep Mine when there are unsaved edits.

### Shader prewarm

Launch → Shader prewarm offers Smart, Full, Essential, Fast and Off. Smart is the default. It caches the shaders you use. It warms up much faster than Full and needs a smaller cache. Rare variants can still compile during play. If your settings use Full, the launcher offers Smart once before Play and keeps your answer.

### Recovery

* Tools → Snapshots restores earlier settings.
* Tools → Save manager imports, backs up and restores saves. A restore first backs up the current saves, then replaces them.
* Tools → Shader cache shows the cache size and clears it.
* If `lmb.toml` cannot be read, the launcher leaves it untouched and offers Open File and Restore Last Good.
* A crash opens a page that decodes the exit code and offers fixes such as Fix NVIDIA Shader Heap, Skip Faulting Shader(s), Switch to x86-64-v3, Relaunch Without Mods and Clear Shader Cache.
* Updates download to a `.part` file, can be canceled, resume on the next try and are checked against their SHA-256 before anything is unpacked.

Actions that delete or replace data ask for a second click. Esc or B cancels.

### Shortcuts and bug reports

Tools → Desktop shortcut creates `LMB Launcher.lnk` on the Windows Desktop. It opens the launcher.

Tools → Bug report writes a local ZIP under `reports`. Include latest save is off by default. Turn it on to include your newest save in the next report only. The launcher takes all complete containers up to 128 KiB (including profile and settings) and the newest larger slot from the active save configuration. Each container includes its manifest and all numbered blobs under `save/<config>/<container>/v<N>/`. To restore into a clean install, close the game and copy the contents of `save/` into `data/<TitleId>/saves/0009000000000001/`, preserving the folders.

The launcher checks the snapshot’s paths, manifests and binary files for personal information. A privacy match, unsafe link, snapshot over 8 MiB or report over 16 MiB blocks the report. These checks cannot detect every personal detail in binary data. Review the ZIP before sharing it.

Close Steam first, or switch on Close Steam for me for this shortcut. If multiple accounts are present, choose the account in Tools or setup before adding it. Built-in Dusk art or optional local loose PNG/JPEG artwork supplies the five Steam images. Steam launches with `--play` and bypasses the window and UI renderer. Play checks the installation, starts a `--play` process and shows launch progress. The window minimizes once the game window opens and restores when the game exits.

The Windows shell uses a waitable flip-discard swap chain with a one-frame limit, hardware D3D12, WARP and a software DIB fallback. Any draw failure other than a DXGI wait timeout drops to the next tier. Set `LARP_GUI_RENDERER=warp` or `soft` to start on a fallback path. In a headless Windows session only the smoke driver may substitute an offscreen D3D12 target when DXGI cannot present to the HWND. Its receipt reports this explicitly.

The shared UI import is pinned at `c27f9dc952069b9cb9e47f34f45e1630a4a76f06`. The integration adds checked surface and atlas versions, display-list hit publication, queue retirement and HDR contrast fixes. Run `sha256sum -c ui-rev.lock` to verify the integrated files.

## Build and test

Run these commands from the launcher source directory. The cross-build command requires cargo-xwin and the Windows SDK.

```sh
cargo test --workspace --locked
cargo xwin check --target x86_64-pc-windows-msvc --workspace --tests --locked
cargo run --locked --release --example contracts
cargo xwin build --locked --release --target x86_64-pc-windows-msvc -p larp-launcher
```

Set `LARP_FALLBACK_RELEASE_API` at build time if your distribution has a release mirror. By default the launcher checks GitHub.

### Native launcher module boundaries

The paths below are relative to `apps/larp-launcher/src/`.

| Lane | Modules | Current integration points |
|---|---|---|
| A | `native_setup.rs` (new), `discover.rs`, `launch.rs`, `report.rs` | `discover::Inventory` carries a verified runtime release or a read-only reason. `discover::game_to_launch` resolves the game executable. `launch::prepare` creates a `LaunchPlan` with the selected release, arguments, environment and launch locks. Keep plan creation and process start in `launch.rs`. `report::build` consumes a `ReportPlan` and returns the ZIP path. |
| B | `native_preflight.rs` (new), `preflight.rs`, `updater.rs`, `migrate.rs` | The current preflight report is `HealthReport { checks, system_log }`, returned by `run_health_checks`. The updater selects a `ReleaseInfo` via `UpdateStatus` and applies it via `download_and_apply_update`, which returns `UpdateApplyReport`. Define any new `PreflightReport` and `UpdatePlan` types in this lane. |
| C | `gui/native_setup_view.rs` (new), `gui/paint.rs`, `gui.rs`, `gui/launching.rs` | The GUI app is `AppState`. `open(root, art, smoke)` initializes it and `input(Input) -> Result<Action>` handles events. Render the setup from the backend's results and use the existing launch flow for progress. |

Launcher settings use `larp_settings::lmb_config::LmbConfig` as the typed view and `larp_settings_core::toml::LmbDoc` as the on-disk model. Use `store::load_lmb` and `store::save_lmb` for disk access and `LmbConfig::edit_document` for canonical settings changes.

### Compatibility with v0.6

The signed v0.6 fixture binds the two executable names to the V06_V3 and V06_ZEN constants in legacy.rs. The official cut replaces both pins with the final T0 pair. The launcher delegates automatic shader tuning to the engine. Graphics → Show Advanced → MFG Unlocker defaults to Auto. An explicit mfg_unlocker value of 0 or 1 in the title’s menu_style.ini takes priority over Auto. With no menu choice, Auto requests the unlocker for RTX 40 at 3×–6× even if the DLL is missing. This does not install a DLL. RTX 50 uses native multi frame generation. It checks bin/mfg, mfg, then the larp mfg and mfg-unlocker folders under LocalAppData. Each folder prefers winmm.dll over MFGUnlocker.dll. The final candidate is bin/winmm.dll. LARP_MFG_UNLOCKER_DLL selects one path. Restart the game to apply. Explicit frame generators stay selected unless overridden. On RTX 20 and 30, automatic selection at 3×–6× falls back to MVFG without an unlock request or legacy bypass. If Windows Developer Mode is off while frame generation is enabled, the Home health panel links to Windows Settings. The private launcher_prewarm_tier option overrides the shell only after an explicit edit. An env.ini override wins last. The Frontier script warns about the private key and skips it.

Launch → Memory mode offers Auto (the default), On and Off. On is the low-RAM mode. On v0.6 installs, Auto keeps the v0.6.0 RAM policy: full prewarm, only drawn pipelines at 32 GB or less, a 192 MiB inflate cache from 22 to 32 GB and `MIMALLOC_PURGE_DELAY=10` at 16 GB or less. On sets `LARP_PREWARM_TIER=essential`, `LARP_KEEP_DRAWN_PIPELINES=1`, `LARP_KEEP_LASTING_PIPELINES=0`, `LARP_SHED_DXIL=1`, `LARP_INFLATE_CACHE_MB=0`, `LARP_TEX_UPLOAD_BOUND_MB=64`, `LARP_COPY_SLABS_MB=64`, `LARP_WC_KEEP=16` and `MIMALLOC_PURGE_DELAY=10` at every RAM size. Presets for low-spec PCs turn it on. The legacy `memory_saver` key does nothing. A shell value for any of these variables beats the mode, an edited Shader prewarm choice beats both, and env.ini wins last, where an empty value hands the variable back to the engine. A blank shell `MIMALLOC_PURGE_DELAY` counts as unset and a padded one is trimmed, as in Frontier. The help text says when Shader prewarm or env.ini overrides the mode. Each v0.6 launch writes the mode and its effective values to the launcher log.

The CLI accepts the following operations.

| Operation | Effect |
|---|---|
| `--gui-smoke DIR` | Exercise setup, Home, Graphics, Display & HDR, Tools and the crash page. Write ten PNGs and smoke.txt. Set LARP_SMOKE_SIZE=1024x680 for the smaller viewport. If a v0.6.0 runtime is present, verify it and copy its pinned inputs into an isolated temporary fixture. All edits, Steam files and reports stay in the fixture. To use a prepared artwork folder, set LARP_SMOKE_ART to its absolute path. |
| `--inventory` | Examine the installation beside this executable. Unsupported builds remain read-only. |
| `--play` | Validate the release and title, check conflicts, recover pending settings transactions and spawn the game. The launcher parks in a kernel wait and propagates the game's exit code. Fatal errors append to `logs/play.log.err` and open a Windows dialog. No elevation, downloads or Steam edits. |
| `--add-steam ROOT ACCOUNT32` | Select a single Steam account. Requires a closed client and larp-launcher.exe in this directory. Linux users select Proton in Steam. |
| `--report` | Write a local sanitized ZIP. No upload. |
| `--self-test --fixture v0.6.0 --no-spawn` | Check the v0.6.0 adapter, reversible proposals, pacing, migration and 20 persisted declines using scratch data. |
| `--steam-test PATH/fake-steam` | Exercise the isolated KV1 writer, repeat installation and decode all five output sizes. |
| `--report-test PATH/fake-root` | Create a bounded report from a synthetic path canary and sample exit code. |

Supply optional loose PNG or JPEG files named portrait, wide, hero, logo or icon in the launcher artwork folder, the title artwork folder or the generated art folder. The launcher center-crops covers and heroes and fits logos and icons on transparent canvases. It generates missing slots locally. Existing grid files remain untouched. No title archives are unpacked.

## Integration boundaries

* The settings crate owns the wire types, schema validation, sparse patches, tri-state rules, cap math, restart state, INI spans and receipt comparison. Validate documents with parse followed by their semantic validators. Generated JSON Schema describes structure. The Rust validators additionally enforce feature negotiation, paths, domains and cross-document references.
* The launcher's store owns locks, backups, journal recovery, replacements and filesystem checks. Only explicitly previewed configuration changes go through Apply. Keep user data and shader directories out of all transaction plans.
* The compat/v0.6 directory contains a fixture signature, public verification key and digest list. Each re-pin uses a new disposable key to attest to the local fixture. Only the public key and signature are retained. Production manifests require an independently pinned 32-byte Ed25519 public key given as 64 lowercase hex characters through LARP_RELEASE_KEY_HEX at build time. Unrecognized builds disable settings edits and the NVIDIA profile helper. Both GUI and Steam launches require verification. Keep launcher.cmd for manual fallback. Future engine releases must export matching policy and consumer evidence.
* The runtime catalog covers the selected display and pacing controls. It preserves existing settings files and skips dormant values. It cannot emulate all Frontier profile selection or prove live driver feature support. Play applies available fixes in memory. If a pinned setting prevents a fix or a hard conflict remains, Play stops and shows the conflict in Graphics. Otherwise, it checks known requirements and records unresolved runtime facts in `session.json`. The Graphics panel and Play use the same conflict preview and host facts. No FPS, game compatibility, live Steam overlay, UAC or GPU performance claim follows from fixture tests.
* The NVIDIA adapter exposes query, observe, decline and an explicit Windows fix_once operation. Callers supply a verified hardware identity and target. A declined or failed offer requires explicit retry. The interactive shell probes eligible hardware in the background. Direct play skips setup and elevation.
* Review the receipt and perform live release qualification before distribution.

## Reproducing the Frontier checks

Run `pwsh -NoProfile -File tools/frontier-v06.ps1 <runtime-repo> <output.json>` and compare the output with compat/v0.6/parity.json. The script exercises the shipped PowerShell blocks in an isolated directory without launching a title.

The v0.6 adapter keeps a preset `LARP_CACHE_DIR`, otherwise it uses `%LOCALAPPDATA%\larp-epoch3-frontier\cache-v06` with an install-local `cache-v06` fallback. On a verified v0.6 install, Home and Tools → Shader cache offer to remove `cache-w5-experimental` after a second click at least 600 ms apart and within eight seconds. Windows uses its double-click interval if longer. A cache override, link or running game blocks removal. Game-owned frame rates remain in settings.ini. The session records custom numeric values, and explicit env.ini overrides win, including removals.

Cinematic follows High End PC and keeps `sync_interval = 2` to preserve T0’s tree pop-in and flicker fix from `98f47b8` and `42e1644`. The other four presets delete `sync_interval`. A game-side preset value of `default` removes every matching assignment across sections and preserves inline comments. All five omit `desired_fps`. Switching presets resets only the launcher and game keys used by the five presets, leaving bindings, paths, HDR and saves alone.

Offline installations render the built-in procedural Dusk backdrop and Steam grid images locally, and optionally load user-provided loose PNG/JPEG files from `artwork/` or `LarpLauncher/art`.

To verify the Windows wait path, run `bash tools/play-fixture.sh` with an isolated Cargo target directory on the build machine. The last line gives the generated installation directory. The fixture signs a synthetic title with a disposable key and builds a separate test launcher. Supply `LARP_TEST_REMOVE=delete` and `LARP_UNKNOWN_PARENT=delete` to the test launcher and run `--play`. Check for code 37 and a completed session. Rebuild without the test pin for distribution.
