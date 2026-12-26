# larp-more-better v0.8.1

General-purpose Windows x64 compatibility and translation runtime for Xbox Series (GDK) titles.

[Download for Windows x64](https://github.com/larp-more-better/larp-more-better/releases/download/v0.8.1/LarpMoreBetter-0.8.1.zip) | [Release notes](https://git.gtahub.st/larp-more-better/larp-more-better/releases/tag/v0.8.1) | [GitHub mirror](https://github.com/larp-more-better/larp-more-better/releases/tag/v0.8.1) | [GPL-3.0 corresponding source](https://git.gtahub.st/larp-more-better/larp-more-better/archive/v0.8.1.zip) | [Credits and build lineage](CREDITS.md)

> **No proprietary title files or copyrighted game assets are included.** You must supply your own legally owned Xbox Series (GDK) title directory.

## First install

Extract `LarpMoreBetter-0.8.1.zip` into a fresh folder and open `larp-launcher.exe`. Select your title directory (containing `MicrosoftGame.config` or the title executable), choose a hardware preset and click **Play**. Press **F10** in-game to open settings. The launcher and the F10 menu share `lmb.toml`.

The single ZIP includes the launcher at the top level, both engine builds in `bin/` and a quick-start guide in `README.txt`. The launcher selects `bin/larp-znver5.exe` on AMD Zen 5 and `bin/larp.exe` on other supported x86-64-v3 CPUs.

On NVIDIA GPUs, accept the one-time Windows administrator prompt to set the game's driver shader cache to 2048 MiB. If you decline, you can retry from the launcher.

## Upgrading

- **From v0.8.0:** Extract `LarpMoreBetter-0.8.1-dropin-from-0.8.0.zip` into your existing v0.8.0 folder (the one that holds `larp-launcher.exe`) and overwrite when asked. v0.8.1 keeps the v0.8.0 shader cache, so there is no full shader rebuild; only a short one-time driver pipeline refresh for depth-biased shadows.
- **From v0.7.x or v0.6.x:** Extract v0.8.1 into a fresh folder. Open `larp-launcher.exe` and choose **Tools > Import Saves & Settings**, or copy your old `data/` folder into the new install. Shaders rebuild once on first launch. You can remove the old shader cache from **Tools** after checking your saves and settings.

## What's new in v0.8.1

- **Beer RR (Raw Reflections) fixed and on in the PS5 Pro and High End PC presets (with DLSS Ray Reconstruction).** No more solid-black chrome and mirrors, water and glass reflection guides are back, and GPU memory sharing stays off on 16 GB cards while raw reflections run.
- **Sharp signs, props and textures.** Streamed textures recover their full detail (port of Vodka `#4020`), 12 GB+ cards drop fewer mips under memory pressure, and the PS5 Pro preset uses High texture streaming with Ultra character and prop textures.
- **Headlight shadow ripples fixed.** Ported Beer's `D16_S8` depth-bias scaling (`LARP_D16_BIAS=0` turns it off).
- **Frame Generation.** MVFG is back as a backend, RTX 40-series cards unlock `3x` to `6x`, RTX 20/30-series cards get a one-click verified **Download MFG-Unlocker 1.7.3** (plus local `.dll`/`.zip` picker) in `larp-launcher.exe`, and the new **FG Camera Mode** keeps **Projection (Default)** as default.
- **Xbox controller rumble fixed.** DualSense PS5 haptics now turn on only when a Sony controller is connected.
- **Settings and HUD.** Presets keep your manual video memory budget, the Low Spec 8 GB preset renders the UI at full resolution, sharpening defaults to **CAS**, the v0.6.3 frosted-glass HUD is back as **FPS Monitor Style > Classic (v0.6.3)**, and all 27 advanced F10 settings are back (press **M** / **Y**).
- **Launcher v0.8.1.** Large Pages setup runs from `larp-launcher.exe` itself (no separate script), safer shader cache carry-over, DLC reconciliation, stricter NVIDIA shader cache detection, a one-click pagefile fix and full PS5 Pro preset parity.

## Integrity and credits

`larp-frontier` is the base repository for `larp-more-better` and was built by [CuddlyBlanket](https://git.gtahub.st/cuddlyblanket/larp-frontier) under GPL-3.0-or-later. Additional v0.8.0 and v0.8.1 credits include **skodar** (NVIDIA Streamline Frame Generation), **Beer** (varied weather & raw reflection RR), **Vodka** (shader optimizations, fixes, KBM preset), **dualsense-ps5-compatibility / DualSense PS5 Parity / SAxense**, **RenoDX (`clshortfuse`)**, and community contributors (`alfredhermesthethird`, `EmanuelErnesto`, `plt-ops`, `Feroz`, `@Phantom`, `moistman7`, `clank`, `reium`, `dabiin`, `pawl`, `zecadinha`).

The archive includes `bin/BUILD.txt` and `bin/SHA256SUMS.txt` for build identity and file verification. See [LICENSE](LICENSE), [CREDITS.md](CREDITS.md) and [THIRD-PARTY.txt](packaging/frontier-launcher/THIRD-PARTY.txt).

Full engine source is at the repository root (`Cargo.toml`, `crates/`, `apps/`) and the Desktop Launcher source is in [launcher/](launcher/).
