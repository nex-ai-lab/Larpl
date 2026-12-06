# larp

A modified version of [VIctory](https://github.com/Marvisak/VIctory), a
compatibility layer that runs an Xbox Series title natively on Windows from
files the user supplies.

**This repository contains no game files, code or assets.** You need your own
copy of the game. It is not affiliated with or endorsed by the game's
developer or publisher.

## Credits

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its
  contributors is the base of everything here. Licensed GPL-3.0-or-later; so
  is this fork.
- **[XCL](https://github.com/ivall/xcl)** by ivall and its contributors
  (GPL-2.0-only) was used as a reference for how the same title behaves under
  another layer. Fixes inspired by it were written anew in VIctory's code.
- **[Darner](https://git.gtahub.st/TrustNo1/Darner)** by TrustNo1 and its
  contributors (GPL-3.0) is the source of the mouse and keyboard support:
  the bindings, the 1:1 look hook and the map and menu hooks were ported
  from its v2026.12.04.01 release.

## Building

Requirements: Windows 10/11 x64, Rust (pinned in `rust-toolchain.toml`), a
C++17 compiler, and `dxc` (the one `DXC` names, else the newest of the Windows
Kits, else `dxc` on the path).

```powershell
cargo build --release -p larp
target\release\larp.exe run <game dir>\<the title's exe> --execute
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).

## Cards without ray tracing (GTX 16 series) and the frame-rate governor

- Below DXR tier 1.1, or with `LARP_RT=0`, ray tracing is off: ray-traced
  effects are translated as misses and nothing needs DXR.
- With ray tracing off, a governor holds **25 fps** by default: it steps the
  DLSS/FSR render size down (to a third of the output at the least) when
  frames are slow and back up to the settings' size when there is room, and
  makes streamed textures coarser when the card's memory is past its budget.
  `LARP_TARGET_FPS=<n>` sets the rate (`0` turns it off, on any card),
  `LARP_TARGET_MIN_SCALE=<0.33..1>` the least render size. Its steps are in
  the log (`governor:`). It needs DLSS or FSR as the upscaler.
