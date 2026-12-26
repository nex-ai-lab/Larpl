# Optional Shader Overrides

In v0.6.0 all title shaders (ray-query sites, non-RT compute/pixel/mesh rules, and HDR/vignette
composites) are translated directly by `larp-shader` with zero shipped `.hlsl` replacements.

This folder is kept as an optional local development hook:

- Drop `<16-hex-hash>.<compute|pixel|vertex|mesh>.hlsl` (plus optional `.views` / `.interface`)
  here, or point `LARP_SHADERS_DIR` at another directory, to have `apps/larp/build.rs` compile
  external DXIL overrides into `target/shader-replace/`.
- When no `.hlsl`, `.views`, or `.interface` files are present, `apps/larp/build.rs` skips `dxc`
  and `DXC_6_10` cleanly with zero warnings.
- At runtime, set `LARP_SHADER_REPLACE=<path>` (or `shader_replace = on` in `options.ini` when
  using a local `bin\shader-replace` folder) to load external overrides; otherwise `larp` runs
  strictly with translated shaders (`crates/larp-gpu/src/shader_replace.rs`).
