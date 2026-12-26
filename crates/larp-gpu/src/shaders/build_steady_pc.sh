#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dxc="${DXC:-dxc}"
dxv="${DXV:-$(dirname "$dxc")/dxv}"
export LD_LIBRARY_PATH="${DXC_LIB:-$(dirname "$dxc")/../lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
"$dxc" -nologo -T cs_6_6 -E main -HV 2021 -O3 -Qstrip_reflect -Qstrip_debug -WX -DSTEADY_PC_ROOT \
    -I "$here" -Fo "$stage/steady.pc.dxil" "$here/steady.hlsl"
verdict="$("$dxv" "$stage/steady.pc.dxil" 2>&1)"
[[ "$verdict" == *"Validation succeeded"* ]] || { echo "steady.pc: $verdict" >&2; exit 1; }
cp "$stage/steady.pc.dxil" "$here/"
(cd "$here" && sha256sum steady.*.dxil steady*.hlsl steady*.hlsli > SHA256SUMS)
cat "$here/SHA256SUMS"
