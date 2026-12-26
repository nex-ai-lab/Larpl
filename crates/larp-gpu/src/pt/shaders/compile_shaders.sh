#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dxc="${DXC:-dxc}"
dxv="${DXV:-$(dirname "$dxc")/dxv}"
mode="${1:-}"
reuse=(pt_light_cells pt_gi_reservoir_reuse pt_radiance_cache_resolve
    pt_reuse_cells pt_reuse_temporal pt_reuse_spatial
    pt_reuse_initial_r:pt_reuse_initial:-DPT_LIVE_MODE=1 pt_reuse_initial_c:pt_reuse_initial:-DPT_LIVE_MODE=2
    pt_reuse_initial_rc:pt_reuse_initial:-DPT_LIVE_MODE=3
    pt_reuse_cache_resolve:pt_reuse_cache pt_reuse_cache_clear:pt_reuse_cache:-DPT_CLEAR_CACHE
    pt_reuse_write_r:pt_reuse_write:-DPT_LIVE_MODE=1 pt_reuse_write_c:pt_reuse_write:-DPT_LIVE_MODE=2)
all=(pt_sun_shadow pt_contact_ao pt_gi_bounce:pt_gi_contact pt_guide_fill pt_standalone_ao
    pt_ao_trace:pt_standalone_ao:-DHALF_RES_TRACE pt_ao_apply pt_hit_probe pt_brdf_test
    pt_gi_real_bounce:pt_gi_bounce pt_probe_step1 "${reuse[@]}")
usage() {
    echo "Usage: $0 [--reuse-only | --only <stem>]" >&2
}
case "$mode:$#" in
    :0) passes=("${all[@]}") ;;
    --reuse-only:1) passes=("${reuse[@]}") ;;
    --only:2)
        stem="${2%.hlsl}"
        passes=()
        for pass in "${all[@]}"; do
            if [[ "${pass%%:*}" == "$stem" ]]; then
                passes=("$pass")
                break
            fi
        done
        if [[ ${#passes[@]} == 0 ]]; then
            echo "Unknown shader stem: $stem" >&2
            exit 2
        fi
        ;;
    --help:1|-h:1) usage; exit 0 ;;
    *) usage; exit 2 ;;
esac
[[ -x "$dxc" ]] || { echo "dxc not found at $dxc" >&2; exit 1; }
[[ -x "$dxv" ]] || { echo "dxv not found at $dxv" >&2; exit 1; }
export LD_LIBRARY_PATH="${DXC_LIB:-$(dirname "$dxc")/../lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
compile_pass() {
    set -euo pipefail
    local name source extra verdict hash disassembly
    local -a defs=()
    IFS=: read -r name source extra <<< "$1"
    [[ -n "${extra:-}" ]] && defs+=("$extra")
    "$dxc" -nologo -T cs_6_6 -E main -HV 2021 -O3 -Qstrip_reflect -Qstrip_debug -WX \
        "${defs[@]}" -I "$here" -Fo "$stage/$name.dxil" "$here/${source:-$name}.hlsl"
    verdict="$("$dxv" "$stage/$name.dxil" 2>&1)"
    [[ "$verdict" == *"Validation succeeded"* ]] || { echo "$name: $verdict" >&2; exit 1; }
    hash="$(od -An -tx1 -j4 -N16 "$stage/$name.dxil" | tr -d ' \n')"
    [[ "$hash" =~ ^[0-9a-f]{32}$ && "$hash" != 00000000000000000000000000000000 ]] \
        || { echo "$name: the container is not signed" >&2; exit 1; }
    disassembly="$("$dxc" -dumpbin "$stage/$name.dxil")"
    if [[ "$disassembly" == *Double-precision* ]]; then
        echo "$name: uses 64-bit floats" >&2
        exit 1
    fi
    echo "$name: hash_nonzero: True, $verdict"
}
export here dxc dxv stage
export -f compile_pass
printf '%s\0' "${passes[@]}" | xargs -0 -n1 -P8 bash -c 'compile_pass "$1"' _
if [[ "$mode" == --only ]]; then
    cp "$stage/$stem.dxil" "${LARP_PT_SHADER_OUT_DIR:-$here}/"
    exit 0
fi
if [[ "$mode" != --reuse-only ]]; then
    "$dxc" --version > "$stage/DXC_VERSION.txt"
    [[ -s "$stage/DXC_VERSION.txt" ]] || { echo "dxc --version printed nothing" >&2; exit 1; }
    cp "$stage/DXC_VERSION.txt" "$here/"
fi
cp "$stage"/pt_*.dxil "$here/"
(cd "$here" && sha256sum pt_*.dxil pt_*.hlsl pt_*.hlsli > SHA256SUMS)
cat "$here/SHA256SUMS"
