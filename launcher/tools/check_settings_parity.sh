#!/usr/bin/env bash
set -eu

if [[ $# -ne 1 || ! -f "$1/crates/larp-settings-core/Cargo.toml" ]]; then
    printf 'Usage: %s <runtime-checkout>\n' "$0" >&2
    exit 2
fi

launcher_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
diff -ru -- "$launcher_root/crates/larp-settings-core" "$1/crates/larp-settings-core"
printf 'Settings contract matches the runtime checkout.\n'
