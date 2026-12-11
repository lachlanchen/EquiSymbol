#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../docs/chat/native"
linker="$(command -v wasm-ld || true)"
if [[ -z "$linker" ]]; then
    toolchain="$(rustc --print sysroot)"
    host="$(rustc -vV | sed -n 's/^host: //p')"
    linker="$toolchain/lib/rustlib/$host/bin/gcc-ld/wasm-ld"
fi
obj="$(mktemp)"
trap 'rm -f "$obj"' EXIT
clang --target=wasm32 -O3 -msimd128 -ffreestanding -ffp-contract=off -c kernels.c -o "$obj"
"$linker" --no-entry --export-memory --allow-undefined --export=__heap_base \
    --export=linear --export=layer_norm --export=residual --export=gelu --export=attention "$obj" -o kernels.wasm
