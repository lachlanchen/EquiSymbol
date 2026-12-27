#!/usr/bin/env bash
# Install the visual kernels with two scalar math imports.
set -euo pipefail
cd "$(dirname "$0")/../.."
linker="$(command -v wasm-ld || true)"
if [[ -z "$linker" ]]; then
    linker="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/gcc-ld/wasm-ld"
fi
obj="$(mktemp)"
trap 'rm -f "$obj"' EXIT
clang --target=wasm32 -O3 -ffp-contract=off -ffreestanding -msimd128 -Wall -Werror \
    -c research/atlas_browser/eye.c -o "$obj"
"$linker" --no-entry --export-memory --allow-undefined --strip-all --export=__heap_base \
    --export=convolution --export=propose --export=locate "$obj" -o docs/eyes/eye.wasm
node -e "const m=new WebAssembly.Module(require('fs').readFileSync('docs/eyes/eye.wasm'));console.log(WebAssembly.Module.imports(m),WebAssembly.Module.exports(m))"
