#!/usr/bin/env bash
# Build the three kernel variants with clang + wasm-ld (no Emscripten, no libc).
# Usage: bash kernels/build.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")"
OUT=../wasm
mkdir -p "$OUT"
COMMON=(--target=wasm32 -O3 -nostdlib -ffreestanding -fno-builtin-memset
        -Wl,--no-entry -Wl,--strip-all -Wl,--initial-memory=1048576
        -Wl,--max-memory=1073741824 -Wl,--stack-first -Wl,-z,stack-size=65536)
clang "${COMMON[@]}" -mcpu=mvp -fno-vectorize -fno-slp-vectorize \
      -o "$OUT/kernels-scalar.wasm" kernels.c
clang "${COMMON[@]}" -mcpu=generic -msimd128 -mbulk-memory -mno-relaxed-simd \
      -o "$OUT/kernels-simd.wasm" kernels.c
clang "${COMMON[@]}" -mcpu=generic -msimd128 -mrelaxed-simd -mbulk-memory \
      -o "$OUT/kernels-relaxed.wasm" kernels.c
ls -l "$OUT"/kernels-*.wasm
