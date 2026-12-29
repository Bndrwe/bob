#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${1:-/tmp/bob-runs/surface-arena}"

mkdir -p "${OUT_DIR}"

echo "[build] Compiling arena.slang -> Metal MSL -> .air -> .metallib..."
slangc "${SCRIPT_DIR}/arena.slang" \
  -I "${POC_DIR}" \
  -I "${POC_DIR}/materials" \
  -target metal \
  -o "${OUT_DIR}/arena.metal"

xcrun -sdk macosx metal -O2 -c "${OUT_DIR}/arena.metal" -o "${OUT_DIR}/arena.air"
xcrun -sdk macosx metallib "${OUT_DIR}/arena.air" -o "${OUT_DIR}/arena.metallib"

echo "[build] Compiling arena_main.mm (C++23 / ObjC++ Metal)..."
clang++ -std=c++23 -ObjC++ -O2 -Wall -Wextra \
  "${SCRIPT_DIR}/arena_main.mm" \
  -framework Metal \
  -framework Foundation \
  -framework CoreGraphics \
  -framework ImageIO \
  -framework UniformTypeIdentifiers \
  -o "${OUT_DIR}/surface_arena"

echo "[build] Done: ${OUT_DIR}/surface_arena + ${OUT_DIR}/arena.metallib"
