#!/bin/sh
# Native Apple Silicon build with the community Rattle toolchain (see README).
# The Bazel release target runs an ELF-only strip step, so link Mach-O directly.
set -eu

if [ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]; then
    echo "Use a native arm64 shell on an Apple Silicon Mac." >&2
    exit 1
fi
if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [/path/to/rattle]" >&2
    exit 2
fi

root=$(CDPATH= cd "$(dirname "$0")/.." && pwd)
checkout=${1:-"$root/../rattle"}
rattle=$checkout/build/rattle
lib=$checkout/rattle/library
if [ ! -x "$rattle" ] || [ ! -f "$lib/std/src/lib.rt" ]; then
    echo "Expected build/rattle and rattle/library under $checkout (see README)." >&2
    exit 1
fi

mkdir -p "$root/target"
tmp=$(mktemp -d "$root/target/.bob-rattle.XXXXXXXX")
trap 'rm -f "$tmp/bob" "$tmp/link"; rmdir "$tmp"' EXIT
trap 'exit 1' HUP INT TERM

# Reuse just the Rattle standard library when the local compiler supplies
# its helper. The kernel and Bob always compile from their current .rt sources.
helper=$checkout/rattle/bootstrap/macos/prepare_std.py
if [ -f "$helper" ] && [ "${BOB_FROM_SOURCE:-0}" != 1 ]; then
    lib=$(python3 -B "$helper" "$rattle")
    suffix=.rti
else
    suffix=/src/lib.rt
fi

# Publish only a complete, signed executable whose model and rendering checks pass.
"$rattle" build --unproved --target arm64-macos -O3 --whole-program --no-fallback \
    --crate-name bob --output "$tmp/bob" \
    --library-crates core,os,access,heap,global,alloc,std \
    "core=$lib/core$suffix" \
    "os=$lib/os$suffix,core" \
    "global=$lib/global$suffix,core" \
    "access=$lib/access$suffix,core,os" \
    "alloc=$lib/alloc$suffix,core,global" \
    "heap=$lib/heap$suffix,core,os,access,alloc" \
    "std=$lib/std$suffix,core,os,access,heap,global,alloc" \
    "kernel=$root/kernel/src/lib.rt,core,std" \
    "bob=$root/src/main.rt,core,std,kernel"

codesign --verify "$tmp/bob"
"$tmp/bob" version
python3 -B "$root/bench/check_reference.py" "$tmp/bob"
python3 -B "$root/bench/check_macos_batch.py" "$tmp/bob"
python3 -B "$root/bench/check_macos_render.py" "$tmp/bob"
mv -f "$tmp/bob" "$root/target/bob-rattle"
# Keep the original tools/build-macos.sh output path working too.
ln -s bob-rattle "$tmp/link"
mv -fh "$tmp/link" "$root/target/bob"
echo "$root/target/bob-rattle"
