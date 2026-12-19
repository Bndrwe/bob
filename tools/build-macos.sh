#!/bin/sh
# Native Apple Silicon build with the community Rattle toolchain (see README).
# The Bazel release target runs an ELF-only strip step, so link Mach-O directly.
set -eu

if [ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]; then
    echo "Use a native arm64 shell on an Apple Silicon Mac." >&2
    exit 1
fi
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 /path/to/rattle" >&2
    exit 2
fi

rattle=$1/build/rattle
lib=$1/rattle/library
if [ ! -x "$rattle" ] || [ ! -f "$lib/std/src/lib.rt" ]; then
    echo "Expected build/rattle and rattle/library under $1 (see README)." >&2
    exit 1
fi

root=$(CDPATH= cd "$(dirname "$0")/.." && pwd)
mkdir -p "$root/target"
"$rattle" build --unproved --target arm64-macos -O3 --whole-program \
    --crate-name bob --output "$root/target/bob" \
    --library-crates core,os,access,heap,global,alloc,std \
    "core=$lib/core/src/lib.rt" \
    "os=$lib/os/src/lib.rt,core" \
    "global=$lib/global/src/lib.rt,core" \
    "access=$lib/access/src/lib.rt,core,os" \
    "alloc=$lib/alloc/src/lib.rt,core,global" \
    "heap=$lib/heap/src/lib.rt,core,os,access,alloc" \
    "std=$lib/std/src/lib.rt,core,os,access,heap,global,alloc" \
    "kernel=$root/kernel/src/lib.rt,core,std" \
    "bob=$root/src/main.rt,core,std,kernel"
