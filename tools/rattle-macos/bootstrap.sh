#!/bin/sh
# One-time bootstrap in a new, adjacent Rattle checkout. No global installs.
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
root=$(CDPATH= cd "$here/../.." && pwd)
dest=${1:-"$root/../rattle"}
if [ "$#" -gt 1 ] || [ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]; then
    echo "Use $0 [new-directory] in a native Apple Silicon macOS shell." >&2
    exit 1
fi
if [ -e "$dest" ] || [ -L "$dest" ]; then
    echo "$dest already exists. Use a new directory or see MAC.md for a rebuild." >&2
    exit 1
fi
for tool in git curl shasum tar cargo python3 codesign; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
tag=v0.1.1-arm64-macos
commit=969cb55f1a3e3bc4d8764c8b89bb8a3e29353dc7
digest=4b1d3827c6fa770206c1cb08bc0e359188f7d12af13ccc3be00c5ed827262a50
git clone --depth 1 --branch "$tag" -- https://github.com/xymoxy/rattle.git "$dest"
cd "$dest"
test "$(git rev-parse HEAD)" = "$commit"
git apply --index "$here/arm64.patch"
test "$(git write-tree)" = 9bb77bc533bfeb160623f5c5487348b6ddc97249
mkdir -p build/release
(
    cd build/release
    curl -fL --retry 2 -o bootstrap.tar.gz \
        "https://github.com/xymoxy/rattle/releases/download/$tag/rattle-$tag.tar.gz"
    printf '%s  bootstrap.tar.gz\n' "$digest" | shasum -a 256 -c -
    tar -xzf bootstrap.tar.gz
    shasum -a 256 -c SHA256SUMS.txt
)
cargo build --locked --release --manifest-path antt/Cargo.toml -p antt
python3 -B rattle/bootstrap/macos/rebuild_local.py -j 3
