# Bob in Rattle on Apple Silicon

This branch builds the modeler, geometry kernel, batch exporter and renderer
from Bob's Rattle sources. The result is a standalone arm64 executable. The
compiler changes are included in [arm64.patch](tools/rattle-macos/arm64.patch).

## First build

Use a native Apple Silicon shell with Xcode Command Line Tools, Git, Python
3.10+ and Cargo (Rust 1.96.1 was used for the AnTT build tool). Run in a fresh
parent directory. The first command below clones Bob. The bootstrap creates
a sibling directory named `rattle`, verifies the community compiler download
and rebuilds the optimized compiler three times. Allow time for this step.
It runs six native checks per stage and requires the last two binaries to match.

```sh
git clone --single-branch --branch codex/apple-silicon-rattle https://github.com/bthnmrgz/bob.git
cd bob
tools/rattle-macos/bootstrap.sh
tools/build-macos.sh
target/bob-rattle version
```

For a different location, pass the same absolute path to both scripts.
The bootstrap refuses to replace an existing directory. To rebuild an already
patched compiler, run `python3 -B rattle/bootstrap/macos/rebuild_local.py -j 3`
from the compiler checkout. For Bob edits alone, rerun `tools/build-macos.sh`.
The script caches only Rattle's standard library. Set `BOB_FROM_SOURCE=1` to
compile the library directly as well. No global installation is required.

## Try it

```sh
target/bob-rattle eval --scene --out target/lamp.glb examples/iskele-lambasi.pipe
target/bob-rattle render --size 320x360 --spp 8 --out target/lamp.png examples/iskele-lambasi.pipe
target/bob-rattle batch target/parts bench/tasks/*.pipe
target/bob-rattle batch --scene target/scenes examples/iskele-lambasi.pipe examples/threejs_scene.pipe
```

Use `--scene` for all parts, lights and the camera. Give each batch a new
output directory and distinct input file names. Up to eight workers process
groups of 32 scripts. A failed script returns a nonzero exit status and
successful files remain available. Render workers share rows dynamically
and keep the same sample seeds at every thread count.

## Checks and timing

The build verifies the Mach-O signature, checks 32 reference models, compares
individual and batch GLBs, and checks that two scenes render identically on
1, 2, 7, 10 and 16 workers. To repeat the checks separately, run

```sh
python3 -B bench/check_reference.py target/bob-rattle
python3 -B bench/check_macos_batch.py target/bob-rattle --repeat 7
python3 -B bench/check_macos_render.py target/bob-rattle
```

Measured on 19 December 2026 on an Apple M4, 10 cores, 16 GB, macOS 26.5.1.
For each of the 32 tasks, the builds alternated over seven timed runs after
a warmup. Each value is the median of the 32 per-task medians. The machine
was busy. These figures compare native Mac builds on the same run.

| Build | Model calculation | Process launch through GLB export |
| --- | ---: | ---: |
| Original Mac Rattle and Bob | 77.16 ms | 108.95 ms |
| Compiler patch only | 4.95 ms | 11.88 ms |
| Compiler patch and Bob changes | 3.09 ms | 11.23 ms |

Across 15 runs, exporting 32 models took a median 351 ms with separate
quiet commands and 49 ms with one batch. PNG rendering is a separate
workload. For the lamp at 160 × 180 with two samples per pixel, the median
of five renders went from 8.49 s to 0.27 s with identical PNG bytes.
Larger renders and other machines can behave differently.

## Compiler source and scope

The patch modifies the [xymoxy Apple Silicon port](https://github.com/xymoxy/rattle/tree/969cb55f1a3e3bc4d8764c8b89bb8a3e29353dc7)
of [Rattle](https://github.com/anthropics/rattle) at tag `v0.1.1-arm64-macos`.
It enables whole-program optimization, shortens native calls and branches,
keeps local values in registers and reuses floating-point results. The
compiler changes use the [Apache 2.0 license](tools/rattle-macos/LICENSE)
and retain the upstream [notice](tools/rattle-macos/NOTICE). Bob uses MIT.

The fast build runs `--unproved -O3 --whole-program --no-fallback`. The
separate source verification run produced the same executable on the test
Mac. This check does not formally verify the ARM64 machine code generator.
