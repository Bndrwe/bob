# Bob on Windows x64 with AMD gfx1030

This local port targets Windows x64, an x86-64-v3 CPU and an RX 6900 XT. CPU rendering is the default. Run `bob devices` to check the detected HIP device. Use `bob render --gpu` for HIP software traversal or `bob render --rt` for RDNA2 hardware box and triangle intersections. The latter uses a custom traversal stack and BVH4 layout, independent of the AMD HIP RT SDK. Other GPU targets and simultaneous multi-GPU rendering are outside this build.

## Build and test

Run these commands from this directory in a PowerShell session with x64 MSVC linker tools, a Windows SDK, stable x86_64-pc-windows-msvc Rust and Python 3.12+. The tested toolchain uses Rust 1.100.1, HIP 6, AMD COMGR 2.9 from the display driver and FFmpeg for pixel comparisons. The output path must be new. A fresh cache needs curl.exe and network access. The builder checks pinned ZIP hashes before use. It never installs a program or edits the input source tree.

```powershell
$work = Join-Path $env:TEMP ("bob-" + [guid]::NewGuid().ToString("N"))
$exe = Join-Path $work 'bob.exe'
python -B build.py $exe --cache $work
& $exe devices
rustc --edition=2021 --test test_nodes.rs -o "$work\nodes.exe"
& "$work\nodes.exe"
python -B probe.py $exe
python -B test_model.py $exe
curl.exe -fsSL https://codeload.github.com/Bndrwe/bob/zip/refs/tags/v1.0.1 -o "$work\bob101.zip"
python -B verify.py "$work\rt.csv" --exe $exe --archive "$work\bob101.zip" --rt
python -B verify.py "$work\hip.csv" --exe $exe --archive "$work\bob101.zip"
```

Pass `--baseline PREVIOUS_EXE` to test_model.py for additional checks of parallel evaluation, errors, shadowed names, separated solids and nearly touching geometry. The verifier compares each GPU path with CPU renders. External HDR maps are excluded. The probe disassembles the embedded code objects, checks for hardware instructions only in the RT module and runs known box and triangle rays. Recompiles can change PE or ELF metadata. Use compare_build.py to inspect code sections.

## Modeling

These changes apply only to the Windows compatibility build. An independent convex bevel change is proposed separately in [PR 125](https://github.com/Bndrwe/bob/pull/125). optimize.py makes checked edits to generated modules, keeping upstream input files intact. This build does not run the Rattle prover.

* model.rs prepares independent literal bevels and gears on up to eight workers. The caller evaluates outer transforms, assignments and diagnostics in source order. Functions, shadowed rim/all selectors and unsupported expressions use serial evaluation. Keyword aliases come from the upstream table. Mesh ownership is transferred where possible.
* disjoint.rs verifies separation at every level of the balanced merge, then checks topology. Overlap, uncertain boundaries or a required repair keep the original boolean path.
* An optional `chord_error` on cyl, cone, pipe, sphere and torus raises the circular segment count. For example, `piece = cyl(10,2,chord_error=0.005)` uses 100 sides. Explicit and default segment counts remain lower bounds. The parameter is a positive finite sagitta in local units per generating circle, before scaling, up to 4096 segments per full circle. It does not bound total error on a surface or subsequent CSG operations. Omit it to retain compatibility with upstream scripts.

## Rendering

tree.rs links independently built SAH subtrees without changing primitive order. GPU rendering skips CPU-only SIMD packing. winhip.rs overlaps first allocation with CPU preparation and limits outstanding short trace tiles to eight on the same stream. rt_walk.hip inlines the traversal routine. Shader and traversal changes must keep raw RGB stable for a fixed backend and seed. Floating-point intersection differences between CPU, HIP and RT are expected.

## Sources and notices

* [Bob](https://github.com/Bndrwe/bob/tree/3c2834d1320663c1dc3793695a2037b6932c6266), MIT, including tools/metal/compat.py and lanes.rs.
* [HIP implementation by BenjaminHornung](https://github.com/BenjaminHornung/bob/tree/99446706a106ef596d0bf2ba6ff1d751d3d2951e/tools/rocm), MIT, [PR 104](https://github.com/Bndrwe/bob/pull/104). Scene packing and device code are adapted to the Windows driver, SAH traversal and two gfx1030 modules. Glass and ripple corrections and checks draw on [YichengQiao/bob](https://github.com/YichengQiao/bob/commit/fe5dda87debcf66ce93cb96c9d6dedcbd012e753).
* [olekspa Windows port v1.0.0](https://github.com/olekspa/rattle-blender-win64/tree/v1.0.0), Apache-2.0, modified for slot, washer, export and Windows paths. Keep the original license and notices when distributing an executable with these additions.
