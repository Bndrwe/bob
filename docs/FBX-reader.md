# Reading FBX

Build the optional native reader from the repository root with Python 3, Rust and Cargo, and a C compiler. It uses [ufbx 0.11.8](https://docs.rs/ufbx/0.11.8/ufbx/) through its Rust bindings. Cargo fetches the locked dependencies on the first build. The resulting program works offline and includes the [FBX writer](FBX.md). The standard and writer-only builds are unchanged.

```sh
python3 tools/fbx/reader/build.py
export BOB="$PWD/target/reader/release/bob-fbx-read"
BOB_FBX_READ=1 python3 bench/test_fbx_read.py
"$BOB" inspect --json hero.fbx
"$BOB" convert hero.fbx hero.glb
"$BOB" convert hero.fbx copy.fbx
```

On Windows use PowerShell with the MSVC C++ build tools installed.

```powershell
python tools/fbx/reader/build.py
$env:BOB = (Resolve-Path target/reader/release/bob-fbx-read.exe).Path
$env:BOB_FBX_READ = '1'
python bench/test_fbx_read.py
& $env:BOB inspect --json hero.fbx
```

## Choosing a pose

`inspect --json` lists the meshes under `parts`. Under `fbx` it lists the joint names, shape names, clip durations in seconds and warnings. Use those names in a script.

```python
# Import all mesh parts and animation stacks.
load("hero.fbx", parts=true)
```

Or choose one mesh and time it yourself.

```python
eyes = load("hero.fbx", part="eyes", clip="walk", time=0.5, shape="blink", weight=1)
```

Time is relative to the start of the selected stack and clamps at either end. With no time, playback follows the script clock. A single part uses the first stack unless you specify a clip. With `parts=true`, omit both clip and time to create Bob clips automatically. When combining animated files, select a clip explicitly. The source coordinate system and units are converted to Z up and metres. Use `to="mm"` to get millimetres.

## What survives conversion

- ASCII and binary FBX meshes become triangles in world space. Instances expand into separate parts. Bob preserves the first UV set per corner and the first material's name and basic scalar and colour properties. Normals are regenerated. Texture maps, cameras, lights, constraints and the original scene hierarchy are outside this adapter. The reader loads from memory with external file loading disabled.
- Skins use Bob's joint hierarchy and normalised weights. Bind transforms supply pivots. Bob regenerates paired `_half` joints when the complete sibling naming convention is present. Joint whitespace becomes underscores. Unbound control rigs without a polygon mesh are unsupported. Leaf lengths are for display only.
- Each stack is evaluated and resampled at the output frame rate. Set `--fps` to match the source. Times, interpolation, joint axes, auxiliary joints and the number of keys can change. Zero-duration stacks do not generate clips. The reader supports up to 256 clips, five minutes per clip and an hour total.
- Shape offsets apply before the bones move. The shape option overrides one single-target channel at a time, with 1 meaning full weight. A direct FBX-to-FBX conversion keeps named unkeyed single-target sliders and their starting weights. Run this conversion separately from other output formats. Keyed deformations use the writer's sampled representation and may acquire frame names. GLB carries joint animation, while OBJ is a snapshot. These paths do not transfer the editable FBX sliders.
- Bob allows 120 main joints and four influences per vertex. Multiple skins on one mesh, unweighted vertices, animated joint scale, vertex caches and dual-quaternion skinning produce errors. Use a linear skin and prune influences before export. The reader bounds the parser's temporary and result allocations separately at 512 MiB each, node depth at 256, mesh instances at 8192, and expanded vertices plus indices at eight million. Total process memory can exceed those input limits.

This target uses the native translator and a C dependency. It is separate from the proved build. On x86-64 the build selects x86-64-v3.
