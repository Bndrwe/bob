# Optional Bob GLB to core 3MF conversion

Use this local tool with Python 3.8+ (standard library only). It uses the existing Bob GLB
exporter and doesn't change the Bob binary. Packed 16-bit and 32-bit triangle indexes can
appear together in a scene.

```sh
bob eval --scene --out model.glb model.pipe
python3 tools/bob_glb_to_3mf.py model.glb model.3mf --model-unit mm
```

Pass the unit used in the Bob script (`m` if you left it at Bob's default); Bob writes the GLB's
numbers without converting to metres. The tool converts those positions to millimetres and
restores Bob's Z-up axes. It makes one flat, named 3MF object per mesh node, with a base display
colour from the GLB's linear RGB. Missing colours are white. It ignores cameras, lights and
bare nodes, and does not copy textures, shaders, alpha or print settings. It doesn't place
models on the bed, assign filament slots, or check printability.

The tool accepts the packed, indexed triangle layout produced by stock Bob, including nested
translated groups and translation-only shared mesh instances. Geometry already baked in the
GLB (such as a rotated or mirrored mesh) is kept at its stored precision. Node rotations and
scales, animation, other glTF layouts, and meshes with open, reversed, or ambiguous coincident
edges are rejected. For example, touching shells whose coincident edges can't be distinguished
by exact coordinates aren't safe to weld. The file and XML limits are 64 MiB, and the tool
allows at most 100,000 output triangles and coordinates within ±1,000,000 mm. The output
path must not exist.

Run the converter tests with `python3 bench/test_bob_glb_to_3mf.py -v`. Set `BOB` to use a
different native executable.
