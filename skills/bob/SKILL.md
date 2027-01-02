---
name: bob
description: Model 3D parts and scenes with Bob, a headless modeler and path tracer. Use to make solid parts for printing, GLB models for three.js or Blender, or rendered product shots, from a short script.
---

Every call sends the whole conversation again, so put into one what goes together (MCP: the tools `spec` and `render`):

1. Read once, all you need: `bob spec; bob spec gear thread`. The names are operations, or the topics `materials`, `nature`,
   `scene`, `anim`, `physics`, `rig` (figures that move) and `game`.
2. Write the script, check it and look, in one command: `cat > s.pipe <<'E'` ... `E`, then
   `bob eval --preview --render s.png s.pipe`. Mend everything it says in one go: no warning left, the pieces and holes `g`
   you meant (a mug has 1), boxes that meet where parts touch. A script with an error costs no picture.
3. All files at the end: `bob eval -q --render f.png --out f.glb s.pipe`.

`displace_cyl("relief.png", strength=0.001, midlevel=0.5, z=(z0,z1), r_min=, subdivs=3)` wraps a height map around the outer cylinder and pushes that wall out; rims, caps and bores stay exact.
Only for game kits, water, trees of your own or realistic outdoor scenes: read `scenes.md`, in this folder.
Blender: `tools/blender/bob_import.py` imports a `--scene` GLB or a `.pipe` with Bob's shaders as node materials.
