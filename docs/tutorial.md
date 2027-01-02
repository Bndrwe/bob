# Tutorial and prompting guide

A short guide for asking an agent to use Bob. It follows the [README](../README.md),
the [FAQ](FAQ.md), `bob spec`, and [`skills/bob/SKILL.md`](../skills/bob/SKILL.md).
The language itself stays in the program: `bob spec`, then `bob spec materials`,
`bob spec scene`, `bob spec anim`, `bob spec rig`, or `bob spec all`.

## Ask in plain words

You do not need to write Bob. Tell the agent the object, the look, and the file you want.

> A white ceramic coffee mug on a walnut table, soft morning light from a window. Render it at
> 1080p and give me a GLB I can open in Blender.

> A wall bracket for a 25 mm pipe with two screw holes, as an STL I can 3D print.

> A 5 second camera orbit around a brass desk lamp, as a looping GIF.

Name the size, the units, and the export. For a print, say millimetres and STL or 3MF.
For a game or Blender, ask for a GLB. For a picture, give the resolution. For a draft, say
"render fast".

## What the agent should do

1. Install Bob if needed, then run `bob spec`.
2. Write a short `.pipe` script. Keep differently coloured pieces as separate parts: a part has
   one material.
3. Check and look in one run: `bob eval --preview --render s.png scene.pipe`. Fix warnings, leaks (`WT=NO`), extra
   pieces, and the wrong hole count, all in one go, before spending a long render.
4. Write the final picture and the files in one run. Few calls save tokens: an agent sends its whole conversation
   again with each.
5. Change the model by asking: "Make the mug blue and the handle thicker."

Useful commands:

```sh
bob spec
bob eval --preview --render preview.png scene.pipe
bob eval -q --out scene.glb --render scene.png scene.pipe
bob eval --scene --out scene.glb scene.pipe
bob-live scene.pipe
```

`--out` saves the last part. `--scene` saves every part. `--preview` is 400 px and 8 samples.
`--fast` draws instead of path tracing.

The checks are the geometry report: watertight or leaking, pieces, holes (`g`), volume, and
bounding box. A mug with a handle should be one solid with `g=1`. Sizes in the boxes are enough
to see whether a cup sits on a table.

## Prompting that helps

- Give real sizes. Bob is in metres unless the script says `units("mm")`.
- Say what must stay a closed solid, especially for printing.
- Ask the agent to keep going until the checks are clean, not only until a picture looks right.
- Point it at an example when the scene is close: [examples/](../examples), including
  [breakfast_photo.pipe](../examples/breakfast_photo.pipe) for `photo()`.
- For trees, characters, water, or game assets, have it read
  [`skills/bob/scenes.md`](../skills/bob/scenes.md).
- One part, one material. A handle of another colour is its own part.
- Cutters must pass through. Solids that touch only along an edge are
  not one solid: overlap them.

`photo()` is the built-in photograph look: a room, window light, and a lens. Photo textures use
`texture=`, `rough_tex=`, and `bump_tex=`. Bob reads PNG, JPEG and HDR;
`tools/totex.py` turns other pictures into HDR.

## Reference images

If you attach a photo or sketch, that is a prompting workflow. Ask the agent to match the
shape, colours, and camera. Bob does not gain a new engine feature from the picture: the agent
still writes a script, and may use `texture=` or `totex.py` when a photo map belongs on a part.

A useful request:

> Here is a photo of the mug I want. Match the silhouette, the glaze colour, and the camera.
> Keep it watertight, render a preview, then give me a GLB.

Say which details matter (size, hole, material) and which can be approximate.

## After the first model

Watch it live with `bob-live scene.pipe`. Open a GLB in Blender, three.js, or another engine.
Print from STL or 3MF. Convert with `bob convert`. Capability limits, Windows and macOS notes,
and format details are in the [FAQ](FAQ.md).
