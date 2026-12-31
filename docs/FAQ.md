# FAQ

Short answers about Bob. The language is `bob spec` (`bob spec all` for every topic). Setup
lives in the [README](../README.md) and the [MCP notes](../tools/mcp/README.md). For the
agent loop and prompting, see the [tutorial](tutorial.md).

## How do I install Bob and connect it to Claude, Codex, Cursor, or an MCP client?

Paste this to a coding agent with a shell (Claude Code, Codex, Cursor, or similar):

```
Install Bob from github.com/bndrwe/bob by running its installer: tools/install.sh on Linux or
macOS, tools/install.ps1 in PowerShell on Windows. Then run `bob spec` to learn the language.
```

Or install it yourself:

```sh
# Linux or macOS
curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh
```

```powershell
# Windows
irm https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.ps1 | iex
```

The installers put `bob` in `~/.local/bin` (`%USERPROFILE%\.local\bin` on Windows), save
`skills/bob/SKILL.md` as a Claude Code skill, and drop `bob-mcp.py` next to `bob`. They print
the Claude Code MCP line; they do not edit any client's config.

Claude Code:

```sh
claude mcp add -s user bob -- python3 ~/.local/bin/bob-mcp.py
```

On Windows: `claude mcp add -s user bob -- py -3 %USERPROFILE%\.local\bin\bob-mcp.py`.

Claude Desktop, Cursor, and other MCP apps use the same `mcpServers` block. Full paths are
required. Details: [tools/mcp/README.md](../tools/mcp/README.md).

Codex and other shell agents can run `bob` directly. After install, `bob spec` is the language
and `bob eval --json scene.pipe` is the check.

## Can I watch the model change while I or my agent edit the script?

Yes, on any system: `bob-live scene.pipe` opens it in 3D in a live window and updates it on every
save, with script errors shown over the last good model. `bob-live scene.pipe --lan` also prints a
link and a QR code for a phone or tablet on the same network. Agents can open it with the MCP tool
`live_preview`. Details: [tools/live/README.md](../tools/live/README.md).

## Can Bob make video and animation?

Yes. `render(frames=48, fps=24)` reruns the script for every frame with `t` (seconds), `frame`,
`frames` and `fps` set, so `| rot(0, 0, 90 * t)` spins a part and
`camera((5*sin(radians(a)), -5*cos(radians(a)), 2), (0,0,1))` can orbit.

- `--render f.png` with more than one frame writes `f_0000.png`, `f_0001.png`, …
- `--render clip.gif` writes a looping GIF
- `--render clip.y4m` writes a Y4M video (`ffmpeg -i clip.y4m clip.mp4`)

`keys()` gives values between keyframes, `follow()` moves a part or a camera along a path, and
`render(shutter=0.5)` adds motion blur. A GLB has the whole clip: the parts that move, turn or scale,
those bound to a skeleton (see the next question) and the camera. A part whose shape changes in
another way is a still in it. STL, OBJ and 3MF have frame 0. Each frame is a full render; try `--preview --frames 4` first.
`bob spec anim` is the short reference. [examples/animation.pipe](../examples/animation.pipe)
swings a pendulum while the camera circles.

## Does Bob have physics?

Yes. `drop(parts)` makes parts fall, hit, bounce, stack and roll. All other parts stand still and hold them:

```
bowl = revolve([(0,0),(0.09,0),(0.2,0.09),(0.24,0.16),(0.23,0.165),(0.185,0.1),(0.08,0.015),(0,0.015)])
_apple = sphere(0.04) | mat("plastic", color="#a81820")
inst(_apple, name="apple", at=[(0.05*(i%2), 0, 0.2+0.09*i) for i in range(8)])
drop("apple")
```

As a still, this is a bowl with apples lying in it. With `render(frames=75, fps=30)` it is a film of the fall, and
`--out f.glb` writes it as an animated GLB. `speed=` and `spin=` throw a part; `bounce=`, `friction=`, `density=` or
`mass=` and `gravity=` say how it behaves (`bob spec drop`).

Parts are rigid: they do not bend or break, but a wall of 200 bricks breaks into its bricks. For ropes, cloth, soft bodies and
liquids see below. A hollow part that falls counts as closed. Up to 1,000 parts fall;
200 boxes take one to two seconds to work out, lumpy shapes longer. Keep lengths in metres, or set `gravity=` to match.

## Can a door swing or a motor turn?

Yes. `hinge()` lets a part turn about a pin and `slider()` lets it slide on a rail, with limits and a motor if you
want one. `push()` names parts that the script moves and that push what is loose:

```
render(frames=90, fps=30)
chest = box(0.4,0.26,0.2,z0=0) | shell(0.015)
lid = box(0.4,0.26,0.02,z0=0.205)
hinge(lid, chest, at=(0,0.13,0.205), axis=-x, limits=(0,104), speed=90)
piston = box(0.3,0.1,0.1,z0=0) | move(-0.9+0.3*t,0,0)
push(piston)
ball = sphere(0.05,at=(-0.6,0,0.05)) | drop()
```

- Angles are in degrees and count from how the part is modelled, sliders go in the units of the scene.
- `speed=` turns it on and on, `target=` takes it to a place, `force=` is the most that the motor gives. All of it may
  change with `t`: `target=50 if t>1 else 0`.
- Without a motor the part swings freely, by its weight and by what hits it.
- `stiffness=0.4, damping=0.8` makes it a spring that goes back to where the part was modelled, or to `target=`: a door that
  shuts itself, a car on its suspension, a button. `stiffness=` is how many times a second it would swing, so it need not
  be tried out for each weight, and `damping=` goes from 0, which swings on and on, to 1, which does not swing at all.
- `bob eval` tells what happened, a line for each joint: `hinge door to frame: hits frame at 71 degrees (0.8 s), ends at
  71 degrees`, or `hits its limit at 104 degrees`. So an agent can check a mechanism without a picture.

Loose parts, joined ones too, meet others as if they were wrapped tight. `drop(drawer, hollow=true)` makes one meet them as
it is, so that a drawer, a tray or a box takes along what lies in it ([drawer.pipe](../examples/drawer.pipe)). Parts that
overlap where they are modelled pass through each other, and the line says so. Leave a small gap where a part must not rub.
See `bob spec hinge`.

## Can it do ropes and chains?

Yes. `rope()` makes a part that hangs between two places, or from one with something on its end:

```
render(frames=90, fps=30)
beam = box(1,0.08,0.08,at=(0,0,2.2))
lamp = cone(0.18,0.05,0.2,at=(0,0,1.1)) | mat("brass")
cord = rope([(0,0,2.16),(0,0,1.2)], beam, lamp, r=0.006) | mat("rubber")
drop(lamp, speed=(1,0,0))
line = rope([(-2,1,2),(2,1,2)], length=4.5)
chain = rope([(0.4,0,2.16),(0.4,0,1.3)], beam, link=torus(0.03,0.007)|scale(1.5,1,1), every=0.0625, free=true)
```

- The first point is held by the part named first, the last one by the part named second. Without a name it is held by
  the air, and with `free=true` the last one by nothing. So a rope can hang from what moves, and pull what is loose.
- `length=` lets it hang through. More than two points say how it lies at the start: over a bar, for example.
- It does not stretch, however heavy the thing on it is. It bends freely, lies on the ground and on other parts, and does not
  meet itself. What it lies on should be thicker than one of its 40 pieces is long, else it may slip through.
- `link=` repeats a part along it, `every=` metres, each second one turned by 90 degrees: a chain. Without it the rope is a
  smooth tube of the radius `r=`.
- In a GLB it is a skinned mesh with a row of bones and a clip, as game engines and Blender read it.
- `bob eval` gives a line for each: `rope cord on beam to lamp: ends at 0.96 of 0.96`, how far apart its ends are and how long it is.

See [swing.pipe](../examples/swing.pipe) and `bob spec rope`.

## Can it do cloth?

Yes. `cloth()` makes a sheet of a flat part, which falls, drapes over what is there and hangs from where it is held:

```
render(frames=90, fps=30)
table = cyl(0.4,0.7,z0=0)
cover = plane(1.4,1.4,t=0,z0=0.9) | mat("fabric", color="#c23b3b") | cloth()
pole = cyl(0.02,2.4,at=(2,0,1.2))
flag = plane(1.2,0.8,t=0) | rot(90,0,0) | move(2.6,0,2) | cloth(pole, wind=(6,2,0), gust=0.5)
```

- `cloth(pole)` holds it where it touches the pole, which may move or be loose. `pin=` holds it in the air: `"corners"`, a side
  (`"z"` is its upper one, `"-x"` that at the lowest x), a point or a list of points. `pin="z" if t<1 else 0` lets it go.
- `stiffness=` goes from 0, silk, to 1, canvas. `wind=` is in m/s; `gust=` makes it uneven, in the same way each time.
- It lies on fixed, pushed and loose parts and holds loose ones up. It passes through itself.
- It has about 40 by 40 points; `every=` says how far they are apart (finer ones stretch more). Three seconds take one to ten seconds to work out.
- In a GLB it is a mesh with one morph target for each frame, as skins allow too few bones for it: some 40 KB a frame.
- `bob eval` gives a line for each: `cloth cover: hits table (0.2 s), 1681 points, 0 held, stretched by 4.5 % (at most 6.1 %), lies still`.

## Can something be soft, like jelly or a cushion?

Yes. `soft()` makes a closed solid squash and spring back:

```
render(frames=90, fps=30)
cushion = box(0.6,0.6,0.2,z0=0) | bevel(all,0.05,3) | mat("fabric", color="#3b6bc2") | soft()
ball = sphere(0.1,z0=0.6) | mat("steel") | drop(density=2000)
plate = cyl(0.3,0.03,z0=0.1) | move(1,0.2*sin(3*t),0)
jelly = cone(0.2,0.14,0.18,z0=0.13) | move(1,0.2*sin(3*t),0) | mat("glass", color="#c23b6b") | soft(plate, stiffness=0)
```

- `stiffness=` goes from 0, jelly, to 1, rubber. `drop(cushion, density=100)` makes it lighter than the usual 600 kg/m3.
- It keeps its volume, lies on fixed and pushed parts, and carries and pushes loose ones. `soft(plate)` sticks to the plate where they
  touch; `pin=`, `wind=`, `friction=` and `every=` are those of `cloth()`.
- What has long thin triangles, as a cylinder or a bevel has, gets a new surface of even squares, a little rounder at its rims.
- It is a skin with struts through it, not a full solid: a very thin or branched shape gives way more than it should. It passes through
  itself, other soft parts and cloths.
- `bob eval` gives a line for each: `soft ball: hits the ground (0.23 s), 1922 points, 0 held, squashed by 6.5 % (at most 17.1 %), lies still`.

## Can it do water?

Yes. `fluid()` lets a closed part run, splash and settle. This is a block of water that falls into a tank:

```
tank = box(0.24,0.24,0.3,z0=0) | cut(box(0.2,0.2,0.3,z0=0.02)) | mat("glass")
water = box(0.1,0.19,0.16,z0=0.05) | mat("water")
fluid(water)
```

- A picture shows it at rest, a film the splash, with motion blur. `viscosity=10, density=1400` is honey, `flow=2` lets it run
  out of the front of the part for two seconds, along `speed=`. A jug that the script tips needs `push(jug)`. What falls with
  `drop()` floats or sinks. `cloth()` and `soft()` parts do not feel it, nor it them: they sink through it, dry, and no
  report tells.
- It is made of about 8,000 drops, and `size=` says how far they are apart. A puddle gets no thinner than about one of them, a
  stream of fewer than five across comes apart, and at rest the water may be half a one lower along a wall. 8,000 drops in a tank take about 12 seconds of one core for each second of film.
- `bob eval` says what came of it: `water: 8008 drops, size 0.007241, volume 101 %, on the ground 0 %, left the scene 0 %, at rest
  after 1.50 s`. The volume is that of the skin round the drops: at rest within 3 %, up to a tenth too much if the drops are large for the vessel.
- STL, OBJ, 3MF and GLB have it as a closed mesh, a still: at rest, or frame 0 of a film. For another moment render a picture.
- Its drops hold together a little, so a puddle has an edge and a falling stream breaks into beads. There is no foam and no
  wetting, and very thick liquids that fall far come in lumps, not in a thread.

See [pour.pipe](../examples/pour.pipe) and `bob spec fluid`.

## Does Bob have rigging and joints?

Yes. `skeleton("biped"|"bird"|"quadruped", size)`, or your own list of bones, `pose()` turns the
bones, `reach()` puts a foot or a hand at a point, and `part | bind(pose)` bends a one-piece body with
automatic weights. `cycle()` has ready-made motions (walk, run, idle, jump, turn, wave, attack, and
flap and glide for the bird), and `jiggle()` lets hair, ears, tails and straps swing after the body.
A GLB then has the skin and the clip. `bob spec rig` is the reference;
[bird_flight.pipe](../examples/bird_flight.pipe) and
[walk_cycle.pipe](../examples/walk_cycle.pipe) are complete examples.

## Can I use the characters in a game?

Yes. `clips("idle", "walk", "jump")` puts several named clips on one skeleton in one GLB;
[game_character.pipe](../examples/game_character.pipe) has six. The clips stay on the spot, and Bob
prints the speed in metres a second at which the feet do not slide. The model is in metres, faces +Z,
stands with its feet at the origin and rests in the pose it was modelled in. Every vertex has at most
four weights that add to 1.

- `skeleton(..., names="humanoid")` names the bones as Unity's humanoid, Godot's humanoid profile and
  VRM do; `"mixamo"` and `"unreal"` use the names of those.

  | Bob | humanoid | mixamo (after `mixamorig:`) | unreal |
  |---|---|---|---|
  | hips, spine, chest | Hips, Spine, Chest | Hips, Spine, Spine1 | pelvis, spine_01, spine_02 |
  | neck, head | Neck, Head | Neck, Head | neck_01, head |
  | shoulder_l, arm_l | LeftShoulder, LeftUpperArm | LeftShoulder, LeftArm | clavicle_l, upperarm_l |
  | forearm_l, hand_l | LeftLowerArm, LeftHand | LeftForeArm, LeftHand | lowerarm_l, hand_l |
  | thigh_l, shin_l | LeftUpperLeg, LeftLowerLeg | LeftUpLeg, LeftLeg | thigh_l, calf_l |
  | foot_l, toes_l | LeftFoot, LeftToes | LeftFoot, LeftToeBase | foot_l, ball_l |

- `root=true` adds a bone on the ground for root motion, which `cycle(..., travel=true)` moves.
- A bone marked `"socket"` moves no vertex: attach a weapon or a bag to it.
- Between every two bones is a helper bone (`NAME_half`) that keeps elbows and knees from
  collapsing. The clips move it. A clip from another program does not, so joints bend less smoothly then.
- Tested in three.js and in Godot 4.5, where a name that ends in `_loop` makes a clip repeat. Not
  tested in Unity or Unreal, which need a glTF importer.
- For a face that blinks and talks, write the head as a function with one parameter for each shape, 0 at
  rest and 1 in full, and mix it with `morph()`. The GLB then has morph targets with these names, their
  weights over time and, after `bind()`, the skin too:

  ```
  def _face(blink=0, smile=0) = ...
  face = morph(_face, blink=keys(t, [(0,0),(0.1,1),(0.2,0)]), smile=0.4) | mat("skin") | bind(p, "head")
  ```

  A shape may only move points, as in `scale(1, 0.4, 1.25 - 1.15*blink)`. One that changes how many there
  are, or that a cut or `remesh()` depends on, is an error. [examples/face.pipe](../examples/face.pipe) is a
  toy creature to start from: it blinks, looks, talks and smiles. Call `morph()` in a line of its own as there,
  not in a function: then Bob makes the shapes once and not for every frame. Keep the weights from 0 to 1 if
  the file goes to Blender, which cuts off the rest.
- `tools/glb_shapes.py` does the same with models from files, one for each shape:
  `python3 tools/glb_shapes.py face.glb out.glb blink=blink.glb`.

For parts that you want to turn yourself in another program, `group("arm/hand", ["hand"],
pivot=(x,y,z))` names a hierarchy and puts each group's origin on a joint. A `--scene` GLB then has
parent nodes (`hero` > `spine` > `shoulder_l` > `elbow_l`).
[examples/character.pipe](../examples/character.pipe) is built that way, one part per bone.
`part | pivot((x, y, z))` puts one part's node origin on a hinge without moving it in the scene;
`pivot("origin"|"center"|"base")` sets the default for ungrouped parts.

## Can Bob make organic shapes, characters, and faces?

Yes, as polygon meshes. Useful tools:

- `spline`, `bezier`, `nurbs` and `resample` for smooth paths
- `loft` through cross-sections, `sweep` of a 2D profile along a 3D path, `tube` with a radius list
- `revolve` of an `(r, z)` outline, `sheet` for cloth or leaves
- `deform(bend|twist|taper|curve|lattice)` and `subsurf` to smooth a coarse cage
- `smooth_add` for the big forms and `sculpt` for the details
- `join` to keep overlapping pieces as one part without a boolean

Characters in the examples are built from those parts: tubes and spheres for limbs, a revolved
or lofted torso, an icosphere or assembled skull for the head, spheres for eyes.
[examples/character.pipe](../examples/character.pipe) is low-poly;
[examples/character_real.pipe](../examples/character_real.pipe) is a lofted vinyl-toy figure with
skin subsurface scattering. [examples/face.pipe](../examples/face.pipe) is a toy creature whose
eyes, mouth, brows, cheeks and ears move by `morph()`. `sculpt()` makes brush strokes, written as
text, on such a shape: brows, eye sockets, lips, horns or folds
([examples/sculpted_bust.pipe](../examples/sculpted_bust.pipe),
[examples/sculpted_dragon.pipe](../examples/sculpted_dragon.pipe)). There is no ready-made head or
face rig, and no dedicated face topology: a sculpted face is triangles, small where the strokes were.

## Does Bob run on Windows and macOS?

Yes, each with a program of its own that needs nothing beside it. The installers fetch it and check it
against the release's SHA256SUMS.

- **Linux x86-64:** the main program, the one that is proved. It needs a processor with AVX2.
- **Older processors:** without AVX2 there are `bob-linux-x86_64-noavx` and `bob-windows-x86_64-noavx.exe`. The
  installers take them by themselves. They are not proved.
- **Windows:** `bob.exe`, for PowerShell, cmd and Git Bash. If it does not run on a machine, the installer
  puts the Linux program in WSL and `bob` calls that; `$env:BOB_WSL = '1'` asks for it.
- **macOS:** one program for Apple Silicon, which renders with [Metal](../tools/metal/README.md) or on the
  processor (`--cpu`), and one for Intel, on the processor. If neither runs, the installer compiles Bob where
  Rust and Xcode's Command Line Tools are installed, and else runs the Linux program in Docker (Docker Desktop,
  OrbStack or Colima). `BOB_NATIVE=0` asks for Docker. On Apple Silicon that uses QEMU, because Docker's default
  Rosetta emulation gives wrong bevels and hangs on cuts ([#34](https://github.com/bndrwe/bob/issues/34)).

The programs for Windows, macOS and older processors are the same sources compiled with rustc
([tools/native](../tools/native/README.md)). They are not proved, and experimental until people have used them.
GitHub's machines test them for each release: a program is only put on it if it gives the same
models as the Linux program, byte for byte, and passes the other tests. A separate [CPU build with Rattle](../tools/macos/README.md) exists for Apple Silicon.

## What are the system requirements?

- One program of about 1.23 MB (1,232,658 bytes on Linux), no libraries to install and no extra data files.
- Any 64-bit processor from Intel or AMD, or Apple Silicon. The usual programs need AVX2, which most processors
  since 2013 have, but not every Pentium, Celeron and Atom. For the others there are programs that end in `-noavx`:
  the same models and pictures, but pictures take about twice as long as on the same machine with AVX2.
  `bob-gpu`, `bob-fbx` and the program for Intel Macs have no such version.
- On Windows, Windows 10 or later.
- Modeling is light. On Bob's published benchmark set (4-core machine) peak memory
  was 1.91 MB on average, and 1.2 to 3.5 MB per part.
- The release renderer is a CPU path tracer. It uses every core by default (`render(threads=)`
  overrides that, up to 256). A 1280×720 still takes from a few seconds to a couple of minutes,
  depending on the scene and the machine. For Full HD, use
  `bob render --out f.png --size 1920x1080 scene.pipe`; for 4K, `--size 3840x2160` or
  `render(size=(3840,2160))` in the script. Image size is at most 8,192×4,096 pixels in all.
- To render on a graphics card there is [`bob-gpu`](../tools/gpu/README.md), a separate download. Its check has
  passed on NVIDIA cards. Users also report that it passed on an AMD Radeon 880M on Linux and a Radeon RX 6900 XT
  on Windows 11. AMD support is still experimental.
- The Linux release binary does not publish a minimum RAM or OS version. Modeling fits on a small
  Linux machine; a large render needs RAM for the image, the BVH and the mesh. The programs for
  macOS need macOS 13 or later.
- The MCP server needs Python 3.8 or newer (standard library only).

## How do triangle count and level of detail work?

`segs` is the tessellation of round shapes. Cylinders, cones, spheres, tori and `revolve` default
to `segs=32`; `tube` defaults to 12; `loft` to 24. Spheres and tori also take `rings=`. Higher
`segs` means more faces. Low-poly work often uses `segs=6..10` and `icosphere(r, 1)`.

`smooth(angle=35)` changes shading: edges sharper than `angle` stay creased. It does not add
triangles. `flat()` turns smoothing off. `subsurf(levels)` is the operation that densifies a
mesh; each level turns every face into one quad per corner (4 per face on a quad mesh).
`icosphere(r, subdiv)` does the same for a sphere.

`bob eval --json` reports `faces` (polygon count) for every part. `--full` adds `verts`, `tris`
and `surface_area`. The text report has the faces of all parts, `F=`, and `bob inspect` those of each, with `V=` (vertices).

`bob inspect` checks the mesh as `load()` would use it, without changing the file. If joining
nearby vertices (welding) removes faces, the text also gives the face count before welding.
`bob inspect --json` adds `before_weld` to each part. Its `verts` and `faces` count entries
after decoding and placing that part. Its `tolerance` is the merge distance in the same units
as the bounds. The outer counts, volume and `watertight` describe the result after welding.

A box in binary STL can have 36 vertex entries but only eight corners. Joining repeated entries
is normal. Losing faces can mean a small feature collapsed. STL faces are triangles, as are
GLB strips and fans after decoding. OBJ polygons count as faces, not triangles.

`tris` counts the evaluated part, not necessarily the triangles in the file. For instance, a
GLB can use fewer triangles on a flat face, or add strands from `fur(export=true)`. Run
`python3 bench/check_glb.py model.glb` on the export. For triangle lists it counts each mesh
once, then once per node that uses it, across all nodes in the file. Two copies of the same
mesh can therefore double the second count without changing the first.

## Can Bob import `.blend` files? What about OBJ and STL?

`load("file.obj")` reads a mesh, and so it goes for STL, GLB, glTF, 3MF, PLY and OFF. `import()` is the
same call. `yup=true` rotates a Y-up file into Bob's Z-up space; a GLB is turned without it.
`load("file.glb", part="lid")` takes one part of a file, and `load("file.glb", parts=true)` on a line of
its own adds all of them under their names. Colours and the other factors of a material come along,
animation does not.

A GLB or glTF brings its pictures too: colour, roughness and metal, normal map and glow, from the file itself or
from beside it, with their wrap modes, `KHR_texture_transform` and `alphaMode`. They are in renders, in `--fast`,
in `bob live` and in a GLB written again. A part has one material, so a file with several needs `parts=true` or
`part=`; `load()` of all in one leaves the pictures out and says so. A new look by `mat()` (a name, `color=`,
`texture=`, `rough_tex=` or `shader=`) takes them off. Left out, with one warning: WebP, and JPEG in
CMYK (save them as PNG first), PNG with less than 8 bits or interlaced, and maps that lie on the part in another way
than the first map of the material. Occlusion maps are not read.

Leaves need no picture: `leaves("ivy")` on a part and `tree("maple")` draw their own, and
`mat(texture=leaf("oak"), color="#5b8836")` puts one on a card. In a GLB each kind is one 384 px PNG with alpha (`MASK`, both sides), all leaves of a part
are one mesh, `leaves-NAME`, beside the part NAME that they grow on. STL, OBJ, STEP and the other formats leave the leaves out and say so.

The alpha of a PNG, one of these or one of `texture=`, cuts holes for the camera, for light and for shadows: leaves,
fences, lace. If much of it is in between, the picture is see-through there. The GLB gets `MASK` or `BLEND`.

The vertex colours of a GLB or glTF (`COLOR_0`) come along too, times the colour of the material. A part
has one material, so `parts=true`, which is also what `bob eval file.glb` and `convert` do, adds a mesh of
several colours as one part for each (`name_color1`, `name_color2`, ...). These are open surfaces: for
booleans or a closed solid use `load()` or `part=`, which keep the mesh whole in the mean of its colours.
A mesh of more than 64 colours, as with a gradient, is not split.

`.blend` is not a mesh format Bob reads. `load("file.blend")` stops with
`unsupported mesh format`. The same applies to STEP, which Bob writes only. An optional
[STEP inspector](STEP_INSPECTION.md) can list solids in a STEP file; it does not import the
file into Bob.

To bring a Blender scene into Bob, export GLB, OBJ or STL from Blender and `load()` that. To open
Bob's work in Blender, export GLB (File > Import > glTF) or use
[Bob's add-on](../tools/blender/README.md).

## Which export formats does Bob write? What is missing?

`--out file.glb`, `.stl`, `.obj`, `.3mf`, `.step`, `.usdz`, `.usda`, `.ply`, `.off`, `.amf`, `.dae`, `.x3d` and `.wrl`. GLB carries PBR materials, the
lights and the camera; `--scene` only makes it carry every part instead of the last. STL is for
3D printing. OBJ is the plain mesh. 3MF is for 3D printing too: it keeps each part's name and base
colour, and its size in millimetres, converted from `units()` (metres unless the script says
otherwise). Every part in it must be watertight. STEP is for CAD programs, with the same names, colours,
units and rule. The sides of `cyl`, `pipe`, `cone` and `revolve`, the bore of a `gear` and holes cut with them
are true cylinders and cones there, so a CAD program can measure a hole. A prism stays one: `polygon`, an extruded outline,
`flat()`, or a `cyl` with 10 segments or fewer. What is curved in another way has many plane faces:
spheres, rounded edges, a cylinder scaled to an oval, one of two cylinders that cross, and a cone that ends in
anything but a circle, as with a hole through its side.
USDZ opens on an iPhone or iPad, USDA is the same as text; they have names, plain materials and metres.
The rest is for programs that ask for them.

`--out` writes the last part, or, when parts are bound to a skeleton, all of the bound parts, in any
format, and a warning names the parts it left out. `--scene` writes every part.

An OBJ, a GLB or a glTF with UVs keeps them, through cuts, joins and poses and into the GLB. On any other
mesh Bob lays photo textures on from six sides, so its own renders need no UVs; `tools/glb_uv.py` adds
matching UVs to a GLB, and the Blender add-on rebuilds the shaders.

[`bob-fbx`](FBX.md), a separate download, also writes binary FBX with `--out file.fbx`: UVs, embedded maps,
hierarchy, rigs and animation. `--shape blink=1` adds a named blend shape for a top-level `blink` parameter.

A GLB can also carry your own data, in the standard `extras` of a part's node and of its material:
`door | tag(node=[("part_id", 12), ("room", "hall")], material=[("finish", "matte"), ("coats", 2)])`.
three.js has them as `userData`. Copies keep them, a key given again replaces its old value, and
`--merge` leaves such parts on their own. The values are numbers or text (`true` is
1), and keys that start with `bob_` are Bob's.

## How do I check manifold or watertight meshes and geometry quality?

Every `bob eval` already checks each part. The text line looks like:

```
OK 1 parts F=196 WT=ok
plate +-2 +-1 +-.2 g=1 vol=2.89
```

- After `OK` come the number of parts, their faces and `WT=ok` if all are watertight (closed), else `WT=NO`.
- A part has its box in x, y and z, each as `from:to`, or `+-half` if its middle is 0, then `vol`, its volume. Digits that
  do not matter for its size are left out; `--json` has them. Numbered parts with the same checks share a line (`leaf_0..93`).
- `WT=NO` in the line of a part means a leak.
- `layer` means that it is open because it was made so: `plane()`, `sheet()` or `loft()` with `t=0`, or leaves.
  It has its area instead of a volume. An edge that three faces share still gives `WT=NO`.
- A leaky part adds `NM` (non-manifold edges), `B` (boundary, open edges) and `open_at`, a point on the
  first of them.
- `pieces` is there when a part is not in one piece, and `g` (genus) when it has holes through it (a mug
  handle is 1).
- Three or more numbered parts with the same checks are one line: `leaf_0..93`. It ends in
  `sizes vary` when they are not mere copies: turned, or other parts.

`--json` always includes `watertight`, `volume` and the bounding box. A leaky part also gets
`boundary_edges`, `non_manifold_edges` and `open_at` (a point on the first bad edge), and a part made as one layer
`"layer":true` instead of these (`--full` has all). Warnings
name likely mistakes: a cut that misses, pieces left apart, parts that almost touch, a dropped
material.

`bob inspect part.stl` (or `.obj`) runs the same checks on an existing mesh. Bob has no
wireframe viewport; the numbers above are the geometry report. `--preview --render` is the
quick picture.

## Can one part have more than one material?

A part has one material. `a | add(b)` keeps `a`'s material and warns that `b`'s was lost.
`mat(faces=)` is not supported; the material covers the whole part.

Keep differently coloured pieces as separate parts:

```
body = box(1, 1, 1) | mat("steel")
cap  = cyl(0.4, 0.2, z0=1) | mat("gold")
```

Then `--scene --out scene.glb` writes both. `join()` also keeps the first mesh's material.

## How does Bob work with Blender?

Bob models, lights, animates, path-traces and exports from a script that an agent writes. To edit
by hand, open Bob's GLB in Blender: the add-on rebuilds Bob's procedural shaders, camera, lights,
sky and ground. What Bob runs on, reads and writes is under
[Compatibility](../README.md#compatibility).
