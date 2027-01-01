# Game assets, trees of your own, water, realistic outdoor scenes

- Game-ready GLB: one part per material or moving piece, named as the engine should see it. Model a repeated
  piece once at the origin, bottom on z=0, and place it with `inst` (copies `name_0`, `name_1`, ...).
  `group("level/walls", ["wall", "door"])` builds the node tree; `pivot=(x,y,z)` puts its origin on a hinge or joint.
  Low poly: `segs=6..10`, `icosphere(r, 1)`, `flat()`. Characters of separate pieces: `def` joint points with a side `s`
  (1 or -1), limbs `tube([a, b], [r0, r1])` with a sphere at the joint, groups nested on the joints: hero > spine > shoulder_l.
- Trees: `tree()` and `leaves()` (`bob spec tree leaves`). A tree of your own: limbs are `tube(path, [r0, r1], segs=8)` on
  `resample(spline([a, mid, b], 4), 6)`. A recursive `def limbs(p, ..., d) = [tube(...)] + [m for c in kids(...) for m in limbs(..., d - 1)] if d > 0 else []`
  grows them; `join(limbs(...))` keeps them as one part without booleans (fast). A twin `def tips(...)` gives the branch ends
  for `inst(_leaf, at=...)`; vary angles and sizes with `rand(i, seed=)`. Stylised: stacked `cone`s (pine), `icosphere` blobs.
- Water: `sheet(rows=[[(x, y, wave(x, y)) for x in xs] for y in ys], t=0.02) | smooth() | mat("water")`,
  `wave` a sum of 2 or 3 sines in different directions; rings with `wrap_u=true` make a round pond. A dark bed below,
  the bank over the edge. In motion: travelling sines with `omega = sqrt(9.81 * k)`.
- A vase: `revolve(spline([(0,0), (0.09,0.06), (0.035,0.24), (0.045,0.28)], 8), segs=64) | shell(0.003) | smooth()`.
- No step in a slice: `[xs[i] for i in range(0, len(xs), 2)]`; lists join with `+`.
- Realistic renders: texture every large surface (`mat(m, texture=, rough_tex=, bump_tex=, tscale=)`; make the maps in
  examples/textures first: bark, plaster, flagstone, rock, pebbles with `python3 examples/textures/make_textures.py`, grass,
  wood and brick with `bash examples/textures/fetch.sh`), give smooth height maps a big `bump=` (10 to 30), grass by `fur()`,
  light with `world(physical=)` and a low sun, and keep the camera low. Sink `mat("water", depth=, shader="ripple")` a
  little into its bed. A cut box must clear the solid on every side, or a thin lid is left over.
- Examples: `tree.pipe`, `character.pipe`, `pond.pipe`, `game_kit.pipe`, and the `*_real.pipe` ones.
